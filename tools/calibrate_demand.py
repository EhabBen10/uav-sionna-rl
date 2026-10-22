import argparse
import csv
from pathlib import Path
import random
import sys
import time

import numpy as np
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from uav_rl.channel import SionnaChannel
from uav_rl.environment import UAVPositioningEnv
from uav_rl.mobility import MobilityNetwork
from uav_rl.scenarios import ScenarioDataset
from uav_rl.scene import UAVScene
from uav_rl.configuration import ProjectConfig



def write_csv_atomic(path, fields, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def load_recordings(output, steps, users):
    """Load complete recordings and import legacy per-scenario files."""
    rate_path = output / "user_service.csv"
    init_path = output / "initialization.csv"
    rates = []
    initializations = []
    if rate_path.exists():
        with rate_path.open(newline="", encoding="utf-8") as file:
            rates = list(csv.DictReader(file))
    if init_path.exists():
        with init_path.open(newline="", encoding="utf-8") as file:
            initializations = list(csv.DictReader(file))
    completed = {row["scenario_id"] for row in rates}
    for path in sorted(output.glob("train_*.csv")):
        if path.stem in completed:
            continue
        metadata_path = path.with_suffix(".yaml")
        if not metadata_path.exists():
            raise RuntimeError(f"Missing metadata: {metadata_path}")
        with path.open(newline="", encoding="utf-8") as file:
            imported = list(csv.DictReader(file))
        metadata = yaml.safe_load(metadata_path.read_text())
        requested = metadata["requested_centroid"]
        actual = metadata["actual_initial_uav_position"]
        initializations.append({
            "scenario_id": path.stem,
            "configuration": metadata["configuration"],
            "centroid_x": requested[0], "centroid_y": requested[1],
            "initial_uav_x": actual[0], "initial_uav_y": actual[1],
            "initial_uav_z": actual[2],
            "horizontal_adjustment_m": metadata["horizontal_adjustment_m"],
            "rows": metadata["rows"],
            "elapsed_seconds": metadata["elapsed_seconds"],
        })
        rates.extend(imported)
        completed.add(path.stem)
    expected = {(str(step), str(user))
                for step in range(1, steps + 1) for user in range(users)}
    for scenario_id in completed:
        scenario_rows = [r for r in rates if r["scenario_id"] == scenario_id]
        keys = {(str(r["step"]), str(r["user_id"])) for r in scenario_rows}
        if keys != expected or len(scenario_rows) != steps * users:
            raise RuntimeError(f"Incomplete or duplicate recording: {scenario_id}")
        if sum(r["scenario_id"] == scenario_id for r in initializations) != 1:
            raise RuntimeError(f"Missing or duplicate initialization: {scenario_id}")
    return rates, initializations, completed


def configuration_for_movers(movers):
    """Name a scenario by its sorted group sizes."""
    return "+".join(
        str(size)
        for size in sorted(mover["number_of_users"] for mover in movers)
    )


def select_scenarios_per_configuration(dataset, count, seed):
    """Select a reproducible, balanced sample of whole scenarios."""
    by_configuration = {}
    for scenario_id in dataset.scenario_ids:
        configuration = configuration_for_movers(dataset.scenarios[scenario_id])
        by_configuration.setdefault(configuration, []).append(scenario_id)

    rng = np.random.default_rng(seed)
    selected_by_configuration = {}
    for configuration, ids in sorted(by_configuration.items()):
        if len(ids) < count:
            raise ValueError(
                f"{configuration} has only {len(ids)} scenarios; requested {count}."
            )
        selected_by_configuration[configuration] = sorted(
            rng.choice(sorted(ids), size=count, replace=False).tolist()
        )

    # Interleave configurations so --limit is useful for a balanced smoke run.
    ordered_ids = tuple(
        selected_by_configuration[configuration][index]
        for index in range(count)
        for configuration in sorted(selected_by_configuration)
    )
    return ordered_ids, selected_by_configuration


def main() -> None:
    settings = ProjectConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Process only the first N selected scenarios for a smoke test; "
            "default: process the complete configured selection."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "baseline.yaml",
    )
    args = parser.parse_args()
    settings = ProjectConfig(args.config)

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")

    config = settings.raw
    seed = settings.seed
    output_directory = settings.calibration_directory
    scenarios_per_configuration = int(
        settings.calibration["scenarios_per_configuration"]
    )

    random.seed(seed)
    np.random.seed(seed)
    scene_config = settings.scene
    uav_config = settings.uav
    network = MobilityNetwork.from_csv(settings.mobility_routes_path)

    dataset = ScenarioDataset(
        csv_path=settings.scenario_csv("train"),
        network=network,
        expected_users=settings.number_of_users,
    )

    dummy_demand_mbps = (
        settings.demand_minimum_mbps
        + settings.demand_maximum_mbps
    ) / 2

    dataset.demands = {
        scenario_id: np.full(
            dataset.number_of_users,
            dummy_demand_mbps,
            dtype=np.float32,
        )
        for scenario_id in dataset.scenario_ids
    }

    selected_ids, selected_by_configuration = select_scenarios_per_configuration(
        dataset,
        scenarios_per_configuration,
        seed,
    )
    scenario_ids = selected_ids
    if args.limit is not None:
        scenario_ids = scenario_ids[:args.limit]

    # Preserve settings and refuse to mix different configurations.
    output_directory.mkdir(parents=True, exist_ok=True)
    manifest_path = output_directory / "manifest.yaml"

    manifest = {
        "config": config,
        "split": "train",
        "controller": "stationary_hover_action_0",
        "initialization": "feasible_initial_user_centroid",
        "resource_sharing": "equal_airtime",
        "measurement_timing": "after_step",
        "queueing": False,
        "demand_role": "fixed_dummy_for_environment_interface; service measurements are demand-independent",
        "selection": {
            "method": "random_without_replacement_per_configuration",
            "seed": seed,
            "per_configuration": scenarios_per_configuration,
            "selected_by_configuration": selected_by_configuration,
            "processing_order": list(selected_ids),
        },
    }

    if manifest_path.exists():
        previous = yaml.safe_load(
            manifest_path.read_text(encoding="utf-8")
        )
        if previous != manifest:
            raise RuntimeError(
                "Output configuration differs. Use a new --output directory."
            )
    else:
        manifest_path.write_text(
            yaml.safe_dump(manifest, allow_unicode=True),
            encoding="utf-8",
        )

    first_manager = dataset.create_manager(scenario_ids[0])

    scene = UAVScene(
        scene_path=settings.path(scene_config["path"]),
        frequency_hz=scene_config["frequency_hz"],
        initial_altitude_m=uav_config["initial_altitude_m"],
        user_positions=first_manager.positions.tolist(),
        building_bounds_path=settings.path(
            scene_config["building_bounds_path"]
        ),
        minimum_altitude_m=uav_config["minimum_altitude_m"],
        maximum_altitude_m=uav_config["maximum_altitude_m"],
        horizontal_clearance_m=uav_config["horizontal_clearance_m"],
        vertical_clearance_m=uav_config["vertical_clearance_m"],
    )
    scene.load()

    channel = SionnaChannel(
        scene=scene.scene,
        receivers=scene.users,
        **settings.communication,
        **settings.ray_tracing,
    )

    env = UAVPositioningEnv(
        uav_scene=scene,
        channel=channel,
        scenarios=dataset,
        movement_step=uav_config["movement_step_m"],
        max_steps=settings.maximum_steps,
        time_step_s=settings.time_step_s,
        demand_minimum_mbps=settings.demand_minimum_mbps,
        demand_maximum_mbps=settings.demand_maximum_mbps,
        airtime_divisor=settings.airtime_divisor,
    )

    fields = [
        "scenario_id",
        "configuration",
        "step",
        "time_s",
        "user_id",
        "user_x",
        "user_y",
        "user_z",
        "capacity_mbps",
        "service_mbps",
    ]

    run_start = time.perf_counter()
    completed_now = 0

    all_rows, initialization_rows, completed = load_recordings(
        output_directory,
        env.max_steps,
        env.num_users,
    )
    initialization_fields = [
        "scenario_id", "configuration", "centroid_x", "centroid_y",
        "initial_uav_x", "initial_uav_y", "initial_uav_z",
        "horizontal_adjustment_m", "rows", "elapsed_seconds",
    ]
    rate_path = output_directory / "user_service.csv"
    init_path = output_directory / "initialization.csv"
    write_csv_atomic(init_path, initialization_fields, initialization_rows)
    write_csv_atomic(rate_path, fields, all_rows)

    pending_ids = [
        scenario_id
        for scenario_id in scenario_ids
        if scenario_id not in completed
    ]
    progress = tqdm(pending_ids, desc="Calibrating demand", unit="scenario")

    for scenario_id in progress:
        csv_path = output_directory / "current_scenario.csv"

        scenario_start = time.perf_counter()

        _, info = env.reset(
            seed=seed,
            options={"scenario_id": scenario_id},
        )
        initial_uav = np.asarray(info["uav_position"], dtype=float)

        configuration = configuration_for_movers(dataset.scenarios[scenario_id])

        temporary_path = csv_path.with_suffix(".csv.tmp")
        row_count = 0

        with temporary_path.open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()

            for _ in range(env.max_steps):
                _, _, terminated, truncated, info = env.step(0)

                if not info["movement_valid"]:
                    raise RuntimeError("Hover action was invalid.")

                np.testing.assert_allclose(
                    info["uav_position"],
                    initial_uav,
                    rtol=0,
                    atol=1e-4,
                )

                capacities = np.asarray(info["rates_mbps"], dtype=float)
                services = np.asarray(info["service_mbps"], dtype=float)

                if (
                    capacities.shape != (env.num_users,)
                    or services.shape != (env.num_users,)
                    or not np.all(np.isfinite(capacities))
                    or not np.all(np.isfinite(services))
                    or np.any(capacities < 0)
                    or np.any(services < 0)
                ):
                    raise RuntimeError(
                        f"Invalid capacities in {scenario_id}."
                    )

                for user_id, (capacity, service) in enumerate(
                    zip(capacities, services)
                ):
                    position = info["user_positions"][user_id]

                    writer.writerow({
                        "scenario_id": scenario_id,
                        "configuration": configuration,
                        "step": info["step"],
                        "time_s": info["step"] * env.time_step_s,
                        "user_id": user_id,
                        "user_x": float(position[0]),
                        "user_y": float(position[1]),
                        "user_z": float(position[2]),
                        "capacity_mbps": float(capacity),
                        "service_mbps": float(service),
                    })
                    row_count += 1

                if terminated or truncated:
                    break

        expected_rows = env.max_steps * env.num_users
        if row_count != expected_rows:
            raise RuntimeError(
                f"Expected {expected_rows} rows, got {row_count}."
            )

        elapsed = time.perf_counter() - scenario_start
        centroid = scene.initial_centroid_position

        metadata = {
            "scenario_id": scenario_id,
            "configuration": configuration,
            "requested_centroid": centroid.tolist(),
            "actual_initial_uav_position": (
                scene.actual_initial_uav_position.tolist()
            ),
            "horizontal_adjustment_m": float(
                np.linalg.norm(initial_uav[:2] - centroid[:2])
            ),
            "rows": row_count,
            "elapsed_seconds": elapsed,
        }

        initialization_rows = [
            r for r in initialization_rows if r["scenario_id"] != scenario_id
        ]
        initialization_rows.append({
            "scenario_id": scenario_id,
            "configuration": configuration,
            "centroid_x": float(centroid[0]),
            "centroid_y": float(centroid[1]),
            "initial_uav_x": float(initial_uav[0]),
            "initial_uav_y": float(initial_uav[1]),
            "initial_uav_z": float(initial_uav[2]),
            "horizontal_adjustment_m": metadata["horizontal_adjustment_m"],
            "rows": row_count,
            "elapsed_seconds": elapsed,
        })
        with temporary_path.open(newline="", encoding="utf-8") as file:
            all_rows.extend(csv.DictReader(file))
        # Initialization is saved first; the atomic rate-file replacement
        # commits the completed scenario. An interrupted scenario is rerun.
        write_csv_atomic(init_path, initialization_fields, initialization_rows)
        write_csv_atomic(rate_path, fields, all_rows)
        temporary_path.unlink()
        completed_now += 1

        progress.set_postfix(last=scenario_id, seconds=f"{elapsed:.1f}")

    total_elapsed = time.perf_counter() - run_start
    print(
        f"Finished: {completed_now} new scenarios "
        f"in {total_elapsed:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
