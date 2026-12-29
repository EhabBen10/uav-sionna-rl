"""Compare ray-tracing depths on 100 reproducible six-user states.
The states are sampled from the 300-step training scenarios, balanced as
evenly as possible across the seven mobility configurations. Each sampled
UAV position is valid and within the axis-movement budget from the initial
centroid; intermediate route positions are not checked. The same saved
states are evaluated at depths 0--7, then plotted against depth 7.
"""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from uav_rl.channel import SionnaChannel
from uav_rl.configuration import ProjectConfig
from uav_rl.mobility import MobilityNetwork
from uav_rl.scene import UAVScene
from uav_rl.scenarios import ScenarioDataset


NUMBER_OF_STATES = 100
DEPTHS = tuple(range(8))
REFERENCE_DEPTH = 7
CONNECTION_THRESHOLD_MBPS = 1e-6  # Full-link capacity threshold, before airtime sharing.
MAXIMUM_POSITION_ATTEMPTS = 20_000
RAW_FIELDS = [
    "state_id", "scenario_id", "configuration", "timestep", "depth", "user_id",
    "service_mbps", "demand_mbps", "satisfaction", "missed_link",
    "evaluation_runtime_seconds",
]

# Yes—just a consistent label for the group sizes.
# For example, [3, 1, 1, 1] becomes "1+1+1+3".
def configuration_for_movers(movers: list[dict]) -> str:
    return "+".join(
        str(size)
        for size in sorted(
            mover["number_of_users"] for mover in movers
        )
    )


def write_csv_atomic(path: Path, fields: list[str], rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def group_scenarios(dataset: ScenarioDataset) -> dict[str, list[str]]:
    """Get all the scenarios we have, in here it is all the 500 we have on the trianing dataset"""
    grouped: dict[str, list[str]] = {}
    for scenario_id in dataset.scenario_ids:
        configuration = configuration_for_movers(
            dataset.scenarios[scenario_id]
        )
        grouped.setdefault(configuration, []).append(scenario_id)

    if len(grouped) != 7:
        raise RuntimeError(
            f"Expected seven mobility configurations, found {len(grouped)}."
        )
    return {
        configuration: sorted(scenario_ids)
        for configuration, scenario_ids in sorted(grouped.items())
    }


def select_scenarios(grouped: dict[str, list[str]],rng: np.random.Generator,) -> list[tuple[str, str]]:
    """Select 100 scenarios as evenly as possible across configurations. it will be 5 scenarios with 14 samples and 2 with 15"""
    configurations = sorted(grouped)
    base_count, remainder = divmod(NUMBER_OF_STATES, len(configurations)) # divmod(100,7) = 14 for each and 2 more
    extra_configurations = set(
        rng.choice(configurations, size=remainder, replace=False).tolist()
    )

    selected: list[tuple[str, str]] = []
    for configuration in configurations:
        count = base_count + int(configuration in extra_configurations)
        candidates = grouped[configuration]
        if len(candidates) < count:
            raise RuntimeError(
                f"{configuration} has {len(candidates)} scenarios; "
                f"{count} are required."
            )
        scenario_ids = rng.choice(
            candidates,
            size=count,
            replace=False,
        )
        selected.extend(
            (configuration, str(scenario_id))
            for scenario_id in sorted(scenario_ids.tolist())
        )

    rng.shuffle(selected)
    return selected


def sample_reachable_uav_position(
    scene: UAVScene,
    initial_position: np.ndarray,
    timestep: int,
    movement_step_m: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """Sample a valid grid endpoint within the axis-movement budget.

    Intermediate positions along a route are not checked.
    """
    if timestep == 0:
        if not scene.is_valid_uav_position(initial_position):
            raise RuntimeError("The initial UAV position is invalid.")
        return initial_position.copy(), 0

    for _ in range(MAXIMUM_POSITION_ATTEMPTS):
        # Random whole-step offsets for x, y, and z.
        offsets = rng.integers(
            -timestep,
            timestep + 1,
            size=3,
        )

        # Each action moves along one axis.
        actions_required = int(np.abs(offsets).sum())
        if actions_required > timestep:
            continue

        position = initial_position + movement_step_m * offsets

        # The scene checks boundaries, altitude, and building clearance.
        if scene.is_valid_uav_position(position):
            return position, actions_required

    raise RuntimeError(
        f"Could not sample a valid UAV position "
        f"within {timestep} moves after "
        f"{MAXIMUM_POSITION_ATTEMPTS} attempts."
    )


def state_fields(number_of_users: int) -> list[str]:
    fields = [
        "state_id",
        "scenario_id",
        "configuration",
        "timestep",
        "time_s",
        "initial_uav_x",
        "initial_uav_y",
        "initial_uav_z",
        "uav_x",
        "uav_y",
        "uav_z",
        "uav_actions_required",
    ]
    for user_id in range(number_of_users):
        fields.extend(
            [
                f"user_{user_id}_x",
                f"user_{user_id}_y",
                f"user_{user_id}_z",
            ]
        )
    return fields


def generate_states(
    dataset: ScenarioDataset,
    scene: UAVScene,
    settings: ProjectConfig,
) -> list[dict]:
    rng = np.random.default_rng(settings.seed)
    selected = select_scenarios(group_scenarios(dataset), rng)
    rows: list[dict] = []

    for state_index, (configuration, scenario_id) in enumerate(
        tqdm(selected, desc="Selecting states", unit="state")
    ):
        manager = dataset.create_manager(scenario_id)
        initial_users = manager.positions.copy()
        scene.set_user_positions(initial_users)
        scene.reset_uav()
        initial_uav = np.asarray(
            scene.get_uav_position(),
            dtype=float,
        )

        timestep = int(rng.integers(0, settings.maximum_steps))
        user_positions = manager.advance(timestep * settings.time_step_s)
        uav_position, actions_required = sample_reachable_uav_position(
            scene=scene,
            initial_position=initial_uav,
            timestep=timestep,
            movement_step_m=float(settings.uav["movement_step_m"]),
            rng=rng,
        )

        row = {
            "state_id": f"state_{state_index:03d}",
            "scenario_id": scenario_id,
            "configuration": configuration,
            "timestep": timestep,
            "time_s": timestep * settings.time_step_s,
            "initial_uav_x": initial_uav[0],
            "initial_uav_y": initial_uav[1],
            "initial_uav_z": initial_uav[2],
            "uav_x": uav_position[0],
            "uav_y": uav_position[1],
            "uav_z": uav_position[2],
            "uav_actions_required": actions_required,
        }
        for user_id, position in enumerate(user_positions):
            row[f"user_{user_id}_x"] = float(position[0])
            row[f"user_{user_id}_y"] = float(position[1])
            row[f"user_{user_id}_z"] = float(position[2])
        rows.append(row)

    return rows


def validate_states(
    rows: list[dict],
    scene: UAVScene,
    settings: ProjectConfig,
) -> None:
    if len(rows) != NUMBER_OF_STATES:
        raise RuntimeError(
            f"Expected {NUMBER_OF_STATES} states, found {len(rows)}."
        )

    state_ids = [row["state_id"] for row in rows]
    scenario_ids = [row["scenario_id"] for row in rows]
    if len(set(state_ids)) != len(rows):
        raise RuntimeError("Selected states contain duplicate state IDs.")
    if len(set(scenario_ids)) != len(rows):
        raise RuntimeError("Selected states contain duplicate scenarios.")

    counts: dict[str, int] = {}
    for row in rows:
        configuration = row["configuration"]
        counts[configuration] = counts.get(configuration, 0) + 1
        timestep = int(row["timestep"])
        actions_required = int(row["uav_actions_required"])
        if not 0 <= timestep < settings.maximum_steps:
            raise RuntimeError(f"Invalid timestep in {row['state_id']}.")
        if actions_required > timestep:
            raise RuntimeError(f"Unreachable UAV state: {row['state_id']}.")
        position = [
            float(row["uav_x"]),
            float(row["uav_y"]),
            float(row["uav_z"]),
        ]
        if not scene.is_valid_uav_position(position):
            raise RuntimeError(f"Invalid UAV state: {row['state_id']}.")

    if len(counts) != 7 or sorted(counts.values()) != [14] * 5 + [15] * 2:
        raise RuntimeError(f"Unbalanced configuration counts: {counts}")


def create_channels(
    scene: UAVScene,
    settings: ProjectConfig,
) -> dict[int, SionnaChannel]:
    channels = {}
    for depth in DEPTHS:
        ray_config = dict(settings.ray_tracing)
        ray_config["max_depth"] = depth
        channels[depth] = SionnaChannel(
            scene=scene.scene,
            receivers=scene.users,
            seed=settings.seed,
            **settings.communication,
            **ray_config,
        )
    return channels


def positions_from_state(
    row: dict,
    number_of_users: int,
) -> tuple[list[float], list[list[float]]]:
    uav_position = [
        float(row["uav_x"]),
        float(row["uav_y"]),
        float(row["uav_z"]),
    ]
    user_positions = [
        [
            float(row[f"user_{user_id}_x"]),
            float(row[f"user_{user_id}_y"]),
            float(row[f"user_{user_id}_z"]),
        ]
        for user_id in range(number_of_users)
    ]
    return uav_position, user_positions


def update_missed_links(rows: list[dict], number_of_users: int) -> None:
    """Set 1/0 per link; leave blank until its depth-7 reference is available."""
    threshold = CONNECTION_THRESHOLD_MBPS / number_of_users
    reference = {
        (row["state_id"], int(row["user_id"])): float(row["service_mbps"])
        for row in rows if int(row["depth"]) == REFERENCE_DEPTH
    }
    for row in rows:
        reference_service = reference.get((row["state_id"], int(row["user_id"])))
        row["missed_link"] = "" if reference_service is None else int(
            reference_service > threshold
            and float(row["service_mbps"]) <= threshold
        )


def load_complete_results(
    path: Path,
    number_of_users: int,
) -> tuple[list[dict], set[tuple[str, int]]]:
    if not path.exists():
        return [], set()

    rows = read_csv(path)
    if rows and set(rows[0]) != set(RAW_FIELDS):
        raise RuntimeError("Saved results use different columns. Use a fresh output directory.")
    grouped: dict[tuple[str, int], list[dict]] = {}
    for row in rows:
        key = (row["state_id"], int(row["depth"]))
        grouped.setdefault(key, []).append(row)

    completed = set()
    for key, group in grouped.items():
        user_ids = [int(row["user_id"]) for row in group]
        if len(group) != number_of_users or set(user_ids) != set(
            range(number_of_users)
        ):
            raise RuntimeError(f"Incomplete or duplicate result: {key}")
        completed.add(key)
    return rows, completed


def evaluate_states(
    states: list[dict],
    scene: UAVScene,
    channels: dict[int, SionnaChannel],
    settings: ProjectConfig,
    demands: dict[str, np.ndarray],
    output_path: Path,
    limit: int | None,
) -> None:
    all_rows, completed = load_complete_results(
        output_path,
        settings.number_of_users,
    )

    selected_states = states if limit is None else states[:limit]
    pending = [
        (state, depth)
        for state in selected_states
        for depth in DEPTHS
        if (state["state_id"], depth) not in completed
    ]

    if pending:
        first_uav, first_users = positions_from_state(
            pending[0][0], settings.number_of_users
        )
        scene.set_user_positions(first_users)
        if not scene.move_uav(first_uav):
            raise RuntimeError("The warm-up UAV state is invalid.")
        for channel in channels.values():
            channel.evaluate()

    progress = tqdm(pending, desc="Evaluating depths", unit="evaluation")
    for state, depth in progress:
        uav_position, user_positions = positions_from_state(
            state,
            settings.number_of_users,
        )
        scene.set_user_positions(user_positions)
        if not scene.move_uav(uav_position):
            raise RuntimeError(f"Invalid saved state: {state['state_id']}")

        start = time.perf_counter()
        metrics = channels[depth].evaluate()
        runtime = time.perf_counter() - start
        if len(metrics) != settings.number_of_users:
            raise RuntimeError("Channel returned the wrong number of links.")

        new_rows = []
        for user_id, metric in enumerate(metrics):
            rate_mbps = float(metric.rate_bps / 1e6)
            if not np.isfinite(rate_mbps) or rate_mbps < 0:
                raise RuntimeError(
                    f"Invalid rate for {state['state_id']}, depth {depth}."
                )
            service_mbps = rate_mbps / settings.number_of_users
            demand_mbps = float(demands[state["scenario_id"]][user_id])
            new_rows.append(
                {
                    "state_id": state["state_id"],
                    "scenario_id": state["scenario_id"],
                    "configuration": state["configuration"],
                    "timestep": state["timestep"],
                    "depth": depth,
                    "user_id": user_id,
                    "service_mbps": service_mbps,
                    "demand_mbps": demand_mbps,
                    "satisfaction": min(service_mbps / demand_mbps, 1.0),
                    "evaluation_runtime_seconds": runtime,
                }
            )

        all_rows.extend(new_rows)
        update_missed_links(all_rows, settings.number_of_users)
        write_csv_atomic(output_path, RAW_FIELDS, all_rows)
        progress.set_postfix(
            state=state["state_id"],
            depth=depth,
            seconds=f"{runtime:.3f}",
        )



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--select-only",
        action="store_true",
        help="Generate and validate the 100 states without ray tracing.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N states for a smoke test.",
    )
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= NUMBER_OF_STATES:
        parser.error(f"--limit must be between 1 and {NUMBER_OF_STATES}.")

    settings = ProjectConfig()
    if settings.maximum_steps != 300:
        raise RuntimeError(
            f"This experiment requires 300 steps; found {settings.maximum_steps}."
        )
    if settings.number_of_users != 6:
        raise RuntimeError(
            f"This experiment requires six users; found {settings.number_of_users}."
        )

    output_directory = (
        settings.path(settings.experiment["output_root"])
        / "channel_validation"
        / "final_300step_six_user_depth_sweep"
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    state_path = output_directory / "selected_states.csv"

    network = MobilityNetwork.from_csv(settings.mobility_routes_path)
    dataset = ScenarioDataset(
        csv_path=settings.scenario_csv("train"),
        network=network,
        expected_users=settings.number_of_users,
        demands_path=settings.demands_csv("train"),
    )
    first_manager = dataset.create_manager(dataset.scenario_ids[0])
    scene = UAVScene(
        scene_path=settings.path(settings.scene["path"]),
        frequency_hz=settings.scene["frequency_hz"],
        initial_altitude_m=settings.uav["initial_altitude_m"],
        user_positions=first_manager.positions.tolist(),
        building_bounds_path=settings.path(
            settings.scene["building_bounds_path"]
        ),
        minimum_altitude_m=settings.uav["minimum_altitude_m"],
        maximum_altitude_m=settings.uav["maximum_altitude_m"],
        horizontal_clearance_m=settings.uav["horizontal_clearance_m"],
        vertical_clearance_m=settings.uav["vertical_clearance_m"],
    )
    scene.load()

    if state_path.exists():
        states = read_csv(state_path)
    else:
        states = generate_states(dataset, scene, settings)
        write_csv_atomic(
            state_path,
            state_fields(settings.number_of_users),
            states,
        )
    validate_states(states, scene, settings)

    manifest = {
        "purpose": "ray_depth_selection_before_final_demand_calibration",
        "split": "train",
        "seed": settings.seed,
        "states": NUMBER_OF_STATES,
        "steps": settings.maximum_steps,
        "time_step_s": settings.time_step_s,
        "users_per_state": settings.number_of_users,
        "depths": list(DEPTHS),
        "reference_depth": REFERENCE_DEPTH,
        "connection_threshold_mbps": CONNECTION_THRESHOLD_MBPS,
        "raw_fields": RAW_FIELDS,
        "resource_sharing": "equal_airtime",
        "demands_sha256": sha256(settings.demands_csv("train").read_bytes()).hexdigest(),
        "state_selection": (
            "balanced_by_configuration; one scenario and one timestep per "
            "state; uniform grid endpoint within the axis-movement budget; "
            "scene validates endpoints; intermediate route positions are not checked"
        ),
        "scene": settings.scene,
        "uav": settings.uav,
        "communication": settings.communication,
        "propagation": {
            key: value
            for key, value in settings.ray_tracing.items()
            if key != "max_depth"
        },
    }
    manifest_path = output_directory / "manifest.yaml"
    if manifest_path.exists():
        previous = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        if previous != manifest:
            raise RuntimeError(
                "The saved experiment settings differ from the current settings."
            )
    else:
        manifest_path.write_text(
            yaml.safe_dump(manifest, sort_keys=False),
            encoding="utf-8",
        )

    counts = pd.Series(
        [row["configuration"] for row in states]
    ).value_counts().sort_index()
    print("Selected states by configuration:")
    print(counts.to_string())
    print(f"Saved states: {state_path}")

    if args.select_only:
        return

    channels = create_channels(scene, settings)
    raw_path = output_directory / "raw_results.csv"
    evaluate_states(
        states=states,
        scene=scene,
        channels=channels,
        settings=settings,
        demands=dataset.demands,
        output_path=raw_path,
        limit=args.limit,
    )
    print(f"Raw results: {raw_path}")


if __name__ == "__main__":
    main()
