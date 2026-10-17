"""Compare stationary and one-step greedy movement on training scenarios."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from uav_rl.channel import SionnaChannel
from uav_rl.environment import UAVPositioningEnv
from uav_rl.mobility import MobilityNetwork
from uav_rl.scenarios import ScenarioDataset
from uav_rl.scene import UAVScene
from uav_rl.configuration import ProjectConfig

def load_demands(path: Path, scenario_id: str, users: int) -> np.ndarray:
    values = {}

    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["scenario_id"] == scenario_id:
                user_id = int(row["user_id"])
                if user_id in values:
                    raise ValueError(f"Duplicate demand for user {user_id}")
                values[user_id] = float(row["demand_mbps"])

    if set(values) != set(range(users)):
        raise ValueError(
            f"{scenario_id}: expected demand IDs 0–{users - 1}"
        )

    demands = np.array(
        [values[user_id] for user_id in range(users)],
        dtype=float,
    )

    if not np.all(np.isfinite(demands)) or np.any(demands <= 0):
        raise ValueError("Demands must be positive and finite")

    return demands

def choose_greedy_action(env: UAVPositioningEnv, demands: np.ndarray, *, return_scores=False) -> tuple[int, float, int]:
    """Score feasible actions at currently observed user positions."""
    scene = env.uav_scene
    original = np.asarray(scene.get_uav_position(), dtype=float)

    # Invalid actions remain NaN. Always exclude them using the action mask.
    action_scores = np.full(len(env.ACTION_DIRECTIONS), np.nan, dtype=np.float64)

    best_action = 0
    best_score = -float("inf")
    evaluations = 0

    try: 
        for action, direction in enumerate(env.ACTION_DIRECTIONS):
            candidate = original + env.movement_step * direction

            if not scene.is_valid_uav_position(candidate):
                continue
            if not scene.move_uav(candidate.tolist()):
                raise RuntimeError("A feasiable candidate could not be set")

            capacities = np.array([metric.rate_bps / 1e6 for metric in env.channel.evaluate()], dtype=float,)
            evaluations += 1

            # equale airtime is applied exactly once. 
            service = capacities / env.num_users
            score = float(np.minimum(service / demands, 1.0).mean())

            if not np.isfinite(score):
                raise RuntimeError(
                    f"Non-finite score for action {action}: {score}"
                )

            action_scores[action] = score

            #strict comparison keeps action 0 ("stay") to stay if the other action does not gives improvments
            if score > best_score:
                best_action = action
                best_score = score
    finally: 
        if not scene.move_uav(original.tolist()):
            raise RuntimeError("Could not restore UAV position")

    if evaluations == 0:
        raise RuntimeError("No feasible actions were evaluated.")

    if return_scores:
        return best_action, best_score, evaluations, action_scores

    # Existing baseline scripts still receive their original three values.
    return best_action, best_score, evaluations

def make_environment(settings: ProjectConfig, dataset: ScenarioDataset) -> UAVPositioningEnv:
    scene_config = settings.scene
    uav_config = settings.uav
    first_manager = dataset.create_manager(dataset.scenario_ids[0])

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
        horizontal_clearance_m=uav_config[
            "horizontal_clearance_m"
        ],
        vertical_clearance_m=uav_config[
            "vertical_clearance_m"
        ],
    )
    scene.load()

    channel = SionnaChannel(
        scene=scene.scene,
        receivers=scene.users,
        **settings.communication,
        **settings.ray_tracing,
    )

    return UAVPositioningEnv(
        uav_scene=scene,
        channel=channel,
        scenarios=dataset,
        movement_step=uav_config["movement_step_m"],
        max_steps=settings.maximum_steps,
        time_step_s=settings.time_step_s,
        demand_minimum_mbps=settings.demand_minimum_mbps,
        demand_maximum_mbps=settings.demand_maximum_mbps,
        future_position_horizons_s=settings.future_position_horizons_s,
        user_velocity_enabled=settings.user_velocity_enabled,
        user_velocity_scale_mps=settings.user_velocity_scale_mps,
    )

def metrics_from_service(scenario_id: str,controller: str, step: int, user_id: int, service_mbps: float, demand_mbps: float, action: int,) -> dict:
    satisfaction = min(service_mbps / demand_mbps, 1.0)
    return {
        "scenario_id": scenario_id,
        "controller": controller,
        "step": step,
        "user_id": user_id,
        "action": action,
        "demand_mbps": demand_mbps,
        "service_mbps": service_mbps,
        "satisfaction": satisfaction,
        "fulfilled": int(service_mbps >= demand_mbps),
        "unmet_mbps": max(demand_mbps - service_mbps, 0.0),
    }

def summarize(rows: list[dict], time_step_s: float) -> dict:
    satisfaction = np.array(
        [row["satisfaction"] for row in rows]
    )
    fulfilled = np.array(
        [row["fulfilled"] for row in rows]
    )
    unmet = np.array(
        [row["unmet_mbps"] for row in rows]
    )

    minimum_by_step = {}
    all_fulfilled_by_step = {}

    for row in rows:
        step = row["step"]
        minimum_by_step[step] = min(
            minimum_by_step.get(step, 1.0),
            row["satisfaction"],
        )
        all_fulfilled_by_step[step] = (
            all_fulfilled_by_step.get(step, True)
            and bool(row["fulfilled"])
        )

    return {
        "mean_satisfaction": float(satisfaction.mean()),
        "mean_timestep_minimum": float(
            np.mean(list(minimum_by_step.values()))
        ),
        "fulfillment_fraction": float(fulfilled.mean()),
        "all_users_fulfilled_fraction": float(
            np.mean(list(all_fulfilled_by_step.values()))
        ),
        "unmet_Mbit": float(unmet.sum() * time_step_s),
    }

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario",
        default="train_0000",
        help="Training scenario ID for the pilot.",
    )
    args = parser.parse_args()


    settings = ProjectConfig()
    scenario_dir = settings.scenarios_directory

    network = MobilityNetwork.from_csv(
        settings.mobility_routes_path
    )
    dataset = ScenarioDataset(
        csv_path=settings.scenario_csv("train"),
        demands_path=settings.demands_csv("train"),
        network=network,
        expected_users=settings.number_of_users,
    )

    if args.scenario not in dataset.scenarios:
        parser.error(f"Unknown training scenario: {args.scenario}")

    demands = dataset.demands[args.scenario].copy()
    # Read stationary service for this exact training scenario.
    stationary = []
    stationary_path = (settings.calibration_directory / "user_service.csv")

    with stationary_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["scenario_id"] != args.scenario:
                continue

            user_id = int(row["user_id"])
            stationary.append(
                metrics_from_service(
                    scenario_id=args.scenario,
                    controller="stationary",
                    step=int(row["step"]),
                    user_id=user_id,
                    service_mbps=float(row["service_mbps"]),
                    demand_mbps=demands[user_id],
                    action=0,
                )
            )

    expected_rows = (
        settings.maximum_steps
        * settings.number_of_users
    )
    if len(stationary) != expected_rows:
        raise RuntimeError(
            f"Stationary recording has {len(stationary)} rows; "
            f"expected {expected_rows}"
        )

    env = make_environment(settings, dataset)
    env.reset(
        seed=settings.seed,
        options={"scenario_id": args.scenario},
    )

    greedy = []
    channel_evaluations = 0

    for _ in range(env.max_steps):
        action, predicted_score, evaluations = (
            choose_greedy_action(env, demands)
        )
        channel_evaluations += evaluations

        _, _, terminated, truncated, info = env.step(action)
        channel_evaluations += 1  # Actual post-action evaluation.

        if not info["movement_valid"]:
            raise RuntimeError("Greedy chose an invalid action")

        for user_id, service_mbps in enumerate(info["service_mbps"]):

            greedy.append(
                metrics_from_service(
                    scenario_id=args.scenario,
                    controller="greedy",
                    step=info["step"],
                    user_id=user_id,
                    service_mbps=service_mbps,
                    demand_mbps=demands[user_id],
                    action=action,
                )
            )

        print(
            f"step {info['step']:2d}: action={action}, "
            f"predicted satisfaction={predicted_score:.3f}",
            flush=True,
        )

        if terminated or truncated:
            break

    if len(greedy) != expected_rows:
        raise RuntimeError(
            f"Greedy recording has {len(greedy)} rows; "
            f"expected {expected_rows}"
        )

    output_dir = (settings.movement_pilot_directory / args.scenario)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = stationary + greedy
    output_path = output_dir / "user_results.csv"

    with output_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "scenario_id": args.scenario,
        "demand_mbps_by_user": demands.tolist(),
        "stationary": summarize(
            stationary, env.time_step_s
        ),
        "greedy": summarize(
            greedy, env.time_step_s
        ),
        "greedy_channel_evaluations": (
            channel_evaluations
        ),
        "greedy_rule": (
            "one-step mean satisfaction using current "
            "user positions"
        ),
    }

    (output_dir / "summary.yaml").write_text(
        yaml.safe_dump(summary, sort_keys=False),
        encoding="utf-8",
    )

    print(f"\nSaved results to {output_dir}")
    print(yaml.safe_dump(summary, sort_keys=False))


if __name__ == "__main__":
    main()
