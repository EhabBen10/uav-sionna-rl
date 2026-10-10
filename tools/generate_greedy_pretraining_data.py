from pathlib import Path
import random
import sys

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from uav_rl.configuration import ProjectConfig
from uav_rl.mobility import MobilityNetwork
from uav_rl.scenarios import ScenarioDataset

from pilot_movement import choose_greedy_action, make_environment

def collect_greedy_demonstrations(env, seed):
    rows = {
        "states": [],
        "actions": [],
        "rewards": [],
        "next_states": [],
        "dones": [],
        "masks": [],
        "next_masks": [],
        "scenario_ids": [],
    }
    scenario_ids = list(env.scenarios.scenario_ids)

    for index, scenario_id in enumerate(scenario_ids):
        state, _ = env.reset(
            seed=seed + index,
            options={"scenario_id": scenario_id},
        )
        done = False

        while not done:
            # save the observation before taking the action.
            saved_state = state.copy()
            mask = env.get_action_mask().copy()

            action, _, _ = choose_greedy_action(
                env,
                env.user_demands_mbps,
            )
            next_state, reward, terminated, truncated, _ = (
                env.step(action)
            )
            done = terminated or truncated

            rows["states"].append(saved_state)
            rows["actions"].append(action)
            rows["rewards"].append(reward)
            rows["next_states"].append(next_state.copy())
            rows["dones"].append(done)
            rows["masks"].append(mask)
            rows["next_masks"].append(
                env.get_action_mask().copy()
            )
            rows["scenario_ids"].append(str(scenario_id))

            state = next_state

        print(
            f"Greedy collection: {index + 1}/{len(scenario_ids)} "
            f"| transitions={len(rows['actions'])}",
            flush=True,
        )
    return {
        "states": np.asarray(rows["states"], dtype=np.float32),
        "actions": np.asarray(rows["actions"], dtype=np.int64),
        "rewards": np.asarray(rows["rewards"], dtype=np.float32),
        "next_states": np.asarray(
            rows["next_states"], dtype=np.float32
        ),
        "dones": np.asarray(rows["dones"], dtype=bool),
        "masks": np.asarray(rows["masks"], dtype=bool),
        "next_masks": np.asarray(rows["next_masks"], dtype=bool),
        "scenario_ids": np.asarray(rows["scenario_ids"], dtype=str),
    }

def main() -> None:
    settings = ProjectConfig()

    # keep demonstrations separate from individuale DQN runs.
    output_directory = (settings.experiment_directory / "pretraining_data")


    observation_name = (
        "with_future"
        if settings.future_position_horizons_s
        else "no_future"
    )

    output_path = (
        output_directory / f"greedy_train_{observation_name}.npz"
    )
    config_path = output_path.with_suffix(".yaml")

    # Do not repeat collection if the completed dataset exists.
    if output_path.exists():
        print(
            f"Dataset already exists:\n{output_path}\n"
            "Skipping collection.",
            flush=True,
        )
        return

    random.seed(settings.seed)
    np.random.seed(settings.seed)
    torch.manual_seed(settings.seed)

    network = MobilityNetwork.from_csv(
        settings.mobility_routes_path
    )

    # Only use training scenarios and their demands.
    dataset = ScenarioDataset(
        csv_path=settings.scenario_csv("train"),
        demands_path=settings.demands_csv("train"),
        network=network,
        expected_users=settings.number_of_users,
    )
    if not dataset.scenario_ids:
        raise ValueError("No training scenarios were found.")

    env = make_environment(settings, dataset)

    expected_count = (
        len(dataset.scenario_ids) * settings.maximum_steps
    )
    print(
        f"Training scenarios: {len(dataset.scenario_ids)}\n"
        f"Steps per scenario: {settings.maximum_steps}\n"
        f"Expected transitions: {expected_count}\n"
        f"Observation size: {env.observation_space.shape[0]}\n"
        f"Output: {output_path}",
        flush=True,
    )
    demonstrations = collect_greedy_demonstrations(
        env=env,
        seed=settings.seed,
    )
    actual_count = len(demonstrations["actions"])

    if actual_count != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} transitions, "
            f"but collected {actual_count}."
        )

    output_directory.mkdir(parents=True, exist_ok=True)

    # Save the settings used to generate these demonstrations.
    with config_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(
            settings.raw,
            file,
            sort_keys=False,
            allow_unicode=True,
        )

    # Use a temporary name until the dataset is fully written.
    temporary_path = output_path.with_suffix(".npz.tmp")

    with temporary_path.open("wb") as file:
        np.savez_compressed(file, **demonstrations)

    temporary_path.replace(output_path)

    print(
        f"\nSaved {actual_count} transitions.\n"
        f"States shape: {demonstrations['states'].shape}\n"
        f"Dataset: {output_path}\n"
        f"Configuration: {config_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()