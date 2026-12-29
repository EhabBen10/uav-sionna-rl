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


DTYPES = {
    "states": np.float32,
    "actions": np.int64,
    "rewards": np.float32,
    "next_states": np.float32,
    "dones": bool,
    "masks": bool,
    "next_masks": bool,
    "scenario_ids": str,
    "action_scores": np.float64,
}


def rows_to_arrays(rows):
    return {
        key: np.asarray(rows[key], dtype=dtype)
        for key, dtype in DTYPES.items()
    }


def save_progress(rows, output_path):
    temporary_path = output_path.with_suffix(".npz.tmp")

    with temporary_path.open("wb") as file:
        np.savez_compressed(file, **rows_to_arrays(rows))

    # Replace the previous checkpoint only after writing succeeds.
    temporary_path.replace(output_path)

    print(
        f"Saved checkpoint: {len(rows['actions'])} transitions",
        flush=True,
    )


def collect_greedy_demonstrations(
    env,
    seed,
    output_path,
    save_every=50,
):
    rows = {key: [] for key in DTYPES}
    scenario_ids = list(env.scenarios.scenario_ids)
    completed = set()

    # Restore previously saved transitions.
    if output_path.exists():
        with np.load(output_path, allow_pickle=False) as saved:
            count = len(saved["actions"])

            for key in DTYPES:
                if len(saved[key]) != count:
                    raise ValueError(
                        f"Inconsistent saved array length: {key}"
                    )

            expected_state_shape = (
                count, env.observation_space.shape[0]
            )
            expected_mask_shape = (
                count, env.action_space.n
            )

            for key in ("states", "next_states"):
                if saved[key].shape != expected_state_shape:
                    raise ValueError(
                        f"Saved {key} has incompatible dimensions."
                    )

            for key in ("masks", "next_masks", "action_scores"):
                if saved[key].shape != expected_mask_shape:
                    raise ValueError(
                        f"Saved {key} has incompatible dimensions."
                    )

            saved_ids, counts = np.unique(
                saved["scenario_ids"],
                return_counts=True,
            )

            if np.any(counts != env.max_steps):
                raise ValueError(
                    "The saved dataset contains incomplete scenarios."
                )

            completed = set(saved_ids.tolist())

            if not completed.issubset(set(scenario_ids)):
                raise ValueError(
                    "Saved scenarios do not match this training set."
                )

            rows = {
                key: list(saved[key].copy())
                for key in DTYPES
            }

        print(
            f"Resuming: {len(completed)} scenarios already saved "
            f"| transitions={len(rows['actions'])}",
            flush=True,
        )

    scenarios_since_save = 0

    for index, scenario_id in enumerate(scenario_ids):
        if scenario_id in completed:
            continue

        # Keep the original scenario index when resuming.
        state, _ = env.reset(
            seed=seed + index,
            options={"scenario_id": scenario_id},
        )
        done = False

        while not done:
            saved_state = state.copy()
            mask = env.get_action_mask().copy()

            action, _, _, action_scores = choose_greedy_action(
                env,
                env.user_demands_mbps,
                return_scores=True
            )

            # Every valid action must have a score; invalid actions must remain NaN.
            if not np.array_equal(np.isfinite(action_scores), mask):
                raise RuntimeError("Expert scores do not match the action mask.")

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
            rows["action_scores"].append(action_scores.copy())

            state = next_state

        completed.add(scenario_id)
        scenarios_since_save += 1

        print(
            f"Greedy collection: {len(completed)}/{len(scenario_ids)} "
            f"| transitions={len(rows['actions'])}",
            flush=True,
        )

        if (
            scenarios_since_save >= save_every
            or len(completed) == len(scenario_ids)
        ):
            save_progress(rows, output_path)
            scenarios_since_save = 0

    return rows_to_arrays(rows)


def main() -> None:
    settings = ProjectConfig()

    output_directory = (
        settings.experiment_directory / "pretraining_data"
    )
    output_directory.mkdir(parents=True, exist_ok=True)

    observation_name = (
        "with_future"
        if settings.future_position_horizons_s
        else "no_future"
    )

    output_path = (
       output_directory / f"greedy_train_{observation_name}_all_scores.npz"
    )
    config_path = output_path.with_suffix(".yaml")

    # Save configuration before collection and check it on resume.
    if config_path.exists():
        saved_config = yaml.safe_load(
            config_path.read_text(encoding="utf-8")
        )

        if saved_config != settings.raw:
            raise ValueError(
                "Configuration changed since collection started. "
                "Restore the original configuration or use "
                "a new output location."
            )
    else:
        if output_path.exists():
            raise ValueError(
                "A dataset exists without its configuration file."
            )

        config_path.write_text(
            yaml.safe_dump(
                settings.raw,
                sort_keys=False,
                allow_unicode=True,
            ),
            encoding="utf-8",
        )

    random.seed(settings.seed)
    np.random.seed(settings.seed)
    torch.manual_seed(settings.seed)

    network = MobilityNetwork.from_csv(
        settings.mobility_routes_path
    )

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
        f"Expected transitions: {expected_count}\n"
        f"Observation size: {env.observation_space.shape[0]}\n"
        f"Output: {output_path}",
        flush=True,
    )

    demonstrations = collect_greedy_demonstrations(
        env=env,
        seed=settings.seed,
        output_path=output_path,
        save_every=50,
    )

    actual_count = len(demonstrations["actions"])

    if actual_count != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} transitions, "
            f"but collected {actual_count}."
        )

    print(
        f"\nCollection complete: {actual_count} transitions.\n"
        f"States shape: {demonstrations['states'].shape}\n"
        f"Dataset: {output_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
