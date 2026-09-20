from pathlib import Path
import sys
import numpy as np
import torch
import random

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SOURCE_ROOT))

from uav_rl.agent import DQNAgent
from uav_rl.channel import SionnaChannel
from uav_rl.environment import UAVPositioningEnv
from uav_rl.scene import UAVScene
from uav_rl.trainer import DQNTrainer
from uav_rl.experiment import ExperimentManager
from uav_rl.mobility import MobilityNetwork
from uav_rl.scenarios import ScenarioDataset
from uav_rl.configuration import ProjectConfig

from pilot_movement import choose_greedy_action, make_environment

METHOD = "stationary"  # Change to "greedy" for the other baseline.
def stationary_action(env, state):
    return 0


def greedy_action(env, state):
    action, _, _ = choose_greedy_action(
        env,
        env.user_demands_mbps,
    )
    return action


def main() -> None:
    settings = ProjectConfig()

    selectors = {
        "stationary": stationary_action,
        "greedy": greedy_action,
    }

    if METHOD not in selectors:
        raise ValueError("METHOD must be 'stationary' or 'greedy'.")

    random.seed(settings.seed)
    np.random.seed(settings.seed)
    torch.manual_seed(settings.seed)

    # Load only the test scenarios and their saved demands.
    network = MobilityNetwork.from_csv(
        settings.mobility_routes_path
    )

    test_dataset = ScenarioDataset(
        csv_path=settings.scenario_csv("test"),
        demands_path=settings.demands_csv("test"),
        network=network,
        expected_users=settings.number_of_users,
    )

    scenario_ids = list(test_dataset.scenario_ids)

    # Separate output directories for the two methods.
    experiment = ExperimentManager(
        output_root=(
            settings.experiment_directory
            / "baselines"
            / settings.experiment_id
        ),
        run_name=f"{METHOD}_test",
    )
    experiment.create_run_directory()
    experiment.save_config(settings.raw)

    # Reuse the existing scene/channel/environment construction.
    test_env = make_environment(settings, test_dataset)

    trainer = DQNTrainer(
        env=test_env,
        agent=None,
        num_episodes=len(scenario_ids),
        seed=settings.seed,
    )

    scenario_summaries = []
    all_decision_times = []

    for evaluation_episode, scenario_id in enumerate(
        scenario_ids, start=1
    ):
        print(
            f"Evaluating {METHOD}: "
            f"{evaluation_episode}/{len(scenario_ids)} | "
            f"{scenario_id}",
            flush=True,
        )

        result = trainer.evaluate(
            env=test_env,
            scenario_id=scenario_id,
            action_selector=selectors[METHOD],
        )

        metadata = {
            "controller": METHOD,
            "split": "test",
            "evaluation_episode": evaluation_episode,
        }

        summary = {
            **metadata,
            **result["summary"],
        }
        scenario_summaries.append(summary)

        experiment.append_csv_rows(
            "test_scenarios.csv",
            [summary],
        )

        trajectory_metadata = {
            **metadata,
            "scenario_id": scenario_id,
            "group_configuration": summary["group_configuration"],
        }

        experiment.append_csv_rows(
            "test_uav_trajectory.csv",
            [
                {**trajectory_metadata, **row}
                for row in result["uav_trajectory"]
            ],
        )

        experiment.append_csv_rows(
            "test_user_trajectory.csv",
            [
                {**trajectory_metadata, **row}
                for row in result["user_trajectory"]
            ],
        )

        all_decision_times.extend(
            row["decision_time_ms"]
            for row in result["uav_trajectory"]
            if row["decision_time_ms"] is not None
        )

        print(
            f"  reward={summary['total_reward']:.2f} | "
            f"satisfaction={summary['mean_satisfaction']:.3f}",
            flush=True,
        )

    overall = {
        "controller": METHOD,
        "split": "test",
        "scenario_count": len(scenario_summaries),
    }

    # Same equal-scenario weighting as the DQN evaluation.
    for metric in (
        "total_reward",
        "mean_satisfaction",
        "fulfillment_fraction",
        "mean_timestep_minimum",
        "distance_traveled_m",
    ):
        overall[metric] = float(np.mean([
            row[metric] for row in scenario_summaries
        ]))

    # Compute timing statistics from all individual decisions.
    overall["mean_decision_time_ms"] = float(
        np.mean(all_decision_times)
    )
    overall["p95_decision_time_ms"] = float(
        np.percentile(all_decision_times, 95)
    )

    experiment.append_csv_rows(
        "test_summary.csv",
        [overall],
    )

    print(f"\nResults saved to: {experiment.run_directory}")
    
if __name__ == "__main__":
    main()

