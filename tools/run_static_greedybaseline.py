from pathlib import Path
import argparse
import hashlib
import io
import json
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
from uav_rl.scenarios import ScenarioDataset, SingleUserDataset
from uav_rl.configuration import ProjectConfig

from pilot_movement import choose_greedy_action, make_environment

METHOD = "dqn"  # "stationary", "greedy", or "dqn"; --method overrides this.
DQN_CHECKPOINT = (
    PROJECT_ROOT / "outputs" / "demand_300s_seed41" / "dqn"
    / "500ep_2layers_masked_lr0001_rm50k_10mstep" / "best_checkpoint.pt"
)


def stationary_action(env, state):
    return 0


def greedy_action(env, state):
    action, _, _ = choose_greedy_action(
        env,
        env.user_demands_mbps,
    )
    return action

def get_test_output(settings, method, split="test"):
    test_root = settings.experiment_directory / f"{split}_set"

    if method in ("greedy", "stationary"):
        return test_root / "baselines", method
    elif method == "dqn":
        return test_root, settings.experiment_id
    else:
        raise ValueError(f"Unknown method: {method}")



def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate stationary, greedy, or a saved DQN on a scenario split."
    )
    parser.add_argument("--method", choices=["stationary", "greedy", "dqn"], default=METHOD)
    parser.add_argument("--checkpoint", type=Path, default=DQN_CHECKPOINT)
    parser.add_argument("--config", type=Path, help="Configuration for stationary/greedy evaluation.")
    parser.add_argument("--split", choices=["train", "validation", "test"], default="validation")
    args = parser.parse_args()
    if args.method == "dqn" and args.config is not None:
        parser.error("DQN evaluation uses its checkpoint config; omit --config.")
    method = args.method

    checkpoint = None
    checkpoint_bytes = None
    checkpoint_path = args.checkpoint.expanduser().resolve()
    if method == "dqn":
        # Read once so a concurrently updated best checkpoint cannot change this run.
        checkpoint_bytes = checkpoint_path.read_bytes()
        checkpoint = torch.load(
            io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True,
        )
        settings = ProjectConfig(checkpoint_path.parent / "config.yaml")
        print(
            f"DQN checkpoint: {checkpoint_path}\n"
            f"Training episode: {checkpoint.get('training_episode', 'unknown')} | "
            f"Validation satisfaction: {checkpoint.get('validation_mean_satisfaction', 'unknown')}",
            flush=True,
        )
    else:
        settings = ProjectConfig(args.config) if args.config else ProjectConfig()

    selectors = {
        "stationary": stationary_action,
        "greedy": greedy_action,
        # None uses DQNTrainer's policy evaluation path (training=False).
        "dqn": None,
    }

    random.seed(settings.seed)
    np.random.seed(settings.seed)
    torch.manual_seed(settings.seed)

    # Load the requested split and its saved demands.
    network = MobilityNetwork.from_csv(
        settings.mobility_routes_path
    )

    test_dataset = ScenarioDataset(
        csv_path=settings.scenario_csv(args.split),
        demands_path=settings.demands_csv(args.split),
        network=network,
        expected_users=settings.number_of_users,
    )

    if settings.selected_user_index is not None:
        test_dataset = SingleUserDataset(
            test_dataset,
            settings.selected_user_index,
            settings.preserve_original_uav_start,
        )

    print(
        f"Split: {args.split} | active users: {test_dataset.number_of_users} | "
        f"airtime divisor: {settings.airtime_divisor if settings.airtime_divisor is not None else test_dataset.number_of_users}",
        flush=True,
    )
    scenario_ids = list(test_dataset.scenario_ids)

    output_root, run_name = get_test_output(settings, method, args.split)
    experiment = ExperimentManager(
        output_root=output_root,
        run_name=run_name,
    )
    experiment.create_run_directory()
    experiment.save_config(settings.raw)
    if checkpoint is not None:
        provenance = {
            "source_checkpoint": str(checkpoint_path),
            "sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
            "training_episode": checkpoint.get("training_episode"),
            "total_training_steps": checkpoint.get("total_training_steps"),
            "validation_mean_satisfaction": checkpoint.get("validation_mean_satisfaction"),
            "exploration_enabled": False,
            "action_masking": settings.training.get("action_masking", False),
        }
        (experiment.run_directory / "checkpoint_metadata.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8",
        )

    # Reuse the existing scene/channel/environment construction.
    test_env = make_environment(settings, test_dataset)

    agent = None
    if checkpoint is not None:
        training = settings.training
        agent = DQNAgent(
            observation_size=test_env.observation_space.shape[0],
            num_actions=test_env.action_space.n,
            learning_rate=training["learning_rate"],
            discount_factor=training["discount_factor"],
            epsilon_start=training["epsilon_start"],
            epsilon_min=training["epsilon_min"],
            epsilon_decay=training["epsilon_decay"],
            replay_memory_size=training["replay_memory_size"],
            mini_batch_size=training["batch_size"],
            target_sync_rate=training["target_sync_rate"],
            hidden_layers=training.get("hidden_layers", 1),
        )
        agent.load_checkpoint_state(checkpoint)

    trainer = DQNTrainer(
        env=test_env,
        agent=agent,
        num_episodes=len(scenario_ids),
        action_masking=settings.training.get("action_masking", False),
        seed=settings.seed,
    )

    scenario_summaries = []
    all_decision_times = []

    for evaluation_episode, scenario_id in enumerate(
        scenario_ids, start=1
    ):
        print(
            f"Evaluating {method}: "
            f"{evaluation_episode}/{len(scenario_ids)} | "
            f"{scenario_id}",
            flush=True,
        )

        result = trainer.evaluate(
            env=test_env,
            scenario_id=scenario_id,
            action_selector=selectors[method],
        )

        metadata = {
            "controller": method,
            "split": args.split,
            "evaluation_episode": evaluation_episode,
        }

        summary = {
            **metadata,
            **result["summary"],
        }
        scenario_summaries.append(summary)

        experiment.append_csv_rows(
            f"{args.split}_scenarios.csv",
            [summary],
        )

        trajectory_metadata = {
            **metadata,
            "scenario_id": scenario_id,
            "group_configuration": summary["group_configuration"],
        }

        experiment.append_csv_rows(
            f"{args.split}_uav_trajectory.csv",
            [
                {**trajectory_metadata, **row}
                for row in result["uav_trajectory"]
            ],
        )

        experiment.append_csv_rows(
            f"{args.split}_user_trajectory.csv",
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
        "controller": method,
        "split": args.split,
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
        f"{args.split}_summary.csv",
        [overall],
    )

    print(
        f"\nMean satisfaction: {overall['mean_satisfaction']:.3f} | "
        f"Demand met: {100 * overall['fulfillment_fraction']:.1f}% | "
        f"Mean UAV distance: {overall['distance_traveled_m']:.1f} m"
    )
    print(f"Results saved to: {experiment.run_directory}")

if __name__ == "__main__":
    main()
