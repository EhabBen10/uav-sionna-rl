from pathlib import Path
import sys
import numpy as np
import torch
import random
import argparse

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

def prefill_greedy_replay(agent, trainer, settings, train_scenario_ids):
    options = settings.training.get("greedy_prefill", {})

    if not options.get("enabled", False):
        return 0

    path = settings.path(options["path"])
    requested = options["max_transitions"]

    if type(requested) is not int or requested <= 0:
        raise ValueError("max_transitions must be a positive integer.")

    if len(agent.replay_memory) != 0:
        raise ValueError("Prefill should run once, on empty replay memory.")

    required = (
        "states", "actions", "rewards", "next_states",
        "dones", "masks", "next_masks", "scenario_ids",
    )

    with np.load(path, allow_pickle=False) as archive:
        missing = set(required) - set(archive.files)
        if missing:
            raise ValueError(f"Missing dataset fields: {sorted(missing)}")

        data = {key: archive[key] for key in required}

    total = len(data["actions"])
    if total == 0:
        raise ValueError("The greedy dataset is empty.")

    expected_shapes = {
        "states": (total, agent.observation_size),
        "next_states": (total, agent.observation_size),
        "actions": (total,),
        "rewards": (total,),
        "dones": (total,),
        "masks": (total, agent.num_actions),
        "next_masks": (total, agent.num_actions),
        "scenario_ids": (total,),
    }

    for key, shape in expected_shapes.items():
        if data[key].shape != shape:
            raise ValueError(f"{key}: expected shape {shape}, got {data[key].shape}")

    for key in ("states", "next_states", "rewards"):
        if not np.isfinite(data[key]).all():
            raise ValueError(f"{key} contains non-finite values.")

    for key in ("dones", "masks", "next_masks"):
        if data[key].dtype != np.bool_:
            raise ValueError(f"{key} must contain booleans.")

    actions = data["actions"]
    if not np.issubdtype(actions.dtype, np.integer):
        raise ValueError("Actions must be integers.")

    if np.any((actions < 0) | (actions >= agent.num_actions)):
        raise ValueError("Dataset contains out-of-range actions.")

    if not data["masks"][np.arange(total), actions].all():
        raise ValueError("Dataset contains actions forbidden by their masks.")

    if not data["next_masks"].any(axis=1).all():
        raise ValueError("A next-action mask has no valid actions.")

    allowed_ids = {str(s) for s in train_scenario_ids}
    saved_ids = set(data["scenario_ids"].astype(str))
    if not saved_ids.issubset(allowed_ids):
        raise ValueError("Dataset contains scenario IDs outside the training set.")

    count = min(requested, total, agent.replay_memory_size)
    rng = np.random.default_rng(settings.seed)
    indices = rng.choice(total, size=count, replace=False)

    for i in indices:
        agent.store_transition(
            state=data["states"][i].copy(),
            action=int(actions[i]),
            reward=float(data["rewards"][i]),
            next_state=data["next_states"][i].copy(),
            done=bool(data["dones"][i]),
            next_action_mask=(
                data["next_masks"][i]
                if trainer.action_masking
                else None
            ),
        )

    print(f"Loaded {count} greedy transitions from {path}", flush=True)
    return count

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "baseline.yaml",
    )
    args = parser.parse_args()
    settings = ProjectConfig(args.config)
    config = settings.raw
    seed = settings.seed

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    scene_config = settings.scene
    uav_config = settings.uav
    communication_config = settings.communication
    ray_tracing_config = settings.ray_tracing
    training_config = settings.training

    scene_path = settings.path(scene_config["path"])
    validation_scenarios_per_configuration = training_config.get(
        "validation_scenarios_per_configuration", 2
    )
    if (
        type(validation_scenarios_per_configuration) is not int
        or validation_scenarios_per_configuration < 1
    ):
        raise ValueError(
            "training.validation_scenarios_per_configuration "
            "must be a positive integer."
        )
    building_bounds_path = settings.path(
        scene_config["building_bounds_path"]
    )

    network = MobilityNetwork.from_csv(
        settings.mobility_routes_path
    )

    datasets = {
        split: ScenarioDataset(
            csv_path=settings.scenario_csv(split),
            network=network,
            expected_users=settings.number_of_users,
            demands_path=settings.demands_csv(split),
        )
        for split in ("train", "validation", "test")
    }

    if settings.selected_user_index is not None:
        datasets = {
            split: SingleUserDataset(
                original=dataset,
                user_index=settings.selected_user_index,
                preserve_original_uav_start=(
                    settings.preserve_original_uav_start
                ),
            )
            for split, dataset in datasets.items()
        }

    initial_manager = datasets["train"].create_manager(
        datasets["train"].scenario_ids[0]
    )

    print(
        f"Source users: {settings.number_of_users}; "
        f"active users: {datasets['train'].number_of_users}; "
        f"selected original user: {settings.selected_user_index}; "
        f"preserve original UAV start: "
        f"{settings.preserve_original_uav_start}"
    )

    # 1. Scene
    uav_scene = UAVScene(
        scene_path=scene_path,
        frequency_hz=scene_config["frequency_hz"],
        initial_altitude_m=uav_config["initial_altitude_m"],
        user_positions=initial_manager.positions.tolist(),
        building_bounds_path=building_bounds_path,
        minimum_altitude_m=uav_config["minimum_altitude_m"],
        maximum_altitude_m=uav_config["maximum_altitude_m"],
        horizontal_clearance_m=uav_config["horizontal_clearance_m"],
        vertical_clearance_m=uav_config["vertical_clearance_m"],
    )

    uav_scene.load()

    # 2. Channel
    channel = SionnaChannel(
        scene=uav_scene.scene,
        receivers=uav_scene.users,
        transmit_power_dbm=communication_config["transmit_power_dbm"],
        bandwidth_hz=communication_config["bandwidth_hz"],
        temperature_k=communication_config["temperature_k"],
        noise_figure_db=communication_config["noise_figure_db"],
        num_subcarriers=communication_config["num_subcarriers"],
        max_depth=ray_tracing_config["max_depth"],
        los=ray_tracing_config["los"],
        specular_reflection=ray_tracing_config[
            "specular_reflection"
        ],
        diffuse_reflection=ray_tracing_config[
            "diffuse_reflection"
        ],
        refraction=ray_tracing_config["refraction"],
        samples_per_src=ray_tracing_config["samples_per_src"],
        max_num_paths_per_src=ray_tracing_config[
            "max_num_paths_per_src"
        ],
    )

    # 3. Environment
    validation_env = UAVPositioningEnv(
        uav_scene=uav_scene,
        channel=channel,
        scenarios=datasets["validation"],
        movement_step=uav_config["movement_step_m"],
        max_steps=settings.maximum_steps,
        time_step_s=settings.time_step_s,
        demand_minimum_mbps=settings.demand_minimum_mbps,
        demand_maximum_mbps=settings.demand_maximum_mbps,
        airtime_divisor=settings.airtime_divisor,
        future_position_horizons_s=settings.future_position_horizons_s,
    )

    # Training environment
    env = UAVPositioningEnv(
        uav_scene=uav_scene,
        channel=channel,
        scenarios=datasets["train"],
        movement_step=uav_config["movement_step_m"],
        max_steps=settings.maximum_steps,
        time_step_s=settings.time_step_s,
        demand_minimum_mbps=settings.demand_minimum_mbps,
        demand_maximum_mbps=settings.demand_maximum_mbps,
        airtime_divisor=settings.airtime_divisor,
        future_position_horizons_s=settings.future_position_horizons_s,
    )

    print(
        f"Observation size: {env.observation_space.shape[0]} | "
        f"Future position horizons (s): {settings.future_position_horizons_s or 'off'}",
        flush=True,
    )

    agent = DQNAgent(
        observation_size=env.observation_space.shape[0],
        num_actions=env.action_space.n,
        learning_rate=training_config["learning_rate"],
        discount_factor=training_config["discount_factor"],
        epsilon_start=training_config["epsilon_start"],
        epsilon_min=training_config["epsilon_min"],
        epsilon_decay=training_config["epsilon_decay"],
        replay_memory_size=training_config["replay_memory_size"],
        mini_batch_size=training_config["batch_size"],
        target_sync_rate=training_config["target_sync_rate"],
        hidden_layers=training_config.get("hidden_layers", 1),
        double_dqn=training_config.get("double_dqn", False)
    )

    trainer = DQNTrainer(
        env=env,
        agent=agent,
        num_episodes=training_config["episodes"],
        action_masking=training_config.get("action_masking", False),
        seed=settings.seed,
        replay_warmup_size=training_config["replay_warmup"]
    )

    # loaded = prefill_greedy_replay(
    # agent=agent,
    # trainer=trainer,
    # settings=settings,
    # train_scenario_ids=datasets["train"].scenario_ids,
    # )

    # training_config["greedy_prefill_loaded"] = loaded

    experiment = ExperimentManager(
        output_root=settings.dqn_directory.parent,
        run_name=settings.experiment_id,
    )
    experiment.create_run_directory()
    experiment.save_config(config)

    validation_scenarios_by_configuration = {}

    for scenario_id in datasets["validation"].scenario_ids:
        movers = datasets["validation"].scenarios[scenario_id]

        group_configuration = "+".join(
            str(size)
            for size in sorted(
                mover["number_of_users"] for mover in movers
            )
        )

        validation_scenarios_by_configuration.setdefault(
            group_configuration,
            [],
        ).append(scenario_id)

    expected_configuration_count = len(
        config["mobility_generation"]["group_configurations"]
    )

    if (
        len(validation_scenarios_by_configuration)
        != expected_configuration_count
    ):
        raise ValueError(
            f"Expected {expected_configuration_count} validation "
            "configurations, found "
            f"{len(validation_scenarios_by_configuration)}."
        )

    # Select this subset once and reuse it at every checkpoint so that
    # validation scores remain directly comparable.
    validation_rng = random.Random(seed)
    selected_validation_scenario_ids = []
    validation_subset_rows = []

    for group_configuration in sorted(
        validation_scenarios_by_configuration
    ):
        scenario_ids = validation_scenarios_by_configuration[
            group_configuration
        ].copy()
        validation_rng.shuffle(scenario_ids)

        if len(scenario_ids) < validation_scenarios_per_configuration:
            raise ValueError(
                f"Validation configuration {group_configuration} "
                "contains fewer than two scenarios."
            )

        for scenario_id in scenario_ids[:validation_scenarios_per_configuration]:
            selected_validation_scenario_ids.append(scenario_id)
            validation_subset_rows.append({
                "scenario_id": scenario_id,
                "group_configuration": group_configuration,
            })

    experiment.append_csv_rows(
        "validation_subset.csv",
        validation_subset_rows,
    )

    print(
        "Fixed validation subset: "
        f"{len(selected_validation_scenario_ids)} scenarios"
    )
    for row in validation_subset_rows:
        print(
            f"  {row['scenario_id']} | "
            f"configuration={row['group_configuration']}"
        )

    validation_interval = 100
    best_validation_score = -float("inf")

    def on_episode_end(training_metrics: dict) -> None:
        nonlocal best_validation_score

        # Save every training episode immediately.
        experiment.append_training_metrics(training_metrics)
        experiment.append_csv_rows(
        "training_diagnostics.csv",
        [{
            "episode": training_metrics["episode"],
            **agent.get_diagnostics(),
        }],
)

        episode = training_metrics["episode"]

        if (
            episode % validation_interval != 0
            and episode != trainer.num_episodes
        ):
            return

        checkpoint_file = f"checkpoint_episode_{episode:04d}.pt"

        checkpoint_metadata = {
            "training_episode": episode,
            "total_training_steps": (
                training_metrics["total_training_steps"]
            ),
            "checkpoint_file": checkpoint_file,
        }

        checkpoint_state = agent.get_checkpoint_state()
        checkpoint_state.update(checkpoint_metadata)

        experiment.save_checkpoint(
            checkpoint_state,
            filename=checkpoint_file,
        )

        scenario_summaries = []
        all_decision_times = []

        scenario_ids = selected_validation_scenario_ids

        print(
            f"\nValidation after training episode {episode}: "
            f"{len(scenario_ids)} scenarios"
        )

        for evaluation_episode, scenario_id in enumerate(
            scenario_ids,
            start=1,
        ):
            result = trainer.evaluate(
                env=validation_env,
                scenario_id=scenario_id,
            )

            summary = {
                **checkpoint_metadata,
                "evaluation_episode": evaluation_episode,
                **result["summary"],
            }

            scenario_summaries.append(summary)

            experiment.append_csv_rows(
                "validation_scenarios.csv",
                [summary],
            )

            trajectory_metadata = {
                **checkpoint_metadata,
                "evaluation_episode": evaluation_episode,
                "scenario_id": scenario_id,
                "group_configuration": summary["group_configuration"],
            }

            experiment.append_csv_rows(
                "validation_uav_trajectory.csv",
                [
                    {**trajectory_metadata, **row}
                    for row in result["uav_trajectory"]
                ],
            )

            experiment.append_csv_rows(
                "validation_user_trajectory.csv",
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
                f"  {evaluation_episode}/{len(scenario_ids)} | "
                f"{scenario_id} | "
                f"satisfaction={summary['mean_satisfaction']:.3f}"
            )

        checkpoint_summary = {
            **checkpoint_metadata,
            "scenario_count": len(scenario_summaries),
        }

        # Each scenario receives equal weight.
        for metric in (
            "total_reward",
            "mean_satisfaction",
            "fulfillment_fraction",
            "mean_timestep_minimum",
            "distance_traveled_m",
        ):
            checkpoint_summary[metric] = float(np.mean([
                row[metric] for row in scenario_summaries
            ]))

        # Pool individual decisions for the overall timing statistics.
        checkpoint_summary["mean_decision_time_ms"] = float(
            np.mean(all_decision_times)
        )
        checkpoint_summary["p95_decision_time_ms"] = float(
            np.percentile(all_decision_times, 95)
        )

        score = checkpoint_summary["mean_satisfaction"]
        is_best = score > best_validation_score
        checkpoint_summary["is_best_so_far"] = is_best

        experiment.append_csv_rows(
            "validation_checkpoints.csv",
            [checkpoint_summary],
        )

        if is_best:
            best_validation_score = score
            checkpoint_state["validation_mean_satisfaction"] = score

            experiment.save_checkpoint(
                checkpoint_state,
                filename="best_checkpoint.pt",
            )

        print(
            f"Validation mean satisfaction: {score:.3f} | "
            f"best so far: {best_validation_score:.3f}\n"
        )

    trainer.train(on_episode_end=on_episode_end)

    # Preserve the existing filename for the final training model.
    experiment.save_checkpoint(agent.get_checkpoint_state())


if __name__ == "__main__":
    main()
