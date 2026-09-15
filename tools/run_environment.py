from pathlib import Path
import sys
import numpy as np
import torch
import yaml
import random

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SOURCE_ROOT))

CONFIG_PATH = PROJECT_ROOT / "config" / "baseline.yaml"

from uav_rl.agent import DQNAgent
from uav_rl.channel import SionnaChannel
from uav_rl.environment import UAVPositioningEnv
from uav_rl.scene import UAVScene
from uav_rl.trainer import DQNTrainer
from uav_rl.experiment import ExperimentManager
from uav_rl.mobility import MobilityNetwork
from uav_rl.scenarios import ScenarioDataset



def main() -> None:
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    seed = int(config["training"]["seed"])

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    scene_config = config["scene"]
    uav_config = config["uav"]
    mobility_config = config["mobility"]
    demand_config = config["demand"]
    communication_config = config["communication"]
    ray_tracing_config = config["ray_tracing"]
    environment_config = config["environment"]
    training_config = config["training"]
    experiment_config = config["experiment"]

    scene_path = PROJECT_ROOT / scene_config["path"]
    building_bounds_path = (
        PROJECT_ROOT / scene_config["building_bounds_path"]
    )

    output_root = (
        PROJECT_ROOT
        / experiment_config["output_root"]
    )

    network = MobilityNetwork.from_csv(
        PROJECT_ROOT / mobility_config["routes_path"]
    )

    scenarios_directory = (
        PROJECT_ROOT / mobility_config["scenarios_directory"]
    )

    datasets = {
        split: ScenarioDataset(
            csv_path=scenarios_directory / f"{split}.csv",
            network=network,
            expected_users=mobility_config["number_of_users"],
            demands_path=scenarios_directory / f"{split}_demands.csv",
        )
        for split in ("train", "validation", "test")
    }

    initial_manager = datasets["train"].create_manager(
        datasets["train"].scenario_ids[0]
    )

    run_name = experiment_config["run_name"]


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
    )

    # 3. Environment
    validation_env = UAVPositioningEnv(
        uav_scene=uav_scene,
        channel=channel,
        scenarios=datasets["validation"],
        movement_step=uav_config["movement_step_m"],
        max_steps=environment_config["maximum_steps"],
        time_step_s=mobility_config["time_step_s"],
        demand_minimum_mbps=demand_config["minimum_mbps"],
        demand_maximum_mbps=demand_config["maximum_mbps"],
    )

    # Training environment
    env = UAVPositioningEnv(
        uav_scene=uav_scene,
        channel=channel,
        scenarios=datasets["train"],
        movement_step=uav_config["movement_step_m"],
        max_steps=environment_config["maximum_steps"],
        time_step_s=mobility_config["time_step_s"],
        demand_minimum_mbps=demand_config["minimum_mbps"],
        demand_maximum_mbps=demand_config["maximum_mbps"],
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
    )

    trainer = DQNTrainer(
        env=env,
        agent=agent,
        num_episodes=training_config["episodes"],
        seed=training_config["seed"],
    )

    experiment = ExperimentManager(
        output_root=output_root,
        run_name=run_name,
    )
    experiment.create_run_directory()
    experiment.save_config(config)

    training_results = trainer.train()

    experiment.save_checkpoint(agent.get_checkpoint_state())
    experiment.save_training_metrics(training_results)

    validation_summaries = []

    for scenario_id in datasets["validation"].scenario_ids:
        result = trainer.evaluate(
            env=validation_env,
            scenario_id=scenario_id,
        )

        validation_summaries.append({
            "scenario_id": scenario_id,
            **result["summary"],
        })

    mean_rate = float(np.mean([
        result["average_rate_mbps"]
        for result in validation_summaries
    ]))
    mean_satisfaction = float(np.mean([
        result["mean_satisfaction"] for result in validation_summaries
    ]))

    print(f"Validation mean rate: {mean_rate:.2f} Mbps")
    print(f"Validation mean satisfaction: {mean_satisfaction:.3f}")

    experiment.save_evaluation_summary({
        "split": "validation",
        "average_rate_mbps": mean_rate,
        "mean_satisfaction": mean_satisfaction,
        "scenario_summaries": validation_summaries,
    })


if __name__ == "__main__":
    main()
