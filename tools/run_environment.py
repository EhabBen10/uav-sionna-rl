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



def main() -> None:
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    seed = int(config["training"]["seed"])

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    scene_config = config["scene"]
    uav_config = config["uav"]
    users_config = config["users"]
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

    run_name = experiment_config["run_name"]


    # 1. Scene
    uav_scene = UAVScene(
        scene_path=scene_path,
        frequency_hz=scene_config["frequency_hz"],
        initial_uav_position=uav_config["initial_position"],
        user_positions=users_config["positions"],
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
    env = UAVPositioningEnv(
        uav_scene=uav_scene,
        channel=channel,
        movement_step=uav_config["movement_step_m"],
        max_steps=environment_config["maximum_steps"],
    )

    # 4. Agent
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

    # 5. Trainer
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

    experiment.save_checkpoint(
        agent.get_checkpoint_state()
    )

    experiment.save_training_metrics(
        training_results
    )

    evaluation_results = trainer.evaluate()

    experiment.save_evaluation_trajectory(
        evaluation_results["trajectory"]
    )

    experiment.save_evaluation_summary(
        evaluation_results["summary"]
    )


    # Eval
    # checkpoint_state = experiment.load_checkpoint()

    # agent.load_checkpoint_state(
    #     checkpoint_state
    # )

    # # Evaluate without training or exploration.
    # evaluation_results = trainer.evaluate()


if __name__ == "__main__":
    main()