from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SOURCE_ROOT))

from uav_rl.channel import SionnaChannel
from uav_rl.configuration import ProjectConfig
from uav_rl.mobility import MobilityNetwork
from uav_rl.scene import UAVScene
from uav_rl.scenarios import ScenarioDataset


def test_channel_in_aarhus_scene_before_and_after_uav_move():
    settings = ProjectConfig()

    network = MobilityNetwork.from_csv(
        settings.mobility_routes_path
    )
    training_scenarios = ScenarioDataset(
        csv_path=settings.scenario_csv("train"),
        network=network,
        expected_users=settings.number_of_users,
    )
    initial_manager = training_scenarios.create_manager(
        training_scenarios.scenario_ids[0]
    )

    scene_config = settings.scene
    uav_config = settings.uav
    communication_config = settings.communication
    ray_tracing_config = settings.ray_tracing

    uav_scene = UAVScene(
        scene_path=settings.path(scene_config["path"]),
        frequency_hz=scene_config["frequency_hz"],
        initial_altitude_m=uav_config["initial_altitude_m"],
        user_positions=initial_manager.positions.tolist(),
        building_bounds_path=settings.path(
            scene_config["building_bounds_path"]
        ),
        minimum_altitude_m=uav_config["minimum_altitude_m"],
        maximum_altitude_m=uav_config["maximum_altitude_m"],
        horizontal_clearance_m=uav_config["horizontal_clearance_m"],
        vertical_clearance_m=uav_config["vertical_clearance_m"],
    )
    uav_scene.load()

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
        seed=settings.seed,
    )

    initial_metrics = channel.evaluate()
    assert_valid_metrics(initial_metrics, settings.number_of_users)

    target = [236.503, 80.089, 50.0]
    assert uav_scene.move_uav(target)
    np.testing.assert_allclose(
        uav_scene.get_uav_position(),
        target,
        rtol=0,
        atol=1e-5,
    )

    moved_metrics = channel.evaluate()
    assert_valid_metrics(moved_metrics, settings.number_of_users)


def assert_valid_metrics(metrics, expected_users):
    assert len(metrics) == expected_users

    for metric in metrics:
        assert np.isfinite(metric.rate_bps)
        assert metric.rate_bps >= 0.0
        assert not np.isnan(metric.received_power_dbm)
        assert not np.isnan(metric.snr_db)
        assert metric.received_power_dbm != np.inf
        assert metric.snr_db != np.inf

        if metric.rate_bps > 0.0:
            assert np.isfinite(metric.received_power_dbm)
            assert np.isfinite(metric.snr_db)
        else:
            assert metric.received_power_dbm == -np.inf
            assert metric.snr_db == -np.inf
