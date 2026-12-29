from pathlib import Path
import sys
import pytest
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"

sys.path.insert(0, str(SOURCE_ROOT))

from uav_rl.scene import UAVScene
from uav_rl.mobility import MobilityNetwork
from uav_rl.scenarios import ScenarioDataset
from uav_rl.configuration import ProjectConfig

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


@pytest.fixture(scope="module")
def uav_scene():
    scene_manager = UAVScene(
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

    scene_manager.load()
    return scene_manager

def test_position_below_minimum_altitude_is_invalid(uav_scene):
    assert not uav_scene.is_valid_uav_position(
        [86.210, 96.089, 49.0]
    )


def test_position_above_maximum_altitude_is_invalid(uav_scene):
    assert not uav_scene.is_valid_uav_position(
        [86.210, 96.089, 123.0]
    )


# Iremahus
def test_position_inside_building_safety_volume_is_invalid(uav_scene):
    assert not uav_scene.is_valid_uav_position(
        [100.0, -130.0, 80.0]
    )


def test_position_above_building_clearance_is_valid(uav_scene):
    assert uav_scene.is_valid_uav_position(
        [100.0, -130.0, 90.0]
    )

def test_initial_position_is_valid(uav_scene):
    position = uav_scene.get_uav_position()
    assert uav_scene.is_valid_uav_position(position)
    assert position[2] == pytest.approx(
        uav_config["initial_altitude_m"]
    )

def test_initial_centroid_is_correct(uav_scene):
    positions = np.asarray(uav_scene.get_user_positions())
    expected_xy = positions[:, :2].mean(axis=0)

    np.testing.assert_allclose(
        uav_scene.initial_centroid_position[:2],
        expected_xy,
        rtol=0,
        atol=1e-4,
    )

    if uav_scene.is_valid_uav_position(
        uav_scene.initial_centroid_position
    ):
        np.testing.assert_allclose(
            uav_scene.initial_centroid_position[:2],
            expected_xy,
            rtol=0,
            atol=1e-4,
        )
