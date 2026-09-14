from pathlib import Path
import sys
import yaml
import pytest
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"

sys.path.insert(0, str(SOURCE_ROOT))

from uav_rl.scene import UAVScene
from uav_rl.mobility import MobilityNetwork
from uav_rl.scenarios import ScenarioDataset

SCENE_PATH = (
    PROJECT_ROOT
    / "scenes"
    / "aarhustrojborg"
    / "aarhustrøjborg_sionna_ready.xml"
)


CONFIG_PATH = PROJECT_ROOT / "config" / "baseline.yaml"

with CONFIG_PATH.open("r", encoding="utf-8") as file:
    config = yaml.safe_load(file)

network = MobilityNetwork.from_csv(
    PROJECT_ROOT / config["mobility"]["routes_path"]
)

training_scenarios = ScenarioDataset(
    csv_path=(
        PROJECT_ROOT
        / config["mobility"]["scenarios_directory"]
        / "train.csv"
    ),
    network=network,
    expected_users=config["mobility"]["number_of_users"],
)

initial_manager = training_scenarios.create_manager(
    training_scenarios.scenario_ids[0]
)

@pytest.fixture(scope="module")
def uav_scene():
    scene_manager = UAVScene(
        scene_path=PROJECT_ROOT / config["scene"]["path"],
        frequency_hz=config["scene"]["frequency_hz"],
        initial_altitude_m=config["uav"]["initial_altitude_m"],
        user_positions=initial_manager.positions.tolist(),
        building_bounds_path=(
            PROJECT_ROOT
            / config["scene"]["building_bounds_path"]
        ),
        minimum_altitude_m=config["uav"]["minimum_altitude_m"],
        maximum_altitude_m=config["uav"]["maximum_altitude_m"],
        horizontal_clearance_m=(
            config["uav"]["horizontal_clearance_m"]
        ),
        vertical_clearance_m=(
            config["uav"]["vertical_clearance_m"]
        ),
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
        config["uav"]["initial_altitude_m"]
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