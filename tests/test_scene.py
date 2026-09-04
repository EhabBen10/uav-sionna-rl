from pathlib import Path
import sys
import yaml
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"

sys.path.insert(0, str(SOURCE_ROOT))

from uav_rl.scene import UAVScene


SCENE_PATH = (
    PROJECT_ROOT
    / "scenes"
    / "aarhustrojborg"
    / "aarhustrøjborg_sionna_ready.xml"
)


CONFIG_PATH = PROJECT_ROOT / "config" / "baseline.yaml"

with CONFIG_PATH.open("r", encoding="utf-8") as file:
    config = yaml.safe_load(file)

@pytest.fixture(scope="module")
def uav_scene():
    scene_manager = UAVScene(
        scene_path=PROJECT_ROOT / config["scene"]["path"],
        frequency_hz=config["scene"]["frequency_hz"],
        initial_uav_position=config["uav"]["initial_position"],
        user_positions=config["users"]["positions"],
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


def test_initial_position_is_valid(uav_scene):
    assert uav_scene.is_valid_uav_position(
        [86.210, 96.089, 50.0]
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