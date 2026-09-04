from sionna.rt import (
    load_scene,
    PlanarArray,
    Transmitter,
    Receiver,
)
from pathlib import Path
import yaml
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"

sys.path.insert(0, str(SOURCE_ROOT))
from uav_rl.scene import UAVScene
from uav_rl.channel import SionnaChannel



SCENE_PATH = (
    PROJECT_ROOT
    / "scenes"
    / "aarhustrojborg"
    / "aarhustrøjborg_sionna_ready.xml"
)

CONFIG_PATH = PROJECT_ROOT / "config" / "baseline.yaml"

with CONFIG_PATH.open("r", encoding="utf-8") as file:
    config = yaml.safe_load(file)


uav_scene = UAVScene(
    scene_path = PROJECT_ROOT / config["scene"]["path"],
    frequency_hz = config["scene"]["frequency_hz"],
    initial_uav_position = config["uav"]["initial_position"],
    user_positions = config["users"]["positions"],
)
scene = uav_scene.load()

print("Objects:", len(scene.objects))
print("Initial UAV position:", uav_scene.get_uav_position())


channel = SionnaChannel(
    scene=scene,
    receivers= uav_scene.users,
    transmit_power_dbm=23.0,
    bandwidth_hz=20e6,
    temperature_k=293.0,
    noise_figure_db=7.0,
    num_subcarriers=256,
    max_depth=2,
    los=True,
    specular_reflection=True,
    diffuse_reflection=False,
    refraction=False,
)

metrics = channel.evaluate()[0]

print(f"Received power: {metrics.received_power_dbm:.2f} dBm")
print(f"SNR: {metrics.snr_db:.2f} dB")
print(f"Rate: {metrics.rate_bps / 1e6:.2f} Mbps")

uav_scene.move_uav([236.503, 80.089, 50])

metrics = channel.evaluate()[0]

print(f"Received power: {metrics.received_power_dbm:.2f} dBm")
print(f"SNR: {metrics.snr_db:.2f} dB")
print(f"Rate: {metrics.rate_bps / 1e6:.2f} Mbps")