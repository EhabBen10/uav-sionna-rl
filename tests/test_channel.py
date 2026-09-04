from sionna.rt import (
    load_scene,
    PlanarArray,
    Transmitter,
    Receiver,
)
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"

sys.path.insert(0, str(SOURCE_ROOT))

from uav_rl.channel import SionnaChannel


# Create an empty free-space scene.
scene = load_scene()
scene.frequency = 3.5e9

# Use ideal isotropic single antennas.
scene.tx_array = PlanarArray(
    num_rows=1,
    num_cols=1,
    vertical_spacing=0.5,
    horizontal_spacing=0.5,
    pattern="iso",
    polarization="V",
)

scene.rx_array = PlanarArray(
    num_rows=1,
    num_cols=1,
    vertical_spacing=0.5,
    horizontal_spacing=0.5,
    pattern="iso",
    polarization="V",
)

# Put the transmitter and receiver exactly 100 m apart.
transmitter = Transmitter(
    name="uav",
    position=[0.0, 0.0, 50.0],
)

receiver = Receiver(
    name="user_0",
    position=[320.0, 0.0, 50.0],
)

scene.add(transmitter)
scene.add(receiver)

channel = SionnaChannel(
    scene=scene,
    receivers=[receiver],
    transmit_power_dbm=23.0,
    bandwidth_hz=20e6,
    temperature_k=293.0,
    noise_figure_db=7.0,
    num_subcarriers=256,
    max_depth=0,
    los=True,
    specular_reflection=False,
    diffuse_reflection=False,
    refraction=False,
)

metrics = channel.evaluate()[0]

print(f"Received power: {metrics.received_power_dbm:.2f} dBm")
print(f"SNR: {metrics.snr_db:.2f} dB")
print(f"Rate: {metrics.rate_bps / 1e6:.2f} Mbps")