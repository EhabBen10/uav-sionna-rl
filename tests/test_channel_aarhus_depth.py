"""Sensitivity tests for the Sionna RT channel in the Aarhus scene."""

from pathlib import Path
import sys
import time

import numpy as np
import pytest
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SOURCE_ROOT))

from uav_rl.scene import UAVScene
from uav_rl.channel import SionnaChannel


CONFIG_PATH = PROJECT_ROOT / "config" / "baseline.yaml"


class TestAarhusChannelDepth:
    """Evaluate the effect of ray-tracing depth at several UAV positions."""

    @pytest.fixture(autouse=True)
    def setup_scene(self):
        """Load the Aarhus scene and baseline configuration."""

        with CONFIG_PATH.open("r", encoding="utf-8") as file:
            self.config = yaml.safe_load(file)

        self.uav_scene = UAVScene(
            scene_path=PROJECT_ROOT / self.config["scene"]["path"],
            frequency_hz=self.config["scene"]["frequency_hz"],
            initial_uav_position=self.config["uav"]["initial_position"],
            user_positions=self.config["users"]["positions"],
        )

        self.scene = self.uav_scene.load()

        self.fixed_altitude = float(
            self.config["uav"]["initial_position"][2]
            )

    def _create_channel(self, max_depth: int) -> SionnaChannel:
        """Create the same channel model with a chosen interaction depth."""

        communication = self.config["communication"]

        return SionnaChannel(
            scene=self.scene,
            receivers=self.uav_scene.users,
            transmit_power_dbm=communication["transmit_power_dbm"],
            bandwidth_hz=communication["bandwidth_hz"],
            temperature_k=communication["temperature_k"],
            noise_figure_db=communication["noise_figure_db"],
            num_subcarriers=communication["num_subcarriers"],

            max_depth=max_depth,

            # Keep these constant when testing depth.
            los=True,
            specular_reflection=True,
            diffuse_reflection=False,
            refraction=False,
        )

    def _get_test_positions(self) -> dict[str, list[float]]:
        """Create representative UAV positions for the experiment."""

        initial = np.asarray(
            self.config["uav"]["initial_position"],
            dtype=float,
        )

        user = np.asarray(
            self.config["users"]["positions"][0],
            dtype=float,
        )

        # # UAV directly above user 0.
        # above_user = np.array(
        #     [
        #         user[0],
        #         user[1],
        #         self.fixed_altitude,
        #     ]
        # )

        # Position halfway between the initial UAV location and user 0.
        midpoint = np.array(
            [
                (initial[0] + user[0]) / 2,
                (initial[1] + user[1]) / 2,
                self.fixed_altitude,
            ]
        )

        print("Initial UAV position:", initial.tolist())
        print("Midpoint position:", midpoint.tolist())

        return {
            "initial": initial.tolist(),
            "midpoint": midpoint.tolist(),
        }

    def test_max_depth_sensitivity(self):
        """Compare max_depth = 0, 1, 2, and 3."""

        positions = self._get_test_positions()

        depths = [0, 1, 2, 3]

        results = []

        for position_name, position in positions.items():

            self.uav_scene.move_uav(position)

            for depth in depths:

                channel = self._create_channel(
                    max_depth=depth
                )

                start_time = time.perf_counter()

                metrics = channel.evaluate()[0]

                runtime_seconds = (
                    time.perf_counter() - start_time
                )

                results.append(
                    {
                        "position": position_name,
                        "depth": depth,
                        "power_dbm": metrics.received_power_dbm,
                        "snr_db": metrics.snr_db,
                        "rate_mbps": metrics.rate_bps / 1e6,
                        "runtime_s": runtime_seconds,
                    }
                )

                # Basic numerical sanity checks
                assert not np.isnan(metrics.received_power_dbm)

                assert not np.isnan(metrics.snr_db)

                assert np.isfinite(
                    metrics.rate_bps
                )

                assert metrics.rate_bps >= 0

        self._print_results(results)

    @staticmethod
    def _print_results(results):
        """Print a compact table for manual inspection."""

        print("\n")
        print(
            f"{'Position':<18}"
            f"{'Depth':>7}"
            f"{'Power [dBm]':>15}"
            f"{'SNR [dB]':>12}"
            f"{'Rate [Mbps]':>15}"
            f"{'Time [s]':>12}"
        )

        print("-" * 79)

        for result in results:
            print(
                f"{result['position']:<18}"
                f"{result['depth']:>7}"
                f"{result['power_dbm']:>15.2f}"
                f"{result['snr_db']:>12.2f}"
                f"{result['rate_mbps']:>15.2f}"
                f"{result['runtime_s']:>12.3f}"
            )