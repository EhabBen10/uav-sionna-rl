"""Wireless channel evaluation using Sionna RT."""

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from sionna.rt import PathSolver, Receiver, Scene, subcarrier_frequencies


@dataclass(frozen=True)
class LinkMetrics:
    """Communication metrics for one UAV-to-user link."""

    user_name: str
    received_power_dbm: float
    snr_db: float
    rate_bps: float


class SionnaChannel:
    """Evaluate UAV-to-user wireless links using Sionna RT."""

    def __init__(
        self,
        scene: Scene,
        receivers: Sequence[Receiver],
        transmit_power_dbm: float,
        bandwidth_hz: float,
        temperature_k: float,
        noise_figure_db: float,
        num_subcarriers: int = 256,
        max_depth: int = 1,
        los: bool = True,
        specular_reflection: bool = True,
        diffuse_reflection: bool = False,
        refraction: bool = False,
        seed: int = 41,
        samples_per_src: int = 1_000_000,
        max_num_paths_per_src: int = 1_000_000,
    ) -> None:
        self._validate_inputs(
            bandwidth_hz=bandwidth_hz,
            temperature_k=temperature_k,
            noise_figure_db=noise_figure_db,
            num_subcarriers=num_subcarriers,
            max_depth=max_depth,
            samples_per_src=samples_per_src,
            max_num_paths_per_src=max_num_paths_per_src,
            receivers=receivers,
        )

        self.scene = scene
        self.receivers = list(receivers)

        # Communication parameters
        self.transmit_power_dbm = float(transmit_power_dbm)
        self.bandwidth_hz = float(bandwidth_hz)
        self.temperature_k = float(temperature_k)
        self.noise_figure_db = float(noise_figure_db)
        self.num_subcarriers = int(num_subcarriers)

        # Ray-tracing parameters
        self.max_depth = int(max_depth)
        self.samples_per_src = int(samples_per_src)
        self.max_num_paths_per_src = int(max_num_paths_per_src)
        self.los = bool(los)
        self.specular_reflection = bool(specular_reflection)
        self.diffuse_reflection = bool(diffuse_reflection)
        self.refraction = bool(refraction)
        self.seed = int(seed)

        # Configure Sionna scene
        self.scene.bandwidth = self.bandwidth_hz
        self.scene.temperature = self.temperature_k

        # Values that stay constant while the UAV moves
        self.transmit_power_w = self._dbm_to_watts(
            self.transmit_power_dbm
        )

        self.receiver_noise_power_w = (
            self._calculate_receiver_noise_power()
        )

        self.subcarrier_spacing_hz = (
            self.bandwidth_hz / self.num_subcarriers
        )

        self.frequencies = subcarrier_frequencies(
            self.num_subcarriers,
            self.subcarrier_spacing_hz,
        )

        self.path_solver = PathSolver(deterministic=True)
        self.last_paths = None

    def evaluate(self) -> list[LinkMetrics]:
        """Evaluate every UAV-to-user link in the current scene."""

        paths = self._trace_paths()

        frequency_response = self._compute_frequency_response(
            paths
        )

        metrics = []

        for receiver_index, receiver in enumerate(self.receivers):
            response = self._get_receiver_response(
                frequency_response,
                receiver_index,
            )

            link_metrics = self._calculate_link_metrics(
                receiver=receiver,
                response=response,
            )

            metrics.append(link_metrics)

        self.last_paths = paths

        return metrics

    def _trace_paths(self):
        """Run Sionna ray tracing for the current scene."""

        return self.path_solver(
            scene=self.scene,
            max_depth=self.max_depth,
            samples_per_src=self.samples_per_src,
            max_num_paths_per_src=self.max_num_paths_per_src,
            los=self.los,
            specular_reflection=self.specular_reflection,
            diffuse_reflection=self.diffuse_reflection,
            refraction=self.refraction,
            synthetic_array=True,
            seed=self.seed,
        )

    def _compute_frequency_response(self, paths):
        """Convert propagation paths into a channel frequency response."""

        return paths.cfr(
            frequencies=self.frequencies,
            normalize=False,
            normalize_delays=False,
            out_type="numpy",
        )

    @staticmethod
    def _get_receiver_response(
        frequency_response,
        receiver_index: int,
    ) -> np.ndarray:
        """Extract the CFR for one receiver.

        Current setup assumes:
        - one transmitter
        - one TX antenna
        - one RX antenna

        The returned array contains one complex channel value
        for every subcarrier.
        """

        return np.asarray(
            frequency_response[
                receiver_index,
                0,
                0,
                0,
                0,
                :
            ]
        )

    def _calculate_link_metrics(
        self,
        receiver: Receiver,
        response: np.ndarray,
    ) -> LinkMetrics:
        """Calculate received power, SNR, and rate for one user."""

        # Channel power gain on each subcarrier:
        # |H_k|^2
        channel_gain_per_subcarrier = (
            np.abs(response) ** 2
        )

        # Equal transmit power across all subcarriers
        transmit_power_per_subcarrier_w = (
            self.transmit_power_w
            / self.num_subcarriers
        )

        # P_rx,k = P_tx,k * |H_k|^2
        received_power_per_subcarrier_w = (
            transmit_power_per_subcarrier_w
            * channel_gain_per_subcarrier
        )

        # Equal noise bandwidth across all subcarriers
        noise_power_per_subcarrier_w = (
            self.receiver_noise_power_w
            / self.num_subcarriers
        )

        # SNR_k = P_rx,k / P_noise,k
        snr_per_subcarrier = (
            received_power_per_subcarrier_w
            / noise_power_per_subcarrier_w
        )

        # Total received power across the full bandwidth
        received_power_w = float(
            np.sum(received_power_per_subcarrier_w)
        )

        # Average SNR across subcarriers
        average_snr_linear = float(
            np.mean(snr_per_subcarrier)
        )

        # Shannon-based achievable rate:
        # R = sum_k Δf log2(1 + SNR_k)
        rate_bps = float(
            self.subcarrier_spacing_hz
            * np.sum(
                np.log2(
                    1.0 + snr_per_subcarrier
                )
            )
        )

        return LinkMetrics(
            user_name=receiver.name,
            received_power_dbm=self._watts_to_dbm(
                received_power_w
            ),
            snr_db=self._linear_to_db(
                average_snr_linear
            ),
            rate_bps=rate_bps,
        )

    def _calculate_receiver_noise_power(self) -> float:
        """Calculate receiver noise power including noise figure."""

        thermal_noise_power_w = self._to_scalar(
            self.scene.thermal_noise_power
        )

        noise_factor = (
            10.0
            ** (
                self.noise_figure_db
                / 10.0
            )
        )

        return (
            thermal_noise_power_w
            * noise_factor
        )

    @staticmethod
    def _dbm_to_watts(power_dbm: float) -> float:
        """Convert transmit power from dBm to watts."""

        return float(
            10.0
            ** (
                (power_dbm - 30.0)
                / 10.0
            )
        )

    @staticmethod
    def _watts_to_dbm(power_w: float) -> float:
        """Convert power from watts to dBm."""

        if power_w <= 0:
            return float("-inf")

        return float(
            10.0 * np.log10(power_w)
            + 30.0
        )

    @staticmethod
    def _linear_to_db(value: float) -> float:
        """Convert a linear ratio to decibels."""

        if value <= 0:
            return float("-inf")

        return float(
            10.0 * np.log10(value)
        )

    @staticmethod
    def _to_scalar(value) -> float:
        """Convert a Sionna/Dr.Jit scalar to a Python float."""

        return float(
            np.asarray(value).squeeze()
        )

    @staticmethod
    def _validate_inputs(
        bandwidth_hz: float,
        temperature_k: float,
        noise_figure_db: float,
        num_subcarriers: int,
        max_depth: int,
        samples_per_src: int,
        max_num_paths_per_src: int,
        receivers: Sequence[Receiver],
    ) -> None:
        """Validate physical and ray-tracing parameters."""

        if not receivers:
            raise ValueError(
                "At least one receiver is required."
            )

        if bandwidth_hz <= 0:
            raise ValueError(
                "Bandwidth must be greater than zero."
            )

        if temperature_k <= 0:
            raise ValueError(
                "Temperature must be greater than zero kelvin."
            )

        if noise_figure_db < 0:
            raise ValueError(
                "Noise figure cannot be negative."
            )

        if num_subcarriers <= 0:
            raise ValueError(
                "Number of subcarriers must be greater than zero."
            )

        if max_depth < 0:
            raise ValueError(
                "Maximum ray-tracing depth cannot be negative."
            )

        if samples_per_src <= 0:
            raise ValueError(
                "samples_per_src must be greater than zero."
            )

        if max_num_paths_per_src <= 0:
            raise ValueError(
                "max_num_paths_per_src must be greater than zero."
            )
