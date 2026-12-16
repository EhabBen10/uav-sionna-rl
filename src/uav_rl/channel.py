"""Wireless channel evaluation using Sionna RT."""

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from sionna.rt import PathSolver, Receiver, Scene, subcarrier_frequencies

from uav_rl.scene import UAVScene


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
        self.transmit_power_w = self._dbm_to_watts(self.transmit_power_dbm)

        self.receiver_noise_power_w = self._calculate_receiver_noise_power()

        self.subcarrier_spacing_hz = self.bandwidth_hz / self.num_subcarriers

        self.frequencies = subcarrier_frequencies(
            self.num_subcarriers,
            self.subcarrier_spacing_hz,
        )

        self.path_solver = PathSolver(deterministic=True)
        self.last_paths = None

    def evaluate(self) -> list[LinkMetrics]:
        """Evaluate every UAV-to-user link in the current scene."""

        paths = self._trace_paths()

        frequency_response = self._compute_frequency_response(paths)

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

        return np.asarray(frequency_response[receiver_index, 0, 0, 0, 0, :])

    def _calculate_link_metrics(
        self,
        receiver: Receiver,
        response: np.ndarray,
    ) -> LinkMetrics:
        """Calculate received power, SNR, and rate for one user."""

        # Channel power gain on each subcarrier:
        # |H_k|^2
        channel_gain_per_subcarrier = np.abs(response) ** 2

        # Equal transmit power across all subcarriers
        transmit_power_per_subcarrier_w = self.transmit_power_w / self.num_subcarriers

        # P_rx,k = P_tx,k * |H_k|^2
        received_power_per_subcarrier_w = (
            transmit_power_per_subcarrier_w * channel_gain_per_subcarrier
        )

        # Equal noise bandwidth across all subcarriers
        noise_power_per_subcarrier_w = (
            self.receiver_noise_power_w / self.num_subcarriers
        )

        # SNR_k = P_rx,k / P_noise,k
        snr_per_subcarrier = (
            received_power_per_subcarrier_w / noise_power_per_subcarrier_w
        )

        # Total received power across the full bandwidth
        received_power_w = float(np.sum(received_power_per_subcarrier_w))

        # Average SNR across subcarriers
        average_snr_linear = float(np.mean(snr_per_subcarrier))

        # Shannon-based achievable rate:
        # R = sum_k Δf log2(1 + SNR_k)
        rate_bps = float(
            self.subcarrier_spacing_hz * np.sum(np.log2(1.0 + snr_per_subcarrier))
        )

        return LinkMetrics(
            user_name=receiver.name,
            received_power_dbm=self._watts_to_dbm(received_power_w),
            snr_db=self._linear_to_db(average_snr_linear),
            rate_bps=rate_bps,
        )

    def _calculate_receiver_noise_power(self) -> float:
        """Calculate receiver noise power including noise figure."""

        thermal_noise_power_w = self._to_scalar(self.scene.thermal_noise_power)

        noise_factor = 10.0 ** (self.noise_figure_db / 10.0)

        return thermal_noise_power_w * noise_factor

    @staticmethod
    def _dbm_to_watts(power_dbm: float) -> float:
        """Convert transmit power from dBm to watts."""

        return float(10.0 ** ((power_dbm - 30.0) / 10.0))

    @staticmethod
    def _watts_to_dbm(power_w: float) -> float:
        """Convert power from watts to dBm."""

        if power_w <= 0:
            return float("-inf")

        return float(10.0 * np.log10(power_w) + 30.0)

    @staticmethod
    def _linear_to_db(value: float) -> float:
        """Convert a linear ratio to decibels."""

        if value <= 0:
            return float("-inf")

        return float(10.0 * np.log10(value))

    @staticmethod
    def _to_scalar(value) -> float:
        """Convert a Sionna/Dr.Jit scalar to a Python float."""

        return float(np.asarray(value).squeeze())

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
            raise ValueError("At least one receiver is required.")

        if bandwidth_hz <= 0:
            raise ValueError("Bandwidth must be greater than zero.")

        if temperature_k <= 0:
            raise ValueError("Temperature must be greater than zero kelvin.")

        if noise_figure_db < 0:
            raise ValueError("Noise figure cannot be negative.")

        if num_subcarriers <= 0:
            raise ValueError("Number of subcarriers must be greater than zero.")

        if max_depth < 0:
            raise ValueError("Maximum ray-tracing depth cannot be negative.")

        if samples_per_src <= 0:
            raise ValueError("samples_per_src must be greater than zero.")

        if max_num_paths_per_src <= 0:
            raise ValueError("max_num_paths_per_src must be greater than zero.")


class AlHouraniChannel:
    """Evaluate links using elevation-dependent mean path loss."""

    SPEED_OF_LIGHT_MPS = 299_792_458.0
    BOLTZMANN_J_PER_K = 1.380649e-23

    def __init__(
        self,
        uav_scene: UAVScene,
        transmit_power_dbm: float,
        bandwidth_hz: float,
        temperature_k: float,
        noise_figure_db: float,
        a: float,
        b: float,
        eta_los_db: float,
        eta_nlos_db: float,
    ) -> None:
        if uav_scene.scene is None or uav_scene.uav is None:
            raise ValueError("Load the UAV scene before creating the channel.")

        if not uav_scene.users:
            raise ValueError("At least one user is required.")

        self.uav_scene = uav_scene
        self.scene = uav_scene.scene
        self.receivers = list(uav_scene.users)

        self.frequency_hz = float(uav_scene.frequency_hz)
        self.transmit_power_dbm = float(transmit_power_dbm)
        self.bandwidth_hz = float(bandwidth_hz)
        self.temperature_k = float(temperature_k)
        self.noise_figure_db = float(noise_figure_db)

        self.a = float(a)
        self.b = float(b)
        self.eta_los_db = float(eta_los_db)
        self.eta_nlos_db = float(eta_nlos_db)

        parameters = {
            "frequency_hz": self.frequency_hz,
            "transmit_power_dbm": self.transmit_power_dbm,
            "bandwidth_hz": self.bandwidth_hz,
            "temperature_k": self.temperature_k,
            "noise_figure_db": self.noise_figure_db,
            "a": self.a,
            "b": self.b,
            "eta_los_db": self.eta_los_db,
            "eta_nlos_db": self.eta_nlos_db,
        }

        for name, value in parameters.items():
            if not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number, got {value}.")

        for name in (
            "frequency_hz",
            "bandwidth_hz",
            "temperature_k",
            "a",
            "b",
        ):
            if parameters[name] <= 0.0:
                raise ValueError(f"{name} must be greater than zero.")

        if self.noise_figure_db < 0.0:
            raise ValueError("noise_figure_db must be non-negative.")

        if not 0.0 <= self.eta_los_db <= self.eta_nlos_db:
            raise ValueError("Expected 0 <= eta_los_db <= eta_nlos_db.")

        self.scene.bandwidth = self.bandwidth_hz
        self.scene.temperature = self.temperature_k

        # N = k*T*B*F, expressed in dBm.
        self.noise_power_dbm = (
            10.0 * math.log10(self.BOLTZMANN_J_PER_K)
            + 10.0 * math.log10(self.temperature_k)
            + 10.0 * math.log10(self.bandwidth_hz)
            + self.noise_figure_db
            + 30.0
        )

        self.last_paths = None

    @staticmethod
    def _position(value, name: str) -> np.ndarray:
        position = np.asarray(value, dtype=np.float64).reshape(-1)

        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError(f"{name} must contain three finite coordinates.")

        return position

    def los_probability(self, theta_deg: float) -> float:
        """Calculate LoS probability from elevation in degrees."""
        theta_deg = float(theta_deg)

        if not math.isfinite(theta_deg) or not 0.0 <= theta_deg <= 90.0:
            raise ValueError("Elevation angle must be between 0 and 90 degrees.")

        # Numerically stable equivalent of:
        # 1 / (1 + a * exp(-b * (theta_deg - a)))
        log_odds = math.log(self.a) - self.b * (theta_deg - self.a)

        return float(np.exp(-np.logaddexp(0.0, log_odds)))

    def path_loss_db(self, uav_position, user_position) -> float:
        """Calculate mean path loss in dB for one UAV-to-user link."""

        uav_position = self._position(uav_position, "uav_position")
        user_position = self._position(user_position, "user_position")

        distance_m = np.linalg.norm(uav_position - user_position)

        if distance_m <= 0.0:
            raise ValueError("Distance between UAV and user must be greater than zero.")

        theta_rad = math.asin((uav_position[2] - user_position[2]) / distance_m)
        theta_deg = math.degrees(theta_rad)

        p_los = self.los_probability(theta_deg)

        # Mean path loss in dB
        return (
            20.0
            * math.log10(
                4.0 * math.pi * distance_m * self.frequency_hz / self.SPEED_OF_LIGHT_MPS
            )
            + p_los * self.eta_los_db
            + (1.0 - p_los) * self.eta_nlos_db
        )

    def path_loss_db(
        self,
        uav_position,
        user_position,
    ) -> float:
        """Calculate mean path loss for one UAV-to-user link."""
        uav = self._position(uav_position, "UAV position")
        user = self._position(user_position, "User position")

        difference = uav - user

        horizontal_distance_m = float(np.hypot(difference[0], difference[1]))
        height_difference_m = float(difference[2])

        if height_difference_m < 0.0:
            raise ValueError("The UAV must be at or above the receiver height.")

        distance_m = math.hypot(
            horizontal_distance_m,
            height_difference_m,
        )

        if distance_m <= 0.0:
            raise ValueError("UAV and receiver cannot occupy the same position.")

        theta_deg = math.degrees(
            math.atan2(
                height_difference_m,
                horizontal_distance_m,
            )
        )

        p_los = self.los_probability(theta_deg)

        fspl_db = 20.0 * math.log10(
            4.0 * math.pi * self.frequency_hz * distance_m / self.SPEED_OF_LIGHT_MPS
        )

        return fspl_db + p_los * self.eta_los_db + (1.0 - p_los) * self.eta_nlos_db

    def evaluate(self) -> list[LinkMetrics]:
        """Evaluate every active user at the current positions."""
        uav_position = self.uav_scene.get_uav_position()
        user_positions = self.uav_scene.get_user_positions()

        if len(user_positions) != len(self.receivers):
            raise RuntimeError("Receiver count changed after channel creation.")

        metrics = []

        for receiver, user_position in zip(
            self.receivers,
            user_positions,
        ):
            loss_db = self.path_loss_db(
                uav_position,
                user_position,
            )

            received_power_dbm = self.transmit_power_dbm - loss_db
            snr_db = received_power_dbm - self.noise_power_dbm

            # R = B*log2(1 + SNR), evaluated without exponent overflow.
            log_snr = snr_db * math.log(10.0) / 10.0
            rate_bps = (
                self.bandwidth_hz * float(np.logaddexp(0.0, log_snr)) / math.log(2.0)
            )

            metrics.append(
                LinkMetrics(
                    user_name=receiver.name,
                    received_power_dbm=received_power_dbm,
                    snr_db=snr_db,
                    rate_bps=rate_bps,
                )
            )

        return metrics
