from pathlib import Path
import math

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "baseline.yaml"


class ProjectConfig:
    def __init__(
        self,
        config_path: str | Path = DEFAULT_CONFIG_PATH,
    ) -> None:
        self.config_path = Path(config_path)
        self.raw = yaml.safe_load(
            self.config_path.read_text(encoding="utf-8")
        )

        self.scene = self.raw["scene"]
        self.uav = self.raw["uav"]
        self.mobility = self.raw["mobility"]
        self.demand = self.raw["demand"]
        self.communication = self.raw["communication"]
        self.ray_tracing = self.raw["ray_tracing"]
        self.training = self.raw["training"]
        self.calibration = self.raw["calibration"]
        self.movement_pilot = self.raw["movement_pilot"]
        self.experiment = self.raw["experiment"]
        self.experiment_id = self.raw["experiment"]["id"]

        self.seed = int(self.experiment["seed"])
        self.duration_s = float(
            self.raw["simulation"]["duration_s"]
        )
        self.time_step_s = float(
            self.raw["simulation"]["time_step_s"]
        )

        self.maximum_steps = self._calculate_steps()
        self.future_position_horizons_s = self._future_position_horizons()

        self.number_of_users = int(
            self.mobility["number_of_users"]
        )
        self.selected_user_index = self.mobility.get(
            "selected_user_index", None
        )
        self.preserve_original_uav_start = self.mobility.get(
            "preserve_original_uav_start", False
        )
        self.demand_minimum_mbps = float(
            self.demand["minimum_mbps"]
        )
        self.demand_maximum_mbps = float(
            self.demand["maximum_mbps"]
        )
        self.airtime_divisor = self.demand.get("airtime_divisor")
        self.mobility_generation = self.raw["mobility_generation"]
        self._validate()

    def _future_position_horizons(self) -> tuple[float, ...]:
        # Missing settings keep older saved runs compatible (22 inputs for six users).
        options = self.raw.get("future_positions", {})
        if not isinstance(options, dict):
            raise ValueError("future_positions must be a mapping.")
        enabled = options.get("enabled", False)
        if type(enabled) is not bool:
            raise ValueError("future_positions.enabled must be true or false.")
        horizons = options.get("horizons_s", [])
        if not isinstance(horizons, list) or any(
            type(value) not in (int, float)
            or not math.isfinite(value)
            or value <= 0
            for value in horizons
        ):
            raise ValueError("future_positions.horizons_s must be a list of finite positive seconds.")
        if enabled and not horizons:
            raise ValueError("Enable future_positions with at least one horizon in horizons_s.")
        return tuple(float(value) for value in horizons) if enabled else ()

    def _calculate_steps(self) -> int:
        if self.duration_s <= 0 or self.time_step_s <= 0:
            raise ValueError("Duration and time step must be positive.")

        exact_steps = self.duration_s / self.time_step_s

        if not exact_steps.is_integer():
            raise ValueError("duration_s must be divisible by time_step_s.")

        return int(exact_steps)

    def _validate(self) -> None:
        if self.airtime_divisor is not None and (
            type(self.airtime_divisor) is not int or self.airtime_divisor < 1
        ):
            raise ValueError("demand.airtime_divisor must be null or a positive integer.")
        if self.number_of_users < 1:
            raise ValueError("number_of_users must be positive.")
        if not (
            0
            < self.demand_minimum_mbps
            < self.demand_maximum_mbps
        ):
            raise ValueError(
                "Demand bounds must be positive and increasing."
            )
        if self.selected_user_index is not None:
            if (
                type(self.selected_user_index) is not int
                or not 0 <= self.selected_user_index < self.number_of_users
            ):
                raise ValueError(
                    "selected_user_index must be null or an integer "
                    "between 0 and number_of_users - 1."
                )

        if type(self.preserve_original_uav_start) is not bool:
            raise ValueError(
                "preserve_original_uav_start must be true or false."
            )
        if not self.mobility_routes_path.is_file():
            raise FileNotFoundError(
                f"Missing mobility routes: {self.mobility_routes_path}"
            )

    def path(self, relative_path: str) -> Path:
        return PROJECT_ROOT / relative_path

    @property
    def mobility_routes_path(self) -> Path:
        return self.path(self.mobility["routes_path"])

    @property
    def scenarios_directory(self) -> Path:
        root = self.path(self.mobility["scenarios_root"])
        return root / f"{self.maximum_steps}steps"

    def scenario_csv(self, split: str) -> Path:
        return self.scenarios_directory / f"{split}.csv"

    def demands_csv(self, split: str) -> Path:
        return (
            self.scenarios_directory
            / f"{split}_demands.csv"
        )

    @property
    def experiment_directory(self) -> Path:
        return (
            self.path(self.experiment["output_root"])
            / self.experiment["name"]
        )

    @property
    def calibration_directory(self) -> Path:
        return self.experiment_directory / "demand_calibration"

    @property
    def movement_pilot_directory(self) -> Path:
        return self.experiment_directory / "movement_pilot"

    @property
    def dqn_directory(self) -> Path:
        return self.experiment_directory / "dqn" / self.experiment_id
