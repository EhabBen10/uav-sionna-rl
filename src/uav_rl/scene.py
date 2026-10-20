"""Sionna RT scene setup for the UAV positioning environment."""

from pathlib import Path
from typing import Sequence

from sionna.rt import (
    PlanarArray,
    Receiver,
    Transmitter,
    load_scene,
)
import numpy as np
import csv


class UAVScene:
    """Manage the Sionna scene, UAV transmitter, and ground users."""
    def __init__(
            self,
            scene_path: str | Path,
            frequency_hz: float,
            initial_altitude_m: float,
            user_positions: Sequence[Sequence[float]],
            building_bounds_path: str | Path | None = None,
            minimum_altitude_m: float = 0.0,
            maximum_altitude_m: float = 122.0,
            horizontal_clearance_m: float = 5.0,
            vertical_clearance_m: float = 5.0,
     ) -> None:
        self.scene_path = Path(scene_path).expanduser().resolve()
        self.frequency_hz = float(frequency_hz)
        self.initial_altitude_m = float(initial_altitude_m)

        self.user_positions = [
            self._validate_position(position)
            for position in user_positions
        ]

        if not self.user_positions:
            raise ValueError(
                "At least one ground-user position is required."
            )

        self.building_bounds_path = (
            Path(building_bounds_path).expanduser().resolve()
            if building_bounds_path is not None
            else None
        )

        self.minimum_altitude_m = float(minimum_altitude_m)
        self.maximum_altitude_m = float(maximum_altitude_m)
        self.horizontal_clearance_m = float(horizontal_clearance_m)
        self.vertical_clearance_m = float(vertical_clearance_m)

        self.building_bounds: list[
            dict[str, float | str]
        ] = []

        self.scene = None
        self.uav = None
        self.users: list[Receiver] = []

    def load(self) -> None:
        """Load and configure the complete Sionna scene."""

        if self.scene is not None:
            raise RuntimeError(
                "The scene has already been loaded."
            )

        if not self.scene_path.is_file():
            raise FileNotFoundError(
                f"Scene file not found: {self.scene_path}"
            )

        # Merge static meshes with matching materials to reduce
        # ray-tracing overhead during repeated UAV evaluations.
        self._load_building_bounds()
        self.scene = load_scene(
            str(self.scene_path),
            merge_shapes=True,
        )

        self.scene.frequency = self.frequency_hz

        self._configure_antennas()
        self._add_uav()
        self._add_users()
        return self.scene

    def move_uav(
        self,
        position: Sequence[float],
    ) -> bool:
        """Move the UAV transmitter to a new position."""

        self._require_loaded_scene()
        if not self.is_valid_uav_position(position):
            return False

        self.uav.position = self._validate_position(position)
        return True

    def reset_uav(self, reference_positions=None) -> None:
        """Initialize the UAV from the current users' centroid."""
        requested, selected = self._select_centroid_uav_position(reference_positions)

        if not self.move_uav(selected.tolist()):
            raise RuntimeError("Failed to initialize UAV.")

        self.initial_centroid_position = requested.copy()
        self.actual_initial_uav_position = np.asarray(
            self.get_uav_position(),
            dtype=np.float64,
        )

    def get_uav_position(self) -> list[float]:
        """Return the current UAV position as a Python list."""

        self._require_loaded_scene()

        position = np.asarray(
            self.uav.position,
            dtype=float,
        )

        return position.reshape(-1).tolist()

    def get_user_positions(self) -> list[list[float]]:
        """Return the current positions of all ground users."""

        self._require_loaded_scene()

        return [
            np.asarray(
                user.position,
                dtype=float,
            ).reshape(-1).tolist()
            for user in self.users
        ]

    def set_user_positions(self, positions) -> None:
        """Update all existing ground-user receivers"""
        self._require_loaded_scene()

        positions = np.asarray(positions,dtype=float)
        expected_shape = (len(self.users), 3)
        if positions.shape != expected_shape:
            raise ValueError(
                f"Expected user positions with shape "
                f"{expected_shape}, got {positions.shape}.")
        
        if not np.all(np.isfinite(positions)):
            raise ValueError("User positions must be finite")
        
        for receiver, position in zip(self.users, positions):
            receiver.position = position.tolist()

        self.user_positions = positions.tolist()

    def _configure_antennas(self) -> None:
        """Configure simple antennas for pipeline validation. Might change later to more realistic antennas."""

        self.scene.tx_array = PlanarArray(
            num_rows=1,
            num_cols=1,
            vertical_spacing=0.5,
            horizontal_spacing=0.5,
            pattern="iso",
            polarization="V",
        )

        self.scene.rx_array = PlanarArray(
            num_rows=1,
            num_cols=1,
            vertical_spacing=0.5,
            horizontal_spacing=0.5,
            pattern="iso",
            polarization="V",
        )

    def _add_uav(self) -> None:
        """Add the UAV as the scene transmitter."""
        requested, selected = self._select_centroid_uav_position()

        self.uav = Transmitter(
            name="uav",
            position=selected.tolist(),
            display_radius=2.0,
        )

        self.scene.add(self.uav)

        self.initial_centroid_position = requested.copy()
        self.actual_initial_uav_position = np.asarray(
            self.get_uav_position(),
            dtype=np.float64,
    )

    def _add_users(self) -> None:
        """Add the ground users as scene receivers."""

        for index, position in enumerate(self.user_positions):
            user = Receiver(
                name=f"user_{index}",
                position=position,
                display_radius=1.0,
            )

            self.scene.add(user)
            self.users.append(user)

    def _require_loaded_scene(self) -> None:
        if self.scene is None or self.uav is None:
            raise RuntimeError(
                "The scene has not been loaded. Call load() first."
            )

    def get_scene_bounds(self, margin_m: float = 0.0,) -> dict[str, float]:
        """Return the horizontal bounds of all scene geometry."""

        if self.scene is None:
            raise RuntimeError("Scene geometry must be loaded first.")

        bbox = self.scene.mi_scene.bbox()

        minimum = np.asarray(
            bbox.min,
            dtype=float,
        ).reshape(-1)

        maximum = np.asarray(
            bbox.max,
            dtype=float,
        ).reshape(-1)

        margin_m = float(margin_m)

        bounds = {
            "x_min": float(minimum[0] + margin_m),
            "x_max": float(maximum[0] - margin_m),
            "y_min": float(minimum[1] + margin_m),
            "y_max": float(maximum[1] - margin_m),
            "z_min": float(minimum[2]),
            "z_max": float(maximum[2]),
        }

        if bounds["x_min"] >= bounds["x_max"]:
            raise ValueError("Margin is too large for the scene width.")

        if bounds["y_min"] >= bounds["y_max"]:
            raise ValueError("Margin is too large for the scene height.")

        return bounds

    def _load_building_bounds(self) -> None:
        """Load precomputed building bounding boxes from CSV"""

        if self.building_bounds_path is None:
            return

        if not self.building_bounds_path.is_file():
            raise FileNotFoundError(
                "Building bounds file not found:"
                f" {self.building_bounds_path}"
            )

        required_columns = {
            "building_name",
            "x_min",
            "x_max",
            "y_min",
            "y_max",
            "z_min",
            "z_max",
        }

        with self.building_bounds_path.open(
            "r", encoding="utf-8", newline="") as bounds_file:
            reader = csv.DictReader(bounds_file)

            if reader.fieldnames is None:
                raise ValueError(
                    "Building bounds CSV file is empty."
                )
            missing_columns = (required_columns - set(reader.fieldnames))
            if missing_columns:
                raise ValueError(
                    f"Building bounds CSV file is missing columns: {missing_columns}"
                )
            bounds = []

            for row in reader:
                building = {
                    "building_name": row["building_name"],
                    "x_min": float(row["x_min"]),
                    "x_max": float(row["x_max"]),
                    "y_min": float(row["y_min"]),
                    "y_max": float(row["y_max"]),
                    "z_min": float(row["z_min"]),
                    "z_max": float(row["z_max"]),
                }
                bounds.append(building)

        self.building_bounds = bounds

    def is_valid_uav_position(
        self,
        position: Sequence[float],
    ) -> bool:
        """Check if a UAV position is valid within the scene."""

        x, y, z = self._validate_position(position)

        if not (self.minimum_altitude_m <= z <= self.maximum_altitude_m):
            return False

        # Check scene boundaries.
        bounds = self.get_scene_bounds()
        if not (
            bounds["x_min"] <= x <= bounds["x_max"]
            and bounds["y_min"] <= y <= bounds["y_max"]):

            return False

        for building in self.building_bounds:
            inside_expanded_footprint = (
                building["x_min"] - self.horizontal_clearance_m <= x <= building["x_max"] + self.horizontal_clearance_m
                and building["y_min"] - self.horizontal_clearance_m <= y <= building["y_max"] + self.horizontal_clearance_m
            )
            below_safe_roof = (
                z <= building["z_max"] + self.vertical_clearance_m
            )
            if inside_expanded_footprint and below_safe_roof:
                return False
        return True
        
    @staticmethod
    def _validate_position(
        position: Sequence[float],
    ) -> list[float]:
        """Validate a three-dimensional position."""

        if len(position) != 3:
            raise ValueError(
                "A position must contain exactly [x, y, z]."
            )

        return [
            float(coordinate)
            for coordinate in position
        ]

    def _select_centroid_uav_position(self, reference_positions=None) -> tuple[np.ndarray, np.ndarray]:
        positions = np.asarray(
            self.user_positions
            if reference_positions is None
            else reference_positions,
            dtype=np.float64,
        )
        centroid_xy = positions[:, :2].mean(axis=0)

        requested = np.array([centroid_xy[0], centroid_xy[1], self.initial_altitude_m], dtype=np.float64,)

        if self.is_valid_uav_position(requested):
            return requested, requested.copy()

        bounds = self.get_scene_bounds()
        spacing_m = 5.0

        xs = np.linspace(bounds["x_min"], bounds["x_max"], int(np.ceil(
                (bounds["x_max"] - bounds["x_min"]) / spacing_m
            )) + 1,)
        ys = np.linspace(bounds["y_min"], bounds["y_max"], int(np.ceil(
                (bounds["y_max"] - bounds["y_min"]) / spacing_m
            )) + 1,)

        best_position = None
        best_distance_squared = float("inf")

        for x in xs:
            for y in ys:
                candidate = np.array(
                    [x, y, self.initial_altitude_m],
                    dtype=np.float64,
                )

                if not self.is_valid_uav_position(candidate):
                    continue

                distance_squared = float(
                    np.sum((candidate[:2] - centroid_xy) ** 2)
                )

                if distance_squared < best_distance_squared:
                    best_distance_squared = distance_squared
                    best_position = candidate

        if best_position is None:
            raise RuntimeError(
                "No feasible centroid initialization found "
                f"at altitude {self.initial_altitude_m} m."
            )

        return requested, best_position