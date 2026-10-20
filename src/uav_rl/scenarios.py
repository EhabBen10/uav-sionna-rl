import csv
from pathlib import Path
import numpy as np

from uav_rl.mobility import (
    MobilityManager,
    MobilityNetwork,
    UserMover,
)

class ScenarioDataset:
    """Load episode setup from one scenario CSV"""

    def __init__(self, csv_path: str | Path, network: MobilityNetwork, expected_users: int = 6,
                     demands_path: str | Path | None = None,) -> None:

        self.network = network
        self.number_of_users = expected_users
        self.scenarios: dict[str,list[dict]] = {}
        self.demands: dict[str, np.ndarray] = {}

        required_columns = {
            "scenario_id",
            "mover_id",
            "number_of_users",
            "start_node",
            "destination_node",
            "speed_mps",
            "member_spacing_m",
        }

        with Path(csv_path).open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            missing = required_columns - set(reader.fieldnames or [])
            if missing:
                raise ValueError( f"Missing scenario columns: {sorted(missing)}") 

            for row in reader:
                scenario_id = row["scenario_id"]
                mover = {
                    "mover_id": int(row["mover_id"]),
                    "number_of_users": int(row["number_of_users"]),
                    "start_node": int(row["start_node"]),
                    "destination_node": int(row["destination_node"]),
                    "speed_mps": float(row["speed_mps"]),
                    "member_spacing_m": float(
                        row["member_spacing_m"]
                    ),
                }
                if mover["number_of_users"] < 1:
                    raise ValueError("A mover must contain users.")
                
                speed = mover["speed_mps"]
                spacing = mover["member_spacing_m"]
                if not np.isfinite(speed) or speed <= 0:
                    raise ValueError("Speed must be finite and positive.")

                if not np.isfinite(spacing) or spacing < 0:
                    raise ValueError("Spacing must be finite and nonnegative.")

                self.scenarios.setdefault(scenario_id, []).append(mover)
            # Validate only after reading all rows.
            if not self.scenarios:
                raise ValueError(f"No scenarios found in {csv_path}")

            for scenario_id, movers in self.scenarios.items():
                movers.sort(key=lambda mover: mover["mover_id"])

                mover_ids = [mover["mover_id"] for mover in movers]
                if len(mover_ids) != len(set(mover_ids)):
                    raise ValueError(
                        f"{scenario_id} contains duplicate mover IDs."
                    )

                total_users = sum(
                    mover["number_of_users"] for mover in movers
                )
                if total_users != expected_users:
                    raise ValueError(
                        f"{scenario_id} has {total_users} users; "
                        f"expected {expected_users}."
                    )

            self.scenario_ids = tuple(sorted(self.scenarios))
            if demands_path is not None:
                demand_rows: dict[str, dict[int, float]] = {}

                with Path(demands_path).open(encoding="utf-8", newline="") as file:
                    reader = csv.DictReader(file)
                    required = {"scenario_id", "user_id", "demand_mbps"}
                    missing = required - set(reader.fieldnames or [])
                    if missing:
                        raise ValueError(f"Missing demand columns: {sorted(missing)}")

                    for row in reader:
                        scenario_id = row["scenario_id"]
                        user_id = int(row["user_id"])
                        demand = float(row["demand_mbps"])

                        if scenario_id not in self.scenarios:
                            raise ValueError(f"Unknown demand scenario: {scenario_id}")
                        if user_id < 0 or user_id >= expected_users:
                            raise ValueError(f"Invalid user ID {user_id} in {scenario_id}")
                        if not np.isfinite(demand) or demand <= 0:
                            raise ValueError(f"Invalid demand for {scenario_id}, user {user_id}")

                        users = demand_rows.setdefault(scenario_id, {})
                        if user_id in users:
                            raise ValueError(f"Duplicate demand for {scenario_id}, user {user_id}")
                        users[user_id] = demand

                for scenario_id in self.scenario_ids:
                    users = demand_rows.get(scenario_id, {})
                    if set(users) != set(range(expected_users)):
                        raise ValueError(f"{scenario_id} needs one demand for each user ID")

                    self.demands[scenario_id] = np.array(
                        [users[user_id] for user_id in range(expected_users)],
                        dtype=np.float32,
                    )
                

    def sample_id(self, rng: np.random.Generator) -> str:
        index = int(rng.integers(len(self.scenario_ids)))
        return self.scenario_ids[index]

    
    def create_manager(self, scenario_id: str) -> MobilityManager:
        """Create fresh movers at the beginning of their routes."""
        if scenario_id not in self.scenarios:
            raise ValueError(f"Unknown scenario: {scenario_id}")

        movers = []

        for row in self.scenarios[scenario_id]:
            path_nodes = self.network.find_path(
                start_node=row["start_node"],
                destination_node=row["destination_node"],
            )

            movers.append(
                UserMover(
                    network=self.network,
                    path_nodes=path_nodes,
                    speed_mps=row["speed_mps"],
                    number_of_users=row["number_of_users"],
                    member_spacing_m=row["member_spacing_m"],
                )
            )

        return MobilityManager(movers)

    
class SingleUserDataset:
    """Expose one original user while retaining source scenario metadata."""

    def __init__(
            self,
            original: ScenarioDataset,
            user_index: int,
            preserve_original_uav_start: bool = False,
    ) -> None:
        if (
            type(user_index) is not int
            or not 0 <= user_index < original.number_of_users
        ):
            raise ValueError("Selected user index is out of range.")

        self.original = original
        self.user_index = user_index
        self.number_of_users = 1
        self.scenario_ids = original.scenario_ids
        # Existing sampling/logging describes the source configuration.
        self.scenarios = original.scenarios
        self.demands = {
            scenario_id: original.demands[scenario_id][[user_index]].copy()
            for scenario_id in self.scenario_ids
        }
        self.initial_reference_positions = None
        if preserve_original_uav_start:
            self.initial_reference_positions = {
                scenario_id: original.create_manager(scenario_id).positions.copy()
                for scenario_id in self.scenario_ids
            }

    def sample_id(self, rng: np.random.Generator) -> str:
        return self.original.sample_id(rng)

    def create_manager(self, scenario_id: str) -> MobilityManager:
        manager = self.original.create_manager(scenario_id)
        remaining = self.user_index
        for mover in manager.user_movers:
            if remaining < mover.number_of_users:
                # Keep the individual's original offset within their group.
                offset = mover.member_offsets_m[remaining]
                mover.number_of_users = 1
                mover.member_offsets_m = np.array([offset], dtype=float)
                return MobilityManager([mover])
            remaining -= mover.number_of_users

        raise RuntimeError("Selected user was not found.")
