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

    def __init__(self, csv_path: str | Path, network: MobilityNetwork, expected_users: int = 6) -> None:

        self.network = network
        self.number_of_users = expected_users
        self.scenarios: dict[str,list[dict]] = {}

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

    
