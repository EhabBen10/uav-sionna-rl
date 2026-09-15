"""Assign fixed individual demands to existing training scenarios."""
import argparse
import csv
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def main() -> None: 
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minimum-mbps", type=float, default=22.62)
    parser.add_argument("--maximum-mbps", type=float, default=42.57)
    parser.add_argument("--seed", type=int, default=1041)
    args = parser.parse_args()

    if not (np.isfinite(args.minimum_mbps) and np.isfinite(args.maximum_mbps) and 0 < args.minimum_mbps < args.maximum_mbps):
        parser.error("Demand bounds must be positive, finite, and ordered.")

    scenario_directory = (PROJECT_ROOT / "scenes" / "aarhustrojborg" / "mobility_scenarios")

    input_path = scenario_directory / "train.csv"
    output_path = scenario_directory / "train_demands.csv"
    metadata_path = scenario_directory / "train_demands.yaml"

    #counting individuals users, not a mover row as a mover row can contian a groupe
    users_per_scenario = {}

    with input_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            scenario_id = row["scenario_id"]
            users_per_scenario[scenario_id] = (users_per_scenario.get(scenario_id, 0) + int(row["number_of_users"]))

    expected_users = 6
    for scenario_id, count in users_per_scenario.items():
        if count != expected_users:
            raise ValueError(f"{scenario_id}: expected {expected_users} users, got {count}")

    rng = np.random.default_rng(args.seed)
    rows = []

    for scenario_id in sorted(users_per_scenario):
        for user_id in range(expected_users):
            demand = rng.uniform(args.minimum_mbps, args.maximum_mbps,)
            rows.append({
                "scenario_id": scenario_id,
                "user_id": user_id,
                "demand_mbps": round(float(demand), 6),
            }) 

    if output_path.exists() or metadata_path.exists():
        raise FileExistsError("Demand output already exists. Review it before replacing it.")

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["scenario_id", "user_id", "demand_mbps"],)
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "source": str(input_path.relative_to(PROJECT_ROOT)),
        "distribution": "independent_uniform_per_individual",
        "minimum_mbps": args.minimum_mbps,
        "maximum_mbps": args.maximum_mbps,
        "demand_seed": args.seed,
        "fixed_within_episode": True,
        "scenarios": len(users_per_scenario),
        "users_per_scenario": expected_users,
        "rows": len(rows),
        "status": "provisional_training_pilot",
    }
    metadata_path.write_text(
        yaml.safe_dump(metadata, sort_keys=False),
        encoding="utf-8",
    )

    print(f"Wrote {len(rows)} demands for " f"{len(users_per_scenario)} training scenarios.")

if __name__ == "__main__":
 main()


