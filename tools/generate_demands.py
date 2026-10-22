"""Assign episode-fixed individual demands to all existing mobility splits.

One generator seeded from experiment.seed is used in the fixed order
train, validation, test. Existing mobility routes and speeds are never changed.
"""

import csv
from pathlib import Path
import sys

import numpy as np
import yaml
import argparse
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from uav_rl.configuration import ProjectConfig

SPLITS = ("train", "validation", "test")


def scenario_user_counts(path: Path, expected_users: int) -> dict[str, int]:
    counts: dict[str, int] = {}
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required = {"scenario_id", "number_of_users"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing {sorted(missing)}")
        for row in reader:
            scenario_id = row["scenario_id"]
            count = int(row["number_of_users"])
            if count < 1:
                raise ValueError(f"{scenario_id} has an empty mover")
            counts[scenario_id] = counts.get(scenario_id, 0) + count
    if not counts:
        raise ValueError(f"No scenarios in {path}")
    for scenario_id, count in counts.items():
        if count != expected_users:
            raise ValueError(
                f"{scenario_id}: expected {expected_users} users, got {count}"
            )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "baseline.yaml",
    )
    args = parser.parse_args()
    settings = ProjectConfig(args.config)

    minimum = settings.demand_minimum_mbps
    maximum = settings.demand_maximum_mbps
    seed = settings.seed
    expected_users = settings.number_of_users
    # Validate all inputs and destinations before generating any demands.
    counts_by_split = {}
    for split in SPLITS:
        source = settings.scenario_csv(split)
        output = settings.demands_csv(split)
        metadata = (
            settings.scenarios_directory
            / f"{split}_demands.yaml"
        )
        if output.exists() or metadata.exists():
            raise FileExistsError(f"Demand output already exists: {output}")
        counts_by_split[split] = scenario_user_counts(source, expected_users)

    rng = np.random.default_rng(seed)
    for split in SPLITS:
        counts = counts_by_split[split]
        source = settings.scenario_csv(split)
        output = settings.demands_csv(split)
        metadata = (
            settings.scenarios_directory
            / f"{split}_demands.yaml"
        )
        rows = [
            {
                "scenario_id": scenario_id,
                "user_id": user_id,
                "demand_mbps": f"{rng.uniform(minimum, maximum):.6f}",
            }
            for scenario_id in sorted(counts)
            for user_id in range(expected_users)
        ]

        with output.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file, fieldnames=["scenario_id", "user_id", "demand_mbps"]
            )
            writer.writeheader()
            writer.writerows(rows)

        metadata.write_text(
            yaml.safe_dump(
                {
                    "source": str(source.relative_to(PROJECT_ROOT)),
                    "distribution": "independent_uniform_per_individual",
                    "minimum_mbps": minimum,
                    "maximum_mbps": maximum,
                    "seed": seed,
                    "split_order": list(SPLITS),
                    "split": split,
                    "fixed_within_episode": True,
                    "scenarios": len(counts),
                    "users_per_scenario": expected_users,
                    "rows": len(rows),
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        print(f"{split}: {len(counts)} scenarios, {len(rows)} individual demands")


if __name__ == "__main__":
    main()
