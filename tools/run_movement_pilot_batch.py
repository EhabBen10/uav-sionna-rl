"""Run the movement pilot on five training scenarios per configuration."""

import csv
from collections import defaultdict
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV = (
    ROOT
    / "scenes"
    / "aarhustrojborg"
    / "mobility_scenarios"
    / "train.csv"
)
OUTPUT_DIR = ROOT / "outputs" / "movement_pilot"
SELECTION_CSV = OUTPUT_DIR / "selected_scenarios.csv"

SCENARIOS_PER_CONFIGURATION = 5
SELECTION_SEED = 41

def choose_scenarios():
    group_sizes = defaultdict(list)

    # Serveral CSV rows can share one scenario_id
    # each row describes one mover's route.
    with TRAIN_CSV.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            group_sizes[row["scenario_id"]].append(
                int(row["number_of_users"])
            )
    by_configuration = defaultdict(list)

    for scenario_id, sizes in group_sizes.items():
        configuration = '+'.join(str(size) for size in sorted(sizes))
        by_configuration[configuration].append(scenario_id)

    rng = np.random.default_rng(SELECTION_SEED)
    selected = []

    for configuration in sorted(by_configuration):
        candidates = sorted(by_configuration[configuration])

        chosen = rng.choice(candidates,size=SCENARIOS_PER_CONFIGURATION, replace=False)

        for scenario_id in sorted(chosen):
            selected.append({
                "configuration": configuration,
                "scenario_id": str(scenario_id),
            })
    return selected

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if SELECTION_CSV.exists():
        # Reuse the original selection when resuming.
        with SELECTION_CSV.open(
            newline="", encoding="utf-8"
        ) as file:
            selected = list(csv.DictReader(file))
    else:
        selected = choose_scenarios()

        with SELECTION_CSV.open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["configuration", "scenario_id"],
            )
            writer.writeheader()
            writer.writerows(selected)

    if len(selected) != 7 * SCENARIOS_PER_CONFIGURATION:
        raise RuntimeError(
            f"Expected 35 selected scenarios, found {len(selected)}"
        )

    print(f"Running {len(selected)} selected training scenarios")

    for index, row in enumerate(selected, start=1):
        scenario_id = row["scenario_id"]
        summary_path = (
            OUTPUT_DIR / scenario_id / "summary.yaml"
        )

        if summary_path.exists():
            print(
                f"[{index}/{len(selected)}] Skip {scenario_id}",
                flush=True,
            )
            continue

        print(
            f"[{index}/{len(selected)}] Run {scenario_id} "
            f"({row['configuration']})",
            flush=True,
        )

        subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools" / "pilot_movement.py"),
                "--scenario",
                scenario_id,
            ],
            check=True,
        )

    print("Batch finished")


if __name__ == "__main__":
    main()