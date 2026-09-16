"""Run the movement pilot on five training scenarios per configuration."""

import csv
from collections import defaultdict
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_SCENARIOS_CSV = (
    ROOT
    / "outputs"
    / "demand_calibration_stratified20_each_scenario_300steps"
    / "initialization.csv"
)
OUTPUT_DIR = ROOT / "outputs" / "movement_pilot_300steps"
SELECTION_CSV = OUTPUT_DIR / "selected_scenarios.csv"

SCENARIOS_PER_CONFIGURATION = 5
SELECTION_SEED = 41

def calibrated_scenarios():
    """Return the completed 300-step calibration IDs by configuration."""
    by_configuration = defaultdict(list)

    with CALIBRATION_SCENARIOS_CSV.open(
        newline="", encoding="utf-8"
    ) as file:
        for row in csv.DictReader(file):
            by_configuration[row["configuration"]].append(
                row["scenario_id"]
            )

    if len(by_configuration) != 7:
        raise RuntimeError(
            f"Expected 7 calibrated configurations, "
            f"found {len(by_configuration)}."
        )

    for configuration, scenario_ids in by_configuration.items():
        if len(scenario_ids) < SCENARIOS_PER_CONFIGURATION:
            raise RuntimeError(
                f"{configuration} has only {len(scenario_ids)} "
                "completed calibration scenarios."
            )

    return by_configuration


def choose_scenarios(by_configuration):
    """Select five calibrated scenarios per configuration."""
    rng = np.random.default_rng(SELECTION_SEED)
    selected = []

    for configuration in sorted(by_configuration):
        candidates = sorted(by_configuration[configuration])

        chosen = rng.choice(
            candidates,
            size=SCENARIOS_PER_CONFIGURATION,
            replace=False,
        )

        for scenario_id in sorted(chosen):
            selected.append({
                "configuration": configuration,
                "scenario_id": str(scenario_id),
            })
    return selected


def validate_selection(selected, by_configuration):
    """Ensure a saved selection is balanced and fully calibrated."""
    expected_total = 7 * SCENARIOS_PER_CONFIGURATION
    if len(selected) != expected_total:
        raise RuntimeError(
            f"Expected {expected_total} selected scenarios, "
            f"found {len(selected)}."
        )

    calibrated = {
        configuration: set(scenario_ids)
        for configuration, scenario_ids in by_configuration.items()
    }
    counts = defaultdict(int)
    seen = set()

    for row in selected:
        configuration = row["configuration"]
        scenario_id = row["scenario_id"]
        if scenario_id in seen:
            raise RuntimeError(f"Duplicate selected scenario: {scenario_id}")
        if scenario_id not in calibrated.get(configuration, set()):
            raise RuntimeError(
                f"{scenario_id} is not a completed calibrated scenario "
                f"for configuration {configuration}."
            )
        seen.add(scenario_id)
        counts[configuration] += 1

    for configuration in calibrated:
        if counts[configuration] != SCENARIOS_PER_CONFIGURATION:
            raise RuntimeError(
                f"{configuration} has {counts[configuration]} selected "
                f"scenarios; expected {SCENARIOS_PER_CONFIGURATION}."
            )

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    by_configuration = calibrated_scenarios()

    if SELECTION_CSV.exists():
        # Reuse the original selection when resuming.
        with SELECTION_CSV.open(
            newline="", encoding="utf-8"
        ) as file:
            selected = list(csv.DictReader(file))
    else:
        selected = choose_scenarios(by_configuration)

        with SELECTION_CSV.open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["configuration", "scenario_id"],
            )
            writer.writeheader()
            writer.writerows(selected)

    validate_selection(selected, by_configuration)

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
