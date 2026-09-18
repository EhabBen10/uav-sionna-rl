"""Run the movement pilot on five training scenarios per configuration."""

import csv
from collections import defaultdict
from pathlib import Path
import subprocess
import sys

import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from uav_rl.configuration import ProjectConfig


def calibrated_scenarios(calibration_csv, scenarios_per_configuration,):
    """Return the completed 300-step calibration IDs by configuration."""
    by_configuration = defaultdict(list)

    with calibration_csv.open(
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
        if len(scenario_ids) < scenarios_per_configuration:
            raise RuntimeError(
                f"{configuration} has only {len(scenario_ids)} "
                "completed calibration scenarios."
            )

    return by_configuration


def choose_scenarios(by_configuration, scenarios_per_configuration, seed,):
    """Select five calibrated scenarios per configuration."""
    rng = np.random.default_rng(seed)
    selected = []

    for configuration in sorted(by_configuration):
        candidates = sorted(by_configuration[configuration])

        chosen = rng.choice(
            candidates,
            size=scenarios_per_configuration,
            replace=False,
        )

        for scenario_id in sorted(chosen):
            selected.append({
                "configuration": configuration,
                "scenario_id": str(scenario_id),
            })
    return selected


def validate_selection(selected, by_configuration, scenarios_per_configuration):
    """Ensure a saved selection is balanced and fully calibrated."""
    expected_total = 7 * scenarios_per_configuration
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
        if counts[configuration] != scenarios_per_configuration:
            raise RuntimeError(
                f"{configuration} has {counts[configuration]} selected "
                f"scenarios; expected {scenarios_per_configuration}."
            )

def main():
    settings = ProjectConfig()

    calibration_csv = (
        settings.calibration_directory
        / "initialization.csv"
    )
    output_directory = settings.movement_pilot_directory
    selection_csv = output_directory / "selected_scenarios.csv"

    scenarios_per_configuration = int(
        settings.movement_pilot["scenarios_per_configuration"]
    )
    seed = settings.seed
    output_directory.mkdir(parents=True, exist_ok=True)
    by_configuration = calibrated_scenarios(calibration_csv, scenarios_per_configuration,)

    if selection_csv.exists():
        # Reuse the original selection when resuming.
        with selection_csv.open(
            newline="", encoding="utf-8"
        ) as file:
            selected = list(csv.DictReader(file))
    else:
        selected = choose_scenarios(by_configuration, scenarios_per_configuration, seed,)

        with selection_csv.open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["configuration", "scenario_id"],
            )
            writer.writeheader()
            writer.writerows(selected)

    validate_selection(selected, by_configuration,scenarios_per_configuration)

    print(f"Running {len(selected)} selected training scenarios")

    for index, row in enumerate(selected, start=1):
        scenario_id = row["scenario_id"]
        summary_path = (
            output_directory / scenario_id / "summary.yaml"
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
