from pathlib import Path

import torch
import yaml
import csv


class ExperimentManager:
    def __init__(self, output_root: Path, run_name: str,) -> None:
        self.run_directory = output_root / run_name

    def create_run_directory(self) -> None:
        if self.run_directory.exists():
            raise FileExistsError(
                f"Run already exists: {self.run_directory}"
            )

        self.run_directory.mkdir(parents=True)

    
    def save_checkpoint(self, checkpoint_state: dict, filename: str = "checkpoint.pt",) -> None:
        torch.save(checkpoint_state, self.run_directory / filename,)

    def load_checkpoint(self) -> dict:
        return torch.load(self.run_directory / "checkpoint.pt", map_location=torch.device("cpu"), weights_only=False,)

    def save_config(self, config: dict,) -> None:
        with(self.run_directory / "config.yaml").open("w", encoding="utf-8") as file:
            yaml.safe_dump(config, file, sort_keys=False)
            
    def append_training_metrics(self, metrics: dict) -> None:
        self.append_csv_rows(
            "training_metrics.csv",
            [metrics],
        )

    def append_csv_rows(self, filename: str, rows: list[dict],) -> None:
        if not rows:
            return

        output_path = self.run_directory / filename

        with output_path.open(
            "a",
            encoding="utf-8",
            newline="",
        ) as output_file:
            writer = csv.DictWriter(
                output_file,
                fieldnames=list(rows[0]),
            )

            if output_file.tell() == 0:
                writer.writeheader()

            writer.writerows(rows)
