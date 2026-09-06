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

    
    def save_checkpoint(self, checkpoint_state: dict,) -> None:
        torch.save(checkpoint_state, self.run_directory / "checkpoint.pt",)

    def load_checkpoint(self) -> dict:
        return torch.load(self.run_directory / "checkpoint.pt", map_location=torch.device("cpu"), weights_only=False,)

    def save_config(self, config: dict,) -> None:
        with(self.run_directory / "config.yaml").open("w", encoding="utf-8") as file:
            yaml.safe_dump(config, file, sort_keys=False)
            
    def save_training_metrics(self, metrics: list[dict]) -> None:
        output_path = (self.run_directory / "training_metrics.csv")
        if not metrics: raise ValueError("Metrics dictionary is empty.")

        with output_path.open("w", encoding="utf-8", newline="") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=metrics[0].keys())
            writer.writeheader()
            writer.writerows(metrics)

    def save_evaluation_trajectory(self, trajectory: list) -> None:
        output_path = (self.run_directory / "evaluation_trajectory.csv")

        if not trajectory: raise ValueError("Evaluation trajectory is empty.")

        with output_path.open("w", encoding="utf-8", newline="",) as output_file:
            writer = csv.DictWriter(output_file, fieldnames=trajectory[0].keys(),)

            writer.writeheader()
            writer.writerows(trajectory)

    def save_evaluation_summary(self, summary: dict) -> None:
        output_path = (self.run_directory / "evaluation_summary.yaml")

        with output_path.open("w",encoding="utf-8",) as output_file:
            yaml.safe_dump(summary, output_file,sort_keys=False,)
