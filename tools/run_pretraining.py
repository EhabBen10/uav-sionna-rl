"""Offline regression to greedy action scores with held-out whole scenarios.

Targets are immediate satisfaction scores, not long-term Q-values.
No checkpoint is loaded: every invocation starts a fresh model.
"""
from pathlib import Path
import copy
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

DEMONSTRATIONS_PATH = (
    PROJECT_ROOT / "outputs" / "demand_300s_seed41"
    / "pretraining_data" / "greedy_train_no_future_all_scores.npz"
)
RUN_NAME = "greedy_pretrain_score_mse_lr001_scenario_split_seed41"
SEED = 41
EPOCHS = 30
VALIDATION_FRACTION = 0.10
HIDDEN_LAYERS = 2
HIDDEN_DIM = 256
LEARNING_RATE = 0.001
BATCH_SIZE = 64
TARGET_SYNC_RATE = 100

def load_demonstrations(
    path,
    training_dataset,
    maximum_steps,
):
    with np.load(path, allow_pickle=False) as saved:
        data = {
            key: saved[key]
            for key in saved.files
        }

    required = {
        "states",
        "actions",
        "rewards",
        "next_states",
        "dones",
        "masks",
        "next_masks",
        "scenario_ids",
        "action_scores",
    }

    if not required.issubset(data):
        missing = required - set(data)

        raise ValueError(
            f"Demonstration file is missing fields: {missing}"
        )

    count = len(data["actions"])

    if count == 0:
        raise ValueError(
            "The demonstration file is empty."
        )

    if any(
        len(data[key]) != count
        for key in required
    ):
        raise ValueError(
            "Demonstration arrays have different lengths."
        )

    for key in (
        "actions",
        "rewards",
        "dones",
        "scenario_ids",
    ):
        if data[key].shape != (count,):
            raise ValueError(
                f"Unexpected shape for {key}."
            )

    for key in (
        "states",
        "next_states",
        "masks",
        "next_masks",
    ):
        if data[key].ndim != 2:
            raise ValueError(
                f"{key} must be two-dimensional."
            )

    if (
        data["states"].shape
        != data["next_states"].shape
    ):
        raise ValueError(
            "Current and next observations do not match."
        )

    if (
        data["masks"].shape
        != data["next_masks"].shape
    ):
        raise ValueError(
            "Current and next action masks do not match."
        )

    for key in (
        "states",
        "next_states",
        "rewards",
    ):
        if not np.isfinite(data[key]).all():
            raise ValueError(
                f"{key} contains non-finite values."
            )

    if not np.issubdtype(
        data["actions"].dtype,
        np.integer,
    ):
        raise ValueError(
            "Actions must be integers."
        )

    for key in (
        "dones",
        "masks",
        "next_masks",
    ):
        if data[key].dtype != np.dtype(bool):
            raise ValueError(
                f"{key} must contain booleans."
            )

    action_count = data["masks"].shape[1]
    actions = data["actions"]

    if (
        np.any(actions < 0)
        or np.any(actions >= action_count)
    ):
        raise ValueError(
            "An action is outside the action space."
        )

    if not data["masks"].any(axis=1).all():
        raise ValueError(
            "A state has no valid actions."
        )

    if not data["next_masks"].any(axis=1).all():
        raise ValueError(
            "A next state has no valid actions."
        )

    if not data["masks"][
        np.arange(count),
        actions,
    ].all():
        raise ValueError(
            "A demonstrated action is invalid."
        )

    scores = data["action_scores"]
    masks = data["masks"]

    if scores.shape != masks.shape:
        raise ValueError("Expected one score per action in each state.")

    if not np.isfinite(scores[masks]).all():
        raise ValueError("Valid actions must have finite scores.")

    if not np.isnan(scores[~masks]).all():
        raise ValueError("Invalid actions must have NaN scores.")

    if np.any((scores[masks] < 0) | (scores[masks] > 1)):
        raise ValueError("Satisfaction scores must be between 0 and 1.")

    best_scores = np.where(masks, scores, -np.inf).max(axis=1)
    selected_scores = scores[np.arange(count), actions]
    if not np.allclose(selected_scores, best_scores, rtol=0, atol=1e-8):
        raise ValueError("Demonstrated actions must maximize the valid expert scores.")

    saved_ids, counts = np.unique(
        data["scenario_ids"],
        return_counts=True,
    )

    if (
        set(saved_ids.tolist())
        != set(training_dataset.scenario_ids)
    ):
        raise ValueError(
            "The demonstration file does not contain "
            "the complete training scenario set."
        )

    if np.any(counts != maximum_steps):
        raise ValueError(
            "Some training scenarios have "
            "an unexpected step count."
        )

    return data


def split_scenarios(data, fraction=VALIDATION_FRACTION, seed=SEED):
    """Partition entire trajectories, never individual transitions."""
    scenario_ids = np.unique(data["scenario_ids"])
    if len(scenario_ids) < 2 or not 0 < fraction < 1:
        raise ValueError("Need at least two scenarios and a fraction between 0 and 1.")
    shuffled_ids = np.random.default_rng(seed).permutation(scenario_ids)
    validation_count = min(
        len(scenario_ids) - 1,
        max(1, int(np.ceil(len(scenario_ids) * fraction))),
    )
    validation_ids = np.sort(shuffled_ids[:validation_count])
    training_ids = np.sort(shuffled_ids[validation_count:])
    validation_rows = np.isin(data["scenario_ids"], validation_ids)
    # Only these arrays are used by imitation training.
    keys = ("states", "actions", "action_scores", "masks", "scenario_ids")
    training = {key: data[key][~validation_rows] for key in keys}
    validation = {key: data[key][validation_rows] for key in keys}
    return training, validation, training_ids, validation_ids


def make_loader(data, shuffle=False):
    dataset = TensorDataset(
        torch.as_tensor(data["states"], dtype=torch.float32),
        torch.as_tensor(data["action_scores"], dtype=torch.float32),
        torch.as_tensor(data["actions"], dtype=torch.long),
        torch.as_tensor(data["masks"], dtype=torch.bool),
    )
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(SEED),
        num_workers=0,
    )


def pretrain_one_epoch(agent, loader):
    agent.policy_dqn.train()
    total_squared_error = 0.0
    total_valid = 0
    for states, scores, actions, masks in loader:
        predictions = agent.policy_dqn(states)
        # Index BEFORE arithmetic: invalid target scores contain NaN.
        loss = F.mse_loss(predictions[masks], scores[masks])
        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite training loss.")
        agent.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.policy_dqn.parameters(), 10.0)
        agent.optimizer.step()
        valid_count = masks.sum().item()
        total_squared_error += loss.item() * valid_count
        total_valid += valid_count
    if total_valid == 0:
        raise ValueError("Cannot train on an empty split.")
    return total_squared_error / total_valid


@torch.no_grad()
def evaluate_imitation(agent, loader, num_actions):
    """Score MSE, mean expert score gap, and action agreement diagnostics."""
    agent.policy_dqn.eval()
    confusion = torch.zeros((num_actions, num_actions), dtype=torch.long)
    total_squared_error = 0.0
    total_valid = 0
    total_score_gap = 0.0
    for states, scores, actions, masks in loader:
        predicted_scores = agent.policy_dqn(states)
        if not torch.isfinite(predicted_scores[masks]).all().item():
            raise RuntimeError("Non-finite validation predictions.")
        total_squared_error += F.mse_loss(
            predicted_scores[masks], scores[masks], reduction="sum"
        ).item()
        total_valid += masks.sum().item()
        predictions = predicted_scores.masked_fill(~masks, -torch.inf).argmax(dim=1)
        best_scores = scores.masked_fill(~masks, -torch.inf).max(dim=1).values
        chosen_scores = scores.gather(1, predictions.unsqueeze(1)).squeeze(1)
        total_score_gap += (best_scores - chosen_scores).sum().item()
        confusion += torch.bincount(
            actions * num_actions + predictions,
            minlength=num_actions ** 2,
        ).reshape(num_actions, num_actions)
    support = confusion.sum(dim=1)
    present = support > 0
    recall = confusion.diag().double() / support.clamp_min(1)
    count = support.sum().item()
    if count == 0:
        raise ValueError("Cannot evaluate an empty split.")
    return {
        "mse": total_squared_error / total_valid,
        "score_gap": total_score_gap / count,
        "accuracy": confusion.diag().sum().item() / count,
        "balanced_accuracy": recall[present].mean().item(),
        "recall": [float(recall[a]) if present[a] else None for a in range(num_actions)],
        "confusion_matrix": confusion.tolist(),
    }


def save_checkpoint(path, checkpoint):
    temporary_path = path.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def build_checkpoint(agent, epoch, observation_size, num_actions, options, train, validation):
    # For DQN fine-tuning, load network weights with a fresh optimizer.
    # Stored optimizer state belongs to score-regression pretraining.
    agent.target_dqn.load_state_dict(agent.policy_dqn.state_dict())
    checkpoint = agent.get_checkpoint_state()
    checkpoint.update({
        "pretraining_epoch": epoch,
        "training_episode": 0,
        "total_training_steps": 0,
        "architecture": {
            "observation_size": observation_size,
            "num_actions": num_actions,
            "hidden_dim": HIDDEN_DIM,
            "hidden_layers": HIDDEN_LAYERS,
        },
        "pretraining_options": options,
        "training_metrics": train,
        "validation_metrics": validation,
    })
    return checkpoint


def print_diagnostics(metrics, label):
    confusion = np.asarray(metrics["confusion_matrix"])
    print(f"\n{label}: confusion matrix (rows=expert, columns=prediction)")
    print(confusion)
    frequencies = confusion.sum(axis=0) / confusion.sum()
    for action, recall in enumerate(metrics["recall"]):
        recall_text = "N/A" if recall is None else f"{recall:.2%}"
        print(f"Action {action}: recall={recall_text} | predicted={frequencies[action]:.2%}")


def main():
    # No Sionna/channel/environment imports are needed for offline imitation.
    from uav_rl.agent import DQNAgent
    from uav_rl.configuration import ProjectConfig
    from uav_rl.experiment import ExperimentManager
    from uav_rl.mobility import MobilityNetwork
    from uav_rl.scenarios import ScenarioDataset

    if EPOCHS < 1:
        raise ValueError("EPOCHS must be positive.")
    settings = ProjectConfig(DEMONSTRATIONS_PATH.with_suffix(".yaml"))
    training_options = settings.training
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    network = MobilityNetwork.from_csv(settings.mobility_routes_path)
    scenarios = ScenarioDataset(
        csv_path=settings.scenario_csv("train"),
        demands_path=settings.demands_csv("train"),
        network=network,
        expected_users=settings.number_of_users,
    )
    data = load_demonstrations(DEMONSTRATIONS_PATH, scenarios, settings.maximum_steps)
    observation_size = data["states"].shape[1]
    num_actions = data["masks"].shape[1]
    for key in ("states", "next_states"):
        if np.any(np.abs(data[key]) > 1.00001):
            raise ValueError(f"{key} contains values outside [-1, 1]; check data generation.")

    training, validation, training_ids, validation_ids = split_scenarios(data)
    validation_counts = np.bincount(validation["actions"], minlength=num_actions)
    training_loader = make_loader(training, shuffle=True)
    training_eval_loader = make_loader(training)
    validation_loader = make_loader(validation)

    # Always start fresh; no previous checkpoint has seen the held-out scenarios.
    agent = DQNAgent(
        observation_size=observation_size,
        num_actions=num_actions,
        learning_rate=LEARNING_RATE,
        discount_factor=training_options["discount_factor"],
        epsilon_start=training_options["epsilon_start"],
        epsilon_min=training_options["epsilon_min"],
        epsilon_decay=training_options["epsilon_decay"],
        replay_memory_size=training_options["replay_memory_size"],
        mini_batch_size=BATCH_SIZE,
        target_sync_rate=TARGET_SYNC_RATE,
        hidden_layers=HIDDEN_LAYERS,
        double_dqn=training_options.get("double_dqn", False),
    )
    experiment = ExperimentManager(
        output_root=settings.experiment_directory / "pretraining",
        run_name=RUN_NAME,
    )
    # Refuses to overwrite an existing experiment directory.
    experiment.create_run_directory()
    options = {
        "demonstrations_path": str(DEMONSTRATIONS_PATH),
        "epochs": EPOCHS,
        "seed": SEED,
        "objective": "expert_action_score_regression",
        "loss": "masked_mse",
        "targets": "immediate_satisfaction",
        "hidden_layers": HIDDEN_LAYERS,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "validation_fraction": VALIDATION_FRACTION,
        "split_unit": "scenario_id",
        "training_scenario_ids": training_ids.tolist(),
        "validation_scenario_ids": validation_ids.tolist(),
        "checkpoint_selection": "minimum_validation_score_gap_then_mse",
    }
    config = copy.deepcopy(settings.raw)
    config["experiment"].update({"id": RUN_NAME, "seed": SEED})
    config["training"].update({
        "hidden_layers": HIDDEN_LAYERS,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "target_sync_rate": TARGET_SYNC_RATE,
        "action_masking": True,
    })
    config["pretraining"] = options
    experiment.save_config(config)

    print(
        f"\nFresh imitation pretraining: {observation_size} inputs, "
        f"{HIDDEN_LAYERS} hidden layers of {HIDDEN_DIM}, {num_actions} actions\n"
        f"Training: {len(training_ids)} scenarios, {len(training['actions'])} transitions\n"
        f"Validation: {len(validation_ids)} scenarios, {len(validation['actions'])} transitions\n"
        f"Epochs: {EPOCHS} | LR: {LEARNING_RATE} | batch size: {BATCH_SIZE}\n"
        "Loss: mean squared error over valid action scores",
        flush=True,
    )
    train_counts = np.bincount(training["actions"], minlength=num_actions)
    print(f"Training action counts: {train_counts.tolist()}")
    print(f"Validation action counts: {validation_counts.tolist()}")

    best_key = (float("inf"), float("inf"))
    best_epoch = None
    best_metrics = None
    best_path = experiment.run_directory / "pretrained_checkpoint.pt"
    for epoch in range(1, EPOCHS + 1):
        train_mse = pretrain_one_epoch(agent, training_loader)
        train_metrics = evaluate_imitation(agent, training_eval_loader, num_actions)
        val_metrics = evaluate_imitation(agent, validation_loader, num_actions)
        selection_key = (val_metrics["score_gap"], val_metrics["mse"])
        is_best = selection_key < best_key
        checkpoint = build_checkpoint(
            agent, epoch, observation_size, num_actions, options, train_metrics, val_metrics,
        )
        checkpoint["training_mse"] = train_mse
        save_checkpoint(experiment.run_directory / f"checkpoint_epoch_{epoch:03d}.pt", checkpoint)
        if is_best:
            best_key = selection_key
            best_epoch = epoch
            best_metrics = copy.deepcopy(val_metrics)
            save_checkpoint(best_path, checkpoint)
            np.savetxt(
                experiment.run_directory / "best_validation_confusion_matrix.csv",
                val_metrics["confusion_matrix"], fmt="%d", delimiter=",",
            )
        print(
            f"Epoch {epoch}/{EPOCHS} | training_mse={train_mse:.6f}\n"
            f"  train: mse={train_metrics['mse']:.6f} score_gap={train_metrics['score_gap']:.6f} "
            f"accuracy={train_metrics['accuracy']:.2%} "
            f"balanced_accuracy={train_metrics['balanced_accuracy']:.2%}\n"
            f"  val:   mse={val_metrics['mse']:.6f} score_gap={val_metrics['score_gap']:.6f} "
            f"accuracy={val_metrics['accuracy']:.2%} "
            f"balanced_accuracy={val_metrics['balanced_accuracy']:.2%}"
            + (" | saved best" if is_best else ""),
            flush=True,
        )
        row = {
            "pretraining_epoch": epoch,
            "training_mse": train_mse,
            "is_best": is_best,
        }
        for name, metrics in (("train", train_metrics), ("validation", val_metrics)):
            for key in ("mse", "score_gap", "accuracy", "balanced_accuracy"):
                row[f"{name}_{key}"] = metrics[key]
            for action, recall in enumerate(metrics["recall"]):
                row[f"{name}_recall_action_{action}"] = recall
        experiment.append_csv_rows("pretraining_metrics.csv", [row])

    # Do not overwrite the selected checkpoint with the last epoch.
    print_diagnostics(best_metrics, f"Best validation epoch {best_epoch}")
    print(
        f"\nBest epoch: {best_epoch}\n"
        f"Best validation score gap: {best_key[0]:.6f}\n"
        f"Validation MSE at selected epoch: {best_key[1]:.6f}\n"
        f"Checkpoint: {best_path}\n"
        "Sionna service-quality evaluation has not been run.",
        flush=True,
    )


if __name__ == "__main__":
    main()
