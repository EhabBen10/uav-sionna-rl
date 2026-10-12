"""Offline imitation pretraining with a held-out split of whole scenarios.

Copy this file to tools/run_pretraining.py in the project before running it.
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
    / "pretraining_data" / "greedy_train_no_future.npz"
)
RUN_NAME = "greedy_pretrain_weighted_ce_lr001_scenario_split_seed41"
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
    keys = ("states", "actions", "masks", "scenario_ids")
    training = {key: data[key][~validation_rows] for key in keys}
    validation = {key: data[key][validation_rows] for key in keys}
    return training, validation, training_ids, validation_ids


def make_class_weights(actions, num_actions):
    counts = np.bincount(actions, minlength=num_actions)
    if np.any(counts == 0):
        raise ValueError(
            f"Training split is missing actions {np.flatnonzero(counts == 0).tolist()}. "
            "Review scenario coverage before training."
        )
    return torch.tensor(len(actions) / (num_actions * counts), dtype=torch.float32)


def make_loader(data, shuffle=False):
    dataset = TensorDataset(
        torch.as_tensor(data["states"], dtype=torch.float32),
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


def pretrain_one_epoch(agent, loader, class_weights):
    agent.policy_dqn.train()
    total_loss = 0.0
    total_weight = 0.0
    for states, actions, masks in loader:
        logits = agent.policy_dqn(states).masked_fill(~masks, -torch.inf)
        loss = F.cross_entropy(logits, actions, weight=class_weights)
        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite training loss.")
        agent.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.policy_dqn.parameters(), 10.0)
        agent.optimizer.step()
        # Weighted CE divides by the sum of target-class weights, not batch size.
        batch_weight = class_weights[actions].sum().item()
        total_loss += loss.item() * batch_weight
        total_weight += batch_weight
    return total_loss / total_weight


@torch.no_grad()
def evaluate_imitation(agent, loader, num_actions):
    """Unweighted loss, accuracy, and macro recall on the supplied split."""
    agent.policy_dqn.eval()
    confusion = torch.zeros((num_actions, num_actions), dtype=torch.long)
    total_loss = 0.0
    for states, actions, masks in loader:
        logits = agent.policy_dqn(states).masked_fill(~masks, -torch.inf)
        total_loss += F.cross_entropy(logits, actions, reduction="sum").item()
        predictions = logits.argmax(dim=1)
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
        "loss": total_loss / count,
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
    # Every saved checkpoint is usable as a DQN initialization.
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
    class_weights = make_class_weights(training["actions"], num_actions)
    validation_counts = np.bincount(validation["actions"], minlength=num_actions)
    if np.any(validation_counts == 0):
        raise ValueError(
            "Validation split must contain every action for seven-action balanced accuracy. "
            f"Counts: {validation_counts.tolist()}. Review scenario coverage."
        )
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
        "objective": "imitation_only",
        "loss": "weighted_cross_entropy",
        "class_weights": class_weights.tolist(),
        "hidden_layers": HIDDEN_LAYERS,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "validation_fraction": VALIDATION_FRACTION,
        "split_unit": "scenario_id",
        "training_scenario_ids": training_ids.tolist(),
        "validation_scenario_ids": validation_ids.tolist(),
        "checkpoint_selection": "maximum_validation_balanced_accuracy",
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
        "Loss: class-weighted cross-entropy (weights from training split only)\n"
        f"Class weights: {class_weights.tolist()}",
        flush=True,
    )
    train_counts = np.bincount(training["actions"], minlength=num_actions)
    majority_action = int(train_counts.argmax())
    print(f"Training action counts: {train_counts.tolist()}")
    print(f"Validation action counts: {validation_counts.tolist()}")
    print(
        f"Always-action-{majority_action} baseline: "
        f"train accuracy={train_counts[majority_action] / train_counts.sum():.2%}, "
        f"val accuracy={validation_counts[majority_action] / validation_counts.sum():.2%}, "
        f"balanced accuracy={1 / num_actions:.2%}",
        flush=True,
    )

    best_score = -float("inf")
    best_epoch = None
    best_metrics = None
    best_path = experiment.run_directory / "pretrained_checkpoint.pt"
    for epoch in range(1, EPOCHS + 1):
        weighted_loss = pretrain_one_epoch(agent, training_loader, class_weights)
        train_metrics = evaluate_imitation(agent, training_eval_loader, num_actions)
        val_metrics = evaluate_imitation(agent, validation_loader, num_actions)
        is_best = val_metrics["balanced_accuracy"] > best_score
        checkpoint = build_checkpoint(
            agent, epoch, observation_size, num_actions, options, train_metrics, val_metrics,
        )
        checkpoint["training_weighted_loss"] = weighted_loss
        save_checkpoint(experiment.run_directory / f"checkpoint_epoch_{epoch:03d}.pt", checkpoint)
        if is_best:
            best_score = val_metrics["balanced_accuracy"]
            best_epoch = epoch
            best_metrics = copy.deepcopy(val_metrics)
            save_checkpoint(best_path, checkpoint)
            np.savetxt(
                experiment.run_directory / "best_validation_confusion_matrix.csv",
                val_metrics["confusion_matrix"], fmt="%d", delimiter=",",
            )
        print(
            f"Epoch {epoch}/{EPOCHS} | weighted_train_loss={weighted_loss:.4f}\n"
            f"  train: loss={train_metrics['loss']:.4f} "
            f"accuracy={train_metrics['accuracy']:.2%} "
            f"balanced_accuracy={train_metrics['balanced_accuracy']:.2%}\n"
            f"  val:   loss={val_metrics['loss']:.4f} "
            f"accuracy={val_metrics['accuracy']:.2%} "
            f"balanced_accuracy={val_metrics['balanced_accuracy']:.2%}"
            + (" | saved best" if is_best else ""),
            flush=True,
        )
        row = {
            "pretraining_epoch": epoch,
            "training_weighted_loss": weighted_loss,
            "is_best": is_best,
        }
        for name, metrics in (("train", train_metrics), ("validation", val_metrics)):
            for key in ("loss", "accuracy", "balanced_accuracy"):
                row[f"{name}_{key}"] = metrics[key]
            for action, recall in enumerate(metrics["recall"]):
                row[f"{name}_recall_action_{action}"] = recall
        experiment.append_csv_rows("pretraining_metrics.csv", [row])

    # Do not overwrite the selected checkpoint with the last epoch.
    print_diagnostics(best_metrics, f"Best validation epoch {best_epoch}")
    print(
        f"\nBest epoch: {best_epoch}\n"
        f"Best validation balanced accuracy: {best_score:.2%}\n"
        f"Checkpoint: {best_path}\n"
        "Sionna service-quality evaluation has not been run.",
        flush=True,
    )


if __name__ == "__main__":
    main()
