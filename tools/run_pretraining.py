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
from uav_rl.dqn import DQN


DEMONSTRATIONS_PATH = (
    PROJECT_ROOT / "outputs" / "demand_300s_seed41"
    / "pretraining_data" / "greedy_train_no_future_all_scores.npz"
)

data = np.load(DEMONSTRATIONS_PATH)
states = data["states"]
actions = data["actions"]
masks = data["masks"]
scores = data["action_scores"]

assert states.shape[1] == 22
assert masks.shape[1] == 7
assert scores.shape == masks.shape

assert np.all(np.isfinite(states))
assert np.all(masks.any(axis=1))
assert np.all((actions >= 0) & (actions < 7))
assert np.all(masks[np.arange(len(actions)), actions])

# Every valid action must have a finite satisfaction score.
assert np.all(np.isfinite(scores[masks]))

print("Dataset validation passed!")

for key in data.files:
    print(f"{key}: {data[key].shape}, dtype={data[key].dtype}")

SEED = 41
EPOCHS = 50
 
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

scenario_ids = np.unique(data["scenario_ids"])

rng = np.random.default_rng(SEED)
rng.shuffle(scenario_ids)

split_idx = int(0.9 * len(scenario_ids))

train_ids = scenario_ids[:split_idx]
val_ids = scenario_ids[split_idx:]

train_mask = np.isin(data["scenario_ids"], train_ids)
val_mask = np.isin(data["scenario_ids"], val_ids)

print(f"Training samples: {train_mask.sum()}")
print(f"Validation samples: {val_mask.sum()}")

def create_dataset(selection):
    states = torch.tensor(
        data["states"][selection],
        dtype=torch.float32
    )

    actions = torch.tensor(
        data["actions"][selection],
        dtype=torch.long
    )

    masks = torch.tensor(
        data["masks"][selection],
        dtype=torch.bool
    )

    return TensorDataset(states, actions, masks)


def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for states, actions, masks in loader:
        states = states.to(DEVICE)
        actions = actions.to(DEVICE)
        masks = masks.to(DEVICE)

        with torch.set_grad_enabled(training):
            logits = model(states)

            # Exclude invalid UAV movements.
            logits = logits.masked_fill(
                ~masks,
                -1e9
            )

            loss = F.cross_entropy(logits, actions)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        predictions = logits.argmax(dim=1)

        total_correct += (
            predictions == actions
        ).sum().item()

        total_loss += loss.item() * len(actions)
        total_samples += len(actions)

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples
    }

@torch.no_grad()
def evaluate_regret(model, data, selection):
    model.eval()

    states = data["states"][selection]
    masks = data["masks"][selection]
    scores = data["action_scores"][selection]

    predictions = []

    for start in range(0, len(states), 1024):
        end = start + 1024

        batch_states = torch.as_tensor(
            states[start:end],
            dtype=torch.float32,
            device=DEVICE
        )

        batch_masks = torch.as_tensor(
            masks[start:end],
            dtype=torch.bool,
            device=DEVICE
        )

        logits = model(batch_states)

        logits = logits.masked_fill(
            ~batch_masks,
            -1e9
        )

        batch_predictions = logits.argmax(dim=1)

        predictions.append(
            batch_predictions.cpu().numpy()
        )

    predictions = np.concatenate(predictions)

    greedy_scores = np.nanmax(scores, axis=1)

    predicted_scores = scores[
        np.arange(len(predictions)),
        predictions
    ]

    regret = greedy_scores - predicted_scores

    return {
        "mean_regret": float(np.mean(regret)),
        "median_regret": float(np.median(regret)),
        "mean_greedy_satisfaction": float(
            np.mean(greedy_scores)
        ),
        "mean_predicted_satisfaction": float(
            np.mean(predicted_scores)
        )
    }
def main():
    train_dataset = create_dataset(train_mask)
    val_dataset = create_dataset(val_mask)

    train_loader = DataLoader(
        train_dataset,
        batch_size=256,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=256,
        shuffle=False
    )
    model = DQN(
        state_dim=22,
        action_dim=7,
        hidden_dim=256,
        hidden_layers=2
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3
    )

    ## trian
    best_accuracy = -1.0
    best_loss = float("inf")
    best_weights = None
    best_epoch = 0

    for epoch in range(EPOCHS):
        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer
        )

        with torch.no_grad():
            val_metrics = run_epoch(
                model,
                val_loader
            )

        print(
            f"Epoch {epoch + 1:03d} | "
            f"Train loss: {train_metrics['loss']:.4f} | "
            f"Train accuracy: {train_metrics['accuracy']:.2%} | "
            f"Val loss: {val_metrics['loss']:.4f} | "
            f"Val accuracy: {val_metrics['accuracy']:.2%}"
        )

        if (
            val_metrics["accuracy"] > best_accuracy
            or (
                val_metrics["accuracy"] == best_accuracy
                and val_metrics["loss"] < best_loss
            )
        ):
            best_accuracy = val_metrics["accuracy"]
            best_loss = val_metrics["loss"]
            best_epoch = epoch + 1
            best_weights = copy.deepcopy(
                model.state_dict()
            )

    model.load_state_dict(best_weights)

    print(
        f"\nBest model: Epoch {best_epoch} | "
        f"Validation accuracy: {best_accuracy:.2%} | "
        f"Validation loss: {best_loss:.4f}")

    regret_metrics = evaluate_regret(
    model,
    data,
    val_mask
    )

    print("\nValidation satisfaction comparison")

    for key, value in regret_metrics.items():
        print(f"{key}: {value:.4f}")

if __name__ == "__main__":
    main()