from pathlib import Path
import copy
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from uav_rl.agent import DQNAgent
from uav_rl.configuration import ProjectConfig
from uav_rl.experiment import ExperimentManager
from uav_rl.mobility import MobilityNetwork
from uav_rl.scenarios import ScenarioDataset
from uav_rl.trainer import DQNTrainer
from pilot_movement import make_environment


# Change these when starting a new pretraining experiment.
DEMONSTRATIONS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "demand_300s_seed41"
    / "pretraining_data"
    / "greedy_train_no_future.npz"
)

RUN_NAME = "greedy_pretrain_2layers_seed41_v1"

SEED = 41
EPOCHS = 10
VALIDATION_INTERVAL = 5
HIDDEN_LAYERS = 2
LEARNING_RATE = 0.0001
BATCH_SIZE = 64
TARGET_SYNC_RATE = 100

IMITATION_WEIGHT = 1.0
IMITATION_MARGIN = 0.1

def load_demonstrations(path, training_dataset, maximum_steps):
    with np.load(path, allow_pickle=False) as saved:
        data = {key: saved[key] for key in saved.files}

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
        raise ValueError("The demonstration file is missing fields.")

    count = len(data["actions"])
    if count == 0:
        raise ValueError("The demonstration file is empty.")

    if any(len(data[key]) != count for key in required):
        raise ValueError("Demonstration arrays have different lengths.")

    for key in ("actions", "rewards", "dones", "scenario_ids"):
        if data[key].shape != (count,):
            raise ValueError(f"Unexpected shape for {key}.")

    for key in ("states", "next_states", "masks", "next_masks"):
        if data[key].ndim != 2:
            raise ValueError(f"{key} must be a two-dimensional array.")

    if data["states"].shape != data["next_states"].shape:
        raise ValueError("Current and next observations do not match.")

    if data["masks"].shape != data["next_masks"].shape:
        raise ValueError("Current and next action masks do not match.")

    for key in ("states", "next_states", "rewards"):
        if not np.isfinite(data[key]).all():
            raise ValueError(f"{key} contains non-finite values.")

    if not np.issubdtype(data["actions"].dtype, np.integer):
        raise ValueError("Actions must be integers.")

    for key in ("dones", "masks", "next_masks"):
        if data[key].dtype != np.dtype(bool):
            raise ValueError(f"{key} must contain booleans.")

    action_count = data["masks"].shape[1]
    actions = data["actions"]

    if np.any(actions < 0) or np.any(actions >= action_count):
        raise ValueError("An action is outside the action space.")

    if not data["masks"].any(axis=1).all():
        raise ValueError("A state has no valid actions.")

    if not data["next_masks"].any(axis=1).all():
        raise ValueError("A next state has no valid actions.")

    if not data["masks"][np.arange(count), actions].all():
        raise ValueError("A demonstrated action is invalid.")

    saved_ids, counts = np.unique(
        data["scenario_ids"],
        return_counts=True,
    )

    if set(saved_ids.tolist()) != set(training_dataset.scenario_ids):
        raise ValueError(
            "The file does not contain the complete training set. "
            "Wait until demonstration collection finishes."
        )

    if np.any(counts != maximum_steps):
        raise ValueError(
            "Some training scenarios have an unexpected step count."
        )

    return data

def make_loader(data):
    # Keep the networks and training tensors on CPU to match
    # the device handling for the current DQNAgent.
    dataset = TensorDataset(
        torch.as_tensor(data["states"], dtype=torch.float32),
        torch.as_tensor(data["actions"], dtype=torch.int64),
        torch.as_tensor(data["rewards"], dtype=torch.float32),
        torch.as_tensor(data["next_states"], dtype=torch.float32),
        torch.as_tensor(data["dones"], dtype=torch.bool),
        torch.as_tensor(data["masks"], dtype=torch.bool),
        torch.as_tensor(data["next_masks"], dtype=torch.bool),
    )

    generator = torch.Generator().manual_seed(SEED)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

def pretrain_one_epoch(agent, loader):
    agent.policy_dqn.train()
    agent.target_dqn.eval()

    td_sum = 0.0
    imitation_sum = 0.0
    sample_count = 0

    for batch in loader:
        (
            states,
            actions,
            rewards,
            next_states,
            dones,
            masks,
            next_masks,
        ) = batch

        action_indices = actions.unsqueeze(1)

        q_values = agent.policy_dqn(states)
        chosen_q = q_values.gather(
            1, action_indices
        ).squeeze(1)

        # 1. TD loss: estimate discounted future reward.
        with torch.no_grad():
            next_target_q = agent.target_dqn(next_states)

            if agent.double_dqn:
                next_actions = (
                    agent.policy_dqn(next_states)
                    .masked_fill(~next_masks, -torch.inf)
                    .argmax(dim=1, keepdim=True)
                )
                next_q = next_target_q.gather(
                    1, next_actions
                ).squeeze(1)
            else:
                next_q = (
                    next_target_q
                    .masked_fill(~next_masks, -torch.inf)
                    .max(dim=1)
                    .values
                )

            # No future reward after a terminal transition.
            next_q = next_q.masked_fill(dones, 0.0)

            targets = (
                rewards + agent.discount_factor * next_q
            )

        td_loss = agent.loss_fn(chosen_q, targets)

        # 2. Imitation loss: prefer the greedy action over
        # other valid actions by a small margin.
        margins = torch.full_like(q_values, IMITATION_MARGIN)
        margins.scatter_(1, action_indices, 0.0)

        best_competing_q = (
            (q_values + margins)
            .masked_fill(~masks, -torch.inf)
            .max(dim=1)
            .values
        )

        imitation_loss = (
            best_competing_q - chosen_q
        ).mean()

        loss = td_loss + IMITATION_WEIGHT * imitation_loss

        if not torch.isfinite(loss).item():
            raise RuntimeError("Pretraining loss became non-finite.")

        agent.optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            agent.policy_dqn.parameters(),
            max_norm=10.0,
        )

        agent.optimizer.step()
        agent.update_target_network()

        # Epsilon is not decayed during offline pretraining.
        batch_size = len(actions)
        sample_count += batch_size
        td_sum += td_loss.item() * batch_size
        imitation_sum += imitation_loss.item() * batch_size

    return {
        "td_loss": td_sum / sample_count,
        "imitation_loss": imitation_sum / sample_count,
    }


def validate(trainer, validation_env, scenario_ids, experiment, epoch):
    scores = []

    for index, scenario_id in enumerate(scenario_ids, start=1):
        # Your evaluator already disables exploration.
        result = trainer.evaluate(
            env=validation_env,
            scenario_id=scenario_id,
        )

        summary = result["summary"]
        scores.append(summary["mean_satisfaction"])

        experiment.append_csv_rows(
            "validation_scenarios.csv",
            [{"pretraining_epoch": epoch, **summary}],
        )

        print(
            f"Validation {index}/{len(scenario_ids)} "
            f"| satisfaction={summary['mean_satisfaction']:.4f}",
            flush=True,
        )

    # Give each validation scenario equal weight.
    return float(np.mean(scores))


def save_checkpoint(path, checkpoint):
    temporary_path = path.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def main():
    if EPOCHS < 1:
        raise ValueError("EPOCHS must be positive.")

    # Use the configuration that generated the demonstrations.
    settings = ProjectConfig(
        DEMONSTRATIONS_PATH.with_suffix(".yaml")
    )
    training = settings.training

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    network = MobilityNetwork.from_csv(
        settings.mobility_routes_path
    )

    datasets = {
        split: ScenarioDataset(
            csv_path=settings.scenario_csv(split),
            demands_path=settings.demands_csv(split),
            network=network,
            expected_users=settings.number_of_users,
        )
        for split in ("train", "validation")
    }

    data = load_demonstrations(
        DEMONSTRATIONS_PATH,
        training_dataset=datasets["train"],
        maximum_steps=settings.maximum_steps,
    )

    observation_size = data["states"].shape[1]
    num_actions = data["masks"].shape[1]

    agent = DQNAgent(
        observation_size=observation_size,
        num_actions=num_actions,
        learning_rate=LEARNING_RATE,
        discount_factor=training["discount_factor"],
        epsilon_start=training["epsilon_start"],
        epsilon_min=training["epsilon_min"],
        epsilon_decay=training["epsilon_decay"],
        replay_memory_size=training["replay_memory_size"],
        mini_batch_size=BATCH_SIZE,
        target_sync_rate=TARGET_SYNC_RATE,
        hidden_layers=HIDDEN_LAYERS,
        double_dqn=training.get("double_dqn", False),
    )

    experiment = ExperimentManager(
        output_root=settings.experiment_directory / "pretraining",
        run_name=RUN_NAME,
    )
    experiment.create_run_directory()

    pretraining_options = {
        "demonstrations_path": str(DEMONSTRATIONS_PATH),
        "epochs": EPOCHS,
        "validation_interval": VALIDATION_INTERVAL,
        "seed": SEED,
        "imitation_weight": IMITATION_WEIGHT,
        "imitation_margin": IMITATION_MARGIN,
    }

    # Save the effective architecture and learning settings.
    run_config = copy.deepcopy(settings.raw)
    run_config["experiment"]["id"] = RUN_NAME
    run_config["experiment"]["seed"] = SEED
    run_config["training"].update({
        "hidden_layers": HIDDEN_LAYERS,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "target_sync_rate": TARGET_SYNC_RATE,
        "action_masking": True,
    })
    run_config["pretraining"] = pretraining_options
    experiment.save_config(run_config)

    validation_env = make_environment(
        settings, datasets["validation"]
    )

    if validation_env.observation_space.shape[0] != observation_size:
        raise ValueError("Validation observation size does not match.")

    if validation_env.action_space.n != num_actions:
        raise ValueError("Validation action space does not match.")

    # We only use this trainer's evaluate() method.
    evaluator = DQNTrainer(
        env=validation_env,
        agent=agent,
        num_episodes=1,
        seed=SEED,
        action_masking=True,
        replay_warmup_size=0,
    )

    validation_ids = list(datasets["validation"].scenario_ids)
    loader = make_loader(data)
    best_score = -float("inf")

    print(
        f"Transitions: {len(data['actions'])}\n"
        f"Architecture: {observation_size} inputs, "
        f"{HIDDEN_LAYERS} hidden layers of 256, "
        f"{num_actions} actions\n"
        f"Validation scenarios: {len(validation_ids)}",
        flush=True,
    )

    for epoch in range(1, EPOCHS + 1):
        # Train for one complete pass through the demonstrations.
        losses = pretrain_one_epoch(agent, loader)

        print(
            f"\nEpoch {epoch}/{EPOCHS} "
            f"| TD={losses['td_loss']:.4f} "
            f"| imitation={losses['imitation_loss']:.4f}",
            flush=True,
        )

        checkpoint = agent.get_checkpoint_state()
        checkpoint.update({
            "pretraining_epoch": epoch,
            "training_episode": 0,
            "total_training_steps": 0,
            "architecture": {
                "observation_size": observation_size,
                "num_actions": num_actions,
                "hidden_dim": 256,
                "hidden_layers": HIDDEN_LAYERS,
            },
            "pretraining_options": pretraining_options,
        })

        epoch_path = (
            experiment.run_directory
            / f"checkpoint_epoch_{epoch:03d}.pt"
        )

        # Always save the weights, even when skipping validation.
        save_checkpoint(epoch_path, checkpoint)

        should_validate = (
            epoch % VALIDATION_INTERVAL == 0
            or epoch == EPOCHS
        )

        score = None
        is_best = None

        if should_validate:
            # validation_ids contains all validation scenarios.
            score = validate(
                trainer=evaluator,
                validation_env=validation_env,
                scenario_ids=validation_ids,
                experiment=experiment,
                epoch=epoch,
            )

            checkpoint["validation_mean_satisfaction"] = score

            # Add the validation result to this epoch's checkpoint.
            save_checkpoint(epoch_path, checkpoint)

            is_best = score > best_score

            if is_best:
                best_score = score

                save_checkpoint(
                    experiment.run_directory
                    / "pretrained_checkpoint.pt",
                    checkpoint,
                )

            print(
                f"Validation satisfaction={score:.4f} "
                f"| best={best_score:.4f}",
                flush=True,
            )
        else:
            print(
                "Checkpoint saved; skipping validation this epoch.",
                flush=True,
            )

        # Always record training losses.
        # Validation fields are blank for unevaluated epochs.
        experiment.append_csv_rows(
            "pretraining_metrics.csv",
            [{
                "pretraining_epoch": epoch,
                **losses,
                "validation_mean_satisfaction": score,
                "is_best_so_far": is_best,
            }],
        )

    print(
        "\nBest pretrained checkpoint:\n"
        f"{experiment.run_directory / 'pretrained_checkpoint.pt'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
