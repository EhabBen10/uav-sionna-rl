import random

import numpy as np
import torch

from uav_rl.dqn import DQN
from uav_rl.experience_replay import ReplayMemory


class DQNAgent:
#How big is the state?
# How many actions are there?
# How fast should it learn?
# How much does it value future reward?
# How much should it explore?
# How large is its replay memory?
# How often should it update the target network?
    def __init__(self,
        observation_size: int,
        num_actions: int,
        learning_rate: float,
        discount_factor: float,
        epsilon_start: float,
        epsilon_min: float,
        epsilon_decay: float,
        replay_memory_size: int,
        mini_batch_size: int,
        target_sync_rate: int,
        hidden_layers: int = 1,
        double_dqn: bool = False,) -> None:

        self.observation_size = observation_size
        self.num_actions = num_actions
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon_start = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.replay_memory_size = replay_memory_size
        self.mini_batch_size = mini_batch_size
        self.target_sync_rate = target_sync_rate
        self.double_dqn = double_dqn

        self.epsilon = epsilon_start
        self.reset_diagnostics()

        self.policy_dqn = DQN(self.observation_size, self.num_actions, hidden_layers=hidden_layers)
        self.target_dqn = DQN(self.observation_size, self.num_actions, hidden_layers=hidden_layers)

        # Start both networks with the same weights.
        self.target_dqn.load_state_dict(self.policy_dqn.state_dict())

        # The target network is only used to calculate target Q-values.
        self.target_dqn.eval()

        self.replay_memory = ReplayMemory(self.replay_memory_size)

        self.optimizer = torch.optim.Adam(
            self.policy_dqn.parameters(),
            lr=self.learning_rate,
        )

        self.loss_fn = torch.nn.SmoothL1Loss()

        self.step_count = 0

    def _checked_mask(self, action_mask) -> np.ndarray:
        if action_mask is None:
            return np.ones(self.num_actions, dtype=bool)
        mask = np.asarray(action_mask, dtype=bool)
        if mask.shape != (self.num_actions,) or not mask.any():
            raise ValueError("Action mask must contain one entry per action and allow at least one action.")
        return mask.copy()

    def select_action(self, state: np.ndarray, training: bool = True,
                      action_mask=None) -> tuple[int, bool]:
        mask = self._checked_mask(action_mask)

        if training and random.random() < self.epsilon:
            action = int(random.choice(np.flatnonzero(mask)))
            return action, True

        state_tensor = torch.tensor(
            state,
            dtype=torch.float32,
        ).unsqueeze(0)

        with torch.no_grad():
            q_values = self.policy_dqn(state_tensor)

        q_values = q_values.masked_fill(~torch.as_tensor(mask), -torch.inf)
        action = int(q_values.argmax(dim=1).item())

        return action, False

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        next_action_mask=None,
    ) -> None:
        self.replay_memory.append(
            (
                state,
                action,
                reward,
                next_state,
                done,
                self._checked_mask(next_action_mask),
            )
        )

    def optimize(self) -> float | None:
        if len(self.replay_memory) < self.mini_batch_size:
            return None

        mini_batch = self.replay_memory.sample(
            self.mini_batch_size,
            terminal_count=4,
        )

        (states, actions, rewards, next_states, dones, next_masks) = zip(*mini_batch)

        states = torch.tensor(np.array(states),dtype=torch.float32,)
        actions = torch.tensor(actions, dtype=torch.int64,)
        rewards = torch.tensor(rewards,dtype=torch.float32,)
        next_states = torch.tensor(np.array(next_states),dtype=torch.float32,)
        dones = torch.tensor(dones,dtype=torch.float32,)

        # Q(s, a) predicted by the online network.
        current_q = (
            self.policy_dqn(states)
            .gather(
                dim=1,
                index=actions.unsqueeze(1),
            )
            .squeeze(1)
        )

        # Best estimated future Q-value from the target network.
        with torch.no_grad():
            next_masks_tensor = torch.as_tensor(
                np.array(next_masks),
                dtype=torch.bool,
                device=next_states.device,
            )

            next_target_values = self.target_dqn(next_states)
            if self.double_dqn:
                # Online network selects the best VALID next action.
                next_actions = (
                    self.policy_dqn(next_states)
                    .masked_fill(~next_masks_tensor, -torch.inf)
                    .argmax(dim=1, keepdim=True)
                )

                # Target network evaluates that selected action.
                next_q = (
                    next_target_values
                    .gather(dim=1, index=next_actions)
                    .squeeze(1)
                )
            else:
                # Original DQN calculation.
                next_q = (
                    next_target_values
                    .masked_fill(~next_masks_tensor, -torch.inf)
                    .max(dim=1)
                    .values
                )
                
            target_q = (
                rewards
                + (1.0 - dones)
                * self.discount_factor
                * next_q
            )
            absolute_td_error = (current_q - target_q).abs()
            terminal_mask = dones.bool()

            d = self._diagnostics
            d["sample_count"] += current_q.numel()
            d["q_sum"] += current_q.sum().item()
            d["target_sum"] += target_q.sum().item()
            d["td_error_sum"] += absolute_td_error.sum().item()

            d["terminal_sample_count"] += terminal_mask.sum().item()
            d["terminal_td_error_sum"] += (
                absolute_td_error[terminal_mask].sum().item()
            )

        loss = self.loss_fn(
            current_q,
            target_q,
        )

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.policy_dqn.parameters(),
            max_norm=10.0,
        )
        self.optimizer.step()

        return float(loss.item())

    def decay_epsilon(self) -> None:
        self.epsilon = max(
            self.epsilon * self.epsilon_decay,
            self.epsilon_min,
        )

    def update_target_network(self) -> None:
        self.step_count += 1

        if self.step_count >= self.target_sync_rate:
            self.target_dqn.load_state_dict(
                self.policy_dqn.state_dict()
            )
            self.step_count = 0

    def get_checkpoint_state(self) -> dict:
        return {
            "policy_dqn_state_dict": self.policy_dqn.state_dict(),
            "target_dqn_state_dict": self.target_dqn.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "step_count": self.step_count,
        }

    def load_checkpoint_state(self, checkpoint_state: dict) -> None:
        self.policy_dqn.load_state_dict(
            checkpoint_state["policy_dqn_state_dict"]
        )
        self.target_dqn.load_state_dict(
            checkpoint_state["target_dqn_state_dict"]
        )
        self.optimizer.load_state_dict(
            checkpoint_state["optimizer_state_dict"]
        )
        self.epsilon = checkpoint_state["epsilon"]
        self.step_count = checkpoint_state["step_count"]
        self.target_dqn.eval()  # Ensure the target network is in evaluation mode after loading.

    def get_q_values(self, state: np.ndarray,) -> np.ndarray:
        state_tensor = torch.tensor(state,dtype=torch.float32,).unsqueeze(0)

        with torch.no_grad():
            q_values = self.policy_dqn(state_tensor)

        return q_values.squeeze(0).numpy()

    def reset_diagnostics(self):
        self._diagnostics = {
            "sample_count": 0,
            "q_sum": 0.0,
            "target_sum": 0.0,
            "td_error_sum": 0.0,
            "terminal_sample_count": 0,
            "terminal_td_error_sum": 0.0,
        }

    def get_diagnostics(self):
        d = self._diagnostics
        n = d["sample_count"]
        terminal_n = d["terminal_sample_count"]

        return {
            "q_mean": d["q_sum"] / n if n else None,
            "target_mean": d["target_sum"] / n if n else None,
            "td_error_mean": d["td_error_sum"] / n if n else None,
            "terminal_sample_count": terminal_n,
            "terminal_td_error_mean": (
                d["terminal_td_error_sum"] / terminal_n
                if terminal_n else None
            ),
        }