import random

import numpy as np
import torch

from uav_rl.agent import DQNAgent
from uav_rl.environment import UAVPositioningEnv


class DQNTrainer:
    ACTION_NAMES = {
    0: "stay",
    1: "+x",
    2: "-x",
    3: "+y",
    4: "-y",
    5: "+z",
    6: "-z",
    }
    def __init__(
        self,
        env: UAVPositioningEnv,
        agent: DQNAgent,
        num_episodes: int,
        seed: int = 41,
    ) -> None:
        if num_episodes <= 0:
            raise ValueError("num_episodes must be greater than zero.")

        self.env = env
        self.agent = agent
        self.num_episodes = num_episodes
        self.seed = seed

        self.episode_rewards: list[float] = []
        self.episode_losses: list[float] = []
        self.episode_lengths: list[int] = []

        self._set_seed()

    def _set_seed(self) -> None:
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        self.env.action_space.seed(self.seed)

    def train(self) -> None:

        for episode in range(self.num_episodes):

            if episode == 0:
                state, _ = self.env.reset(seed=self.seed)
            else:
                state, _ = self.env.reset()
                
            done = False

            episode_reward = 0.0
            episode_losses = []
            episode_length = 0

            while not done:
                action, is_exploratory = self.agent.select_action(
                    state,
                    training=True,
                )

                (
                    next_state,
                    reward,
                    terminated,
                    truncated,
                    info,
                ) = self.env.step(action)

                source = "random" if is_exploratory else "policy"

                if episode in [0, 9, 19, 40, 49, 99]:
                    mean_rate_mbps = float(
                        np.mean(info["rates_mbps"])
                    )

                    print(
                        f"Episode {episode + 1}, "
                        f"step {episode_length + 1}, "
                        f"action={self.ACTION_NAMES[action]}, "
                        f"source={source}, "
                        f"uav={info['uav_position']}, "
                        f"reward={reward:.3f}, "
                        f"rate={mean_rate_mbps:.2f} Mbps, "
                        f"epsilon={self.agent.epsilon:.3f}"
                    )

                done = terminated or truncated

                self.agent.store_transition(
                    state,
                    action,
                    reward,
                    next_state,
                    done,
                )

                loss = self.agent.optimize()

                if loss is not None:
                    episode_losses.append(loss)
                    self.agent.decay_epsilon()
                    self.agent.update_target_network()

                episode_reward += reward
                episode_length += 1

                state = next_state

            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(episode_length)

            if episode_losses:
                mean_loss = float(np.mean(episode_losses))
            else:
                mean_loss = 0.0

            self.episode_losses.append(mean_loss)

            print(
                f"Episode {episode + 1}/{self.num_episodes} | "
                f"reward={episode_reward:.2f} | "
                f"loss={mean_loss:.4f} | "
                f"epsilon={self.agent.epsilon:.3f}"
            )

    def evaluate(self) -> None:
        state, _ = self.env.reset(seed=self.seed)

        done = False
        step = 0

        rates_mbps = []
        total_reward = 0.0

        best_rate_mbps = float("-inf")
        best_uav_position = None

        print("\nGreedy evaluation")
        print("=" * 80)

        while not done:
            action, is_exploratory = self.agent.select_action(state, training=False,)
            
            (
                next_state,
                reward,
                terminated,
                truncated,
                info,
            ) = self.env.step(action)

            done = terminated or truncated
            step += 1

            mean_rate_mbps = float(np.mean(info["rates_mbps"]))
            rates_mbps.append(mean_rate_mbps)
            total_reward += reward

            if mean_rate_mbps > best_rate_mbps:
                best_rate_mbps = mean_rate_mbps
                best_uav_position = info["uav_position"]

            print(
                f"Evaluation step {step}, "
                f"action={self.ACTION_NAMES[action]}, "
                f"uav={info['uav_position']}, "
                f"reward={reward:.3f}, "
                f"rate={mean_rate_mbps:.2f} Mbps, "
                f"movement_valid={info['movement_valid']}"
            )

            state = next_state
        average_rate_mbps = float(np.mean(rates_mbps))
        final_rate_mbps = float(rates_mbps[-1])

        print("-" * 80)
        print("Evaluation summary")
        print(f"Total scaled reward: {total_reward:.3f}")
        print(f"Average rate: {average_rate_mbps:.2f} Mbps")
        print(f"Maximum rate: {best_rate_mbps:.2f} Mbps")
        print(f"Final rate: {final_rate_mbps:.2f} Mbps")
        print(f"Best UAV position: {best_uav_position}")
        print(f"Final UAV position: {info['uav_position']}")