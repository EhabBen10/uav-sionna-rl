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

    def train(self) -> list[dict]:
        training_results = []

        for episode in range(self.num_episodes):
            episode_rates_mbps = []
            episode_satisfaction = []
            episode_minimum_satisfaction = []
            episode_fulfillment = []
            episode_all_fulfilled = []
            episode_unmet_mbps = []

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
                mean_rate_mbps = float(np.mean(info["rates_mbps"]))

                episode_rates_mbps.append(mean_rate_mbps)
                episode_satisfaction.append(float(np.mean(info["satisfaction"])))
                episode_minimum_satisfaction.append(float(np.min(info["satisfaction"])))
                episode_fulfillment.append(float(np.mean(info["fulfilled"])))
                episode_all_fulfilled.append(float(np.all(info["fulfilled"])))
                episode_unmet_mbps.append(float(np.sum(info["unmet_mbps"])))

                source = "random" if is_exploratory else "policy"

                if episode in [0, 9, 19, 40, 49, 99]:
                    print(
                        f"Episode {episode + 1}, "
                        f"step {episode_length + 1}, "
                        f"action={self.ACTION_NAMES[action]}, "
                        f"source={source}, "
                        f"uav={info['uav_position']}, "
                        f"reward={reward:.3f}, "
                        f"rate={mean_rate_mbps:.2f} Mbps, "
                        f"satisfaction={episode_satisfaction[-1]:.3f}, "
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
            average_rate_mbps = float(
                np.mean(episode_rates_mbps)
            )

            training_results.append(
                {
                    "episode": episode + 1,
                    "total_reward": float(episode_reward),
                    "average_rate_mbps": average_rate_mbps,
                    "mean_satisfaction": float(np.mean(episode_satisfaction)),
                    "mean_timestep_minimum": float(np.mean(episode_minimum_satisfaction)),
                    "fulfillment_fraction": float(np.mean(episode_fulfillment)),
                    "all_users_fulfilled_fraction": float(np.mean(episode_all_fulfilled)),
                    "unmet_mbit": float(np.sum(episode_unmet_mbps) * self.env.time_step_s),
                    "mean_loss": mean_loss,
                    "epsilon": float(self.agent.epsilon),
                    "episode_length": episode_length,
                }
            )

            print(
                f"Episode {episode + 1}/{self.num_episodes} | "
                f"reward={episode_reward:.2f} | "
                f"satisfaction={np.mean(episode_satisfaction):.3f} | "
                f"loss={mean_loss:.4f} | "
                f"epsilon={self.agent.epsilon:.3f}"
            )
        return training_results
        

    def evaluate(self,env: UAVPositioningEnv,scenario_id: str,) -> dict:
        trajectory = []
        state, _ = env.reset(seed=self.seed,options={"scenario_id": scenario_id},)

        done = False
        step = 0

        rates_mbps = []
        satisfaction = []
        minimum_satisfaction = []
        fulfillment = []
        all_fulfilled = []
        unmet_mbps = []
        total_reward = 0.0

        best_rate_mbps = float("-inf")
        best_uav_position = None

        print("\nGreedy evaluation")
        print("=" * 80)

        while not done:
            
            # Q-values for the current state, before executing an action.
            q_values = self.agent.get_q_values(state)

            action, _ = self.agent.select_action(
                state,
                training=False,
            )
            
            (
                next_state,
                reward,
                terminated,
                truncated,
                info,
            ) = env.step(action)
            

            done = terminated or truncated
            step += 1

            mean_rate_mbps = float(np.mean(info["rates_mbps"]))
            rates_mbps.append(mean_rate_mbps)
            satisfaction.append(float(np.mean(info["satisfaction"])))
            minimum_satisfaction.append(float(np.min(info["satisfaction"])))
            fulfillment.append(float(np.mean(info["fulfilled"])))
            all_fulfilled.append(float(np.all(info["fulfilled"])))
            unmet_mbps.append(float(np.sum(info["unmet_mbps"])))
            total_reward += reward

            if mean_rate_mbps > best_rate_mbps:
                best_rate_mbps = mean_rate_mbps
                best_uav_position = info["uav_position"].copy()

            trajectory.append(
                {
                    "step": step,
                    "action": self.ACTION_NAMES[action],
                    "uav_x": float(info["uav_position"][0]),
                    "uav_y": float(info["uav_position"][1]),
                    "uav_z": float(info["uav_position"][2]),
                    "reward": float(reward),
                    "rate_mbps": mean_rate_mbps,
                    "mean_satisfaction": satisfaction[-1],
                    "minimum_satisfaction": minimum_satisfaction[-1],
                    "fulfillment_fraction": fulfillment[-1],
                    "all_users_fulfilled": bool(all_fulfilled[-1]),
                    "unmet_mbit": unmet_mbps[-1] * env.time_step_s,
                    "movement_valid": bool(
                        info["movement_valid"]
                    ),
                }
            )

            print(
                f"Evaluation step {step}, "
                f"action={self.ACTION_NAMES[action]}, "
                f"uav={info['uav_position']}, "
                f"reward={reward:.3f}, "
                f"rate={mean_rate_mbps:.2f} Mbps, "
                f"satisfaction={satisfaction[-1]:.3f}, "
                f"movement_valid={info['movement_valid']}"
                f"q_values={np.round(q_values, 2)}, "
            )

            state = next_state
        average_rate_mbps = float(np.mean(rates_mbps))
        final_rate_mbps = float(rates_mbps[-1])

        print("-" * 80)
        print("Evaluation summary")
        print(f"Total scaled reward: {total_reward:.3f}")
        print(f"Average rate: {average_rate_mbps:.2f} Mbps")
        print(f"Mean satisfaction: {np.mean(satisfaction):.3f}")
        print(f"Maximum rate: {best_rate_mbps:.2f} Mbps")
        print(f"Final rate: {final_rate_mbps:.2f} Mbps")
        print(f"Best UAV position: {best_uav_position}")
        print(f"Final UAV position: {info['uav_position']}")
        return {
            "trajectory": trajectory,
            "summary": {
                "total_reward": float(total_reward),
                "average_rate_mbps": average_rate_mbps,
                "mean_satisfaction": float(np.mean(satisfaction)),
                "mean_timestep_minimum": float(np.mean(minimum_satisfaction)),
                "fulfillment_fraction": float(np.mean(fulfillment)),
                "all_users_fulfilled_fraction": float(np.mean(all_fulfilled)),
                "unmet_mbit": float(np.sum(unmet_mbps) * env.time_step_s),
                "maximum_rate_mbps": float(
                    best_rate_mbps
                ),
                "final_rate_mbps": final_rate_mbps,
                "best_uav_position": [
                    float(value)
                    for value in best_uav_position
                ],
                "final_uav_position": [
                    float(value)
                    for value in info["uav_position"]
                ],
            },
        }
