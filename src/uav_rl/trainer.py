import random

import numpy as np
import torch
from collections.abc import Callable
from uav_rl.agent import DQNAgent
from uav_rl.environment import UAVPositioningEnv
from time import perf_counter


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
        action_masking: bool = False,
        replay_warmup_size=5000,
    ) -> None:
        if num_episodes <= 0:
            raise ValueError("num_episodes must be greater than zero.")

        self.env = env
        self.agent = agent
        self.num_episodes = num_episodes
        self.seed = seed
        self.action_masking = action_masking
        self.replay_warmup_size = replay_warmup_size

        self._set_seed()

    def _set_seed(self) -> None:
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        self.env.action_space.seed(self.seed)

    def train(self, on_episode_end: Callable[[dict], None] | None = None,) -> list[dict]:
        training_results = []
        total_training_steps = 0
        scenario_ids = list(self.env.scenarios.scenario_ids)

        if not scenario_ids:
            raise ValueError("No training scenarios are available.")

        # Separate RNG keeps scenario ordering reproducible.
        scenario_rng = random.Random(self.seed)
        episode_scenarios = []

        while len(episode_scenarios) < self.num_episodes:
            pass_scenario_ids = scenario_ids.copy()
            scenario_rng.shuffle(pass_scenario_ids)

            remaining = self.num_episodes - len(episode_scenarios)
            episode_scenarios.extend(pass_scenario_ids[:remaining])

        for episode, scenario_id in enumerate(
            episode_scenarios, start=1
        ):
            self.agent.reset_diagnostics()
            movers = self.env.scenarios.scenarios[scenario_id]

            group_sizes = sorted(
                mover["number_of_users"] for mover in movers
            )

            group_configuration = "+".join(
                str(size) for size in group_sizes
            )

            state, _ = self.env.reset(
                seed=self.seed if episode == 1 else None,
                options={"scenario_id": scenario_id},
            )
                            
            done = False

            episode_reward = 0.0
            satisfaction_sum = 0.0
            episode_length = 0

            while not done:
                action, _ = self.agent.select_action(
                    state,
                    training=True,
                    action_mask=self.env.get_action_mask() if self.action_masking else None,
                )

                next_state, reward, terminated, truncated, info = (
                    self.env.step(action)
                )
                done = terminated or truncated

                self.agent.store_transition(
                    state,
                    action,
                    reward,
                    next_state,
                    done,
                    next_action_mask=self.env.get_action_mask() if self.action_masking else None,
                )
                if len(self.agent.replay_memory) >= self.replay_warmup_size:
                    loss = self.agent.optimize()
                    # Preserve the existing update-based exponential decay.
                    if loss is not None:
                        self.agent.decay_epsilon()
                        self.agent.update_target_network()

                episode_reward += float(reward)
                satisfaction_sum += float(np.mean(info["satisfaction"]))
                episode_length += 1
                state = next_state
            total_training_steps += episode_length
            episode_metrics = {
                "episode": episode,
                "scenario_id": scenario_id,
                "group_configuration": group_configuration,
                "total_training_steps": total_training_steps,
                "total_reward": episode_reward,
                "mean_satisfaction": satisfaction_sum / episode_length,
            }
            training_results.append(episode_metrics)
            if on_episode_end is not None:
                on_episode_end(episode_metrics)

            print(
                f"Episode {episode}/{self.num_episodes} | "
                f"scenario={scenario_id} | "
                f"configuration={group_configuration} | "
                f"replay={len(self.agent.replay_memory)} | "
                f"epsilon={self.agent.epsilon:.3f} | "
                f"reward={episode_metrics['total_reward']:.2f} | "
                f"satisfaction={episode_metrics['mean_satisfaction']:.3f}"
            )

        return training_results

    def evaluate(self, env: UAVPositioningEnv, scenario_id: str,
                 action_selector: Callable[[UAVPositioningEnv, np.ndarray], int] | None  = None) -> dict:
        state, info = env.reset(
            seed=self.seed,
            options={"scenario_id": scenario_id, "measure_initial_service": True},
        )

        movers = env.scenarios.scenarios[scenario_id]
        group_configuration = "+".join(
            str(size)
            for size in sorted(
                mover["number_of_users"] for mover in movers
            )
        )

        uav_rows = []
        user_rows = []

        previous_position = np.asarray(
            info["uav_position"],
            dtype=float,
        ).copy()

        distance_traveled_m = 0.0

        def record_step(
            info: dict,
            action=None,
            reward=None,
            decision_time_ms=None,
        ) -> None:
            measured = "satisfaction" in info
            position = info["uav_position"]

            uav_rows.append({
                "step": int(info["step"]),
                "time_s": float(info["step"] * env.time_step_s),
                "uav_x": float(position[0]),
                "uav_y": float(position[1]),
                "uav_z": float(position[2]),
                "action": (
                    self.ACTION_NAMES[action]
                    if action is not None else None
                ),
                "movement_valid": (
                    bool(info["movement_valid"])
                    if action is not None else None
                ),
                "reward": (
                    float(reward) if reward is not None else None
                ),
                "decision_time_ms": decision_time_ms,
                "mean_satisfaction": (
                    float(np.mean(info["satisfaction"]))
                    if measured else None
                ),
                "minimum_satisfaction": (
                    float(np.min(info["satisfaction"]))
                    if measured else None
                ),
                "fulfillment_fraction": (
                    float(np.mean(info["fulfilled"]))
                    if measured else None
                ),
            })

            for user_id, user_position in enumerate(
                info["user_positions"]
            ):
                user_rows.append({
                    "step": int(info["step"]),
                    "time_s": float(
                        info["step"] * env.time_step_s
                    ),
                    "user_id": user_id,
                    "user_x": float(user_position[0]),
                    "user_y": float(user_position[1]),
                    "user_z": float(user_position[2]),
                    "demand_mbps": float(
                        info["demands_mbps"][user_id]
                    ),
                    "service_mbps": (
                        float(info["service_mbps"][user_id])
                        if measured else None
                    ),
                    "satisfaction": (
                        float(info["satisfaction"][user_id])
                        if measured else None
                    ),
                    "fulfilled": (
                        bool(info["fulfilled"][user_id])
                        if measured else None
                    ),
                })

        # Initial positions and service at t=0, before any action.
        # No action, reward, or decision time belongs to this measurement.
        record_step(info)

        using_dqn = action_selector is None

        was_training = None
        if using_dqn:
            was_training = self.agent.policy_dqn.training
            self.agent.policy_dqn.eval()

        try:
            done = False

            while not done:
                started = perf_counter()

                if using_dqn:
                    action, _ = self.agent.select_action(
                        state,
                        training=False,
                        action_mask=env.get_action_mask() if self.action_masking else None,
                    )
                else:
                    action = action_selector(env,state)

                decision_time_ms = (
                    perf_counter() - started
                ) * 1000.0

                next_state, reward, terminated, truncated, info = (
                    env.step(action)
                )

                done = terminated or truncated

                position = np.asarray(
                    info["uav_position"],
                    dtype=float,
                )

                distance_traveled_m += float(
                    np.linalg.norm(position - previous_position)
                )
                previous_position = position.copy()

                record_step(
                    info,
                    action=action,
                    reward=reward,
                    decision_time_ms=decision_time_ms,
                )

                state = next_state

        finally:
            if using_dqn:
                self.agent.policy_dqn.train(was_training)

        # Exclude timestep 0 from service and decision-time statistics.
        measured_rows = uav_rows[1:]
        decision_times = [
            row["decision_time_ms"] for row in measured_rows
        ]

        summary = {
            "scenario_id": scenario_id,
            "group_configuration": group_configuration,
            "episode_length": len(measured_rows),
            "total_reward": float(sum(
                row["reward"] for row in measured_rows
            )),
            "mean_satisfaction": float(np.mean([
                row["mean_satisfaction"] for row in measured_rows
            ])),
            "fulfillment_fraction": float(np.mean([
                row["fulfillment_fraction"] for row in measured_rows
            ])),
            "mean_timestep_minimum": float(np.mean([
                row["minimum_satisfaction"] for row in measured_rows
            ])),
            "distance_traveled_m": distance_traveled_m,
            "mean_decision_time_ms": float(np.mean(decision_times)),
            "p95_decision_time_ms": float(
                np.percentile(decision_times, 95)
            ),
        }

        return {
            "summary": summary,
            "uav_trajectory": uav_rows,
            "user_trajectory": user_rows,
        }
