import numpy as np
import gymnasium as gym

from uav_rl.channel import SionnaChannel
from uav_rl.scene import UAVScene
from uav_rl.scenarios import ScenarioDataset

class UAVPositioningEnv(gym.Env):

    # stay, +x, -x, +y, -y, +z, -z
    ACTION_DIRECTIONS = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float32,
    )

    def __init__(self,
                uav_scene: UAVScene,
                channel: SionnaChannel,
                scenarios: ScenarioDataset,
                movement_step: float = 5.0,
                max_steps: int = 200,
                time_step_s: float = 1.0,
                demand_minimum_mbps: float = 22.62,
                demand_maximum_mbps: float = 42.57,
                future_position_horizons_s: tuple[float, ...] = (),
                user_velocity_enabled: bool = False,
                user_velocity_scale_mps: float = 1.6,
                 ) -> None:
        super().__init__()
        self.uav_scene = uav_scene
        self.channel = channel

        self.num_users = len(self.uav_scene.user_positions)

        self.scenarios = scenarios
        self.mobility_manager = None
        self.scenario_id = None
        self.user_demands_mbps: np.ndarray | None = None
        self.demand_minimum_mbps = float(demand_minimum_mbps)
        self.demand_maximum_mbps = float(demand_maximum_mbps)
        if not (np.isfinite(self.demand_minimum_mbps)
                and np.isfinite(self.demand_maximum_mbps)
                and 0 < self.demand_minimum_mbps < self.demand_maximum_mbps):
            raise ValueError("Demand bounds must be finite, positive, and increasing.")
        self.time_step_s = float(time_step_s)

        if(not np.isfinite(time_step_s) or self.time_step_s <= 0):
            raise ValueError("time_step_s must be positive and finite")
        
        if self.num_users != scenarios.number_of_users:
            raise ValueError("Scene reciver vount must match scenario user count")

        self.movement_step = movement_step
        self.max_steps = max_steps

        # the action space is discrete, with one action for each direction the UAV can move in
        self.action_space = gym.spaces.Discrete(len(self.ACTION_DIRECTIONS))

        self.current_step = 0
        self.user_velocity_enabled = user_velocity_enabled
        self.user_velocity_scale_mps = float(user_velocity_scale_mps)
        if type(user_velocity_enabled) is not bool:
            raise ValueError("user_velocity_enabled must be a boolean.")
        if not np.isfinite(self.user_velocity_scale_mps) or self.user_velocity_scale_mps <= 0:
            raise ValueError("user_velocity_scale_mps must be finite and positive.")
        self.user_velocities_mps = np.zeros((self.num_users, 2), dtype=np.float32)
        self._previous_user_xy = None

        self.future_position_horizons_s = tuple(float(h) for h in future_position_horizons_s)
        if any(not np.isfinite(h) or h <= 0 for h in self.future_position_horizons_s):
            raise ValueError("Future position horizons must be finite positive seconds.")

        # Observation: UAV xyz, user xy pairs, user demands, time,
        # then user xy pairs for each future horizon (in configured order).
        observation_size = 4 + 3 * self.num_users + 2 * self.num_users * len(self.future_position_horizons_s)
        if self.user_velocity_enabled:
            observation_size += 2 * self.num_users

        self.scene_bounds = self.uav_scene.get_scene_bounds()
        # Define what the agent can observe
        self.observation_space = gym.spaces.Box(
            low=-1,
            high=1,
            shape=(observation_size,),
            dtype=np.float32,
        )
    @staticmethod
    def _normalize_value(value: float, minimum: float, maximum: float,) -> float:
        if maximum <= minimum:
            raise ValueError(
            "Normalization maximum must be greater than minimum.")
        return 2.0 * (value - minimum) / (maximum - minimum) - 1.0

    # a helper method that translates the environment’s internal state into the observation format
    #     [
    #     0, 0, 50,       ← UAV
    #     100, 50,         ← User 1
    #     200, 75,         ← User 2
    #     300, 20          ← User 3
    # ]
    def _get_obs(self) -> np.ndarray:
        uav_position = np.asarray(self.uav_scene.get_uav_position(),dtype=np.float32,)
        user_positions = np.asarray(self.uav_scene.get_user_positions(),dtype=np.float32,)

        bounds = self.scene_bounds

        uav_normalized = np.array(
            [
                self._normalize_value(uav_position[0], bounds["x_min"], bounds["x_max"]),
                self._normalize_value(uav_position[1], bounds["y_min"], bounds["y_max"]),
                self._normalize_value(uav_position[2], self.uav_scene.minimum_altitude_m, self.uav_scene.maximum_altitude_m),
            ],
            dtype=np.float32,
        )
        user_normalized = []

        for user_position in user_positions:
            user_normalized.append(
                self._normalize_value(user_position[0], bounds["x_min"], bounds["x_max"])
            )
            user_normalized.append(
                self._normalize_value(user_position[1], bounds["y_min"], bounds["y_max"])
            )

        time_normalized = (2.0 * self.current_step / self.max_steps - 1.0)

        demand_normalized = np.array(
        [
            self._normalize_value(
                demand,
                self.demand_minimum_mbps,
                self.demand_maximum_mbps,
            )
            for demand in self.user_demands_mbps
        ],
        dtype=np.float32,)

        observation = np.concatenate(
            [
                uav_normalized,
                np.asarray(
                    user_normalized,
                    dtype=np.float32,
                ),
                demand_normalized,
                np.asarray([time_normalized], dtype=np.float32,),
            ]
        ).astype(np.float32)

        if self.future_position_horizons_s:
            future_xy = np.stack([
                self.mobility_manager.positions_after(horizon_s)[:, :2]
                for horizon_s in self.future_position_horizons_s
            ])
            # Same scene-bound normalization as current user positions.
            future_xy[:, :, 0] = self._normalize_value(
                future_xy[:, :, 0], bounds["x_min"], bounds["x_max"]
            )
            future_xy[:, :, 1] = self._normalize_value(
                future_xy[:, :, 1], bounds["y_min"], bounds["y_max"]
            )
            observation = np.concatenate(
                [observation, future_xy.ravel()]
            ).astype(np.float32)

        # Append observed velocities after any optional future-position inputs.
        # Reading an observation never advances or updates the velocity history.
        if self.user_velocity_enabled:
            velocity = np.clip(
                self.user_velocities_mps / self.user_velocity_scale_mps, -1.0, 1.0
            )
            observation = np.concatenate([observation, velocity.ravel()]).astype(np.float32)

        if not self.observation_space.contains(observation):
            raise ValueError(
                f"Observation outside declared space: {observation}"
            )

        return observation
    
    def _get_info(self, metrics=None, reward: float = 0.0, movement_valid: bool = True) -> dict:
        user_positions = np.asarray(self.uav_scene.get_user_positions(),dtype=np.float32,)
        info = {
            "uav_position": np.asarray( self.uav_scene.get_uav_position(), dtype=np.float32,),
            "user_positions": user_positions,
            "step": self.current_step,
            "reward": reward,
            "movement_valid": movement_valid,
            "scenario_id": self.scenario_id,
            "demands_mbps": self.user_demands_mbps.copy(),
        }

        if metrics is not None:
            capacity_mbps = np.asarray(
                [metric.rate_bps / 1e6 for metric in metrics], dtype=np.float32
            )
            service_mbps = capacity_mbps / self.num_users
            satisfaction = np.minimum(service_mbps / self.user_demands_mbps, 1.0)
            fulfilled = service_mbps >= self.user_demands_mbps
            info["rates_mbps"] = capacity_mbps.tolist()
            info["service_mbps"] = service_mbps.tolist()
            info["satisfaction"] = satisfaction.tolist()
            info["fulfilled"] = fulfilled.tolist()
            info["unmet_mbps"] = np.maximum(
                self.user_demands_mbps - service_mbps, 0.0
            ).tolist()

            info["snr_db"] = [
                metric.snr_db for metric in metrics
            ]

        return info

    def reset(self,seed=None, options=None,):
        """Reset positions, optionally measuring service before the first action."""
        super().reset(seed=seed)
        options = options or {}

        scenario_id = options.get("scenario_id")
        if scenario_id is None:
            scenario_id = self.scenarios.sample_id(self.np_random)

        self.mobility_manager = self.scenarios.create_manager(
            scenario_id
        )
        self.scenario_id = scenario_id
        self.user_demands_mbps = self.scenarios.demands[scenario_id].copy()
        self.current_step = 0

        self.uav_scene.set_user_positions(
            self.mobility_manager.positions
        )
        self.uav_scene.reset_uav()
        self._previous_user_xy = np.asarray(
            self.uav_scene.get_user_positions(), dtype=np.float64
        )[:, :2].copy()
        self.user_velocities_mps = np.zeros((self.num_users, 2), dtype=np.float32)

        # Evaluation can log t=0 without moving the UAV/users or advancing time.
        # Training resets skip this extra channel evaluation by default.
        metrics = (
            self.channel.evaluate()
            if options.get("measure_initial_service", False)
            else None
        )
        return self._get_obs(), self._get_info(metrics=metrics)

    def get_action_mask(self) -> np.ndarray:
        """Check candidate positions without moving the UAV or ray tracing."""
        position = np.asarray(self.uav_scene.get_uav_position(), dtype=np.float32)
        return np.array([
            self.uav_scene.is_valid_uav_position(
                position + self.movement_step * direction
            )
            for direction in self.ACTION_DIRECTIONS
        ], dtype=bool)

    def _apply_action(self, action: int) -> bool:
        direction = self.ACTION_DIRECTIONS[action]
        current_position = np.asarray(self.uav_scene.get_uav_position(),dtype=np.float32,)
        new_position = (current_position + self.movement_step * direction)
        return self.uav_scene.move_uav(new_position)

    # Equal-airtime mean demand satisfaction across users.
    def _calculate_reward(self, metrics) -> float:
        capacity_mbps = np.asarray(
            [metric.rate_bps / 1e6 for metric in metrics],
            dtype=np.float32,
        )
        service_mbps = capacity_mbps / self.num_users
        satisfaction = np.minimum(
            service_mbps / self.user_demands_mbps,
            1.0,
        )
        return float(np.mean(satisfaction))

    def step(self, action: int):
        if self.mobility_manager is None:
            raise RuntimeError("Call reset() before step().")

        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        # Move the UAV and users during this simulation timestep.
        movement_valid = self._apply_action(action)

        positions = self.mobility_manager.advance(
            self.time_step_s
        )
        self.uav_scene.set_user_positions(positions)
        current_xy = np.asarray(self.uav_scene.get_user_positions(), dtype=np.float64)[:, :2]
        self.user_velocities_mps = (
            (current_xy - self._previous_user_xy) / self.time_step_s
        ).astype(np.float32)
        self._previous_user_xy = current_xy.copy()

        # Evaluate links after both UAV and users have moved.
        metrics = self.channel.evaluate()
        reward = self._calculate_reward(metrics)

        if not movement_valid:
            reward -= 0.2

        self.current_step += 1

        # Fixed-duration episode. Users stop at their destinations.
        terminated = self.current_step >= self.max_steps
        truncated = False

        observation = self._get_obs()
        info = self._get_info(
            metrics=metrics,
            reward=reward,
            movement_valid=movement_valid,
        )

        return observation, reward, terminated, truncated, info
