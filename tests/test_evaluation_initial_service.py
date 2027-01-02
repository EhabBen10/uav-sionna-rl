"""Check evaluation timing and summaries without ray tracing a real scene."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uav_rl.environment import UAVPositioningEnv
from uav_rl.trainer import DQNTrainer


def make_environment():
    # Exercise the real reset, step, and metric calculations with simulated links.
    env = object.__new__(UAVPositioningEnv)
    users = np.array([[0.0, 0.0, 1.5], [2.0, 4.0, 1.5]])
    manager = SimpleNamespace(positions=users, advance=Mock(return_value=users))
    env.scenarios = SimpleNamespace(
        scenarios={"test_0000": [{"number_of_users": 2}]},
        demands={"test_0000": np.array([10.0, 20.0])},
        create_manager=Mock(return_value=manager),
    )
    env.uav_scene = SimpleNamespace(
        set_user_positions=Mock(),
        reset_uav=Mock(),
        get_user_positions=Mock(return_value=users),
        get_uav_position=Mock(return_value=[1.0, 2.0, 50.0]),
    )
    initial_metrics = [
        SimpleNamespace(rate_bps=20e6, snr_db=10.0),
        SimpleNamespace(rate_bps=20e6, snr_db=10.0),
    ]
    later_metrics = [
        SimpleNamespace(rate_bps=0.0, snr_db=0.0),
        SimpleNamespace(rate_bps=0.0, snr_db=0.0),
    ]
    env.channel = SimpleNamespace(
        evaluate=Mock(side_effect=[initial_metrics, later_metrics, later_metrics]),
    )
    env.num_users = 2
    env.airtime_divisor = env.num_users
    env.time_step_s = 1.0
    env.max_steps = 2
    env.action_space = SimpleNamespace(contains=Mock(return_value=True))
    env._get_obs = Mock(return_value=np.zeros(10, dtype=np.float32))
    env._apply_action = Mock(return_value=True)
    return env


class InitialServiceTests(unittest.TestCase):
    def test_dqn_evaluation_disables_exploration_and_does_not_train(self):
        env = make_environment()
        trainer = object.__new__(DQNTrainer)
        trainer.seed = 41
        trainer.action_masking = False
        trainer.agent = Mock()
        trainer.agent.policy_dqn.training = True
        trainer.agent.select_action.return_value = (0, False)

        result = trainer.evaluate(env, "test_0000")

        self.assertEqual(result["summary"]["episode_length"], 2)
        self.assertEqual(result["uav_trajectory"][0]["mean_satisfaction"], 0.75)
        self.assertEqual(trainer.agent.select_action.call_count, 2)
        for call in trainer.agent.select_action.call_args_list:
            self.assertEqual(call.kwargs, {"training": False, "action_mask": None})
        trainer.agent.policy_dqn.eval.assert_called_once()
        trainer.agent.policy_dqn.train.assert_called_once_with(True)
        trainer.agent.optimize.assert_not_called()
        trainer.agent.store_transition.assert_not_called()
        trainer.agent.decay_epsilon.assert_not_called()

    def test_masked_evaluation_refreshes_mask_each_step(self):
        env = make_environment()
        masks = [np.array([True, False]), np.array([False, True])]
        env.get_action_mask = Mock(side_effect=masks)
        trainer = object.__new__(DQNTrainer)
        trainer.seed = 41
        trainer.action_masking = True
        trainer.agent = Mock()
        trainer.agent.policy_dqn.training = True
        trainer.agent.select_action.return_value = (0, False)
        trainer.evaluate(env, "test_0000")
        self.assertEqual(env.get_action_mask.call_count, 2)
        for call, mask in zip(trainer.agent.select_action.call_args_list, masks):
            np.testing.assert_array_equal(call.kwargs["action_mask"], mask)
            self.assertFalse(call.kwargs["training"])

    def test_default_reset_does_not_add_a_channel_evaluation(self):
        env = make_environment()
        _, info = env.reset(seed=41, options={"scenario_id": "test_0000"})
        self.assertEqual(info["step"], 0)
        self.assertNotIn("satisfaction", info)
        env.channel.evaluate.assert_not_called()

    def test_initial_measurement_does_not_advance_time_or_move_anyone(self):
        env = make_environment()
        _, info = env.reset(
            seed=41,
            options={
                "scenario_id": "test_0000",
                "measure_initial_service": True,
            },
        )
        self.assertEqual(info["step"], 0)
        np.testing.assert_allclose(info["service_mbps"], [10.0, 10.0])
        np.testing.assert_allclose(info["satisfaction"], [1.0, 0.5])
        env.channel.evaluate.assert_called_once()
        env.uav_scene.reset_uav.assert_called_once()
        env._apply_action.assert_not_called()
        env.mobility_manager.advance.assert_not_called()

    def test_evaluation_logs_initial_service_but_excludes_it_from_summaries(self):
        for action in [0, 1]:
            with self.subTest(action=action):
                env = make_environment()
                trainer = object.__new__(DQNTrainer)
                trainer.seed = 41

                def select_action(current_env, state):
                    # Each decision follows the measurement at the current step.
                    self.assertEqual(
                        current_env.channel.evaluate.call_count,
                        current_env.current_step + 1,
                    )
                    return action

                result = trainer.evaluate(env, "test_0000", select_action)
                rows = result["uav_trajectory"]
                self.assertEqual([row["step"] for row in rows], [0, 1, 2])
                self.assertEqual([row["time_s"] for row in rows], [0.0, 1.0, 2.0])
                self.assertEqual(rows[0]["mean_satisfaction"], 0.75)
                self.assertEqual(rows[0]["minimum_satisfaction"], 0.5)
                self.assertEqual(rows[0]["fulfillment_fraction"], 0.5)
                for field in ["action", "reward", "decision_time_ms", "movement_valid"]:
                    self.assertIsNone(rows[0][field])
                self.assertEqual(rows[1]["action"], trainer.ACTION_NAMES[action])
                initial_users = result["user_trajectory"][:2]
                self.assertEqual([row["step"] for row in initial_users], [0, 0])
                self.assertEqual(
                    [row["service_mbps"] for row in initial_users], [10.0, 10.0]
                )
                self.assertEqual(
                    [row["satisfaction"] for row in initial_users], [1.0, 0.5]
                )
                summary = result["summary"]
                self.assertEqual(summary["episode_length"], 2)
                for field in [
                    "total_reward",
                    "mean_satisfaction",
                    "fulfillment_fraction",
                    "mean_timestep_minimum",
                ]:
                    self.assertEqual(summary[field], 0.0)
                self.assertEqual(env.channel.evaluate.call_count, 3)
                self.assertEqual(env.mobility_manager.advance.call_count, 2)
                self.assertEqual(env._apply_action.call_count, 2)


if __name__ == "__main__":
    unittest.main()
