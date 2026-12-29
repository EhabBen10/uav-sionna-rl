"""Masking checks using real geometry rules and deterministic Q-values."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from uav_rl.agent import DQNAgent
from uav_rl.environment import UAVPositioningEnv
from uav_rl.scene import UAVScene


class ActionMaskTests(unittest.TestCase):
    def make_agent(self):
        agent = DQNAgent(2, 7, 0.001, 0.9, 1.0, 0.05, 0.99, 10, 1, 100)
        with torch.no_grad():
            for net in (agent.policy_dqn, agent.target_dqn):
                for parameter in net.parameters():
                    parameter.zero_()
            agent.policy_dqn.fc2.bias[5] = 100
            agent.policy_dqn.fc2.bias[1] = 2
            agent.target_dqn.fc2.bias[5] = 100
            agent.target_dqn.fc2.bias[1] = 2
        return agent

    def test_exploitation_exploration_and_unmasked_compatibility(self):
        agent = self.make_agent()
        state = np.zeros(2)
        mask = np.array([True, True, False, False, False, False, False])
        self.assertEqual(agent.select_action(state, False)[0], 5)
        self.assertEqual(agent.select_action(state, False, mask)[0], 1)
        for _ in range(100):
            self.assertIn(agent.select_action(state, True, mask)[0], [0, 1])
        with self.assertRaises(ValueError):
            agent.select_action(state, False, np.zeros(7, dtype=bool))

    def test_learning_uses_next_mask_and_terminal_has_no_bootstrap(self):
        for done, expected in [(False, 2.8), (True, 1.0)]:
            agent = self.make_agent()
            mask = [True, True, False, False, False, False, False]
            agent.store_transition(np.zeros(2), 0, 1.0, np.zeros(2), done, mask)
            mask[5] = True  # Replay must keep its own copy.
            targets = []
            def loss(current, target):
                targets.append(target.clone())
                return torch.nn.functional.smooth_l1_loss(current, target)
            agent.loss_fn = loss
            self.assertTrue(np.isfinite(agent.optimize()))
            self.assertAlmostEqual(targets[0].item(), expected, places=5)

    def test_mask_matches_altitude_boundary_and_building_rules_without_moving(self):
        scene = object.__new__(UAVScene)
        scene.minimum_altitude_m = 50
        scene.maximum_altitude_m = 122
        scene.horizontal_clearance_m = 0
        scene.vertical_clearance_m = 0
        scene.building_bounds = []
        scene.get_scene_bounds = Mock(return_value=dict(x_min=-10, x_max=10, y_min=-10, y_max=10))
        scene.get_uav_position = Mock(return_value=[0, 0, 120])
        scene.move_uav = Mock()
        env = object.__new__(UAVPositioningEnv)
        env.uav_scene = scene
        env.movement_step = 5
        env.channel = Mock()
        self.assertFalse(env.get_action_mask()[5])
        scene.get_uav_position.return_value = [10, 0, 50]
        mask = env.get_action_mask()
        self.assertTrue(mask[0])
        self.assertFalse(mask[1])
        self.assertFalse(mask[6])
        scene.get_uav_position.return_value = [0, 0, 50]
        scene.building_bounds = [dict(x_min=4, x_max=6, y_min=-1, y_max=1, z_max=70)]
        self.assertFalse(env.get_action_mask()[1])
        scene.move_uav.assert_not_called()
        env.channel.evaluate.assert_not_called()


if __name__ == '__main__':
    unittest.main()
