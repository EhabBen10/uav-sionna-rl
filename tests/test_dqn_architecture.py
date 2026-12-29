"""Check architecture selection and compatibility with original checkpoints."""
from pathlib import Path
import sys
import unittest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from uav_rl.dqn import DQN
from uav_rl.agent import DQNAgent


class ArchitectureTests(unittest.TestCase):
    def test_original_state_dict_still_loads(self):
        original = nn.Module()
        original.fc1 = nn.Linear(22, 256)
        original.fc2 = nn.Linear(256, 7)
        model = DQN(22, 7)
        model.load_state_dict(original.state_dict(), strict=True)
        state = torch.randn(4, 22)
        expected = original.fc2(torch.relu(original.fc1(state)))
        torch.testing.assert_close(model(state), expected)

    def test_two_hidden_layers_and_agent_checkpoint_roundtrip(self):
        def agent():
            return DQNAgent(22, 7, .001, .99, 1, .05, .999, 100, 2, 100, hidden_layers=2)
        source = agent()
        linear = [layer for layer in source.policy_dqn.modules() if isinstance(layer, nn.Linear)]
        self.assertEqual([(l.in_features, l.out_features) for l in linear], [(22, 256), (256, 256), (256, 7)])
        restored = agent()
        restored.load_checkpoint_state(source.get_checkpoint_state())
        state = torch.randn(4, 22)
        self.assertEqual(restored.policy_dqn(state).shape, (4, 7))
        torch.testing.assert_close(restored.policy_dqn(state), source.policy_dqn(state))
        torch.testing.assert_close(restored.target_dqn(state), source.target_dqn(state))


if __name__ == '__main__':
    unittest.main()
