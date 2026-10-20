"""Observed velocities must be causal, reset safely, and preserve dynamics."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

from test_future_positions import make_environment, PROJECT_ROOT
from uav_rl.configuration import ProjectConfig


class UserVelocityTests(unittest.TestCase):
    def test_velocity_units_history_reset_and_unchanged_dynamics(self):
        baseline = make_environment()
        env = make_environment(user_velocity_enabled=True, user_velocity_scale_mps=2.0)
        initial, _ = env.reset(options={"scenario_id": "test"})
        old, _ = baseline.reset(options={"scenario_id": "test"})
        self.assertEqual(initial.shape, (19,))
        np.testing.assert_array_equal(initial[:13], old)
        np.testing.assert_array_equal(initial[-6:], 0)
        for _ in range(2):
            result = env.step(0)
            reference = baseline.step(0)
            # Half-second displacement: users 0/1 move +x at 2 m/s;
            # user 2 moves -y at 1 m/s. Normalize by 2 m/s.
            np.testing.assert_allclose(result[0][-6:], [1, 0, 1, 0, 0, -0.5])
            np.testing.assert_array_equal(env._get_obs(), result[0])
            np.testing.assert_array_equal(env._get_obs(), result[0])
            np.testing.assert_array_equal(result[0][:13], reference[0])
            self.assertEqual(result[1:4], reference[1:4])
            self.assertTrue(env.observation_space.contains(result[0]))
        reset, _ = env.reset(options={"scenario_id": "test"})
        np.testing.assert_array_equal(reset, initial)

    def test_clipping_and_future_input_coexistence(self):
        env = make_environment((5,), user_velocity_enabled=True, user_velocity_scale_mps=0.5)
        env.reset(options={"scenario_id": "test"})
        obs, *_ = env.step(0)
        self.assertEqual(obs.shape, (25,))
        np.testing.assert_array_equal(obs[-6:], [1, 0, 1, 0, 0, -1])
        self.assertTrue(env.observation_space.contains(obs))

    def test_saved_config_compatibility_and_validation(self):
        raw = yaml.safe_load((PROJECT_ROOT / "config/baseline.yaml").read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            config = deepcopy(raw)
            config.pop("user_velocity", None)
            path.write_text(yaml.safe_dump(config))
            self.assertFalse(ProjectConfig(path).user_velocity_enabled)
            for options in [{"enabled": "true"}, {"scale_mps": 0}, {"scale_mps": float("nan")}]:
                config["user_velocity"] = options
                path.write_text(yaml.safe_dump(config))
                with self.assertRaises(ValueError):
                    ProjectConfig(path)
        settings = ProjectConfig()
        self.assertTrue(settings.user_velocity_enabled)
        self.assertEqual(settings.training["episodes"], 500)


if __name__ == "__main__":
    unittest.main()
