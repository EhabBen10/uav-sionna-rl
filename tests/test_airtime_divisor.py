"""Service accounting must agree with reward for both airtime modes."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from uav_rl.configuration import ProjectConfig
from uav_rl.environment import UAVPositioningEnv


def make_env(users=1, divisor=None):
    scene = SimpleNamespace(
        user_positions=[[0, 0, 1.5]] * users,
        minimum_altitude_m=50, maximum_altitude_m=122,
        get_scene_bounds=lambda: dict(x_min=-100, x_max=100, y_min=-100, y_max=100),
        get_uav_position=lambda: [0, 0, 50],
        get_user_positions=lambda: [[0, 0, 1.5]] * users,
    )
    env = UAVPositioningEnv(scene, None, SimpleNamespace(number_of_users=users),
                            airtime_divisor=divisor)
    env.user_demands_mbps = np.full(users, 25.0)
    return env


class AirtimeTests(unittest.TestCase):
    def test_service_and_reward(self):
        for users, divisor, service, satisfaction in (
            (1, None, 60, 1), (1, 6, 10, .4), (6, None, 10, .4)
        ):
            with self.subTest(users=users, divisor=divisor):
                env = make_env(users, divisor)
                metrics = [SimpleNamespace(rate_bps=60e6, snr_db=10)] * users
                info = env._get_info(metrics)
                np.testing.assert_allclose(info['service_mbps'], service)
                np.testing.assert_allclose(info['satisfaction'], satisfaction)
                self.assertAlmostEqual(env._calculate_reward(metrics), satisfaction)
                self.assertEqual(env.observation_space.shape, (4 + 3 * users,))

    def test_invalid_divisors(self):
        for divisor in (0, -1, True, 1.5, '6'):
            with self.subTest(divisor=divisor), self.assertRaises(ValueError):
                make_env(divisor=divisor)

    def test_configurable_divisor(self):
        root = Path(__file__).resolve().parents[1] / 'config'
        config = yaml.safe_load((root / 'one_user_old_centroid.yaml').read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.yaml'
            for divisor in (None, 1, 6):
                with self.subTest(divisor=divisor):
                    config['demand']['airtime_divisor'] = divisor
                    path.write_text(yaml.safe_dump(config))
                    self.assertEqual(ProjectConfig(path).airtime_divisor, divisor)


if __name__ == '__main__':
    unittest.main()
