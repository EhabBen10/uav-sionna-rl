"""Oracle lookahead must match real motion without changing simulation state."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from uav_rl.configuration import ProjectConfig
from uav_rl.environment import UAVPositioningEnv
from uav_rl.mobility import MobilityManager, MobilityNetwork, UserMover
from uav_rl.scenarios import ScenarioDataset


def make_manager():
    network = MobilityNetwork()
    for node, position in enumerate([(0, 0, 1.5), (10, 0, 1.5), (10, 20, 1.5)]):
        network.graph.add_node(node, position=position)
    network.graph.add_edge(0, 1, length_m=10.0)
    network.graph.add_edge(1, 2, length_m=20.0)
    return MobilityManager([
        UserMover(network, [0, 1, 2], 2.0, 2, member_spacing_m=3.0),
        UserMover(network, [2, 1, 0], 1.0, 1),
    ])


def make_environment(horizons=(), **kwargs):
    scene = SimpleNamespace(
        user_positions=make_manager().positions,
        minimum_altitude_m=50.0,
        maximum_altitude_m=100.0,
        get_scene_bounds=lambda: dict(x_min=0, x_max=20, y_min=0, y_max=20),
        get_uav_position=lambda: [10, 10, 50],
        reset_uav=Mock(),
        move_uav=Mock(return_value=True),
    )
    scene.get_user_positions = lambda: scene.user_positions
    scene.set_user_positions = lambda positions: setattr(scene, "user_positions", positions)
    scenarios = SimpleNamespace(
        number_of_users=3,
        create_manager=lambda scenario_id: make_manager(),
        demands={"test": np.array([25.0, 26.0, 27.0])},
    )
    channel = SimpleNamespace(evaluate=Mock(return_value=[
        SimpleNamespace(rate_bps=60e6, snr_db=10.0) for _ in range(3)
    ]))
    return UAVPositioningEnv(
        scene, channel, scenarios, max_steps=2, time_step_s=0.5,
        future_position_horizons_s=horizons,
        **kwargs,
    )


class FuturePositionTests(unittest.TestCase):
    def test_turns_spacing_endpoints_and_no_mutation(self):
        manager = make_manager()
        manager.advance(2.0)
        before = manager.positions.copy()
        distances = [m.distance_along_path_m for m in manager.user_movers]
        # At t=6, the first group has rounded the corner, with spacing intact.
        np.testing.assert_allclose(manager.positions_after(4), [
            [10, 2, 1.5], [10, 5, 1.5], [10, 14, 1.5],
        ])
        for horizon in [0, 0.5, 4, 20, 100]:
            expected = deepcopy(manager).advance(horizon)
            np.testing.assert_allclose(manager.positions_after(horizon), expected)
        np.testing.assert_array_equal(manager.positions, before)
        self.assertEqual(distances, [m.distance_along_path_m for m in manager.user_movers])
        for horizon in [-1, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                manager.positions_after(horizon)

    def test_actual_training_scenario_matches_future_simulation(self):
        network = MobilityNetwork.from_csv(PROJECT_ROOT / "scenes/aarhustrojborg/mobility_routes.csv")
        dataset = ScenarioDataset(
            PROJECT_ROOT / "scenes/aarhustrojborg/mobility_scenarios/300steps/train.csv",
            network,
        )
        manager = dataset.create_manager(dataset.scenario_ids[0])
        manager.advance(37)
        before = manager.positions.copy()
        for horizon in [5, 10, 20, 1000]:
            np.testing.assert_allclose(
                manager.positions_after(horizon), deepcopy(manager).advance(horizon),
            )
        np.testing.assert_array_equal(manager.positions, before)

    def test_observation_alignment_and_unchanged_dynamics(self):
        baseline = make_environment()
        oracle = make_environment((5, 10, 20))
        current, _ = baseline.reset(options={"scenario_id": "test"})
        future, _ = oracle.reset(options={"scenario_id": "test"})
        self.assertEqual(current.shape, (13,))
        self.assertEqual(future.shape, (31,))
        np.testing.assert_array_equal(future[:13], current)
        oracle.channel.evaluate.assert_not_called()
        # Independently specify the expected five-second coordinates after a turn.
        np.testing.assert_allclose(future[13:19], [0, -1, 0, -0.7, 0, 0.5], atol=1e-7)
        before = oracle.mobility_manager.positions.copy()
        np.testing.assert_array_equal(oracle._get_obs(), future)
        np.testing.assert_array_equal(oracle.mobility_manager.positions, before)
        for _ in range(2):
            old = baseline.step(0)
            new = oracle.step(0)
            np.testing.assert_array_equal(new[0][:13], old[0])
            self.assertEqual(new[1:4], old[1:4])
            np.testing.assert_array_equal(new[4]["user_positions"], old[4]["user_positions"])
            self.assertTrue(oracle.observation_space.contains(new[0]))
            # Horizons are relative to the new observation time, even at episode end.
            expected = np.stack([
                deepcopy(oracle.mobility_manager).advance(h)[:, :2] / 10 - 1
                for h in (5, 10, 20)
            ]).ravel()
            np.testing.assert_allclose(new[0][13:], expected, atol=1e-7)
        self.assertEqual(oracle.channel.evaluate.call_count, 2)
        reset, _ = oracle.reset(options={"scenario_id": "test"})
        np.testing.assert_array_equal(reset, future)

    def test_config_toggle_and_old_saved_configs(self):
        raw = yaml.safe_load((PROJECT_ROOT / "config/baseline.yaml").read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"

            def load(options):
                config = deepcopy(raw)
                config.pop("future_positions", None)
                if options is not None:
                    config["future_positions"] = options
                path.write_text(yaml.safe_dump(config))
                return ProjectConfig(path).future_position_horizons_s

            self.assertEqual(load(None), ())
            self.assertEqual(load({"enabled": False, "horizons_s": [5, 10, 20]}), ())
            self.assertEqual(load({"enabled": True, "horizons_s": [5, 10, 20]}), (5, 10, 20))
            for options in [
                {"enabled": "false"}, {"enabled": True},
                {"enabled": True, "horizons_s": [-1]},
                {"enabled": True, "horizons_s": [float("nan")]},
                {"enabled": True, "horizons_s": [True]},
                {"enabled": True, "horizons_s": "5,10"},
            ]:
                with self.subTest(options=options), self.assertRaises(ValueError):
                    load(options)


if __name__ == "__main__":
    unittest.main()
