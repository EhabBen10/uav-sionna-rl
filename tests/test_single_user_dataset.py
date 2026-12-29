"""Selected users must retain their original motion and demand."""

from pathlib import Path
import sys
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from uav_rl.mobility import MobilityNetwork
from uav_rl.scenarios import ScenarioDataset, SingleUserDataset


class SingleUserDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = PROJECT_ROOT / "scenes/aarhustrojborg"
        cls.original = ScenarioDataset(
            csv_path=root / "mobility_scenarios/300steps/validation.csv",
            network=MobilityNetwork.from_csv(root / "mobility_routes.csv"),
            expected_users=6,
            demands_path=root / "mobility_scenarios/300steps/validation_demands.csv",
        )

    def test_every_selected_user_matches_original_motion_and_demand(self):
        for user_index in range(6):
            selected = SingleUserDataset(self.original, user_index, True)
            self.assertEqual(selected.number_of_users, 1)
            self.assertEqual(selected.scenario_ids, self.original.scenario_ids)
            self.assertIs(selected.scenarios, self.original.scenarios)
            for scenario_id in selected.scenario_ids:
                with self.subTest(user=user_index, scenario=scenario_id):
                    original = self.original.create_manager(scenario_id)
                    manager = selected.create_manager(scenario_id)
                    self.assertEqual(manager.number_of_users, 1)
                    np.testing.assert_array_equal(
                        selected.initial_reference_positions[scenario_id],
                        original.positions,
                    )
                    np.testing.assert_array_equal(
                        selected.demands[scenario_id],
                        self.original.demands[scenario_id][[user_index]],
                    )
                    for step in (0.0, 1.0, 30.0, 269.0, 1000.0):
                        np.testing.assert_allclose(
                            manager.advance(step),
                            original.advance(step)[[user_index]],
                        )
                        np.testing.assert_allclose(
                            manager.positions_after(20.0),
                            original.positions_after(20.0)[[user_index]],
                        )
                    np.testing.assert_allclose(
                        manager.reset(), original.reset()[[user_index]]
                    )
                    self.assertEqual(original.number_of_users, 6)

    def test_optional_reference_and_reproducible_sampling(self):
        selected = SingleUserDataset(self.original, 0)
        self.assertIsNone(selected.initial_reference_positions)
        self.assertEqual(
            selected.sample_id(np.random.default_rng(41)),
            self.original.sample_id(np.random.default_rng(41)),
        )

    def test_invalid_indices_are_rejected(self):
        for index in (-1, 6, True, 0.5):
            with self.subTest(index=index), self.assertRaises(ValueError):
                SingleUserDataset(self.original, index)


if __name__ == "__main__":
    unittest.main()
