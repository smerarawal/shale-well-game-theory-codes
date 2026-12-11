"""Unit checks for adaptive solver engagement decisions."""
import math
import random
import unittest

from adaptive_policy import PressureMargins, adaptive_decide, fit_pressure_margins
from decision import SolverOutcome


class AdaptivePolicyTests(unittest.TestCase):
    def setUp(self):
        self.margins = PressureMargins(
            cohort="test", q_below=1.0, q_above=1.0,
            calibration_geologies=10, source="unit_test", alpha=0.10,
            spread_floor_pa=10_000.0)

    def test_geology_level_calibration_uses_finite_sample_max(self):
        rows = [dict(cohort="c", geology=g, actual_peak_pa=1e6 + g * 1000,
                     predicted_peak_pa=1e6, ensemble_spread_pa=100_000)
                for g in range(10)]
        margins = fit_pressure_margins(rows, alpha=0.10, minimum_geologies=9)["c"]
        self.assertEqual(margins.calibration_geologies, 10)
        self.assertAlmostEqual(margins.q_above, 0.09)
        self.assertEqual(margins.q_below, 0.0)

    def test_near_cap_uncertainty_expands_only_potential_improvement(self):
        outcomes = {0: SolverOutcome(1e6, 10.0),
                    1: SolverOutcome(5.1e6, 20.0),
                    2: SolverOutcome(2e6, 2.0)}
        calls = []
        result = adaptive_decide([0, 1, 2], 1, 5e6,
            {0: 10.0, 1: 20.0, 2: 2.0},
            {0: 1e6, 1: 4.9e6, 2: 2e6},
            {0: 0.0, 1: 200_000.0, 2: 0.0}, self.margins,
            lambda action: (calls.append(action) or outcomes[action]))
        self.assertEqual(result.selected, 0)
        self.assertEqual(set(calls), {0, 1})
        self.assertIn("calibrated_pressure_interval_overlaps_cap",
                      dict(result.trigger_by_action)[1])
        self.assertIn("ensemble_disagreement_widens_interval",
                      dict(result.trigger_by_action)[1])
        self.assertIn(2, result.pruned)

    def test_possible_safe_action_is_checked_when_shortlist_has_no_feasible(self):
        outcomes = {0: SolverOutcome(5.2e6, 9.0),
                    1: SolverOutcome(4.8e6, 8.0),
                    2: SolverOutcome(7e6, 1.0)}
        calls = []
        result = adaptive_decide([0, 1, 2], 1, 5e6,
            {0: 9.0, 1: 8.0, 2: 1.0},
            {0: 5.2e6, 1: 4.9e6, 2: 7e6},
            {0: 0.0, 1: 200_000.0, 2: 0.0}, self.margins,
            lambda action: (calls.append(action) or outcomes[action]))
        self.assertEqual(result.selected, 1)
        self.assertEqual(set(calls), {0, 1})
        self.assertIn(2, result.pruned)

    def test_out_of_domain_forces_full_menu(self):
        outcomes = {i: SolverOutcome((i + 1) * 1e6, float(i)) for i in range(4)}
        calls = []
        result = adaptive_decide(range(4), 2, 5e6,
            {i: float(i) for i in outcomes},
            {i: 1e6 for i in outcomes}, {i: 0.0 for i in outcomes},
            self.margins,
            lambda action: (calls.append(action) or outcomes[action]),
            force_full=True, force_full_reason="geology_outside_validation_support")
        self.assertTrue(result.full_menu)
        self.assertEqual(set(calls), set(outcomes))
        self.assertTrue(all("forced_full_solver" in reason
                            for _action, reason in result.trigger_by_action))

    def test_small_calibration_fails_closed_to_full_solver(self):
        rows = [dict(cohort="c", geology=g, actual_peak_pa=1e6,
                     predicted_peak_pa=1e6, ensemble_spread_pa=0.0)
                for g in range(3)]
        margins = fit_pressure_margins(rows, alpha=0.10,
                                       minimum_geologies=9)["c"]
        self.assertTrue(math.isinf(margins.q_below))
        outcomes = {i: SolverOutcome(6e6, float(i)) for i in range(4)}
        calls = []
        result = adaptive_decide(range(4), 1, 5e6,
            {i: float(i) for i in outcomes}, {i: 1e6 for i in outcomes},
            {i: 0.0 for i in outcomes}, margins,
            lambda action: (calls.append(action) or outcomes[action]))
        self.assertTrue(result.full_menu)
        self.assertEqual(set(calls), set(outcomes))

    def test_randomized_menus_match_exhaustive_when_intervals_cover(self):
        rng = random.Random(91)
        for _case in range(40):
            n = 32
            masses = {i: float(rng.choice([1, 2, 3, 4, 5])) for i in range(n)}
            predicted = {i: rng.uniform(4.4e6, 5.6e6) for i in range(n)}
            spread = {i: rng.uniform(20_000.0, 250_000.0) for i in range(n)}
            actual = {i: predicted[i] + rng.uniform(-spread[i], spread[i])
                      for i in range(n)}
            outcomes = {i: SolverOutcome(actual[i], masses[i] -
                100.0 * (max(actual[i] - 5e6, 0.0) / 1e6) ** 2)
                for i in range(n)}
            order = sorted(range(n), key=lambda i:(predicted[i] > 5e6,
                            -masses[i], predicted[i], i))
            adaptive = adaptive_decide(order, 3, 5e6, masses, predicted,
                spread, self.margins, lambda action:outcomes[action])
            feasible = [i for i in range(n) if actual[i] <= 5e6]
            oracle = max(feasible, key=lambda i:(outcomes[i].score,
                         -outcomes[i].peak_pa, -i)) if feasible else None
            self.assertEqual(adaptive.selected, oracle)


if __name__ == "__main__":
    unittest.main()
