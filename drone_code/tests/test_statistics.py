"""Tests for Evaluation_Nate_New/nate_statistics.py (ported from Alan's
analysis/tests/test_statistics.py). Plain NumPy and SciPy; no Isaac Sim."""
import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Evaluation_Nate_New"))

import nate_statistics as st


SETTINGS = dict(resampling_seed=20261114, confidence_level=.95, alpha=.05,
                bootstrap_resamples=1000)


class StatisticsTest(unittest.TestCase):

    def test_holm_known_values_keep_order_and_missing_slots(self):
        np.testing.assert_allclose(st.holm_adjust([.04, .001, .03]), [.06, .003, .06])
        self.assertEqual(st.holm_adjust([.04, None, .001]), [.08, None, .003])

        with self.assertRaises(ValueError):
            st.holm_adjust([float("nan")])

    def test_ten_consistent_improvements_reach_the_exact_minimum(self):
        result = st.effect_statistics(np.arange(1, 11, dtype=float), np.zeros(10),
                                      SETTINGS, "ten")
        self.assertEqual(result["mean_difference"], -5.5)
        self.assertEqual(result["model_lower"], 10)
        self.assertEqual(result["wilcoxon_p"], 2 / 2 ** 10)
        self.assertEqual(result["sign_test_p"], 2 / 2 ** 10)
        self.assertLess(result["mean_difference_ci_high"], 0)

    def test_bootstrap_repeats_and_swapping_reverses_the_effect(self):
        a_values = np.array([.2, .5, .1, .4, .7, .9, .3, .8])
        b_values = np.array([.15, .3, .2, .1, .9, .4, .1, .6])
        a = st.effect_statistics(a_values, b_values, SETTINGS, "repeat")
        self.assertEqual(a, st.effect_statistics(a_values, b_values, SETTINGS, "repeat"))

        reverse = st.effect_statistics(b_values, a_values, SETTINGS, "repeat")
        self.assertAlmostEqual(reverse["mean_difference"], -a["mean_difference"])
        self.assertEqual(reverse["wilcoxon_p"], a["wilcoxon_p"])
        self.assertAlmostEqual(reverse["mean_difference_ci_low"], -a["mean_difference_ci_high"])

    def test_zero_single_and_empty_samples_are_labeled(self):
        zeros = st.effect_statistics([0] * 10, [0] * 10, SETTINGS, "zeros")
        self.assertEqual(zeros["wilcoxon_p"], 1)
        self.assertEqual(zeros["ci_status"], "degenerate_observed_sample_not_equivalence")
        self.assertIsNone(zeros["relative_mean_reduction_percent"])
        self.assertEqual(st.effect_statistics([1], [0], SETTINGS, "one")["ci_status"],
                         "insufficient_pairs")
        self.assertIsNone(st.effect_statistics([], [], SETTINGS, "empty")["wilcoxon_p"])

    def test_ties_use_permutations(self):
        result = st.effect_statistics([1, 1, 1, 1], [0, 0, 1, 1], SETTINGS, "ties")
        self.assertEqual(result["wilcoxon_method"], "exhaustive_permutation_ties_or_zeros")
        self.assertEqual((result["model_lower"], result["ties"]), (2, 2))

    def test_mcnemar_uses_only_discordant_pairs(self):
        result = st.binary_statistics([False] * 10, [True] * 10)
        self.assertEqual(result["mcnemar_p"], 2 / 2 ** 10)
        self.assertEqual(result["rate_difference"], 1)
        self.assertEqual(st.binary_statistics([False, True], [False, True])["mcnemar_p"], 1)

    def test_adjust_gives_family_and_all_scopes(self):
        rows = [dict(wind=w, wilcoxon_p=p, sign_test_p=p)
                for w, p in (("a", .01), ("a", .02), ("b", .01))]
        st.adjust(rows, lambda r: r["wind"], SETTINGS)
        self.assertAlmostEqual(rows[0]["wilcoxon_p_holm"], .02)
        self.assertAlmostEqual(rows[2]["wilcoxon_p_holm"], .01)
        self.assertAlmostEqual(rows[0]["wilcoxon_p_holm_all"], .03)
        self.assertEqual(rows[0]["family_size"], 2)

    def test_pairing_rejects_duplicates_gaps_and_wind_mismatch(self):
        def flight(seed, rmse):
            return dict(scenario="hover", wind_profile="training_range", seed=seed,
                        wind_seed=9223372036854775801, route_seconds=10., wind_speed=3.,
                        failed=False, failure_reason=None, position_rmse=rmse,
                        cross_track_rmse=rmse, max_deviation=rmse, cross_track_max=rmse,
                        saturation_rate=0.)

        baseline = [flight(s, s + 1.) for s in range(3)]
        model = [flight(s, .1) for s in range(3)]
        pairs = st.pair_flights(baseline, model)
        self.assertEqual(len(pairs), 3)
        self.assertEqual(pairs[0]["wind_seed"], 9223372036854775801)

        with self.assertRaisesRegex(ValueError, "Duplicate"):
            st.pair_flights(baseline + baseline[:1], model)

        with self.assertRaisesRegex(ValueError, "Missing"):
            st.pair_flights(baseline, model[:-1])

        changed = copy.deepcopy(model)
        changed[1]["wind_seed"] += 1

        with self.assertRaisesRegex(ValueError, "Wind seed"):
            st.pair_flights(baseline, changed)

    def test_seed_blocks_count_seeds_not_flights(self):
        pairs = [dict(scenario=r, wind_profile="w", seed=s,
                      baseline={"position_rmse": float(s + 1)}, model={"position_rmse": .1})
                 for r in ("hover", "straight") for s in range(3)]
        seeds, baseline, model = st.seed_blocks(pairs)
        self.assertEqual(seeds, [0, 1, 2])
        self.assertEqual(baseline, [1., 2., 3.])

    def test_group_seeds_are_stable_and_distinct(self):
        self.assertEqual(st.deterministic_seed(42, "hover"), st.deterministic_seed(42, "hover"))
        self.assertNotEqual(st.deterministic_seed(42, "hover"), st.deterministic_seed(42, "circle"))


if __name__ == "__main__":
    unittest.main()
