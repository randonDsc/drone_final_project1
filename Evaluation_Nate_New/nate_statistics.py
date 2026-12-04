"""Seed-paired statistics for analyze_statistics.py (experiment 07).

Ported from Alan's analysis (branch alan/mujoco, analysis/stats_tools.py and
analysis/METHODS.md), generalized from flight1 vs PID on three winds to any
model against PID or another model, on every route and wind of experiment 01.

Every comparison is paired: the same route, wind profile and seed, so the same
start, route and wind realization. For each pair, difference = model - baseline;
negative favors the model for an error.

- Effects: mean, median and SD of the differences, win/tie counts, and a
  pointwise 95% BCa bootstrap interval for the mean difference.
- Tests: two-sided Wilcoxon signed-rank (exact, or exhaustive sign permutations
  with ties or zeros) and an exact sign test, each Holm-adjusted within its
  family.
- Outcomes (completed, failed, collided): exact McNemar on the discordant
  pairs, with Clopper-Pearson intervals for each controller's rate.
- Seed blocks: the same 10 seeds recur in every condition, so a benchmark over
  several conditions averages them within each seed and resamples the 10 seeds.

Plain Python with NumPy and SciPy; no project imports.
"""
import hashlib
import math
import warnings

import numpy as np
from scipy import stats


PRIMARY = "position_rmse"
SECONDARY = ("cross_track_rmse", "max_deviation", "cross_track_max", "saturation_rate")
METRICS = (PRIMARY,) + SECONDARY
OUTCOMES = ("completed", "failed", "collided")
UNITS = {"position_rmse": "m", "cross_track_rmse": "m", "max_deviation": "m",
         "cross_track_max": "m", "saturation_rate": "fraction"}

# Differences within this count as ties; rank tests round to 12 decimals.
TOLERANCE = 1e-12
RANK_DECIMALS = 12


def deterministic_seed(master, label):
    """A bootstrap seed per group, stable across runs and group order."""
    return int.from_bytes(hashlib.sha256(f"{master}:{label}".encode()).digest()[:8], "big")


def holm_adjust(pvalues):
    """Holm step-down adjustment, in input order. None (a test that could not
    run) keeps its slot in the family, as p = 1."""
    values = np.asarray([1.0 if p is None else float(p) for p in pvalues])

    if not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError("P-values must be finite and in [0, 1]")

    order = np.argsort(values, kind="stable")
    adjusted = np.minimum(1, np.maximum.accumulate(
        values[order] * (len(values) - np.arange(len(values)))))
    result = np.empty(len(values))
    result[order] = adjusted
    return [None if p is None else float(result[i]) for i, p in enumerate(pvalues)]


def effect_statistics(baseline, model, settings, label):
    """Paired effect, BCa interval and both tests for one group of pairs."""
    baseline, model = np.asarray(baseline, float), np.asarray(model, float)

    if baseline.ndim != 1 or baseline.shape != model.shape or not np.all(np.isfinite([baseline, model])):
        raise ValueError("Finite, paired one-dimensional metric arrays are required")

    seed = deterministic_seed(settings["resampling_seed"], label)
    result = dict(
        n_pairs=len(baseline), baseline_mean=None, model_mean=None,
        mean_difference=None, median_difference=None, difference_sd=None,
        mean_difference_ci_low=None, mean_difference_ci_high=None,
        ci_status="no_observations", model_lower=0, baseline_lower=0, ties=0,
        relative_mean_reduction_percent=None, wilcoxon_statistic=None,
        wilcoxon_p=None, sign_test_p=None, wilcoxon_method="not_tested",
        bootstrap_seed=seed,
    )

    if not len(baseline):
        return result

    difference = model - baseline
    result.update(
        baseline_mean=float(baseline.mean()), model_mean=float(model.mean()),
        mean_difference=float(difference.mean()),
        median_difference=float(np.median(difference)),
        difference_sd=float(difference.std(ddof=1)) if len(baseline) > 1 else None,
        relative_mean_reduction_percent=(
            float(100 * (baseline.mean() - model.mean()) / baseline.mean())
            if baseline.mean() > 0 else None),
        model_lower=int(np.sum(difference < -TOLERANCE)),
        baseline_lower=int(np.sum(difference > TOLERANCE)),
        ties=int(np.sum(abs(difference) <= TOLERANCE)),
    )

    if len(baseline) < 2:
        result["ci_status"] = "insufficient_pairs"
    elif float(np.ptp(difference)) <= TOLERANCE:
        result.update(mean_difference_ci_low=float(difference.mean()),
                      mean_difference_ci_high=float(difference.mean()),
                      ci_status="degenerate_observed_sample_not_equivalence")
    else:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ci = stats.bootstrap(
                (difference,), np.mean,
                confidence_level=settings["confidence_level"],
                n_resamples=settings["bootstrap_resamples"], batch=2000,
                method="BCa", rng=np.random.default_rng(seed),
            ).confidence_interval

        if np.all(np.isfinite(ci)):
            result.update(mean_difference_ci_low=float(ci.low),
                          mean_difference_ci_high=float(ci.high), ci_status="BCa")
        else:
            # Falling back to another interval would change the stated method.
            result["ci_status"] = "BCa_unavailable_inspect_sample"

        result["bootstrap_warning"] = "; ".join(sorted({str(w.message) for w in caught}))

    # Rounding applies only to the rank tests, not to estimates or intervals.
    ranked = np.round(difference, RANK_DECIMALS)
    ranked[abs(difference) <= TOLERANCE] = 0

    if not np.any(ranked):
        result.update(wilcoxon_statistic=0.0, wilcoxon_p=1.0, sign_test_p=1.0,
                      wilcoxon_method="all_zero_no_rank_information")
        return result

    nonzero = ranked[ranked != 0]

    if len(nonzero) == len(ranked) and len(np.unique(abs(nonzero))) == len(nonzero):
        method, method_name = "exact", "exact_nonzero_distinct"
    else:
        # Exhaustive sign permutations for small samples with ties or zeros.
        exhaustive = len(ranked) <= 15
        method = stats.PermutationMethod(
            n_resamples=np.inf if exhaustive else settings["bootstrap_resamples"],
            rng=np.random.default_rng(seed))
        method_name = ("exhaustive_permutation_ties_or_zeros" if exhaustive
                       else "monte_carlo_permutation_ties_or_zeros")

    test = stats.wilcoxon(ranked, zero_method="wilcox", alternative="two-sided", method=method)
    result.update(
        wilcoxon_statistic=float(test.statistic), wilcoxon_p=float(test.pvalue),
        wilcoxon_method=method_name,
        sign_test_p=float(stats.binomtest(
            result["model_lower"], result["model_lower"] + result["baseline_lower"], p=.5).pvalue),
    )
    return result


def binary_statistics(baseline, model, confidence=.95):
    """Paired counts, exact McNemar and Clopper-Pearson rates for one outcome."""
    baseline, model = np.asarray(baseline, bool), np.asarray(model, bool)

    if baseline.ndim != 1 or baseline.shape != model.shape or not len(baseline):
        raise ValueError("Nonempty paired binary arrays are required")

    baseline_only = int(np.sum(baseline & ~model))
    model_only = int(np.sum(~baseline & model))
    discordant = baseline_only + model_only

    result = dict(
        n_pairs=len(baseline),
        both_true=int(np.sum(baseline & model)),
        baseline_only_true=baseline_only, model_only_true=model_only,
        both_false=int(np.sum(~baseline & ~model)), discordant_pairs=discordant,
        baseline_true=int(baseline.sum()), model_true=int(model.sum()),
        baseline_rate=float(baseline.mean()), model_rate=float(model.mean()),
        rate_difference=float(model.mean() - baseline.mean()),
        # Exact conditional McNemar = binomial test on the discordant pairs.
        mcnemar_p=(float(stats.binomtest(model_only, discordant, p=.5).pvalue)
                         if discordant else 1.0),
    )

    for name, values in (("baseline", baseline), ("model", model)):
        ci = stats.binomtest(int(values.sum()), len(values)).proportion_ci(
            confidence_level=confidence, method="exact")
        result[name + "_rate_ci_low"], result[name + "_rate_ci_high"] = float(ci.low), float(ci.high)

    return result


def adjust(rows, family_of, settings, tests=("wilcoxon", "sign_test")):
    """Holm-adjust each test within the families family_of(row) gives, and
    within all rows together (the *_holm_all sensitivity columns)."""
    families = {}

    for row in rows:
        families.setdefault(family_of(row), []).append(row)

    for test in tests:
        for name, group in families.items():
            for row, p in zip(group, holm_adjust([r[test + "_p"] for r in group])):
                row[test + "_p_holm"] = p
                row[test + "_reject_holm"] = p is not None and p <= settings["alpha"]

        for row, p in zip(rows, holm_adjust([r[test + "_p"] for r in rows])):
            row[test + "_p_holm_all"] = p
            row[test + "_reject_holm_all"] = p is not None and p <= settings["alpha"]

    for row in rows:
        name = family_of(row)
        row.update(test_family=name, family_size=len(families[name]),
                   all_family_size=len(rows),
                   intervals="pointwise_not_multiplicity_adjusted")


def pair_flights(baseline_rows, model_rows):
    """Match each model flight with the baseline flight on the same route,
    wind and seed; refuse duplicates, gaps and any wind or route mismatch."""
    def index(rows, side):
        result = {}

        for row in rows:
            key = (row["scenario"], row["wind_profile"], int(row["seed"]))

            if key in result:
                raise ValueError(f"Duplicate {side} flight: {key}")

            result[key] = row

        return result

    baseline, model = index(baseline_rows, "baseline"), index(model_rows, "model")

    if set(baseline) != set(model):
        missing = sorted(set(baseline) ^ set(model))
        raise ValueError(f"Missing pair member for {len(missing)} flights, e.g. {missing[0]}")

    pairs = []

    for key in sorted(model):
        a, b = baseline[key], model[key]

        if int(a["wind_seed"]) != int(b["wind_seed"]):
            raise ValueError(f"Wind seed mismatch: {key}")

        for field in ("route_seconds", "wind_speed"):
            x, y = a.get(field), b.get(field)

            if (x is None) != (y is None) or (
                    x is not None and not math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12)):
                raise ValueError(f"Paired {field} mismatch: {key}")

        for row in (a, b):
            for metric in METRICS:
                if not math.isfinite(row[metric]) or row[metric] < 0:
                    raise ValueError(f"Invalid {metric}: {key}")

            if bool(row["failed"]) != bool(row["failure_reason"]):
                raise ValueError(f"Failure flag and reason disagree: {key}")

        pairs.append(dict(scenario=key[0], wind_profile=key[1], seed=key[2],
                          wind_seed=int(a["wind_seed"]), baseline=a, model=b))

    return pairs


def seed_blocks(pairs, metric=PRIMARY):
    """Per seed, the mean of the metric over the given pairs: (seeds,
    baseline means, model means)."""
    seeds = sorted({p["seed"] for p in pairs})
    baseline, model = [], []

    for seed in seeds:
        group = [p for p in pairs if p["seed"] == seed]
        baseline.append(float(np.mean([p["baseline"][metric] for p in group])))
        model.append(float(np.mean([p["model"][metric] for p in group])))

    return seeds, baseline, model
