"""Bootstrap confidence intervals and paired hypothesis tests (status & continuous)."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np


def bootstrap_metric_ci(
    statuses: List[str],
    metric_fn: Callable[[List[str]], float],
    n_resamples: int = 1000,
    ci: float = 0.95,
    random_seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute mean and (lower, upper) bootstrap CI over discrete status strings."""
    rng = np.random.RandomState(random_seed)
    n = len(statuses)
    if n == 0:
        return 0.0, 0.0, 0.0

    stat_array = np.array(statuses)
    resampled_values = []
    for _ in range(n_resamples):
        indices = rng.randint(0, n, size=n)
        resampled_values.append(metric_fn(stat_array[indices].tolist()))

    alpha = (1.0 - ci) / 2.0
    lower = np.percentile(resampled_values, 100 * alpha)
    upper = np.percentile(resampled_values, 100 * (1 - alpha))
    return float(np.mean(resampled_values)), float(lower), float(upper)


def paired_bootstrap_test(
    statuses_a: List[str],
    statuses_b: List[str],
    metric_fn: Callable[[List[str]], float],
    n_resamples: int = 1000,
    ci: float = 0.95,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap test comparing condition A minus condition B on status metrics."""
    assert len(statuses_a) == len(statuses_b), "Both runs must evaluate identical question sets."
    if not statuses_a:
        return {"mean_diff": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "excludes_zero": False, "p_value": 1.0}

    rng = np.random.RandomState(random_seed)
    n = len(statuses_a)
    arr_a = np.array(statuses_a)
    arr_b = np.array(statuses_b)

    diffs = []
    for _ in range(n_resamples):
        indices = rng.randint(0, n, size=n)
        diffs.append(metric_fn(arr_a[indices].tolist()) - metric_fn(arr_b[indices].tolist()))

    alpha = (1.0 - ci) / 2.0
    lower = float(np.percentile(diffs, 100 * alpha))
    upper = float(np.percentile(diffs, 100 * (1 - alpha)))
    diffs_arr = np.asarray(diffs)
    p_val = float(2.0 * min(np.mean(diffs_arr <= 0), np.mean(diffs_arr >= 0)))
    return {
        "mean_diff": float(np.mean(diffs_arr)),
        "ci_lower": lower,
        "ci_upper": upper,
        "excludes_zero": bool(lower > 0 or upper < 0),
        "p_value": p_val,
    }


def bootstrap_mean_ci(
    values: Sequence[float],
    n_resamples: int = 1000,
    ci: float = 0.95,
    random_seed: int = 42,
) -> Tuple[float, float, float]:
    """Bootstrap CI for arbitrary per-example continuous scores (e.g. token F1, ECE terms)."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.RandomState(random_seed)
    arr = np.asarray(values, dtype=np.float64)
    means = [float(np.mean(arr[rng.randint(0, n, size=n)])) for _ in range(n_resamples)]
    alpha = (1.0 - ci) / 2.0
    return float(np.mean(means)), float(np.percentile(means, 100 * alpha)), float(np.percentile(means, 100 * (1 - alpha)))


def paired_bootstrap_mean_test(
    values_a: Sequence[float],
    values_b: Sequence[float],
    n_resamples: int = 1000,
    ci: float = 0.95,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap test comparing mean continuous difference (A - B)."""
    assert len(values_a) == len(values_b), "Paired arrays must have identical length."
    if not values_a:
        return {"mean_diff": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "excludes_zero": False, "p_value": 1.0}
    rng = np.random.RandomState(random_seed)
    diff_arr = np.asarray(values_a, dtype=np.float64) - np.asarray(values_b, dtype=np.float64)
    n = len(diff_arr)
    boot_diffs = np.array([float(np.mean(diff_arr[rng.randint(0, n, size=n)])) for _ in range(n_resamples)])
    alpha = (1.0 - ci) / 2.0
    lower = float(np.percentile(boot_diffs, 100 * alpha))
    upper = float(np.percentile(boot_diffs, 100 * (1 - alpha)))
    p_val = float(2.0 * min(np.mean(boot_diffs <= 0), np.mean(boot_diffs >= 0)))
    return {
        "mean_diff": float(np.mean(boot_diffs)),
        "ci_lower": lower,
        "ci_upper": upper,
        "excludes_zero": bool(lower > 0 or upper < 0),
        "p_value": p_val,
    }
