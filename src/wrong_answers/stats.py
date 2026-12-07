"""Cluster (article-level) bootstrap for rates and paired differences.

Every metric here is a ratio sum(num) / sum(den) over questions, e.g. made-up
answers / unanswerable questions. Questions from the same article are not
independent, so we resample whole articles with replacement and recompute
the ratio from the summed numerators and denominators.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Interval:
    point: float
    low: float
    high: float


def cluster_sums(
    num: Sequence[float], den: Sequence[float], clusters: Sequence[str], order: Sequence[str]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sum num and den inside each cluster, in the given cluster order."""
    if not (len(num) == len(den) == len(clusters)):
        raise ValueError("num, den and clusters must have equal length")
    index = {c: i for i, c in enumerate(order)}
    cn = np.zeros(len(order))
    cd = np.zeros(len(order))
    for n, d, c in zip(num, den, clusters, strict=True):
        cn[index[c]] += n
        cd[index[c]] += d
    return cn, cd


def _resample_indices(n_clusters: int, n_boot: int, seed: int) -> NDArray[np.int64]:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_clusters, size=(n_boot, n_clusters))


def _ratio(
    cn: NDArray[np.float64], cd: NDArray[np.float64], idx: NDArray[np.int64]
) -> NDArray[np.float64]:
    tot_n = cn[idx].sum(axis=1)
    tot_d = cd[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot_d > 0, tot_n / np.where(tot_d > 0, tot_d, 1), np.nan)


def bootstrap_ratio(
    cn: NDArray[np.float64],
    cd: NDArray[np.float64],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Interval:
    if cd.sum() <= 0:
        raise ValueError("denominator is zero")
    point = float(cn.sum() / cd.sum())
    reps = _ratio(cn, cd, _resample_indices(len(cn), n_boot, seed))
    reps = reps[~np.isnan(reps)]
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return Interval(point, float(lo), float(hi))


def bootstrap_paired_diff(
    a: tuple[NDArray[np.float64], NDArray[np.float64]],
    b: tuple[NDArray[np.float64], NDArray[np.float64]],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Interval:
    """CI for ratio(a) - ratio(b) when a and b are measured on the same questions.

    The same resampled articles are used for both, which keeps the pairing.
    """
    (an, ad), (bn, bd) = a, b
    if len(an) != len(bn):
        raise ValueError("a and b must have the same clusters")
    point = float(an.sum() / ad.sum() - bn.sum() / bd.sum())
    idx = _resample_indices(len(an), n_boot, seed)
    diffs = _ratio(an, ad, idx) - _ratio(bn, bd, idx)
    diffs = diffs[~np.isnan(diffs)]
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return Interval(point, float(lo), float(hi))


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Cohen's kappa for two raters labeling the same items.

    kappa = (p_o - p_e) / (1 - p_e), where p_o is observed agreement and p_e is
    the agreement expected by chance from each rater's label frequencies.
    """
    if len(a) != len(b) or not a:
        raise ValueError("a and b must be non-empty and of equal length")
    n = len(a)
    p_o = sum(x == y for x, y in zip(a, b, strict=True)) / n
    labels = set(a) | set(b)
    p_e = sum((list(a).count(k) / n) * (list(b).count(k) / n) for k in labels)
    if p_e == 1:
        return 1.0
    return (p_o - p_e) / (1 - p_e)
