import numpy as np
import pytest

from wrong_answers.stats import bootstrap_paired_diff, bootstrap_ratio, cluster_sums


def test_cluster_sums():
    cn, cd = cluster_sums([1, 0, 1, 1], [1, 1, 1, 1], ["a", "a", "b", "c"], ["a", "b", "c"])
    assert cn.tolist() == [1, 1, 1] and cd.tolist() == [2, 1, 1]


def test_point_estimate_is_pooled_ratio_and_ci_contains_it():
    cn = np.array([1.0, 4.0, 2.0, 0.0, 3.0])
    cd = np.array([4.0, 5.0, 4.0, 2.0, 5.0])
    iv = bootstrap_ratio(cn, cd, n_boot=500, seed=1)
    assert iv.point == pytest.approx(10 / 20)
    assert iv.low <= iv.point <= iv.high


def test_constant_rate_has_zero_width_ci():
    cn = np.array([1.0, 2.0, 3.0])
    cd = np.array([2.0, 4.0, 6.0])
    iv = bootstrap_ratio(cn, cd, n_boot=200, seed=0)
    assert iv.low == pytest.approx(0.5) and iv.high == pytest.approx(0.5)


def test_bootstrap_is_seeded():
    cn = np.array([1.0, 0.0, 2.0, 5.0])
    cd = np.array([3.0, 3.0, 3.0, 6.0])
    assert bootstrap_ratio(cn, cd, 300, seed=4) == bootstrap_ratio(cn, cd, 300, seed=4)


def test_paired_diff_identical_setups_is_zero():
    cn = np.array([1.0, 0.0, 2.0, 5.0])
    cd = np.array([3.0, 3.0, 3.0, 6.0])
    iv = bootstrap_paired_diff((cn, cd), (cn, cd), n_boot=300, seed=0)
    assert iv.point == 0.0 and iv.low == 0.0 and iv.high == 0.0


def test_paired_diff_detects_clear_difference():
    rng = np.random.default_rng(0)
    cd = np.full(30, 10.0)
    b = rng.integers(0, 4, 30).astype(float)
    a = b + 5  # a is always 0.5 higher per cluster
    iv = bootstrap_paired_diff((a, cd), (b, cd), n_boot=500, seed=0)
    assert iv.point == pytest.approx(0.5)
    assert iv.low == pytest.approx(0.5) and iv.high == pytest.approx(0.5)


def test_paired_ci_narrower_than_unpaired_when_correlated():
    rng = np.random.default_rng(1)
    cd = np.full(25, 10.0)
    base = rng.integers(0, 10, 25).astype(float)
    a = np.clip(base + rng.integers(0, 2, 25), 0, 10)
    iv = bootstrap_paired_diff((a, cd), (base, cd), n_boot=1000, seed=0)
    ia = bootstrap_ratio(a, cd, 1000, 0)
    ib = bootstrap_ratio(base, cd, 1000, 0)
    unpaired_width = np.hypot(ia.high - ia.low, ib.high - ib.low)
    assert (iv.high - iv.low) < unpaired_width
