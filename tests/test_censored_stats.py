"""Unit tests for astrolab.censored_stats (censored Kendall tau, MC errors, permutations)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import kendalltau, norm

from astrolab.censored_stats import (
    akritas_siebert_tau,
    censored_kendall_permutation,
    kendall_null_std,
    normal_sigma_from_p,
    sample_asymmetric_errors,
    sample_size_significance_curve,
)


def test_uncensored_matches_scipy_kendalltau() -> None:
    """Without censoring or ties the estimator equals scipy's Kendall tau exactly."""
    rng = np.random.default_rng(1)
    for n in (5, 12, 40):
        x = rng.normal(size=n)
        y = 0.6 * x + rng.normal(size=n)
        tau, n_conc, n_disc, n_inf = akritas_siebert_tau(x, y)
        assert n_inf == n_conc + n_disc == n * (n - 1) // 2
        assert abs(tau - kendalltau(x, y).statistic) < 1e-14


def test_monotone_limits_and_transform_invariance() -> None:
    """Strictly monotone relations give +/-1; strictly increasing transforms change nothing."""
    x = np.arange(1.0, 11.0)
    assert akritas_siebert_tau(x, x**3)[0] == 1.0
    assert akritas_siebert_tau(x, -x)[0] == -1.0

    rng = np.random.default_rng(7)
    xv = rng.uniform(0.5, 5.0, 25)
    yv = xv + rng.normal(scale=0.8, size=25)
    yv = yv - yv.min() + 0.1
    xc = rng.choice([-1, 0, 0, 1], size=25)
    yc = rng.choice([-1, 0, 0, 1], size=25)
    base = akritas_siebert_tau(xv, yv, xc, yc)
    transformed = akritas_siebert_tau(np.log10(xv), yv**3 + 2.0, xc, yc)
    assert base == transformed


def test_censored_pairs_excluded_by_hand() -> None:
    """Hand-counted cases: incomparable upper limits, lower limits, ties."""
    # y bounds: [1], (-inf, 2], [3], (-inf, 10]: only pairs (0,2) and (1,2) are ordered.
    tau, n_conc, n_disc, n_inf = akritas_siebert_tau(
        [1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 10.0], y_cens=[0, -1, 0, -1]
    )
    assert (tau, n_conc, n_disc, n_inf) == (1.0, 2, 0, 2)

    # A lower limit at 5 sits above both detections: two discordant, one concordant pair.
    tau, n_conc, n_disc, n_inf = akritas_siebert_tau(
        [1.0, 2.0, 3.0], [5.0, 1.0, 3.0], y_cens=[1, 0, 0]
    )
    assert (n_conc, n_disc, n_inf) == (1, 2, 3)
    assert tau == pytest.approx(-1.0 / 3.0, abs=1e-15)

    # A detection tied with an upper limit at the same value, and a plain tie, are dropped.
    assert akritas_siebert_tau([1.0, 2.0], [2.0, 2.0], y_cens=[0, -1])[3] == 0
    tau, _, _, n_inf = akritas_siebert_tau([1.0, 1.0, 2.0], [1.0, 2.0, 3.0])
    assert (tau, n_inf) == (1.0, 2)

    # Two upper limits on x are never comparable to each other.
    assert akritas_siebert_tau([1.0, 5.0], [1.0, 2.0], x_cens=[-1, -1])[3] == 0
    assert np.isnan(akritas_siebert_tau([1.0, 5.0], [1.0, 2.0], x_cens=[-1, -1])[0])


def test_invalid_inputs_raise() -> None:
    """Bad flags, NaNs and mismatched lengths are rejected."""
    with pytest.raises(ValueError):
        akritas_siebert_tau([1.0, 2.0], [1.0, 2.0], y_cens=[0, 2])
    with pytest.raises(ValueError):
        akritas_siebert_tau([1.0, np.nan], [1.0, 2.0])
    with pytest.raises(ValueError):
        akritas_siebert_tau([1.0, 2.0, 3.0], [1.0, 2.0])


def test_split_normal_percentiles_and_positivity() -> None:
    """Median and 1-sigma percentiles match the asymmetric errors; zero errors stay exact."""
    rng = np.random.default_rng(3)
    draws = sample_asymmetric_errors([10.0, 4.0], [1.0, 0.0], [3.0, 0.0], 200_000, rng)
    assert draws.shape == (200_000, 2)
    q16, q50, q84 = np.percentile(draws[:, 0], [15.8655, 50.0, 84.1345])
    assert q50 == pytest.approx(10.0, abs=0.04)
    assert q16 == pytest.approx(9.0, abs=0.03)
    assert q84 == pytest.approx(13.0, abs=0.06)
    assert np.all(draws[:, 1] == 4.0)

    pos = sample_asymmetric_errors([1.0], [2.0], [2.0], 50_000, rng, positive=True)
    assert np.all(pos > 0.0)
    with pytest.raises(ValueError):
        sample_asymmetric_errors([1.0], [-1.0], [1.0], 10, rng)
    with pytest.raises(ValueError):
        sample_asymmetric_errors([-1.0], [1.0], [1.0], 10, rng, positive=True)


def test_normal_sigma_from_p() -> None:
    """Exact two- and one-sided Gaussian equivalents, including the p = 0 and p = 1 limits."""
    for s in (0.5, 1.0, 3.0, 5.0, 8.0):
        assert normal_sigma_from_p(2.0 * norm.sf(s)) == pytest.approx(s, rel=1e-12)
        assert normal_sigma_from_p(norm.sf(s), two_sided=False) == pytest.approx(s, rel=1e-12)
    assert normal_sigma_from_p(0.0) == np.inf
    assert normal_sigma_from_p(1.0) == 0.0
    assert np.allclose(normal_sigma_from_p([0.3173105078629141, 1.0]), [1.0, 0.0])
    with pytest.raises(ValueError):
        normal_sigma_from_p(1.5)


def test_mc_error_propagation_and_fixed_limits() -> None:
    """Zero errors reproduce the point estimate; large errors dilute tau; limits stay fixed."""
    x = np.arange(1.0, 9.0)
    res = censored_kendall_permutation(x, 2.0 * x, n_mc=20, n_perm=200, seed=1)
    assert res.tau_point == res.tau_mean == 1.0
    assert res.tau_std == 0.0

    err = 3.0 * np.ones_like(x)
    noisy = censored_kendall_permutation(
        x, 2.0 * x, x_err=(err, err), y_err=(err, err), n_mc=300, n_perm=200, seed=2
    )
    assert 0.0 < noisy.tau_mean < 0.95
    assert noisy.tau_std > 0.0
    assert noisy.tau_mc.shape == (300,)

    # Errors attached only to censored entries must not perturb anything.
    y_cens = np.array([0, 0, -1, 0, 0, 1, 0, 0])
    big = np.where(y_cens != 0, 50.0, 0.0)
    fixed = censored_kendall_permutation(
        x, 2.0 * x, y_cens=y_cens, y_err=(big, big), n_mc=50, n_perm=200, seed=3
    )
    assert fixed.tau_std == pytest.approx(0.0, abs=1e-15)
    assert fixed.tau_mean == pytest.approx(fixed.tau_point, abs=1e-15)


def test_permutation_calibration_under_null_and_exact_floor() -> None:
    """Null p-values are close to uniform; a perfect N=5 ranking gives p near 2/5!."""
    rng = np.random.default_rng(11)
    pvals = []
    for k in range(200):
        x, y = rng.normal(size=(2, 12))
        pvals.append(censored_kendall_permutation(x, y, n_mc=1, n_perm=200, seed=k).p_value)
    pvals = np.asarray(pvals)
    assert 0.04 <= np.mean(pvals <= 0.10) <= 0.17
    assert 0.40 <= np.mean(pvals <= 0.50) <= 0.62

    x = np.arange(1.0, 6.0)
    res = censored_kendall_permutation(x, x, n_mc=1, n_perm=24_000, seed=5)
    assert res.p_value == pytest.approx(2.0 / 120.0, abs=0.003)
    assert res.p_value_plus1 > res.p_value
    assert res.sigma == pytest.approx(normal_sigma_from_p(res.p_value))


def test_power_curve_monotone() -> None:
    """Attainable significance of a perfectly linear relation grows with sample size."""
    curve = sample_size_significance_curve([4, 6, 9, 13], n_mc=40, n_perm=400, seed=0)
    assert np.all(np.diff(curve["sigma_normal"]) > 0.0)
    assert np.all(curve["tau_mean"] > 0.6)
    assert np.all(np.diff(curve["sigma_exact_floor"]) > 0.0)
    assert curve["exact_min_p"][0] == pytest.approx(2.0 / 24.0)
    assert kendall_null_std(10) == pytest.approx(np.sqrt(2.0 * 25.0 / (9.0 * 90.0)))


def test_normalization_modes_and_undefined_permutations_excluded() -> None:
    """Distinguish comparable vs all_pairs normalization and exclude NaN permutations."""
    # Four-point censored sample with 2 concordant pairs and 4 incomparable pairs (total 6).
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([1.0, 2.0, 10.0, 10.0])
    y_cens = np.array([0, 0, -1, -1])
    tau_comp, nc, nd, ni = akritas_siebert_tau(x, y, y_cens=y_cens, normalization="comparable")
    tau_all, nc2, nd2, ni2 = akritas_siebert_tau(x, y, y_cens=y_cens, normalization="all_pairs")
    assert (nc, nd, ni) == (nc2, nd2, ni2) == (1, 0, 1)
    assert tau_comp == pytest.approx(1.0)
    assert tau_all == pytest.approx(1.0 / 6.0)

    # Three-point counterexample: most permutations have zero informative pairs (NaN);
    # conditioning on defined permutations must give p == 1.0 (every valid perm has |tau|=1).
    x3 = np.array([1.0, 2.0, 3.0])
    c3 = np.array([-1, 0, -1])
    res = censored_kendall_permutation(x3, x3, x_cens=c3, y_cens=c3, n_mc=1, n_perm=1500, seed=7)
    assert res.n_perm_undefined > 500
    assert res.n_perm_valid + res.n_perm_undefined == 1500
    assert res.p_value == pytest.approx(1.0)

    res_all = censored_kendall_permutation(
        x3, x3, x_cens=c3, y_cens=c3, n_mc=1, n_perm=1500, seed=7, normalization="all_pairs"
    )
    assert res_all.n_perm_undefined == 0
    assert res_all.tau_point == pytest.approx(1.0 / 3.0)
