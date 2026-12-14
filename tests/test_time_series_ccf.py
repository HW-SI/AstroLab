"""Independent unit tests for astrolab.time_series_ccf."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from astrolab.time_series_ccf import (
    ZDCFResult,
    ar1_red_noise,
    iccf_centroid,
    sample_truncated_normal,
    split_normal_loglike,
    weighted_quantiles,
    zdcf,
    zdcf_fisher_moments,
    zdcf_peak_likelihood,
)


def test_zdcf_fisher_moments_exact_eq13_and_irregular_recovery() -> None:
    """Verify Alexander Eqs. 5-8, exact Eq. 13 (H2 counterexample), edge truncation & M04."""
    r_val, n_val = 0.5, 11
    m = 10.0
    expected_zbar = np.arctanh(r_val) + (r_val / (2.0 * m)) * (
        1.0 + (5.0 + r_val**2) / (4.0 * m) + (11.0 + 2.0 * r_val**2 + 3.0 * r_val**4) / (8.0 * m**2)
    )
    expected_sz = np.sqrt(
        (1.0 / m)
        * (
            1.0
            + (4.0 - r_val**2) / (2.0 * m)
            + (22.0 - 6.0 * r_val**2 - 3.0 * r_val**4) / (6.0 * m**2)
        )
    )
    zb, sz, drm, drp = zdcf_fisher_moments(r_val, n_val)
    assert float(zb) == pytest.approx(expected_zbar, rel=1e-14)
    assert float(sz) == pytest.approx(expected_sz, rel=1e-14)
    assert float(drm) == pytest.approx(abs(np.tanh(expected_zbar - expected_sz) - r_val), rel=1e-14)
    assert float(drp) == pytest.approx(abs(np.tanh(expected_zbar + expected_sz) - r_val), rel=1e-14)

    # Exact |r| == 1 boundary (L1)
    zb1, sz1, drm1, drp1 = zdcf_fisher_moments(1.0, 11)
    assert np.isposinf(float(zb1)) and np.isfinite(float(sz1))
    assert float(drm1) == 0.0 and float(drp1) == 0.0

    # Decisive Alexander Eq. (13) counterexample (H2): r=(0.69, 0.70), n=(11, 100)
    # Fixed-moment approx wrongly picks bin 0 (0.519 vs 0.481);
    # exact Eq. (13) picks bin 1 (0.4414 vs 0.5586).
    syn_res = ZDCFResult(
        lags=np.array([0.0, 1.0]),
        lag_err_minus=np.array([0.2, 0.2]),
        lag_err_plus=np.array([0.2, 0.2]),
        r=np.array([0.69, 0.70]),
        r_err_minus=np.array([0.1, 0.05]),
        r_err_plus=np.array([0.1, 0.05]),
        n_pairs=np.array([11, 100]),
        n_rejected=np.array([0, 0]),
        bin_edges=np.array([[-0.2, 0.2], [0.8, 1.2]]),
    )
    pk_h2 = zdcf_peak_likelihood(syn_res, grid_size=1201)
    assert pk_h2.ml_index == 1
    assert pk_h2.likelihood[0] == pytest.approx(0.441419, abs=2e-4)
    assert pk_h2.likelihood[1] == pytest.approx(0.558581, abs=2e-4)
    assert pk_h2.edge_truncated is True
    assert 0.55 < pk_h2.enclosed_probability < 0.68

    # Interior 5-bin likelihood benchmark catching M04 (target 0.34134 vs 0.49)
    res_m04 = ZDCFResult(
        lags=np.array([-2.0, -1.0, 0.0, 1.0, 2.0]),
        lag_err_minus=np.full(5, 0.2),
        lag_err_plus=np.full(5, 0.2),
        r=np.array([0.25, 0.55, 0.72, 0.55, 0.25]),
        r_err_minus=np.full(5, 0.1),
        r_err_plus=np.full(5, 0.1),
        n_pairs=np.full(5, 20),
        n_rejected=np.zeros(5, dtype=int),
        bin_edges=np.column_stack([np.arange(-2, 3) - 0.1, np.arange(-2, 3) + 0.1]),
    )
    pk_m04 = zdcf_peak_likelihood(res_m04, grid_size=801)
    assert pk_m04.ml_index == 2
    assert pk_m04.edge_truncated is False
    assert pk_m04.enclosed_probability == pytest.approx(0.682689, abs=0.015)

    # Irregularly sampled multi-pulse lag recovery
    rng = np.random.default_rng(12345)
    t1 = np.sort(rng.uniform(0.0, 60.0, 95))
    t2 = np.sort(rng.uniform(0.0, 60.0, 90))
    t2 = t2[(t2 < 24.0) | (t2 > 30.0)]
    true_lag = 3.2

    def _signal(t: np.ndarray) -> np.ndarray:
        return (
            1.5 * np.exp(-0.5 * ((t - 12.0) / 1.8) ** 2)
            + 2.0 * np.exp(-0.5 * ((t - 38.0) / 2.2) ** 2)
            + 1.0 * np.exp(-0.5 * ((t - 50.0) / 1.5) ** 2)
        )

    y1 = _signal(t1) + rng.normal(0.0, 0.06, len(t1))
    y2 = _signal(t2 - true_lag) + rng.normal(0.0, 0.06, len(t2))

    res = zdcf(t1, y1, t2, y2, min_pairs=11, lag_range=(-12.0, 12.0))
    assert np.all(res.n_pairs >= 11)
    assert np.all(np.diff(res.lags) > 0.0)
    assert int(np.sum(res.n_rejected)) > 0

    pk = zdcf_peak_likelihood(res, lag_window=(-10.0, 10.0), grid_size=601)
    assert abs(pk.peak_lag - true_lag) < 0.35
    assert pk.err_minus > 0.0 and pk.err_plus > 0.0
    assert np.sum(pk.likelihood) == pytest.approx(1.0, rel=1e-12)

    res_rev = zdcf(t2, y2, t1, y1, min_pairs=11, lag_range=(-12.0, 12.0))
    pk_rev = zdcf_peak_likelihood(res_rev, lag_window=(-10.0, 10.0), grid_size=601)
    assert abs(pk_rev.peak_lag + true_lag) < 0.35

    iccf = iccf_centroid(t1, y1, t2, y2, np.linspace(-10.0, 10.0, 401))
    assert iccf.has_positive_peak is True
    assert abs(iccf.peak_lag - true_lag) < 0.25
    assert abs(iccf.centroid_lag - true_lag) < 0.25


def test_validation_guards_constant_segments_and_tie_blocks() -> None:
    """Verify domain guards, H3 non-binary constant NaNs, and L1 float tie-block preservation."""
    with pytest.raises(ValueError):
        zdcf_fisher_moments(0.5, np.inf)
    with pytest.raises(ValueError):
        zdcf_fisher_moments(0.5, 11.5)
    with pytest.raises(ValueError):
        zdcf(np.arange(15.0), np.full(15, np.nan), np.arange(15.0), np.arange(15.0))

    # H3: non-binary-exact constants (0.1, 0.3, 1e8) & one-sided constants MUST return all NaN!
    t = np.arange(20.0)
    for const_val in (0.1, 0.3, 1.0, 1.0e8):
        y_c = np.full(20, const_val)
        res_cc = zdcf(t, y_c, t, y_c, min_pairs=11)
        assert np.all(np.isnan(res_cc.r))
        res_cs = zdcf(t, y_c, t, np.sin(t), min_pairs=11)
        assert np.all(np.isnan(res_cs.r))
        ic_cc = iccf_centroid(t, y_c, t, y_c, np.arange(-3.0, 4.0))
        assert np.all(np.isnan(ic_cc.r))
        assert ic_cc.has_positive_peak is False

    # L1: strictly anti-correlated ICCF has no positive peak
    ic_neg = iccf_centroid(t, t, t, -t, np.array([-2.0, -1.0, 0.0, 1.0, 2.0]))
    assert ic_neg.has_positive_peak is False
    assert np.isnan(ic_neg.centroid_lag)

    # L1: float grid t = np.arange(40) * 0.1 with eps_lag=0 must NOT fragment ties
    t_f = np.arange(40.0) * 0.1
    y_f = np.exp(-0.5 * ((t_f - 1.5) / 0.3) ** 2) + 0.05 * np.sin(7.0 * t_f)
    res_f = zdcf(t_f, y_f, t_f, y_f, min_pairs=11, eps_lag=0.0, lag_range=(-1.05, 1.05))
    assert len(res_f.lags) == 21
    zero_bins = np.flatnonzero(np.abs(res_f.lags) < 1e-9)
    assert len(zero_bins) == 1
    assert int(res_f.n_pairs[int(zero_bins[0])]) == len(t_f)
    assert float(res_f.r[int(zero_bins[0])]) == pytest.approx(1.0, abs=1e-12)


def test_ar1_red_noise_recursion_and_stationary_moments() -> None:
    """Verify exact AR(1) recursion / draw order, marginal sigma, and lag-k autocorrelation."""
    sigma, phi, n = 1.7, 0.6, 12
    out = ar1_red_noise(np.random.default_rng(99), n, sigma, phi)
    ref_rng = np.random.default_rng(99)
    eps = ref_rng.normal(0.0, sigma * np.sqrt(1.0 - phi**2), n)
    x0 = ref_rng.normal(0.0, sigma)
    assert out.shape == (n,)
    assert out[0] == x0
    np.testing.assert_array_equal(out[1:], [phi * out[i - 1] + eps[i] for i in range(1, n)])

    # Large-sample stationary statistics: Var = sigma^2, rho_k = phi^k
    big = ar1_red_noise(np.random.default_rng(2024), 200_000, sigma, phi)
    assert abs(float(np.mean(big))) < 0.03
    assert float(np.std(big)) == pytest.approx(sigma, rel=0.02)
    centered = big - np.mean(big)
    var = float(np.dot(centered, centered))
    for k in (1, 2, 3):
        rho_k = float(np.dot(centered[:-k], centered[k:])) / var
        assert rho_k == pytest.approx(phi**k, abs=0.01)

    # phi = 0 reduces to white noise with marginal sigma
    white = ar1_red_noise(np.random.default_rng(7), 100_000, sigma, 0.0)
    assert float(np.std(white)) == pytest.approx(sigma, rel=0.02)
    assert abs(float(np.corrcoef(white[:-1], white[1:])[0, 1])) < 0.01


def test_split_normal_loglike_asymmetric_branches_and_broadcasting() -> None:
    """Verify err_hi for model-above, err_lo for model-below, and (N, k) broadcasting."""
    y_obs = np.array([2.5, 3.5, 1.0])
    err_lo = np.array([1.1, 0.7, 0.9])
    err_hi = np.array([0.7, 1.2, 1.0])

    # Model exactly at the data -> 0
    assert float(split_normal_loglike(y_obs, y_obs, err_lo, err_hi)) == 0.0

    # One residual above (+0.7 -> err_hi=0.7), one below (-1.4 -> err_lo=0.7), one exact
    y_mod = np.array([3.2, 2.1, 1.0])
    expected = -0.5 * ((0.7 / 0.7) ** 2 + (-1.4 / 0.7) ** 2 + 0.0)
    assert float(split_normal_loglike(y_mod, y_obs, err_lo, err_hi)) == pytest.approx(
        expected, rel=1e-14
    )

    # Swapping err_lo/err_hi must change the result (catches swapped asymmetric errors)
    swapped = float(split_normal_loglike(y_mod, y_obs, err_hi, err_lo))
    assert swapped != pytest.approx(expected, rel=1e-6)

    # Symmetric errors reduce to an ordinary Gaussian chi^2 / 2; rows are independent
    s_grid = np.linspace(1.0, 40.0, 7)
    y_grid = s_grid[:, None] * np.array([1.0 / 9.0, 1.0 / 5.5, 1.0 / 5.5 - 1.0 / 9.0])[None, :]
    sig = 0.5 * (err_lo + err_hi)
    ll = split_normal_loglike(y_grid, y_obs, sig, sig)
    ll_ref = -0.5 * np.sum(((y_grid - y_obs) / sig) ** 2, axis=1)
    assert ll.shape == (7,)
    np.testing.assert_allclose(ll, ll_ref, rtol=1e-14)
    for i in range(len(s_grid)):
        assert ll[i] == pytest.approx(split_normal_loglike(y_grid[i], y_obs, sig, sig), rel=1e-14)


def test_weighted_quantiles_exact_and_importance_weighted() -> None:
    """Verify interpolated cumulative-weight quantiles on exact and importance-sampled cases."""
    x = np.array([4.0, 1.0, 3.0, 2.0])
    w = np.ones(4)
    # Cumulative weights [0.25, 0.5, 0.75, 1.0] on sorted x = [1, 2, 3, 4]
    q15, q50, q85 = weighted_quantiles(x, w)
    assert q15 == pytest.approx(1.0, abs=1e-14)  # clamped below first node
    assert q50 == pytest.approx(2.0, abs=1e-14)
    assert q85 == pytest.approx(3.4, rel=1e-14)
    assert weighted_quantiles(x, 7.3 * w) == pytest.approx((q15, q50, q85), rel=1e-14)
    assert weighted_quantiles(x, w, (0.25, 0.75)) == pytest.approx((1.0, 3.0), rel=1e-14)

    # Unequal weights: cw = [0.25, 1.0] on x = [0, 10] -> median at 10 * (0.25 / 0.75)
    (med,) = weighted_quantiles(np.array([10.0, 0.0]), np.array([3.0, 1.0]), (0.5,))
    assert med == pytest.approx(10.0 / 3.0, rel=1e-14)

    # Importance-weighted target density 2x on [0, 1] from uniform proposals: CDF = x^2
    rng = np.random.default_rng(31)
    u = rng.uniform(0.0, 1.0, 400_000)
    iq15, iq50, iq85 = weighted_quantiles(u, 2.0 * u)
    assert iq15 == pytest.approx(np.sqrt(0.15), abs=3e-3)
    assert iq50 == pytest.approx(np.sqrt(0.50), abs=3e-3)
    assert iq85 == pytest.approx(np.sqrt(0.85), abs=3e-3)


def test_sample_truncated_normal_support_mass_and_moments() -> None:
    """Verify exact support, rejected prior mass, and truncated-normal moments vs scipy."""
    for mean, std, lo, hi in (
        (4.0, 2.0, 0.05, 20.0),
        (6.0e13, 5.0e13, 1.0e11, 5.0e14),
        (-0.8, 0.7, -2.0, -0.525),
    ):
        draws, rej = sample_truncated_normal(np.random.default_rng(5), mean, std, lo, hi, 200_000)
        assert draws.shape == (200_000,)
        assert np.all((draws >= lo) & (draws <= hi))
        kept_ref = stats.norm.cdf(hi, mean, std) - stats.norm.cdf(lo, mean, std)
        assert rej == pytest.approx(1.0 - kept_ref, abs=1e-12)
        a, b = (lo - mean) / std, (hi - mean) / std
        ref = stats.truncnorm(a, b, loc=mean, scale=std)
        assert float(np.mean(draws)) == pytest.approx(ref.mean(), abs=0.01 * std)
        assert float(np.std(draws)) == pytest.approx(ref.std(), rel=0.01)

    # Russell et al. (2024) broad-p alpha prior on p in [2.05, 5.0] rejects ~39% of mass
    _, rej_alpha = sample_truncated_normal(np.random.default_rng(0), -0.8, 0.7, -2.0, -0.525, 10)
    assert rej_alpha == pytest.approx(0.3905, abs=0.005)

    # Same generator state -> identical draws
    d1, _ = sample_truncated_normal(np.random.default_rng(11), 0.0, 1.0, -1.0, 2.0, 50)
    d2, _ = sample_truncated_normal(np.random.default_rng(11), 0.0, 1.0, -1.0, 2.0, 50)
    np.testing.assert_array_equal(d1, d2)

    # High #4: extreme far-tail truncation stays strictly inside [lo, hi]
    far, rej_far = sample_truncated_normal(np.random.default_rng(1), 0.0, 1.0, 9.0, 10.0, 32)
    assert far.shape == (32,)
    assert np.all((far >= 9.0) & (far <= 10.0))
    assert np.all(np.isfinite(far))
    assert 0.999999 < rej_far <= 1.0
    with pytest.raises(ValueError):
        sample_truncated_normal(np.random.default_rng(1), 0.0, -1.0, 0.0, 1.0, 4)
    with pytest.raises(ValueError):
        sample_truncated_normal(np.random.default_rng(1), 0.0, 1.0, 2.0, 1.0, 4)

    # Low #14: integer weights succeed cleanly; negative or zero-sum weights raise
    (med_int,) = weighted_quantiles(np.array([0.0, 10.0]), np.array([1, 3]), (0.5,))
    assert med_int == pytest.approx(10.0 / 3.0, rel=1e-14)
    with pytest.raises(ValueError):
        weighted_quantiles(np.array([0.0, 1.0]), np.array([-1.0, 2.0]))
    with pytest.raises(ValueError):
        weighted_quantiles(np.array([0.0, 1.0]), np.array([0.0, 0.0]))
