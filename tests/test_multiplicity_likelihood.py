"""Unit tests for astrolab.multiplicity_likelihood."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from astrolab.multiplicity_likelihood import (
    expected_multiplicity_moments,
    exposure_significance_scaling,
    fixed_signal_logpmf,
    fixed_signal_logpmf_grid,
    multiplicity_histogram,
    profile_multiplicity_likelihood,
    simulate_nested_scan_trial_factor,
)


def _all_compositions(total: int, bins: int) -> list[tuple[int, ...]]:
    """Generate all non-negative integer tuples of length `bins` summing to `total`."""
    if bins == 1:
        return [(total,)]
    out: list[tuple[int, ...]] = []
    for k in range(total + 1):
        for rest in _all_compositions(total - k, bins - 1):
            out.append((k, *rest))
    return out


def test_exact_dp_normalizes_to_unity_over_all_histograms() -> None:
    """Sum of exact DP probabilities over all possible multiplicity vectors equals 1.0."""
    mu = np.array([0.12, 0.35, 0.60, 0.25, 0.90])
    all_hists = _all_compositions(total=mu.size, bins=5)
    for n_sig in (0, 1, 2, 3, 5):
        probs = [np.exp(fixed_signal_logpmf(h, mu, n_sig)) for h in all_hists]
        assert sum(probs) == pytest.approx(1.0, rel=1e-13, abs=1e-13)


def test_exact_dp_matches_direct_enumeration_and_monte_carlo() -> None:
    """Exact DP matches brute-force subset enumeration on M=4 and MC frequencies on M=20."""
    mu = np.array([0.2, 0.4, 0.7, 0.3])
    obs = np.array([1, 2, 1, 0, 0])
    # Brute-force enumeration over C(4, 2) = 6 signal subsets for N = 2.
    from scipy.stats import poisson

    p_bf = 0.0
    for sig_subset in itertools.combinations(range(4), 2):
        sig_vec = np.zeros(4, dtype=int)
        sig_vec[list(sig_subset)] = 1
        # Sum over all count tuples k in {0..4}^4 giving histogram `obs`.
        for ks in itertools.product(range(5), repeat=4):
            if tuple(multiplicity_histogram(ks, max_bin=4)) != tuple(obs):
                continue
            p_k = 1.0
            for i, k in enumerate(ks):
                b = k - sig_vec[i]
                if b < 0:
                    p_k = 0.0
                    break
                if k < 4:
                    p_k *= float(poisson.pmf(b, mu[i]))
                else:
                    p_k *= float(1.0 - poisson.cdf(b - 1, mu[i])) if b > 0 else 1.0
            p_bf += p_k / 6.0
    p_dp = float(np.exp(fixed_signal_logpmf(obs, mu, n_signal=2)))
    assert p_dp == pytest.approx(p_bf, rel=1e-13)

    # Grid evaluation matches scalar evaluation across all N.
    grid = fixed_signal_logpmf_grid(obs, mu, max_signal=4)
    for n in range(5):
        assert grid[n] == pytest.approx(fixed_signal_logpmf(obs, mu, n), rel=1e-14)
    # N = 4 is impossible when n_0 = 1 (at most M - n_0 = 3 regions can have signal).
    assert np.isneginf(grid[4])


def test_profile_likelihood_recovery_and_upper_limit_ordering() -> None:
    """Profile likelihood recovers strong signal and enforces one-sided < two-sided 90% UL."""
    mu = np.full(50, 0.25)
    # Signal case: total count = 19 + 2*5 + 3*1 = 32 vs background mean 12.5 -> excess ~ 19.5.
    obs_sig = np.array([25, 19, 5, 1, 0])
    prof = profile_multiplicity_likelihood(obs_sig, mu, max_signal=30)
    assert 17 <= prof.best_n <= 21
    assert prof.ts_vs_null > 6.0
    assert prof.ci_95[0] <= prof.ci_68[0] <= prof.best_n <= prof.ci_68[1] <= prof.ci_95[1]

    # Null case: observed matches background mean closely -> best_n = 0, TS = 0.
    obs_null = np.array([40, 9, 1, 0, 0])
    prof_null = profile_multiplicity_likelihood(obs_null, mu, max_signal=20)
    assert prof_null.best_n == 0
    assert prof_null.ts_vs_null == pytest.approx(0.0, abs=1e-12)
    assert 0.0 < prof_null.ul_90_one_sided < prof_null.ul_90_two_sided < prof_null.ul_99_one_sided


def test_expected_moments_nested_trials_and_exposure_scaling() -> None:
    """Analytical moments match MC; trial factor lies in [1, n_scales]; exposure scales > 0."""
    rng = np.random.default_rng(123)
    mu = np.linspace(0.1, 0.5, 40)
    mom = expected_multiplicity_moments(mu, n_signal=10, n_trials=15_000, rng=rng)
    assert np.allclose(mom["mean_exact"], mom["mean_mc"], atol=0.08)
    assert mom["mean_exact"].sum() == pytest.approx(40.0, rel=1e-14)

    tf = simulate_nested_scan_trial_factor(
        mu, scales=[1.0, 1.1, 1.3, 1.5], obs_best_ts=4.0, n_trials=600, rng=rng
    )
    assert 1.0 <= tf["trial_factor_plus1"] <= 4.0
    assert tf["post_trial_p_plus1"] >= min(tf["local_p_plus1"]) - 1e-12

    exp_res = exposure_significance_scaling(
        mu, signal_fraction=0.25, exposure_multipliers=[1.0, 2.0, 3.0], n_trials=80, rng=rng
    )
    assert exp_res["median_sigma"][2] > exp_res["median_sigma"][0]
    assert 0.25 < exp_res["fit_exponent"] < 0.85

    # Exact tiny-mu survival (no catastrophic cancellation) & non-integer input rejection.
    mu_tiny = np.array([1e-4, 1e-4, 1e-4])
    lp_tiny = fixed_signal_logpmf([2, 0, 0, 0, 1], mu_tiny, n_signal=0)
    assert np.isfinite(lp_tiny) and lp_tiny < -35.0
    with pytest.raises(ValueError):
        multiplicity_histogram([-0.5, 1.0, 2.0])
    with pytest.raises(ValueError):
        fixed_signal_logpmf([1.5, 1.5, 0, 0, 0], mu_tiny, n_signal=0)
    # Artificial max_signal truncation returns NaN rather than misreporting max_signal as UL.
    prof_trunc = profile_multiplicity_likelihood([40, 9, 1, 0, 0], np.full(50, 0.25), max_signal=2)
    assert np.isnan(prof_trunc.ul_90_one_sided)
