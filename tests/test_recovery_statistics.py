"""Unit tests for astrolab.recovery_statistics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from astrolab.recovery_statistics import (
    analytic_mixture_log_likelihood,
    calibrate_binomial_post_trial,
    cls_exclusion,
    fit_mixture_mle_and_profile,
    hdr_contour_levels,
    hdr_point_significance,
    jeffreys_beta_posterior_mean,
    jeffreys_beta_samples,
    marginalized_mixture_log_likelihood,
    ordered_binomial_test,
    poisson_binomial_distribution,
    reflected_kde_2d,
    unconditional_recovery_probability,
)


def test_ordered_binomial_ngc4151_anchor_and_calibration() -> None:
    p_top5 = [7.22e-5, 1.87e-3, 1.13e-2, 4.92e-2, 6.74e-2]
    res = ordered_binomial_test(p_top5, n_total=82)
    assert res["k_star"] == 1
    assert res["p_binom_min"] == pytest.approx(1.0 - (1.0 - 7.22e-5) ** 82, rel=1e-12)
    assert res["p_binom_min"] == pytest.approx(5.9031e-3, rel=1e-4)

    p_post, sigma_post = calibrate_binomial_post_trial(
        float(res["p_binom_min"]), 82, n_mc=4000, seed=7
    )
    # Continuous uniform null gives ~15x rank-scan trial factor (~0.08-0.10 vs 0.063 with TS=0 mass)
    assert 0.05 < p_post < 0.14
    assert 1.0 < sigma_post < 1.8


def test_unconditional_and_poisson_binomial_limits() -> None:
    p_cond = np.array([0.3, 0.7])
    p_bkg = np.array([0.05, 0.05])
    np.testing.assert_allclose(
        unconditional_recovery_probability(p_cond, p_bkg, np.zeros(2)), p_bkg, rtol=1e-12
    )
    np.testing.assert_allclose(
        unconditional_recovery_probability(p_cond, p_bkg, np.full(2, 100.0)), p_cond, rtol=1e-12
    )

    # Identical probabilities reduce Poisson-binomial to exact binomial
    p_same = np.full(20, 0.25)
    k, pmf, cdf = poisson_binomial_distribution(p_same)
    assert float(np.sum(pmf)) == pytest.approx(1.0, rel=1e-12)
    assert float(np.sum(k * pmf)) == pytest.approx(5.0, rel=1e-12)
    assert float(cdf[5]) == pytest.approx(float(np.sum(pmf[:6])), rel=1e-12)
    assert cls_exclusion(0.188, 0.621) == pytest.approx(0.3027375, rel=1e-5)


def test_marginalized_mixture_matches_analytic_independent_beta() -> None:
    rng = np.random.default_rng(123)
    n_src = 40
    trials = np.array([200, 200, 100, 100])
    k_det = np.column_stack(
        [
            rng.integers(5, 20, size=n_src),
            rng.integers(10, 40, size=n_src),
            rng.integers(20, 60, size=n_src),
            rng.integers(40, 85, size=n_src),
        ]
    )
    p_mc = jeffreys_beta_samples(k_det, trials[None, :], n_mc=8000, rng=rng)
    p_mean = jeffreys_beta_posterior_mean(k_det, trials[None, :])
    detected = np.zeros(n_src, dtype=int)
    detected[:3] = 1

    f_test = np.array([0.7, 0.2, 0.07, 0.03])
    ll_mc = marginalized_mixture_log_likelihood(f_test, detected, p_mc)
    ll_ana = analytic_mixture_log_likelihood(f_test, detected, p_mean)
    assert ll_mc == pytest.approx(ll_ana, abs=0.05)

    fit = fit_mixture_mle_and_profile(detected, p_mc, grid_points=15)
    assert np.sum(fit["best_f"]) == pytest.approx(1.0, rel=1e-9)
    # High-rate model 3 should be tightly constrained
    assert fit["ul_2sigma"][3] < fit["ul_2sigma"][1]


def test_reflected_kde_normalization_and_gaussian_hdr() -> None:
    rng = np.random.default_rng(99)
    # Interior bivariate normal well inside [0, 100] x [1, 4]
    x = rng.normal(50.0, 6.0, size=1500)
    y = rng.normal(2.5, 0.25, size=1500)
    kde = reflected_kde_2d(x, y, bounds=((0.0, 100.0), (1.0, 4.0)), grid_shape=(90, 90))
    assert kde["integral"] == pytest.approx(1.0, rel=5e-3)

    levels = hdr_contour_levels(kde["density"], kde["x_grid"], kde["y_grid"])
    assert levels[0] > levels[1] > 0.0

    # Center point has ~0 sigma; 2-sigma offset has ~2 sigma
    m_ctr, s_ctr = hdr_point_significance(kde["density"], kde["x_grid"], kde["y_grid"], 50.0, 2.5)
    m_off, s_off = hdr_point_significance(kde["density"], kde["x_grid"], kde["y_grid"], 62.0, 2.5)
    assert m_ctr < 0.15 and s_ctr < 0.3
    assert 0.70 < m_off < 0.99 and 1.2 < s_off < 2.8

    # Boundary-pinned samples still integrate cleanly to 1.0
    x_edge = np.clip(rng.normal(2.0, 4.0, size=400), 0.0, 100.0)
    y_edge = np.clip(rng.normal(3.9, 0.3, size=400), 1.0, 4.0)
    kde_edge = reflected_kde_2d(
        x_edge, y_edge, bounds=((0.0, 100.0), (1.0, 4.0)), weights=np.ones(400) * 5.0
    )
    assert kde_edge["integral"] == pytest.approx(1.0, rel=1e-2)
    assert math.isfinite(float(np.max(kde_edge["density"])))
