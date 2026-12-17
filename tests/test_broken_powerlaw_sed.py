"""Unit tests for `astrolab.broken_powerlaw_sed`."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate

from astrolab import broken_powerlaw_sed as bps


def test_fit_log_power_law_exact_and_orthogonal_pivot() -> None:
    nu = np.array([1.4e9, 4.8e9, 8.5e9, 15.0e9])
    alpha_true = 0.42
    f_ref_true = 12.5
    nu_ref_true = 5.0e9
    fl = f_ref_true * (nu / nu_ref_true) ** alpha_true

    # Unweighted exact recovery & zero off-diagonal covariance at default pivot
    fit = bps.fit_log_power_law(nu, fl)
    assert fit.alpha == pytest.approx(alpha_true, rel=1e-13)
    assert abs(fit.cov_log10[0, 1]) < 1e-15
    assert fit.chi2 < 1e-26
    assert fit.dof == 2 and not fit.weighted

    # Exact 2-point weighted fit gives finite propagated slope error (crucial for 2-band radio)
    f_err = 0.05 * fl[:2]
    fit2 = bps.fit_log_power_law(nu[:2], fl[:2], flux_err_mjy=f_err)
    sig_log = 0.05 / math.log(10.0)
    dx = math.log10(nu[1] / nu[0])
    expected_err = math.sqrt(2.0) * sig_log / dx
    assert fit2.alpha == pytest.approx(alpha_true, rel=1e-12)
    assert fit2.alpha_err == pytest.approx(expected_err, rel=1e-12)
    assert fit2.dof == 0 and fit2.weighted


def test_intersect_power_law_branches_exact_and_jacobian() -> None:
    nu_b_true = 3.5e13
    f_b_true = 42.0
    a1, a2 = 0.35, -0.85

    nu_r = np.array([1.4e9, 4.8e9, 8.6e9, 15.0e9])
    fl_r = f_b_true * (nu_r / nu_b_true) ** a1
    nu_ir = np.array([8.0e13, 1.36e14, 1.81e14, 2.40e14])
    fl_ir = f_b_true * (nu_ir / nu_b_true) ** a2

    f1 = bps.fit_log_power_law(nu_r, fl_r, log10_flux_err_dex=np.full_like(nu_r, 0.03))
    f2 = bps.fit_log_power_law(nu_ir, fl_ir, log10_flux_err_dex=np.full_like(nu_ir, 0.04))
    inter = bps.intersect_power_law_branches(f1, f2, n_sigma=1.0)

    assert inter.nu_break_hz == pytest.approx(nu_b_true, rel=1e-12)
    assert inter.flux_break_mjy == pytest.approx(f_b_true, rel=1e-12)
    assert inter.log10_nu_min_env < inter.log10_nu_break_hz < inter.log10_nu_max_env
    assert inter.log10_flux_min_env < inter.log10_flux_break_mjy < inter.log10_flux_max_env

    # Independent Monte Carlo verification of analytical Gaussian covariance propagation
    rng = np.random.default_rng(42)
    n_mc = 40000
    p1 = rng.multivariate_normal([f1.log10_norm, f1.alpha], f1.cov_log10, size=n_mc)
    p2 = rng.multivariate_normal([f2.log10_norm, f2.alpha], f2.cov_log10, size=n_mc)
    x1, x2 = math.log10(f1.nu_ref_hz), math.log10(f2.nu_ref_hz)
    xb_mc = ((p2[:, 0] - p2[:, 1] * x2) - (p1[:, 0] - p1[:, 1] * x1)) / (p1[:, 1] - p2[:, 1])
    yb_mc = p1[:, 0] + p1[:, 1] * (xb_mc - x1)
    assert np.std(xb_mc) == pytest.approx(inter.log10_nu_err_gauss, rel=0.03)
    assert np.std(yb_mc) == pytest.approx(inter.log10_flux_err_gauss, rel=0.03)


def test_smooth_broken_power_law_limits_and_recovery() -> None:
    nu_b, f_b, a1, a2 = 1.8e14, 180.0, 0.05, -0.89
    nu = np.sort(np.append(np.geomspace(1.0e9, 1.0e15, 31), nu_b))

    f_sharp = bps.broken_power_law_flux(nu, nu_b, f_b, a1, a2, smoothness=None)
    # Include exact nu = nu_b where worst-case deviation is 1 - 2^(-1/s) ~ 1.385e-3 at s=500
    f_smooth_hi = bps.broken_power_law_flux(nu, nu_b, f_b, a1, a2, smoothness=500.0)
    expected_max_rel = 1.0 - 2.0 ** (-1.0 / 500.0)
    assert np.max(np.abs(f_smooth_hi - f_sharp) / f_sharp) == pytest.approx(
        expected_max_rel, rel=1e-6
    )

    # Extreme smoothness s = 1e308 and extreme dynamic range without overflow/underflow
    f_extreme_s = bps.broken_power_law_flux(nu, nu_b, f_b, a1, a2, smoothness=1.0e308)
    assert np.allclose(f_extreme_s, f_sharp, rtol=1e-14)
    f_tiny = bps.broken_power_law_flux([1.0e-200, 1.0e200], 1.0e200, 1.0, 0.1, -0.5)
    assert np.all(np.isfinite(f_tiny)) and f_tiny[1] == pytest.approx(1.0, rel=1e-14)

    # At nu = nu_b, asymptotic normalization gives 2^(-1/s) * f_b
    f_at_b = bps.broken_power_law_flux([nu_b], nu_b, f_b, a1, a2, smoothness=2.0)[0]
    assert f_at_b == pytest.approx(f_b * (2.0 ** (-0.5)), rel=1e-14)

    # Non-linear fitter recovers exact parameters for both sharp and smooth spectra
    for s in (None, 2.0):
        y = bps.broken_power_law_flux(nu, nu_b, f_b, a1, a2, smoothness=s)
        res = bps.fit_smooth_broken_power_law(nu, y, smoothness=s)
        assert res.success
        assert res.nu_break_hz == pytest.approx(nu_b, rel=1e-5)
        assert res.flux_break_mjy == pytest.approx(f_b, rel=1e-5)
        assert res.alpha_thick == pytest.approx(a1, abs=1e-5)
        assert res.alpha_thin == pytest.approx(a2, abs=1e-5)


def test_exponential_decay_subtraction_exact() -> None:
    # Exact exponential flux decay with tau = 20 days -> k = 2.5 / (20 * ln 10) mag/day
    tau_true = 20.0
    k_true = 2.5 / (tau_true * math.log(10.0))
    t_soft = np.linspace(52445.0, 52475.0, 16)
    m_soft = 14.0 + k_true * (t_soft - 52445.0)
    t_tgt = 52490.0
    m_disc_tgt = 14.0 + k_true * (t_tgt - 52445.0)
    # Suppose true disc fraction is 0.25 -> m_obs = m_disc + 2.5 log10(0.25)
    m_tgt = m_disc_tgt + 2.5 * math.log10(0.25)

    sub = bps.subtract_exponential_decay_component(t_soft, m_soft, t_tgt, m_tgt)
    assert sub.tau_days == pytest.approx(tau_true, rel=1e-12)
    assert sub.mag_extrap == pytest.approx(m_disc_tgt, rel=1e-12)
    assert sub.disc_fraction == pytest.approx(0.25, rel=1e-12)
    assert sub.excess_fraction == pytest.approx(0.75, rel=1e-12)


def test_synchrotron_extrapolation_and_cooling_break_inversion() -> None:
    nu_b = 1.0e14
    l_nu_b = 1.0e21

    # 1. Exact agreement with scipy.integrate.quad across alpha including singular alpha = -1.0!
    for alpha in (-0.6, -0.8, -1.0, -1.35):
        l_exact = bps.extrapolate_synchrotron_band_luminosity(
            nu_b, l_nu_b, alpha, e_min_kev=2.0, e_max_kev=10.0
        )
        nu1, nu2 = 2.0 * bps.KEV_TO_HZ, 10.0 * bps.KEV_TO_HZ
        l_quad, _ = integrate.quad(lambda v: l_nu_b * (v / nu_b) ** alpha, nu1, nu2, epsrel=1e-12)
        assert l_exact == pytest.approx(l_quad, rel=1e-11)

    # 2. Exact midpoint-box vs exact-integral ratio at alpha = -0.8 on 2-10 keV
    l_int = bps.extrapolate_synchrotron_band_luminosity(nu_b, l_nu_b, -0.8, 2.0, 10.0)
    l_box5 = bps.extrapolate_synchrotron_band_luminosity(
        nu_b, l_nu_b, -0.8, 2.0, 10.0, method="midpoint_box", bolometric_factor=5.0
    )
    expected_ratio = 5.0 * (math.sqrt(20.0) ** (-0.8) * 8.0) / ((10.0**0.2 - 2.0**0.2) / 0.2)
    assert (l_box5 / l_int) == pytest.approx(expected_ratio, rel=1e-12)

    # 3. Monotonic cooling-break inversion round-trips exactly (both below and inside 2-10 keV)
    for nu_c_true in (5.0e15, 1.0e17, 5.0 * bps.KEV_TO_HZ):
        l_target = bps.extrapolate_synchrotron_band_luminosity(
            nu_b, l_nu_b, -0.8, 2.0, 10.0, nu_cool_hz=nu_c_true, delta_alpha_cool=-0.5
        )
        nu_c_rec = bps.infer_cooling_break_frequency(
            nu_b, l_nu_b, l_target, -0.8, 2.0, 10.0, delta_alpha_cool=-0.5
        )
        assert nu_c_rec == pytest.approx(nu_c_true, rel=1e-10)

    # 4. Exact boundary endpoints and out-of-range statuses
    assert math.isinf(bps.infer_cooling_break_frequency(nu_b, l_nu_b, 10.0 * l_int, -0.8))
    assert math.isinf(bps.infer_cooling_break_frequency(nu_b, l_nu_b, l_int, -0.8))
    l_floor = bps.extrapolate_synchrotron_band_luminosity(
        nu_b, l_nu_b, -0.8, 2.0, 10.0, nu_cool_hz=nu_b, delta_alpha_cool=-0.5
    )
    assert bps.infer_cooling_break_frequency(nu_b, l_nu_b, l_floor, -0.8) == pytest.approx(
        nu_b, rel=1e-12
    )
    assert math.isnan(bps.infer_cooling_break_frequency(nu_b, l_nu_b, 0.1 * l_floor, -0.8))


def test_edge_cases_two_point_nan_and_narrow_dynamic_range() -> None:
    # Unweighted 2-point fit has dof=0 -> undefined covariance -> NaN intersection envelope
    f_thick = bps.fit_log_power_law([1.0e9, 1.0e10], [10.0, 10.0 * 10.0**0.2])
    f_thin = bps.fit_log_power_law([1.0e14, 1.0e15], [5.0, 5.0 * 10.0 ** (-0.8)])
    assert math.isnan(f_thick.alpha_err) and math.isnan(f_thin.alpha_err)
    inter = bps.intersect_power_law_branches(f_thick, f_thin)
    assert math.isnan(inter.log10_nu_err_gauss)
    assert math.isnan(inter.log10_nu_min_env) and math.isnan(inter.log10_nu_max_env)
    assert math.isnan(inter.log10_flux_min_env) and math.isnan(inter.log10_flux_max_env)

    # Narrow dynamic range around large x (no catastrophic cancellation)
    log_nu = 14.0 + np.array([0.0, 1.0, 2.0]) * 1.0e-6
    nu = 10.0**log_nu
    fl = 10.0 ** (2.5 + 0.75 * (log_nu - 14.0))
    fit = bps.fit_log_power_law(nu, fl, nu_ref_hz=1.0e10)
    assert fit.alpha == pytest.approx(0.75, rel=1e-9)
    assert fit.log10_norm == pytest.approx(2.5 - 0.75 * 4.0, rel=1e-9)


def test_broken_powerlaw_sed_validation() -> None:
    with pytest.raises(ValueError):
        bps.fit_log_power_law([1e9], [1.0])
    with pytest.raises(ValueError):
        bps.fit_log_power_law([1e9, 1e9], [1.0, 2.0])
    with pytest.raises(ValueError):
        bps.broken_power_law_flux([1e9, 1e14], 1e13, 1.0, -0.8, 0.2)
    with pytest.raises(ValueError):
        bps.fit_smooth_broken_power_law(
            [1e9, 1e10, 1e13, 1e14, 1e15],
            [1.0, 2.0, 10.0, 5.0, 1.0],
            log10_flux_err_dex=[0.1, 0.1],
        )
    with pytest.raises(ValueError):
        bps.extrapolate_synchrotron_band_luminosity(1e14, 1e20, -0.8, 10.0, 2.0)
    with pytest.raises(ValueError):
        bps.extrapolate_synchrotron_band_luminosity(1e18, 1e20, -0.8, 2.0, 10.0)
    with pytest.raises(ValueError):
        bps.extrapolate_synchrotron_band_luminosity(1e14, 1e20, -0.8, method="unknown")
    with pytest.raises(ValueError):
        bps.infer_cooling_break_frequency(1e14, 1e20, 1e35, -0.8, delta_alpha_cool=0.5)
