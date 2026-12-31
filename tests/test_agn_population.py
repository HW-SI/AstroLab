"""Unit tests for astrolab.agn_population."""

from __future__ import annotations

import numpy as np
import pytest

from astrolab.agn_population import (
    L_EDD_PER_MSUN_ERG_S,
    black_hole_mass_rv15_luminosity,
    bolometric_correction_duras,
    bolometric_correction_hopkins,
    bolometric_correction_hybrid,
    boxcox_log_shape,
    double_schechter_smf_wright18,
    effective_eddington_ratio_fit_wei26,
    effective_eddington_ratio_mayers18,
    effective_eddington_ratio_shen20,
    invert_stellar_mass_from_bh,
    log_stellar_mass_jacobian,
    smooth_1d_penalized_bspline,
    solve_hybrid_accretion_parameters,
    ueda14_hard_xlf,
)


def test_bolometric_corrections_and_hybrid_jump() -> None:
    """Verify exact Duras, Hopkins, hybrid discontinuity at 1e45, and NGC 1068."""
    kx_d43 = float(bolometric_correction_duras(4.0e43))
    kx_h43 = float(bolometric_correction_hopkins(4.0e43))
    assert np.isclose(kx_d43, 14.39845, rtol=2e-4)
    assert np.isclose(kx_h43, 35.42684, rtol=2e-4)

    kx_lo = float(bolometric_correction_hybrid(1.0e45))
    kx_hi = float(bolometric_correction_hybrid(1.0e45 * (1.0 + 1e-9)))
    assert np.isclose(kx_lo, 99.07870, rtol=2e-4)
    assert np.isclose(kx_hi, 104.42429, rtol=2e-4)
    assert np.isclose((kx_hi - kx_lo) / kx_lo, 0.05395, rtol=1e-2)

    # NGC 1068: L_X = 4e43, M_BH = 1e7 -> lambda_Edd = 0.457094
    lam_1068 = (kx_d43 * 4.0e43) / (L_EDD_PER_MSUN_ERG_S * 1.0e7)
    assert np.isclose(lam_1068, 0.457094, rtol=1e-4)


def test_mass_inversion_and_analytic_jacobian() -> None:
    """Analytic Jacobian must match centered finite difference to <1e-7."""
    lx = 1.0e44
    m_star_in = np.geomspace(1.0e10, 5.0e11, 8)
    m_bh = black_hole_mass_rv15_luminosity(m_star_in, lx)
    log_m_rec = invert_stellar_mass_from_bh(m_bh, lx)
    np.testing.assert_allclose(log_m_rec, np.log10(m_star_in), rtol=1e-12)

    # Verify J = |d log10 M_star / d log10 lambda_Edd|_{L_X} against finite diff
    kx = float(bolometric_correction_hybrid(lx))
    lbol = kx * lx
    u_vals = np.linspace(-2.5, -0.3, 6)
    eps = 1.0e-6
    for u in u_vals:
        mbh_c = lbol / (L_EDD_PER_MSUN_ERG_S * 10.0**u)
        mbh_p = lbol / (L_EDD_PER_MSUN_ERG_S * 10.0 ** (u + eps))
        mbh_m = lbol / (L_EDD_PER_MSUN_ERG_S * 10.0 ** (u - eps))
        m_p = float(invert_stellar_mass_from_bh(mbh_p, lx))
        m_m = float(invert_stellar_mass_from_bh(mbh_m, lx))
        if np.isfinite(m_p) and np.isfinite(m_m):
            j_fd = abs(m_p - m_m) / (2.0 * eps)
            j_ana = float(log_stellar_mass_jacobian(mbh_c, lx))
            assert np.isclose(j_ana, j_fd, rtol=1e-7)

    # Below Delta M(L_X), inverse is NaN and Jacobian is 0
    assert np.isnan(float(invert_stellar_mass_from_bh(1.0e6, 1.0e44)))
    assert float(log_stellar_mass_jacobian(1.0e6, 1.0e44)) == 0.0


def test_ueda14_xlf_and_wright18_smf() -> None:
    """Ueda+2014 matches published benchmarks; Wright+2018 is positive and unimodal."""
    # Benchmarks from Wei+2026 Fig. 3(b)
    assert np.isclose(float(ueda14_hard_xlf(42.0, 0.3)), 5.10696e-4, rtol=1e-4)
    assert np.isclose(float(ueda14_hard_xlf(44.0, 2.0)), 3.87334e-5, rtol=1e-4)
    assert np.isclose(float(ueda14_hard_xlf(44.0, 3.5)), 1.21208e-5, rtol=1e-4)

    m_grid = np.linspace(9.5, 12.0, 60)
    smf = double_schechter_smf_wright18(m_grid, 0.5)
    assert np.all(smf > 0.0)
    assert smf[-1] < smf[0]


def test_hybrid_accretion_continuity_and_normalization() -> None:
    """Solved Box-Cox extension must be continuous at v=31.5 and integrate to 1."""
    from astrolab.agn_population import _refine_hybrid_mu_vectorized

    log_a, log_lc, g1, g2 = -1.9, 33.2, 0.45, 2.0
    mu, log_amp, i_hi = solve_hybrid_accretion_parameters(log_a, log_lc, g1, g2)
    amp_hi = 10.0**log_a
    p_hi_join = amp_hi * 10.0 ** (-g1 * (31.5 - log_lc))
    p_lo_join = float(np.exp(log_amp + boxcox_log_shape(31.5, mu)))
    assert np.isclose(p_lo_join, p_hi_join, rtol=1e-12)

    v_lo = np.linspace(27.0, 31.5, 400)
    p_lo = np.exp(log_amp + boxcox_log_shape(v_lo, mu))
    total = float(np.trapezoid(p_lo, v_lo)) + i_hi
    assert np.isclose(total, 1.0, rtol=5e-4)

    # Vectorized refinement from perturbed initial mu restores exact continuity & normalization
    mu_r, lamp_r = _refine_hybrid_mu_vectorized(
        np.array([mu + 0.6]), np.array([p_hi_join]), np.array([1.0 - i_hi])
    )
    p_lo_j2 = float(np.exp(lamp_r[0] + boxcox_log_shape(31.5, float(mu_r[0]))))
    assert np.isclose(p_lo_j2, p_hi_join, rtol=1e-12)
    tot2 = (
        float(np.trapezoid(np.exp(lamp_r[0] + boxcox_log_shape(v_lo, float(mu_r[0]))), v_lo)) + i_hi
    )
    assert np.isclose(tot2, 1.0, rtol=5e-4)


def test_penalized_bspline_preserves_linear_and_smooths_noise() -> None:
    """Curvature-penalized cubic B-spline preserves affine functions and damps noise."""
    x = np.linspace(0.0, 1.0, 50)
    y_lin = 2.0 - 3.0 * x
    y_s = smooth_1d_penalized_bspline(x, y_lin, target_edf=8.0)
    np.testing.assert_allclose(y_s, y_lin, atol=1e-10)

    rng = np.random.default_rng(42)
    y_noisy = np.sin(2.0 * np.pi * x) + 0.15 * rng.normal(size=x.size)
    y_clean = smooth_1d_penalized_bspline(x, y_noisy, target_edf=8.0)
    assert np.std(y_clean - np.sin(2.0 * np.pi * x)) < 0.5 * np.std(
        y_noisy - np.sin(2.0 * np.pi * x)
    )


def test_reference_effective_lambda_relations() -> None:
    """Analytic Mayers+2018, Shen+2020, and Wei+2026 fits match NGC 1068 anchors."""
    assert np.isclose(float(effective_eddington_ratio_fit_wei26(4.0e43)), 0.138141, rtol=1e-3)
    assert np.isclose(float(effective_eddington_ratio_mayers18(4.0e43)), 0.153464, rtol=2e-3)
    assert np.isclose(float(effective_eddington_ratio_shen20(4.0e43)), 0.0340976, rtol=2e-3)

    with pytest.raises(ValueError):
        bolometric_correction_duras(-1.0)
