"""Unit tests for astrolab.intrabinary_shock."""

from __future__ import annotations

import numpy as np
import pytest

from astrolab.intrabinary_shock import (
    bogovalov_tangential_gamma,
    crw96_asymptotic_angle,
    crw96_shock_curve,
    crw96_stagnation_radius,
    equatorial_wind_factor,
    ibs_surface_mesh,
    ibs_synchrotron_skymap,
    ibs_xray_light_curve,
    komissarov_lyutikov_jump,
    observer_direction,
    post_shock_magnetic_field_g,
    roberts_shock_flux_proxy,
    synchrotron_cooling_exact_cgs,
    synchrotron_cooling_scales,
)


def test_crw96_exact_momentum_balance_and_limits() -> None:
    # Exact symmetry beta = 1 => flat midplane r0 = 0.5, theta_inf = pi/2
    assert crw96_stagnation_radius(1.0) == pytest.approx(0.5, rel=1e-14)
    assert crw96_asymptotic_angle(1.0) == pytest.approx(0.5 * np.pi, rel=1e-13)
    p1 = crw96_shock_curve(1.0, n_theta=60, method="exact")
    np.testing.assert_allclose(p1.radius_over_d * np.cos(p1.theta_rad), 0.5, rtol=1e-12)

    # Exact implicit CRW96 identity: theta cot(theta) == 1 + beta * (theta_1 cot(theta_1) - 1)
    for beta in (0.05, 0.3, 0.5, 3.0, 10.0):
        prof = crw96_shock_curve(beta, n_theta=50, method="exact")
        lhs = prof.theta_rad / np.tan(prof.theta_rad)
        rhs = 1.0 + beta * (prof.theta1_rad / np.tan(prof.theta1_rad) - 1.0)
        np.testing.assert_allclose(lhs, rhs, rtol=1e-10, atol=1e-10)
        # Apex limit r(theta->0) -> 1 / (1 + sqrt(beta))
        assert prof.radius_over_d[0] == pytest.approx(crw96_stagnation_radius(beta), rel=1e-4)

        # RS16 algebraic approximation agrees closely near the apex
        prof_a = crw96_shock_curve(beta, n_theta=50, method="rs16_approx")
        assert prof_a.radius_over_d[0] == pytest.approx(crw96_stagnation_radius(beta), rel=1e-3)

    # Opening angle monotonicity: wraps companion (theta_inf < pi/2) for beta < 1,
    # wraps pulsar (theta_inf > pi/2) for beta > 1.
    assert crw96_asymptotic_angle(0.1) < crw96_asymptotic_angle(0.5) < 0.5 * np.pi
    assert 0.5 * np.pi < crw96_asymptotic_angle(3.0) < crw96_asymptotic_angle(10.0) < np.pi


def test_equatorial_wind_normalization_and_mhd_jump() -> None:
    th = np.linspace(0.0, np.pi, 2001)
    # Exact unit-sphere mean: 0.5 * int_0^pi W(theta) sin(theta) dtheta == 1
    for pwr in (0, 2, 4):
        mean_val = 0.5 * float(np.trapezoid(equatorial_wind_factor(th, power=pwr) * np.sin(th), th))
        assert mean_val == pytest.approx(1.0, rel=1e-6)
    # RS16 L155 factor-of-2 prefactor check
    assert float(
        equatorial_wind_factor(0.5 * np.pi, power=2, rs16_prefactor=True)
    ) == pytest.approx(3.0)

    # Komissarov & Lyutikov (2011) limits: sigma=0 => chi=1/3; sigma=1 => (3+sqrt(33))/12
    j0 = komissarov_lyutikov_jump(np.array([0.2, 0.5 * np.pi]), sigma=0.0)
    assert j0.chi == pytest.approx(1.0 / 3.0, rel=1e-14)
    assert float(j0.delta2_rad[1]) == pytest.approx(0.5 * np.pi, rel=1e-12)
    assert float(j0.gamma2[1]) == pytest.approx(1.0 / np.sqrt(1.0 - 1.0 / 9.0), rel=1e-13)

    j1 = komissarov_lyutikov_jump(0.5, sigma=1.0)
    assert j1.chi == pytest.approx((3.0 + np.sqrt(33.0)) / 12.0, rel=1e-14)
    assert float(j1.delta2_rad) < 0.5

    g_par = bogovalov_tangential_gamma(np.array([0.0, 1.0, 2.0]))
    np.testing.assert_allclose(g_par, np.array([1.2, 2.4, 3.6]), rtol=1e-14)


def test_ibs_mesh_beta_phase_flip_and_sweepback_asymmetry() -> None:
    phases = np.linspace(0.0, 1.0, 91, endpoint=False)

    # Fast wind (v_rel = inf): symmetric light curves!
    # Low beta (0.1): shock wraps companion -> peaks bracket phase 0 (min near phase 0.5)
    m_lo = ibs_surface_mesh(0.1, np.inf, n_theta=28, n_phi=36, r_companion_over_a=0.18)
    lc_lo = ibs_xray_light_curve(m_lo, phases, np.deg2rad(80.0))
    # Flux near phase 0/0.15/0.85 exceeds flux near phase 0.5
    idx_05 = int(np.argmin(np.abs(phases - 0.5)))
    assert float(np.max(lc_lo)) > 2.0 * float(lc_lo[idx_05])
    # Symmetry under phi -> 1 - phi when v_rel = inf
    lc_lo_rev = ibs_xray_light_curve(m_lo, (1.0 - phases) % 1.0, np.deg2rad(80.0))
    np.testing.assert_allclose(lc_lo, lc_lo_rev, rtol=1e-2)

    # High beta (10.0): shock wraps pulsar -> peaks bracket phase 0.5 (min near phase 0)
    m_hi = ibs_surface_mesh(10.0, np.inf, n_theta=28, n_phi=36, r_companion_over_a=0.18)
    lc_hi = ibs_xray_light_curve(m_hi, phases, np.deg2rad(80.0))
    peak_ph_hi = float(phases[int(np.argmax(lc_hi))])
    assert 0.20 < peak_ph_hi < 0.80
    assert float(np.max(lc_hi)) > 2.0 * float(lc_hi[0])

    # Swept-back J2215-like wind (beta=0.5, v_rel=0.28):
    # - strong asymmetry in first half-orbit
    # - facets past the tangent point are strictly masked with zero incident flux!
    # - Bogovalov Gamma_parallel anchored at actual swept apex == 1.2
    m_sw = ibs_surface_mesh(
        0.5, 0.28, n_theta=32, n_phi=40, r_companion_over_a=0.22, r_nose_over_a=0.29
    )
    assert m_sw.d_over_a == pytest.approx(1.0 - 0.7 * 0.29, rel=1e-13)
    assert int(np.sum(m_sw.past_tangent_masked)) > 0
    assert np.all(m_sw.wind_flux_incident[m_sw.backside_masked] == 0.0)
    assert float(np.mean(m_sw.gamma_parallel[0])) == pytest.approx(1.2, rel=1e-3)
    lc_sw = ibs_xray_light_curve(m_sw, phases, np.deg2rad(85.0))
    peak_ph_sw = float(phases[int(np.argmax(lc_sw))])
    assert 0.10 < peak_ph_sw < 0.45

    # Right-handed co-rotating observer vector across all 4 orbital quadrants:
    k_quads = observer_direction(np.array([0.0, 0.25, 0.5, 0.75]), np.deg2rad(90.0))
    np.testing.assert_allclose(
        k_quads,
        np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        atol=1e-14,
    )

    # Skymap shape & positivity
    smap = ibs_synchrotron_skymap(m_lo, phases[:10], np.deg2rad(np.array([50.0, 70.0, 90.0])))
    assert smap.shape == (3, 10)
    assert np.all(np.isfinite(smap)) and np.all(smap >= 0.0)


def test_magnetic_field_cooling_roberts_proxy_and_validation() -> None:
    b_ibs = float(post_shock_magnetic_field_g(1.0e8, 3.0e-3, 1.0e11))
    assert b_ibs == pytest.approx(19.5225, rel=1e-3)
    # First-principles CGS synchrotron cooling at 1 keV, B=19.5225 G:
    # gamma ~ 5.43e4, t_syn ~ 37.38 s (isotropic) / 24.92 s (perpendicular)
    gam_ex, tau_iso = synchrotron_cooling_exact_cgs(1.0, b_ibs, pitch_angle_mode="isotropic")
    _, tau_perp = synchrotron_cooling_exact_cgs(1.0, b_ibs, pitch_angle_mode="perpendicular")
    assert float(gam_ex) == pytest.approx(5.431e4, rel=1e-2)
    assert float(tau_iso) == pytest.approx(37.38, rel=1e-2)
    assert float(tau_perp / tau_iso) == pytest.approx(2.0 / 3.0, rel=1e-13)
    # Printed Romani & Sanchez prescription retained for side-by-side comparison
    gam, tau = synchrotron_cooling_scales(1.0, 20.0)
    assert float(gam) == pytest.approx(5.0e4 / np.sqrt(20.0), rel=1e-12)
    assert float(tau) == pytest.approx(30.0 * 20.0 ** (-1.5), rel=1e-12)
    prox = float(roberts_shock_flux_proxy(7.4e34, 3.0, 0.25))
    assert prox > 0.0

    with pytest.raises(ValueError):
        crw96_stagnation_radius(0.0)
    with pytest.raises(ValueError):
        komissarov_lyutikov_jump(0.5, sigma=-0.1)
    with pytest.raises(ValueError):
        ibs_surface_mesh(-1.0, 1.0)
    with pytest.raises(ValueError):
        ibs_surface_mesh(0.5, 1.0, max_r_over_a=np.nan)
    with pytest.raises(ValueError):
        post_shock_magnetic_field_g(np.nan, 3.0e-3, 1.0e11)
    with pytest.raises(ValueError):
        synchrotron_cooling_exact_cgs(np.nan, 20.0)
    with pytest.raises(ValueError):
        roberts_shock_flux_proxy(7.4e34, np.nan, 0.25)
    with pytest.raises(ValueError):
        ibs_surface_mesh(0.5, 1.0, n_phi=2)
    m_small = ibs_surface_mesh(0.5, 3.0, n_theta=20, n_phi=24, r_companion_over_a=1.0e-6)
    with pytest.raises(ValueError):
        ibs_xray_light_curve(
            m_small,
            np.linspace(0.0, 1.0, 16, endpoint=False),
            0.5 * np.pi,
            beaming_model="doppler",
            spectral_index_alpha=np.nan,
        )
    # Zero-companion-radius limit: true same-phase eclipse depth must vanish
    f_ecl = float(
        ibs_xray_light_curve(m_small, np.array([0.0]), 0.5 * np.pi, include_eclipse=True)[0]
    )
    f_no = float(
        ibs_xray_light_curve(m_small, np.array([0.0]), 0.5 * np.pi, include_eclipse=False)[0]
    )
    assert abs(1.0 - f_ecl / f_no) < 1.0e-4

    # Strong kinematic winding: monotonic first-tangent truncation forbids tail re-illumination
    m_kin = ibs_surface_mesh(
        0.5,
        0.28,
        n_theta=44,
        n_phi=60,
        r_companion_over_a=0.23,
        r_nose_over_a=0.28,
        sweep_angle_mode="kinematic_radians",
    )
    after_tan = np.logical_or.accumulate(m_kin.past_tangent_masked, axis=0)
    reentered = after_tan & (~m_kin.backside_masked)
    assert int(np.sum(reentered)) == 0
    assert float(np.sum(m_kin.wind_flux_incident[after_tan])) == 0.0
