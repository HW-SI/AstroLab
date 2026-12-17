"""Unit tests for astrolab.spherical_blast_wave."""

from __future__ import annotations

import math

import astropy.constants as const
import numpy as np
import pytest

from astrolab import spherical_blast_wave as sbw

PC_TO_CM = float(const.pc.cgs.value)
YR_TO_S = 365.25 * 86400.0
M_SUN_G = float(const.M_sun.cgs.value)
M_P_G = float(const.m_p.cgs.value)


def test_truelove_mckee_scales_derivative_and_asymptotes() -> None:
    rho0 = 1.27 * M_P_G
    r0, tc = sbw.truelove_mckee_scales(1.0e51, 1.0 * M_SUN_G, rho0)
    assert np.isclose(r0 / PC_TO_CM, 1.9666, rtol=5e-4, atol=0.0)
    assert np.isclose(tc / YR_TO_S, 241.41, rtol=5e-4, atol=0.0)

    # Exact derivative dR/dt == v_sh across 10 decades in time
    t = np.geomspace(1.0e-5 * tc, 1.0e5 * tc, 400)
    r, v = sbw.truelove_mckee_transition(t, r_char_cm=r0, t_char_s=tc)
    eps = 1e-6 * t
    r_p, _ = sbw.truelove_mckee_transition(t + eps, r_char_cm=r0, t_char_s=tc)
    r_m, _ = sbw.truelove_mckee_transition(t - eps, r_char_cm=r0, t_char_s=tc)
    v_num = (r_p - r_m) / (2.0 * eps)
    assert np.allclose(v, v_num, rtol=1e-8, atol=0.0)

    # Early (4/7) and late (2/5) power-law exponents
    slope_early = math.log(r[5] / r[0]) / math.log(t[5] / t[0])
    slope_late = math.log(r[-1] / r[-6]) / math.log(t[-1] / t[-6])
    assert np.isclose(slope_early, 4.0 / 7.0, rtol=1e-4, atol=0.0)
    assert np.isclose(slope_late, 2.0 / 5.0, rtol=1e-4, atol=0.0)

    # Blondin+1998 radiative cooling time at n0=1, v=1e8 cm/s is 10^3 kyr = 1 Myr
    t_c1 = float(sbw.radiative_cooling_time(1.0e8, 1.0))
    assert np.isclose(t_c1 / (1.0e3 * YR_TO_S), 1000.0, rtol=1e-12, atol=0.0)


def test_thin_shell_self_similar_uniform_and_wind_limits() -> None:
    e_sn = 1.0e51
    gam = 5.0 / 3.0
    d_exp = 6.0 * (gam - 1.0) / (gam + 1.0)  # = 1.5

    # 1. Uniform medium (M_ej = 0): exact v(R) = ((gam+1)/2) * sqrt(2 d E / ((d+3) M(R)))
    rho_u = 1.0e-24
    r_grid = np.geomspace(0.1 * PC_TO_CM, 20.0 * PC_TO_CM, 250)
    m_u = sbw.swept_mass(r_grid, lambda r: np.full_like(r, rho_u), m_ej_g=0.0)
    m_u_exact = (4.0 * math.pi / 3.0) * rho_u * (r_grid**3)
    assert np.allclose(m_u, m_u_exact, rtol=1e-12, atol=0.0)

    v_u = sbw.thin_shell_velocity(r_grid, m_u, e_sn_erg=e_sn, gamma_ad=gam)
    v_u_exact = 0.5 * (gam + 1.0) * np.sqrt((2.0 * d_exp * e_sn) / ((d_exp + 3.0) * m_u_exact))
    # Away from inner cap (r >> r_grid[0]), match exact Sedov-Taylor thin-shell formula
    assert np.allclose(v_u[120:], v_u_exact[120:], rtol=1e-4, atol=0.0)
    t_u = sbw.shock_age(r_grid, v_u)
    slope_u = math.log(r_grid[-1] / r_grid[-30]) / math.log(t_u[-1] / t_u[-30])
    assert np.isclose(slope_u, 2.0 / 5.0, rtol=2e-3, atol=0.0)

    # 2. Stellar wind rho = A / r^2 (M_ej = 0): M(R) = 4 pi A R, R ~ t^(2/3)
    a_wind = 1.0e14
    m_w = sbw.swept_mass(r_grid, lambda r: a_wind / (r * r), m_ej_g=0.0)
    m_w_exact = 4.0 * math.pi * a_wind * r_grid
    assert np.allclose(m_w, m_w_exact, rtol=1e-12, atol=0.0)

    v_w = sbw.thin_shell_velocity(r_grid, m_w, e_sn_erg=e_sn, gamma_ad=gam)
    v_w_exact = 0.5 * (gam + 1.0) * np.sqrt((2.0 * d_exp * e_sn) / ((d_exp + 1.0) * m_w_exact))
    assert np.allclose(v_w[120:], v_w_exact[120:], rtol=2e-3, atol=0.0)
    t_w = sbw.shock_age(r_grid, v_w)
    slope_w = math.log(r_grid[-1] / r_grid[-30]) / math.log(t_w[-1] / t_w[-30])
    assert np.isclose(slope_w, 2.0 / 3.0, rtol=2e-3, atol=0.0)


def test_piecewise_csm_swept_mass_exact_breakpoints() -> None:
    mdot = 1.0e-5 * M_SUN_G / YR_TO_S
    u_w = 1.0e6
    r1 = 2.0 * PC_TO_CM
    rb = 20.0 * PC_TO_CM
    rho_b = 1.0e-26
    rho_ism = 2.0e-24
    m_ej = 5.0 * M_SUN_G

    def rho_fn(r: np.ndarray) -> np.ndarray:
        return sbw.piecewise_csm_density(
            r,
            mdot_g_s=mdot,
            u_wind_cm_s=u_w,
            r_wind_cm=r1,
            rho_bubble_g_cm3=rho_b,
            r_bubble_cm=rb,
            rho_ism_g_cm3=rho_ism,
        )

    r_eval = np.array([0.5 * r1, r1, 10.0 * PC_TO_CM, rb, 30.0 * PC_TO_CM])
    m_num = sbw.swept_mass(r_eval, rho_fn, m_ej_g=m_ej, breakpoints_cm=(r1, rb))
    m_wind_tot = (mdot / u_w) * r1
    m_bub_tot = (4.0 * math.pi / 3.0) * rho_b * (rb**3 - r1**3)
    m_ism_part = (4.0 * math.pi / 3.0) * rho_ism * ((30.0 * PC_TO_CM) ** 3 - rb**3)
    expected = np.array(
        [
            m_ej + (mdot / u_w) * (0.5 * r1),
            m_ej + m_wind_tot,
            m_ej + m_wind_tot + (4.0 * math.pi / 3.0) * rho_b * ((10.0 * PC_TO_CM) ** 3 - r1**3),
            m_ej + m_wind_tot + m_bub_tot,
            m_ej + m_wind_tot + m_bub_tot + m_ism_part,
        ]
    )
    assert np.allclose(m_num, expected, rtol=1e-12, atol=0.0)


def test_blast_wave_validation() -> None:
    with pytest.raises(ValueError):
        sbw.truelove_mckee_transition(np.array([-1.0]), r_char_cm=1e18, t_char_s=1e10)
    with pytest.raises(ValueError):
        sbw.truelove_mckee_transition(
            np.array([1e10]), r_char_cm=1e18, t_char_s=1e10, smoothness=5.0
        )
    with pytest.raises(ValueError):
        sbw.radiative_cooling_time(-1e8, 1.0)
    with pytest.raises(ValueError):
        sbw.thin_shell_velocity(np.array([2.0, 1.0]), np.array([1.0, 2.0]), e_sn_erg=1e51)
    # Decreasing mass must raise ValueError
    with pytest.raises(ValueError):
        sbw.thin_shell_velocity(np.array([1.0, 2.0]), np.array([5.0, 4.0]), e_sn_erg=1e51)
    # Invalid breakpoints and wrong rho_fn shape must raise ValueError
    with pytest.raises(ValueError):
        sbw.swept_mass(np.array([1.0, 2.0]), lambda r: np.ones_like(r), breakpoints_cm=(-1.0,))
    with pytest.raises(ValueError):
        sbw.swept_mass(np.array([1.0, 2.0]), lambda r: np.ones((r.size, 1)))
    # Extreme finite time/tc ratio must not overflow or return NaN
    r_ext, v_ext = sbw.truelove_mckee_transition(
        np.array([1e-100, 1e100]), r_char_cm=1e18, t_char_s=1e10
    )
    assert np.all(np.isfinite(r_ext)) and np.all(np.isfinite(v_ext)) and np.all(v_ext > 0.0)
