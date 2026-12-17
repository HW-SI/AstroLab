"""Unit tests for `astrolab.snr_interior`."""

from __future__ import annotations

import math

import astropy.constants as const
import numpy as np
import pytest
from scipy import integrate

from astrolab import snr_interior as snri

M_SUN = float(const.M_sun.cgs.value)
PC = float(const.pc.cgs.value)
YR = snri.YR_TO_S


def test_sedov_taylor_jump_conditions_and_global_conservation() -> None:
    g = 5.0 / 3.0
    xi0_5 = snri.sedov_taylor_energy_constant(g)
    assert abs(xi0_5 - 2.025967) < 5e-4

    # Exact Rankine-Hugoniot jump conditions at xi = 1
    rho1, u1, p1 = snri.sedov_taylor_profile(1.0, gamma_ad=g)
    assert np.isclose(float(rho1), (g + 1.0) / (g - 1.0), rtol=1e-12)
    assert np.isclose(float(u1), 2.0 / (g + 1.0), rtol=1e-12)
    assert np.isclose(float(p1), 2.0 / (g + 1.0), rtol=1e-12)

    # Exact global mass conservation int_0^1 3 xi^2 (rho/rho0) dxi == 1
    xi = np.linspace(0.0, 1.0, 4001)
    rho_arr, u_arr, p_arr = snri.sedov_taylor_profile(xi, gamma_ad=g)
    mass_int = float(np.trapezoid(3.0 * xi * xi * rho_arr, xi))
    assert abs(mass_int - 1.0) < 2e-5
    # Central pressure ratio P(0) / P(1) == 0.306195 for gamma = 5/3
    assert abs(float(p_arr[0] / p_arr[-1]) - 0.306195) < 5e-4
    # Origin velocity vanishes linearly
    assert float(u_arr[0]) == 0.0 and float(rho_arr[0]) == 0.0


def test_homologous_core_envelope_exact_mass_and_energy() -> None:
    e_sn = 1.0e51
    m_ej = 8.0 * M_SUN
    t_s = 100.0 * YR
    for n in (7.0, 9.0, 12.0):
        v_t = snri.ejecta_transition_velocity(e_sn, m_ej, outer_index=n)
        r_t = v_t * t_s
        # Integrate in dimensionless x = r / r_t over [0, 1] and [1, inf)
        m_tot, _ = integrate.quad(
            lambda x: 4.0
            * math.pi
            * (r_t**3)
            * (x * x)
            * float(snri.ejecta_core_envelope_density(x * r_t, t_s, e_sn, m_ej, outer_index=n)),
            0.0,
            1.0,
            epsrel=1e-12,
        )
        m_out, _ = integrate.quad(
            lambda x: 4.0
            * math.pi
            * (r_t**3)
            * (x * x)
            * float(snri.ejecta_core_envelope_density(x * r_t, t_s, e_sn, m_ej, outer_index=n)),
            1.0,
            np.inf,
            epsrel=1e-12,
        )
        assert abs((m_tot + m_out) - m_ej) / m_ej < 1e-12

        e_in, _ = integrate.quad(
            lambda x: 2.0
            * math.pi
            * (r_t**5)
            / (t_s**2)
            * (x**4)
            * float(snri.ejecta_core_envelope_density(x * r_t, t_s, e_sn, m_ej, outer_index=n)),
            0.0,
            1.0,
            epsrel=1e-12,
        )
        e_out, _ = integrate.quad(
            lambda x: 2.0
            * math.pi
            * (r_t**5)
            / (t_s**2)
            * (x**4)
            * float(snri.ejecta_core_envelope_density(x * r_t, t_s, e_sn, m_ej, outer_index=n)),
            1.0,
            np.inf,
            epsrel=1e-12,
        )
        assert abs((e_in + e_out) - e_sn) / e_sn < 1e-12

        # Enclosed mass matches quadrature at r = 0.5 r_t and r = 2.0 r_t
        m_half = float(
            snri.ejecta_core_envelope_enclosed_mass(0.5 * r_t, t_s, e_sn, m_ej, outer_index=n)
        )
        assert np.isclose(m_half, (0.5**3) * ((n - 3.0) / n) * m_ej, rtol=1e-12)


def test_tm99_continuity_and_ambient_state() -> None:
    e_sn = 1.0e51
    m_ej = 8.0 * M_SUN
    rho_ism = 0.1 * snri.M_P_G
    r_ch, t_ch = snri.tm99_scales(e_sn, m_ej, rho_ism)
    assert abs(r_ch / PC - 14.793) < 0.02
    assert abs(t_ch / YR - 5769.1) < 2.0

    # Forward shock continuity at t_ST = 0.52 t_ch
    t_st = 0.52 * t_ch
    r_l, v_l, _, _ = snri.tm99_shock_state(t_st * (1.0 - 1e-9), e_sn, m_ej, rho_ism)
    r_r, v_r, _, _ = snri.tm99_shock_state(t_st * (1.0 + 1e-9), e_sn, m_ej, rho_ism)
    assert abs(r_r - r_l) / r_l < 1e-8
    assert abs(v_r - v_l) / v_l < 0.01

    # Reverse shock near-continuity at t_core = 0.25 t_ch
    t_core = 0.25 * t_ch
    _, _, rs_l, _ = snri.tm99_shock_state(t_core * (1.0 - 1e-9), e_sn, m_ej, rho_ism)
    _, _, rs_r, _ = snri.tm99_shock_state(t_core * (1.0 + 1e-9), e_sn, m_ej, rho_ism)
    assert abs(rs_r - rs_l) / rs_l < 5e-3

    # Sedov-Taylor shocked pressure at t = 4500 yr matches ~1.17e-9 dyn cm^-2
    st = snri.snr_ambient_state(
        10.175 * PC, 4500.0 * YR, e_sn, m_ej, rho_ism, shocked_override=True
    )
    assert abs(float(st["p_dyn_cm2"]) - 1.173e-9) / 1.173e-9 < 0.02

    # Outside forward shock (r > R_snr) returns unshocked cold ISM (never clamped to xi=1)
    st_out = snri.snr_ambient_state(1.0e22, 5000.0 * YR, e_sn, m_ej, rho_ism)
    assert st_out["shocked"] is False
    assert float(st_out["rho_g_cm3"]) == pytest.approx(rho_ism, rel=1e-14)
    assert float(st_out["v_cm_s"]) == 0.0 and float(st_out["p_dyn_cm2"]) == 0.0

    # Once reverse shock reaches SNR center (late time), both r_rs and v_rs_rel vanish cleanly
    _, _, r_rs_late, v_rs_late = snri.tm99_shock_state(40000.0 * YR, e_sn, m_ej, rho_ism)
    assert r_rs_late == 0.0 and v_rs_late == 0.0


def test_snr_interior_validation() -> None:
    with pytest.raises(ValueError):
        snri.sedov_taylor_profile(-0.1)
    with pytest.raises(ValueError):
        snri.sedov_taylor_profile(1.1)
    with pytest.raises(ValueError):
        snri.ejecta_transition_velocity(1e51, M_SUN, outer_index=5.0)
    with pytest.raises(ValueError):
        snri.tm99_scales(-1.0, M_SUN, 1e-24)
