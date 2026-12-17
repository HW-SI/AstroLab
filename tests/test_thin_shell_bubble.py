"""Unit tests for `astrolab.thin_shell_bubble`."""

from __future__ import annotations

import math

import astropy.constants as const
import numpy as np
import pytest
from scipy import integrate

from astrolab import snr_interior as snri
from astrolab import thin_shell_bubble as tsb

M_SUN = float(const.M_sun.cgs.value)
YR = snri.YR_TO_S


def test_pulsar_spindown_and_initial_adiabatic_energy_exact_ode() -> None:
    edot0 = 1.0e40
    tau = 500.0 * YR
    for p in (2.5, 3.0, 3.5):
        # Exact energy integral matches scipy.integrate.quad
        e_an = tsb.pulsar_spindown_energy_integral(10.0 * YR, 2000.0 * YR, edot0, tau, p)
        e_num, _ = integrate.quad(
            lambda t: float(tsb.pulsar_spindown_luminosity(t, edot0, tau, p)),
            10.0 * YR,
            2000.0 * YR,
            epsrel=1e-12,
        )
        assert np.isclose(e_an, e_num, rtol=1e-11)

        # Initial adiabatic energy satisfies dE/dt = Edot(t) - E/t to machine precision
        for t_probe in (1.0e-7 * tau, 0.2 * tau, 5.0 * tau):
            e_t = tsb.initial_adiabatic_bubble_energy(t_probe, edot0, tau, p)
            h = 1e-6 * t_probe
            de_dt = (
                tsb.initial_adiabatic_bubble_energy(t_probe + h, edot0, tau, p)
                - tsb.initial_adiabatic_bubble_energy(t_probe - h, edot0, tau, p)
            ) / (2.0 * h)
            rhs = float(tsb.pulsar_spindown_luminosity(t_probe, edot0, tau, p)) - e_t / t_probe
            assert np.isclose(de_dt, rhs, rtol=1e-7)


def test_magnetic_pressure_closures_and_chevalier_early_expansion() -> None:
    e_b = 1.0e48
    r = 3.0e18
    p_iso = float(tsb.bubble_magnetic_pressure(e_b, r, closure="isotropic"))
    p_full = float(tsb.bubble_magnetic_pressure(e_b, r, closure="full_magnetic"))
    b = float(tsb.bubble_magnetic_field(e_b, r))
    assert np.isclose(p_full, b * b / (8.0 * math.pi), rtol=1e-12)
    assert np.isclose(p_iso, b * b / (24.0 * math.pi), rtol=1e-12)
    assert np.isclose(p_full / p_iso, 3.0, rtol=1e-12)

    # Uncooled constant-power thin shell in uniform core reproduces R ~ t^(6/5)
    e_sn = 1.0e51
    m_ej = 8.0 * M_SUN
    edot0 = 1.0e40
    t0 = 1.0 * YR
    r0, v0 = tsb.chevalier_early_pwn_radius(t0, e_sn, m_ej, edot0)
    r_cur, v_cur = float(r0), float(v0)
    m_cur = float(snri.ejecta_core_envelope_enclosed_mass(r_cur, t0, e_sn, m_ej))
    e_cur = (
        0.5 * edot0 * t0
    )  # adiabatic early energy dE/dt = Edot0 - (6/5) E/t => E = (5/11) Edot0 t
    e_cur = (5.0 / 11.0) * edot0 * t0

    t_grid = np.geomspace(t0, 200.0 * YR, 1200)
    r_hist = np.empty_like(t_grid)
    r_hist[0] = r_cur
    for i in range(1, t_grid.size):
        dt = float(t_grid[i] - t_grid[i - 1])
        t_mid = 0.5 * float(t_grid[i] + t_grid[i - 1])
        rho_ext = float(snri.ejecta_core_envelope_density(r_cur, t_mid, e_sn, m_ej))
        v_ext = r_cur / t_mid
        vol = (4.0 * math.pi / 3.0) * (r_cur**3)
        p_in = e_cur / (3.0 * vol)
        r_new, v_new, m_new, _, _ = tsb.thin_shell_step(
            r_cur, v_cur, m_cur, p_in, rho_ext, v_ext, 0.0, dt, mass_flux_mode="relative"
        )
        e_cur = e_cur * (r_cur / r_new) + edot0 * dt
        r_cur, v_cur, m_cur = r_new, v_new, m_new
        r_hist[i] = r_cur

    slope = math.log(r_hist[-1] / r_hist[400]) / math.log(t_grid[-1] / t_grid[400])
    r_ch_end, _ = tsb.chevalier_early_pwn_radius(float(t_grid[-1]), e_sn, m_ej, edot0)
    assert abs(slope - 1.2) < 0.01
    assert abs(r_hist[-1] - float(r_ch_end)) / float(r_ch_end) < 0.03


def test_rayleigh_taylor_dispersion_and_penetration() -> None:
    a = 1.0e-2
    rho_h = 1.0e-23
    rho_l = 1.0e-27
    b = 50.0e-6
    k_crit = float(tsb.rt_critical_wavenumber(a, rho_h, rho_l, b))
    # Growth rate vanishes at k = 0 and k = k_crit, peaks at k = k_crit / 2
    assert float(tsb.rt_growth_rate(0.0, a, rho_h, rho_l, b)) == 0.0
    assert float(tsb.rt_growth_rate(k_crit, a, rho_h, rho_l, b)) < 1e-12
    w_max = float(tsb.rt_growth_rate(0.5 * k_crit, a, rho_h, rho_l, b))
    assert w_max > float(tsb.rt_growth_rate(0.4 * k_crit, a, rho_h, rho_l, b))
    assert w_max > float(tsb.rt_growth_rate(0.6 * k_crit, a, rho_h, rho_l, b))

    # Constant acceleration penetration depth h_rt = alpha_b * A * a * t^2
    t = np.linspace(0.0, 1.0e10, 500)
    h = tsb.rt_penetration_depth(t, np.full_like(t, a), atwood=1.0, alpha_b=0.061)
    assert np.isclose(float(h[-1]), 0.061 * a * (1.0e10**2), rtol=1e-10)


def test_thin_shell_midpoint_momentum_and_second_order() -> None:
    r0, v0, m0 = 5.0e18, 1.5e8, 2.0e33
    dt = 1.0e9
    r_mid = r0 + 0.5 * v0 * dt
    v_mid = v0
    r_n, v_n, m_n, dm, f_dp = tsb.thin_shell_midpoint_step(
        r0, v0, m0, r_mid, v_mid, 1.0e-9, 1.0e-25, 5.0e7, 2.0e-10, dt
    )
    # Exact discrete momentum conservation
    assert abs((m_n * v_n - m0 * v0) - (f_dp * dt + dm * 5.0e7)) / (m0 * v0) < 1e-14
    assert r_n == pytest.approx(r0 + v_mid * dt, rel=1e-15)

    # Exact zero-pressure snowplow benchmark: R0=v0=M0=1, rho=3/(4 pi) => R(t) = (1 + 4 t)^(1/4)
    # Using full thin_shell_acceleration in predictor must yield true 2nd-order convergence (p ~ 2)
    rho_uni = 3.0 / (4.0 * math.pi)
    r_exact = 5.0**0.25
    errs = []
    for n_steps in (20, 40, 80, 160, 320):
        r, v, m = 1.0, 1.0, 1.0
        h = 1.0 / n_steps
        for _ in range(n_steps):
            a = tsb.thin_shell_acceleration(r, v, m, 0.0, rho_uni, 0.0, 0.0)
            r_m = r + 0.5 * v * h
            v_m = v + 0.5 * a * h
            r, v, m, _, _ = tsb.thin_shell_midpoint_step(
                r, v, m, r_m, v_m, 0.0, rho_uni, 0.0, 0.0, h
            )
        errs.append(abs(r - r_exact) / r_exact)
    orders = [math.log2(errs[k] / errs[k + 1]) for k in range(len(errs) - 1)]
    assert min(orders[-2:]) > 1.95


def test_initial_adiabatic_energy_no_cancellation_across_p() -> None:
    from scipy import integrate

    for p_val in (1.0001, 1.01, 2.0, 3.0 - 1e-7, 3.0 - 1e-4, 3.0, 3.0 + 1e-7, 3.0 + 1e-4, 4.0):
        y = (p_val + 1.0) / (p_val - 1.0)
        for x in (1e-8, 5e-4, 1e-3, 1e-2, 1e-1, 1.0):
            got = tsb.initial_adiabatic_bubble_energy(x, 1.0, 1.0, braking_index=p_val)
            # Change of variables u = y * x * s resolves sharply peaked integrands as p -> 1+
            u_max = y * x
            ref, _ = integrate.quad(
                lambda u: (u / (y * y * x)) * ((1.0 + u / y) ** (-y)),
                0.0,
                u_max,
                points=[p_u for p_u in (1.0, 10.0, 50.0) if p_u < u_max] or None,
                epsabs=0.0,
                epsrel=1e-13,
            )
            assert got > 0.0
            assert abs(got - ref) / ref < 1e-11


def test_flux_conserving_magnetic_energy_second_order() -> None:
    # 1. Exact linear test: R(t) = 1 + t, Q_B = 1, E_B(0) = 0 -> exact E_B(1) = 3/4
    for n_steps in (10, 40):
        dt = 1.0 / n_steps
        e_b = 0.0
        w_ad_tot = 0.0
        for k in range(n_steps):
            r0 = 1.0 + k * dt
            r1 = 1.0 + (k + 1) * dt
            e_b, w_ad = tsb.advance_flux_conserving_magnetic_energy(e_b, dt, r0, r1)
            w_ad_tot += w_ad
        assert abs(e_b - 0.75) < 1e-14
        assert abs((e_b + w_ad_tot) - 1.0) < 1e-14

    # 2. Nonlinear convergence test: R(t) = 1 + t^2, Q_B(t) = 1 / (1 + t)^2 on [0, 1]
    from scipy import integrate

    num_exact, _ = integrate.quad(
        lambda t: (1.0 + t * t) / ((1.0 + t) ** 2), 0.0, 1.0, epsrel=1e-13
    )
    e_exact = num_exact / 2.0
    errs = []
    for n_steps in (40, 80, 160):
        dt = 1.0 / n_steps
        e_b = 0.0
        for k in range(n_steps):
            t0, t1 = k * dt, (k + 1) * dt
            de_inj = 1.0 / (1.0 + t0) - 1.0 / (1.0 + t1)
            e_b, _ = tsb.advance_flux_conserving_magnetic_energy(
                e_b, de_inj, 1.0 + t0 * t0, 1.0 + t1 * t1
            )
        errs.append(abs(e_b - e_exact))
    order = math.log(errs[0] / errs[1]) / math.log(2.0)
    order2 = math.log(errs[1] / errs[2]) / math.log(2.0)
    assert order > 1.95 and order2 > 1.98


def test_thin_shell_validation() -> None:
    with pytest.raises(ValueError):
        tsb.pulsar_spindown_luminosity(1.0, 1e40, 1e10, braking_index=1.0)
    with pytest.raises(ValueError):
        tsb.bubble_magnetic_pressure(1e48, 1e18, closure="invalid")
    with pytest.raises(ValueError):
        tsb.thin_shell_step(1e18, 1e8, 1e33, 1e-9, 1e-24, 0.0, 0.0, 1e8, mass_flux_mode="bogus")
    with pytest.raises(ValueError):
        tsb.thin_shell_midpoint_step(1e18, -1e9, 1e33, 1e18, -2e9, 0.0, 0.0, 0.0, 0.0, 1e10)
