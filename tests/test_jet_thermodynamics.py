"""Unit tests for astrolab.jet_thermodynamics."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from astrolab.jet_thermodynamics import (
    C_CGS,
    E_CHARGE_ESU,
    M_E_CGS,
    M_P_CGS,
    ME_C2_KEV,
    MP_C2_ERG,
    MP_ME_RATIO,
    bernoulli_mu,
    cold_magnetization,
    critical_proton_enthalpy,
    eddington_luminosity_erg_s,
    gravitational_radius_cm,
    hot_magnetization,
    lateral_escape_max_lorentz,
    mass_density_from_lepton_density,
    maxwell_juttner_mean_lorentz,
    power_law_mean_lorentz,
    proton_energy_density,
    proton_enthalpy_flux_fraction,
    proton_power_fraction,
    proton_powerlaw_integral,
    proton_powerlaw_normalization,
    proton_powerlaw_number_integral,
    solve_consistent_proton_powerlaw,
    specific_enthalpy,
)


def test_bh_scale_constants() -> None:
    rg_10 = gravitational_radius_cm(10.0)
    ledd_10 = eddington_luminosity_erg_s(10.0)
    assert np.isclose(rg_10, 1.476625e6, rtol=1.0e-5, atol=0.0)
    assert np.isclose(ledd_10, 1.25707e39, rtol=1.0e-4, atol=0.0)
    with pytest.raises(ValueError):
        gravitational_radius_cm(0.0)
    with pytest.raises(ValueError):
        eddington_luminosity_erg_s(-1.0)


def test_maxwell_juttner_limits_and_continuity() -> None:
    th_low = 1.0e-5
    g_low = maxwell_juttner_mean_lorentz(th_low)
    assert np.isclose(g_low - 1.0, 1.5 * th_low, rtol=1.0e-4, atol=0.0)

    g_below = maxwell_juttner_mean_lorentz(0.9999e-4)
    g_above = maxwell_juttner_mean_lorentz(1.0001e-4)
    assert abs(g_above - g_below) / g_below < 1.0e-7

    th_high = 1.0e3
    g_high = maxwell_juttner_mean_lorentz(th_high)
    assert np.isclose(g_high / (3.0 * th_high), 1.0, rtol=1.0e-6, atol=0.0)

    thetas = np.logspace(-5, 3, 25)
    vals = maxwell_juttner_mean_lorentz(thetas)
    assert isinstance(vals, np.ndarray)
    assert np.all(np.diff(vals) > 0.0)
    assert np.all(vals > 1.0)

    g_500 = maxwell_juttner_mean_lorentz(500.0 / ME_C2_KEV)
    assert 3.2 < g_500 < 3.4


def test_power_law_mean_hard_and_exponential_independent_quad() -> None:
    assert np.isclose(
        power_law_mean_lorentz(2.2, 1.0, 1.0e7, cutoff="hard"),
        5.76113514,
        rtol=1.0e-6,
        atol=0.0,
    )
    assert np.isclose(
        power_law_mean_lorentz(2.2, 1.5, 1.0e2, cutoff="hard"),
        5.14767,
        rtol=1.0e-5,
        atol=0.0,
    )
    assert np.isclose(
        power_law_mean_lorentz(1.7, 10.0, 1.0e7, cutoff="hard"),
        1448.8,
        rtol=5.0e-4,
        atol=0.0,
    )

    lo, hi = 2.0, 200.0
    exact_p2 = (lo * hi / (hi - lo)) * np.log(hi / lo)
    assert np.isclose(
        power_law_mean_lorentz(2.0, lo, hi, cutoff="hard"),
        exact_p2,
        rtol=1.0e-12,
        atol=0.0,
    )

    # Independent scipy.integrate.quad cross-check for exponential cutoff (standard & negative p)
    for p_val, e_lo, e_hi in ((2.2, 1.0, 100.0), (1.7, 1.5, 1.0e4), (-10.0, 1.0, 2.0)):
        num_q, _ = quad(
            lambda x: x ** (1.0 - p_val) * np.exp(-x / e_hi), e_lo, np.inf, epsrel=1e-11
        )
        den_q, _ = quad(lambda x: x ** (-p_val) * np.exp(-x / e_hi), e_lo, np.inf, epsrel=1e-11)
        got = power_law_mean_lorentz(p_val, e_lo, e_hi, cutoff="exponential")
        assert np.isclose(got, num_q / den_q, rtol=1.0e-9, atol=0.0)

    # Exact p=0 analytic identity: <eps> = eps_min + eps_max
    assert np.isclose(
        power_law_mean_lorentz(0.0, 3.0, 50.0, cutoff="exponential"),
        53.0,
        rtol=1.0e-12,
        atol=0.0,
    )

    # Cancellation-free kinetic integral near eps_min = 1, small eps_max
    i_kin = proton_powerlaw_integral(2.2, 1.0, 1.001, cutoff="exponential", kinetic=True)
    i_kin_q, _ = quad(
        lambda x: (x - 1.0) * x ** (-2.2) * np.exp(-x / 1.001), 1.0, np.inf, epsrel=1e-11
    )
    assert np.isclose(i_kin, i_kin_q, rtol=1.0e-9, atol=0.0)

    # Out-of-domain p rejected cleanly
    with pytest.raises(ValueError):
        power_law_mean_lorentz(-50.0, 1.0, 2.0, cutoff="exponential")
    with pytest.raises(ValueError):
        power_law_mean_lorentz(2.2, 10.0, 5.0)
    with pytest.raises(ValueError):
        power_law_mean_lorentz(2.2, 1.0, 100.0, cutoff="unknown")


def test_specific_enthalpy_asymptotics_and_validation() -> None:
    h_pair = specific_enthalpy(1.0e12, 10.0, 1.0)
    assert np.isclose(h_pair, (4.0 / 3.0) * 9.0, rtol=1.0e-8, atol=0.0)

    h_had = specific_enthalpy(1.0, 1.0, 56.0)
    expected = (5.0 / 3.0) * 55.0 * MP_ME_RATIO / (1.0 + MP_ME_RATIO)
    assert np.isclose(h_had, expected, rtol=1.0e-12, atol=0.0)

    with pytest.raises(ValueError):
        specific_enthalpy(0.5, 5.0, 1.0)
    h_sub = specific_enthalpy(0.1, 5.0, 5.761135, allow_subunity_eta=True)
    assert np.isclose(h_sub, (5.0 / 3.0) * 4.761135, rtol=1.0e-4, atol=0.0)


def test_magnetization_and_bernoulli_conventions() -> None:
    ne = 1.0e8
    eta = 10.0
    rho = mass_density_from_lepton_density(ne, eta)
    assert np.isclose(rho, ne * (M_P_CGS / eta + M_E_CGS), rtol=1.0e-14, atol=0.0)

    b = 1.0e4
    h = 2.5
    sig_c = cold_magnetization(b, rho)
    sig_h = hot_magnetization(b, rho, h)
    assert np.isclose(sig_c, sig_h * (1.0 + h), rtol=1.0e-14, atol=0.0)

    gamma = 3.0
    mu_m = bernoulli_mu(gamma, sig_h, h, convention="multiplicative")
    mu_a = bernoulli_mu(gamma, sig_c, h, convention="additive")
    assert np.isclose(mu_m, mu_a, rtol=1.0e-14, atol=0.0)

    assert np.isclose(
        bernoulli_mu(gamma, 2.0, 1.5, convention="multiplicative")
        - bernoulli_mu(gamma, 2.0, 1.5, convention="additive"),
        gamma * 2.0 * 1.5,
        rtol=1.0e-14,
        atol=0.0,
    )

    with pytest.raises(ValueError):
        bernoulli_mu(gamma, 1.0, 1.0, convention="bad")


def test_proton_energy_budget_and_consistent_solver() -> None:
    eta = 10.0
    eps_e = 6.0
    h_c = critical_proton_enthalpy(eta, eps_e)
    assert np.isclose(
        h_c, (4.0 / 3.0) * (eps_e - 1.0) / (1.0 + MP_ME_RATIO / eta), rtol=1.0e-14, atol=0.0
    )

    assert proton_power_fraction(0.5 * h_c, eta, eps_e, mu=20.0) == 0.0
    h_val = 2.0 * h_c + 0.5
    frac = proton_power_fraction(h_val, eta, eps_e, mu=20.0, enforce_bernoulli=True)
    assert np.isclose(frac, (h_val - h_c) / 20.0, rtol=1.0e-14, atol=0.0)

    # Unphysical mu < 1 + h rejected when enforce_bernoulli=True
    with pytest.raises(ValueError):
        proton_power_fraction(10.0, eta, 1.0, mu=1.0, enforce_bernoulli=True)

    # Physical lab-frame enthalpy flux fraction is strictly < 1 everywhere
    lab_frac = proton_enthalpy_flux_fraction(h_val, eta, eps_e, gamma=3.0, sigma=0.5)
    mu_add = bernoulli_mu(3.0, 0.5, h_val, convention="additive")
    assert np.isclose(lab_frac, 3.0 * (h_val - h_c) / mu_add, rtol=1.0e-14, atol=0.0)
    assert 0.0 < lab_frac < 1.0

    # Independent scipy.integrate.quad check of K_p normalization
    ne = 1.0e9
    rho = mass_density_from_lepton_density(ne, eta)
    u_e = (eps_e - 1.0) * ne * M_E_CGS * C_CGS**2
    u_p = proton_energy_density(h_val, rho, u_e)
    k_p = proton_powerlaw_normalization(u_p, p=2.2, eps_min=1.0, eps_max=1.0e4, kinetic=True)
    i_quad, _ = quad(
        lambda x: (x - 1.0) * x ** (-2.2) * np.exp(-x / 1.0e4), 1.0, np.inf, epsrel=1e-10
    )
    assert np.isclose(k_p * MP_C2_ERG * i_quad, u_p, rtol=1.0e-8, atol=0.0)

    # Number- and kinetic-energy-conserving proton solver:
    # 1. Low-energy regime: eps_min stays at 1.0 and n_p_nt < max_nt_fraction * n_p
    np_tot = 1.0e7
    u_p_low = 0.05 * np_tot * MP_C2_ERG
    sol_low = solve_consistent_proton_powerlaw(
        u_p_low, np_tot, p=2.2, eps_max=1.0e5, max_nt_fraction=0.5
    )
    assert sol_low.feasible and sol_low.eps_min == 1.0
    assert 0.0 < sol_low.n_p_nt <= 0.5 * np_tot
    assert np.isclose(sol_low.n_p_nt + sol_low.n_p_cold, np_tot, rtol=1.0e-13, atol=0.0)

    # 2. High-energy pair-dominated regime: naive eps_min=1 would exceed n_p,
    #    so solver raises eps_min to conserve both n_p_nt = 0.5 * n_p and exact u_p!
    u_p_high = 25.0 * np_tot * MP_C2_ERG
    sol_hi = solve_consistent_proton_powerlaw(
        u_p_high, np_tot, p=2.2, eps_max=1.0e5, max_nt_fraction=0.5
    )
    assert sol_hi.feasible and sol_hi.eps_min > 1.0
    assert np.isclose(sol_hi.nt_fraction, 0.5, rtol=1.0e-9, atol=0.0)
    # Verify independently via number & kinetic integrals
    i_n = proton_powerlaw_number_integral(2.2, sol_hi.eps_min, 1.0e5)
    i_k = proton_powerlaw_integral(2.2, sol_hi.eps_min, 1.0e5, kinetic=True)
    assert np.isclose(sol_hi.k_p * i_n, sol_hi.n_p_nt, rtol=1.0e-10, atol=0.0)
    assert np.isclose(sol_hi.k_p * MP_C2_ERG * i_k, u_p_high, rtol=1.0e-10, atol=0.0)

    # 3. Physically infeasible energy (exceeding max_nt_fraction * n_p * eps_max * m_p c^2)
    sol_bad = solve_consistent_proton_powerlaw(
        1.0e9 * np_tot * MP_C2_ERG, np_tot, p=2.2, eps_max=1.0e3
    )
    assert not sol_bad.feasible and sol_bad.k_p == 0.0

    # 4. Near-threshold legal eps_max -> eps_min_floor must return feasible=False cleanly
    sol_near = solve_consistent_proton_powerlaw(1.0, 1.0, 2.2, 1.0000001)
    assert not sol_near.feasible and sol_near.k_p == 0.0

    # Lateral escape maximum Lorentz factor
    b_g = 1.0e4
    r_cm = 1.0e9
    eps_max = lateral_escape_max_lorentz(b_g, r_cm, f_sc=0.1)
    expected_eps = 0.75 * 0.1 * E_CHARGE_ESU * b_g * r_cm / MP_C2_ERG
    assert np.isclose(eps_max, expected_eps, rtol=1.0e-14, atol=0.0)
