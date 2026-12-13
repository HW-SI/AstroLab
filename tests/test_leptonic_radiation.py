"""Independent unit tests for `astrolab.leptonic_radiation`."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad, trapezoid

from astrolab.leptonic_radiation import (
    A_RAD_CGS,
    C_CGS,
    EV_TO_ERG,
    GEV_TO_ERG,
    M_E_ERG,
    MEV_TO_ERG,
    SIGMA_T_CM2,
    TEV_TO_ERG,
    YR_TO_S,
    blackbody_photon_density,
    composite_thermal_field,
    cutoff_power_law_injection,
    finite_age_one_zone_spectrum,
    ic_loss_rate,
    ic_photon_kernel,
    synchrotron_isotropic_g,
    synchrotron_kernel_isotropic,
    synchrotron_loss_rate,
)


def test_blackbody_energy_density_and_greybody_scaling() -> None:
    t_cmb = 2.725
    eps = np.geomspace(1e-6, 1e-1, 600) * EV_TO_ERG
    n_bb = blackbody_photon_density(eps, t_cmb)
    u_num = trapezoid(eps * n_bb, eps)
    u_exact = A_RAD_CGS * t_cmb**4
    assert np.isclose(u_num, u_exact, rtol=1e-4, atol=0.0)

    u_target = 0.65 * EV_TO_ERG
    eps_fir = np.geomspace(1e-5, 1.0, 600) * EV_TO_ERG
    n_grey = blackbody_photon_density(eps_fir, 34.0, energy_density_erg_cm3=u_target)
    assert np.isclose(trapezoid(eps_fir * n_grey, eps_fir), u_target, rtol=1e-4, atol=0.0)

    # Composite field equals sum of components.
    eps_all = np.geomspace(1e-6, 20.0, 800) * EV_TO_ERG
    n_comp = composite_thermal_field(
        eps_all,
        [(2.725, None), (34.0, 0.65 * EV_TO_ERG), (3300.0, 1.15 * EV_TO_ERG)],
    )
    u_comp = trapezoid(eps_all * n_comp, eps_all)
    assert np.isclose(u_comp, u_exact + (0.65 + 1.15) * EV_TO_ERG, rtol=2e-3, atol=0.0)


def test_synchrotron_isotropic_g_normalization_and_radiative_closure() -> None:
    # Exact analytic integral int_0^inf G_iso(x) dx = 16 pi / (27 sqrt(3)).
    val, _ = quad(lambda x: float(synchrotron_isotropic_g(x)), 0.0, 600.0, epsrel=1e-9)
    exact = 16.0 * np.pi / (27.0 * np.sqrt(3.0))
    assert np.isclose(val, exact, rtol=1e-7, atol=0.0)

    # Radiative closure with strict atol=0 across 1, 10, 100 TeV electrons.
    # For 1 TeV in 20 uG, k_c ~ 1.3 eV, so photon grid starts at 1e-5 eV.
    b_gauss = 20.0e-6
    e_arr = np.array([1.0, 10.0, 100.0]) * TEV_TO_ERG
    k_grid = np.geomspace(1e-5 * EV_TO_ERG, 1e2 * GEV_TO_ERG, 2800)
    r_syn = synchrotron_kernel_isotropic(k_grid, e_arr, b_gauss)
    p_rad = trapezoid(k_grid[:, None] * r_syn, k_grid, axis=0)
    b_syn = synchrotron_loss_rate(e_arr, b_gauss)
    assert np.allclose(p_rad, b_syn, rtol=1e-3, atol=0.0)

    # Benchmark cooling time: t_syn(100 TeV, 20 uG) ~ 313 yr.
    t_syn_100 = (100.0 * TEV_TO_ERG) / float(synchrotron_loss_rate(100.0 * TEV_TO_ERG, 20.0e-6))
    assert np.isclose(t_syn_100 / YR_TO_S, 313.0, rtol=1e-2, atol=0.0)


def test_ic_thomson_limit_and_klein_nishina_closure() -> None:
    # 1. Thomson limit: 1 GeV electron on CMB -> xi ~ 1.5e-5 << 1.
    t_cmb = 2.725
    u_cmb = A_RAD_CGS * t_cmb**4
    eps_cmb = np.geomspace(1e-6, 1e-1, 400) * EV_TO_ERG
    n_cmb = blackbody_photon_density(eps_cmb, t_cmb)

    e_thomson = np.array([1.0e-3]) * TEV_TO_ERG  # 1 GeV
    b_ic_th = ic_loss_rate(e_thomson, eps_cmb, n_cmb)
    gamma = e_thomson / M_E_ERG
    b_th_exact = (4.0 / 3.0) * SIGMA_T_CM2 * C_CGS * u_cmb * (gamma**2) * (1.0 - 1.0 / gamma**2)
    assert np.isclose(b_ic_th[0], b_th_exact[0], rtol=1e-3, atol=0.0)

    # Check b_IC / b_syn == U_ph / U_B in Thomson limit.
    b_eq = np.sqrt(8.0 * np.pi * u_cmb)
    b_syn_eq = synchrotron_loss_rate(e_thomson, b_eq)
    assert np.isclose(b_ic_th[0] / b_syn_eq[0], 1.0, rtol=1e-3, atol=0.0)

    # 2. Mean scattered photon energy <k> = (4/3) gamma^2 eps for narrow seed in Thomson regime.
    eps0 = 1.0e-3 * EV_TO_ERG
    eps_narrow = np.geomspace(0.95, 1.05, 41) * eps0
    n_narrow = np.maximum(1.0 - np.abs(eps_narrow / eps0 - 1.0) / 0.05, 0.0)
    k_th = np.geomspace(1e-2, 5e4, 800) * EV_TO_ERG
    r_th = ic_photon_kernel(k_th, e_thomson, eps_narrow, n_narrow)[:, 0]
    k_mean = trapezoid(k_th * r_th, k_th) / trapezoid(r_th, k_th)
    assert np.isclose(k_mean, (4.0 / 3.0) * float(gamma[0] ** 2) * eps0, rtol=1e-2, atol=0.0)

    # 3. Deep Klein-Nishina: 100 TeV electron on 3300 K optical field (xi ~ 1500 >> 1).
    eps_opt = np.geomspace(0.05, 15.0, 300) * EV_TO_ERG
    u_opt = 1.0 * EV_TO_ERG
    n_opt = blackbody_photon_density(eps_opt, 3300.0, energy_density_erg_cm3=u_opt)
    e_kn = np.array([10.0, 100.0]) * TEV_TO_ERG
    b_kn = ic_loss_rate(e_kn, eps_opt, n_opt)
    b_th_ref = (4.0 / 3.0) * SIGMA_T_CM2 * C_CGS * u_opt * ((e_kn / M_E_ERG) ** 2)
    assert np.all(b_kn < 0.05 * b_th_ref)

    # Compare ic_loss_rate against direct photon moment with strict atol=0 and refined recoil peak.
    k_kn_tev = np.unique(
        np.concatenate([np.geomspace(1e-4, 95.0, 500), 100.0 - np.geomspace(5.0, 1e-5, 500)[::-1]])
    )
    k_kn = k_kn_tev * TEV_TO_ERG
    r_kn = ic_photon_kernel(k_kn, np.array([100.0 * TEV_TO_ERG]), eps_opt, n_opt)[:, 0]
    p_ic_moment = trapezoid(k_kn * r_kn, k_kn)
    assert np.isclose(p_ic_moment, b_kn[1], rtol=5e-3, atol=0.0)

    # Verify strict kinematic upper bound k <= E * xi / (1 + xi) for single narrow seed.
    e_test = 1.0 * TEV_TO_ERG
    xi_max = 4.0 * (e_test / M_E_ERG) * eps_narrow[-1] / M_E_ERG
    k_max_kin = e_test * xi_max / (1.0 + xi_max)
    k_probe = np.array([0.5 * k_max_kin, 1.02 * k_max_kin, 0.99 * e_test])
    r_probe = ic_photon_kernel(k_probe, np.array([e_test]), eps_narrow, n_narrow)[:, 0]
    assert r_probe[0] > 0.0
    assert r_probe[1] == 0.0
    assert r_probe[2] == 0.0


def test_cutoff_power_law_and_finite_age_one_zone_exact() -> None:
    e_min = 10.0 * MEV_TO_ERG
    e_cut = 630.957 * TEV_TO_ERG
    l_e = 1.287e36
    e_grid = np.geomspace(e_min, 1e4 * TEV_TO_ERG, 1200)

    for idx in (1.7, 2.0, 2.3):
        q = cutoff_power_law_injection(e_grid, idx, e_cut, l_e, e_min)
        p_check = trapezoid(e_grid * q, e_grid)
        assert np.isclose(p_check, l_e, rtol=1e-3, atol=0.0)

    # Exact 2-node piecewise power-law integral test: E=[1, 2], q=E^-2, b=E^2, T=1 -> N(1)=0.5.
    e2 = np.array([1.0, 2.0])
    n2 = finite_age_one_zone_spectrum(e2, e2 ** (-2), e2**2, age_s=1.0)
    assert np.isclose(n2[0], 0.5, rtol=1e-12, atol=0.0)

    # Sub-cell partial integral & T -> 0 limit: N(1, T) = (1/1) * int_1^{1/(1-T)} E^-2 dE = T.
    for t_small in (1e-6, 0.25):
        n_sub = finite_age_one_zone_spectrum(e2, e2 ** (-2), e2**2, age_s=t_small)
        assert np.isclose(n_sub[0] / (1.0 * t_small), 1.0, rtol=1e-10, atol=0.0)

    # Exact quadratic synchrotron cooling break at E_b = 1 / (a * T) ~ 3.13 TeV for 20 uG, 10 kyr.
    b_gauss = 20.0e-6
    age_s = 1.0e4 * YR_TO_S
    q_pl = cutoff_power_law_injection(e_grid, 2.0, 1e6 * TEV_TO_ERG, l_e, e_min)
    b_syn = synchrotron_loss_rate(e_grid, b_gauss)
    n_tot = finite_age_one_zone_spectrum(e_grid, q_pl, b_syn, age_s)

    i_low = int(np.argmin(np.abs(e_grid - 1.0e-3 * TEV_TO_ERG)))
    assert np.isclose(n_tot[i_low], q_pl[i_low] * age_s, rtol=2e-3, atol=0.0)

    i_hi = int(np.argmin(np.abs(e_grid - 100.0 * TEV_TO_ERG)))
    slope_hi = np.log(n_tot[i_hi + 5] / n_tot[i_hi - 5]) / np.log(
        e_grid[i_hi + 5] / e_grid[i_hi - 5]
    )
    assert np.isclose(slope_hi, -3.0, atol=0.05)

    a_syn = float(b_syn[i_hi] / (e_grid[i_hi] ** 2))
    e_break_tev = (1.0 / (a_syn * age_s)) / TEV_TO_ERG
    assert np.isclose(e_break_tev, 3.13, rtol=1e-2, atol=0.0)


def test_input_validation_errors() -> None:
    with pytest.raises(ValueError):
        synchrotron_loss_rate(0.5 * M_E_ERG, 20e-6)
    with pytest.raises(ValueError):
        blackbody_photon_density(np.array([1e-12]), -2.7)
    with pytest.raises(ValueError):
        cutoff_power_law_injection(np.array([1.0]), 2.0, -1.0, 1e36, 1e-5)
