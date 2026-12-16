"""Unit tests for astrolab.jet_mass_loading."""

from __future__ import annotations

import numpy as np
import pytest

from astrolab.jet_mass_loading import (
    GAMMA_SOUND_REL,
    b10_mu_polynomial,
    b10_mu_running_min,
    b10_polynomial_profiles,
    b10_post_loading_extrapolation,
    base_lepton_density,
    jet_opening_angle,
    jet_radius_rg,
    mass_loading_density_boost,
    solve_mass_loaded_jet_profile,
    solve_steady_jet_profile,
    steady_jet_lorentz_pre_acc,
)
from astrolab.jet_thermodynamics import (
    C_CGS,
    ME_C2_KEV,
    eddington_luminosity_erg_s,
    gravitational_radius_cm,
    maxwell_juttner_mean_lorentz,
    specific_enthalpy,
)


def test_steady_geometry_validation_and_base_density() -> None:
    g0 = steady_jet_lorentz_pre_acc(6.0, z0_rg=6.0, z_acc_rg=1000.0, gamma_acc=3.0)
    g1 = steady_jet_lorentz_pre_acc(1000.0, z0_rg=6.0, z_acc_rg=1000.0, gamma_acc=3.0)
    assert np.isclose(g0, GAMMA_SOUND_REL, rtol=1.0e-14, atol=0.0)
    assert np.isclose(g1, 3.0, rtol=1.0e-14, atol=0.0)
    assert np.isclose(jet_opening_angle(3.0), 0.05, rtol=1.0e-14, atol=0.0)
    assert np.isclose(jet_radius_rg(6.0, g0, z0_rg=6.0, r0_rg=10.0), 10.0, rtol=1.0e-14, atol=0.0)

    # Reject non-finite inputs and non-physical opening angles >= pi/2
    with pytest.raises(ValueError):
        base_lepton_density(float("nan"), 10.0, 2.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        jet_opening_angle(1.0, coeff=2.0)
    with pytest.raises(ValueError):
        jet_radius_rg(10.0, 1.0, coeff=2.0)

    rg = gravitational_radius_cm(10.0)
    l_jet = 1.0e-3 * eddington_luminosity_erg_s(10.0)
    n0_ep = base_lepton_density(l_jet, 10.0 * rg, GAMMA_SOUND_REL, 30.0, eta_e=1.0)
    n0_pair = base_lepton_density(l_jet, 10.0 * rg, GAMMA_SOUND_REL, 30.0, eta_e=1.0e4)
    assert n0_pair / n0_ep > 1.5e3


def test_steady_jet_exact_bernoulli_and_b_scaling() -> None:
    z = np.geomspace(6.0, 1.0e8, 200)
    l_jet = 1.0e-2 * eddington_luminosity_erg_s(10.0)
    prof = solve_steady_jet_profile(
        z,
        z0_rg=6.0,
        z_acc_rg=1000.0,
        r0_rg=5.0,
        gamma_acc=3.0,
        sigma_acc=0.1,
        h0=0.01,
        h_acc=5.0,
        m_bh_msun=10.0,
        l_jet_erg_s=l_jet,
        eta_e=100.0,
    )
    mu_target = 3.0 * 1.1 * 6.0
    assert np.allclose(prof.mu, mu_target, rtol=1.0e-12, atol=0.0)

    assert prof.b_g is not None
    post = z > 1000.0
    bz = prof.b_g[post] * z[post]
    assert np.allclose(bz / bz[0], 1.0, rtol=1.0e-10, atol=0.0)

    assert prof.n_e_cm3 is not None and prof.r_cm is not None
    flux = prof.gamma * prof.beta * prof.r_cm**2 * prof.n_e_cm3
    assert np.allclose(flux / flux[0], 1.0, rtol=1.0e-13, atol=0.0)


def test_b10_polynomials_and_x2_discontinuity() -> None:
    x = np.array([0.0, 1.0, 1.5, 2.0])
    sig, gam, h = b10_polynomial_profiles(x)
    mu_poly = b10_mu_polynomial(x)
    mu_add_15 = gam[2] * (sig[2] + h[2] + 1.0)
    mu_mult_15 = gam[2] * (1.0 + sig[2]) * (1.0 + h[2])
    assert abs(mu_add_15 - mu_poly[2]) / mu_poly[2] < 0.01
    assert abs(mu_mult_15 - mu_poly[2]) / mu_poly[2] > 0.20

    sig_post2, h_post2 = b10_post_loading_extrapolation(np.array([2.0]))
    assert np.isclose((sig_post2[0] - sig[-1]) / sig[-1], 0.0114, atol=5.0e-3)
    assert np.isclose((h_post2[0] - h[-1]) / h[-1], -0.245, atol=1.0e-2)

    # Running minimum of mu_B10 is strictly non-increasing and <= raw mu_B10
    x_fine = np.linspace(0.0, 2.0, 501)
    env = b10_mu_running_min(x_fine)
    raw = b10_mu_polynomial(x_fine)
    assert np.all(env <= raw * (1.0 + 1.0e-15))
    assert np.max(np.diff(env)) <= 1.0e-14

    with pytest.raises(ValueError):
        b10_polynomial_profiles(np.array([2.5]))
    with pytest.raises(ValueError):
        b10_post_loading_extrapolation(np.array([1.5]))


def test_mass_loading_boost_composition_and_flux_ratios() -> None:
    z = np.geomspace(6.0, 1.0e8, 300)
    boost = mass_loading_density_boost(z, z_diss_rg=100.0, z_load_end_rg=1.0e4, f_rho=10.0)
    assert np.all(boost[z <= 100.0] == 1.0)
    assert np.all(boost[z >= 1.0e4] == 10.0)
    assert np.all(np.diff(boost) >= 0.0)

    prof = solve_mass_loaded_jet_profile(
        z, sigma0=40.0, gamma_acc=3.0, h0=0.25, eta_e0=1.0e4, f_rho=10.0
    )
    assert np.allclose(prof.eta_e[z <= 100.0], 1.0e4, rtol=1.0e-12, atol=0.0)
    assert prof.eta_e[-1] < 200.0 and prof.eta_e[-1] > 1.0
    assert np.allclose(prof.mass_flux_ratio, boost, rtol=1.0e-14, atol=0.0)
    assert np.allclose(
        prof.energy_flux_ratio, boost * (prof.mu / prof.mu[0]), rtol=1.0e-14, atol=0.0
    )

    post = z > 1.0e4
    assert np.allclose(prof.mu[post], prof.mu[post][0], rtol=1.0e-12, atol=0.0)
    assert prof.gamma[-1] > prof.gamma[post][0]


def test_appendix_c_constrain_h_guard_and_grid_independence() -> None:
    z = np.geomspace(6.0, 1.0e8, 300)
    post_diss = z > 100.0
    for te_kev, s0, gacc in ((100.0, 5.0, 3.0), (20.0, 10.0, 10.0)):
        ge = maxwell_juttner_mean_lorentz(te_kev / ME_C2_KEV)
        h0 = float(specific_enthalpy(1.0e4, ge, 1.0))

        raw = solve_mass_loaded_jet_profile(
            z, sigma0=s0, gamma_acc=gacc, h0=h0, eta_e0=1.0e4, constrain_h=False
        )
        guarded = solve_mass_loaded_jet_profile(
            z, sigma0=s0, gamma_acc=gacc, h0=h0, eta_e0=1.0e4, constrain_h=True
        )
        assert np.max(raw.mu) > 1.4 * raw.mu[0]
        assert np.max(np.diff(guarded.mu)) <= 1.0e-13
        assert np.all(guarded.h[post_diss] >= guarded.sigma[post_diss] / 100.0 * (1.0 - 1.0e-12))
        assert np.any(guarded.constrained_mask)

    # Cross-grid invariance: sparse [100, 10000, 10001] vs dense vs critical-root grid
    ge_100 = maxwell_juttner_mean_lorentz(100.0 / ME_C2_KEV)
    h0_100 = float(specific_enthalpy(1.0e4, ge_100, 1.0))
    z_sparse = np.array([100.0, 10000.0, 10001.0])
    z_crit = 100.0 * 10.0**1.92197381
    z_dense = np.unique(np.concatenate([np.geomspace(6.0, 1.0e8, 400), z_sparse, [z_crit]]))
    p_sparse = solve_mass_loaded_jet_profile(
        z_sparse, sigma0=5.0, gamma_acc=3.0, h0=h0_100, eta_e0=1.0e4, constrain_h=True
    )
    p_dense = solve_mass_loaded_jet_profile(
        z_dense, sigma0=5.0, gamma_acc=3.0, h0=h0_100, eta_e0=1.0e4, constrain_h=True
    )
    assert np.max(np.diff(p_dense.mu)) <= 1.0e-13
    for zv, mv, hv, gv in zip(z_sparse, p_sparse.mu, p_sparse.h, p_sparse.gamma):
        idx = int(np.argmin(np.abs(z_dense - zv)))
        assert np.isclose(mv, p_dense.mu[idx], rtol=1.0e-14, atol=0.0)
        assert np.isclose(hv, p_dense.h[idx], rtol=1.0e-14, atol=0.0)
        assert np.isclose(gv, p_dense.gamma[idx], rtol=1.0e-14, atol=0.0)


def test_f_heat_invariance_and_heating() -> None:
    z = np.geomspace(6.0, 1.0e8, 250)
    ge_500 = maxwell_juttner_mean_lorentz(500.0 / ME_C2_KEV)
    h0 = float(specific_enthalpy(10.0, ge_500, 1.0))

    base = solve_mass_loaded_jet_profile(
        z, sigma0=30.0, gamma_acc=2.5, h0=h0, eta_e0=10.0, f_heat=0.0
    )
    peaks = [float(np.max(base.h))]
    for fh in (0.05, 0.25, 0.50):
        heated = solve_mass_loaded_jet_profile(
            z, sigma0=30.0, gamma_acc=2.5, h0=h0, eta_e0=10.0, f_heat=fh
        )
        assert np.allclose(heated.sigma + heated.h, base.sigma + base.h, rtol=1.0e-13, atol=0.0)
        assert np.allclose(heated.mu, base.mu, rtol=1.0e-13, atol=0.0)
        assert np.allclose(heated.gamma, base.gamma, rtol=1.0e-13, atol=0.0)
        pre = z <= 100.0
        assert np.allclose(heated.h[pre], base.h[pre], rtol=1.0e-14, atol=0.0)
        peaks.append(float(np.max(heated.h)))
    assert peaks == sorted(peaks) and peaks[-1] > 10.0 * peaks[0]

    l_jet = 1.0e-3 * eddington_luminosity_erg_s(10.0)
    phys = solve_mass_loaded_jet_profile(
        z,
        sigma0=30.0,
        gamma_acc=2.5,
        h0=h0,
        eta_e0=10.0,
        f_heat=0.25,
        m_bh_msun=10.0,
        l_jet_erg_s=l_jet,
    )
    assert phys.b_g is not None and phys.rho_g_cm3 is not None
    assert np.allclose(
        phys.b_g**2 / (4.0 * np.pi * phys.rho_g_cm3 * C_CGS**2),
        phys.sigma,
        rtol=1.0e-12,
        atol=0.0,
    )
