"""Unit tests for astrolab.photomeson."""

from __future__ import annotations

import math

import numpy as np
import pytest

from astrolab.coronal_reconnection import (
    M_P_ERG,
    broken_powerlaw_injection,
    gravitational_radius_cm,
    powerlaw_photon_density,
    reconnection_magnetic_field,
)
from astrolab.leptonic_radiation import KEV_TO_ERG
from astrolab.photomeson import (
    M_MU_ERG,
    M_PI_ERG,
    TAU_MU_S,
    TAU_PI_S,
    TEV_TO_ERG,
    bethe_heitler_loss_rate,
    coronal_all_flavor_neutrino_rate,
    critical_meson_synchrotron_energy,
    meson_cooling_factor,
    neutrino_meson_cooling_suppression,
    particle_decay_timescale,
    particle_synchrotron_timescale,
    photomeson_efficiency,
    photomeson_loss_rate,
    source_rate_to_earth_flux,
)


def test_meson_synchrotron_cooling_energies_and_limits() -> None:
    b_g = 1.0e4
    e_pi_syn = float(critical_meson_synchrotron_energy(b_g, M_PI_ERG, TAU_PI_S))
    e_mu_syn = float(critical_meson_synchrotron_energy(b_g, M_MU_ERG, TAU_MU_S))
    # Verify t_syn == t_dec at critical energy
    assert float(particle_synchrotron_timescale(e_pi_syn, b_g, M_PI_ERG)) == pytest.approx(
        float(particle_decay_timescale(e_pi_syn, M_PI_ERG, TAU_PI_S)), rel=1e-12
    )
    assert float(particle_synchrotron_timescale(e_mu_syn, b_g, M_MU_ERG)) == pytest.approx(
        float(particle_decay_timescale(e_mu_syn, M_MU_ERG, TAU_MU_S)), rel=1e-12
    )
    # Exact B^-1 scaling and pion/muon ratio ~18.4
    assert float(critical_meson_synchrotron_energy(2.0 * b_g, M_PI_ERG, TAU_PI_S)) == pytest.approx(
        0.5 * e_pi_syn, rel=1e-12
    )
    assert e_pi_syn / e_mu_syn == pytest.approx(18.42, rel=0.02)
    # At B=1e4 G: E_pi,syn = 1.086e4 TeV (~10.86 PeV), E_mu,syn ~ 590 TeV
    assert 9000.0 < e_pi_syn / TEV_TO_ERG < 12500.0
    assert 500.0 < e_mu_syn / TEV_TO_ERG < 700.0

    # Cooling factor asymptotic limits
    assert float(meson_cooling_factor(1e-3 * e_pi_syn, b_g, M_PI_ERG, TAU_PI_S)) == pytest.approx(
        1.0, rel=1e-5
    )
    assert float(meson_cooling_factor(e_pi_syn, b_g, M_PI_ERG, TAU_PI_S)) == pytest.approx(
        0.5, rel=1e-12
    )
    f_hi = float(meson_cooling_factor(100.0 * e_pi_syn, b_g, M_PI_ERG, TAU_PI_S))
    assert f_hi == pytest.approx(1e-4, rel=1e-3)

    # All-flavor neutrino suppression sits at ~1/3 between muon and pion cooling breaks
    e_mid = 0.25 * math.sqrt((e_mu_syn / 3.0) * (e_pi_syn / 4.0)) * 4.0
    s_mid = float(neutrino_meson_cooling_suppression(e_mid, b_g))
    assert 0.25 < s_mid < 0.65


def test_photomeson_and_bethe_heitler_rates_scale_linearly_with_lx() -> None:
    r = float(3.0 * gravitational_radius_cm(1e7))
    eps = np.geomspace(0.1 * KEV_TO_ERG, 100.0 * KEV_TO_ERG, 250)
    n1 = powerlaw_photon_density(eps, 1e43, r, photon_index=2.0, density_factor=1.0)
    n2 = powerlaw_photon_density(eps, 3e43, r, photon_index=2.0, density_factor=1.0)
    e_p = np.geomspace(1e2 * M_P_ERG, 1e7 * M_P_ERG, 40)

    r_pg1 = photomeson_loss_rate(e_p, eps, n1)
    r_pg2 = photomeson_loss_rate(e_p, eps, n2)
    np.testing.assert_allclose(r_pg2, 3.0 * r_pg1, rtol=1e-12)
    assert r_pg1[-1] > r_pg1[0] >= 0.0

    r_bh1 = bethe_heitler_loss_rate(e_p, eps, n1)
    r_bh2 = bethe_heitler_loss_rate(e_p, eps, n2)
    np.testing.assert_allclose(r_bh2, 3.0 * r_bh1, rtol=1e-12)
    assert np.all(r_bh1 >= 0.0)
    assert r_bh1[-1] > 0.0
    # Chodorowski (1992) Eq. 3.12 continuity across k = 25 (must agree within 0.5%)
    from astrolab.leptonic_radiation import C_CGS
    from astrolab.photomeson import ALPHA_FS, M_E_ERG, R_E_CM, _phi_bh_chodorowski

    phi_left = float(_phi_bh_chodorowski(np.array([24.999]))[0])
    phi_right = float(_phi_bh_chodorowski(np.array([25.001]))[0])
    assert phi_left == pytest.approx(phi_right, rel=5e-3)

    # Independent absolute normalization test via direct integration in dimensionless k = 2 gamma x
    # Chodorowski+1992 Eq. 2.4: t_BH^-1 = (alpha r_e^2 c / gamma_p^2) (m_e/m_p) * int_2^inf
    #   dk * [2 gamma_p / k^2] * n_x(k / (2 gamma_p)) * phi(k) / 4  -> exact factor 1/2!
    # Check against monochromatic-band flat photon field n(x) = n0 on [x1, x2]
    gamma_test = 1.0e5
    x1, x2 = 1e-4, 1e-2
    eps_box = np.geomspace(x1 * M_E_ERG, x2 * M_E_ERG, 2000)
    n0_per_x = 1.0e10  # cm^-3 per unit dimensionless x
    n_box = np.full_like(eps_box, n0_per_x / M_E_ERG)
    rate_fn = float(bethe_heitler_loss_rate(gamma_test * M_P_ERG, eps_box, n_box))
    # Direct integration in k = 2 gamma x (dx/x^2 = 2 gamma dk / k^2) with exact 1/2 prefactor:
    k_grid = 2.0 * gamma_test * (eps_box / M_E_ERG)
    rate_direct = (
        0.5
        * ALPHA_FS
        * R_E_CM**2
        * C_CGS
        * (M_E_ERG / M_P_ERG)
        * (2.0 * gamma_test / gamma_test**2)
        * n0_per_x
        * float(np.trapezoid(_phi_bh_chodorowski(k_grid) / k_grid**2, k_grid))
    )
    assert rate_fn == pytest.approx(rate_direct, rel=1e-4)


def test_neutrino_energy_conservation_and_redshift_transport() -> None:
    l_p = 2.0e42
    e_br = 1e4 * M_P_ERG
    e_max = 1e8 * M_P_ERG
    e_nu = np.geomspace(0.05 * M_P_ERG, e_max / 20.0, 1200)
    e_p = 20.0 * e_nu
    q_p = broken_powerlaw_injection(e_p, l_p=l_p, e_break_erg=e_br, s_p=3.0, e_max_erg=e_max)
    f_pg = photomeson_efficiency(np.full_like(e_p, 1.0), t_esc_s=100.0, mode="karavola_analytic")
    # Calorimetric limit (f_pg == 1), uncooled: int E_nu dN/dE_nu dE_nu == (3/8) L_p
    rate_uncooled = coronal_all_flavor_neutrino_rate(e_nu, q_p, f_pg, meson_cooling=False)
    l_nu_uncooled = float(np.trapezoid(e_nu * rate_uncooled, e_nu))
    assert l_nu_uncooled == pytest.approx(0.375 * l_p, rel=2e-3)

    # With magnetic field cooling, L_nu_cooled <= L_nu_uncooled strictly
    r = float(3.0 * gravitational_radius_cm(1e7))
    b = float(reconnection_magnetic_field(1e43, r))
    rate_cooled = coronal_all_flavor_neutrino_rate(e_nu, q_p, f_pg, b_gauss=b, meson_cooling=True)
    l_nu_cooled = float(np.trapezoid(e_nu * rate_cooled, e_nu))
    assert 0.0 < l_nu_cooled <= l_nu_uncooled

    # Cosmological flux transport preserves int E Phi dE == (1/3) L / (4 pi d_L^2)
    z = 0.25
    d_l = 4.0e27
    e_obs = e_nu / (1.0 + z)
    phi_obs = source_rate_to_earth_flux(e_obs, e_nu, rate_uncooled, d_l_cm=d_l, redshift=z)
    f_num = float(np.trapezoid(e_obs * phi_obs, e_obs))
    f_exact = (1.0 / 3.0) * l_nu_uncooled / (4.0 * math.pi * d_l**2)
    assert f_num == pytest.approx(f_exact, rel=2e-3)
