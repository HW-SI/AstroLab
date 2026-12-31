"""Unit tests for astrolab.cosmological_backgrounds."""

from __future__ import annotations

import numpy as np

from astrolab.cosmological_backgrounds import (
    ERG_TO_GEV,
    comoving_intensity_prefactor_cgs,
    effective_population_contributors,
    hubble_ez_flat_lcdm,
    integrate_diffuse_background,
)


def test_sed_and_differential_formulations_are_identical() -> None:
    """Eq. 17 differential (L_eps/eps) and SED (S/(1+z)^2) forms must match to <1e-11."""
    z_grid = np.linspace(0.0, 4.0, 25)
    x_grid = np.linspace(42.0, 46.0, 11)
    u_grid = np.linspace(-2.5, 1.0, 15)
    eps_src = np.geomspace(1.0e2, 1.0e8, 60)
    e_obs = np.geomspace(1.0e3, 1.0e6, 20)

    # Smooth separable population and broken-PL source SED
    rho = (
        1.0e-5
        * np.exp(-0.5 * ((z_grid[:, None, None] - 1.2) / 0.6) ** 2)
        * np.exp(-0.5 * ((x_grid[None, :, None] - 43.5) / 0.8) ** 2)
        * np.exp(-0.5 * ((u_grid[None, None, :] + 1.0) / 0.6) ** 2)
    )
    sed = (
        1.0e42
        * np.power(eps_src[None, None, :] / 1.0e4, -0.4)
        * np.exp(-eps_src[None, None, :] / 5.0e5)
        * np.ones((x_grid.size, u_grid.size, 1))
    )

    res_sed = integrate_diffuse_background(
        e_obs, z_grid, x_grid, u_grid, rho, eps_src, sed, formulation="sed"
    )
    res_diff = integrate_diffuse_background(
        e_obs, z_grid, x_grid, u_grid, rho, eps_src, sed, formulation="differential"
    )
    np.testing.assert_allclose(
        res_sed.e2_phi_gev_cm2_s_sr, res_diff.e2_phi_gev_cm2_s_sr, rtol=1e-11
    )
    np.testing.assert_allclose(
        res_sed.phi_per_gev_cm2_s_sr, res_diff.phi_per_gev_cm2_s_sr, rtol=1e-11
    )


def test_analytic_powerlaw_redshift_factor_and_marginal_closure() -> None:
    """Power-law SED S(eps) = S0 (eps/E0)^(-gamma) has exact analytic E^2 Phi(E)."""
    gamma = 0.5
    s0_erg_s = 1.0e42
    e0_gev = 1.0e4
    rho0 = 2.0e-5
    f_ct = 1.5

    z_grid = np.linspace(0.0, 3.0, 121)
    x_grid = np.linspace(42.0, 44.0, 9)
    u_grid = np.linspace(-2.0, 0.0, 9)
    eps_src = np.geomspace(1.0e2, 1.0e8, 80)
    e_obs = np.geomspace(1.0e3, 1.0e6, 15)

    rho = np.full((z_grid.size, x_grid.size, u_grid.size), rho0)
    sed = np.broadcast_to(
        s0_erg_s * np.power(eps_src / e0_gev, -gamma)[None, None, :],
        (x_grid.size, u_grid.size, eps_src.size),
    ).copy()

    res = integrate_diffuse_background(e_obs, z_grid, x_grid, u_grid, rho, eps_src, sed, f_ct=f_ct)

    # Analytic integral:
    # E^2 Phi(E) = pref * f_ct * rho0 * (Delta x)(Delta u) * (S0*ERG_TO_GEV) * (E/E0)^(-gamma)
    #              * int_0^3 dz / [h(z) * (1+z)^(2 + gamma)]
    ez = hubble_ez_flat_lcdm(z_grid)
    z_int = float(np.trapezoid(1.0 / (ez * np.power(1.0 + z_grid, 2.0 + gamma)), z_grid))
    dx_du = (x_grid[-1] - x_grid[0]) * (u_grid[-1] - u_grid[0])
    expected = (
        f_ct
        * comoving_intensity_prefactor_cgs(70.0)
        * rho0
        * dx_du
        * (s0_erg_s * ERG_TO_GEV)
        * np.power(e_obs / e0_gev, -gamma)
        * z_int
    )
    np.testing.assert_allclose(res.e2_phi_gev_cm2_s_sr, expected, rtol=1e-10)

    # Verify all three marginals integrate back to E^2 Phi(E)
    np.testing.assert_allclose(
        np.trapezoid(res.d_e2phi_dlog_lx, x_grid, axis=1), res.e2_phi_gev_cm2_s_sr, rtol=1e-10
    )
    np.testing.assert_allclose(
        np.trapezoid(res.d_e2phi_dlog_lambda, u_grid, axis=1), res.e2_phi_gev_cm2_s_sr, rtol=1e-10
    )
    np.testing.assert_allclose(
        np.trapezoid(res.d_e2phi_dz, z_grid, axis=1), res.e2_phi_gev_cm2_s_sr, rtol=1e-10
    )
    # Check d(E^2 Phi)/dlog10(z) integrated over log10(z) matches z > 0 integral
    pos = z_grid > 0.0
    int_logz = np.trapezoid(res.d_e2phi_dlog_z[:, pos], np.log10(z_grid[pos]), axis=1)
    int_linz = np.trapezoid(res.d_e2phi_dz[:, pos], z_grid[pos], axis=1)
    np.testing.assert_allclose(int_logz, int_linz, rtol=3e-3)
    # On a log-spaced z grid, log10(z) quadrature matches linear z to <1e-4
    z_log = np.geomspace(0.02, 3.0, 241)
    rho_log = np.full((z_log.size, x_grid.size, u_grid.size), rho0)
    res_log = integrate_diffuse_background(
        e_obs, z_log, x_grid, u_grid, rho_log, eps_src, sed, f_ct=f_ct
    )
    np.testing.assert_allclose(
        np.trapezoid(res_log.d_e2phi_dlog_z, np.log10(z_log), axis=1),
        res_log.e2_phi_gev_cm2_s_sr,
        rtol=2e-4,
    )


def test_domain_cut_preserves_weight_and_mode_recovery() -> None:
    """Restricting log_lambda_limits must reduce flux (never renormalize rho) and recover modes."""
    z_grid = np.linspace(0.0, 3.0, 61)
    x_grid = np.linspace(42.0, 45.0, 31)
    u_grid = np.linspace(-3.0, 1.0, 41)
    eps_src = np.geomspace(1.0e2, 1.0e7, 40)
    e_obs = np.array([1.0e4, 1.0e5])

    # Place peaked population at z=1.0, x=43.5, u=-1.0
    rho = (
        1.0e-5
        * np.exp(-0.5 * ((np.log10(np.maximum(z_grid, 1e-4)) - 0.0) / 0.2) ** 2)[:, None, None]
        * np.exp(-0.5 * ((x_grid - 43.5) / 0.3) ** 2)[None, :, None]
        * np.exp(-0.5 * ((u_grid + 1.0) / 0.3) ** 2)[None, None, :]
    )
    rho[0] = 0.0  # avoid z=0 singularity in log10 z test
    sed = np.full((x_grid.size, u_grid.size, eps_src.size), 1.0e42)

    res_full = integrate_diffuse_background(e_obs, z_grid, x_grid, u_grid, rho, eps_src, sed)
    res_cut = integrate_diffuse_background(
        e_obs, z_grid, x_grid, u_grid, rho, eps_src, sed, log_lambda_limits=(-1.0, 1.0)
    )
    # Cutting at the Gaussian median must halve the flux (not renormalize it!)
    np.testing.assert_allclose(
        res_cut.e2_phi_gev_cm2_s_sr / res_full.e2_phi_gev_cm2_s_sr, 0.5, rtol=0.05
    )
    # Active marginal integrates to exact total without any external mask
    np.testing.assert_allclose(
        np.trapezoid(res_cut.d_e2phi_dlog_lambda_active, res_cut.log_lambda_active, axis=1),
        res_cut.e2_phi_gev_cm2_s_sr,
        rtol=1e-12,
    )

    # Non-grid-aligned limits on a constant integrand must recover exact (b - a) width
    rho_const = np.ones_like(rho)
    res_nonaligned = integrate_diffuse_background(
        e_obs,
        z_grid,
        x_grid,
        u_grid,
        rho_const,
        eps_src,
        sed,
        log_lx_limits=(42.13, 44.77),
        log_lambda_limits=(-2.37, 0.41),
    )
    res_ref_full = integrate_diffuse_background(
        e_obs, z_grid, x_grid, u_grid, rho_const, eps_src, sed
    )
    expected_frac = ((44.77 - 42.13) / (45.0 - 42.0)) * ((0.41 - (-2.37)) / (1.0 - (-3.0)))
    np.testing.assert_allclose(
        res_nonaligned.e2_phi_gev_cm2_s_sr / res_ref_full.e2_phi_gev_cm2_s_sr,
        expected_frac,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        np.trapezoid(
            res_nonaligned.d_e2phi_dlog_lambda_active, res_nonaligned.log_lambda_active, axis=1
        ),
        res_nonaligned.e2_phi_gev_cm2_s_sr,
        rtol=1e-12,
    )

    eff = effective_population_contributors(res_full, z_grid=z_grid)
    assert np.isclose(np.log10(eff["lambda_eff"][0]), -1.0, atol=0.05)
    assert np.isclose(np.log10(eff["lx_eff"][0]), 43.5, atol=0.05)
    # Peak in d/dlog10(z) sits slightly below 1.0 due to 1/[h(z)(1+z)^2]
    assert 0.5 < eff["z_eff"][0] < 1.1
