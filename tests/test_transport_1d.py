"""Independent unit tests for `astrolab.transport_1d`."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import trapezoid

from astrolab.leptonic_radiation import (
    C_CGS,
    MEV_TO_ERG,
    PC_TO_CM,
    TEV_TO_ERG,
    YR_TO_S,
    cutoff_power_law_injection,
    finite_age_one_zone_spectrum,
    synchrotron_loss_rate,
)
from astrolab.transport_1d import (
    bernoulli_function,
    build_cooling_remap_matrix,
    convolve_profile_gaussian_bins,
    profile_spatial_moments,
    solve_advection_diffusion_cooling_1d,
)


def test_bernoulli_function_identities() -> None:
    x = np.array([-1000.0, -50.0, -1.0, -1e-6, 0.0, 1e-6, 1.0, 50.0, 1000.0])
    b_pos = bernoulli_function(x)
    b_neg = bernoulli_function(-x)
    assert np.all(b_pos >= 0.0)
    assert np.isclose(bernoulli_function(0.0), 1.0, atol=1e-15)
    assert np.allclose(b_neg - b_pos, x, rtol=1e-12, atol=1e-12)


def test_cooling_remap_column_stochastic_and_exact_shift() -> None:
    e_edges = np.geomspace(10.0 * MEV_TO_ERG, 1e3 * TEV_TO_ERG, 121)
    b_edges = synchrotron_loss_rate(e_edges, 20.0e-6)
    dt = 25.0 * YR_TO_S
    remap, outflow = build_cooling_remap_matrix(e_edges, b_edges, dt)

    col_sums = np.asarray(remap.sum(axis=0)).ravel()
    assert np.all(remap.data >= 0.0)
    assert np.all(outflow >= 0.0)
    assert np.allclose(col_sums + outflow, 1.0, atol=1e-13)

    # Exact single large-step quadratic shift on a refined log-energy grid:
    # E_0 = 100 TeV cools to E_0 / (1 + a E_0 T) without CFL restriction.
    e_fine = np.geomspace(10.0 * MEV_TO_ERG, 1e3 * TEV_TO_ERG, 481)
    b_fine = synchrotron_loss_rate(e_fine, 20.0e-6)
    a_syn = float(b_fine[-1] / (e_fine[-1] ** 2))
    e_centers = np.sqrt(e_fine[:-1] * e_fine[1:])
    i0 = int(np.argmin(np.abs(e_centers - 100.0 * TEV_TO_ERG)))
    m0 = np.zeros(e_centers.size)
    m0[i0] = 1.0
    t_big = 500.0 * YR_TO_S
    remap_big, _ = build_cooling_remap_matrix(e_fine, b_fine, t_big)
    m_big = remap_big @ m0
    e_mean_big = float(np.dot(e_centers, m_big) / np.sum(m_big))
    e_exact = e_centers[i0] / (1.0 + a_syn * e_centers[i0] * t_big)
    assert np.isclose(e_mean_big, e_exact, rtol=5e-3)


def test_pure_advection_variable_speed_and_cooling_analytic() -> None:
    # 1. Loss-free variable-speed advection: steady downstream v(z) * N(z) == q_0.
    z_edges = np.linspace(-10.0, 90.0, 201) * PC_TO_CM
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
    e_edges = np.geomspace(1.0, 100.0, 21) * TEV_TO_ERG
    v0 = 0.08 * C_CGS
    v_faces = v0 / (1.0 + np.maximum(z_edges / (30.0 * PC_TO_CM), 0.0))
    v_centers = v0 / (1.0 + np.maximum(z_centers / (30.0 * PC_TO_CM), 0.0))

    src = np.zeros((e_edges.size - 1, z_centers.size))
    j_inj = int(np.argmin(np.abs(z_centers)))
    de = np.diff(e_edges)
    q_rate = 1e30 / de  # flat dN/(dt dE) per energy bin -> total rate 1e30 per bin
    src[:, j_inj] = q_rate * de

    # Evolve long enough for steady flow across 0 < z < 40 pc (travel time ~ 2500 yr).
    res_noloss = solve_advection_diffusion_cooling_1d(
        z_edges_cm=z_edges,
        energy_edges_erg=e_edges,
        velocity_faces_cm_s=v_faces,
        diffusion_cm2_s=np.zeros(e_edges.size - 1),
        loss_rate_edges_erg_s=np.zeros_like(e_edges),
        source_rate_per_cell=src,
        total_time_s=8000.0 * YR_TO_S,
        n_steps=400,
    )
    assert res_noloss["ledger"]["relative_number_error"] < 1e-12
    # Check upwind face flux v_{j+1/2} * N_j == q_rate in steady downstream zone 5..40 pc.
    mask = (z_centers > 5.0 * PC_TO_CM) & (z_centers < 40.0 * PC_TO_CM)
    vn = v_faces[1:][mask] * res_noloss["density"][10, mask]
    assert np.allclose(vn, q_rate[10], rtol=1e-3)

    # 2. Pure advection + quadratic synchrotron cooling with variable v(z):
    # Analytic: N(E, z) = q(E_i) / [v(z) * (1 - a E tau(z))^2], E_i = E / (1 - a E tau(z)).
    e_edges_c = np.geomspace(0.5, 500.0, 91) * TEV_TO_ERG
    e_centers_c = np.sqrt(e_edges_c[:-1] * e_edges_c[1:])
    de_c = np.diff(e_edges_c)
    b_edges_c = synchrotron_loss_rate(e_edges_c, 20.0e-6)
    a_syn = float(b_edges_c[-1] / (e_edges_c[-1] ** 2))

    q_spec = cutoff_power_law_injection(
        e_centers_c, 2.0, 400.0 * TEV_TO_ERG, 1e36, 0.5 * TEV_TO_ERG
    )
    src_c = np.zeros((e_centers_c.size, z_centers.size))
    src_c[:, j_inj] = q_spec * de_c

    t_tot = 5000.0 * YR_TO_S
    res_cool = solve_advection_diffusion_cooling_1d(
        z_edges_cm=z_edges,
        energy_edges_erg=e_edges_c,
        velocity_faces_cm_s=v_faces,
        diffusion_cm2_s=np.zeros(e_centers_c.size),
        loss_rate_edges_erg_s=b_edges_c,
        source_rate_per_cell=src_c,
        total_time_s=t_tot,
        n_steps=500,
    )
    assert res_cool["ledger"]["relative_number_error"] < 1e-12

    # Compute travel time tau(z) = int_{z_inj}^z dz' / v(z') analytically for v0/(1 + z/L).
    z_inj = z_centers[j_inj]
    l_scale = 30.0 * PC_TO_CM
    z_probe = 15.0 * PC_TO_CM
    j_probe = int(np.argmin(np.abs(z_centers - z_probe)))
    zp = z_centers[j_probe]
    tau_z = ((zp - z_inj) + 0.5 * (zp**2 - z_inj**2) / l_scale) / v0

    # Test well inside causal support (E = 10 TeV -> a E tau ~ 0.25 << 1).
    i_test = int(np.argmin(np.abs(e_centers_c - 10.0 * TEV_TO_ERG)))
    e_val = e_centers_c[i_test]
    factor = 1.0 - a_syn * e_val * tau_z
    assert 0.1 < factor < 0.9
    e_init = e_val / factor
    q_init = float(
        cutoff_power_law_injection(e_init, 2.0, 400.0 * TEV_TO_ERG, 1e36, 0.5 * TEV_TO_ERG)
    )
    n_exact = q_init / (v_centers[j_probe] * (factor**2))
    n_num = float(res_cool["density"][i_test, j_probe])
    assert np.isclose(n_num, n_exact, rtol=4e-2)


def test_pure_diffusion_and_cooling_variance_analytic() -> None:
    # 1. Loss-free pure diffusion: variance grows as 2 D t.
    z_edges = np.linspace(-100.0, 100.0, 201) * PC_TO_CM
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
    e_edges = np.geomspace(1.0, 200.0, 61) * TEV_TO_ERG
    e_centers = np.sqrt(e_edges[:-1] * e_edges[1:])

    d100 = 2.3e28
    d_arr = d100 * ((e_centers / (100.0 * TEV_TO_ERG)) ** (1.0 / 3.0))
    j0 = int(np.argmin(np.abs(z_centers)))
    init_m = np.zeros((e_centers.size, z_centers.size))
    init_m[:, j0] = 1.0

    t_diff = 500.0 * YR_TO_S
    res_free = solve_advection_diffusion_cooling_1d(
        z_edges_cm=z_edges,
        energy_edges_erg=e_edges,
        velocity_faces_cm_s=np.zeros(z_edges.size),
        diffusion_cm2_s=d_arr,
        loss_rate_edges_erg_s=np.zeros_like(e_edges),
        source_rate_per_cell=np.zeros_like(init_m),
        total_time_s=t_diff,
        n_steps=200,
        initial_cell_number=init_m,
    )
    i_mid = 30
    w_z = res_free["cell_number"][i_mid]
    var_num = float(np.sum(w_z * (z_centers - z_centers[j0]) ** 2) / np.sum(w_z))
    var_exact = 2.0 * d_arr[i_mid] * t_diff
    assert np.isclose(var_num, var_exact, rtol=2e-2)

    # 2. Pure diffusion + quadratic cooling from impulsive monoenergetic packet at E_i ~ 150 TeV.
    b_edges = synchrotron_loss_rate(e_edges, 20.0e-6)
    a_syn = float(b_edges[-1] / (e_edges[-1] ** 2))
    i_src = int(np.argmin(np.abs(e_centers - 150.0 * TEV_TO_ERG)))
    e_i = float(e_centers[i_src])
    init_imp = np.zeros((e_centers.size, z_centers.size))
    init_imp[i_src, j0] = 1.0

    t_cool = 1000.0 * YR_TO_S
    res_dc = solve_advection_diffusion_cooling_1d(
        z_edges_cm=z_edges,
        energy_edges_erg=e_edges,
        velocity_faces_cm_s=np.zeros(z_edges.size),
        diffusion_cm2_s=d_arr,
        loss_rate_edges_erg_s=b_edges,
        source_rate_per_cell=np.zeros_like(init_imp),
        total_time_s=t_cool,
        n_steps=250,
        initial_cell_number=init_imp,
    )
    # Cooled energy E_f = E_i / (1 + a E_i t_cool).
    e_f = e_i / (1.0 + a_syn * e_i * t_cool)
    delta = 1.0 / 3.0
    lambda2 = (
        4.0
        * d100
        / (a_syn * ((100.0 * TEV_TO_ERG) ** delta))
        * ((e_f ** (delta - 1.0)) - (e_i ** (delta - 1.0)))
        / (1.0 - delta)
    )
    # Variance of packet integrated over its narrow energy support.
    spatial_dist = np.sum(res_dc["cell_number"], axis=0)
    var_dc_num = float(
        np.sum(spatial_dist * (z_centers - z_centers[j0]) ** 2) / np.sum(spatial_dist)
    )
    assert np.isclose(var_dc_num, 0.5 * lambda2, rtol=4e-2)


def test_spatially_integrated_pde_matches_finite_age_one_zone() -> None:
    z_edges = np.linspace(-150.0, 250.0, 161) * PC_TO_CM
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
    e_edges = np.geomspace(10.0 * MEV_TO_ERG, 4e3 * TEV_TO_ERG, 241)
    e_centers = np.sqrt(e_edges[:-1] * e_edges[1:])
    de = np.diff(e_edges)

    b_edges = synchrotron_loss_rate(e_edges, 20.0e-6)
    b_centers = synchrotron_loss_rate(e_centers, 20.0e-6)
    q_spec = cutoff_power_law_injection(
        e_centers, 2.0, 630.957 * TEV_TO_ERG, 1.287e36, 10.0 * MEV_TO_ERG
    )
    src = np.zeros((e_centers.size, z_centers.size))
    j_inj = int(np.argmin(np.abs(z_centers)))
    src[:, j_inj] = q_spec * de

    age_s = 1.0e4 * YR_TO_S
    res = solve_advection_diffusion_cooling_1d(
        z_edges_cm=z_edges,
        energy_edges_erg=e_edges,
        velocity_faces_cm_s=np.full(z_edges.size, 0.05 * C_CGS),
        diffusion_cm2_s=5e27 * ((e_centers / (100.0 * TEV_TO_ERG)) ** (1.0 / 3.0)),
        loss_rate_edges_erg_s=b_edges,
        source_rate_per_cell=src,
        total_time_s=age_s,
        n_steps=400,
    )
    ledger = res["ledger"]
    assert ledger["relative_number_error"] < 1e-11
    assert ledger["relative_energy_discrete_error"] < 1e-11
    assert ledger["relative_energy_continuous_error"] < 1e-2

    # Wide-box no-escape spatial integral of PDE matches exact 1-zone characteristic spectrum
    # to < 1% across BOTH uncooled, break, and cooled regimes thanks to 2nd-order TVD tau-remap.
    n_pde_tot = np.sum(res["cell_number"], axis=1) / de
    n_1z = finite_age_one_zone_spectrum(e_centers, q_spec, b_centers, age_s)
    band = (e_centers > 1e-2 * TEV_TO_ERG) & (e_centers < 300.0 * TEV_TO_ERG)
    assert np.allclose(n_pde_tot[band], n_1z[band], rtol=1.5e-2, atol=0.0)

    # Discriminating TVD test: quadrupling n_steps does NOT inflate cooling dissipation.
    res_fine_t = solve_advection_diffusion_cooling_1d(
        z_edges_cm=z_edges,
        energy_edges_erg=e_edges,
        velocity_faces_cm_s=np.full(z_edges.size, 0.05 * C_CGS),
        diffusion_cm2_s=5e27 * ((e_centers / (100.0 * TEV_TO_ERG)) ** (1.0 / 3.0)),
        loss_rate_edges_erg_s=b_edges,
        source_rate_per_cell=src,
        total_time_s=age_s,
        n_steps=1600,
    )
    n_pde_fine = np.sum(res_fine_t["cell_number"], axis=1) / de
    hi_band = (e_centers > 10.0 * TEV_TO_ERG) & (e_centers < 300.0 * TEV_TO_ERG)
    err_400 = float(np.max(np.abs(n_pde_tot[hi_band] / n_1z[hi_band] - 1.0)))
    err_1600 = float(np.max(np.abs(n_pde_fine[hi_band] / n_1z[hi_band] - 1.0)))
    assert err_1600 < 1e-2 and err_1600 <= err_400 + 1e-3


def test_psf_bin_convolution_conservation_and_variance_addition() -> None:
    x_edges = np.linspace(-2.0, 2.0, 401)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    dx = x_edges[1] - x_edges[0]

    # 1. Unit impulse conserves total flux to machine precision.
    imp = np.zeros_like(x_centers)
    imp[200] = 1.0 / dx
    bin_edges = np.linspace(-2.0, 2.0, 41)
    binned = convolve_profile_gaussian_bins(x_edges, imp, bin_edges, sigma_psf=0.06)
    assert np.isclose(np.sum(binned), 1.0, rtol=1e-10)

    # 2. sigma_psf == 0 exact bin integration.
    binned_zero = convolve_profile_gaussian_bins(x_edges, imp, bin_edges, sigma_psf=0.0)
    assert np.isclose(np.sum(binned_zero), 1.0, rtol=1e-12)

    # 3. Gaussian of width sigma_0 convolved with sigma_psf -> variance = sigma_0^2 + sigma_psf^2.
    mu0, sigma0, sigma_psf = 0.35, 0.08, 0.06
    gauss = np.exp(-0.5 * ((x_centers - mu0) / sigma0) ** 2) / (np.sqrt(2.0 * np.pi) * sigma0)
    fine_bins = np.linspace(-2.0, 2.0, 801)
    fine_centers = 0.5 * (fine_bins[:-1] + fine_bins[1:])
    conv_flux = convolve_profile_gaussian_bins(x_edges, gauss, fine_bins, sigma_psf)
    conv_density = conv_flux / np.diff(fine_bins)

    moments = profile_spatial_moments(
        fine_centers, conv_density, outward_sign=1.0, cell_widths=np.diff(fine_bins)
    )
    assert np.isclose(moments["total_flux"], trapezoid(gauss, x_centers), rtol=1e-4, atol=0.0)
    assert np.isclose(moments["centroid"], mu0, atol=1e-4)
    assert np.isclose(moments["std"], np.hypot(sigma0, sigma_psf), rtol=1e-3, atol=0.0)
    # For a Gaussian, peak/e occurs at sqrt(2) * sigma_total.
    assert np.isclose(
        moments["downstream_e_fold"], np.sqrt(2.0) * np.hypot(sigma0, sigma_psf), rtol=2e-2
    )
    assert moments["n_e_fold_crossings"] == 1

    # Finite-volume cell_widths test: [1, 1, 0] on unit-width cells -> total=2, centroid=1.0.
    fv_mom = profile_spatial_moments(
        np.array([0.5, 1.5, 2.5]),
        np.array([1.0, 1.0, 0.0]),
        outward_sign=1.0,
        cell_widths=np.ones(3),
    )
    assert np.isclose(fv_mom["total_flux"], 2.0, atol=1e-14)
    assert np.isclose(fv_mom["centroid"], 1.0, atol=1e-14)

    # Exact peak/e crossing must be counted once, not twice.
    exact_cross = profile_spatial_moments(
        np.array([0.0, 1.0, 2.0]), np.array([1.0, 1.0 / np.e, 0.0]), outward_sign=1.0
    )
    assert exact_cross["n_e_fold_crossings"] == 1
    assert np.isclose(exact_cross["downstream_e_fold"], 1.0, atol=1e-14)


def test_uniform_drift_pulse_mean_and_symmetric_injection() -> None:
    # Uniform speed, loss-free single pulse away from boundaries: mean == v * t.
    z_edges = np.linspace(-50.0, 100.0, 301) * PC_TO_CM
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
    e_edges = np.array([10.0, 20.0]) * TEV_TO_ERG
    v_const = 0.06 * C_CGS
    d_const = 2.0e28
    t_run = 600.0 * YR_TO_S

    # Symmetric split across z=0 face so initial centroid is strictly 0.
    init_m = np.zeros((1, z_centers.size))
    j_hi = int(np.searchsorted(z_centers, 0.0))
    j_lo = j_hi - 1
    w_hi = (0.0 - z_centers[j_lo]) / (z_centers[j_hi] - z_centers[j_lo])
    init_m[0, j_lo] = 1.0 - w_hi
    init_m[0, j_hi] = w_hi
    assert np.isclose(float(np.dot(z_centers, init_m[0])), 0.0, atol=1e-6 * PC_TO_CM)

    res = solve_advection_diffusion_cooling_1d(
        z_edges_cm=z_edges,
        energy_edges_erg=e_edges,
        velocity_faces_cm_s=np.full(z_edges.size, v_const),
        diffusion_cm2_s=np.array([d_const]),
        loss_rate_edges_erg_s=np.zeros(2),
        source_rate_per_cell=np.zeros_like(init_m),
        total_time_s=t_run,
        n_steps=200,
        initial_cell_number=init_m,
    )
    w = res["cell_number"][0]
    mean_z = float(np.dot(z_centers, w) / np.sum(w))
    assert np.isclose(mean_z, v_const * t_run, rtol=2e-3, atol=0.0)


def test_transport_validation_errors() -> None:
    with pytest.raises(ValueError):
        bernoulli_function(np.array([np.nan]))
    with pytest.raises(ValueError):
        build_cooling_remap_matrix(np.array([1.0, 2.0]), np.array([1.0, -1.0]), 1.0)
    with pytest.raises(ValueError):
        convolve_profile_gaussian_bins(
            np.array([0.0, 1.0]), np.array([1.0]), np.array([0.0, 1.0]), -0.1
        )
