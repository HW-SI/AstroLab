"""Unit tests for astrolab.faraday_spectropolarimetry."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from astrolab.faraday_spectropolarimetry import (
    C_SI,
    QUComponent,
    evaluate_qu_model,
    faraday_thin_qu,
    fit_qu_model,
    flag_stokes_rfi_channels,
    frequency_to_lambda_sq,
    gaussian_qu_log_likelihood,
    hales_sigma_qu,
    power_law_qu,
    ricean_debias_linear_pol,
    rm_clean_1d,
    rm_synthesis,
    rm_synthesis_metrics,
    super_gaussian_characteristic_fn,
    super_gaussian_containment_width,
    super_gaussian_norm,
    super_gaussian_pdf,
    super_gaussian_thick_qu,
    wrap_pol_angle,
)


def test_ricean_debias_and_hales_noise() -> None:
    sq = np.array([1.0, 2.0])
    su = np.array([2.0, 1.0])
    sig = hales_sigma_qu(sq, su)
    expected = np.array([np.sqrt(0.2 * 1.0 + 0.8 * 4.0), np.sqrt(0.8 * 4.0 + 0.2 * 1.0)])
    np.testing.assert_allclose(sig, expected, rtol=1e-13)

    p0_chan, psi, _ = ricean_debias_linear_pol(np.array([3.0, 0.1]), np.array([4.0, 0.1]), sq, su)
    np.testing.assert_allclose(p0_chan[0], np.sqrt(25.0 - expected[0] ** 2), rtol=1e-13)
    assert p0_chan[1] == 0.0
    np.testing.assert_allclose(psi[0], 0.5 * np.arctan2(4.0, 3.0), rtol=1e-13)

    p0_peak, _, _ = ricean_debias_linear_pol(
        np.array([5.0]), np.array([0.0]), np.array([1.0]), np.array([1.0]), rm_synthesis_peak=True
    )
    np.testing.assert_allclose(p0_peak, np.array([np.sqrt(25.0 - 2.3)]), rtol=1e-13)


def test_super_gaussian_normalization_and_exact_characteristic_limits() -> None:
    sigma_phi = 25.0
    for n_val in (1.0, 2.0, 4.6, 10.0, 50.0, 200.0):
        # Check unit integral of super_gaussian_pdf (use +/- inf for heavy N=1 Laplace tail)
        lo = (
            -np.inf
            if n_val < 1.5
            else 12.0
            - max(8.0 * sigma_phi, 1.5 * float(super_gaussian_containment_width(sigma_phi, n_val)))
        )
        hi = (
            np.inf
            if n_val < 1.5
            else 12.0
            + max(8.0 * sigma_phi, 1.5 * float(super_gaussian_containment_width(sigma_phi, n_val)))
        )
        val, _ = quad(
            lambda x: float(super_gaussian_pdf(x, 12.0, sigma_phi, n_val)),
            lo,
            hi,
            limit=200,
        )
        assert abs(val - 1.0) < 1e-10

        # Check exact 99% containment width by direct integration
        w99 = float(super_gaussian_containment_width(sigma_phi, n_val, quantile=0.99))
        enclosed, _ = quad(
            lambda x: float(super_gaussian_pdf(x, 0.0, sigma_phi, n_val)),
            -0.5 * w99,
            0.5 * w99,
            limit=200,
        )
        assert abs(enclosed - 0.99) < 1e-10

    # Check Burn-slab limit N -> inf and large finite N = 1e5 (no float64 underflow!)
    assert super_gaussian_norm(sigma_phi, np.inf) == pytest.approx(2.0 * sigma_phi)
    assert float(
        super_gaussian_containment_width(sigma_phi, np.inf, quantile=0.99)
    ) == pytest.approx(2.0 * 0.99 * sigma_phi)
    w_large = float(super_gaussian_containment_width(sigma_phi, 1.0e5, quantile=0.99))
    assert abs(w_large - 2.0 * 0.99 * sigma_phi) < 1e-3
    # Arbitrary-q large-N accuracy (no float64 underflow at small q or precision loss near q -> 1)
    assert float(super_gaussian_containment_width(25.0, 500.0, quantile=0.1)) == pytest.approx(
        5.001176, rel=1e-5
    )
    assert float(super_gaussian_containment_width(25.0, 501.0, quantile=0.99999)) == pytest.approx(
        50.202074, rel=1e-6
    )
    # Finite large-N characteristic function matches high-precision quadrature (no premature sinc)
    assert float(super_gaussian_characteristic_fn(np.pi, 1.0e5)) == pytest.approx(
        5.77209e-6, rel=1e-4
    )

    k = np.array([0.0, 0.5, 2.0, 8.0, 25.0])
    # Exact N = 1 Laplace characteristic function: 1 / (1 + k^2)
    np.testing.assert_allclose(
        super_gaussian_characteristic_fn(k, 1.0), 1.0 / (1.0 + k**2), rtol=1e-12, atol=1e-13
    )
    # Exact N = 2 Gaussian: exp(-k^2 / 4)
    np.testing.assert_allclose(
        super_gaussian_characteristic_fn(k, 2.0), np.exp(-0.25 * k**2), rtol=1e-14
    )
    # Exact N -> inf Burn slab: sinc(k / pi)
    np.testing.assert_allclose(
        super_gaussian_characteristic_fn(k, np.inf), np.sinc(k / np.pi), rtol=1e-14
    )
    # High finite N converges smoothly to Burn slab
    np.testing.assert_allclose(
        super_gaussian_characteristic_fn(k, 2000.0), np.sinc(k / np.pi), atol=5e-4
    )

    # Check exact Fourier pair for intermediate N = 4.6 against scipy.integrate.quad
    lam2 = np.array([0.035, 0.070, 0.110])
    p_mod = super_gaussian_thick_qu(lam2, 0.036, -0.5, 52.6, 33.8, 4.6)
    for l2, val_num in zip(lam2, p_mod):
        re_q, _ = quad(
            lambda phi: float(super_gaussian_pdf(phi, 52.6, 33.8, 4.6))
            * 0.036
            * np.cos(2.0 * (-0.5 + phi * l2)),
            52.6 - 250.0,
            52.6 + 250.0,
            limit=300,
        )
        im_q, _ = quad(
            lambda phi: float(super_gaussian_pdf(phi, 52.6, 33.8, 4.6))
            * 0.036
            * np.sin(2.0 * (-0.5 + phi * l2)),
            52.6 - 250.0,
            52.6 + 250.0,
            limit=300,
        )
        assert abs(val_num - complex(re_q, im_q)) < 1e-12


def test_power_law_qu_frequency_convention() -> None:
    freqs = np.array([0.9e9, 1.28e9, 1.65e9])
    lam2 = frequency_to_lambda_sq(freqs)
    beta = 2.0
    p = power_law_qu(lam2, p0=0.05, psi0_rad=0.2, phi_rm_rad_m2=-5.0, beta=beta)
    # |p(nu)| = p0 * (nu / 1.28 GHz)^beta
    np.testing.assert_allclose(np.abs(p), 0.05 * (freqs / 1.28e9) ** beta, rtol=1e-13)


def test_rm_synthesis_and_clean_single_thin_component() -> None:
    freqs = np.linspace(0.89e9, 1.67e9, 250)
    lam2 = frequency_to_lambda_sq(freqs)
    metrics = rm_synthesis_metrics(lam2)
    # MeerKAT L-band canonical RC23 metrics (~14-16 and ~24-27 rad m^-2)
    assert 12.0 < metrics.fwhm_rmsf_rc23_rad_m2 < 18.0
    assert 20.0 < metrics.max_scale_rc23_rad_m2 < 30.0

    p0_true = 0.06
    psi0_true = np.deg2rad(22.0)
    phi_true = -14.0
    p_true = faraday_thin_qu(lam2, p0_true, psi0_true, phi_true)
    sigma = np.full_like(lam2, 1e-4)
    phi_grid = np.linspace(-200.0, 200.0, 801)
    rm_res = rm_synthesis(
        lam2, p_true.real, p_true.imag, sigma, sigma, phi_grid, lambda_sq_0_m2=0.0
    )
    clean = rm_clean_1d(
        rm_res.phi_grid_rad_m2,
        rm_res.fdf_dirty,
        rm_res.phi_rmsf_rad_m2,
        rm_res.rmsf,
        cutoff=3.0 * rm_res.sigma_fdf,
        cutoff_blind=7.0 * rm_res.sigma_fdf,
        gain=0.1,
        max_iter=1500,
    )
    # Restoring FWHM at lambda_0^2 = 0 uses Re(RMSF) main lobe (~14-16 rad m^-2, matching RC23)
    assert 12.0 < clean.fwhm_restoring_rad_m2 < 18.0
    peak_idx = int(np.argmax(np.abs(clean.fdf_clean)))
    assert abs(clean.phi_grid_rad_m2[peak_idx] - phi_true) <= 0.5
    assert abs(np.abs(clean.fdf_clean[peak_idx]) - p0_true) < 2e-3
    psi_rec = float(wrap_pol_angle(0.5 * np.angle(clean.fdf_clean[peak_idx])))
    assert abs(psi_rec - psi0_true) < np.deg2rad(1.0)
    assert abs(clean.mean_phi_rad_m2 - phi_true) < 1.0
    assert clean.second_moment_rad2_m4 < 2.0


def test_fit_qu_model_synthetic_st_injection_recovery() -> None:
    rng = np.random.default_rng(1234)
    freqs = np.linspace(0.90e9, 1.65e9, 220)
    lam2 = frequency_to_lambda_sq(freqs)
    truth = (
        QUComponent(kind="S", p0=0.025, psi0_rad=np.deg2rad(-15.0), phi_rm_rad_m2=-5.0),
        QUComponent(
            kind="T",
            p0=0.040,
            psi0_rad=np.deg2rad(45.0),
            phi_rm_rad_m2=55.0,
            sigma_phi_rad_m2=28.0,
            shape_n=5.0,
        ),
    )
    p_clean = evaluate_qu_model(lam2, truth)
    sig = np.full_like(lam2, 4e-4)
    q_obs = p_clean.real + rng.normal(0.0, sig)
    u_obs = p_clean.imag + rng.normal(0.0, sig)

    fit_s = fit_qu_model(lam2, q_obs, u_obs, sig, sig, "S", n_random_starts=4, seed=7)
    fit_st = fit_qu_model(
        lam2,
        q_obs,
        u_obs,
        sig,
        sig,
        "ST",
        first_s_phi_bounds_rad_m2=(-15.0, 5.0),
        initial_seeds=[truth],
        n_random_starts=4,
        seed=7,
    )
    assert fit_st.success
    assert fit_st.reduced_chi2 < 1.3
    assert fit_s.chi2 - fit_st.chi2 > 500.0
    assert fit_st.laplace_log_evidence > fit_s.laplace_log_evidence + 100.0
    s_rec, t_rec = fit_st.components
    assert abs(s_rec.p0 - 0.025) < 2e-3
    assert abs(s_rec.phi_rm_rad_m2 - (-5.0)) < 1.0
    assert abs(t_rec.p0 - 0.040) < 5e-3
    assert abs(t_rec.phi_rm_rad_m2 - 55.0) < 2.0
    assert abs((t_rec.sigma_phi_rad_m2 or 0.0) - 28.0) < 2.5

    # Blind unseeded ST recovery (no truth seed!) + strict radial disk bound p0 <= max_p0
    fit_st_blind = fit_qu_model(
        lam2,
        q_obs,
        u_obs,
        sig,
        sig,
        "ST",
        first_s_phi_bounds_rad_m2=(-15.0, 5.0),
        max_p0=0.25,
        n_random_starts=10,
        seed=99,
    )
    assert fit_st_blind.success
    assert fit_st_blind.reduced_chi2 < 1.35
    assert all(c.p0 <= 0.25 + 1e-12 for c in fit_st_blind.components)
    assert abs(fit_st_blind.components[1].phi_rm_rad_m2 - 55.0) < 3.0

    ll_chk, chi2_chk = gaussian_qu_log_likelihood(
        q_obs, u_obs, fit_st.model_q, fit_st.model_u, sig, sig
    )
    assert ll_chk == pytest.approx(fit_st.log_likelihood, rel=1e-13)
    assert chi2_chk == pytest.approx(fit_st.chi2, rel=1e-13)


def test_flag_stokes_rfi_channels_and_validation() -> None:
    freqs = np.linspace(0.90e9, 1.65e9, 200)
    stokes_i = 0.1 * (freqs / 1.28e9) ** (-0.3)
    stokes_q = 0.005 * stokes_i
    stokes_u = -0.003 * stokes_i
    err = np.full_like(freqs, 1e-4)
    # Inject a corrupted outlier spike outside RFI bands
    stokes_q[10] = 0.5
    keep, info = flag_stokes_rfi_channels(freqs, stokes_i, stokes_q, stokes_u, err, err, err)
    assert not keep[10]
    assert info["n_rfi_band"] > 0
    assert info["n_kept"] == int(np.sum(keep))
    assert info["n_kept"] > 80

    with pytest.raises(ValueError):
        super_gaussian_norm(-1.0, 2.0)
    with pytest.raises(ValueError):
        super_gaussian_norm(10.0, 0.5)
    with pytest.raises(ValueError):
        super_gaussian_containment_width(10.0, 2.0, quantile=1.0)
    with pytest.raises(ValueError):
        frequency_to_lambda_sq(np.array([1e9, -1.0]))
    with pytest.raises(ValueError):
        hales_sigma_qu(np.array([np.nan]), np.array([1.0]))
    assert C_SI == pytest.approx(299_792_458.0)


def test_super_gaussian_bin_average_and_high_n_fourier_precision() -> None:
    from astrolab.faraday_spectropolarimetry import super_gaussian_bin_average

    # Exact sub-pixel flux conservation for narrow Burn-like super-Gaussian (sigma=0.1, N=50)
    for n_pts in (401, 801):
        phi = np.linspace(-250.0, 250.0, n_pts)
        dphi = float(phi[1] - phi[0])
        for phi_rm in (0.0, 0.16, -117.0294324):
            g_bar = super_gaussian_bin_average(phi, phi_rm, 0.1, 50.0)
            assert np.all(g_bar >= 0.0)
            assert float(np.sum(g_bar) * dphi) == pytest.approx(1.0, abs=1e-12)

    # Smooth convergence to Burn slab at very large N without underflow/overflow
    phi_slab = np.linspace(-100.0, 100.0, 401)
    g_inf = super_gaussian_bin_average(phi_slab, 0.37, 10.0, np.inf)
    g_big = super_gaussian_bin_average(phi_slab, 0.37, 10.0, 1000.0)
    assert float(np.sum(g_inf) * (phi_slab[1] - phi_slab[0])) == pytest.approx(1.0, abs=1e-12)
    assert np.max(np.abs(g_big - g_inf)) < 5e-4

    # High-N Fourier normalization F_N(0) == 1 to < 1e-12 across N = 500..1e5
    for n_val in (500.0, 1000.0, 2000.0, 1.0e5):
        f0 = float(super_gaussian_characteristic_fn(0.0, n_val))
        assert abs(f0 - 1.0) < 1e-12
