"""Independent unit tests for `astrolab.scintillation`."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import dblquad, quad

from astrolab.scintillation import (
    KHZ_TO_HZ,
    KM_TO_M,
    KPC_TO_M,
    MHZ_TO_HZ,
    MPC_TO_M,
    bandwidth_from_delay,
    channel_averaging_attenuation,
    delay_from_bandwidth,
    finite_source_modulation,
    invert_source_size_from_modulation,
    lorentzian_mixture,
    masked_spectral_acf,
    resolved_scintillation_bandwidth,
    screen_resolution_scale,
    simulate_scintillated_spectrum,
    two_screen_geometry,
)


def test_masked_acf_exact_brute_force_and_invariance() -> None:
    # Hand-calculated irregular mask benchmark:
    # S = (1, 3, 9, 2), w = (1, 1, 0, 1), off_mean = 0 -> mean=2, counts=(3,1,1,1),
    # ACF = (1/6, -1/4, 0, 0).
    s = np.array([1.0, 3.0, 9.0, 2.0])
    w = np.array([1, 1, 0, 1], dtype=bool)
    res = masked_spectral_acf(s, df_hz=100.0, mask=w, off_mean=0.0, include_zero_lag=True)
    assert np.array_equal(res["pair_counts"], np.array([3, 1, 1, 1]))
    assert np.allclose(res["acf"], np.array([1.0 / 6.0, -0.25, 0.0, 0.0]), atol=1e-13, rtol=0.0)
    assert np.all(res["valid"])

    # Compare FFT against direct O(N^2) pair enumeration on random irregular mask (N=64).
    rng = np.random.default_rng(12345)
    n = 64
    spec = rng.exponential(2.5, size=n) + 1.0
    mask = rng.random(n) > 0.35
    mask[0] = True
    mask[-1] = True
    off_mean = 0.7
    fft_res = masked_spectral_acf(spec, 1e3, mask=mask, off_mean=off_mean, include_zero_lag=True)
    s_bar = float(np.mean(spec[mask]))
    sig_mean = s_bar - off_mean
    for k in range(n):
        valid_pairs = mask[: n - k] & mask[k:]
        cnt = int(np.sum(valid_pairs))
        assert int(fft_res["pair_counts"][k]) == cnt
        if cnt == 0:
            assert not bool(fft_res["valid"][k])
            assert np.isnan(fft_res["acf"][k])
        else:
            x0 = spec[: n - k][valid_pairs] - s_bar
            x1 = spec[k:][valid_pairs] - s_bar
            exact_val = float(np.sum(x0 * x1)) / (cnt * sig_mean * sig_mean)
            assert np.isclose(fft_res["acf"][k], exact_val, atol=1e-12, rtol=0.0)

    # Common additive offset to spectrum & off_mean, and multiplicative gain invariance.
    res_shift = masked_spectral_acf(
        spec + 5.0, 1e3, mask=mask, off_mean=off_mean + 5.0, include_zero_lag=True
    )
    res_gain = masked_spectral_acf(
        3.7 * spec, 1e3, mask=mask, off_mean=3.7 * off_mean, include_zero_lag=True
    )
    v = fft_res["valid"]
    assert np.allclose(res_shift["acf"][v], fft_res["acf"][v], atol=1e-12, rtol=0.0)
    assert np.allclose(res_gain["acf"][v], fft_res["acf"][v], atol=1e-12, rtol=0.0)

    # All-masked lag returns NaN & valid=False, and non-periodic end impulse has zero wrap.
    s_imp = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 10.0])
    w_gap = np.array([1, 0, 0, 0, 0, 1], dtype=bool)
    res_gap = masked_spectral_acf(s_imp, 1.0, mask=w_gap, include_zero_lag=True)
    assert not bool(res_gap["valid"][1]) and np.isnan(res_gap["acf"][1])
    assert bool(res_gap["valid"][5]) and int(res_gap["pair_counts"][5]) == 1


def test_delay_bandwidth_and_channel_averaging_quadrature() -> None:
    bw = np.array([6.0, 124.0]) * KHZ_TO_HZ
    tau = delay_from_bandwidth(bw, c1=1.0)
    assert np.allclose(bandwidth_from_delay(tau, c1=1.0), bw, rtol=1e-14, atol=0.0)
    assert np.isclose(tau[0], 26.5258238e-6, rtol=1e-6, atol=0.0)

    # Verify channel_averaging_attenuation against direct 2D double integral of Lorentzian.
    for q in (1e-4, 0.5, 2.0, 10.0):
        gamma = 1000.0
        a = q * gamma
        exact_2d, _ = dblquad(
            lambda x, y: 1.0 / (1.0 + ((x - y) / gamma) ** 2),
            0.0,
            a,
            lambda _: 0.0,
            lambda _: a,
            epsrel=1e-8,
        )
        exact_2d /= a * a
        val = float(channel_averaging_attenuation(a, gamma))
        assert np.isclose(val, exact_2d, rtol=1e-6, atol=0.0)


def test_two_screen_geometry_and_symmetry() -> None:
    d_m = 65.189 * MPC_TO_M
    g_m = 0.64 * KPC_TO_M
    h_m = 11.0 * KPC_TO_M
    nu = 600.0 * MHZ_TO_HZ
    b1 = 6.0 * KHZ_TO_HZ
    b2 = 124.0 * KHZ_TO_HZ

    geom = two_screen_geometry(d_m, g_m, h_m, nu, b1, b2, c1=1.0, c2=1.0)
    p_kpc2 = float(geom["product_ceiling_m2"]) / (KPC_TO_M**2)
    assert np.isclose(p_kpc2, 8.78251849, rtol=1e-6, atol=0.0)
    # Exact identity: (l_cone / l_c)^2 == L_eff^2 / P.
    assert np.isclose(
        float(geom["resolution_ratio"]) ** 2,
        float(geom["l_eff_sq_m2"]) / float(geom["product_ceiling_m2"]),
        rtol=1e-12,
        atol=0.0,
    )
    # Exact finite-distance factor L_eff^2 = g * h * (1 - g/D) / (1 - h/D) != g * h at large h/D.
    g_far, h_far = 0.2 * d_m, 0.5 * d_m
    geom_far = two_screen_geometry(d_m, g_far, h_far, nu, b1, b2, c1=1.0, c2=1.0)
    expected_leff_sq = g_far * h_far * (1.0 - g_far / d_m) / (1.0 - h_far / d_m)
    assert np.isclose(float(geom_far["l_eff_sq_m2"]), expected_leff_sq, rtol=1e-14, atol=0.0)
    assert not np.isclose(float(geom_far["l_eff_sq_m2"]), g_far * h_far, rtol=1e-2, atol=0.0)
    # Exact finite-distance reciprocity: L_eff^2(g, h) * L_eff^2(h, g) == (g * h)^2.
    geom_swap = two_screen_geometry(d_m, h_m, g_m, nu, b1, b2, c1=1.0, c2=1.0)
    assert np.isclose(
        float(geom["l_eff_sq_m2"]) * float(geom_swap["l_eff_sq_m2"]),
        (g_m * h_m) ** 2,
        rtol=1e-12,
        atol=0.0,
    )
    # Doubling both C_1 and C_2 divides product ceiling by 4.
    geom_c2 = two_screen_geometry(d_m, g_m, h_m, nu, b1, b2, c1=2.0, c2=2.0)
    assert np.isclose(
        float(geom_c2["product_ceiling_m2"]),
        0.25 * float(geom["product_ceiling_m2"]),
        rtol=1e-14,
        atol=0.0,
    )


def test_finite_source_decoherence_quadrature_and_inversion() -> None:
    # Verify exact 1D and 2D Gaussian source brightness decoherence integrals against formula:
    # m^2 = int int p(r) p(r') exp(-|r - r'|^2 / chi^2) dr dr' = (1 + 4 R^2 / chi^2)^(-d/2).
    chi = 1.0
    for r in (0.2, 0.5, 1.5):
        # 1D Gaussian pair difference u = r - r' ~ N(0, 2 R^2):
        # E[exp(-u^2 / chi^2)] = int N(u; 0, 2 R^2) exp(-u^2 / chi^2) du.
        val_1d, _ = quad(
            lambda u: np.exp(-0.5 * u * u / (2.0 * r * r) - (u * u) / (chi * chi))
            / np.sqrt(4.0 * np.pi * r * r),
            -20.0 * r,
            20.0 * r,
            epsrel=1e-9,
        )
        m1 = float(finite_source_modulation(r, chi, ndim=1))
        m2 = float(finite_source_modulation(r, chi, ndim=2))
        assert np.isclose(m1 * m1, val_1d, rtol=1e-6, atol=0.0)
        assert np.isclose(m2 * m2, val_1d * val_1d, rtol=1e-6, atol=0.0)
        # Exact round-trip inversion for both 1D and 2D.
        assert np.isclose(
            float(invert_source_size_from_modulation(m1, chi, ndim=1)), r, rtol=1e-12, atol=0.0
        )
        assert np.isclose(
            float(invert_source_size_from_modulation(m2, chi, ndim=2)), r, rtol=1e-12, atol=0.0
        )

    # Quantitative FRB benchmark: h = 11 kpc, nu = 600 MHz, B2 = 124 kHz, m2 = 0.78 -> 29960.45 km.
    res = screen_resolution_scale(11.0 * KPC_TO_M, 600.0 * MHZ_TO_HZ, 124.0 * KHZ_TO_HZ)
    r_km = float(invert_source_size_from_modulation(0.78, res["coherence_scale_m"])) / KM_TO_M
    assert np.isclose(r_km, 29960.45, rtol=1e-4, atol=0.0)

    # Resolved bandwidth limit: B_0 * sqrt(1 + 4 sigma^2) -> B_0 / m for 2D.
    b_res = float(resolved_scintillation_bandwidth(100.0, 0.5))
    assert np.isclose(b_res, 100.0 * np.sqrt(2.0), rtol=1e-14, atol=0.0)


def test_simulated_scintillation_statistics_and_lorentzian_acf() -> None:
    rng = np.random.default_rng(202501)
    n_ch = 32768
    df = 1.0e3  # 1 kHz channels -> 32.768 MHz band
    gamma = 120.0e3  # 120 kHz HWHM (~270 scintles)

    # 1. Single-patch strong point-source statistics & ACF shape.
    acfs = []
    means, sec_moms, tail_fracs = [], [], []
    for _ in range(16):
        spec = simulate_scintillated_spectrum(n_ch, df, gamma, rng, n_patches=1)
        means.append(float(np.mean(spec)))
        sec_moms.append(float(np.mean(spec * spec)))
        tail_fracs.append(float(np.mean(spec > 1.0)))
        res = masked_spectral_acf(spec, df, max_lag_bins=400, include_zero_lag=True)
        acfs.append(res["acf"])

    mean_acf = np.mean(acfs, axis=0)
    lags = res["lags_hz"]
    exact_lor = lorentzian_mixture(lags, [gamma], [1.0])
    assert np.isclose(np.mean(means), 1.0, rtol=3e-2, atol=0.0)
    assert np.isclose(np.mean(sec_moms), 2.0, rtol=6e-2, atol=0.0)
    assert np.isclose(np.mean(tail_fracs), np.exp(-1.0), rtol=3e-2, atol=0.0)
    # Half power at lag = gamma, 1/5 at 2 * gamma.
    i_half = int(np.argmin(np.abs(lags - gamma)))
    i_two = int(np.argmin(np.abs(lags - 2.0 * gamma)))
    assert np.isclose(mean_acf[0], 1.0, atol=0.06)
    assert np.isclose(mean_acf[i_half], 0.5, atol=0.05)
    assert np.isclose(mean_acf[i_two], 0.2, atol=0.05)
    assert np.max(np.abs(mean_acf - exact_lor)) < 0.06

    # 2. J = 4 equal incoherent patches give m = 1 / sqrt(4) = 0.5 (ACF(0) = 0.25).
    m4_vals = []
    for _ in range(16):
        spec4 = simulate_scintillated_spectrum(n_ch, df, gamma, rng, n_patches=4)
        m4_vals.append(float(np.std(spec4) / np.mean(spec4)))
    assert np.isclose(float(np.mean(m4_vals)), 0.5, atol=0.025, rtol=0.0)

    # 3. Deterministic anti-aliasing & small-N time-step check on the discrete FFT grid:
    # verify narrow HWHM (oversamp > 1) has negligible endpoint wrap and N=8 wide HWHM is accurate.
    from scipy.fft import next_fast_len

    for n_case, df_case, g_case, lag_k in ((1024, 1.0e3, 200.0, 1023), (8, 1.0e3, 12.0e3, 5)):
        tau_c = 1.0 / (2.0 * np.pi * g_case)
        ov = max(1, int(np.ceil(12.0 * tau_c * df_case)))
        t_sp = ov / df_case
        m_c = int(next_fast_len(max(4 * ov * n_case, int(np.ceil(20.0 * t_sp / tau_c)))))
        dt_c = t_sp / m_c
        q_c = np.exp(-dt_c / tau_c)
        rho_disc = ((1.0 - q_c) ** 2) / (
            1.0 - 2.0 * q_c * np.cos(2.0 * np.pi * lag_k * ov / m_c) + q_c * q_c
        )
        rho_cont = 1.0 / (1.0 + ((lag_k * df_case) / g_case) ** 2)
        assert abs(rho_disc - rho_cont) < 2e-3


def test_validation_errors() -> None:
    with pytest.raises(ValueError):
        invert_source_size_from_modulation(1.2, 1e6)
    with pytest.raises(ValueError):
        invert_source_size_from_modulation(0.0, 1e6)
    with pytest.raises(ValueError):
        two_screen_geometry(100.0, 60.0, 50.0, 600e6, 6e3, 124e3)
    with pytest.raises(ValueError):
        masked_spectral_acf(np.array([1.0, 1.0]), 1.0, off_mean=1.0)
    with pytest.raises(ValueError):
        masked_spectral_acf(np.array([1.0, 2.0, 3.0]), 1.0, mask=np.array([1.0, np.nan, 1.0]))
    with pytest.raises(ValueError):
        masked_spectral_acf(np.array([1.0, 2.0, 3.0]), 1.0, mask=np.array([1.0, 2.0, 1.0]))
    with pytest.raises(ValueError):
        simulate_scintillated_spectrum(
            64, 1e3, 10e3, np.random.default_rng(0), n_patches=1, patch_weights=[np.nan]
        )
