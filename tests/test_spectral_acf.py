"""Independent unit tests for `astrolab.spectral_acf`."""

from __future__ import annotations

import numpy as np
import pytest

from astrolab.spectral_acf import (
    LorentzianFit,
    estimate_acf_hwhm,
    fit_single_lorentzian,
    fit_two_lorentzians,
    lorentzian_mixture,
    masked_spectral_acf,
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


def test_lorentzian_mixture_half_power_and_superposition() -> None:
    u = np.array([0.0, 2.0e3, 4.0e3])
    one = lorentzian_mixture(u, [2.0e3], [0.9], offset=0.05)
    assert np.allclose(one, [0.81 + 0.05, 0.405 + 0.05, 0.162 + 0.05], rtol=1e-14, atol=0.0)
    two = lorentzian_mixture(u, [2.0e3, 5.0e4], [0.9, 0.5])
    parts = lorentzian_mixture(u, [2.0e3], [0.9]) + lorentzian_mixture(u, [5.0e4], [0.5])
    assert np.allclose(two, parts, rtol=1e-15, atol=0.0)


def test_estimate_acf_hwhm_crossing_clip_and_fallback() -> None:
    lags = np.arange(1, 401, dtype=np.float64) * 1.0e3
    acf = lorentzian_mixture(lags, [37.5e3], [1.0])
    # First sample with ACF <= peak/2 lies at the first lag >= gamma (peak taken at lag 1 kHz).
    g0 = estimate_acf_hwhm(lags, acf, fallback_hz=75.0e3, clip_hz=(5.0e3, 3.5e5))
    assert g0 == 38.0e3
    assert estimate_acf_hwhm(lags, acf, fallback_hz=75.0e3, clip_hz=(5.0e3, 2.0e4)) == 2.0e4
    # Non-positive peak and no half-max crossing both clip fallback consistently to clip_hz.
    assert estimate_acf_hwhm(lags, -acf, fallback_hz=75.0e3, clip_hz=(5.0e3, 3.0e4)) == 3.0e4
    flat = np.ones_like(lags)
    assert estimate_acf_hwhm(lags, flat, fallback_hz=75.0e3, clip_hz=(5.0e3, 3.0e4)) == 3.0e4


def test_lorentzian_fits_recover_noise_free_models_and_reject_nan() -> None:
    lags = np.arange(1, 601, dtype=np.float64) * 762.939453125
    acf1 = lorentzian_mixture(lags, [42.0e3], [0.85], offset=0.02)
    acf1[[10, 50]] = np.nan  # Non-finite lags are dropped, not filled.
    fit1 = fit_single_lorentzian(
        lags, acf1, ([1.0e3, 0.05, -0.3], [1.5e6, 2.0, 0.3]), 75.0e3, (5.0e3, 3.5e5)
    )
    assert isinstance(fit1, LorentzianFit)
    assert fit1.success and not fit1.hit_bound
    assert np.isclose(fit1.hwhms_hz[0], 42.0e3, rtol=1e-6, atol=0.0)
    assert np.isclose(fit1.modulations[0], 0.85, rtol=1e-6, atol=0.0)
    assert np.isclose(fit1.offset, 0.02, rtol=0.0, atol=1e-7)

    acf2 = lorentzian_mixture(lags, [3.2e3, 60.0e3], [1.1, 0.78], offset=-0.01)
    # Initial guess deliberately lists the broad component first: output is HWHM-sorted.
    fit2 = fit_two_lorentzians(
        lags,
        acf2,
        p0=(5.0e4, 4.0e3, 0.75, 1.15, 0.0),
        bounds=([0.5e3, 0.5e3, 0.1, 0.1, -0.3], [4.0e5, 4.0e5, 2.5, 2.5, 0.3]),
    )
    assert fit2.success
    assert np.allclose(fit2.hwhms_hz, [3.2e3, 60.0e3], rtol=1e-4, atol=0.0)
    assert np.allclose(fit2.modulations, [1.1, 0.78], rtol=1e-4, atol=0.0)
    assert np.isclose(fit2.offset, -0.01, rtol=0.0, atol=1e-5)

    nan_acf = np.full(20, np.nan)
    bounds3 = ([1.0, 0.0, -1.0], [1e6, 2.0, 1.0])
    with pytest.raises(ValueError):
        fit_single_lorentzian(lags[:20], nan_acf, bounds3, 1e3, (1.0, 1e5))
    with pytest.raises(ValueError):
        fit_two_lorentzians(lags[:20], nan_acf, (1.0, 2.0, 1.0, 1.0, 0.0), ([0] * 5, [9] * 5))


def test_masked_acf_validation_errors() -> None:
    with pytest.raises(ValueError):
        masked_spectral_acf(np.array([1.0, 1.0]), 1.0, off_mean=1.0)
    with pytest.raises(ValueError):
        masked_spectral_acf(np.array([1.0, 2.0, 3.0]), 1.0, mask=np.array([1.0, np.nan, 1.0]))
    with pytest.raises(ValueError):
        masked_spectral_acf(np.array([1.0, 2.0, 3.0]), 1.0, mask=np.array([1.0, 2.0, 1.0]))
    with pytest.raises(ValueError):
        lorentzian_mixture(np.zeros(3), [1.0, 2.0], [0.5])
