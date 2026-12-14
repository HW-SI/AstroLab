"""Masked spectral autocorrelation estimation and Lorentzian ACF model fitting.

Domain-agnostic tools for any 1D uniformly sampled spectrum or series with
irregular channel masks (radio scintillation, RFI-flagged dynamic spectra,
masked power spectra, gapped time series sampled on a uniform grid).

Conventions:
- Lags are expressed in the physical unit of the sampling step passed as
  `df_hz` (Hz for radio spectra; any uniform step unit works identically).
- ACF values are dimensionless autocovariances normalized by the squared
  signal mean, so a strong-scintillation (exponential-intensity) spectrum has
  zero-lag ACF `m^2 = 1`.
- Lorentzian components `m_j^2 / [1 + (u / gamma_j)^2]` use half-width at
  half-maximum `gamma_j` in the lag unit and modulation index `m_j >= 0`.

Key capabilities:
- Exact linear (zero-padded, non-circular) FFT masked autocovariance
  (`masked_spectral_acf`) with per-lag valid pair counts.
- Lorentzian mixture model (`lorentzian_mixture`).
- Blind half-maximum HWHM initial guess (`estimate_acf_hwhm`) and bounded
  least-squares single / two-component Lorentzian + constant-baseline fits
  (`fit_single_lorentzian`, `fit_two_lorentzians`).

Failure boundaries: fits raise `ValueError` when too few finite lags remain
(no silent fallback to the initial guess); fit quality is reported through
`LorentzianFit.success` and `LorentzianFit.hit_bound` rather than clipped away.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.fft import irfft, next_fast_len, rfft
from scipy.optimize import least_squares

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class LorentzianFit:
    """Bounded least-squares Lorentzian-mixture ACF fit result.

    Attributes:
        hwhms_hz: Fitted HWHMs (lag units), sorted ascending.
        modulations: Fitted modulation indices matched to `hwhms_hz`.
        offset: Fitted constant ACF baseline (finite-band mean-subtraction bias).
        success: Optimizer converged with all-finite parameters.
        hit_bound: At least one parameter finished on an active bound.
    """

    hwhms_hz: FloatArray
    modulations: FloatArray
    offset: float
    success: bool
    hit_bound: bool


def _positive_scalar(value: float, name: str) -> float:
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive")
    return val


def _positive_array(values: ArrayLike, name: str) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must contain finite strictly positive values")
    return arr


def masked_spectral_acf(
    spectrum: ArrayLike,
    df_hz: float,
    mask: ArrayLike | None = None,
    off_mean: float = 0.0,
    max_lag_bins: int | None = None,
    include_zero_lag: bool = False,
) -> dict[str, object]:
    """Exact linear FFT masked spectral autocovariance normalized by signal mean squared.

    Computes for integer lag `k >= 0` (`u = k * df_hz`):
        A(k) = sum_i [w_i (S_i - S_bar) w_{i+k} (S_{i+k} - S_bar)]
               / [N_k * (S_bar - off_mean)^2]
    where `w_i in {0, 1}` is the channel validity mask, `S_bar` is the mean of
    valid channels, and `N_k = sum_i w_i w_{i+k}` is the valid pair count.

    Uses zero-padded real FFTs (`M = next_fast_len(2 * N - 1)`) so there is zero
    circular wrap-around. Lags with `N_k == 0` return `np.nan` with `valid[k] = False`.
    """
    spec = np.asarray(spectrum, dtype=np.float64)
    if spec.ndim != 1 or spec.size < 2:
        raise ValueError("spectrum must be a 1D array with length >= 2")
    df = _positive_scalar(df_hz, "df_hz")
    off_val = float(off_mean)
    if not np.isfinite(off_val):
        raise ValueError("off_mean must be finite")

    n = spec.size
    if mask is None:
        w = np.ones(n, dtype=np.float64)
    else:
        m_arr = np.asarray(mask)
        if m_arr.shape != (n,):
            raise ValueError("mask must match spectrum shape")
        if m_arr.dtype == np.bool_:
            w = m_arr.astype(np.float64)
        else:
            m_flt = np.asarray(m_arr, dtype=np.float64)
            if not np.all(np.isfinite(m_flt)) or not np.all((m_flt == 0.0) | (m_flt == 1.0)):
                raise ValueError("mask must be boolean or a finite binary {0, 1} array")
            w = m_flt

    valid_ch = w > 0.0
    n_valid = int(np.sum(valid_ch))
    if n_valid == 0:
        raise ValueError("mask must retain at least one valid channel")
    if not np.all(np.isfinite(spec[valid_ch])):
        raise ValueError("valid spectrum channels must be finite")

    s_bar = float(np.mean(spec[valid_ch]))
    sig_mean = s_bar - off_val
    if sig_mean == 0.0:
        raise ValueError("signal mean (valid mean - off_mean) is zero; ACF normalization undefined")

    x = np.where(valid_ch, spec - s_bar, 0.0)
    m_fft = int(next_fast_len(2 * n - 1))

    fx = rfft(x, n=m_fft)
    fw = rfft(w, n=m_fft)
    num_all = irfft(fx * np.conj(fx), n=m_fft)[:n]
    cnt_all = np.rint(irfft(fw * np.conj(fw), n=m_fft)[:n]).astype(np.int64)

    max_k = n - 1 if max_lag_bins is None else int(max_lag_bins)
    if max_k < 0 or max_k >= n:
        raise ValueError(f"max_lag_bins must be in [0, {n - 1}]")

    start_k = 0 if include_zero_lag else 1
    if start_k > max_k:
        raise ValueError("empty lag range; increase max_lag_bins or set include_zero_lag=True")

    lags_k = np.arange(start_k, max_k + 1, dtype=np.int64)
    counts = cnt_all[start_k : max_k + 1]
    numer = num_all[start_k : max_k + 1]
    valid = counts > 0

    denom = np.where(valid, counts.astype(np.float64) * (sig_mean * sig_mean), 1.0)
    acf = np.where(valid, numer / denom, np.nan)

    return {
        "lags_hz": lags_k.astype(np.float64) * df,
        "acf": acf,
        "pair_counts": counts,
        "valid": valid,
        "signal_mean": sig_mean,
    }


def lorentzian_mixture(
    lags_hz: ArrayLike,
    hwhms_hz: Sequence[float] | ArrayLike,
    modulations: Sequence[float] | ArrayLike,
    offset: float = 0.0,
) -> FloatArray:
    """Evaluate `sum_j m_j^2 / [1 + (u / gamma_j)^2] + offset` for Lorentzian ACF components."""
    u = np.asarray(lags_hz, dtype=np.float64)
    gammas = _positive_array(hwhms_hz, "hwhms_hz")
    mods = np.asarray(modulations, dtype=np.float64)
    if gammas.ndim != 1 or mods.ndim != 1 or gammas.size != mods.size:
        raise ValueError("hwhms_hz and modulations must be 1D arrays of equal length")
    if not np.all(np.isfinite(mods)) or np.any(mods < 0.0):
        raise ValueError("modulations must be finite and non-negative")
    off = float(offset)
    if not np.isfinite(off):
        raise ValueError("offset must be finite")

    out = np.full_like(u, off, dtype=np.float64)
    for g, m in zip(gammas, mods):
        out += (m * m) / (1.0 + (u / g) ** 2)
    return out


def estimate_acf_hwhm(
    lags_hz: ArrayLike,
    acf: ArrayLike,
    fallback_hz: float,
    clip_hz: tuple[float, float],
    n_peak: int = 5,
) -> float:
    """Blind HWHM initial guess from the first empirical ACF half-maximum crossing.

    The peak is the maximum of the first `n_peak` ACF samples (zero lag is
    usually excluded upstream because it carries the noise spike). Returns the
    first lag with `ACF <= peak / 2`, clipped to `clip_hz = (lo, hi)`. If the peak
    is non-finite or non-positive, or no crossing exists inside the lag window,
    `fallback_hz` is used before clipping. Inputs must already be finite.
    """
    u = np.asarray(lags_hz, dtype=np.float64)
    y = np.asarray(acf, dtype=np.float64)
    peak = float(np.max(y[: min(int(n_peak), y.size)]))
    if not np.isfinite(peak) or peak <= 0.0:
        return float(np.clip(float(fallback_hz), clip_hz[0], clip_hz[1]))
    below = np.flatnonzero(y <= 0.5 * peak)
    g0 = float(u[below[0]]) if below.size > 0 else float(fallback_hz)
    return float(np.clip(g0, clip_hz[0], clip_hz[1]))


def _finite_lags(lags_hz: ArrayLike, acf: ArrayLike, min_points: int, n_par: int):
    u_all = np.asarray(lags_hz, dtype=np.float64)
    y_all = np.asarray(acf, dtype=np.float64)
    valid = np.isfinite(y_all) & np.isfinite(u_all)
    if int(np.sum(valid)) < min_points:
        raise ValueError(f"insufficient finite ACF lags for {n_par}-parameter Lorentzian fit")
    return u_all[valid], y_all[valid]


def fit_single_lorentzian(
    lags_hz: ArrayLike,
    acf: ArrayLike,
    bounds: tuple[Sequence[float], Sequence[float]],
    guess_fallback_hz: float,
    guess_clip_hz: tuple[float, float],
    modulation_guess: float = 0.80,
    offset_guess: float = 0.0,
    max_nfev: int = 300,
    min_points: int = 8,
) -> LorentzianFit:
    """Blind bounded least-squares fit of one Lorentzian plus a constant baseline offset.

    Model: `ACF(u) = m^2 / [1 + (u / gamma)^2] + c` with parameter vector
    `(gamma [lag units], m, c)` and `bounds = (lower[3], upper[3])`. Non-finite
    lags are dropped; the HWHM initial guess comes from `estimate_acf_hwhm` on the
    finite lags. Raises `ValueError` if fewer than `min_points` finite lags remain.
    """
    u, y = _finite_lags(lags_hz, acf, min_points, 3)
    p0 = np.array(
        [estimate_acf_hwhm(u, y, guess_fallback_hz, guess_clip_hz), modulation_guess, offset_guess]
    )

    def _resid(p: np.ndarray) -> np.ndarray:
        return lorentzian_mixture(u, [p[0]], [p[1]], offset=p[2]) - y

    sol = least_squares(_resid, p0, bounds=bounds, max_nfev=max_nfev)
    return LorentzianFit(
        hwhms_hz=np.array([float(sol.x[0])]),
        modulations=np.array([float(sol.x[1])]),
        offset=float(sol.x[2]),
        success=bool(sol.success and np.all(np.isfinite(sol.x))),
        hit_bound=bool(np.any(sol.active_mask != 0)),
    )


def fit_two_lorentzians(
    lags_hz: ArrayLike,
    acf: ArrayLike,
    p0: Sequence[float],
    bounds: tuple[Sequence[float], Sequence[float]],
    max_nfev: int = 400,
    min_points: int = 12,
) -> LorentzianFit:
    """Bounded least-squares fit of two Lorentzians plus a constant baseline offset.

    Model: `ACF(u) = sum_{j=1,2} m_j^2 / [1 + (u / gamma_j)^2] + c` with parameter
    vector `(gamma_1, gamma_2, m_1, m_2, c)`; `p0` and `bounds = (lower[5], upper[5])`
    are fixed by the caller (blind, not data-tuned). Components are returned sorted by
    ascending HWHM. Raises `ValueError` if fewer than `min_points` finite lags remain.
    """
    u, y = _finite_lags(lags_hz, acf, min_points, 5)

    def _resid(p: np.ndarray) -> np.ndarray:
        return lorentzian_mixture(u, p[:2], p[2:4], offset=float(p[4])) - y

    sol = least_squares(_resid, np.asarray(p0, dtype=np.float64), bounds=bounds, max_nfev=max_nfev)
    gammas = sol.x[:2]
    mods = sol.x[2:4]
    order = np.argsort(gammas)
    return LorentzianFit(
        hwhms_hz=gammas[order],
        modulations=mods[order],
        offset=float(sol.x[4]),
        success=bool(sol.success and np.all(np.isfinite(sol.x))),
        hit_bound=bool(np.any(sol.active_mask != 0)),
    )
