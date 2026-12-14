"""Thin-screen scintillation lensing physics and finite-source decoherence.

All public functions follow strict SI units (`Hz`, `m`, `s`, `rad`) with exported
astrophysical conversion constants. Contains no source-specific constants.
Masked spectral ACF estimation and Lorentzian ACF fitting live in
`astrolab.spectral_acf`.

Key capabilities:
- Scattering delay <-> decorrelation bandwidth conversion (`delay_from_bandwidth`).
- Two-screen thin-lens Euclidean and endpoint geometry (`two_screen_geometry`),
  coherence vs. illuminated cone scales, and mutual partial-resolution modulation.
- Thin-screen lens resolution (`screen_resolution_scale`), forward/inverse
  finite-source decoherence (`finite_source_modulation`, `invert_source_size_from_modulation`)
  for 2D isotropic screens and 1D anisotropic sheets, resolved scintillation
  bandwidth scaling, and finite-channel top-hat averaging attenuation.
- Causal exponential-delay complex-Gaussian scintillated spectrum synthesis
  (`simulate_scintillated_spectrum`) with optional multi-patch incoherent averaging.
"""

from __future__ import annotations

import astropy.constants as const
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.fft import next_fast_len

FloatArray = NDArray[np.float64]

# Physical constants and exact conversion factors to SI.
C_SI: float = float(const.c.si.value)
KM_TO_M: float = 1.0e3
PC_TO_M: float = float(const.pc.si.value)
KPC_TO_M: float = 1.0e3 * PC_TO_M
MPC_TO_M: float = 1.0e6 * PC_TO_M
KHZ_TO_HZ: float = 1.0e3
MHZ_TO_HZ: float = 1.0e6
GHZ_TO_HZ: float = 1.0e9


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


def delay_from_bandwidth(bandwidth_hz: ArrayLike, c1: float = 1.0) -> FloatArray:
    """Convert decorrelation bandwidth `B` (Hz) to scattering delay `tau = C_1 / (2 pi B)` (s)."""
    bw = _positive_array(bandwidth_hz, "bandwidth_hz")
    c_val = _positive_scalar(c1, "c1")
    return c_val / (2.0 * np.pi * bw)


def bandwidth_from_delay(delay_s: ArrayLike, c1: float = 1.0) -> FloatArray:
    """Convert scattering delay `tau` (s) to decorrelation bandwidth `B = C_1 / (2 pi tau)` (Hz)."""
    tau = _positive_array(delay_s, "delay_s")
    c_val = _positive_scalar(c1, "c1")
    return c_val / (2.0 * np.pi * tau)


def two_screen_geometry(
    distance_m: float,
    d_earth_s1_m: ArrayLike,
    d_s2_source_m: ArrayLike,
    nu_hz: ArrayLike,
    bw1_hz: ArrayLike,
    bw2_hz: ArrayLike,
    c1: float = 1.0,
    c2: float = 1.0,
) -> dict[str, FloatArray]:
    """Compute exact Euclidean and near-endpoint two-screen scintillation lensing geometry.

    Screen 1 lies at distance `x_1 = d_earth_s1_m` from Earth (`y_1 = D - x_1` from source).
    Screen 2 lies at distance `y_2 = d_s2_source_m` from the source (`x_2 = D - y_2` from Earth).
    Requires strict ordering `0 < x_1 < x_2 < D` (equivalently `x_1 + y_2 < D`).

    Returns SI arrays:
    - `tau1_s`, `tau2_s`: inferred scattering delays `C_i / (2 pi B_i)`.
    - `l_c_m`: mutual coherence scale at screen 1 produced by screen 2's angular broadening.
    - `l_cone_m`: illuminated scattering cone radius at screen 1.
    - `product_ceiling_m2`: endpoint product ceiling `P = D^2 B_1 B_2 / (C_1 C_2 nu^2)`.
    - `l_eff_sq_m2`: exact finite-distance `L_eff^2 = x_1 y_1 y_2 / x_2` (`-> x_1 y_2` near ends).
    - `resolution_ratio`: `l_cone / l_c = L_eff / sqrt(P)` (`<= 1` required for unresolved screens).
    - `two_screen_modulation`: partial mutual-resolution modulation `m_2` (Nimmo et al. Eq. 24).
    """
    d_tot = _positive_scalar(distance_m, "distance_m")
    g = _positive_array(d_earth_s1_m, "d_earth_s1_m")
    h = _positive_array(d_s2_source_m, "d_s2_source_m")
    nu = _positive_array(nu_hz, "nu_hz")
    b1 = _positive_array(bw1_hz, "bw1_hz")
    b2 = _positive_array(bw2_hz, "bw2_hz")
    c1_val = _positive_scalar(c1, "c1")
    c2_val = _positive_scalar(c2, "c2")

    g, h, nu, b1, b2 = np.broadcast_arrays(g, h, nu, b1, b2)
    s_sep = d_tot - g - h
    if np.any(s_sep <= 0.0):
        raise ValueError("screens must satisfy 0 < d_earth_s1_m + d_s2_source_m < distance_m")

    x1 = g
    y1 = d_tot - g
    x2 = d_tot - h
    y2 = h

    tau1 = delay_from_bandwidth(b1, c1=c1_val)
    tau2 = delay_from_bandwidth(b2, c1=c2_val)
    lam = C_SI / nu

    l_c = (lam / (2.0 * np.pi)) * np.sqrt((d_tot * x2) / (tau2 * C_SI * y2))
    l_cone = np.sqrt((tau1 * C_SI * y1 * x1) / d_tot)
    p_ceil = (d_tot * d_tot * b1 * b2) / (c1_val * c2_val * nu * nu)
    l_eff_sq = (x1 * y1 * y2) / x2
    res_ratio = l_cone / l_c

    # Nimmo et al. Eq. (24): m_2 = [1 + (nu / s)^2 * 8 h g / (B_1 B_2)]^{-1/2}
    # (for general C_1, C_2: scales with C_1 C_2).
    m_two_screen = (1.0 + ((nu / s_sep) ** 2) * (8.0 * c1_val * c2_val * h * g) / (b1 * b2)) ** (
        -0.5
    )

    return {
        "tau1_s": tau1,
        "tau2_s": tau2,
        "l_c_m": l_c,
        "l_cone_m": l_cone,
        "product_ceiling_m2": p_ceil,
        "l_eff_sq_m2": l_eff_sq,
        "resolution_ratio": res_ratio,
        "two_screen_modulation": m_two_screen,
    }


def screen_resolution_scale(
    d_s2_source_m: ArrayLike,
    nu_hz: ArrayLike,
    bw2_hz: ArrayLike,
    c2: float = 1.0,
) -> dict[str, FloatArray]:
    """Thin-screen scattering aperture `L_2`, projected coherence scale `chi_2`, and `theta_lens`.

    Follows Nimmo et al. Eqs. (18)-(21) in SI units:
        L_2 = sqrt(c h C_2 / (pi B_2)),
        chi_2 = (lambda h) / (sqrt(2) pi L_2) = (1 / nu) sqrt(c h B_2 / (2 pi C_2)),
        theta_lens = chi_2 / h.
    """
    h = _positive_array(d_s2_source_m, "d_s2_source_m")
    nu = _positive_array(nu_hz, "nu_hz")
    b2 = _positive_array(bw2_hz, "bw2_hz")
    c2_val = _positive_scalar(c2, "c2")
    h, nu, b2 = np.broadcast_arrays(h, nu, b2)

    l2 = np.sqrt((C_SI * h * c2_val) / (np.pi * b2))
    chi2 = (1.0 / nu) * np.sqrt((C_SI * h * b2) / (2.0 * np.pi * c2_val))
    theta_lens = chi2 / h
    return {"aperture_m": l2, "coherence_scale_m": chi2, "theta_lens_rad": theta_lens}


def finite_source_modulation(
    source_size_m: ArrayLike,
    coherence_scale_m: ArrayLike,
    ndim: int = 2,
) -> FloatArray:
    """Modulation index `m = [1 + 4 (R / chi)^2]^{-ndim / 4}` for Gaussian source & coherence.

    `ndim = 2` corresponds to an isotropic 2D thin screen (Nimmo et al. Eq. 22);
    `ndim = 1` corresponds to a 1D filamentary/anisotropic plasma sheet.
    """
    r_arr = np.asarray(source_size_m, dtype=np.float64)
    if r_arr.size == 0 or not np.all(np.isfinite(r_arr)) or np.any(r_arr < 0.0):
        raise ValueError("source_size_m must be finite and non-negative")
    chi = _positive_array(coherence_scale_m, "coherence_scale_m")
    if ndim not in (1, 2):
        raise ValueError("ndim must be 1 (1D sheet) or 2 (2D isotropic screen)")
    r_arr, chi = np.broadcast_arrays(r_arr, chi)
    return (1.0 + 4.0 * ((r_arr / chi) ** 2)) ** (-0.25 * ndim)


def invert_source_size_from_modulation(
    modulation: ArrayLike,
    coherence_scale_m: ArrayLike,
    ndim: int = 2,
) -> FloatArray:
    """Invert modulation index `m in (0, 1]` to transverse source scale `R` (m).

    Evaluates `R = (chi / 2) * sqrt(m^(-4 / ndim) - 1)`. Explicitly rejects
    non-physical `m <= 0` or `m > 1` rather than clipping.
    """
    m_arr = np.asarray(modulation, dtype=np.float64)
    if (
        m_arr.size == 0
        or not np.all(np.isfinite(m_arr))
        or np.any(m_arr <= 0.0)
        or np.any(m_arr > 1.0)
    ):
        raise ValueError("modulation must lie in (0, 1] for finite-source inversion")
    chi = _positive_array(coherence_scale_m, "coherence_scale_m")
    if ndim not in (1, 2):
        raise ValueError("ndim must be 1 or 2")
    m_arr, chi = np.broadcast_arrays(m_arr, chi)
    return 0.5 * chi * np.sqrt(np.maximum(m_arr ** (-4.0 / ndim) - 1.0, 0.0))


def resolved_scintillation_bandwidth(
    intrinsic_bw_hz: ArrayLike,
    sigma_res: ArrayLike,
) -> FloatArray:
    """Broadened scintillation bandwidth `nu_scint = B_0 * sqrt(1 + 4 sigma_1^2)` (Eq. 25)."""
    b0 = _positive_array(intrinsic_bw_hz, "intrinsic_bw_hz")
    sig = np.asarray(sigma_res, dtype=np.float64)
    if sig.size == 0 or not np.all(np.isfinite(sig)) or np.any(sig < 0.0):
        raise ValueError("sigma_res must be finite and non-negative")
    b0, sig = np.broadcast_arrays(b0, sig)
    return b0 * np.sqrt(1.0 + 4.0 * (sig * sig))


def channel_averaging_attenuation(channel_width_hz: ArrayLike, hwhm_hz: ArrayLike) -> FloatArray:
    """Zero-lag variance attenuation `m_ch^2(q) = 2 arctan(q)/q - ln(1 + q^2)/q^2` (`q = a/gamma`).

    Computes exact double averaging of a unit-peak Lorentzian `1 / (1 + (u/gamma)^2)`
    over a top-hat channel of width `a = channel_width_hz`, using the Taylor expansion
    `1 - q^2/6 + q^4/15` for `q < 1e-3` to avoid cancellation.
    """
    a = np.asarray(channel_width_hz, dtype=np.float64)
    if a.size == 0 or not np.all(np.isfinite(a)) or np.any(a < 0.0):
        raise ValueError("channel_width_hz must be finite and non-negative")
    gamma = _positive_array(hwhm_hz, "hwhm_hz")
    a, gamma = np.broadcast_arrays(a, gamma)
    q = a / gamma

    out = np.empty_like(q, dtype=np.float64)
    small = q < 1e-3
    qs = q[small]
    out[small] = 1.0 - (qs * qs) / 6.0 + (qs**4) / 15.0
    ql = q[~small]
    q2 = ql * ql
    out[~small] = 2.0 * np.arctan(ql) / ql - np.log1p(q2) / q2
    return out


def simulate_scintillated_spectrum(
    n_channels: int,
    df_hz: float,
    hwhm_hz: float,
    rng: np.random.Generator,
    n_patches: int = 1,
    patch_weights: ArrayLike | None = None,
    pad_factor: int = 4,
) -> FloatArray:
    """Synthesize a unit-mean strong-scintillation spectrum with exact Lorentzian ACF.

    Generates causal complex-Gaussian impulse responses `h(t) ~ CN(0, exp(-t / tau))`
    for `t >= 0` with `tau = 1 / (2 pi hwhm_hz)` and Fourier-transforms to frequency.
    Each independent patch has exponential intensity statistics (`<I> = 1`, `m = 1`)
    and exact normalized intensity covariance `1 / (1 + (u / hwhm_hz)^2)`.

    Summing `n_patches` independent patches with `patch_weights` models incoherent
    extended-source decoherence (`m = sqrt(sum w_j^2) / sum w_j`).
    """
    n = int(n_channels)
    if n < 8:
        raise ValueError("n_channels must be >= 8")
    df = _positive_scalar(df_hz, "df_hz")
    gamma = _positive_scalar(hwhm_hz, "hwhm_hz")
    k_patches = int(n_patches)
    if k_patches < 1:
        raise ValueError("n_patches must be >= 1")
    pf = int(pad_factor)
    if pf < 2:
        raise ValueError("pad_factor must be >= 2")

    if patch_weights is None:
        weights = np.full(k_patches, 1.0 / k_patches, dtype=np.float64)
    else:
        weights = np.asarray(patch_weights, dtype=np.float64)
        if (
            weights.ndim != 1
            or weights.size != k_patches
            or not np.all(np.isfinite(weights))
            or np.any(weights < 0.0)
        ):
            raise ValueError(
                "patch_weights must be a 1D finite non-negative array of length n_patches"
            )
        w_sum = float(np.sum(weights))
        if not np.isfinite(w_sum) or w_sum <= 0.0:
            raise ValueError("patch_weights must sum to a finite strictly positive value")
        weights = weights / w_sum

    tau = 1.0 / (2.0 * np.pi * gamma)
    # Two independent discretization requirements for a causal exponential delay spectrum:
    # 1. Total time span T = oversamp / df >= 12 * tau so exp(-T / tau) < 1e-5.
    # 2. FFT length M >= max(pf * oversamp * n, ceil(20 * T / tau)) so:
    #    - extracted n channels span at most 1 / pf of the FFT period (zero circular aliasing),
    #    - time step dt = T / M <= tau / 20 resolves the exponential impulse response cleanly.
    oversamp = max(1, int(np.ceil(12.0 * tau * df)))
    t_span = oversamp / df
    min_m_time = int(np.ceil(20.0 * t_span / tau))
    m_fft = int(next_fast_len(max(pf * oversamp * n, min_m_time)))
    df_sim = df / oversamp
    dt = 1.0 / (m_fft * df_sim)
    t_grid = np.arange(m_fft, dtype=np.float64) * dt

    # Causal exponential power envelope normalized so E[|E(f)|^2] == 1 at every channel.
    env_power = np.exp(-t_grid / tau)
    env_amp = np.sqrt(env_power / np.sum(env_power))

    total_intensity = np.zeros(n, dtype=np.float64)
    for w_j in weights:
        if w_j == 0.0:
            continue
        z = (rng.standard_normal(m_fft) + 1j * rng.standard_normal(m_fft)) * (
            env_amp / np.sqrt(2.0)
        )
        e_freq = np.fft.fft(z)
        # Take requested n channels spaced by oversamp (= exact df_hz).
        spec_j = np.abs(e_freq[: n * oversamp : oversamp]) ** 2
        total_intensity += w_j * spec_j

    return total_intensity
