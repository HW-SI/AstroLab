"""Broadband radio spectropolarimetry: RM synthesis, 1D RM-CLEAN, and QU-fitting.

General-purpose primitives for analysing broadband linear polarisation spectra
``(Q(nu), U(nu))`` in wavelength-squared space ``lambda^2 = (c / nu)^2``:

- Hales et al. (2012) effective linear-polarisation noise and Ricean debiasing
  for both per-channel linear polarisation and RM-synthesis peaks.
- Transparent, opt-in RFI / spectral-outlier flagging for channelised Stokes
  ``(I, Q, U)`` spectra.
- Exact ``lambda_0^2 = 0`` Rotation Measure (RM) synthesis and Rotation Measure
  Spread Function (RMSF) with Rudnick & Cotton (2023) / Brentjens & de Bruyn
  (2005) resolution and maximum-recoverable-scale metrics.
- Complex 1D Hogbom RM-CLEAN deconvolution and signal-weighted Faraday first
  and second moments (Anderson et al. 2016; Hughes et al. 2026).
- Super-Gaussian Faraday-thick profiles ``f_T(phi)``, exact ``q``-quantile
  containment widths ``W_{rm,q}`` via inverse incomplete gamma functions, and
  overflow-safe composite Gauss-Legendre Fourier transforms ``p_T(lambda^2)``
  bridging exact Gaussian external Faraday dispersion (``N = 2``) and the exact
  Burn top-hat slab (``N -> inf``) to machine precision.
- Coherent multi-component ``S`` (Faraday-thin), ``T`` (super-Gaussian
  Faraday-thick), and ``P`` (shared-RM spectral power-law) ``QU`` forward
  models and multi-start Cartesian ``(q_0, u_0)`` weighted nonlinear least
  squares with exact Gaussian log-likelihood, AIC/BIC, and Laplace log-evidence.

Unit conventions
----------------
Frequencies are in ``Hz``, squared wavelengths in ``m^2``, Faraday depths and
widths in ``rad m^-2``, polarisation angles ``psi`` in ``rad`` (wrapped to
``[-pi/2, pi/2)``), and fractional Stokes parameters ``(q, u)`` are
dimensionless ratios ``(Q/I, U/I)``.

Failure boundaries
------------------
All input arrays must be finite and strictly positive where required
(frequencies, noise uncertainties, ``sigma_phi > 0``, ``shape_n >= 1``).
``rm_clean_1d`` requires uniform Faraday-depth grids with ``phi_rmsf`` spanning
at least the full difference range of ``phi_grid``.

References
----------
- Burn (1966), MNRAS 133, 67
- Brentjens & de Bruyn (2005), A&A 441, 1217
- Heald, Braun & Edmonds (2009), A&A 503, 409
- Hales et al. (2012), MNRAS 425, 979
- Anderson et al. (2016), ApJ 819, 100
- Rudnick & Cotton (2023), MNRAS 522, 1464
- Hughes et al. (2026), MNRAS 551, stag1283 (arXiv:2607.05182)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.special import gamma as gamma_fn
from scipy.special import gammainc, gammainccinv, gammaincinv, gammaln

__all__ = [
    "C_SI",
    "DEFAULT_NU_REF_HZ",
    "MEERKAT_L_RFI_BANDS_HZ",
    "RMSynthesisMetrics",
    "RMSynthesisResult",
    "RMCleanResult",
    "QUComponent",
    "QUFitResult",
    "frequency_to_lambda_sq",
    "hales_sigma_qu",
    "ricean_debias_linear_pol",
    "wrap_pol_angle",
    "flag_stokes_rfi_channels",
    "rm_synthesis_metrics",
    "rm_synthesis",
    "rm_clean_1d",
    "super_gaussian_norm",
    "super_gaussian_pdf",
    "super_gaussian_cdf",
    "super_gaussian_bin_average",
    "super_gaussian_containment_width",
    "super_gaussian_characteristic_fn",
    "faraday_thin_qu",
    "super_gaussian_thick_qu",
    "power_law_qu",
    "evaluate_qu_model",
    "gaussian_qu_log_likelihood",
    "fit_qu_model",
]

C_SI: float = 299_792_458.0
DEFAULT_NU_REF_HZ: float = 1.28e9

# Documented MeerKAT L-band high-occupancy satellite/mobile RFI windows
# (Hughes et al. 2026 Section 2.1.1: ~1.0-1.3 GHz and ~1.5-1.6 GHz plus GSM).
MEERKAT_L_RFI_BANDS_HZ: tuple[tuple[float, float], ...] = (
    (0.935e9, 0.960e9),
    (1.160e9, 1.300e9),
    (1.520e9, 1.620e9),
)

_GL32_X, _GL32_W = np.polynomial.legendre.leggauss(32)


@dataclass(frozen=True)
class RMSynthesisMetrics:
    """Bandwidth-set Faraday resolution and scale-sensitivity diagnostics."""

    lambda_sq_min_m2: float
    lambda_sq_max_m2: float
    delta_lambda_sq_m2: float
    median_dlambda_sq_m2: float
    fwhm_rmsf_rc23_rad_m2: float
    fwhm_rmsf_bd05_rad_m2: float
    max_scale_rc23_rad_m2: float
    max_scale_bd05_rad_m2: float
    max_rm_rad_m2: float


@dataclass(frozen=True)
class RMSynthesisResult:
    """Outputs of discrete Rotation Measure synthesis."""

    phi_grid_rad_m2: np.ndarray
    fdf_dirty: np.ndarray
    phi_rmsf_rad_m2: np.ndarray
    rmsf: np.ndarray
    weights: np.ndarray
    sigma_fdf: float
    lambda_sq_0_m2: float
    metrics: RMSynthesisMetrics


@dataclass(frozen=True)
class RMCleanResult:
    """Outputs of complex 1D Hogbom RM-CLEAN deconvolution."""

    phi_grid_rad_m2: np.ndarray
    fdf_clean: np.ndarray
    fdf_residual: np.ndarray
    clean_components: np.ndarray
    fwhm_restoring_rad_m2: float
    n_iter: int
    mean_phi_rad_m2: float
    second_moment_rad2_m4: float


@dataclass(frozen=True)
class QUComponent:
    """Single spectropolarimetric component (``S``, ``T``, or ``P``)."""

    kind: str
    p0: float
    psi0_rad: float
    phi_rm_rad_m2: float
    sigma_phi_rad_m2: float | None = None
    shape_n: float | None = None
    beta: float | None = None


@dataclass(frozen=True)
class QUFitResult:
    """Summary of a multi-component Cartesian weighted QU-fit."""

    model_spec: str
    components: tuple[QUComponent, ...]
    chi2: float
    dof: int
    reduced_chi2: float
    log_likelihood: float
    aic: float
    bic: float
    laplace_log_evidence: float
    n_params: int
    n_channels: int
    n_starts: int
    success: bool
    model_q: np.ndarray
    model_u: np.ndarray
    residual_q: np.ndarray
    residual_u: np.ndarray
    lambda_sq_ref_m2: float
    n_active_bounds: int = 0
    n_regularized_eigs: int = 0


def _as_finite_1d(name: str, values: np.ndarray | Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def _as_positive_array(name: str, values: float | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must be finite and strictly positive.")
    return arr


def frequency_to_lambda_sq(freq_hz: float | np.ndarray) -> np.ndarray:
    """Convert frequency in Hz to wavelength squared in m^2."""
    nu = _as_positive_array("freq_hz", freq_hz)
    return (C_SI / nu) ** 2


def wrap_pol_angle(psi_rad: float | np.ndarray) -> np.ndarray:
    """Wrap linear polarisation angle(s) into the canonical ``[-pi/2, pi/2)`` interval."""
    arr = np.asarray(psi_rad, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("psi_rad must be finite.")
    return ((arr + 0.5 * np.pi) % np.pi) - 0.5 * np.pi


def hales_sigma_qu(
    sigma_q: float | np.ndarray,
    sigma_u: float | np.ndarray,
) -> np.ndarray:
    """Effective linear-polarisation rms noise (Hales et al. 2012; Hughes et al. 2026 Eq. 3)."""
    sq = _as_positive_array("sigma_q", sigma_q)
    su = _as_positive_array("sigma_u", sigma_u)
    aq = np.where(sq >= su, 0.8, 0.2)
    return np.sqrt(aq * sq**2 + (1.0 - aq) * su**2)


def ricean_debias_linear_pol(
    q: float | np.ndarray,
    u: float | np.ndarray,
    sigma_q: float | np.ndarray,
    sigma_u: float | np.ndarray,
    *,
    rm_synthesis_peak: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return Ricean-debiased linear polarisation, angle ``psi`` (rad), and ``sigma_QU``.

    For per-channel spectra (``rm_synthesis_peak=False``), applies
    ``|P_0|^2 = max(|P|^2 - sigma_QU^2, 0)``. For RM-synthesis peaks
    (``rm_synthesis_peak=True``), applies the George et al. (2012) /
    Hales et al. (2012) factor ``2.3 * sigma_f^2`` (Hughes et al. 2026 Eq. 8).
    """
    q_arr = np.asarray(q, dtype=float)
    u_arr = np.asarray(u, dtype=float)
    if not (np.all(np.isfinite(q_arr)) and np.all(np.isfinite(u_arr))):
        raise ValueError("q and u must contain only finite values.")
    sigma_qu = hales_sigma_qu(sigma_q, sigma_u)
    bias_factor = 2.3 if rm_synthesis_peak else 1.0
    p_sq = q_arr**2 + u_arr**2 - bias_factor * sigma_qu**2
    p_debiased = np.sqrt(np.maximum(p_sq, 0.0))
    psi = wrap_pol_angle(0.5 * np.arctan2(u_arr, q_arr))
    return p_debiased, psi, sigma_qu


def flag_stokes_rfi_channels(
    freq_hz: np.ndarray,
    stokes_i: np.ndarray,
    stokes_q: np.ndarray,
    stokes_u: np.ndarray,
    sigma_i: np.ndarray,
    sigma_q: np.ndarray,
    sigma_u: np.ndarray,
    *,
    rfi_bands_hz: Sequence[tuple[float, float]] = MEERKAT_L_RFI_BANDS_HZ,
    noise_sigma_factor: float = 3.0,
    poly_order: int = 4,
    sigma_clip: float = 5.0,
    max_iter: int = 4,
) -> tuple[np.ndarray, dict[str, int]]:
    """Flag RFI-corrupted channels transparently following Hughes et al. (2026) Section 2.1.1.

    Marks channels that are non-finite/non-positive, lie inside known RFI bands,
    have extreme rms spikes (``> noise_sigma_factor * median``), or deviate by
    more than ``sigma_clip`` robust MAD-sigma from iterative ``poly_order``
    polynomial fits to Stokes ``I``, ``Q``, and ``U``.
    """
    freq = np.asarray(freq_hz, dtype=float)
    si = np.asarray(stokes_i, dtype=float)
    sq = np.asarray(stokes_q, dtype=float)
    su = np.asarray(stokes_u, dtype=float)
    ei = np.asarray(sigma_i, dtype=float)
    eq = np.asarray(sigma_q, dtype=float)
    eu = np.asarray(sigma_u, dtype=float)

    n = freq.size
    if any(arr.shape != (n,) for arr in (si, sq, su, ei, eq, eu)):
        raise ValueError("All Stokes and uncertainty arrays must share a 1D shape.")
    if noise_sigma_factor <= 0.0 or sigma_clip <= 0.0 or poly_order < 0 or max_iter < 0:
        raise ValueError("Invalid flagging thresholds or polynomial parameters.")

    valid = (
        np.isfinite(freq)
        & (freq > 0.0)
        & np.isfinite(si)
        & (si > 0.0)
        & np.isfinite(sq)
        & np.isfinite(su)
        & np.isfinite(ei)
        & (ei > 0.0)
        & np.isfinite(eq)
        & (eq > 0.0)
        & np.isfinite(eu)
        & (eu > 0.0)
    )
    in_rfi = np.zeros(n, dtype=bool)
    for lo, hi in rfi_bands_hz:
        in_rfi |= (freq >= lo) & (freq <= hi)

    keep = valid & (~in_rfi)
    n_after_bands = int(np.sum(keep))
    if n_after_bands == 0:
        raise ValueError("No valid channels remain after RFI band masking.")

    med_ei = float(np.median(ei[keep]))
    med_eq = float(np.median(eq[keep]))
    med_eu = float(np.median(eu[keep]))
    noise_ok = (
        (ei <= noise_sigma_factor * med_ei)
        & (eq <= noise_sigma_factor * med_eq)
        & (eu <= noise_sigma_factor * med_eu)
    )
    keep &= noise_ok
    n_after_noise = int(np.sum(keep))

    if max_iter > 0 and n_after_noise > poly_order + 2:
        x_norm = (freq - float(np.mean(freq[keep]))) / max(float(np.std(freq[keep])), 1.0)
        for _ in range(max_iter):
            if int(np.sum(keep)) <= poly_order + 2:
                break
            new_keep = keep.copy()
            for vals, errs in ((si, ei), (sq, eq), (su, eu)):
                w = 1.0 / errs[keep]
                coeffs = np.polyfit(x_norm[keep], vals[keep], deg=poly_order, w=w)
                resid = vals - np.polyval(coeffs, x_norm)
                med_r = float(np.median(resid[keep]))
                mad = float(np.median(np.abs(resid[keep] - med_r)))
                robust_sig = max(1.4826 * mad, float(np.median(errs[keep])))
                new_keep &= np.abs(resid - med_r) <= sigma_clip * robust_sig
            if np.array_equal(new_keep, keep):
                break
            keep = new_keep

    summary = {
        "n_total": int(n),
        "n_invalid": int(np.sum(~valid)),
        "n_rfi_band": int(np.sum(valid & in_rfi)),
        "n_noise_spike": int(n_after_bands - n_after_noise),
        "n_poly_clipped": int(n_after_noise - int(np.sum(keep))),
        "n_kept": int(np.sum(keep)),
    }
    return keep, summary


def rm_synthesis_metrics(lambda_sq_m2: np.ndarray) -> RMSynthesisMetrics:
    """Compute Faraday resolution and scale-recoverability metrics.

    Implements both Rudnick & Cotton (2023) / Hughes et al. (2026) Eqs. (4)-(5)
    for ``lambda_0^2 = 0`` and Brentjens & de Bruyn (2005) Eqs. (61)-(63).
    """
    lam2 = _as_positive_array("lambda_sq_m2", lambda_sq_m2)
    if lam2.ndim != 1 or lam2.size < 2:
        raise ValueError("lambda_sq_m2 must be a 1D array with at least 2 channels.")
    lam2_sorted = np.sort(lam2)
    lmin = float(lam2_sorted[0])
    lmax = float(lam2_sorted[-1])
    dl2 = lmax - lmin
    if dl2 <= 0.0:
        raise ValueError("lambda_sq_m2 must span a strictly positive bandwidth.")
    diffs = np.diff(lam2_sorted)
    pos_diffs = diffs[diffs > 0.0]
    med_dl2 = float(np.median(pos_diffs)) if pos_diffs.size > 0 else dl2
    return RMSynthesisMetrics(
        lambda_sq_min_m2=lmin,
        lambda_sq_max_m2=lmax,
        delta_lambda_sq_m2=dl2,
        median_dlambda_sq_m2=med_dl2,
        fwhm_rmsf_rc23_rad_m2=2.0 / (lmax + lmin),
        fwhm_rmsf_bd05_rad_m2=2.0 * np.sqrt(3.0) / dl2,
        max_scale_rc23_rad_m2=0.67 * (1.0 / lmin + 1.0 / lmax),
        max_scale_bd05_rad_m2=np.pi / lmin,
        max_rm_rad_m2=np.sqrt(3.0) / med_dl2,
    )


def rm_synthesis(
    lambda_sq_m2: np.ndarray,
    q_frac: np.ndarray,
    u_frac: np.ndarray,
    sigma_q: np.ndarray,
    sigma_u: np.ndarray,
    phi_grid_rad_m2: np.ndarray,
    *,
    lambda_sq_0_m2: float | None = 0.0,
    weight_mode: str = "inverse_variance",
) -> RMSynthesisResult:
    """Compute discrete Rotation Measure synthesis and double-span RMSF.

    Defaults to ``lambda_sq_0_m2 = 0.0`` (Rudnick & Cotton 2023; Hughes et al.
    2026 Section 2.2) so intrinsic polarisation angles are evaluated directly at
    ``lambda^2 = 0``. Passing ``lambda_sq_0_m2 = None`` uses the weighted mean
    ``<lambda^2>``.
    """
    lam2 = _as_positive_array("lambda_sq_m2", lambda_sq_m2)
    q = _as_finite_1d("q_frac", q_frac)
    u = _as_finite_1d("u_frac", u_frac)
    sq = _as_positive_array("sigma_q", sigma_q)
    su = _as_positive_array("sigma_u", sigma_u)
    phi = _as_finite_1d("phi_grid_rad_m2", phi_grid_rad_m2)

    if any(arr.shape != lam2.shape for arr in (q, u, sq, su)):
        raise ValueError("lambda_sq_m2, q_frac, u_frac, sigma_q, sigma_u must match in shape.")
    if phi.size < 3:
        raise ValueError("phi_grid_rad_m2 must contain at least 3 points.")

    sigma_qu = hales_sigma_qu(sq, su)
    if weight_mode == "inverse_variance":
        weights = 1.0 / (sigma_qu**2)
    elif weight_mode == "uniform":
        weights = np.ones_like(lam2)
    else:
        raise ValueError("weight_mode must be 'inverse_variance' or 'uniform'.")

    w_sum = float(np.sum(weights))
    k_norm = 1.0 / w_sum
    if lambda_sq_0_m2 is None:
        lam0 = float(k_norm * np.sum(weights * lam2))
    else:
        lam0 = float(lambda_sq_0_m2)
        if not np.isfinite(lam0):
            raise ValueError("lambda_sq_0_m2 must be finite or None.")

    dlam2 = lam2 - lam0
    p_complex = q + 1j * u
    phase_fdf = np.exp(-2j * np.outer(phi, dlam2))
    fdf_dirty = k_norm * (phase_fdf @ (weights * p_complex))

    # Build a double-span RMSF grid centered at 0 with identical uniform step if possible.
    dphi_arr = np.diff(phi)
    dphi = float(np.median(dphi_arr))
    if dphi <= 0.0:
        raise ValueError("phi_grid_rad_m2 must be strictly increasing.")
    n_half = phi.size - 1
    phi_rmsf = dphi * np.arange(-n_half, n_half + 1, dtype=float)
    phase_rmsf = np.exp(-2j * np.outer(phi_rmsf, dlam2))
    rmsf = k_norm * (phase_rmsf @ weights)

    sigma_fdf = float(k_norm * np.sqrt(np.sum((weights * sigma_qu) ** 2)))
    metrics = rm_synthesis_metrics(lam2)
    return RMSynthesisResult(
        phi_grid_rad_m2=phi.copy(),
        fdf_dirty=fdf_dirty,
        phi_rmsf_rad_m2=phi_rmsf,
        rmsf=rmsf,
        weights=weights,
        sigma_fdf=sigma_fdf,
        lambda_sq_0_m2=lam0,
        metrics=metrics,
    )


def _estimate_rmsf_fwhm(phi_rmsf: np.ndarray, rmsf: np.ndarray) -> float:
    """Measure the main-lobe FWHM of ``Re(RMSF(phi))`` (matching RC23 ``Phi_RMSF`` at ``lam0^2=0``).

    When ``lambda_0^2 = 0``, the complex modulus ``|RMSF(phi)|`` forms a broad
    envelope while ``Re(RMSF(phi))`` captures the true main-lobe resolution width
    (Rudnick & Cotton 2023). For ``lambda_0^2 = <lambda^2>``, ``RMSF`` is nearly
    real near ``phi = 0`` so ``Re(RMSF)`` and ``|RMSF|`` agree.
    """
    amp = np.real(rmsf)
    peak_idx = int(np.argmax(amp))
    half = 0.5 * float(amp[peak_idx])
    left = peak_idx
    while left > 0 and amp[left] >= half:
        left -= 1
    right = peak_idx
    while right < amp.size - 1 and amp[right] >= half:
        right += 1
    if left == peak_idx or right == peak_idx:
        return float(phi_rmsf[min(peak_idx + 1, amp.size - 1)] - phi_rmsf[peak_idx])
    f_l = (half - amp[left]) / max(amp[left + 1] - amp[left], 1e-15)
    phi_l = phi_rmsf[left] + f_l * (phi_rmsf[left + 1] - phi_rmsf[left])
    f_r = (half - amp[right]) / max(amp[right - 1] - amp[right], 1e-15)
    phi_r = phi_rmsf[right] - f_r * (phi_rmsf[right] - phi_rmsf[right - 1])
    return float(max(phi_r - phi_l, abs(phi_rmsf[1] - phi_rmsf[0])))


def rm_clean_1d(
    phi_grid_rad_m2: np.ndarray,
    fdf_dirty: np.ndarray,
    phi_rmsf_rad_m2: np.ndarray,
    rmsf: np.ndarray,
    *,
    cutoff: float,
    cutoff_blind: float | None = None,
    mask_half_width_rad_m2: float | None = None,
    gain: float = 0.1,
    max_iter: int = 2000,
    fwhm_restoring_rad_m2: float | None = None,
) -> RMCleanResult:
    """Perform complex 1D Hogbom RM-CLEAN and compute Faraday moments.

    Supports both single-threshold CLEAN and the two-tier masked strategy of
    Hughes et al. (2026) Section 2.2: when ``cutoff_blind`` is provided
    (``> cutoff``), performs a blind pass down to ``cutoff_blind``, builds
    CLEAN masks of half-width ``mask_half_width_rad_m2`` (defaulting to one
    restoring FWHM) around detected peaks, and continues cleaning down to
    ``cutoff`` inside the masked regions.
    """
    phi = _as_finite_1d("phi_grid_rad_m2", phi_grid_rad_m2)
    fdf = np.asarray(fdf_dirty, dtype=np.complex128)
    phi_r = _as_finite_1d("phi_rmsf_rad_m2", phi_rmsf_rad_m2)
    rmsf_arr = np.asarray(rmsf, dtype=np.complex128)

    if fdf.shape != phi.shape:
        raise ValueError("fdf_dirty must match phi_grid_rad_m2 shape.")
    if rmsf_arr.shape != phi_r.shape:
        raise ValueError("rmsf must match phi_rmsf_rad_m2 shape.")
    if not (
        np.all(np.isfinite(fdf.real))
        and np.all(np.isfinite(fdf.imag))
        and np.all(np.isfinite(rmsf_arr.real))
        and np.all(np.isfinite(rmsf_arr.imag))
    ):
        raise ValueError("fdf_dirty and rmsf must contain only finite values.")
    if not np.isfinite(cutoff) or cutoff <= 0.0:
        raise ValueError("cutoff must be finite and strictly positive.")
    if cutoff_blind is not None and (not np.isfinite(cutoff_blind) or cutoff_blind < cutoff):
        raise ValueError("cutoff_blind must be finite and >= cutoff.")
    if not (0.0 < gain <= 1.0):
        raise ValueError("gain must lie in (0, 1].")
    if max_iter < 0:
        raise ValueError("max_iter must be non-negative.")

    dphi = np.diff(phi)
    step = float(dphi[0])
    if step <= 0.0 or not np.allclose(dphi, step, rtol=1e-6, atol=1e-9):
        raise ValueError("phi_grid_rad_m2 must be strictly increasing and uniform.")

    dphi_r = np.diff(phi_r)
    if not np.allclose(dphi_r, step, rtol=1e-6, atol=1e-9):
        raise ValueError("phi_rmsf_rad_m2 must use the same uniform step as phi_grid.")
    zero_idx_arr = np.where(np.isclose(phi_r, 0.0, atol=1e-8 * step))[0]
    if zero_idx_arr.size == 0:
        raise ValueError("phi_rmsf_rad_m2 must include phi = 0.")
    zero_idx = int(zero_idx_arr[0])
    n = phi.size
    if zero_idx < n - 1 or (phi_r.size - 1 - zero_idx) < n - 1:
        raise ValueError("phi_rmsf_rad_m2 must span at least +/- (len(phi_grid) - 1) * dphi.")

    if fwhm_restoring_rad_m2 is None:
        fwhm = _estimate_rmsf_fwhm(phi_r, rmsf_arr)
    else:
        fwhm = float(fwhm_restoring_rad_m2)
        if not np.isfinite(fwhm) or fwhm <= 0.0:
            raise ValueError("fwhm_restoring_rad_m2 must be finite and positive.")

    residual = fdf.copy()
    components = np.zeros(n, dtype=np.complex128)
    n_iter = 0

    def _clean_loop(thresh: float, allowed_mask: np.ndarray | None) -> None:
        nonlocal n_iter
        while n_iter < max_iter:
            amps = np.abs(residual)
            if allowed_mask is not None:
                if not np.any(allowed_mask):
                    break
                amps = np.where(allowed_mask, amps, -1.0)
            peak_idx = int(np.argmax(amps))
            if float(amps[peak_idx]) <= thresh:
                break
            comp = gain * residual[peak_idx]
            components[peak_idx] += comp
            start = zero_idx - peak_idx
            residual[:] -= comp * rmsf_arr[start : start + n]
            n_iter += 1

    if cutoff_blind is not None:
        _clean_loop(float(cutoff_blind), None)
        detected = np.nonzero(components)[0]
        if detected.size > 0:
            hw = fwhm if mask_half_width_rad_m2 is None else float(mask_half_width_rad_m2)
            mask = np.zeros(n, dtype=bool)
            for idx in detected:
                mask |= np.abs(phi - phi[idx]) <= hw
            _clean_loop(float(cutoff), mask)
    else:
        _clean_loop(float(cutoff), None)

    sigma_beam = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    # Discrete restoring Gaussian evaluated on phi_r and convolved with components
    beam = np.exp(-0.5 * (phi_r / sigma_beam) ** 2)
    # Direct exact sum over non-zero CLEAN components (fast and boundary-exact)
    nz = np.nonzero(components)[0]
    restored = np.zeros(n, dtype=np.complex128)
    for idx in nz:
        start = zero_idx - int(idx)
        restored += components[idx] * beam[start : start + n]
    fdf_clean = restored + residual

    comp_abs = np.abs(components)
    total_abs = float(np.sum(comp_abs))
    if total_abs > 0.0:
        mean_phi = float(np.sum(phi * comp_abs) / total_abs)
        second_moment = float(np.sum(((phi - mean_phi) ** 2) * comp_abs) / total_abs)
    else:
        mean_phi = float("nan")
        second_moment = float("nan")

    return RMCleanResult(
        phi_grid_rad_m2=phi.copy(),
        fdf_clean=fdf_clean,
        fdf_residual=residual,
        clean_components=components,
        fwhm_restoring_rad_m2=fwhm,
        n_iter=n_iter,
        mean_phi_rad_m2=mean_phi,
        second_moment_rad2_m4=second_moment,
    )


def _validate_shape_n(shape_n: float) -> float:
    n_val = float(shape_n)
    if np.isnan(n_val) or n_val < 1.0:
        raise ValueError("shape_n must be >= 1.0 (or +inf for a Burn top-hat slab).")
    return n_val


def super_gaussian_norm(sigma_phi_rad_m2: float, shape_n: float) -> float:
    """Normalisation constant ``C_N = 2^(1 + 1/N) sigma_phi Gamma(1/N) / N``.

    Returns ``2 * sigma_phi`` in the Burn-slab limit ``shape_n -> inf``.
    """
    sig = float(sigma_phi_rad_m2)
    if not np.isfinite(sig) or sig <= 0.0:
        raise ValueError("sigma_phi_rad_m2 must be finite and strictly positive.")
    n_val = _validate_shape_n(shape_n)
    if np.isinf(n_val):
        return 2.0 * sig
    # Use gammaln(1 + 1/N) = gammaln(1/N) - ln(N) for overflow-free evaluation at large N
    log_c = np.log(2.0 * sig) + (np.log(2.0) / n_val) + float(gammaln(1.0 + 1.0 / n_val))
    return float(np.exp(log_c))


def super_gaussian_pdf(
    phi_rad_m2: float | np.ndarray,
    phi_rm_rad_m2: float,
    sigma_phi_rad_m2: float,
    shape_n: float,
) -> np.ndarray:
    """Unit-integral super-Gaussian Faraday-depth profile ``g_T(phi)``.

    Matches Hughes et al. (2026) Eq. (13) divided by ``p_0 exp(2 i psi_0)``.
    Overflow-safe for arbitrary ``shape_n >= 1``, including ``shape_n = inf``
    (uniform Burn top-hat slab on ``[phi_rm - sigma_phi, phi_rm + sigma_phi]``).
    """
    phi = np.asarray(phi_rad_m2, dtype=float)
    if not np.all(np.isfinite(phi)):
        raise ValueError("phi_rad_m2 must be finite.")
    phi0 = float(phi_rm_rad_m2)
    if not np.isfinite(phi0):
        raise ValueError("phi_rm_rad_m2 must be finite.")
    c_n = super_gaussian_norm(sigma_phi_rad_m2, shape_n)
    n_val = _validate_shape_n(shape_n)
    x = np.abs(phi - phi0) / float(sigma_phi_rad_m2)

    if np.isinf(n_val):
        return np.where(x <= 1.0, 1.0 / c_n, 0.0)

    # Compute -0.5 * x^N safely in log space to prevent overflow when x > 1 and N is large.
    log_exp_arg = np.where(
        x > 0.0,
        np.log(0.5) + n_val * np.log(np.maximum(x, 1e-300)),
        -np.inf,
    )
    exponent = np.where(log_exp_arg > 6.5, -np.inf, -np.exp(np.minimum(log_exp_arg, 6.5)))
    return np.exp(exponent) / c_n


def super_gaussian_cdf(
    phi_rad_m2: float | np.ndarray,
    phi_rm_rad_m2: float,
    sigma_phi_rad_m2: float,
    shape_n: float,
) -> np.ndarray:
    """Exact odd cumulative integral ``G(x) = int_0^x g_T(u) du`` in ``[-0.5, 0.5]``.

    Uses the exact regularized lower incomplete gamma representation
    ``G(x) = 0.5 * sign(x) * P(1/N, 0.5 * |x / sigma_phi|^N)`` with an
    underflow-safe small-``z`` asymptotic branch ``2^(-1/N) |x/sigma_phi| / Gamma(1 + 1/N)``
    for very large ``N`` and ``|x| < sigma_phi``, converging smoothly to the
    exact Burn-slab CDF ``clip(x / (2 sigma_phi), -0.5, 0.5)`` as ``N -> inf``.
    """
    phi = np.asarray(phi_rad_m2, dtype=float)
    if not np.all(np.isfinite(phi)):
        raise ValueError("phi_rad_m2 must contain only finite values.")
    phi0 = float(phi_rm_rad_m2)
    sig = float(sigma_phi_rad_m2)
    if not np.isfinite(phi0):
        raise ValueError("phi_rm_rad_m2 must be finite.")
    if not np.isfinite(sig) or sig <= 0.0:
        raise ValueError("sigma_phi_rad_m2 must be finite and strictly positive.")
    n_val = _validate_shape_n(shape_n)
    dx = (phi - phi0) / sig
    if np.isinf(n_val) or n_val > 1.0e12:
        return np.clip(0.5 * dx, -0.5, 0.5)

    abs_dx = np.abs(dx)
    sign_dx = np.sign(dx)
    inv_n = 1.0 / n_val
    out = np.zeros_like(abs_dx, dtype=float)
    nz = abs_dx > 0.0
    if np.any(nz):
        ax = abs_dx[nz]
        log_z = np.log(0.5) + n_val * np.log(ax)
        p_val = np.empty_like(ax, dtype=float)
        hi = log_z > 600.0
        lo = log_z < -36.0  # z < 2.3e-16 -> small-z series exact to machine precision
        mid = ~(hi | lo)
        p_val[hi] = 1.0
        if np.any(lo):
            p_val[lo] = ax[lo] * (2.0 ** (-inv_n)) / float(gamma_fn(1.0 + inv_n))
        if np.any(mid):
            p_val[mid] = gammainc(inv_n, np.exp(log_z[mid]))
        out[nz] = 0.5 * sign_dx[nz] * np.minimum(p_val, 1.0)
    return out


def super_gaussian_bin_average(
    phi_centers_rad_m2: np.ndarray,
    phi_rm_rad_m2: float,
    sigma_phi_rad_m2: float,
    shape_n: float,
    *,
    dphi_rad_m2: float | None = None,
) -> np.ndarray:
    """Exact flux-conserving bin-averaged super-Gaussian PDF on a uniform Faraday grid.

    Computes ``(G(phi_j + dphi/2) - G(phi_j - dphi/2)) / dphi`` via
    :func:`super_gaussian_cdf` so even sub-pixel thick components
    (``sigma_phi << dphi``, arbitrary ``N >= 1``) conserve total flux
    ``sum_j g_bar_j * dphi == 1`` to machine precision at every sub-pixel offset.
    """
    centers = _as_finite_1d("phi_centers_rad_m2", phi_centers_rad_m2)
    if centers.size < 2:
        raise ValueError("phi_centers_rad_m2 must be a 1D array with at least 2 points.")
    diffs = np.diff(centers)
    if dphi_rad_m2 is None:
        dphi = float(np.median(diffs))
        if not np.allclose(diffs, dphi, rtol=1e-6, atol=1e-12) or dphi <= 0.0:
            raise ValueError("phi_centers_rad_m2 must be strictly increasing and uniform.")
    else:
        dphi = float(dphi_rad_m2)
        if not np.isfinite(dphi) or dphi <= 0.0:
            raise ValueError("dphi_rad_m2 must be finite and strictly positive.")
    lo_edges = centers - 0.5 * dphi
    hi_edges = centers + 0.5 * dphi
    g_lo = super_gaussian_cdf(lo_edges, phi_rm_rad_m2, sigma_phi_rad_m2, shape_n)
    g_hi = super_gaussian_cdf(hi_edges, phi_rm_rad_m2, sigma_phi_rad_m2, shape_n)
    return np.maximum(g_hi - g_lo, 0.0) / dphi


def super_gaussian_containment_width(
    sigma_phi_rad_m2: float | np.ndarray,
    shape_n: float | np.ndarray,
    *,
    quantile: float = 0.99,
) -> np.ndarray:
    """Exact full containment width ``W_{rm,q}`` enclosing fraction ``quantile`` of flux.

    For finite ``N``, ``W_{rm,q} = 2 sigma_phi [2 P^{-1}(1/N, q)]^(1/N)`` where
    ``P^{-1}`` is the inverse regularized lower incomplete gamma function
    (Hughes et al. 2026 Section 3.2.1). In the Burn-slab limit ``N -> inf``,
    ``W_{rm,q} = 2 q sigma_phi``.
    """
    sig = _as_positive_array("sigma_phi_rad_m2", sigma_phi_rad_m2)
    n_arr = np.asarray(shape_n, dtype=float)
    if np.any(np.isnan(n_arr)) or np.any(n_arr < 1.0):
        raise ValueError("shape_n must be >= 1.0 (or +inf).")
    q = float(quantile)
    if not (0.0 < q < 1.0):
        raise ValueError("quantile must lie strictly inside (0, 1).")

    sig_b, n_b = np.broadcast_arrays(sig, n_arr)
    out = np.empty_like(sig_b, dtype=float)
    inf_mask = np.isinf(n_b)
    if np.any(inf_mask):
        out[inf_mask] = 2.0 * q * sig_b[inf_mask]
    fin_mask = ~inf_mask
    if np.any(fin_mask):
        nf = n_b[fin_mask]
        sf = sig_b[fin_mask]
        # Use complementary gammainccinv for q > 0.5 (avoids precision loss near q -> 1)
        # and exact small-y asymptotic expansion whenever z underflows to 0.0 in float64.
        z = gammainccinv(1.0 / nf, 1.0 - q) if q > 0.5 else gammaincinv(1.0 / nf, q)
        valid_z = np.isfinite(z) & (z > 0.0)
        w_fin = np.empty_like(nf, dtype=float)
        if np.any(valid_z):
            w_fin[valid_z] = 2.0 * sf[valid_z] * (2.0 * z[valid_z]) ** (1.0 / nf[valid_z])
        if np.any(~valid_z):
            na = nf[~valid_z]
            w_fin[~valid_z] = (
                2.0 * sf[~valid_z] * q * (2.0 ** (1.0 / na)) * gamma_fn(1.0 + 1.0 / na)
            )
        out[fin_mask] = w_fin
    return out


def super_gaussian_characteristic_fn(
    k: float | np.ndarray,
    shape_n: float,
) -> np.ndarray:
    """Dimensionless real Fourier transform ``F_N(k)`` of a unit-scale super-Gaussian.

    Exact analytical forms are used for ``N = 2`` (``exp(-k^2/4)``) and
    ``N = inf`` (Burn slab ``sinc(k / pi)``; also used when ``N > 1e12`` where
    float64 cannot resolve ``42^(1/N) - 1``). For all finite ``1 <= N <= 1e12``,
    evaluates composite 32-point Gauss-Legendre quadrature across adaptive
    breakpoints isolating the ``u ~ 1`` shoulder (accuracy ``< 1e-12`` for
    ``N >= 2.3`` and ``< 1e-8`` for ``1 <= N < 2.3`` without overflow).
    """
    k_arr = np.asarray(k, dtype=float)
    if not np.all(np.isfinite(k_arr)):
        raise ValueError("k must contain only finite values.")
    n_val = _validate_shape_n(shape_n)
    k_abs = np.abs(k_arr)

    if np.isclose(n_val, 2.0, rtol=0.0, atol=1e-14):
        return np.exp(-0.25 * k_abs**2)
    if np.isinf(n_val) or n_val > 1.0e12:
        return np.sinc(k_abs / np.pi)

    # For finite N >= 1, e^(-u^N) < 6e-19 beyond u_max = 42^(1/N).
    # Place adaptive knots across the shoulder u ~ 1 so 32-pt GL achieves < 1e-13
    # normalization and Fourier accuracy across all finite N up to 1e12.
    u_max = float(42.0 ** (1.0 / n_val))
    if n_val < 2.0:
        base_knots = [0.0, 0.25, 0.75, 1.5, 4.0, 10.0, u_max]
    else:
        shoulder_levels = (1.0e-10, 1.0e-6, 1.0e-3, 0.05, 0.5, 1.0, 3.0, 12.0, 42.0)
        base_knots = [0.0] + [float(lvl ** (1.0 / n_val)) for lvl in shoulder_levels]
    base_knots = sorted({pt for pt in base_knots if 0.0 <= pt <= u_max})

    k_max = float(np.max(k_abs)) if k_abs.size > 0 else 0.0
    # Subdivide panels so 32-point GL sees at most ~2*pi radians of oscillation per panel.
    nodes_list: list[np.ndarray] = []
    weights_list: list[np.ndarray] = []
    for a, b in zip(base_knots[:-1], base_knots[1:]):
        if b <= a:
            continue
        span = b - a
        n_sub = max(1, int(np.ceil(k_max * span / (2.0 * np.pi))))
        # Cap subdivisions only at absurdly high k while keeping accuracy
        edges = np.linspace(a, b, n_sub + 1)
        mids = 0.5 * (edges[:-1] + edges[1:])
        halfs = 0.5 * (edges[1:] - edges[:-1])
        u_sub = mids[:, None] + halfs[:, None] * _GL32_X[None, :]
        w_sub = halfs[:, None] * _GL32_W[None, :]
        nodes_list.append(u_sub.ravel())
        weights_list.append(w_sub.ravel())

    u_nodes = np.concatenate(nodes_list)
    w_nodes = np.concatenate(weights_list)
    # Safe evaluation: u_nodes <= u_max = 42^(1/N), so u_nodes^N <= 42 never overflows.
    env = np.exp(-(u_nodes**n_val))
    norm = float(gamma_fn(1.0 + 1.0 / n_val))
    weighted_env = (w_nodes * env) / norm

    flat_k = k_abs.ravel()
    result = np.cos(np.outer(flat_k, u_nodes)) @ weighted_env
    return result.reshape(k_arr.shape)


def faraday_thin_qu(
    lambda_sq_m2: float | np.ndarray,
    p0: float,
    psi0_rad: float,
    phi_rm_rad_m2: float,
) -> np.ndarray:
    """Complex fractional polarisation ``p_S(lambda^2)`` of a Faraday-thin component."""
    lam2 = _as_positive_array("lambda_sq_m2", lambda_sq_m2)
    p0_f = float(p0)
    psi0_f = float(psi0_rad)
    phi_f = float(phi_rm_rad_m2)
    if not (np.isfinite(p0_f) and p0_f >= 0.0 and np.isfinite(psi0_f) and np.isfinite(phi_f)):
        raise ValueError("p0 >= 0, psi0_rad, and phi_rm_rad_m2 must be finite.")
    return p0_f * np.exp(2j * (psi0_f + phi_f * lam2))


def super_gaussian_thick_qu(
    lambda_sq_m2: float | np.ndarray,
    p0: float,
    psi0_rad: float,
    phi_rm_rad_m2: float,
    sigma_phi_rad_m2: float,
    shape_n: float,
) -> np.ndarray:
    """Complex fractional polarisation ``p_T(lambda^2)`` of a super-Gaussian thick component.

    Exact Fourier transform of Hughes et al. (2026) Eq. (13):
    ``p_T(lambda^2) = p_0 exp[2 i (psi_0 + phi_rm lambda^2)] F_N(2 * 2^(1/N) sigma_phi lambda^2)``.
    """
    lam2 = _as_positive_array("lambda_sq_m2", lambda_sq_m2)
    sig = float(sigma_phi_rad_m2)
    if not np.isfinite(sig) or sig < 0.0:
        raise ValueError("sigma_phi_rad_m2 must be finite and non-negative.")
    n_val = _validate_shape_n(shape_n)
    base = faraday_thin_qu(lam2, p0, psi0_rad, phi_rm_rad_m2)
    if sig == 0.0:
        return base
    scale = 1.0 if np.isinf(n_val) else float(2.0 ** (1.0 / n_val))
    k = 2.0 * scale * sig * lam2
    return base * super_gaussian_characteristic_fn(k, n_val)


def power_law_qu(
    lambda_sq_m2: float | np.ndarray,
    p0: float,
    psi0_rad: float,
    phi_rm_rad_m2: float,
    beta: float,
    *,
    lambda_sq_ref_m2: float | None = None,
) -> np.ndarray:
    """Complex fractional polarisation ``p_P(lambda^2)`` of a spectral power-law component.

    Matches Hughes et al. (2026) Eq. (15):
    ``p_P(lam^2) = p_0 exp(2 i psi_0) (lam^2 / lam_0^2)^(-beta / 2) exp(2 i phi lam^2)``,
    so ``|p_P(nu)| propto nu^beta``.
    """
    lam2 = _as_positive_array("lambda_sq_m2", lambda_sq_m2)
    beta_f = float(beta)
    if not np.isfinite(beta_f):
        raise ValueError("beta must be finite.")
    if lambda_sq_ref_m2 is None:
        lam_ref = float((C_SI / DEFAULT_NU_REF_HZ) ** 2)
    else:
        lam_ref = float(lambda_sq_ref_m2)
        if not np.isfinite(lam_ref) or lam_ref <= 0.0:
            raise ValueError("lambda_sq_ref_m2 must be finite and positive.")
    base = faraday_thin_qu(lam2, p0, psi0_rad, phi_rm_rad_m2)
    return base * (lam2 / lam_ref) ** (-0.5 * beta_f)


def evaluate_qu_model(
    lambda_sq_m2: np.ndarray,
    components: Sequence[QUComponent],
    *,
    lambda_sq_ref_m2: float | None = None,
) -> np.ndarray:
    """Evaluate coherent sum ``p(lambda^2) = sum_k p_k(lambda^2)`` of ``QUComponent`` objects."""
    lam2 = _as_positive_array("lambda_sq_m2", lambda_sq_m2)
    if len(components) == 0:
        raise ValueError("components must contain at least one QUComponent.")
    total = np.zeros_like(lam2, dtype=np.complex128)
    for comp in components:
        kind = comp.kind.upper()
        if kind == "S":
            total += faraday_thin_qu(lam2, comp.p0, comp.psi0_rad, comp.phi_rm_rad_m2)
        elif kind == "T":
            if comp.sigma_phi_rad_m2 is None or comp.shape_n is None:
                raise ValueError("T component requires sigma_phi_rad_m2 and shape_n.")
            total += super_gaussian_thick_qu(
                lam2,
                comp.p0,
                comp.psi0_rad,
                comp.phi_rm_rad_m2,
                comp.sigma_phi_rad_m2,
                comp.shape_n,
            )
        elif kind == "P":
            if comp.beta is None:
                raise ValueError("P component requires beta.")
            total += power_law_qu(
                lam2,
                comp.p0,
                comp.psi0_rad,
                comp.phi_rm_rad_m2,
                comp.beta,
                lambda_sq_ref_m2=lambda_sq_ref_m2,
            )
        else:
            raise ValueError(f"Unsupported component kind {comp.kind!r}; use 'S', 'T', or 'P'.")
    return total


def gaussian_qu_log_likelihood(
    q_obs: np.ndarray,
    u_obs: np.ndarray,
    q_mod: np.ndarray,
    u_mod: np.ndarray,
    sigma_q: np.ndarray,
    sigma_u: np.ndarray,
) -> tuple[float, float]:
    """Exact Gaussian ``(log_likelihood, chi2)`` from Hughes et al. (2026) Eq. (A1)."""
    qo = _as_finite_1d("q_obs", q_obs)
    uo = _as_finite_1d("u_obs", u_obs)
    qm = _as_finite_1d("q_mod", q_mod)
    um = _as_finite_1d("u_mod", u_mod)
    sq = _as_positive_array("sigma_q", sigma_q)
    su = _as_positive_array("sigma_u", sigma_u)
    if any(a.shape != qo.shape for a in (uo, qm, um, sq, su)):
        raise ValueError("All observed, model, and sigma arrays must share a 1D shape.")
    chi2 = float(np.sum(((qo - qm) / sq) ** 2 + ((uo - um) / su) ** 2))
    norm_term = float(np.sum(np.log(2.0 * np.pi * sq**2) + np.log(2.0 * np.pi * su**2)))
    log_l = -0.5 * (chi2 + norm_term)
    return log_l, chi2


def _parse_model_spec(model_spec: str) -> str:
    spec = model_spec.strip().upper()
    if not spec or any(ch not in ("S", "T", "P") for ch in spec):
        raise ValueError(
            f"model_spec must be a non-empty string of 'S', 'T', 'P'; got {model_spec!r}."
        )
    if "P" in spec and any(ch in ("S", "T") for ch in spec):
        raise ValueError("Pure 'P' models (shared phi_rm) cannot be mixed with 'S'/'T'.")
    return spec


def _square_to_disk(x: float, y: float, radius: float) -> tuple[float, float]:
    """Smooth Elliptical Grid bijection from ``[-R, R]^2`` onto the closed disk ``q^2+u^2<=R^2``.

    Preserves Cartesian coordinates near the origin (``(q, u) = (x, y) + O(r^3)``)
    with no polar wrap singularity while strictly enforcing ``hypot(q, u) <= radius``.
    """
    u = np.clip(x / radius, -1.0, 1.0)
    v = np.clip(y / radius, -1.0, 1.0)
    q = radius * u * np.sqrt(max(1.0 - 0.5 * v * v, 0.0))
    u_pol = radius * v * np.sqrt(max(1.0 - 0.5 * u * u, 0.0))
    return float(q), float(u_pol)


def _disk_to_square(q: float, u_pol: float, radius: float) -> tuple[float, float]:
    """Exact analytical inverse of ``_square_to_disk``."""
    r_in = np.hypot(q, u_pol)
    if r_in > radius:
        scale = (0.999 * radius) / r_in
        q, u_pol = q * scale, u_pol * scale
    qn = q / radius
    un = u_pol / radius
    s2 = 2.0 + qn * qn - un * un
    s1 = 2.0 - qn * qn + un * un
    root2 = 2.0 * np.sqrt(2.0)
    x = 0.5 * (np.sqrt(max(s2 + root2 * qn, 0.0)) - np.sqrt(max(s2 - root2 * qn, 0.0)))
    y = 0.5 * (np.sqrt(max(s1 + root2 * un, 0.0)) - np.sqrt(max(s1 - root2 * un, 0.0)))
    return float(np.clip(x * radius, -radius, radius)), float(np.clip(y * radius, -radius, radius))


def _unpack_cartesian_params(
    theta: np.ndarray,
    spec: str,
    *,
    max_p0: float,
) -> tuple[QUComponent, ...]:
    comps: list[QUComponent] = []
    if spec[0] == "P":
        phi_shared = float(theta[0])
        idx = 1
        for _ in spec:
            q0, u0 = _square_to_disk(float(theta[idx]), float(theta[idx + 1]), max_p0)
            beta = float(theta[idx + 2])
            p0 = float(np.hypot(q0, u0))
            psi0 = float(wrap_pol_angle(0.5 * np.arctan2(u0, q0)))
            comps.append(
                QUComponent(
                    kind="P",
                    p0=p0,
                    psi0_rad=psi0,
                    phi_rm_rad_m2=phi_shared,
                    beta=beta,
                )
            )
            idx += 3
        return tuple(comps)

    idx = 0
    for ch in spec:
        q0, u0 = _square_to_disk(float(theta[idx]), float(theta[idx + 1]), max_p0)
        phi_rm = float(theta[idx + 2])
        p0 = float(np.hypot(q0, u0))
        psi0 = float(wrap_pol_angle(0.5 * np.arctan2(u0, q0)))
        if ch == "S":
            comps.append(QUComponent(kind="S", p0=p0, psi0_rad=psi0, phi_rm_rad_m2=phi_rm))
            idx += 3
        else:
            log_sig = float(theta[idx + 3])
            log_n = float(theta[idx + 4])
            comps.append(
                QUComponent(
                    kind="T",
                    p0=p0,
                    psi0_rad=psi0,
                    phi_rm_rad_m2=phi_rm,
                    sigma_phi_rad_m2=float(np.exp(log_sig)),
                    shape_n=float(np.exp(log_n)),
                )
            )
            idx += 5
    return tuple(comps)


def _pack_cartesian_components(
    components: Sequence[QUComponent],
    spec: str,
    *,
    max_p0: float,
) -> np.ndarray:
    vals: list[float] = []
    if spec[0] == "P":
        vals.append(float(components[0].phi_rm_rad_m2))
        for comp in components:
            q0 = comp.p0 * np.cos(2.0 * comp.psi0_rad)
            u0 = comp.p0 * np.sin(2.0 * comp.psi0_rad)
            x, y = _disk_to_square(float(q0), float(u0), max_p0)
            vals.extend([x, y, float(comp.beta or 0.0)])
        return np.asarray(vals, dtype=float)
    for comp in components:
        q0 = comp.p0 * np.cos(2.0 * comp.psi0_rad)
        u0 = comp.p0 * np.sin(2.0 * comp.psi0_rad)
        x, y = _disk_to_square(float(q0), float(u0), max_p0)
        vals.extend([x, y, float(comp.phi_rm_rad_m2)])
        if comp.kind.upper() == "T":
            sig = max(float(comp.sigma_phi_rad_m2 or 10.0), 0.1)
            n_v = max(float(comp.shape_n or 4.0), 2.0)
            vals.extend([float(np.log(sig)), float(np.log(n_v))])
    return np.asarray(vals, dtype=float)


def fit_qu_model(
    lambda_sq_m2: np.ndarray,
    q_frac: np.ndarray,
    u_frac: np.ndarray,
    sigma_q: np.ndarray,
    sigma_u: np.ndarray,
    model_spec: str,
    *,
    phi_bounds_rad_m2: tuple[float, float] = (-200.0, 200.0),
    first_s_phi_bounds_rad_m2: tuple[float, float] | None = None,
    sigma_phi_bounds_rad_m2: tuple[float, float] = (0.1, 50.0),
    shape_n_bounds: tuple[float, float] = (2.0, 50.0),
    beta_bounds: tuple[float, float] = (-5.0, 5.0),
    max_p0: float = 0.5,
    lambda_sq_ref_m2: float | None = None,
    initial_seeds: Sequence[Sequence[QUComponent]] | None = None,
    n_random_starts: int = 8,
    seed: int = 42,
    max_nfev: int = 1500,
) -> QUFitResult:
    """Fit a multi-component ``S``/``T``/``P`` model in disk-bounded Cartesian coordinates.

    Uses an elliptical-grid bijection from ``[-max_p0, max_p0]^2`` onto the exact
    disk ``p_0 <= max_p0``, eliminating polar wrap singularities while strictly
    enforcing ``p_0 <= max_p0``. Multi-start trust-region reflective weighted
    nonlinear least squares prefers converged (``res.success == True``) solutions
    and returns exact Gaussian ``log_likelihood``, ``chi2``, ``AIC``, ``BIC``,
    and a local box-prior Laplace log-evidence approximation.
    """
    lam2 = _as_positive_array("lambda_sq_m2", lambda_sq_m2)
    q = _as_finite_1d("q_frac", q_frac)
    u = _as_finite_1d("u_frac", u_frac)
    sq = _as_positive_array("sigma_q", sigma_q)
    su = _as_positive_array("sigma_u", sigma_u)
    if any(a.shape != lam2.shape for a in (q, u, sq, su)):
        raise ValueError("All data and uncertainty arrays must match in shape.")
    spec = _parse_model_spec(model_spec)
    lam_ref = (
        float((C_SI / DEFAULT_NU_REF_HZ) ** 2)
        if lambda_sq_ref_m2 is None
        else float(lambda_sq_ref_m2)
    )
    if not np.isfinite(lam_ref) or lam_ref <= 0.0:
        raise ValueError("lambda_sq_ref_m2 must be finite and positive.")

    phi_lo, phi_hi = float(phi_bounds_rad_m2[0]), float(phi_bounds_rad_m2[1])
    sig_lo, sig_hi = float(sigma_phi_bounds_rad_m2[0]), float(sigma_phi_bounds_rad_m2[1])
    n_lo, n_hi = float(shape_n_bounds[0]), float(shape_n_bounds[1])
    b_lo, b_hi = float(beta_bounds[0]), float(beta_bounds[1])
    if not (
        phi_lo < phi_hi
        and 0.0 < sig_lo < sig_hi
        and 1.0 <= n_lo < n_hi
        and b_lo < b_hi
        and max_p0 > 0.0
    ):
        raise ValueError("Invalid parameter bounds supplied to fit_qu_model.")

    # Build lower/upper bounds vector matching _unpack_cartesian_params
    lb: list[float] = []
    ub: list[float] = []
    if spec[0] == "P":
        lb.append(phi_lo)
        ub.append(phi_hi)
        for _ in spec:
            lb.extend([-max_p0, -max_p0, b_lo])
            ub.extend([max_p0, max_p0, b_hi])
    else:
        seen_s = False
        for ch in spec:
            lb.extend([-max_p0, -max_p0])
            ub.extend([max_p0, max_p0])
            if ch == "S" and not seen_s and first_s_phi_bounds_rad_m2 is not None:
                lb.append(float(first_s_phi_bounds_rad_m2[0]))
                ub.append(float(first_s_phi_bounds_rad_m2[1]))
                seen_s = True
            else:
                lb.append(phi_lo)
                ub.append(phi_hi)
            if ch == "T":
                lb.extend([float(np.log(sig_lo)), float(np.log(n_lo))])
                ub.extend([float(np.log(sig_hi)), float(np.log(n_hi))])

    lb_arr = np.asarray(lb, dtype=float)
    ub_arr = np.asarray(ub, dtype=float)
    n_params = lb_arr.size
    n_obs = 2 * lam2.size
    dof = n_obs - n_params
    if dof <= 0:
        raise ValueError(f"Insufficient channels ({lam2.size}) for {n_params} parameters.")

    inv_sq = 1.0 / sq
    inv_su = 1.0 / su

    def eval_model_vec(theta: np.ndarray) -> np.ndarray:
        comps = _unpack_cartesian_params(theta, spec, max_p0=max_p0)
        return evaluate_qu_model(lam2, comps, lambda_sq_ref_m2=lam_ref)

    def residuals(theta: np.ndarray) -> np.ndarray:
        p_mod = eval_model_vec(theta)
        rq = (p_mod.real - q) * inv_sq
        ru = (p_mod.imag - u) * inv_su
        return np.concatenate([rq, ru])

    # Build initial start vectors: user seeds + RM-synthesis peak + deterministic random draws.
    starts: list[np.ndarray] = []
    if initial_seeds is not None:
        for seed_comps in initial_seeds:
            if len(seed_comps) != len(spec):
                raise ValueError("Each initial seed must match model_spec length.")
            x0 = np.clip(
                _pack_cartesian_components(seed_comps, spec, max_p0=max_p0),
                lb_arr + 1e-6,
                ub_arr - 1e-6,
            )
            starts.append(x0)

    # RM-synthesis guided seed
    phi_probe = np.linspace(max(phi_lo, -200.0), min(phi_hi, 200.0), 401)
    rm_res = rm_synthesis(lam2, q, u, sq, su, phi_probe, lambda_sq_0_m2=0.0)
    peak_i = int(np.argmax(np.abs(rm_res.fdf_dirty)))
    peak_phi = float(phi_probe[peak_i])
    peak_val = rm_res.fdf_dirty[peak_i]
    q_peak = float(np.clip(peak_val.real, -0.5 * max_p0, 0.5 * max_p0))
    u_peak = float(np.clip(peak_val.imag, -0.5 * max_p0, 0.5 * max_p0))

    rng = np.random.default_rng(seed)
    for k_start in range(max(1, int(n_random_starts))):
        x0 = np.empty(n_params, dtype=float)
        if spec[0] == "P":
            x0[0] = np.clip(
                peak_phi + (0.0 if k_start == 0 else rng.normal(0.0, 5.0)),
                lb_arr[0] + 1e-4,
                ub_arr[0] - 1e-4,
            )
            idx = 1
            for comp_i in range(len(spec)):
                scale = 0.7 if comp_i == 0 else 0.4
                x0[idx] = np.clip(
                    q_peak * scale if k_start == 0 else rng.normal(0.0, max(abs(q_peak), 0.02)),
                    lb_arr[idx] + 1e-4,
                    ub_arr[idx] - 1e-4,
                )
                x0[idx + 1] = np.clip(
                    u_peak * scale if k_start == 0 else rng.normal(0.0, max(abs(u_peak), 0.02)),
                    lb_arr[idx + 1] + 1e-4,
                    ub_arr[idx + 1] - 1e-4,
                )
                x0[idx + 2] = (
                    0.0
                    if k_start == 0 and comp_i == 0
                    else float(rng.uniform(0.7 * b_lo, 0.7 * b_hi))
                )
                idx += 3
        else:
            idx = 0
            t_count = 0
            for comp_i, ch in enumerate(spec):
                amp_scale = max(float(np.abs(peak_val)), 0.01)
                if k_start == 0 and comp_i == 0:
                    x0[idx] = q_peak
                    x0[idx + 1] = u_peak
                    x0[idx + 2] = peak_phi
                else:
                    ang = rng.uniform(-np.pi, np.pi)
                    rad = rng.uniform(0.1 * amp_scale, min(2.0 * amp_scale, 0.25 * max_p0))
                    x0[idx] = rad * np.cos(ang)
                    x0[idx + 1] = rad * np.sin(ang)
                    if ch == "T":
                        # Alternate negative/positive Faraday depths on thick components
                        sign = -1.0 if (t_count + k_start) % 2 == 0 else 1.0
                        x0[idx + 2] = sign * rng.uniform(10.0, min(140.0, 0.8 * abs(phi_hi)))
                        t_count += 1
                    else:
                        x0[idx + 2] = rng.uniform(lb_arr[idx + 2], ub_arr[idx + 2])
                if ch == "T":
                    x0[idx + 3] = rng.uniform(np.log(max(sig_lo, 5.0)), np.log(min(sig_hi, 45.0)))
                    x0[idx + 4] = rng.uniform(np.log(max(n_lo, 2.2)), np.log(min(n_hi, 20.0)))
                    idx += 5
                else:
                    idx += 3
        starts.append(np.clip(x0, lb_arr + 1e-5, ub_arr - 1e-5))

    best_converged = None
    best_any = None
    for x0 in starts:
        res = least_squares(
            residuals,
            x0,
            bounds=(lb_arr, ub_arr),
            method="trf",
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-9,
            max_nfev=max_nfev,
        )
        if best_any is None or res.cost < best_any.cost:
            best_any = res
        if res.success and (best_converged is None or res.cost < best_converged.cost):
            best_converged = res

    best_res = best_converged if best_converged is not None else best_any
    assert best_res is not None
    theta_best = best_res.x
    comps_best = _unpack_cartesian_params(theta_best, spec, max_p0=max_p0)
    p_best = eval_model_vec(theta_best)
    q_mod, u_mod = p_best.real, p_best.imag
    log_l, chi2 = gaussian_qu_log_likelihood(q, u, q_mod, u_mod, sq, su)
    aic = 2.0 * n_params - 2.0 * log_l
    bic = n_params * float(np.log(n_obs)) - 2.0 * log_l

    # Unit-invariant Laplace log-evidence in dimensionless unit-hypercube prior
    # coordinates u_i = (theta_i - lb_i) / (ub_i - lb_i) in [0, 1]^d (volume V_u = 1):
    # J_u = J_theta @ diag(ub - lb), H_u = J_u^T J_u.
    # Unidentifiable/flat directions (eig < 2*pi in unit-box coords) are clamped to
    # 2*pi so each completely unconstrained dimension contributes 0.5*ln(2*pi/(2*pi)) = 0
    # rather than spurious unit-dependent positive evidence.
    span = np.maximum(ub_arr - lb_arr, 1.0e-12)
    jac_u = best_res.jac * span[None, :]
    h_u = jac_u.T @ jac_u
    eigvals_u = np.linalg.eigvalsh(h_u)
    reg_floor = 2.0 * np.pi
    n_reg_eigs = int(np.sum(eigvals_u < reg_floor))
    eigvals_reg = np.maximum(eigvals_u, reg_floor)
    log_det_hu = float(np.sum(np.log(eigvals_reg)))
    laplace_ln_z = float(log_l + 0.5 * n_params * np.log(2.0 * np.pi) - 0.5 * log_det_hu)

    u_best = (theta_best - lb_arr) / span
    n_active_bounds = int(np.sum((u_best < 1.0e-4) | (u_best > 1.0 - 1.0e-4)))

    return QUFitResult(
        model_spec=spec,
        components=comps_best,
        chi2=chi2,
        dof=dof,
        reduced_chi2=chi2 / dof,
        log_likelihood=log_l,
        aic=aic,
        bic=bic,
        laplace_log_evidence=laplace_ln_z,
        n_params=n_params,
        n_channels=int(lam2.size),
        n_starts=len(starts),
        success=bool(best_res.success),
        model_q=q_mod,
        model_u=u_mod,
        residual_q=q - q_mod,
        residual_u=u - u_mod,
        lambda_sq_ref_m2=lam_ref,
        n_active_bounds=n_active_bounds,
        n_regularized_eigs=n_reg_eigs,
    )
