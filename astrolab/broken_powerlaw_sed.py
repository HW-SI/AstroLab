"""Multi-wavelength broken power-law synchrotron SED fitting and cooling-break inversion.

General-purpose analysis primitives for compact-jet and non-thermal synchrotron spectra
across X-ray binaries, microquasars, and active galactic nuclei:

- Weighted and unweighted log-log power-law spectral fitting with orthogonal pivot
  frequency to eliminate intercept-slope covariance.
- Analytical intersection of optically thick and optically thin synchrotron power-law
  branches with both first-order Gaussian covariance propagation and extreme-envelope
  corner bounds (suitable for non-Gaussian or limit-bounded spectral constraints).
- Overflow-safe sharp and smoothly curved (Granot-Sari / Beuermann) broken power-law
  models and non-linear least-squares fitting.
- Soft-state exponential-decay thermal disc subtraction in magnitude space to isolate
  hard-state non-thermal jet excesses across optical/NIR bands.
- Analytical unbroken and cooling-broken synchrotron band luminosity extrapolation
  (exact integral vs. midpoint-box comparison) and monotonic root-finding inversion of
  the high-energy synchrotron cooling-break frequency.

Unit conventions
----------------
Frequencies are in ``Hz``, flux densities in ``mJy`` (or dimensionless ratios for
relative light-curve subtraction), luminosities in ``erg s^-1``, monochromatic
luminosities in ``erg s^-1 Hz^-1``, photon energies in ``keV``, and times in ``days``.
Spectral indices follow the radio/astrophysical convention ``F_nu ~ nu^alpha``.

References
----------
- Blandford & Konigl (1979), ApJ 232, 34
- Granot & Sari (2002), ApJ 568, 820
- Buxton & Bailyn (2004), ApJ 615, 880
- Russell et al. (2013), MNRAS 429, 815
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq, least_squares

__all__ = [
    "H_PLANCK_EV_S",
    "KEV_TO_HZ",
    "PowerLawFit",
    "BreakIntersection",
    "SmoothBrokenPowerLawFit",
    "ExponentialDecaySubtraction",
    "fit_log_power_law",
    "intersect_power_law_branches",
    "broken_power_law_flux",
    "fit_smooth_broken_power_law",
    "subtract_exponential_decay_component",
    "extrapolate_synchrotron_band_luminosity",
    "infer_cooling_break_frequency",
]

FloatArray = NDArray[np.float64]

# Exact SI 2019 Planck constant in eV s (h / e)
H_PLANCK_EV_S: float = 6.62607015e-34 / 1.602176634e-19
KEV_TO_HZ: float = 1.0e3 / H_PLANCK_EV_S
_LN10: float = math.log(10.0)


@dataclass(frozen=True)
class PowerLawFit:
    """Log10-log10 power-law fit ``log10 F = log10_norm + alpha * log10(nu / nu_ref)``."""

    alpha: float
    alpha_err: float
    log10_norm: float
    log10_norm_err: float
    nu_ref_hz: float
    cov_log10: FloatArray
    chi2: float
    dof: int
    n_points: int
    weighted: bool


@dataclass(frozen=True)
class BreakIntersection:
    """Intersection of optically thick and thin power-law branches with dual error estimates."""

    log10_nu_break_hz: float
    nu_break_hz: float
    log10_flux_break_mjy: float
    flux_break_mjy: float
    log10_nu_err_gauss: float
    log10_flux_err_gauss: float
    log10_nu_min_env: float
    log10_nu_max_env: float
    log10_flux_min_env: float
    log10_flux_max_env: float
    n_sigma: float


@dataclass(frozen=True)
class SmoothBrokenPowerLawFit:
    """Result of non-linear sharp or smoothly curved broken power-law SED fitting."""

    nu_break_hz: float
    nu_break_err_hz: float
    flux_break_mjy: float
    flux_break_err_mjy: float
    alpha_thick: float
    alpha_thick_err: float
    alpha_thin: float
    alpha_thin_err: float
    smoothness: float | None
    chi2: float
    dof: int
    success: bool


@dataclass(frozen=True)
class ExponentialDecaySubtraction:
    """Result of extrapolating a soft-state exponential flux decay into a hard-state epoch."""

    tau_days: float
    tau_err_days: float
    decay_rate_mag_per_day: float
    decay_rate_err: float
    mag_extrap: float
    mag_extrap_err: float
    disc_fraction: float
    disc_fraction_err: float
    excess_fraction: float
    excess_fraction_err: float
    n_soft_points: int


def _positive_1d(arr: ArrayLike, name: str) -> FloatArray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 1 or out.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array.")
    if np.any(~np.isfinite(out)) or np.any(out <= 0.0):
        raise ValueError(f"{name} must contain finite strictly positive values.")
    return out


def _positive_scalar(val: float, name: str) -> float:
    x = float(val)
    if not math.isfinite(x) or x <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return x


def _power_law_integral_segment(
    nu_lo: float, nu_hi: float, alpha: float, nu_ref: float, l_nu_ref: float
) -> float:
    """Exact integral of ``l_nu_ref * (nu / nu_ref)^alpha`` over ``[nu_lo, nu_hi]``.

    Uses ``expm1`` near ``alpha = -1`` so there is zero 0/0 cancellation.
    """
    if nu_hi <= nu_lo:
        return 0.0
    p1 = alpha + 1.0
    ln_ratio = math.log(nu_hi / nu_lo)
    # Factor out l_nu_ref * nu_lo * (nu_lo / nu_ref)^alpha for overflow safety
    base = l_nu_ref * nu_lo * ((nu_lo / nu_ref) ** alpha)
    if abs(p1 * ln_ratio) < 1.0e-7:
        x = p1 * ln_ratio
        return base * ln_ratio * (1.0 + 0.5 * x + (x * x) / 6.0 + (x * x * x) / 24.0)
    return base * math.expm1(p1 * ln_ratio) / p1


def fit_log_power_law(
    nu_hz: ArrayLike,
    flux_mjy: ArrayLike,
    flux_err_mjy: ArrayLike | None = None,
    *,
    log10_flux_err_dex: ArrayLike | None = None,
    nu_ref_hz: float | None = None,
    scale_cov_by_chi2: bool | None = None,
) -> PowerLawFit:
    """Fit ``F_nu = F_ref * (nu / nu_ref)^alpha`` in base-10 log-log space.

    When ``nu_ref_hz`` is omitted, sets the pivot to the (weighted) geometric mean of
    ``nu_hz``, making the intercept and slope estimators strictly orthogonal.
    """
    nu = _positive_1d(nu_hz, "nu_hz")
    fl = _positive_1d(flux_mjy, "flux_mjy")
    if nu.size != fl.size:
        raise ValueError("nu_hz and flux_mjy must have identical lengths.")
    if nu.size < 2:
        raise ValueError("At least 2 data points are required to fit a power law.")

    if flux_err_mjy is not None and log10_flux_err_dex is not None:
        raise ValueError("Specify at most one of flux_err_mjy or log10_flux_err_dex.")

    x = np.log10(nu)
    y = np.log10(fl)
    if float(np.ptp(x)) <= 0.0:
        raise ValueError("nu_hz must contain at least two distinct frequencies.")

    weighted = (flux_err_mjy is not None) or (log10_flux_err_dex is not None)
    if flux_err_mjy is not None:
        ferr = _positive_1d(flux_err_mjy, "flux_err_mjy")
        if ferr.size != nu.size:
            raise ValueError("flux_err_mjy must match nu_hz length.")
        sigma_y = ferr / (fl * _LN10)
    elif log10_flux_err_dex is not None:
        sigma_y = _positive_1d(log10_flux_err_dex, "log10_flux_err_dex")
        if sigma_y.size != nu.size:
            raise ValueError("log10_flux_err_dex must match nu_hz length.")
    else:
        sigma_y = np.ones_like(y)

    w = 1.0 / (sigma_y * sigma_y)
    w_sum = float(np.sum(w))
    x_bar = float(np.sum(w * x) / w_sum)
    y_bar = float(np.sum(w * y) / w_sum)
    dx_c = x - x_bar
    dy_c = y - y_bar
    s_wxx = float(np.sum(w * dx_c * dx_c))
    if s_wxx <= 0.0:
        raise ValueError("Singular design matrix in log-log power-law fit.")

    b_hat = float(np.sum(w * dx_c * dy_c) / s_wxx)
    resid = dy_c - b_hat * dx_c
    chi2 = float(np.sum(w * resid * resid))
    dof = int(nu.size - 2)

    if nu_ref_hz is None:
        x_ref = x_bar
        nu_ref = 10.0**x_ref
        a_hat = y_bar
        cov_base = np.array([[1.0 / w_sum, 0.0], [0.0, 1.0 / s_wxx]], dtype=np.float64)
    else:
        nu_ref = _positive_scalar(nu_ref_hz, "nu_ref_hz")
        x_ref = math.log10(nu_ref)
        delta_x = x_ref - x_bar
        a_hat = y_bar + b_hat * delta_x
        # Exact Jacobian shift from orthogonal pivot x_bar to custom x_ref:
        # [a_ref, b]^T = [[1, delta_x], [0, 1]] [a_bar, b]^T
        cov_base = np.array(
            [
                [1.0 / w_sum + (delta_x * delta_x) / s_wxx, delta_x / s_wxx],
                [delta_x / s_wxx, 1.0 / s_wxx],
            ],
            dtype=np.float64,
        )

    use_chi2_scale = (not weighted) if scale_cov_by_chi2 is None else bool(scale_cov_by_chi2)
    if use_chi2_scale:
        if dof > 0:
            cov = cov_base * (chi2 / float(dof))
        else:
            cov = np.full((2, 2), np.nan, dtype=np.float64)
    else:
        cov = cov_base

    norm_err = (
        float(math.sqrt(cov[0, 0])) if np.isfinite(cov[0, 0]) and cov[0, 0] >= 0.0 else math.nan
    )
    alpha_err = (
        float(math.sqrt(cov[1, 1])) if np.isfinite(cov[1, 1]) and cov[1, 1] >= 0.0 else math.nan
    )

    return PowerLawFit(
        alpha=float(b_hat),
        alpha_err=alpha_err,
        log10_norm=float(a_hat),
        log10_norm_err=norm_err,
        nu_ref_hz=float(nu_ref),
        cov_log10=cov,
        chi2=chi2,
        dof=dof,
        n_points=int(nu.size),
        weighted=weighted,
    )


def intersect_power_law_branches(
    thick_fit: PowerLawFit,
    thin_fit: PowerLawFit,
    *,
    n_sigma: float = 1.0,
) -> BreakIntersection:
    """Intersect optically thick and optically thin power-law fits to locate ``(nu_b, F_b)``.

    Computes both:
    1. Exact first-order Gaussian covariance propagation using the full 2x2 covariance
       matrices of both fits;
    2. Extreme-envelope bounds over all 16 ``+/- n_sigma`` corner perturbations of
       ``(log10_norm, alpha)`` for each branch (following Russell et al. 2013 §2).
    """
    ns = _positive_scalar(n_sigma, "n_sigma")
    da = thick_fit.alpha - thin_fit.alpha
    if da <= 0.0:
        raise ValueError(
            "Optically thick slope must strictly exceed optically thin slope for a turnover "
            f"(got {thick_fit.alpha:.4f} <= {thin_fit.alpha:.4f})."
        )

    x1 = math.log10(thick_fit.nu_ref_hz)
    x2 = math.log10(thin_fit.nu_ref_hz)
    a1, m1 = thick_fit.log10_norm, thick_fit.alpha
    a2, m2 = thin_fit.log10_norm, thin_fit.alpha

    def _solve_xy(c1: float, s1: float, c2: float, s2: float) -> tuple[float, float]:
        xb = ((c2 - s2 * x2) - (c1 - s1 * x1)) / (s1 - s2)
        yb = c1 + s1 * (xb - x1)
        return xb, yb

    xb, yb = _solve_xy(a1, m1, a2, m2)

    # First-order Gaussian covariance propagation
    # xb = [(a2 - m2*x2) - (a1 - m1*x1)] / (m1 - m2)
    # dxb/da1 = -1/da, dxb/dm1 = (x1 - xb)/da, dxb/da2 = +1/da, dxb/dm2 = (xb - x2)/da
    # yb = a1 + m1*(xb - x1)
    # dyb/da1 = -m2/da, dyb/dm1 = m2*(x1 - xb)/da, dyb/da2 = m1/da, dyb/dm2 = m1*(xb - x2)/da
    g_x1 = np.array([-1.0 / da, (x1 - xb) / da], dtype=np.float64)
    g_x2 = np.array([1.0 / da, (xb - x2) / da], dtype=np.float64)
    g_y1 = np.array([-m2 / da, m2 * (x1 - xb) / da], dtype=np.float64)
    g_y2 = np.array([m1 / da, m1 * (xb - x2) / da], dtype=np.float64)

    if np.all(np.isfinite(thick_fit.cov_log10)) and np.all(np.isfinite(thin_fit.cov_log10)):
        var_x = float(g_x1 @ thick_fit.cov_log10 @ g_x1 + g_x2 @ thin_fit.cov_log10 @ g_x2)
        var_y = float(g_y1 @ thick_fit.cov_log10 @ g_y1 + g_y2 @ thin_fit.cov_log10 @ g_y2)
        sx = math.sqrt(max(var_x, 0.0))
        sy = math.sqrt(max(var_y, 0.0))
    else:
        sx = math.nan
        sy = math.nan

    # Extreme-envelope corner intersections over +/- n_sigma perturbations.
    # Propagate NaN whenever any branch parameter uncertainty is undefined (e.g. unweighted dof=0).
    all_errs_finite = all(
        math.isfinite(v)
        for v in (
            thick_fit.log10_norm_err,
            thick_fit.alpha_err,
            thin_fit.log10_norm_err,
            thin_fit.alpha_err,
        )
    )

    x_corners: list[float] = []
    y_corners: list[float] = []
    valid_all = all_errs_finite
    if all_errs_finite:
        da1 = ns * thick_fit.log10_norm_err
        dm1 = ns * thick_fit.alpha_err
        da2 = ns * thin_fit.log10_norm_err
        dm2 = ns * thin_fit.alpha_err
        for s_a1 in (-1.0, 1.0):
            for s_m1 in (-1.0, 1.0):
                for s_a2 in (-1.0, 1.0):
                    for s_m2 in (-1.0, 1.0):
                        c1 = a1 + s_a1 * da1
                        sl1 = m1 + s_m1 * dm1
                        c2 = a2 + s_a2 * da2
                        sl2 = m2 + s_m2 * dm2
                        if sl1 <= sl2:
                            valid_all = False
                            continue
                        xc, yc = _solve_xy(c1, sl1, c2, sl2)
                        x_corners.append(xc)
                        y_corners.append(yc)

    if valid_all and x_corners:
        x_lo, x_hi = min(x_corners), max(x_corners)
        y_lo, y_hi = min(y_corners), max(y_corners)
    else:
        x_lo = x_hi = y_lo = y_hi = math.nan

    return BreakIntersection(
        log10_nu_break_hz=float(xb),
        nu_break_hz=float(10.0**xb),
        log10_flux_break_mjy=float(yb),
        flux_break_mjy=float(10.0**yb),
        log10_nu_err_gauss=float(sx),
        log10_flux_err_gauss=float(sy),
        log10_nu_min_env=float(x_lo),
        log10_nu_max_env=float(x_hi),
        log10_flux_min_env=float(y_lo),
        log10_flux_max_env=float(y_hi),
        n_sigma=ns,
    )


def broken_power_law_flux(
    nu_hz: ArrayLike,
    nu_break_hz: float,
    flux_break_mjy: float,
    alpha_thick: float,
    alpha_thin: float,
    *,
    smoothness: float | None = None,
) -> FloatArray:
    """Evaluate a sharp or smoothly curved concave broken power-law synchrotron spectrum.

    Uses asymptotic normalization so both low-frequency (``nu << nu_b``) and
    high-frequency (``nu >> nu_b``) branches match ``flux_break_mjy * (nu / nu_b)^alpha``
    for every ``smoothness > 0``, converging uniformly to the sharp broken power law as
    ``smoothness -> infinity``. At ``nu = nu_b``, the smooth flux is ``2^(-1/s) * flux_break``.
    """
    nu = _positive_1d(nu_hz, "nu_hz")
    nu_b = _positive_scalar(nu_break_hz, "nu_break_hz")
    f_b = _positive_scalar(flux_break_mjy, "flux_break_mjy")
    a1 = float(alpha_thick)
    a2 = float(alpha_thin)
    if not (math.isfinite(a1) and math.isfinite(a2)):
        raise ValueError("alpha_thick and alpha_thin must be finite.")
    if a1 <= a2:
        raise ValueError(f"Require alpha_thick > alpha_thin for a turnover (got {a1} <= {a2}).")

    # Use log-difference to avoid nu / nu_b underflow or overflow across extreme dynamic ranges
    u = np.log(nu) - math.log(nu_b)
    sharp_exp = np.where(u <= 0.0, a1 * u, a2 * u)
    if smoothness is None:
        return np.exp(math.log(f_b) + sharp_exp)

    s = _positive_scalar(smoothness, "smoothness")
    # Exact overflow-safe rewrite of Granot-Sari / Beuermann concave turnover:
    # -logaddexp(-s * a1 * u, -s * a2 * u) / s == sharp_exp - log1p(exp(-s * d)) / s
    # where d = (a1 - a2) * |u| >= 0. Avoids s * d overflow for arbitrarily large s (e.g. 1e308).
    d = (a1 - a2) * np.abs(u)
    safe = d <= (700.0 / s)
    corr = np.zeros_like(u)
    if np.any(safe):
        corr[safe] = np.log1p(np.exp(-s * d[safe])) / s
    return np.exp(math.log(f_b) + sharp_exp - corr)


def fit_smooth_broken_power_law(
    nu_hz: ArrayLike,
    flux_mjy: ArrayLike,
    *,
    log10_flux_err_dex: ArrayLike | None = None,
    smoothness: float | None = None,
    p0: tuple[float, float, float, float] | None = None,
) -> SmoothBrokenPowerLawFit:
    """Fit a sharp or smoothly curved broken power law in ``log10 F_nu`` space.

    Parameters
    ----------
    p0 : tuple of 4 floats, optional
        Initial guess ``(log10_nu_b, log10_flux_b, alpha_thick, alpha_thin)``.
    """
    nu = _positive_1d(nu_hz, "nu_hz")
    fl = _positive_1d(flux_mjy, "flux_mjy")
    if nu.size != fl.size or nu.size < 5:
        raise ValueError("At least 5 matching (nu_hz, flux_mjy) points are required.")

    order = np.argsort(nu)
    nu = nu[order]
    fl = fl[order]
    y_obs = np.log10(fl)
    if log10_flux_err_dex is not None:
        sigma_raw = _positive_1d(log10_flux_err_dex, "log10_flux_err_dex")
        if sigma_raw.size != nu.size:
            raise ValueError("log10_flux_err_dex must match nu_hz length.")
        sigma = sigma_raw[order]
        weighted = True
    else:
        sigma = np.ones_like(y_obs)
        weighted = False

    if smoothness is not None:
        s_val: float | None = _positive_scalar(smoothness, "smoothness")
    else:
        s_val = None

    x_min, x_max = float(np.log10(nu[0])), float(np.log10(nu[-1]))
    if p0 is None:
        i_peak = int(np.argmax(y_obs))
        x_init = float(np.clip(np.log10(nu[i_peak]), x_min + 0.05, x_max - 0.05))
        y_init = float(y_obs[i_peak])
        a1_init, a2_init = 0.1, -0.8
    else:
        x_init, y_init, a1_init, a2_init = (float(v) for v in p0)
        if a1_init <= a2_init:
            raise ValueError("Initial guess must satisfy alpha_thick > alpha_thin.")

    # Parameterize delta_alpha = alpha_thick - alpha_thin > 0 to enforce strict concavity
    theta0 = np.array([x_init, y_init, a1_init, a1_init - a2_init], dtype=np.float64)
    lb = np.array([x_min, -30.0, -2.0, 1.0e-3], dtype=np.float64)
    ub = np.array([x_max, 30.0, 3.0, 10.0], dtype=np.float64)
    theta0 = np.clip(theta0, lb + 1.0e-6, ub - 1.0e-6)

    def _resid(theta: FloatArray) -> FloatArray:
        xb, yb, a1, da = theta
        a2 = a1 - da
        model = broken_power_law_flux(nu, 10.0**xb, 10.0**yb, a1, a2, smoothness=s_val)
        return (np.log10(model) - y_obs) / sigma

    res = least_squares(_resid, theta0, bounds=(lb, ub), method="trf", ftol=1e-12, xtol=1e-12)
    xb, yb, a1, da = (float(v) for v in res.x)
    a2 = a1 - da
    chi2 = float(np.sum(res.fun * res.fun))
    dof = int(nu.size - 4)

    # Approximate covariance from Jacobian
    jtj = res.jac.T @ res.jac
    try:
        cov = np.linalg.inv(jtj)
        if not weighted and dof > 0:
            cov = cov * (chi2 / float(dof))
        s_xb = math.sqrt(max(float(cov[0, 0]), 0.0))
        s_yb = math.sqrt(max(float(cov[1, 1]), 0.0))
        s_a1 = math.sqrt(max(float(cov[2, 2]), 0.0))
        # Var(a2) = Var(a1 - da) = Var(a1) + Var(da) - 2 Cov(a1, da)
        var_a2 = float(cov[2, 2] + cov[3, 3] - 2.0 * cov[2, 3])
        s_a2 = math.sqrt(max(var_a2, 0.0))
    except np.linalg.LinAlgError:
        s_xb = s_yb = s_a1 = s_a2 = math.nan

    nu_b = 10.0**xb
    f_b = 10.0**yb
    return SmoothBrokenPowerLawFit(
        nu_break_hz=nu_b,
        nu_break_err_hz=nu_b * _LN10 * s_xb if math.isfinite(s_xb) else math.nan,
        flux_break_mjy=f_b,
        flux_break_err_mjy=f_b * _LN10 * s_yb if math.isfinite(s_yb) else math.nan,
        alpha_thick=a1,
        alpha_thick_err=s_a1,
        alpha_thin=a2,
        alpha_thin_err=s_a2,
        smoothness=s_val,
        chi2=chi2,
        dof=dof,
        success=bool(res.success),
    )


def subtract_exponential_decay_component(
    t_soft: ArrayLike,
    mag_soft: ArrayLike,
    t_target: float,
    mag_target: float,
    *,
    mag_soft_err: ArrayLike | None = None,
    mag_target_err: float = 0.0,
) -> ExponentialDecaySubtraction:
    """Fit a soft-state exponential flux decay in magnitudes and subtract it at ``t_target``.

    An exponential flux decay ``F_disc(t) = F_0 exp(-(t - t_0) / tau)`` is linear in
    magnitude: ``m_disc(t) = m_0 + k (t - t_ref)`` with ``k = 2.5 / (tau * ln 10) > 0``.
    The extrapolated disc fraction at ``t_target`` is ``10^(-0.4 * (m_extrap - m_target))``
    and the non-thermal jet excess fraction is ``1 - disc_fraction``.
    """
    t = np.asarray(t_soft, dtype=np.float64)
    m = np.asarray(mag_soft, dtype=np.float64)
    if t.ndim != 1 or m.ndim != 1 or t.size != m.size or t.size < 3:
        raise ValueError("t_soft and mag_soft must be matching 1D arrays with >= 3 points.")
    if np.any(~np.isfinite(t)) or np.any(~np.isfinite(m)) or float(np.ptp(t)) <= 0.0:
        raise ValueError("t_soft and mag_soft must be finite with non-zero time span.")

    t_tgt = float(t_target)
    m_tgt = float(mag_target)
    m_tgt_err = float(mag_target_err)
    if not (math.isfinite(t_tgt) and math.isfinite(m_tgt) and math.isfinite(m_tgt_err)):
        raise ValueError("t_target, mag_target, and mag_target_err must be finite.")
    if m_tgt_err < 0.0:
        raise ValueError("mag_target_err must be non-negative.")

    if mag_soft_err is not None:
        sig = _positive_1d(mag_soft_err, "mag_soft_err")
        if sig.size != t.size:
            raise ValueError("mag_soft_err must match t_soft length.")
        weighted = True
    else:
        sig = np.ones_like(m)
        weighted = False

    w = 1.0 / (sig * sig)
    w_sum = float(np.sum(w))
    t_ref = float(np.sum(w * t) / w_sum)
    m0 = float(np.sum(w * m) / w_sum)
    dt = t - t_ref
    dm = m - m0
    s_wtt = float(np.sum(w * dt * dt))
    k = float(np.sum(w * dt * dm) / s_wtt)

    resid = dm - k * dt
    dof = int(t.size - 2)
    s2 = 1.0 if weighted else float(np.sum(w * resid * resid)) / float(dof)
    var_m0 = s2 / w_sum
    var_k = s2 / s_wtt
    k_err = math.sqrt(max(var_k, 0.0))

    dt_tgt = t_tgt - t_ref
    m_ext = m0 + k * dt_tgt
    m_ext_err = math.sqrt(max(var_m0 + (dt_tgt * dt_tgt) * var_k, 0.0))

    # Exponential e-folding timescale tau = 2.5 / (k * ln 10)
    if k > 0.0:
        tau = 2.5 / (k * _LN10)
        tau_err = tau * (k_err / k)
    else:
        tau = math.nan
        tau_err = math.nan

    f_disc = 10.0 ** (-0.4 * (m_ext - m_tgt))
    sig_dm = math.hypot(m_ext_err, m_tgt_err)
    f_disc_err = f_disc * (0.4 * _LN10) * sig_dm
    f_exc = 1.0 - f_disc

    return ExponentialDecaySubtraction(
        tau_days=float(tau),
        tau_err_days=float(tau_err),
        decay_rate_mag_per_day=float(k),
        decay_rate_err=float(k_err),
        mag_extrap=float(m_ext),
        mag_extrap_err=float(m_ext_err),
        disc_fraction=float(f_disc),
        disc_fraction_err=float(f_disc_err),
        excess_fraction=float(f_exc),
        excess_fraction_err=float(f_disc_err),
        n_soft_points=int(t.size),
    )


def extrapolate_synchrotron_band_luminosity(
    nu_break_hz: float,
    l_nu_break_erg_s_hz: float,
    alpha_thin: float,
    e_min_kev: float = 2.0,
    e_max_kev: float = 10.0,
    *,
    nu_cool_hz: float | None = None,
    delta_alpha_cool: float = -0.5,
    method: str = "exact_integral",
    bolometric_factor: float = 1.0,
) -> float:
    """Extrapolate optically thin synchrotron power law from ``nu_break_hz`` to ``[e_min, e_max]``.

    Parameters
    ----------
    nu_break_hz : float
        Self-absorption jet break frequency (Hz).
    l_nu_break_erg_s_hz : float
        Monochromatic luminosity at ``nu_break_hz`` (``erg s^-1 Hz^-1``).
    alpha_thin : float
        Optically thin spectral index below any cooling break (``F_nu ~ nu^alpha_thin``).
    e_min_kev, e_max_kev : float
        Target energy band bounds in keV (default ``2.0`` to ``10.0`` keV).
    nu_cool_hz : float, optional
        High-energy synchrotron cooling break frequency (Hz), above which the spectral
        index steepens to ``alpha_thin + delta_alpha_cool``. Must satisfy
        ``nu_cool_hz >= nu_break_hz`` when provided.
    delta_alpha_cool : float, optional
        Spectral steepening above ``nu_cool_hz`` (default ``-0.5`` for continuous injection).
    method : {'exact_integral', 'midpoint_box'}
        ``'exact_integral'`` integrates ``L_nu(nu) dnu`` analytically across the band;
        ``'midpoint_box'`` evaluates ``L_nu(sqrt(nu_min * nu_max)) * (nu_max - nu_min)``
        for auditing narrow-band box approximations.
    bolometric_factor : float, optional
        Multiplicative bolometric correction (default ``1.0``; e.g. ``5.0`` to match
        ``L_bol ~ 5 * L_{2-10 keV}``).
    """
    nu_b = _positive_scalar(nu_break_hz, "nu_break_hz")
    l_b = _positive_scalar(l_nu_break_erg_s_hz, "l_nu_break_erg_s_hz")
    a1 = float(alpha_thin)
    da_c = float(delta_alpha_cool)
    bf = _positive_scalar(bolometric_factor, "bolometric_factor")
    e1 = _positive_scalar(e_min_kev, "e_min_kev")
    e2 = _positive_scalar(e_max_kev, "e_max_kev")
    if e2 <= e1:
        raise ValueError("Require e_max_kev > e_min_kev.")
    if not (math.isfinite(a1) and math.isfinite(da_c)):
        raise ValueError("alpha_thin and delta_alpha_cool must be finite.")
    if method not in {"exact_integral", "midpoint_box"}:
        raise ValueError("method must be 'exact_integral' or 'midpoint_box'.")

    nu1 = e1 * KEV_TO_HZ
    nu2 = e2 * KEV_TO_HZ
    if nu1 < nu_b:
        raise ValueError(
            "Lower band edge (e_min_kev * KEV_TO_HZ) must be >= nu_break_hz "
            "for optically thin synchrotron extrapolation."
        )

    if nu_cool_hz is not None:
        if math.isinf(nu_cool_hz) and nu_cool_hz > 0.0:
            nu_c: float | None = None
        else:
            nu_c = _positive_scalar(nu_cool_hz, "nu_cool_hz")
            if nu_c < nu_b:
                raise ValueError("nu_cool_hz must be >= nu_break_hz.")
    else:
        nu_c = None

    a2 = a1 + da_c

    def _l_nu(freq: float) -> float:
        if nu_c is None or freq <= nu_c:
            return l_b * ((freq / nu_b) ** a1)
        l_c = l_b * ((nu_c / nu_b) ** a1)
        return l_c * ((freq / nu_c) ** a2)

    if method == "midpoint_box":
        nu_mid = math.sqrt(nu1 * nu2)
        return float(bf * _l_nu(nu_mid) * (nu2 - nu1))

    if nu_c is None or nu_c >= nu2:
        lum = _power_law_integral_segment(nu1, nu2, a1, nu_b, l_b)
    elif nu_c <= nu1:
        l_c = l_b * ((nu_c / nu_b) ** a1)
        lum = _power_law_integral_segment(nu1, nu2, a2, nu_c, l_c)
    else:
        l_c = l_b * ((nu_c / nu_b) ** a1)
        lum = _power_law_integral_segment(nu1, nu_c, a1, nu_b, l_b) + _power_law_integral_segment(
            nu_c, nu2, a2, nu_c, l_c
        )
    return float(bf * lum)


def infer_cooling_break_frequency(
    nu_break_hz: float,
    l_nu_break_erg_s_hz: float,
    l_band_obs_erg_s: float,
    alpha_thin: float,
    e_min_kev: float = 2.0,
    e_max_kev: float = 10.0,
    *,
    delta_alpha_cool: float = -0.5,
    bolometric_factor: float = 1.0,
) -> float:
    """Invert the maximum allowed synchrotron cooling break ``nu_cool`` (Hz).

    Solves ``extrapolate_synchrotron_band_luminosity(..., nu_cool_hz=nu_cool) == l_band_obs``
    assuming ``delta_alpha_cool < 0`` steepening above ``nu_cool``.

    Returns
    -------
    float
        - ``+inf`` if the unbroken extrapolation is already ``<= l_band_obs_erg_s``
          (no cooling break required below ``e_max_kev``);
        - ``nan`` if even placing ``nu_cool = nu_break_hz`` still overshoots
          ``l_band_obs_erg_s`` (requires steeper ``alpha_thin`` or an exponential cutoff);
        - Otherwise the unique cooling-break frequency ``nu_cool`` in ``[nu_break_hz, nu_max]``.
    """
    nu_b = _positive_scalar(nu_break_hz, "nu_break_hz")
    _positive_scalar(l_nu_break_erg_s_hz, "l_nu_break_erg_s_hz")
    l_obs = _positive_scalar(l_band_obs_erg_s, "l_band_obs_erg_s")
    da_c = float(delta_alpha_cool)
    if not math.isfinite(da_c) or da_c >= 0.0:
        raise ValueError("delta_alpha_cool must be finite and strictly negative.")
    e2 = _positive_scalar(e_max_kev, "e_max_kev")
    nu_hi = e2 * KEV_TO_HZ
    if nu_hi <= nu_b:
        raise ValueError("Upper band edge must exceed nu_break_hz.")

    l_unbroken = extrapolate_synchrotron_band_luminosity(
        nu_b,
        l_nu_break_erg_s_hz,
        alpha_thin,
        e_min_kev,
        e_max_kev,
        nu_cool_hz=None,
        delta_alpha_cool=da_c,
        bolometric_factor=bolometric_factor,
    )
    if l_unbroken <= l_obs:
        return math.inf

    l_min = extrapolate_synchrotron_band_luminosity(
        nu_b,
        l_nu_break_erg_s_hz,
        alpha_thin,
        e_min_kev,
        e_max_kev,
        nu_cool_hz=nu_b,
        delta_alpha_cool=da_c,
        bolometric_factor=bolometric_factor,
    )
    if l_min > l_obs:
        return math.nan
    if math.isclose(l_min, l_obs, rel_tol=1.0e-12, abs_tol=0.0):
        return float(nu_b)

    ln_lo = math.log(nu_b)
    ln_hi = math.log(nu_hi)

    def _f(ln_nc: float) -> float:
        nu_c_try = nu_b if ln_nc <= ln_lo else math.exp(ln_nc)
        l_try = extrapolate_synchrotron_band_luminosity(
            nu_b,
            l_nu_break_erg_s_hz,
            alpha_thin,
            e_min_kev,
            e_max_kev,
            nu_cool_hz=nu_c_try,
            delta_alpha_cool=da_c,
            bolometric_factor=bolometric_factor,
        )
        return math.log(l_try / l_obs)

    if _f(ln_lo) >= 0.0:
        return float(nu_b)
    if _f(ln_hi) <= 0.0:
        return math.inf

    ln_sol = brentq(_f, ln_lo, ln_hi, xtol=1.0e-13, rtol=1.0e-13)
    return float(max(math.exp(ln_sol), nu_b))
