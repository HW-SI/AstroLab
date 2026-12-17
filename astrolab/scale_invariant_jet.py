"""Scale-invariant compact-jet scaling laws and log-log population regressions.

General-purpose analytical and statistical primitives for self-absorbed conical
relativistic jets across black-hole X-ray binaries, neutron-star X-ray binaries,
low-luminosity AGN, and radio-loud quasars (Blandford & Konigl 1979; Falcke &
Biermann 1995; Heinz & Sunyaev 2003; Markoff et al. 2003; Russell et al. 2013):

- Exact Heinz & Sunyaev (2003) scale-invariant scaling exponents for jet break
  frequency ``nu_b(M_BH, mdot, p)`` and flat/inverted monochromatic jet luminosity
  ``L_nu(M_BH, mdot, alpha_thick)``, with an explicit audit convention for the
  factor-of-two typo in Russell et al. (2013) Eq. (6).
- Generalized break-vs-luminosity and jet-vs-X-ray exponents supporting radiatively
  inefficient (``L_X ~ mdot^2``) vs. radiatively efficient (``L_X ~ mdot``) inflows,
  variable jet radiative efficiency (``eta ~ mdot^beta``), and truncated-disc
  acceleration-zone anchoring (``R_FAZ ~ L_X^zeta``).
- Exact parameter-box exponent envelopes across observational ranges of electron index
  ``p`` and optically thick slope ``alpha_thick``, black-hole mass scatter factors,
  and analytical radiative-efficiency ``beta`` inversion.
- Exact Eddington luminosity conventions (pure hydrogen, solar composition, or custom
  constant) and log-log power-law population regression with bootstrap uncertainty and
  intrinsic scatter diagnostics.

Unit conventions
----------------
Masses are in ``M_sun``, luminosities in ``erg s^-1``, monochromatic luminosities in
``erg s^-1 Hz^-1``, and frequencies in ``Hz``. Spectral indices follow ``F_nu ~ nu^alpha``
(the opposite sign of Heinz & Sunyaev 2003's ``nu^-alpha`` notation).

References
----------
- Falcke & Biermann (1995), A&A 293, 665
- Heinz & Sunyaev (2003), MNRAS 343, L59
- Markoff et al. (2003), A&A 397, 645
- Russell et al. (2013), MNRAS 429, 815
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from astropy import constants as const
from astropy import units as u
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "C_EDD_PURE_H_ERG_S",
    "C_EDD_SOLAR_ERG_S",
    "JetScalingExponents",
    "ExponentEnvelope",
    "EfficiencyInversion",
    "LogLogScalingFit",
    "edd_luminosity_erg_s",
    "hs03_break_frequency_exponents",
    "hs03_monochromatic_luminosity_exponents",
    "hs03_break_vs_luminosity_exponents",
    "hs03_exponent_envelope",
    "mass_scatter_factor",
    "invert_efficiency_exponent_beta",
    "fit_loglog_scaling",
]

FloatArray = NDArray[np.float64]

# Pure-hydrogen Eddington luminosity per solar mass: 4 pi G M_sun m_p c / sigma_T
C_EDD_PURE_H_ERG_S: float = float(
    (4.0 * np.pi * const.G * const.M_sun * const.m_p * const.c / const.sigma_T).to_value(
        u.erg / u.s
    )
)
# Solar-composition (X = 0.70, mu_e = 2 / (1 + X)) Eddington luminosity per solar mass
C_EDD_SOLAR_ERG_S: float = C_EDD_PURE_H_ERG_S * (2.0 / 1.70)


@dataclass(frozen=True)
class JetScalingExponents:
    """Scale-invariant compact-jet power-law exponents."""

    dln_nub_dln_mdot: float
    dln_nub_dln_mass: float
    dln_lnu_dln_mdot: float
    dln_lnu_dln_mass: float
    dln_nub_dln_lnu_const_m: float
    dln_nub_dln_lnu_const_mdot: float
    dln_nub_dln_lx: float
    dln_lnu_dln_lx: float


@dataclass(frozen=True)
class ExponentEnvelope:
    """Min/max/midpoint/half-width range of a scaling exponent over ``(p, alpha_thick)``."""

    vmin: float
    vmax: float
    mid: float
    half_width: float


@dataclass(frozen=True)
class EfficiencyInversion:
    """Required jet radiative-efficiency scaling ``eta ~ mdot^beta`` for an observed slope."""

    beta: float
    implied_dln_lnu_dln_lx: float


@dataclass(frozen=True)
class LogLogScalingFit:
    """Log10-log10 power-law scaling regression with optional bootstrap confidence bounds."""

    slope: float
    slope_err: float
    intercept: float
    intercept_err: float
    x_pivot_log10: float
    rms_scatter_dex: float
    r_pearson: float
    n_points: int
    boot_slope_mean: float
    boot_slope_std: float
    boot_slope_lo68: float
    boot_slope_hi68: float


def _validate_p(p: float) -> float:
    pv = float(p)
    if not math.isfinite(pv) or pv <= 1.0:
        raise ValueError(f"Electron energy index p must be finite and > 1 (got {p}).")
    return pv


def _validate_convention(convention: str) -> str:
    if convention not in {"exact", "russell2013_eq6"}:
        raise ValueError("convention must be 'exact' or 'russell2013_eq6'.")
    return convention


def edd_luminosity_erg_s(
    m_bh_msun: float | ArrayLike,
    *,
    hydrogen_mass_fraction: float = 1.0,
    c_edd_override: float | None = None,
) -> float | FloatArray:
    """Compute Eddington luminosity ``L_Edd`` in ``erg s^-1`` for mass ``m_bh_msun``.

    For ionized H/He gas with hydrogen mass fraction ``X``, ``mu_e = 2 / (1 + X)``, so
    ``X = 1.0`` yields pure hydrogen (``1.257e38 erg s^-1 / M_sun``) and ``X = 0.70``
    yields solar composition (``1.479e38 erg s^-1 / M_sun``). Setting ``c_edd_override``
    (e.g. ``1.38e38``) uses that exact per-solar-mass coefficient directly.
    """
    arr = np.asarray(m_bh_msun, dtype=np.float64)
    is_scalar = arr.ndim == 0
    if np.any(~np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("m_bh_msun must be finite and strictly positive.")

    if c_edd_override is not None:
        coeff = float(c_edd_override)
        if not math.isfinite(coeff) or coeff <= 0.0:
            raise ValueError("c_edd_override must be finite and strictly positive.")
    else:
        xh = float(hydrogen_mass_fraction)
        if not math.isfinite(xh) or xh < 0.0 or xh > 1.0:
            raise ValueError("hydrogen_mass_fraction must lie in [0, 1].")
        coeff = C_EDD_PURE_H_ERG_S * (2.0 / (1.0 + xh))

    out = coeff * arr
    return float(out) if is_scalar else out


def hs03_break_frequency_exponents(
    p: float,
    *,
    convention: str = "exact",
) -> tuple[float, float]:
    """Return ``(dln nu_b / dln mdot, dln nu_b / dln M_BH)`` from Heinz & Sunyaev (2003).

    In scale-invariant self-absorbed conical jets with Eddington-scaled accretion rate
    ``mdot = Mdot / Mdot_Edd``, ``B ~ M^-1/2 mdot^1/2``, ``n_e ~ B^2 ~ M^-1 mdot``,
    and ``R ~ M`` yield ``tau_nu = alpha_nu R ~ M^-(p+2)/4 mdot^(p+6)/4 nu^-(p+4)/2 = 1``,
    hence::

        nu_b ~ mdot^((p + 6) / [2 (p + 4)]) * M_BH^(-(p + 2) / [2 (p + 4)]).

    Passing ``convention='russell2013_eq6'`` reproduces the published typo in Russell
    et al. (2013) Eq. (6), which omits the factor of 2 in the mass-exponent denominator.
    """
    pv = _validate_p(p)
    conv = _validate_convention(convention)
    a_mdot = (pv + 6.0) / (2.0 * (pv + 4.0))
    if conv == "exact":
        a_mass = -(pv + 2.0) / (2.0 * (pv + 4.0))
    else:
        a_mass = -(pv + 2.0) / (pv + 4.0)
    return float(a_mdot), float(a_mass)


def _validate_luminosity_formula(formula: str) -> str:
    if formula not in {"russell2013_eq7", "hs03_general"}:
        raise ValueError("luminosity_formula must be 'russell2013_eq7' or 'hs03_general'.")
    return formula


def hs03_monochromatic_luminosity_exponents(
    alpha_thick: float,
    *,
    p: float = 2.0,
    formula: str = "russell2013_eq7",
) -> tuple[float, float]:
    """Return ``(dln L_nu / dln mdot, dln L_nu / dln M_BH)`` (Heinz & Sunyaev 2003).

    Uses the ``F_nu ~ nu^(+alpha_thick)`` convention:

    - ``formula='russell2013_eq7'`` (default): fixed ``p = 2`` form used in Russell et al.
      (2013) Eq. (7) and Heinz & Sunyaev (2003) Eq. (13),
      ``L_nu ~ mdot^(17/12 - 2 alpha_thick / 3) * M_BH^(17/12 + alpha_thick / 3)``.
    - ``formula='hs03_general'``: exact arbitrary-``p`` Heinz & Sunyaev (2003) Eqs. (10b),
      (12b), and (14),
      ``dln L_nu / dln mdot = [2p + 13 - (p + 6) alpha_thick] / [2(p + 4)]`` and
      ``dln L_nu / dln M_BH = [2p + 13 + (p + 2) alpha_thick] / [2(p + 4)]``,
      which reduces identically to ``russell2013_eq7`` at ``p = 2``.
    """
    pv = _validate_p(p)
    form = _validate_luminosity_formula(formula)
    ath = float(alpha_thick)
    if not math.isfinite(ath) or ath < -1.0 or ath > 2.5:
        raise ValueError(f"alpha_thick must be finite and in [-1.0, 2.5] (got {alpha_thick}).")
    if form == "russell2013_eq7":
        b_mdot = 17.0 / 12.0 - (2.0 / 3.0) * ath
        b_mass = 17.0 / 12.0 + (1.0 / 3.0) * ath
    else:
        denom = 2.0 * (pv + 4.0)
        b_mdot = (2.0 * pv + 13.0 - (pv + 6.0) * ath) / denom
        b_mass = (2.0 * pv + 13.0 + (pv + 2.0) * ath) / denom
    return float(b_mdot), float(b_mass)


def hs03_break_vs_luminosity_exponents(
    p: float,
    alpha_thick: float,
    *,
    accretion_exponent_q: float = 2.0,
    eta_exponent_beta: float = 0.0,
    r_faz_lx_exponent: float = 0.0,
    convention: str = "exact",
    luminosity_formula: str = "russell2013_eq7",
) -> JetScalingExponents:
    """Compute generalized scale-invariant compact-jet break-vs-luminosity exponents.

    Parameters
    ----------
    p : float
        Non-thermal electron power-law index (``N(gamma) ~ gamma^-p``).
    alpha_thick : float
        Optically thick synchrotron spectral index (``F_nu ~ nu^alpha_thick``).
    accretion_exponent_q : float, optional
        Inflow X-ray radiative scaling ``L_X ~ mdot^q`` (``q = 2`` radiatively
        inefficient ADAF/RIAF; ``q = 1`` radiatively efficient flow).
    eta_exponent_beta : float, optional
        Variable jet radiative efficiency ``eta ~ mdot^beta`` modifying
        ``L_nu ~ eta * L_nu,HS03``.
    r_faz_lx_exponent : float, optional
        Acceleration-zone radius scaling ``R_FAZ ~ L_X^zeta`` (e.g. ``zeta = -1/3``
        for an inner-disc-anchored FAZ with ``R_disc ~ L_X^-1/3``), shifting
        ``nu_b ~ R_FAZ^-1 ~ L_X^(-zeta) = mdot^(-q * zeta)``.
    convention : {'exact', 'russell2013_eq6'}
        Selects exact Heinz & Sunyaev (2003) vs. Russell+2013 Eq. (6) mass exponent.
    luminosity_formula : {'russell2013_eq7', 'hs03_general'}
        Selects Russell+2013 Eq. (7) (fixed ``p = 2`` in ``L_nu``) vs. exact arbitrary-``p``
        Heinz & Sunyaev (2003) monochromatic luminosity scaling.
    """
    q = float(accretion_exponent_q)
    beta = float(eta_exponent_beta)
    zeta = float(r_faz_lx_exponent)
    if not math.isfinite(q) or q <= 0.0:
        raise ValueError("accretion_exponent_q must be finite and strictly positive.")
    if not (math.isfinite(beta) and math.isfinite(zeta)):
        raise ValueError("eta_exponent_beta and r_faz_lx_exponent must be finite.")

    a_mdot_0, a_mass = hs03_break_frequency_exponents(p, convention=convention)
    b_mdot_0, b_mass = hs03_monochromatic_luminosity_exponents(
        alpha_thick, p=p, formula=luminosity_formula
    )

    a_mdot = a_mdot_0 - q * zeta
    b_mdot = b_mdot_0 + beta
    if abs(b_mdot) < 1.0e-12 or abs(b_mass) < 1.0e-12:
        raise ValueError("Degenerate luminosity exponent (denominator vanishes).")

    return JetScalingExponents(
        dln_nub_dln_mdot=float(a_mdot),
        dln_nub_dln_mass=float(a_mass),
        dln_lnu_dln_mdot=float(b_mdot),
        dln_lnu_dln_mass=float(b_mass),
        dln_nub_dln_lnu_const_m=float(a_mdot / b_mdot),
        dln_nub_dln_lnu_const_mdot=float(a_mass / b_mass),
        dln_nub_dln_lx=float(a_mdot / q),
        dln_lnu_dln_lx=float(b_mdot / q),
    )


def hs03_exponent_envelope(
    p_bounds: tuple[float, float] = (2.0, 3.0),
    alpha_thick_bounds: tuple[float, float] = (0.0, 0.5),
    *,
    accretion_exponent_q: float = 2.0,
    convention: str = "exact",
    luminosity_formula: str = "russell2013_eq7",
    n_grid: int = 81,
) -> dict[str, ExponentEnvelope]:
    """Evaluate min/max/midpoint envelopes of HS03 scaling exponents over ``(p, alpha_thick)``."""
    p_lo, p_hi = _validate_p(p_bounds[0]), _validate_p(p_bounds[1])
    if p_hi < p_lo:
        raise ValueError("Require p_bounds[1] >= p_bounds[0].")
    a_lo, a_hi = float(alpha_thick_bounds[0]), float(alpha_thick_bounds[1])
    if not (math.isfinite(a_lo) and math.isfinite(a_hi)) or a_hi < a_lo:
        raise ValueError("Require finite alpha_thick_bounds with alpha_thick_bounds[1] >= [0].")
    if isinstance(n_grid, bool) or not isinstance(n_grid, (int, np.integer)):
        raise ValueError("n_grid must be an integer >= 2.")
    ng = int(n_grid)
    if ng < 2:
        raise ValueError("n_grid must be >= 2.")

    # Analytical corner check: b_mdot and b_mass are monotonic in both p and alpha_thick,
    # so the box crosses a pole iff the corner values span or touch zero.
    corner_b_mdot: list[float] = []
    corner_b_mass: list[float] = []
    for pv in (p_lo, p_hi):
        for av in (a_lo, a_hi):
            bm, bmass = hs03_monochromatic_luminosity_exponents(
                av, p=pv, formula=luminosity_formula
            )
            corner_b_mdot.append(bm)
            corner_b_mass.append(bmass)
    if (min(corner_b_mdot) <= 1.0e-12 and max(corner_b_mdot) >= -1.0e-12) or (
        min(corner_b_mass) <= 1.0e-12 and max(corner_b_mass) >= -1.0e-12
    ):
        raise ValueError(
            "Parameter box spans a pole where dln L_nu / dln mdot or dln L_nu / dln M_BH vanishes."
        )

    ps = np.linspace(p_lo, p_hi, ng)
    aths = np.linspace(a_lo, a_hi, ng)
    buckets: dict[str, list[float]] = {
        "dln_nub_dln_lnu_const_m": [],
        "dln_nub_dln_lnu_const_mdot": [],
        "dln_nub_dln_lx": [],
        "dln_lnu_dln_lx": [],
    }
    for pv in ps:
        for av in aths:
            ex = hs03_break_vs_luminosity_exponents(
                float(pv),
                float(av),
                accretion_exponent_q=accretion_exponent_q,
                convention=convention,
                luminosity_formula=luminosity_formula,
            )
            buckets["dln_nub_dln_lnu_const_m"].append(ex.dln_nub_dln_lnu_const_m)
            buckets["dln_nub_dln_lnu_const_mdot"].append(ex.dln_nub_dln_lnu_const_mdot)
            buckets["dln_nub_dln_lx"].append(ex.dln_nub_dln_lx)
            buckets["dln_lnu_dln_lx"].append(ex.dln_lnu_dln_lx)

    out: dict[str, ExponentEnvelope] = {}
    for key, vals in buckets.items():
        vmin, vmax = float(min(vals)), float(max(vals))
        out[key] = ExponentEnvelope(
            vmin=vmin,
            vmax=vmax,
            mid=0.5 * (vmin + vmax),
            half_width=0.5 * (vmax - vmin),
        )
    return out


def mass_scatter_factor(
    m_min_msun: float,
    m_max_msun: float,
    p: float,
    *,
    convention: str = "exact",
) -> float:
    """Maximum break-frequency ratio ``nu_b(M_min) / nu_b(M_max)`` at fixed ``mdot``."""
    m1 = float(m_min_msun)
    m2 = float(m_max_msun)
    if not (math.isfinite(m1) and math.isfinite(m2)) or m1 <= 0.0 or m2 < m1:
        raise ValueError("Require 0 < m_min_msun <= m_max_msun.")
    _, a_mass = hs03_break_frequency_exponents(p, convention=convention)
    return float((m2 / m1) ** abs(a_mass))


def invert_efficiency_exponent_beta(
    observed_slope: float,
    *,
    p: float = 2.0,
    alpha_thick: float = 0.0,
    accretion_exponent_q: float = 2.0,
    luminosity_formula: str = "russell2013_eq7",
) -> EfficiencyInversion:
    """Invert ``eta ~ mdot^beta`` required to match an observed ``nu_b ~ L_nu^s`` slope.

    Solves ``a_mdot(p) / (b_mdot(p, alpha_thick) + beta) = observed_slope`` for ``beta``,
    and returns the resulting ``L_nu ~ L_X^((b_mdot + beta) / q)`` correlation slope.
    """
    s_obs = float(observed_slope)
    q = float(accretion_exponent_q)
    if not math.isfinite(s_obs) or s_obs == 0.0:
        raise ValueError("observed_slope must be finite and non-zero.")
    if not math.isfinite(q) or q <= 0.0:
        raise ValueError("accretion_exponent_q must be finite and strictly positive.")
    a_mdot, _ = hs03_break_frequency_exponents(p, convention="exact")
    b_mdot, _ = hs03_monochromatic_luminosity_exponents(
        alpha_thick, p=p, formula=luminosity_formula
    )
    beta = (a_mdot / s_obs) - b_mdot
    gamma_lx = (b_mdot + beta) / q
    return EfficiencyInversion(beta=float(beta), implied_dln_lnu_dln_lx=float(gamma_lx))


def fit_loglog_scaling(
    x: ArrayLike,
    y: ArrayLike,
    *,
    x_log10: bool = False,
    y_log10: bool = False,
    y_err_dex: ArrayLike | None = None,
    n_bootstrap: int = 0,
    seed: int = 0,
) -> LogLogScalingFit:
    """Fit ``log10 y = intercept + slope * (log10 x - x_pivot)`` with optional bootstrap.

    Parameters
    ----------
    x_log10, y_log10 : bool, optional
        Set ``True`` if ``x`` or ``y`` is already in base-10 log space; otherwise takes
        ``np.log10`` after enforcing strict positivity.
    y_err_dex : array-like, optional
        Optional 1-sigma measurement errors in ``log10 y`` for inverse-variance weighting.
        When omitted, performs unweighted OLS with residual variance ``RSS / (n - 2)``.
    n_bootstrap : int, optional
        Number of pair-resampling bootstrap trials (default ``0``).
    seed : int, optional
        Deterministic NumPy RNG seed for bootstrap resampling.
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.ndim != 1 or ya.ndim != 1 or xa.size != ya.size or xa.size < 3:
        raise ValueError("x and y must be matching 1D arrays with >= 3 points.")
    if np.any(~np.isfinite(xa)) or np.any(~np.isfinite(ya)):
        raise ValueError("x and y must contain only finite values.")

    if x_log10:
        lx = xa.copy()
    else:
        if np.any(xa <= 0.0):
            raise ValueError("x must be strictly positive when x_log10=False.")
        lx = np.log10(xa)
    if y_log10:
        ly = ya.copy()
    else:
        if np.any(ya <= 0.0):
            raise ValueError("y must be strictly positive when y_log10=False.")
        ly = np.log10(ya)

    if float(np.ptp(lx)) <= 0.0:
        raise ValueError("x must contain at least two distinct values.")

    if y_err_dex is not None:
        sy = np.asarray(y_err_dex, dtype=np.float64)
        if sy.shape != ly.shape or np.any(~np.isfinite(sy)) or np.any(sy <= 0.0):
            raise ValueError("y_err_dex must be finite, strictly positive, and match y shape.")
        w = 1.0 / (sy * sy)
        weighted = True
    else:
        w = np.ones_like(ly)
        weighted = False

    w_sum = float(np.sum(w))
    x_piv = float(np.sum(w * lx) / w_sum)
    y_piv = float(np.sum(w * ly) / w_sum)
    dx = lx - x_piv
    dy = ly - y_piv
    s_wxx = float(np.sum(w * dx * dx))
    a_hat = y_piv
    b_hat = float(np.sum(w * dx * dy) / s_wxx)

    resid = dy - b_hat * dx
    dof = int(lx.size - 2)
    s2 = 1.0 if weighted else float(np.sum(w * resid * resid)) / float(dof)
    a_err = math.sqrt(max(s2 / w_sum, 0.0))
    b_err = math.sqrt(max(s2 / s_wxx, 0.0))
    rms = float(np.sqrt(np.mean(resid * resid)))

    y_std = float(np.std(ly))
    x_std = float(np.std(lx))
    r_val = float(np.corrcoef(lx, ly)[0, 1]) if (y_std > 0.0 and x_std > 0.0) else 0.0

    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, (int, np.integer)):
        raise ValueError("n_bootstrap must be a non-negative integer.")
    nb = int(n_bootstrap)
    if nb < 0:
        raise ValueError("n_bootstrap must be >= 0.")
    if nb > 0:
        rng = np.random.default_rng(int(seed))
        n = lx.size
        slopes = np.empty(nb, dtype=np.float64)
        valid = 0
        for _ in range(nb):
            idx = rng.integers(0, n, size=n)
            lxb, lyb, wb = lx[idx], ly[idx], w[idx]
            if float(np.ptp(lxb)) <= 0.0:
                continue
            wbs = float(np.sum(wb))
            xb_p = float(np.sum(wb * lxb) / wbs)
            yb_p = float(np.sum(wb * lyb) / wbs)
            dxb = lxb - xb_p
            dyb = lyb - yb_p
            denom = float(np.sum(wb * dxb * dxb))
            if denom <= 0.0:
                continue
            slopes[valid] = float(np.sum(wb * dxb * dyb) / denom)
            valid += 1
        sv = slopes[:valid]
        b_mean = float(np.mean(sv)) if valid > 0 else math.nan
        b_std = float(np.std(sv, ddof=1)) if valid > 1 else math.nan
        b_lo = float(np.percentile(sv, 15.865)) if valid > 0 else math.nan
        b_hi = float(np.percentile(sv, 84.135)) if valid > 0 else math.nan
    else:
        b_mean = b_std = b_lo = b_hi = math.nan

    return LogLogScalingFit(
        slope=float(b_hat),
        slope_err=float(b_err),
        intercept=float(a_hat),
        intercept_err=float(a_err),
        x_pivot_log10=float(x_piv),
        rms_scatter_dex=rms,
        r_pearson=r_val,
        n_points=int(lx.size),
        boot_slope_mean=b_mean,
        boot_slope_std=b_std,
        boot_slope_lo68=b_lo,
        boot_slope_hi68=b_hi,
    )
