"""Three-dimensional isotropic cosmic-ray diffusion primitives for finite sources.

Implements exact instantaneous and time-integrated (continuous-injection) solutions of the
3D homogeneous isotropic diffusion equation with uniform momentum-dependent diffusion
coefficient `D(p)` for point, thin spherical shell, and uniform solid-ball sources
(Ohira et al. 2011, MNRAS 410, 1577; Ohira 2025, MNRAS 541, 2434).

Includes the corrected 3D Gaussian heat kernel `exp(-|r - r'|^2 / R_d^2) / (pi^(3/2) R_d^3)`
with diffusion length `R_d = sqrt(4 D tau)` (correcting the printed extra square in the
exponent of Ohira 2025 Eq. 2), cancellation-free closed-form evaluation of the continuous
thin-shell density via `H(x) = exp(-x^2)/sqrt(pi) - x erfc(x)`, and three independent
evaluators (`time_u`, `radial`, `analytic`) for the regional spectral modification factor
`M(t, p)`.

Units and conventions:
    * Distances (`r_cm`, `r_shell_cm`, `rd_cm`, `r_min_cm`, `r_max_cm`) in `cm`.
    * Diffusion coefficient `d_cm2_s` in `cm^2 s^-1`.
    * Times `time_s` in `s`.
    * Magnetic field `b_gauss` in `G` (Gauss).
    * Particle momentum `p_gev_c` in `GeV/c` (total particle momentum `A p_n`) and rest
      energy `m_n_gev` in `GeV` (total particle rest energy `A m_p c^2` for `A > 1`,
      defaulting to proton mass `M_PROTON_GEV` for `A = 1`).
    * Instantaneous Green densities (`point_green_density`, `shell_green_density`) in `cm^-3`
      per unit injected particle (`integral_0^inf 4 pi r^2 G dr = 1`).
    * Continuous densities (`continuous_point_density`, `continuous_shell_density`) in
      `s cm^-3` per unit constant injection rate `Q_esc = 1` (`integral_0^inf 4 pi r^2 f dr = t`).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import erf, erfc, erfcx

from astrolab.cr_kinematics import (
    C_CGS,
    GEV_TO_ERG,
    KPC_TO_CM,
    M_PROTON_GEV,
    beta_from_momentum,
)

FloatArray = NDArray[np.float64]

PC_TO_CM = KPC_TO_CM / 1.0e3
"""1 parsec in cm (IAU 2015)."""
YEAR_TO_S = 3.15576e7
"""1 Julian year (365.25 days) in seconds."""
E_CHARGE_ESU = 4.803204712570263e-10
"""Elementary charge in electrostatic units (statC, exact SI -> CGS)."""

_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
_SQRT_PI = math.sqrt(math.pi)
_GL32_X, _GL32_W = np.polynomial.legendre.leggauss(32)


def _positive_array(name: str, value: ArrayLike) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must be finite and strictly positive.")
    return arr


def _non_negative_array(name: str, value: ArrayLike) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError(f"{name} must be finite and non-negative.")
    return arr


def _positive_scalar(name: str, value: float) -> float:
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return val


def _non_negative_scalar(name: str, value: float) -> float:
    val = float(value)
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return val


def _checked_non_negative(name: str, arr: FloatArray, tol: float = 1.0e-12) -> FloatArray:
    """Guard against material negative values while clamping tiny floating-point roundoff."""
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} produced non-finite values.")
    if np.any(arr < -tol):
        min_val = float(np.min(arr))
        raise ValueError(f"{name} produced a negative value ({min_val:.3e} < -{tol:.1e}).")
    return np.maximum(arr, 0.0)


def _checked_unit_interval(name: str, arr: FloatArray, tol: float = 1.0e-11) -> FloatArray:
    """Guard probability fractions against material out-of-range values before roundoff clamping."""
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} produced non-finite probability values.")
    if np.any(arr < -tol) or np.any(arr > 1.0 + tol):
        raise ValueError(
            f"{name} produced probability outside [0, 1] beyond roundoff tolerance "
            f"({tol:.1e}): min={float(np.min(arr)):.3e}, max={float(np.max(arr)):.3e}."
        )
    return np.clip(arr, 0.0, 1.0)


def _erfc_diff(x_lo: FloatArray, x_hi: FloatArray) -> FloatArray:
    """Compute `erf(x_hi) - erf(x_lo)` without catastrophic cancellation for large `|x|`."""
    lo, hi = np.broadcast_arrays(
        np.asarray(x_lo, dtype=np.float64), np.asarray(x_hi, dtype=np.float64)
    )
    out = np.empty(lo.shape, dtype=np.float64)
    pos = (lo >= 1.0) & (hi >= 1.0)
    neg = (lo <= -1.0) & (hi <= -1.0)
    mid = ~(pos | neg)
    if np.any(pos):
        out[pos] = erfc(lo[pos]) - erfc(hi[pos])
    if np.any(neg):
        out[neg] = erfc(-hi[neg]) - erfc(-lo[neg])
    if np.any(mid):
        out[mid] = erf(hi[mid]) - erf(lo[mid])
    return out


# Precomputed exact asymptotic coefficients for x >= 11 (8 terms -> relative error < 1e-13
# at the switchover and < 1e-15 for x >= 14, with natural IEEE-754 underflow into subnormals).
def _double_factorial_odd(n: int) -> float:
    val = 1.0
    for k in range(1, n + 1, 2):
        val *= float(k)
    return val


_H_ASYMP_COEFFS = tuple(
    ((-1.0) ** (k - 1)) * _double_factorial_odd(2 * k - 1) for k in range(1, 13)
)
_J0_ASYMP_COEFFS = tuple(
    ((-1.0) ** (k - 1)) * k * _double_factorial_odd(2 * k - 1) / (2.0 ** (k + 1))
    for k in range(1, 13)
)
_J1_ASYMP_COEFFS = tuple(
    ((-1.0) ** (k - 1)) * _double_factorial_odd(2 * k + 1) / (3.0 * (2.0 ** (k + 1)))
    for k in range(1, 13)
)


def _h_kernel(x: ArrayLike) -> FloatArray:
    """Evaluate `H(x) = exp(-x^2) / sqrt(pi) - x * erfc(x)` for `x >= 0` without cancellation.

    Uses `scipy.special.erfcx` for `x < 12.0` and a 12-term asymptotic expansion for
    `x >= 12.0` with natural IEEE-754 exponential underflow, achieving `< 1e-13` relative
    accuracy across the entire float64 normal range (`0 <= x <= 26.5`).
    """
    arr = _non_negative_array("x", x)
    scalar = arr.ndim == 0
    xv = np.atleast_1d(arr)
    out = np.zeros_like(xv, dtype=np.float64)

    small = xv < 12.0
    asymp = ~small

    if np.any(small):
        xs = xv[small]
        out[small] = np.exp(-xs * xs) * (_INV_SQRT_PI - xs * erfcx(xs))

    if np.any(asymp):
        xa = xv[asymp]
        inv_2x2 = 0.5 / (xa * xa)
        poly = np.zeros_like(xa)
        for c in reversed(_H_ASYMP_COEFFS):
            poly = inv_2x2 * (c + poly)
        out[asymp] = np.exp(-xa * xa) * _INV_SQRT_PI * poly

    return out.reshape(()) if scalar else out.reshape(arr.shape)


def _h_diff(x_lo: FloatArray, x_hi: FloatArray) -> FloatArray:
    """Evaluate `H(x_lo) - H(x_hi)` (`0 <= x_lo <= x_hi`) without small-`x` cancellation.

    For `x_hi < 0.25`, avoids cancelling the leading `1 / sqrt(pi)` constant via the exact
    identity:
    `H(x_lo) - H(x_hi) = (exp(-x_lo^2) / sqrt(pi)) * (-expm1(-(x_hi^2 - x_lo^2)))
                         + (x_hi - x_lo) * erfc(x_hi) - x_lo * (erf(x_hi) - erf(x_lo))`.
    """
    lo, hi = np.broadcast_arrays(
        _non_negative_array("x_lo", x_lo), _non_negative_array("x_hi", x_hi)
    )
    out = np.empty(lo.shape, dtype=np.float64)
    small = hi < 0.25
    if np.any(small):
        sl = lo[small]
        sh = hi[small]
        dx = sh - sl
        d2 = dx * (sh + sl)
        term1 = np.exp(-sl * sl) * _INV_SQRT_PI * (-np.expm1(-d2))
        term2 = dx * erfc(sh)
        term3 = -sl * _erfc_diff(sl, sh)
        out[small] = term1 + term2 + term3
    if np.any(~small):
        out[~small] = _h_kernel(lo[~small]) - _h_kernel(hi[~small])
    return out


def _j0_tail(x: ArrayLike) -> FloatArray:
    """Evaluate `J_0(x) = integral_x^inf H(s) ds` without large-`x` cancellation.

    Analytically `J_0(x) = ((1 + 2 x^2)/4) erfc(x) - x exp(-x^2) / (2 sqrt(pi))`.
    Uses `erfcx` for `x < 11.5` and a 12-term asymptotic expansion for `x >= 11.5` with
    natural IEEE-754 underflow, achieving `< 1e-11` relative accuracy across the float64
    normal range (`0 <= x <= 26.5`).
    """
    arr = _non_negative_array("x", x)
    scalar = arr.ndim == 0
    xv = np.atleast_1d(arr)
    out = np.zeros_like(xv, dtype=np.float64)

    small = xv < 11.5
    asymp = ~small

    if np.any(small):
        xs = xv[small]
        out[small] = np.exp(-xs * xs) * (
            0.25 * (1.0 + 2.0 * xs * xs) * erfcx(xs) - 0.5 * xs * _INV_SQRT_PI
        )

    if np.any(asymp):
        xa = xv[asymp]
        inv_x2 = 1.0 / (xa * xa)
        poly = np.zeros_like(xa)
        for c in reversed(_J0_ASYMP_COEFFS):
            poly = c + inv_x2 * poly
        out[asymp] = np.exp(-xa * xa) * _INV_SQRT_PI * (poly / (xa * xa * xa))

    return out.reshape(()) if scalar else out.reshape(arr.shape)


def _j1_tail(x: ArrayLike) -> FloatArray:
    """Evaluate `J_1(x) = integral_x^inf s H(s) ds` without large-`x` cancellation.

    Analytically `J_1(x) = ((1 - 2 x^2)/(6 sqrt(pi))) exp(-x^2) + (x^3/3) erfc(x)`.
    Uses `erfcx` for `x < 11.5` and a 12-term asymptotic expansion for `x >= 11.5` with
    natural IEEE-754 underflow, achieving `< 1e-11` relative accuracy across the float64
    normal range (`0 <= x <= 26.5`).
    """
    arr = _non_negative_array("x", x)
    scalar = arr.ndim == 0
    xv = np.atleast_1d(arr)
    out = np.zeros_like(xv, dtype=np.float64)

    small = xv < 11.5
    asymp = ~small

    if np.any(small):
        xs = xv[small]
        out[small] = np.exp(-xs * xs) * (
            ((1.0 - 2.0 * xs * xs) / 6.0) * _INV_SQRT_PI + (xs * xs * xs / 3.0) * erfcx(xs)
        )

    if np.any(asymp):
        xa = xv[asymp]
        inv_x2 = 1.0 / (xa * xa)
        poly = np.zeros_like(xa)
        for c in reversed(_J1_ASYMP_COEFFS):
            poly = c + inv_x2 * poly
        out[asymp] = np.exp(-xa * xa) * _INV_SQRT_PI * (poly * inv_x2)

    return out.reshape(()) if scalar else out.reshape(arr.shape)


def diffusion_length_cm(d_cm2_s: ArrayLike, time_s: ArrayLike) -> FloatArray:
    """Return 3D diffusion length `R_d = sqrt(4 D t)` in cm.

    Args:
        d_cm2_s: Spatial diffusion coefficient `D` in `cm^2 s^-1`.
        time_s: Propagation time `t` in `s`.

    Returns:
        Diffusion length `R_d` in `cm`.
    """
    d = _positive_array("d_cm2_s", d_cm2_s)
    t = _positive_array("time_s", time_s)
    return np.sqrt(4.0 * d * t)


def bohm_diffusion_coefficient(
    p_gev_c: ArrayLike,
    b_gauss: ArrayLike,
    *,
    charge: float = 1.0,
    m_n_gev: float = M_PROTON_GEV,
    ultrarelativistic: bool = False,
) -> FloatArray:
    """Return exact CGS Bohm diffusion coefficient `D_B = beta * c * r_g / 3` [cm^2 s^-1].

    Here `r_g = p c / (Z e B)` is the particle gyroradius in Gaussian CGS units.

    Args:
        p_gev_c: Total particle momentum `p` in `GeV/c`.
        b_gauss: Magnetic field strength `B` in Gauss (`10e-6` for `10 uG`).
        charge: Particle charge number `Z > 0` (default `1.0`).
        m_n_gev: Total particle rest energy in GeV (used when `ultrarelativistic=False`).
        ultrarelativistic: If `True`, set `beta = 1` (`D_B = c r_g / 3`).

    Returns:
        Bohm diffusion coefficient `D_B` in `cm^2 s^-1`.
    """
    p = _positive_array("p_gev_c", p_gev_c)
    b = _positive_array("b_gauss", b_gauss)
    z = _positive_scalar("charge", charge)
    m = _positive_scalar("m_n_gev", m_n_gev)

    beta = (
        np.ones_like(p, dtype=np.float64) if ultrarelativistic else beta_from_momentum(p, m_n_gev=m)
    )
    rg_cm = (p * GEV_TO_ERG) / (z * E_CHARGE_ESU * b)
    return (1.0 / 3.0) * beta * C_CGS * rg_cm


def diffusion_break_momentum(
    radius_cm: ArrayLike,
    time_s: ArrayLike,
    b_gauss: ArrayLike,
    *,
    charge: float = 1.0,
    ultrarelativistic: bool = True,
    m_n_gev: float = M_PROTON_GEV,
) -> FloatArray:
    """Return break momentum `p_b` [GeV/c] satisfying `R_d(t, p_b) = radius_cm` for Bohm diffusion.

    Solves `4 D_B(p_b) t = R^2`, i.e., `D_B(p_b) = R^2 / (4 t)`.

    Args:
        radius_cm: Characteristic spatial scale `R` (`R_2 - R_1`, `R_1`, or `R_2`) in `cm`.
        time_s: Propagation time `t` in `s`.
        b_gauss: Magnetic field strength `B` in Gauss.
        charge: Particle charge number `Z > 0`.
        ultrarelativistic: If `True`, use `beta = 1`; if `False`, invert `beta(p) * p` exactly.
        m_n_gev: Total particle rest energy in GeV (used when `ultrarelativistic=False`).

    Returns:
        Break momentum `p_b` in `GeV/c`.
    """
    r = _positive_array("radius_cm", radius_cm)
    t = _positive_array("time_s", time_s)
    b = _positive_array("b_gauss", b_gauss)
    z = _positive_scalar("charge", charge)
    m = _positive_scalar("m_n_gev", m_n_gev)

    d_req = (r * r) / (4.0 * t)
    p_ur = (3.0 * z * E_CHARGE_ESU * b * d_req) / (C_CGS * GEV_TO_ERG)
    if ultrarelativistic:
        return p_ur
    p_ur2 = p_ur * p_ur
    return np.sqrt(0.5 * (p_ur2 + p_ur * np.sqrt(p_ur2 + 4.0 * m * m)))


def point_green_density(r_cm: ArrayLike, rd_cm: ArrayLike) -> FloatArray:
    """Corrected 3D Gaussian Green function `exp(-(r/R_d)^2) / (pi^(3/2) R_d^3)` [cm^-3].

    Satisfies exact global normalization `integral_0^inf 4 pi r^2 G(r; R_d) dr = 1`
    and second moment `<r^2> = (3/2) R_d^2 = 6 D t`.
    """
    r = _non_negative_array("r_cm", r_cm)
    rd = _positive_array("rd_cm", rd_cm)
    u = r / rd
    return np.exp(-u * u) / ((math.pi**1.5) * (rd**3))


def shell_green_density(r_cm: ArrayLike, r_shell_cm: ArrayLike, rd_cm: ArrayLike) -> FloatArray:
    """Instantaneous thin-shell 3D Green kernel `K_sh(r, R_1; R_d)` [cm^-3].

    Angle-averaged Green function for unit impulsive injection on a sphere of radius `R_1`:
    `q_s(r) = delta(r - R_1) / (4 pi r^2)`.

    Evaluated via the overflow- and cancellation-free identity
    `exp(-((r - R_1)/R_d)^2) * (-expm1(-4 r R_1 / R_d^2)) / (4 pi^(3/2) R_1 r R_d)`,
    with the exact smooth `r -> 0` limit `exp(-(R_1/R_d)^2) / (pi^(3/2) R_d^3)`.
    """
    r = _non_negative_array("r_cm", r_cm)
    a = _positive_array("r_shell_cm", r_shell_cm)
    rd = _positive_array("rd_cm", rd_cm)
    r_b, a_b, rd_b = np.broadcast_arrays(r, a, rd)
    scalar = r_b.ndim == 0

    rv = np.atleast_1d(r_b)
    av = np.atleast_1d(a_b)
    lv = np.atleast_1d(rd_b)

    z = (4.0 * rv * av) / (lv * lv)
    u_diff = (rv - av) / lv
    pref = np.exp(-u_diff * u_diff) / ((math.pi**1.5) * (lv**3))

    out = np.empty_like(rv, dtype=np.float64)
    tiny = z < 1.0e-6
    if np.any(tiny):
        zt = z[tiny]
        ratio = 1.0 - 0.5 * zt + (zt * zt) / 6.0 - (zt * zt * zt) / 24.0
        out[tiny] = pref[tiny] * ratio
    if np.any(~tiny):
        zl = z[~tiny]
        out[~tiny] = pref[~tiny] * (-np.expm1(-zl) / zl)

    return out.reshape(()) if scalar else out.reshape(r_b.shape)


def continuous_point_density(r_cm: ArrayLike, d_cm2_s: ArrayLike, time_s: ArrayLike) -> FloatArray:
    """Continuous point-source density `erfc(r / R_d) / (4 pi D r)` [s cm^-3] for `Q_esc = 1`."""
    r = _positive_array("r_cm", r_cm)
    d = _positive_array("d_cm2_s", d_cm2_s)
    t = _positive_array("time_s", time_s)
    rd = diffusion_length_cm(d, t)
    return erfc(r / rd) / (4.0 * math.pi * d * r)


def continuous_shell_density(
    r_cm: ArrayLike,
    r_shell_cm: ArrayLike,
    d_cm2_s: ArrayLike,
    time_s: ArrayLike,
) -> FloatArray:
    """Exact closed-form time-integrated thin-shell density `f_sh(t, r)` [s cm^-3] for `Q_esc = 1`.

    Eliminates the integrable `t' -> t` singularity of Ohira (2025) Eq. (5) analytically:
    `f_sh(t, r) = (t / (2 pi R_1 r R_d)) * [H(|r - R_1| / R_d) - H((r + R_1) / R_d)]`,
    with `R_d = sqrt(4 D t)` and `H(x) = exp(-x^2)/sqrt(pi) - x erfc(x)`.

    Uses the exact 5th-order Taylor expansion around `r = 0`
    (`f_sh(t, 0) = erfc(R_1/R_d)/(4 pi D R_1)`) when `r <= 1e-5 * min(R_1, R_d)` and
    cancellation-free `_h_diff` for `r > 0`, ensuring smooth precision from `r = 0` to `R_d >> R_1`.
    """
    r = _non_negative_array("r_cm", r_cm)
    a = _positive_array("r_shell_cm", r_shell_cm)
    d = _positive_array("d_cm2_s", d_cm2_s)
    t = _positive_array("time_s", time_s)

    r_b, a_b, d_b, t_b = np.broadcast_arrays(r, a, d, t)
    scalar = r_b.ndim == 0

    rv = np.atleast_1d(r_b)
    av = np.atleast_1d(a_b)
    dv = np.atleast_1d(d_b)
    tv = np.atleast_1d(t_b)
    lv = np.sqrt(4.0 * dv * tv)

    out = np.empty_like(rv, dtype=np.float64)
    scale = np.minimum(av, lv)
    near_zero = rv <= 1.0e-5 * scale

    if np.any(near_zero):
        rn = rv[near_zero]
        an = av[near_zero]
        dn = dv[near_zero]
        ln = lv[near_zero]
        x0 = an / ln
        eps = rn / ln
        eps2 = eps * eps
        # Exact derivatives: H'(x) = -erfc(x), H'''(x) = -4 x exp(-x^2)/sqrt(pi),
        # H^(5)(x) = 8 x (3 - 2 x^2) exp(-x^2)/sqrt(pi)
        # => (H(x - eps) - H(x + eps)) / (2 eps)
        #    = erfc(x) + (2 x / (3 sqrt(pi))) exp(-x^2) eps^2
        #      - (x (3 - 2 x^2) / (15 sqrt(pi))) exp(-x^2) eps^4 + O(eps^6)
        exp_m = np.exp(-x0 * x0)
        # Use exp(-x0^2) * erfcx(x0) instead of erfc(x0) to preserve subnormals for x0 > 26.5
        bracket = exp_m * (
            erfcx(x0)
            + (2.0 / 3.0) * _INV_SQRT_PI * x0 * eps2
            - (1.0 / 15.0) * _INV_SQRT_PI * x0 * (3.0 - 2.0 * x0 * x0) * eps2 * eps2
        )
        out[near_zero] = bracket / (4.0 * math.pi * dn * an)

    if np.any(~near_zero):
        rl = rv[~near_zero]
        al = av[~near_zero]
        tl = tv[~near_zero]
        ll = lv[~near_zero]
        x_minus = np.abs(rl - al) / ll
        x_plus = (rl + al) / ll
        diff_h = _h_diff(x_minus, x_plus)
        out[~near_zero] = (tl / (2.0 * math.pi * al * rl * ll)) * diff_h

    out = _checked_non_negative("continuous_shell_density", out, tol=1.0e-30)
    return out.reshape(()) if scalar else out.reshape(r_b.shape)


def _radial_shell_green_fraction(r_min: float, r_max: float, a: float, rd: float) -> float:
    """Cancellation-free radial Gauss-Legendre integral of `4 pi r^2 K_sh(r, a; rd)`."""
    half = 0.5 * (r_max - r_min)
    mid = 0.5 * (r_max + r_min)
    r_nodes = mid + half * _GL32_X
    k_vals = shell_green_density(r_nodes, a, rd)
    return float(np.dot(4.0 * math.pi * r_nodes * r_nodes * k_vals, half * _GL32_W))


def shell_region_fraction(
    r_min_cm: float,
    r_max_cm: float,
    r_shell_cm: float,
    rd_cm: ArrayLike,
) -> FloatArray:
    """Exact instantaneous fraction of thin-shell-injected particles in `[r_min_cm, r_max_cm]`.

    Evaluates `integral_{r_min}^{r_max} 4 pi r^2 K_sh(r, R_1; R_d) dr`. Uses the exact
    antiderivative (reproducing Ohira 2025 Eq. 9 integrand when `r_min = R_1`) for moderate
    to small diffusion lengths, and automatically switches to cancellation-free 32-node radial
    Gauss-Legendre integration of the strictly positive `shell_green_density` whenever
    `r_max - r_min < 0.5 * R_d` or `R_d > 3 * max(r_max, R_1)`.
    """
    r_min = _non_negative_scalar("r_min_cm", r_min_cm)
    r_max = _positive_scalar("r_max_cm", r_max_cm)
    if r_max <= r_min:
        raise ValueError("r_max_cm must be strictly greater than r_min_cm.")
    a = _positive_scalar("r_shell_cm", r_shell_cm)
    rd = _positive_array("rd_cm", rd_cm)
    scalar = rd.ndim == 0
    rd_flat = np.atleast_1d(rd).ravel()

    out = np.empty_like(rd_flat, dtype=np.float64)
    dr = r_max - r_min
    use_quad = (dr < 0.5 * rd_flat) | (rd_flat > 3.0 * max(r_max, a))

    if np.any(~use_quad):
        rd_a = rd_flat[~use_quad]
        um_lo = (r_min - a) / rd_a
        up_lo = (r_min + a) / rd_a
        um_hi = (r_max - a) / rd_a
        up_hi = (r_max + a) / rd_a

        erf_part = 0.5 * (_erfc_diff(um_lo, um_hi) + _erfc_diff(up_lo, up_hi))
        exp_part = (rd_a / (2.0 * _SQRT_PI * a)) * (
            (np.exp(-um_lo * um_lo) - np.exp(-up_lo * up_lo))
            - (np.exp(-um_hi * um_hi) - np.exp(-up_hi * up_hi))
        )
        out[~use_quad] = erf_part + exp_part

    if np.any(use_quad):
        for idx in np.flatnonzero(use_quad):
            out[idx] = _radial_shell_green_fraction(r_min, r_max, a, float(rd_flat[idx]))

    out = _checked_unit_interval("shell_region_fraction", out)
    return out.reshape(()) if scalar else out.reshape(rd.shape)


def _radial_continuous_fraction_single(
    r_min: float,
    r_max: float,
    a: float,
    d_i: float,
    t_i: float,
    rd_i: float,
    gl_x: FloatArray,
    gl_w: FloatArray,
) -> float:
    """Segmented radial Gauss-Legendre integration of `(4 pi / t) r^2 f_sh(t, r)`.

    Places boundary-layer splits relative to BOTH the source shell `a` and the actual
    interval endpoints `[r_min, r_max]` so exponential diffusion tails (even when `r_min > a`
    and `R_d << r_min - a`) are resolved to machine precision.
    """
    cand = [a]
    for k in (0.25, 1.0, 4.0, 12.0, 30.0):
        step = k * rd_i
        cand.extend([a - step, a + step, r_min + step, r_max - step])
    splits = sorted({rc for rc in cand if r_min < rc < r_max})
    edges = [r_min, *splits, r_max]
    acc = 0.0
    for r0, r1 in zip(edges[:-1], edges[1:]):
        half = 0.5 * (r1 - r0)
        mid = 0.5 * (r1 + r0)
        r_nodes = mid + half * gl_x
        f_vals = continuous_shell_density(r_nodes, a, d_i, t_i)
        acc += float(np.dot((4.0 * math.pi / t_i) * r_nodes * r_nodes * f_vals, half * gl_w))
    return acc


def _analytic_shell_fraction_single(
    r_min: float, r_max: float, a: float, rd: FloatArray
) -> FloatArray:
    """Exact closed-form antiderivative for continuous thin-shell region fraction `M(t, p)`.

    Evaluates `M = (2 / (a l)) * integral_{r_min}^{r_max} r [H(|r - a|/l) - H((r + a)/l)] dr`
    using the exact tail primitives `J_0` and `J_1`. Automatically delegates thin-interval or
    large-`R_d` points (`r_max - r_min < 0.25 * R_d` or `R_d > 2 * max(r_max, a)`) to
    cancellation-free 32-node radial Gauss-Legendre integration of `continuous_shell_density`,
    maintaining `< 1e-12` relative accuracy across extreme geometries.
    """
    rd_flat = np.atleast_1d(np.asarray(rd, dtype=np.float64)).ravel()
    total = np.zeros_like(rd_flat, dtype=np.float64)
    dr = r_max - r_min
    use_radial = (dr < 0.25 * rd_flat) | (rd_flat > 2.0 * max(r_max, a))

    if np.any(~use_radial):
        rd_a = rd_flat[~use_radial]
        l_over_a = rd_a / a
        acc = np.zeros_like(rd_a, dtype=np.float64)

        if r_min < a:
            r_hi_inner = min(r_max, a)
            s1 = (a - r_min) / rd_a
            s2 = (a - r_hi_inner) / rd_a
            acc = (
                acc
                + 2.0 * (_j0_tail(s2) - _j0_tail(s1))
                - 2.0 * l_over_a * (_j1_tail(s2) - _j1_tail(s1))
            )

        if r_max > a:
            r_lo_outer = max(r_min, a)
            s1 = (r_lo_outer - a) / rd_a
            s2 = (r_max - a) / rd_a
            acc = (
                acc
                + 2.0 * (_j0_tail(s1) - _j0_tail(s2))
                + 2.0 * l_over_a * (_j1_tail(s1) - _j1_tail(s2))
            )

        sp1 = (r_min + a) / rd_a
        sp2 = (r_max + a) / rd_a
        acc = (
            acc
            + 2.0 * (_j0_tail(sp1) - _j0_tail(sp2))
            - 2.0 * l_over_a * (_j1_tail(sp1) - _j1_tail(sp2))
        )
        total[~use_radial] = acc

    if np.any(use_radial):
        # Set dimensionless D = 1/4, t = rd^2 so sqrt(4 D t) = rd identically
        for idx in np.flatnonzero(use_radial):
            rd_i = float(rd_flat[idx])
            total[idx] = _radial_continuous_fraction_single(
                r_min, r_max, a, 0.25, rd_i * rd_i, rd_i, _GL32_X, _GL32_W
            )

    return _checked_unit_interval("continuous_shell_region_fraction", total).reshape(rd.shape)


def continuous_shell_region_fraction(
    r_min_cm: float,
    r_max_cm: float,
    r_shell_cm: float,
    d_cm2_s: ArrayLike,
    time_s: ArrayLike,
    *,
    method: str = "time_u",
    n_quad: int = 128,
) -> FloatArray:
    """Compute continuous thin-shell regional modification factor `M(t, p)` in `[r_min, r_max]`.

    Evaluates `M(t, p) = (1/t) * integral_0^t M_inst(r_min, r_max; R_1, sqrt(4 D tau)) dtau`,
    matching Ohira (2025) Eq. (9) when `r_min = R_1` and `r_max = R_2`.

    Args:
        r_min_cm: Inner radius of emission region in `cm` (`>= 0`).
        r_max_cm: Outer radius of emission region in `cm` (`> r_min_cm`).
        r_shell_cm: Source escape shell radius `R_1` in `cm`.
        d_cm2_s: Diffusion coefficient `D` in `cm^2 s^-1`.
        time_s: Elapsed continuous injection time `t` in `s`.
        method: Evaluation algorithm: `"time_u"` (singularity-free `u = sqrt(tau/t)` segmented
            Gauss-Legendre quadrature of Eq. 9), `"radial"` (segmented radial Gauss-Legendre
            integration of `4 pi r^2 f_sh / t`), or `"analytic"` (exact closed-form antiderivative
            via `J_0` and `J_1` with cancellation-free radial fallback for thin/large-`R_d` limits).
        n_quad: Gauss-Legendre nodes per segment for `"time_u"` or `"radial"` (ignored for
            `"analytic"`).

    Returns:
        Dimensionless fraction `M(t, p) in [0, 1]`.
    """
    r_min = _non_negative_scalar("r_min_cm", r_min_cm)
    r_max = _positive_scalar("r_max_cm", r_max_cm)
    if r_max <= r_min:
        raise ValueError("r_max_cm must be strictly greater than r_min_cm.")
    a = _positive_scalar("r_shell_cm", r_shell_cm)
    d = _positive_array("d_cm2_s", d_cm2_s)
    t = _positive_array("time_s", time_s)
    if method not in ("time_u", "radial", "analytic"):
        raise ValueError("method must be one of 'time_u', 'radial', or 'analytic'.")

    d_b, t_b = np.broadcast_arrays(d, t)
    scalar = d_b.ndim == 0
    dv = np.atleast_1d(d_b).ravel()
    tv = np.atleast_1d(t_b).ravel()
    rd_tot = np.sqrt(4.0 * dv * tv)

    if method == "analytic":
        res = _analytic_shell_fraction_single(r_min, r_max, a, rd_tot)
        return res.reshape(()) if scalar else res.reshape(d_b.shape)

    nq = int(n_quad)
    if nq < 8:
        raise ValueError("n_quad must be at least 8.")
    gl_x, gl_w = np.polynomial.legendre.leggauss(nq)
    out = np.empty_like(rd_tot, dtype=np.float64)

    if method == "time_u":
        base_scales = [
            abs(r_min - a),
            abs(r_max - a),
            r_max - r_min,
            r_min,
            r_max,
            a,
            r_min + a,
            r_max + a,
            2.0 * a,
        ]
        for idx, rd_i in enumerate(rd_tot):
            cand_u: list[float] = []
            for s in base_scales:
                if s > 0.0:
                    for mult in (0.5, 1.0, 4.0, 16.0, 64.0):
                        u_c = (mult * s) / rd_i
                        if 0.0 < u_c < 1.0:
                            cand_u.append(u_c)
            for u_log in (1.0e-3, 1.0e-2, 0.1):
                cand_u.append(u_log)
            splits = sorted(set(cand_u))
            edges = [0.0, *splits, 1.0]
            acc = 0.0
            for u0, u1 in zip(edges[:-1], edges[1:]):
                half = 0.5 * (u1 - u0)
                mid = 0.5 * (u1 + u0)
                u_nodes = mid + half * gl_x
                m_inst = shell_region_fraction(r_min, r_max, a, u_nodes * rd_i)
                acc += float(np.dot(2.0 * u_nodes * m_inst, half * gl_w))
            out[idx] = acc
    else:  # method == "radial"
        for idx, (d_i, t_i, rd_i) in enumerate(zip(dv, tv, rd_tot)):
            out[idx] = _radial_continuous_fraction_single(
                r_min, r_max, a, float(d_i), float(t_i), float(rd_i), gl_x, gl_w
            )

    out = _checked_unit_interval("continuous_shell_region_fraction", out)
    return out.reshape(()) if scalar else out.reshape(d_b.shape)


def uniform_ball_region_fraction(
    r_min_cm: float,
    r_max_cm: float,
    r_ball_cm: float,
    d_cm2_s: ArrayLike,
    time_s: ArrayLike,
    *,
    n_quad: int = 96,
) -> FloatArray:
    """Continuous uniform-volume sphere injection fraction in `[r_min_cm, r_max_cm]`.

    Models uniform continuous injection `q_ball(r') = 3 / (4 pi R_1^3)` for `0 <= r' <= R_1`,
    integrated over concentric thin shells:
    `M_ball(t, p) = integral_0^{R_1} (3 r'^2 / R_1^3) M_shell(r_min, r_max; r', D, t) dr'`.

    Places symmetric diffusion boundary-layer splits around BOTH `r_min` and `r_max` (as
    well as `r_ball`), ensuring high accuracy for both interior thin shells (`R_d << r_max - r_min`)
    and large-diffusion regimes (`R_d >> R_1`).
    """
    r_min = _non_negative_scalar("r_min_cm", r_min_cm)
    r_max = _positive_scalar("r_max_cm", r_max_cm)
    if r_max <= r_min:
        raise ValueError("r_max_cm must be strictly greater than r_min_cm.")
    r_ball = _positive_scalar("r_ball_cm", r_ball_cm)
    d = _positive_array("d_cm2_s", d_cm2_s)
    t = _positive_array("time_s", time_s)
    nq = int(n_quad)
    if nq < 8:
        raise ValueError("n_quad must be at least 8.")

    d_b, t_b = np.broadcast_arrays(d, t)
    scalar = d_b.ndim == 0
    dv = np.atleast_1d(d_b).ravel()
    tv = np.atleast_1d(t_b).ravel()
    rd_tot = np.sqrt(4.0 * dv * tv)

    gl_x, gl_w = np.polynomial.legendre.leggauss(nq)
    out = np.empty_like(rd_tot, dtype=np.float64)

    for idx, rd_i in enumerate(rd_tot):
        cand = [r_min, r_max]
        for k in (0.5, 2.0, 6.0, 15.0):
            step = k * rd_i
            cand.extend(
                [
                    r_min - step,
                    r_min + step,
                    r_max - step,
                    r_max + step,
                    r_ball - step,
                ]
            )
        splits = sorted({rc for rc in cand if 0.0 < rc < r_ball})
        edges = [0.0, *splits, r_ball]
        acc = 0.0
        for a0, a1 in zip(edges[:-1], edges[1:]):
            half = 0.5 * (a1 - a0)
            mid = 0.5 * (a1 + a0)
            a_nodes = mid + half * gl_x
            weights = (3.0 * a_nodes * a_nodes / (r_ball**3)) * (half * gl_w)
            m_shells = np.array(
                [
                    float(
                        _analytic_shell_fraction_single(r_min, r_max, float(a_n), np.array([rd_i]))[
                            0
                        ]
                    )
                    for a_n in a_nodes
                ],
                dtype=np.float64,
            )
            acc += float(np.dot(weights, m_shells))
        out[idx] = acc

    out = _checked_unit_interval("uniform_ball_region_fraction", out)
    return out.reshape(()) if scalar else out.reshape(d_b.shape)
