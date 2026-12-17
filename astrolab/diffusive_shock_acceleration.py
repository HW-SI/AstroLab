"""Diffusive shock acceleration, CR-driven magnetic field amplification & escape.

Provides Gaussian cgs primitives for cosmic-ray pressure normalization,
non-resonant (Bell 2004) and resonant (Amato & Blasi 2006; Morlino & Caprioli
2012) magnetic field amplification, implicit Bell maximum proton momentum,
radiative vs. age-limited electron maximum momentum, Caprioli et al. (2009)
free-escape boundary spectra, Zirakashvili & Aharonian (2007) radiative electron
cutoffs, and upstream escape kernels.

All dimensional inputs and outputs use Gaussian cgs units (`cm`, `s`, `g`,
`erg`, `G`, `g cm s^-1`).
"""

from __future__ import annotations

import math

import astropy.constants as const
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import integrate, optimize

FloatArray = NDArray[np.float64]

C_CGS: float = float(const.c.cgs.value)
E_CHARGE_ESU: float = float(const.e.esu.value)
M_P_G: float = float(const.m_p.cgs.value)
M_E_G: float = float(const.m_e.cgs.value)
SIGMA_T_CM2: float = float(const.sigma_T.cgs.value)

# 24-point Gauss-Legendre rule for fast, machine-precision cutoff integrals.
_GL24_X, _GL24_W = np.polynomial.legendre.leggauss(24)


def _positive_scalar(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive; got {value!r}.")
    return val


def _positive_array(name: str, value: ArrayLike) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must contain finite strictly positive values.")
    return arr


def magnetic_compression_factor(compression_ratio: float = 4.0) -> float:
    """Isotropic turbulent magnetic-field compression factor `sqrt((1 + 2 r^2) / 3)`."""
    r = _positive_scalar("compression_ratio", compression_ratio)
    return math.sqrt((1.0 + 2.0 * r * r) / 3.0)


def pressure_integral(alpha: float, x_min: float, x_max: float) -> float:
    """Dimensionless CR pressure integral `int_{x_min}^{x_max} x^(4-alpha)/sqrt(1+x^2) dx`.

    Evaluates the exact closed form `asinh(x_max) - asinh(x_min)` at
    `alpha = 4` and high-accuracy logarithmic Gauss-Kronrod quadrature for
    general `alpha`, remaining smooth across `alpha = 4`.

    Args:
        alpha: Momentum-space power-law slope (`f(p) ~ p^-alpha`, e.g. `4.0`–`4.5`).
        x_min: Lower dimensionless momentum `p_min / (m c) > 0`.
        x_max: Upper dimensionless momentum `p_max / (m c) > x_min`.

    Returns:
        Dimensionless pressure integral `I(alpha)`.
    """
    al = float(alpha)
    if not math.isfinite(al):
        raise ValueError(f"alpha must be finite; got {alpha!r}.")
    xmin = _positive_scalar("x_min", x_min)
    xmax = _positive_scalar("x_max", x_max)
    if xmax <= xmin:
        raise ValueError(f"x_max ({xmax}) must be strictly greater than x_min ({xmin}).")

    if abs(al - 4.0) < 1e-12:
        return float(math.asinh(xmax) - math.asinh(xmin))

    # Substitute u = ln(x) so dx = x du => int exp((5 - alpha) u) / sqrt(1 + exp(2 u)) du
    u_lo = math.log(xmin)
    u_hi = math.log(xmax)

    def _integrand(u: float) -> float:
        # Write x / sqrt(1 + x^2) = 1 / sqrt(1 + exp(-2u)) for u >= 0 to prevent overflow
        if u >= 0.0:
            return math.exp((4.0 - al) * u) / math.hypot(1.0, math.exp(-u))
        return math.exp((5.0 - al) * u) / math.hypot(1.0, math.exp(u))

    val, _ = integrate.quad(_integrand, u_lo, u_hi, epsabs=0.0, epsrel=1e-12, limit=200)
    return float(val)


def pressure_normalization(
    xi_cr: float,
    rho_g_cm3: float,
    v_sh_cm_s: float,
    *,
    alpha: float,
    x_min: float,
    x_max: float,
    particle_mass_g: float = M_P_G,
    i_override: float | None = None,
) -> tuple[float, float]:
    """DSA distribution normalization `A` from CR ram-pressure efficiency `xi_CR`.

    Solves `(4 pi / 3) int_{p_min}^{p_max} p^3 v(p) A (p / (m c))^(-alpha) dp = xi_CR rho v_sh^2`,
    yielding `A = (3 / (4 pi)) * xi_CR * rho * v_sh^2 / (m^4 c^5 I(alpha))`.

    Args:
        xi_cr: Fraction of shock ram pressure in accelerated cosmic rays.
        rho_g_cm3: Upstream gas mass density in `g cm^-3`.
        v_sh_cm_s: Shock speed in `cm s^-1`.
        alpha: Momentum-space power-law slope (`f(p) = A (p / (m c))^-alpha`).
        x_min: Lower dimensionless momentum `p_min / (m c)`.
        x_max: Upper dimensionless momentum `p_max / (m c)`.
        particle_mass_g: Accelerated particle mass `m` in `g` (default proton mass).
        i_override: Optional fixed effective value of `I(alpha)` (for sensitivity
            audits against fixed-`I` parameterizations).

    Returns:
        Tuple `(norm_a, i_alpha)` where `norm_a` has units `cm^-3 (g cm s^-1)^-3`.
    """
    xi = _positive_scalar("xi_cr", xi_cr)
    rho = _positive_scalar("rho_g_cm3", rho_g_cm3)
    v_sh = _positive_scalar("v_sh_cm_s", v_sh_cm_s)
    mass = _positive_scalar("particle_mass_g", particle_mass_g)
    i_val = (
        _positive_scalar("i_override", i_override)
        if i_override is not None
        else pressure_integral(alpha, x_min, x_max)
    )
    norm_a = (3.0 / (4.0 * math.pi)) * xi * rho * (v_sh * v_sh) / ((mass**4) * (C_CGS**5) * i_val)
    return float(norm_a), float(i_val)


def bell_amplified_field(
    rho_g_cm3: ArrayLike,
    v_sh_cm_s: ArrayLike,
    *,
    xi_cr: float,
    alpha: float,
    i_alpha: ArrayLike,
    chi: float = 3.0,
    compression_ratio: float = 4.0,
    b0_g: float | None = None,
    floor_compressed: bool = True,
) -> tuple[FloatArray, FloatArray]:
    """Upstream `B_1` and downstream `B_2` from non-resonant Bell saturation.

    Evaluates

    `B_1^2 / (8 pi rho) = (3/2) chi^(4-alpha) (v_sh/c)^(5-alpha) xi_CR v_sh^2 / ((alpha - 3) I)`

    and compressed downstream field `B_2 = sqrt((1 + 2 r^2) / 3) B_1`.

    Args:
        rho_g_cm3: Upstream gas mass density in `g cm^-3`.
        v_sh_cm_s: Shock velocity in `cm s^-1`.
        xi_cr: Cosmic-ray ram-pressure acceleration efficiency.
        alpha: Momentum-space spectral index (`> 3`).
        i_alpha: Dimensionless CR pressure integral `I(alpha)`.
        chi: Minimum momentum multiplier `p_min = chi m_p v_sh` (default `3.0`).
        compression_ratio: Shock gas compression ratio `r` (default `4.0`).
        b0_g: Optional unperturbed ambient magnetic field floor in `G`.
        floor_compressed: When `b0_g` is provided, if `True` floors `B_1 >= b0_g`
            so `B_2 >= r_B b0_g`; if `False`, floors `B_2 >= b0_g` directly.

    Returns:
        Tuple `(b1_g, b2_g)` in `G`.
    """
    rho = _positive_array("rho_g_cm3", rho_g_cm3)
    v_sh = _positive_array("v_sh_cm_s", v_sh_cm_s)
    i_val = _positive_array("i_alpha", i_alpha)
    xi = _positive_scalar("xi_cr", xi_cr)
    ch = _positive_scalar("chi", chi)
    al = float(alpha)
    if not math.isfinite(al) or al <= 3.0:
        raise ValueError(f"alpha must be finite and > 3; got {alpha!r}.")
    r_b = magnetic_compression_factor(compression_ratio)

    q1 = (
        1.5
        * (ch ** (4.0 - al))
        * np.power(v_sh / C_CGS, 5.0 - al)
        * xi
        * (v_sh * v_sh)
        / ((al - 3.0) * i_val)
    )
    b1 = np.sqrt(8.0 * math.pi * rho * q1)
    b2 = r_b * b1
    if b0_g is not None:
        b0 = _positive_scalar("b0_g", b0_g)
        if floor_compressed:
            b1 = np.maximum(b1, b0)
            b2 = r_b * b1
        else:
            b2 = np.maximum(b2, b0)
            b1 = np.maximum(b1, b0 / r_b)
    return b1, b2


def resonant_amplified_field(
    rho_g_cm3: ArrayLike,
    v_sh_cm_s: ArrayLike,
    *,
    xi_cr: float,
    b0_g: float,
    compression_ratio: float = 4.0,
    modified: bool = False,
    floor_compressed: bool = True,
) -> tuple[FloatArray, FloatArray]:
    """Upstream `B_1` and downstream `B_2` for resonant or modified-resonant amplification.

    - `modified=False` (Amato & Blasi 2006):
      `B_1^2 / (8 pi rho) = xi_CR v_sh^2 / (4 M_A)`, where `M_A = v_sh sqrt(4 pi rho) / B_0`,
      giving `B_2^2 / (8 pi rho) ~ v_sh`.
    - `modified=True` (Caprioli 2011; Morlino & Caprioli 2012):
      `B_2^2 / (8 pi rho) = ((1 + 2 r^2) / 24) xi_CR^2 v_sh^2`, giving `B_2^2 / rho ~ v_sh^2`.

    Args:
        rho_g_cm3: Upstream gas mass density in `g cm^-3`.
        v_sh_cm_s: Shock velocity in `cm s^-1`.
        xi_cr: Cosmic-ray ram-pressure acceleration efficiency.
        b0_g: Unperturbed ambient magnetic field `B_0` in `G`.
        compression_ratio: Shock compression ratio `r` (default `4.0`).
        modified: If `True`, evaluates the modified-resonant `v_sh^2` recipe.
        floor_compressed: If `True`, enforces `B_1 >= b0_g` and `B_2 >= r_B b0_g`;
            if `False`, enforces `B_2 >= b0_g`.

    Returns:
        Tuple `(b1_g, b2_g)` in `G`.
    """
    rho = _positive_array("rho_g_cm3", rho_g_cm3)
    v_sh = _positive_array("v_sh_cm_s", v_sh_cm_s)
    xi = _positive_scalar("xi_cr", xi_cr)
    b0 = _positive_scalar("b0_g", b0_g)
    r = _positive_scalar("compression_ratio", compression_ratio)
    r_b = magnetic_compression_factor(r)

    if modified:
        q2 = ((1.0 + 2.0 * r * r) / 24.0) * (xi * xi) * (v_sh * v_sh)
        b2 = np.sqrt(8.0 * math.pi * rho * q2)
        b1 = b2 / r_b
    else:
        v_a0 = b0 / np.sqrt(4.0 * math.pi * rho)
        m_a = v_sh / v_a0
        q1 = (xi * v_sh * v_sh) / (4.0 * m_a)
        b1 = np.sqrt(8.0 * math.pi * rho * q1)
        b2 = r_b * b1

    if floor_compressed:
        b1 = np.maximum(b1, b0)
        b2 = r_b * b1
    else:
        b2 = np.maximum(b2, b0)
        b1 = np.maximum(b1, b0 / r_b)
    return b1, b2


def bell_max_momentum(
    r_sh_cm: float,
    v_sh_cm_s: float,
    rho_g_cm3: float,
    *,
    xi_cr: float,
    alpha: float,
    chi: float = 3.0,
    particle_mass_g: float = M_P_G,
    n_efolds: float = 5.0,
    i_override: float | None = None,
) -> float:
    """Maximum proton momentum from non-resonant Bell growth `int gamma_max dt = n_efolds`.

    Solves the implicit equation

    `X^(alpha - 3) * I(alpha; x_min, X) = (3 e R_sh / (2 n_efolds m c^2)) *`
    `(sqrt(4 pi rho) / c) * (xi_CR v_sh^2 / (alpha - 3))`

    for dimensionless `X = p_max / (m c)` via Brent root-finding in `ln(X)`.

    Args:
        r_sh_cm: Shock radius `R_sh` in `cm`.
        v_sh_cm_s: Shock velocity `v_sh` in `cm s^-1`.
        rho_g_cm3: Upstream mass density `rho` in `g cm^-3`.
        xi_cr: Cosmic-ray acceleration efficiency.
        alpha: Momentum-space spectral index (`> 3`).
        chi: Minimum momentum multiplier `x_min = chi * v_sh / c`.
        particle_mass_g: Accelerated particle mass `m` in `g`.
        n_efolds: Required growth e-foldings (default `5.0`).
        i_override: Optional fixed value of `I(alpha)` bypassing implicit dependence.

    Returns:
        Maximum momentum `p_max` in `g cm s^-1`.
    """
    r_sh = _positive_scalar("r_sh_cm", r_sh_cm)
    v_sh = _positive_scalar("v_sh_cm_s", v_sh_cm_s)
    rho = _positive_scalar("rho_g_cm3", rho_g_cm3)
    xi = _positive_scalar("xi_cr", xi_cr)
    ch = _positive_scalar("chi", chi)
    mass = _positive_scalar("particle_mass_g", particle_mass_g)
    nef = _positive_scalar("n_efolds", n_efolds)
    al = float(alpha)
    if not math.isfinite(al) or al <= 3.0:
        raise ValueError(f"alpha must be finite and > 3; got {alpha!r}.")

    rhs_no_i = (
        (3.0 * E_CHARGE_ESU * r_sh / (2.0 * nef * mass * C_CGS * C_CGS))
        * (math.sqrt(4.0 * math.pi * rho) / C_CGS)
        * (xi * v_sh * v_sh / (al - 3.0))
    )
    x_min = ch * v_sh / C_CGS

    if i_override is not None:
        i_val = _positive_scalar("i_override", i_override)
        x_val = (rhs_no_i / i_val) ** (1.0 / (al - 3.0))
        if x_val <= x_min:
            raise ValueError(
                f"bell_max_momentum(i_override={i_val!r}) yields x_max={x_val:.3e} <= "
                f"x_min={x_min:.3e}; no physical root above injection momentum."
            )
        return float(x_val * mass * C_CGS)

    def _residual(ln_x: float) -> float:
        x_val = math.exp(ln_x)
        i_val = pressure_integral(al, x_min, x_val)
        return (al - 3.0) * ln_x + math.log(i_val) - math.log(rhs_no_i)

    ln_lo = math.log(x_min * 1.0001)
    # Expand lower bracket cleanly toward x_min; fail explicitly if no root exists above x_min.
    while _residual(ln_lo) > 0.0 and ln_lo > math.log(x_min * (1.0 + 1e-12)):
        ln_lo = math.log(x_min + 0.1 * (math.exp(ln_lo) - x_min))
    if _residual(ln_lo) >= 0.0:
        raise ValueError(
            "bell_max_momentum has no physical root above x_min for the supplied shock parameters."
        )

    ln_hi = max(ln_lo + 4.0, 2.0)
    while _residual(ln_hi) < 0.0:
        ln_hi += 6.0
        if ln_hi > 60.0:
            raise RuntimeError("bell_max_momentum failed to bracket upper root.")

    ln_root = optimize.brentq(_residual, ln_lo, ln_hi, xtol=1e-13, rtol=1e-13)
    return float(math.exp(ln_root) * mass * C_CGS)


def bohm_acceleration_time(
    p_cgs: ArrayLike,
    v_sh_cm_s: ArrayLike,
    b1_g: ArrayLike,
    b2_g: ArrayLike,
    *,
    compression_ratio: float = 4.0,
    eta1: float = 1.0,
    eta2: float = 1.0,
) -> FloatArray:
    """DSA acceleration timescale `t_acc = 3 / (u_1 - u_2) * (D_1 / u_1 + D_2 / u_2)`.

    Uses Bohm diffusion `D_i(p) = eta_i * p c^2 / (3 e B_i)` with `u_1 = v_sh`
    and `u_2 = v_sh / r`.

    Args:
        p_cgs: Particle momentum in `g cm s^-1`.
        v_sh_cm_s: Shock velocity in `cm s^-1`.
        b1_g: Upstream magnetic field in `G`.
        b2_g: Downstream magnetic field in `G`.
        compression_ratio: Shock compression ratio `r > 1` (default `4.0`).
        eta1: Upstream Bohm diffusion multiplier `eta_1 >= 1`.
        eta2: Downstream Bohm diffusion multiplier `eta_2 >= 1`.

    Returns:
        Acceleration timescale `t_acc(p)` in `s`.
    """
    p_arr = _positive_array("p_cgs", p_cgs)
    v_sh = _positive_array("v_sh_cm_s", v_sh_cm_s)
    b1 = _positive_array("b1_g", b1_g)
    b2 = _positive_array("b2_g", b2_g)
    r = float(compression_ratio)
    if not math.isfinite(r) or r <= 1.0:
        raise ValueError(f"compression_ratio must be finite and > 1; got {compression_ratio!r}.")
    e1 = _positive_scalar("eta1", eta1)
    e2 = _positive_scalar("eta2", eta2)
    if e1 < 1.0 or e2 < 1.0:
        raise ValueError(f"eta1 and eta2 must be >= 1.0 (Bohm limit); got ({eta1!r}, {eta2!r}).")

    coeff = (
        (r / (r - 1.0)) * (C_CGS * C_CGS / (E_CHARGE_ESU * v_sh * v_sh)) * (e1 / b1 + r * e2 / b2)
    )
    return coeff * p_arr


def radiative_max_electron_momentum(
    v_sh_cm_s: float,
    b1_g: float,
    b2_g: float,
    t_age_s: float,
    *,
    compression_ratio: float = 4.0,
    u_ph_erg_cm3: float = 0.0,
    eta1: float = 1.0,
    eta2: float = 1.0,
    p_max_proton_cgs: float | None = None,
) -> tuple[float, str]:
    """Maximum electron momentum from `t_acc(p) = min(t_loss,eff(p), t_age)`.

    Solves the residence-time-weighted radiative cooling balance (Blasi 2010)
    and finite-age limit in exact closed form:

    - `t_acc(p) = K_acc * p`,
    - `t_loss,eff(p)^(-1) = b_eff * p` with
      `b_eff = [(eta_1/B_1) b_1 + (r eta_2/B_2) b_2] / [eta_1/B_1 + r eta_2/B_2]`,
      where `b_i = (4 sigma_T / (3 m_e^2 c^2)) * (B_i^2 / (8 pi) + U_ph)`.

    Args:
        v_sh_cm_s: Shock velocity in `cm s^-1`.
        b1_g: Upstream magnetic field in `G`.
        b2_g: Downstream magnetic field in `G`.
        t_age_s: Shock age in `s`.
        compression_ratio: Shock compression ratio `r > 1`.
        u_ph_erg_cm3: Isotropic photon energy density for Thomson IC losses in `erg cm^-3`.
        eta1: Upstream Bohm factor.
        eta2: Downstream Bohm factor.
        p_max_proton_cgs: Optional upper cap set by the proton escape limit `p_max,p`.

    Returns:
        Tuple `(p_max_e_cgs, regime)` where `regime` is `"radiative"`, `"age"`,
        or `"proton_limited"`.
    """
    v_sh = _positive_scalar("v_sh_cm_s", v_sh_cm_s)
    b1 = _positive_scalar("b1_g", b1_g)
    b2 = _positive_scalar("b2_g", b2_g)
    t_age = _positive_scalar("t_age_s", t_age_s)
    u_ph = float(u_ph_erg_cm3)
    if not math.isfinite(u_ph) or u_ph < 0.0:
        raise ValueError(f"u_ph_erg_cm3 must be finite and non-negative; got {u_ph_erg_cm3!r}.")
    r = float(compression_ratio)
    if not math.isfinite(r) or r <= 1.0:
        raise ValueError(f"compression_ratio must be finite and > 1; got {compression_ratio!r}.")
    e1 = _positive_scalar("eta1", eta1)
    e2 = _positive_scalar("eta2", eta2)
    if e1 < 1.0 or e2 < 1.0:
        raise ValueError(f"eta1 and eta2 must be >= 1.0 (Bohm limit); got ({eta1!r}, {eta2!r}).")

    w1 = e1 / b1
    w2 = r * e2 / b2
    k_acc = (r / (r - 1.0)) * (C_CGS * C_CGS / (E_CHARGE_ESU * v_sh * v_sh)) * (w1 + w2)

    b_pref = (4.0 * SIGMA_T_CM2) / (3.0 * M_E_G * M_E_G * C_CGS * C_CGS)
    b_rate_1 = b_pref * (b1 * b1 / (8.0 * math.pi) + u_ph)
    b_rate_2 = b_pref * (b2 * b2 / (8.0 * math.pi) + u_ph)
    b_eff = (w1 * b_rate_1 + w2 * b_rate_2) / (w1 + w2)

    p_rad = 1.0 / math.sqrt(k_acc * b_eff)
    p_age = t_age / k_acc

    if p_rad <= p_age:
        p_best, regime = p_rad, "radiative"
    else:
        p_best, regime = p_age, "age"

    if p_max_proton_cgs is not None:
        p_cap = _positive_scalar("p_max_proton_cgs", p_max_proton_cgs)
        if p_cap < p_best:
            return float(p_cap), "proton_limited"
    return float(p_best), regime


def _phi_cutoff_integral(u: FloatArray) -> FloatArray:
    """Evaluate `Phi(u) = int_0^u dt / (t * (exp(1/t) - 1))` to machine precision."""
    out = np.zeros_like(u, dtype=np.float64)
    # For u <= 1/700, exp(1/u) > exp(700) so the integrand vanishes identically in float64.
    active = u > (1.0 / 700.0)
    if not np.any(active):
        return out

    u_act = u[active]
    # Split each integral at t_lo = min(u_i, 1/700) -> u_i; use two sub-intervals for u > 1
    res = np.empty_like(u_act)
    t_floor = 1.0 / 700.0

    def _gl_seg(a: FloatArray, b: FloatArray) -> FloatArray:
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        # Shape (N, 24)
        t = mid[:, None] + half[:, None] * _GL24_X[None, :]
        inv_t = 1.0 / t
        # Use expm1 for small inv_t and exact exp(-inv_t)/(1 - exp(-inv_t)) for moderate inv_t
        denom = np.where(inv_t < 50.0, np.expm1(np.minimum(inv_t, 50.0)), np.inf)
        val = np.where(inv_t < 50.0, 1.0 / (t * denom), np.exp(-inv_t) / t)
        return half * np.sum(val * _GL24_W[None, :], axis=1)

    lo_mask = u_act <= 1.0
    if np.any(lo_mask):
        ua = u_act[lo_mask]
        a0 = np.full_like(ua, t_floor)
        # Split at geometric midpoint for steep exponential rise
        mid_g = np.sqrt(a0 * ua)
        res[lo_mask] = _gl_seg(a0, mid_g) + _gl_seg(mid_g, ua)

    hi_mask = ~lo_mask
    if np.any(hi_mask):
        ua = u_act[hi_mask]
        a0 = np.full_like(ua, t_floor)
        ones = np.ones_like(ua)
        mid_g = np.sqrt(a0 * ones)
        # [t_floor, 1] + [1, u] (split at sqrt(u) if u > 4)
        part_lo = _gl_seg(a0, mid_g) + _gl_seg(mid_g, ones)
        mid_hi = np.sqrt(ua)
        part_hi = _gl_seg(ones, mid_hi) + _gl_seg(mid_hi, ua)
        res[hi_mask] = part_lo + part_hi

    out[active] = res
    return out


def free_escape_spectrum(
    p_cgs: ArrayLike,
    p_inj_cgs: float,
    p_max_cgs: float,
    *,
    alpha: float = 4.0,
    norm_a: float = 1.0,
) -> FloatArray:
    """Caprioli et al. (2009) free-escape boundary DSA momentum distribution.

    Evaluates

    `f(p) = norm_a * exp[-alpha * int_{p_inj}^{p} dp' / (p' (1 - exp(-p_max / p')))]`

    using the exact decomposition `1 / (1 - e^(-1/u)) = 1 + 1 / (e^(1/u) - 1)`,
    so `f(p) = norm_a * (p / p_inj)^(-alpha) * exp[-alpha * (Phi(p/p_max) - Phi(p_inj/p_max))]`.
    Satisfies the exact upstream escape identity
    `-d/d(ln p) [p^alpha f(p)] = alpha * p^alpha * f(p) * G(p)` everywhere.

    Args:
        p_cgs: Momentum grid `p` in `g cm s^-1`.
        p_inj_cgs: Reference/injection momentum `p_inj` where `f(p_inj) = norm_a`.
        p_max_cgs: Instantaneous maximum momentum `p_max` in `g cm s^-1`.
        alpha: Power-law slope `q_0 = 3 r / (r - 1)` (or steepened postcursor slope).
        norm_a: Distribution amplitude `f(p_inj)`.

    Returns:
        Phase-space density `f(p)` with the same shape as `p_cgs`.
    """
    p_arr = _positive_array("p_cgs", p_cgs)
    p_inj = _positive_scalar("p_inj_cgs", p_inj_cgs)
    p_max = _positive_scalar("p_max_cgs", p_max_cgs)
    al = _positive_scalar("alpha", alpha)
    amp = float(norm_a)
    if not math.isfinite(amp) or amp < 0.0:
        raise ValueError(f"norm_a must be finite and non-negative; got {norm_a!r}.")

    u_arr = np.atleast_1d(p_arr / p_max)
    phi_u = _phi_cutoff_integral(u_arr).reshape(p_arr.shape)
    phi_0 = float(_phi_cutoff_integral(np.array([p_inj / p_max]))[0])
    log_f = -al * np.log(p_arr / p_inj) - al * (phi_u - phi_0)
    # Underflow deep cutoff tails cleanly to 0.0 instead of clamping to an artificial floor.
    return np.where(log_f > -700.0, amp * np.exp(np.clip(log_f, -700.0, 700.0)), 0.0)


def radiative_cutoff_electron_spectrum(
    p_cgs: ArrayLike,
    f_proton: ArrayLike,
    p_max_e_cgs: float,
    *,
    k_ep: float = 1.0,
) -> FloatArray:
    """Zirakashvili & Aharonian (2007) synchrotron-cutoff electron spectrum.

    Evaluates

    `f_e(p) = k_ep * f_p(p) * [1 + 0.523 * (p / p_max,e)^(9/4)]^2 * exp(-(p / p_max,e)^2)`.

    Args:
        p_cgs: Electron momentum array in `g cm s^-1`.
        f_proton: Underlying proton phase-space distribution `f_p(p)`.
        p_max_e_cgs: Instantaneous electron maximum momentum in `g cm s^-1`.
        k_ep: Electron-to-proton normalization ratio at low momentum.

    Returns:
        Electron phase-space density `f_e(p)` matching `p_cgs`.
    """
    p_arr = _positive_array("p_cgs", p_cgs)
    fp = np.asarray(f_proton, dtype=np.float64)
    if fp.shape != p_arr.shape or not np.all(np.isfinite(fp)) or np.any(fp < 0.0):
        raise ValueError("f_proton must match p_cgs and be finite and non-negative.")
    p_max_e = _positive_scalar("p_max_e_cgs", p_max_e_cgs)
    kep = float(k_ep)
    if not math.isfinite(kep) or kep < 0.0:
        raise ValueError(f"k_ep must be finite and non-negative; got {k_ep!r}.")

    x = p_arr / p_max_e
    # Avoid overflow in x^(9/4) when exp(-x^2) has already underflowed to zero.
    x_safe = np.minimum(x, 30.0)
    bump = np.square(1.0 + 0.523 * np.power(x_safe, 2.25))
    cutoff = np.where(x < 27.0, np.exp(-(x_safe * x_safe)), 0.0)
    return kep * fp * bump * cutoff


def escape_kernel(p_cgs: ArrayLike, p_max_cgs: ArrayLike) -> FloatArray:
    """Upstream free-escape spectral kernel `G(p) = 1 / (exp(p_max / p) - 1)`.

    Evaluated safely without overflow across arbitrary `p_max / p`.

    Args:
        p_cgs: Particle momentum(s) in `g cm s^-1`.
        p_max_cgs: Maximum momentum(s) in `g cm s^-1`.

    Returns:
        Dimensionless escape kernel `G(p)` broadcast to `(p_cgs, p_max_cgs)`.
    """
    p_arr = _positive_array("p_cgs", p_cgs)
    pm_arr = _positive_array("p_max_cgs", p_max_cgs)
    ratio = pm_arr / p_arr
    return np.where(
        ratio < 50.0,
        1.0 / np.expm1(np.minimum(ratio, 50.0)),
        np.where(ratio < 700.0, np.exp(-np.minimum(ratio, 700.0)), 0.0),
    )
