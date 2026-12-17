"""Spherical blast-wave shock dynamics for uniform and structured circumstellar media.

Provides smooth analytic ejecta-dominated to Sedov-Taylor shock trajectories
(Truelove & McKee 1999) with exact analytic velocity derivatives, radiative
cooling timescales (Blondin et al. 1998), piecewise wind-bubble-ISM density
profiles, and Ostriker-McKee / Ptuskin-Zirakashvili (2005) thin-shell shock
velocity and age integrals.

All dimensional quantities use strict Gaussian cgs units (`cm`, `s`, `g`,
`erg`, `cm^-3`, `g cm^-3`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

# 16-point Gauss-Legendre nodes/weights on [-1, 1] for piecewise mass integration.
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(16)


def _positive_scalar(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive; got {value!r}.")
    return val


def _positive_1d(name: str, value: ArrayLike) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must be a non-empty 1D array of finite positive values.")
    return arr


def truelove_mckee_scales(
    e_sn_erg: float,
    m_ej_g: float,
    rho0_g_cm3: float,
    *,
    c_fe: float = 0.38,
) -> tuple[float, float]:
    """Characteristic radius `R_0` and transition time `t_c` in a uniform medium.

    Computes the swept-mass length scale

    `R_0 = (3 M_ej / (4 pi rho_0))^(1/3)`

    and the smooth transition timescale

    `t_c = [R_0 * (rho_0 M_ej / (c_fe E_SN^2))^(1/7)]^(7/4)`

    matching Truelove & McKee (1999) and Cardillo et al. (2015).

    Args:
        e_sn_erg: Explosion kinetic energy `E_SN` in `erg`.
        m_ej_g: Ejecta mass `M_ej` in `g`.
        rho0_g_cm3: Ambient mass density `rho_0` in `g cm^-3`.
        c_fe: Dimensionless ejecta-dominated structure factor (default `0.38`).

    Returns:
        Tuple `(r_char_cm, t_char_s)` in `(cm, s)`.
    """
    e_sn = _positive_scalar("e_sn_erg", e_sn_erg)
    m_ej = _positive_scalar("m_ej_g", m_ej_g)
    rho0 = _positive_scalar("rho0_g_cm3", rho0_g_cm3)
    cfe = _positive_scalar("c_fe", c_fe)

    r_char = (3.0 * m_ej / (4.0 * math.pi * rho0)) ** (1.0 / 3.0)
    t_char = (r_char * ((rho0 * m_ej) / (cfe * e_sn * e_sn)) ** (1.0 / 7.0)) ** (7.0 / 4.0)
    return float(r_char), float(t_char)


def truelove_mckee_transition(
    time_s: ArrayLike,
    *,
    r_char_cm: float,
    t_char_s: float,
    lambda_fe: float = 4.0 / 7.0,
    lambda_st: float = 2.0 / 5.0,
    smoothness: float = -5.0,
) -> tuple[FloatArray, FloatArray]:
    """Smooth ejecta-dominated to Sedov-Taylor radius and exact analytic velocity.

    Evaluates

    `R(t) = R_0 * [(t / t_c)^(a * lambda_fe) + (t / t_c)^(a * lambda_st)]^(1/a)`

    with negative blending exponent `a = smoothness < 0` so that
    `R(t) ~ R_0 (t/t_c)^lambda_fe` for `t << t_c` and
    `R(t) ~ R_0 (t/t_c)^lambda_st` for `t >> t_c`. The shock velocity is
    evaluated via the exact logarithmic derivative

    `v(t) = dR/dt = (R(t) / t) * [w_fe * lambda_fe + (1 - w_fe) * lambda_st]`

    with logistic weight `w_fe = 1 / (1 + exp(-a * (lambda_fe - lambda_st) * ln(t/t_c)))`,
    avoiding overflow or cancellation across arbitrary dynamic ranges.

    Args:
        time_s: Positive shock age(s) `t` in `s`.
        r_char_cm: Characteristic radius `R_0` in `cm`.
        t_char_s: Characteristic transition timescale `t_c` in `s`.
        lambda_fe: Early ejecta-dominated expansion exponent (`> lambda_st`).
        lambda_st: Late Sedov-Taylor expansion exponent (`> 0`).
        smoothness: Negative smoothing exponent `a < 0` (default `-5.0`).

    Returns:
        Tuple `(r_sh_cm, v_sh_cm_s)` with the same shape as `time_s`.
    """
    t_arr = np.asarray(time_s, dtype=np.float64)
    if t_arr.size == 0 or not np.all(np.isfinite(t_arr)) or np.any(t_arr <= 0.0):
        raise ValueError("time_s must contain finite strictly positive values.")
    r0 = _positive_scalar("r_char_cm", r_char_cm)
    tc = _positive_scalar("t_char_s", t_char_s)
    l_fe = _positive_scalar("lambda_fe", lambda_fe)
    l_st = _positive_scalar("lambda_st", lambda_st)
    a = float(smoothness)
    if not math.isfinite(a) or a >= 0.0:
        raise ValueError(f"smoothness must be finite and strictly negative; got {smoothness!r}.")
    if l_fe <= l_st:
        raise ValueError("lambda_fe must be strictly greater than lambda_st.")

    ln_tau = np.log(t_arr) - math.log(tc)
    term_fe = a * l_fe * ln_tau
    term_st = a * l_st * ln_tau
    ln_s = np.logaddexp(term_fe, term_st)
    r_sh = r0 * np.exp(ln_s / a)

    # Exact derivative: d(ln R)/d(ln t) = w_fe * lambda_fe + (1 - w_fe) * lambda_st.
    delta = term_fe - term_st
    w_fe = np.where(
        delta >= 0.0,
        1.0 / (1.0 + np.exp(-np.clip(delta, -700.0, 700.0))),
        np.exp(np.clip(delta, -700.0, 700.0)) / (1.0 + np.exp(np.clip(delta, -700.0, 700.0))),
    )
    eff_lambda = w_fe * l_fe + (1.0 - w_fe) * l_st
    v_sh = (r_sh / t_arr) * eff_lambda
    return r_sh, v_sh


def radiative_cooling_time(
    v_sh_cm_s: ArrayLike,
    n_ism_cm3: ArrayLike,
    *,
    coeff_s: float = 3.15576e13,
    v_ref_cm_s: float = 1.0e8,
) -> FloatArray:
    """Radiative shell-formation cooling timescale (Blondin et al. 1998).

    Evaluates `t_cool = coeff_s * (n_ism / 1 cm^-3)^(-1) * (v_sh / v_ref)^3`.
    With default `coeff_s = 10^3 kyr = 1 Myr = 3.15576e13 s` and
    `v_ref = 10^8 cm s^-1`, this matches
    `10^3 (n_0 / 1 cm^-3)^(-1) (v_sh / 10^8 cm s^-1)^3 kyr`.

    Args:
        v_sh_cm_s: Shock speed(s) in `cm s^-1`.
        n_ism_cm3: Ambient hydrogen number density in `cm^-3`.
        coeff_s: Normalization timescale at `n_ism = 1 cm^-3, v_sh = v_ref` in `s`.
        v_ref_cm_s: Reference shock velocity in `cm s^-1`.

    Returns:
        Cooling timescale(s) `t_cool` in `s`.
    """
    v_arr = np.asarray(v_sh_cm_s, dtype=np.float64)
    n_arr = np.asarray(n_ism_cm3, dtype=np.float64)
    if not np.all(np.isfinite(v_arr)) or np.any(v_arr <= 0.0):
        raise ValueError("v_sh_cm_s must be finite and strictly positive.")
    if not np.all(np.isfinite(n_arr)) or np.any(n_arr <= 0.0):
        raise ValueError("n_ism_cm3 must be finite and strictly positive.")
    c_s = _positive_scalar("coeff_s", coeff_s)
    v_ref = _positive_scalar("v_ref_cm_s", v_ref_cm_s)
    return c_s * np.power(v_arr / v_ref, 3.0) / n_arr


def piecewise_csm_density(
    radius_cm: ArrayLike,
    *,
    mdot_g_s: float,
    u_wind_cm_s: float,
    r_wind_cm: float,
    rho_bubble_g_cm3: float,
    r_bubble_cm: float,
    rho_ism_g_cm3: float,
) -> FloatArray:
    """Three-zone circumstellar mass density profile (wind -> bubble -> ISM).

    Returns:
    - `mdot / (4 pi u_wind r^2)` for `r < r_wind_cm`,
    - `rho_bubble_g_cm3` for `r_wind_cm <= r < r_bubble_cm`,
    - `rho_ism_g_cm3` for `r >= r_bubble_cm`.

    Args:
        radius_cm: Positive galactocentric/remnant radii `r` in `cm`.
        mdot_g_s: Progenitor stellar wind mass-loss rate in `g s^-1`.
        u_wind_cm_s: Stellar wind terminal velocity in `cm s^-1`.
        r_wind_cm: Outer radius of the dense wind zone `r_1` in `cm`.
        rho_bubble_g_cm3: Mass density inside the hot wind-blown bubble in `g cm^-3`.
        r_bubble_cm: Outer radius of the hot bubble `r_b` (`> r_wind_cm`) in `cm`.
        rho_ism_g_cm3: Ambient uniform ISM mass density in `g cm^-3`.

    Returns:
        Mass density `rho(r)` in `g cm^-3` with the same shape as `radius_cm`.
    """
    r_arr = np.asarray(radius_cm, dtype=np.float64)
    if r_arr.size == 0 or not np.all(np.isfinite(r_arr)) or np.any(r_arr <= 0.0):
        raise ValueError("radius_cm must contain finite strictly positive values.")
    mdot = _positive_scalar("mdot_g_s", mdot_g_s)
    u_w = _positive_scalar("u_wind_cm_s", u_wind_cm_s)
    r1 = _positive_scalar("r_wind_cm", r_wind_cm)
    rho_b = _positive_scalar("rho_bubble_g_cm3", rho_bubble_g_cm3)
    rb = _positive_scalar("r_bubble_cm", r_bubble_cm)
    rho_ism = _positive_scalar("rho_ism_g_cm3", rho_ism_g_cm3)
    if rb <= r1:
        raise ValueError("r_bubble_cm must be strictly greater than r_wind_cm.")

    rho_wind = mdot / (4.0 * math.pi * u_w * r_arr * r_arr)
    return np.where(r_arr < r1, rho_wind, np.where(r_arr < rb, rho_b, rho_ism))


def swept_mass(
    radius_cm: ArrayLike,
    rho_fn: Callable[[FloatArray], FloatArray],
    *,
    m_ej_g: float = 0.0,
    breakpoints_cm: Sequence[float] = (),
) -> FloatArray:
    """Cumulative enclosed mass `M(R) = M_ej + 4 pi int_0^R rho(r) r^2 dr`.

    Integrates each sub-interval `[r_i, r_{i+1}]` (split at any supplied
    density discontinuity `breakpoints_cm`) with 16-point Gauss-Legendre
    quadrature, remaining exact through sharp wind-bubble-ISM jumps and
    inverse-square wind singularities (`r^2 rho(r) = const` as `r -> 0`).

    Args:
        radius_cm: Strictly increasing 1D array of positive radii in `cm`.
        rho_fn: Callable mapping a 1D array of radii (`cm`) to mass density
            (`g cm^-3`).
        m_ej_g: Non-negative ejecta mass `M_ej` in `g`.
        breakpoints_cm: Optional radii (`cm`) where `rho_fn` has step
            discontinuities so sub-intervals are split cleanly.

    Returns:
        Cumulative mass `M(R)` in `g` on `radius_cm`.
    """
    r_grid = _positive_1d("radius_cm", radius_cm)
    if r_grid.size >= 2 and np.any(np.diff(r_grid) <= 0.0):
        raise ValueError("radius_cm must be strictly increasing.")
    m_ej = float(m_ej_g)
    if not math.isfinite(m_ej) or m_ej < 0.0:
        raise ValueError(f"m_ej_g must be finite and non-negative; got {m_ej_g!r}.")

    bp: list[float] = []
    for raw_b in breakpoints_cm:
        b_val = float(raw_b)
        if not math.isfinite(b_val) or b_val <= 0.0:
            raise ValueError(
                f"breakpoints_cm entries must be finite and strictly positive; got {raw_b!r}."
            )
        if b_val < float(r_grid[-1]):
            bp.append(b_val)
    bp.sort()

    def _integrate_segment(a: float, b: float) -> float:
        if b <= a:
            return 0.0
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        pts = mid + half * _GL_NODES
        rho_pts = np.asarray(rho_fn(pts), dtype=np.float64)
        if rho_pts.shape != pts.shape:
            raise ValueError(f"rho_fn must return array of shape {pts.shape}; got {rho_pts.shape}.")
        if not np.all(np.isfinite(rho_pts)) or np.any(rho_pts < 0.0):
            raise ValueError("rho_fn returned negative or non-finite densities.")
        return float(4.0 * math.pi * half * np.sum(_GL_WEIGHTS * rho_pts * pts * pts))

    def _integrate_split(a: float, b: float) -> float:
        cuts = [a] + [c for c in bp if a < c < b] + [b]
        total = 0.0
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            total += _integrate_segment(lo, hi)
        return total

    masses = np.empty_like(r_grid)
    running = m_ej + _integrate_split(0.0, float(r_grid[0]))
    masses[0] = running
    for idx in range(1, r_grid.size):
        running += _integrate_split(float(r_grid[idx - 1]), float(r_grid[idx]))
        masses[idx] = running
    return masses


def thin_shell_velocity(
    radius_cm: ArrayLike,
    mass_g: ArrayLike,
    *,
    e_sn_erg: float,
    gamma_ad: float = 5.0 / 3.0,
) -> FloatArray:
    """Thin-shell spherical blast-wave velocity `v_sh(R)` (Ptuskin & Zirakashvili 2005).

    Evaluates

    `v_sh(R) = ((gamma + 1) / 2) * sqrt(2 d E_SN / (M(R)^2 R^d) * int_0^R r^(d-1) M(r) dr)`

    where `d = 6 (gamma - 1) / (gamma + 1)`. Recovers the exact free-expansion
    limit `((gamma+1)/2) sqrt(2 E_SN / M_ej)`, uniform-medium Sedov-Taylor
    scaling `v ~ R^(-3/2)`, and stellar-wind scaling `v ~ R^(-1/2)`. The inner
    cap `[0, R_0]` assumes constant core mass `M(r) ~ M(R_0)`; for zero-ejecta
    self-similar power-law media this introduces an `O(1)` boundary excess at
    the first node `R_0` that decays rapidly as `(R_0 / R)^(d + s)` (`s = 3`
    uniform, `s = 1` wind).

    Args:
        radius_cm: Strictly increasing 1D array of positive radii `R` in `cm`.
        mass_g: Non-decreasing positive enclosed mass `M(R)` in `g` matching `radius_cm`.
        e_sn_erg: Explosion kinetic energy `E_SN` in `erg`.
        gamma_ad: Gas adiabatic index `gamma > 1` (default `5/3`).

    Returns:
        Shock velocity `v_sh(R)` in `cm s^-1` matching `radius_cm`.
    """
    r_arr = _positive_1d("radius_cm", radius_cm)
    m_arr = _positive_1d("mass_g", mass_g)
    if m_arr.shape != r_arr.shape:
        raise ValueError("mass_g must have the same shape as radius_cm.")
    if r_arr.size < 2 or np.any(np.diff(r_arr) <= 0.0):
        raise ValueError("radius_cm must have >= 2 strictly increasing points.")
    if np.any(np.diff(m_arr) < 0.0):
        raise ValueError("mass_g must be non-decreasing with radius_cm.")
    e_sn = _positive_scalar("e_sn_erg", e_sn_erg)
    gam = float(gamma_ad)
    if not math.isfinite(gam) or gam <= 1.0:
        raise ValueError(f"gamma_ad must be finite and > 1; got {gamma_ad!r}.")

    d_exp = 6.0 * (gam - 1.0) / (gam + 1.0)
    # Integrate int_0^R r^(d-1) M(r) dr in scaled coordinates u = R / R_scale to prevent overflow.
    r_scale = float(r_arr[-1])
    u = r_arr / r_scale
    m_scale = float(m_arr[-1])
    m_norm = m_arr / m_scale

    # Analytic power-law integration on each radial cell [u_i, u_{i+1}] in log-log space
    # is exact for both uniform (M ~ r^3), wind (M ~ r), and constant-mass (M ~ const) regimes.
    integ = np.empty_like(u)
    # Inner cap [0, u_0]: assume M(r) ~ M_0 for r <= r_0 (ejecta-dominated core)
    integ[0] = (u[0] ** d_exp) * m_norm[0] / d_exp
    for i in range(1, u.size):
        u0, u1 = float(u[i - 1]), float(u[i])
        m0, m1 = float(m_norm[i - 1]), float(m_norm[i])
        if m1 > m0 and u1 > u0:
            slope = math.log(m1 / m0) / math.log(u1 / u0)
            p_tot = d_exp + slope
            if abs(p_tot) > 1e-9:
                # m(r) = m0 * (r/u0)^slope => int u0^u1 r^(d-1) m(r) dr
                cell = (m1 * (u1**d_exp) - m0 * (u0**d_exp)) / p_tot
            else:
                cell = m0 * (u0**d_exp) * math.log(u1 / u0)
        else:
            cell = m0 * ((u1**d_exp) - (u0**d_exp)) / d_exp
        integ[i] = integ[i - 1] + cell

    pref = 0.5 * (gam + 1.0)
    # Factor out r_scale^d and m_scale cleanly: (2 d E_SN / m_scale) * integ / (m_norm^2 * u^d)
    radicand = (2.0 * d_exp * e_sn / m_scale) * integ / (m_norm * m_norm * np.power(u, d_exp))
    return pref * np.sqrt(np.maximum(radicand, 0.0))


def shock_age(
    radius_cm: ArrayLike,
    velocity_cm_s: ArrayLike,
    *,
    t_inner_s: float | None = None,
) -> FloatArray:
    """Shock age `t(R) = t_inner + int_{R_0}^R dr / v_sh(r)`.

    Evaluates the cumulative integral using piecewise power-law (exact in
    log-log space) integration over each radial interval `[R_i, R_{i+1}]`.

    Args:
        radius_cm: Strictly increasing 1D array of positive radii `R` in `cm`.
        velocity_cm_s: Positive shock velocities `v_sh(R)` in `cm s^-1`.
        t_inner_s: Initial age at `radius_cm[0]` in `s`. If `None`, defaults
            to `radius_cm[0] / velocity_cm_s[0]` (constant-velocity inner core).

    Returns:
        Strictly increasing shock age `t(R)` in `s` matching `radius_cm`.
    """
    r_arr = _positive_1d("radius_cm", radius_cm)
    v_arr = _positive_1d("velocity_cm_s", velocity_cm_s)
    if v_arr.shape != r_arr.shape:
        raise ValueError("velocity_cm_s must have the same shape as radius_cm.")
    if r_arr.size < 2 or np.any(np.diff(r_arr) <= 0.0):
        raise ValueError("radius_cm must have >= 2 strictly increasing points.")

    if t_inner_s is None:
        t0 = float(r_arr[0] / v_arr[0])
    else:
        t0 = float(t_inner_s)
        if not math.isfinite(t0) or t0 < 0.0:
            raise ValueError(f"t_inner_s must be finite and non-negative; got {t_inner_s!r}.")

    age = np.empty_like(r_arr)
    age[0] = t0
    for i in range(1, r_arr.size):
        r0, r1 = float(r_arr[i - 1]), float(r_arr[i])
        v0, v1 = float(v_arr[i - 1]), float(v_arr[i])
        # Exact integral of r^0 / v(r) assuming power-law v(r) = v0 * (r/r0)^s on [r0, r1]
        s = math.log(v1 / v0) / math.log(r1 / r0)
        one_minus_s = 1.0 - s
        if abs(one_minus_s) > 1e-8:
            dt = (r1 / v1 - r0 / v0) / one_minus_s
        else:
            dt = (r0 / v0) * math.log(r1 / r0)
        age[i] = age[i - 1] + dt
    return age
