"""Thin-shell dynamics, magnetic-pressure closures, and Rayleigh-Taylor diagnostics.

General solver primitives for a relativistic magnetized bubble (such as a pulsar
wind nebula or wind-blown cavity) bounded by a swept-up thin shell evolving inside
an expanding or stationary ambient medium.

All quantities use Gaussian CGS units (`cm`, `s`, `g`, `erg`, `G`, `dyn cm^-2`).
"""

from __future__ import annotations

import math

import astropy.constants as const
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import integrate

FloatArray = NDArray[np.float64]

C_CGS: float = float(const.c.cgs.value)


def _positive_scalar(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and positive; got {value!r}.")
    return val


def pulsar_spindown_luminosity(
    t_s: ArrayLike,
    edot0_erg_s: float,
    tau_sd_s: float,
    braking_index: float = 3.0,
) -> FloatArray:
    """Dipole/general braking-index spin-down luminosity `Edot(t)` (`erg s^-1`)."""
    edot0 = _positive_scalar("edot0_erg_s", edot0_erg_s)
    tau = _positive_scalar("tau_sd_s", tau_sd_s)
    p = float(braking_index)
    if not math.isfinite(p) or p <= 1.0:
        raise ValueError(f"braking_index must be finite and > 1; got {braking_index!r}.")
    t_arr = np.asarray(t_s, dtype=np.float64)
    if np.any(~np.isfinite(t_arr)) or np.any(t_arr < 0.0):
        raise ValueError("t_s must be finite and non-negative.")
    exponent = -(p + 1.0) / (p - 1.0)
    return edot0 * np.power(1.0 + t_arr / tau, exponent)


def pulsar_spindown_energy_integral(
    t0_s: float,
    t1_s: float,
    edot0_erg_s: float,
    tau_sd_s: float,
    braking_index: float = 3.0,
) -> float:
    """Exact analytic integral `int_{t0}^{t1} Edot(t) dt` in `erg`."""
    t0 = float(t0_s)
    t1 = float(t1_s)
    if not (math.isfinite(t0) and math.isfinite(t1)) or t0 < 0.0 or t1 < t0:
        raise ValueError(f"Require 0 <= t0_s <= t1_s; got ({t0_s!r}, {t1_s!r}).")
    if t1 == t0:
        return 0.0
    edot0 = _positive_scalar("edot0_erg_s", edot0_erg_s)
    tau = _positive_scalar("tau_sd_s", tau_sd_s)
    p = float(braking_index)
    if not math.isfinite(p) or p <= 1.0:
        raise ValueError(f"braking_index must be finite and > 1; got {braking_index!r}.")

    y = (p + 1.0) / (p - 1.0)  # strictly > 1
    x0 = t0 / tau
    x1 = t1 / tau
    # Exact antiderivative of (1 + x)^(-y) is -(1 + x)^(1 - y) / (y - 1)
    q = y - 1.0
    return float((edot0 * tau / q) * ((1.0 + x0) ** (-q) - (1.0 + x1) ** (-q)))


def initial_adiabatic_bubble_energy(
    t_s: float,
    edot0_erg_s: float,
    tau_sd_s: float,
    braking_index: float = 3.0,
) -> float:
    """Exact solution of `dE/dt = Edot(t) - E/t` with `E(0) = 0` (`erg`).

    Solves the constant-expansion-velocity adiabatic bubble energy ODE analytically
    for arbitrary braking index `p > 1`, using the smooth `y = 2` (`p = 3`) branch
    and small-`x` cancellation-free expansion when `x = t / tau_sd < 1e-6`.
    """
    t_val = _positive_scalar("t_s", t_s)
    edot0 = _positive_scalar("edot0_erg_s", edot0_erg_s)
    tau = _positive_scalar("tau_sd_s", tau_sd_s)
    p = float(braking_index)
    if not math.isfinite(p) or p <= 1.0:
        raise ValueError(f"braking_index must be finite and > 1; got {braking_index!r}.")

    y = (p + 1.0) / (p - 1.0)
    x = t_val / tau
    if (y + 5.0) * x < 0.05:
        # Cancellation-free Taylor expansion valid uniformly for all p > 1 when (y + 5)*x < 0.05
        # (7th term bounded by < 2e-11 relative to leading term).
        term = 1.0
        eps = 0.0
        for k in range(6):
            if k > 0:
                term *= -(y + k - 1.0) * x / float(k)
            eps += term / float(k + 2)
        eps *= x
    elif abs(y - 2.0) < 1.0e-12:
        eps = math.log1p(x) / x - 1.0 / (1.0 + x)
    elif abs(y - 2.0) < 1.0e-2 or y * x < 0.5:
        # Strictly positive integrand eliminates cancellation near y = 2 or moderate y*x
        pts = [p_s for p_s in (1.0 / max(y * x, 1.0), 5.0 / max(y * x, 1.0)) if 0.0 < p_s < 1.0]
        val, _ = integrate.quad(
            lambda s: s * ((1.0 + x * s) ** (-y)),
            0.0,
            1.0,
            points=pts or None,
            epsabs=0.0,
            epsrel=1.0e-13,
        )
        eps = x * val
    else:
        eps = ((1.0 + x) ** (1.0 - y)) / (1.0 - y) - ((1.0 + x) ** (2.0 - y) - 1.0) / (
            x * (1.0 - y) * (2.0 - y)
        )
    return float(edot0 * tau * eps)


def advance_flux_conserving_magnetic_energy(
    e_b_old_erg: float,
    de_b_inj_erg: float,
    r_old_cm: float,
    r_new_cm: float,
) -> tuple[float, float]:
    """Second-order flux-conserving magnetic energy update for `d(R E_B)/dt = Q_B(t) R(t)`.

    Applies the midpoint-radius rule `R_mid = (R_old + R_new) / 2` to the exact integral
    `E_B(t1) = [R_old E_B(t0) + int_{t0}^{t1} Q_B(t) R(t) dt] / R_new`, eliminating the
    O(dt) endpoint-deposition bias while conserving `E_B_new - E_B_old = dE_inj - W_ad_B`
    to machine precision.

    Returns `(e_b_new_erg, w_ad_b_erg)` where `w_ad_b_erg > 0` during expansion.
    """
    e_b0 = float(e_b_old_erg)
    de_b = float(de_b_inj_erg)
    if not math.isfinite(e_b0) or e_b0 < 0.0:
        raise ValueError(f"e_b_old_erg must be finite and non-negative; got {e_b_old_erg!r}.")
    if not math.isfinite(de_b) or de_b < 0.0:
        raise ValueError(f"de_b_inj_erg must be finite and non-negative; got {de_b_inj_erg!r}.")
    r0 = _positive_scalar("r_old_cm", r_old_cm)
    r1 = _positive_scalar("r_new_cm", r_new_cm)

    r_ratio = r0 / r1
    r_mid_ratio = 0.5 * (r0 + r1) / r1
    e_b_new = e_b0 * r_ratio + de_b * r_mid_ratio
    w_ad_b = e_b0 * (1.0 - r_ratio) + de_b * (1.0 - r_mid_ratio)
    return float(e_b_new), float(w_ad_b)


def chevalier_early_pwn_radius(
    t_s: ArrayLike,
    e_sn_erg: float,
    m_ej_g: float,
    edot0_erg_s: float,
    coeff: float = 1.44,
) -> tuple[FloatArray, FloatArray]:
    """Self-similar early adiabatic PWN radius `R ~ t^(6/5)` and speed `v = 1.2 R/t`."""
    e_sn = _positive_scalar("e_sn_erg", e_sn_erg)
    m_ej = _positive_scalar("m_ej_g", m_ej_g)
    edot0 = _positive_scalar("edot0_erg_s", edot0_erg_s)
    c_val = _positive_scalar("coeff", coeff)
    t_arr = np.asarray(t_s, dtype=np.float64)
    if np.any(~np.isfinite(t_arr)) or np.any(t_arr <= 0.0):
        raise ValueError("t_s must be finite and positive.")

    pref = c_val * (((e_sn**3) * (edot0**2) / (m_ej**5)) ** 0.1)
    r_cm = pref * np.power(t_arr, 1.2)
    v_cm_s = 1.2 * r_cm / t_arr
    return r_cm, v_cm_s


def termination_shock_radius(
    edot_erg_s: ArrayLike,
    p_bubble_dyn_cm2: ArrayLike,
    filling_factor: float = 1.0,
) -> FloatArray:
    """Wind termination shock radius `r_ts = sqrt(Edot / (4 pi xi c P))` (`cm`)."""
    xi = _positive_scalar("filling_factor", filling_factor)
    edot = np.asarray(edot_erg_s, dtype=np.float64)
    pres = np.asarray(p_bubble_dyn_cm2, dtype=np.float64)
    if np.any(~np.isfinite(edot)) or np.any(edot < 0.0):
        raise ValueError("edot_erg_s must be finite and non-negative.")
    if np.any(~np.isfinite(pres)) or np.any(pres <= 0.0):
        raise ValueError("p_bubble_dyn_cm2 must be finite and positive.")
    return np.sqrt(edot / (4.0 * math.pi * xi * C_CGS * pres))


def bubble_magnetic_field(e_b_erg: ArrayLike, r_cm: ArrayLike) -> FloatArray:
    """Uniform magnetic field strength `B = sqrt(8 pi E_B / V)` (`G`) in a sphere of radius `R`."""
    eb = np.asarray(e_b_erg, dtype=np.float64)
    r = np.asarray(r_cm, dtype=np.float64)
    if np.any(~np.isfinite(eb)) or np.any(eb < 0.0):
        raise ValueError("e_b_erg must be finite and non-negative.")
    if np.any(~np.isfinite(r)) or np.any(r <= 0.0):
        raise ValueError("r_cm must be finite and positive.")
    vol = (4.0 * math.pi / 3.0) * np.power(r, 3.0)
    return np.sqrt(8.0 * math.pi * eb / vol)


def bubble_magnetic_pressure(
    e_b_erg: ArrayLike,
    r_cm: ArrayLike,
    *,
    closure: str = "isotropic",
) -> FloatArray:
    """Magnetic pressure `P_B` (`dyn cm^-2`) inside a uniform spherical bubble.

    Parameters
    ----------
    closure : {"isotropic", "full_magnetic"}
        `"isotropic"` returns the thermodynamically consistent relativistic-EOS
        pressure `E_B / (3 V) = B^2 / (24 pi)` matching flux-freezing `E_B ~ R^-1`.
        `"full_magnetic"` returns `E_B / V = B^2 / (8 pi)` (factor-of-3 higher).
    """
    eb = np.asarray(e_b_erg, dtype=np.float64)
    r = np.asarray(r_cm, dtype=np.float64)
    if np.any(~np.isfinite(eb)) or np.any(eb < 0.0):
        raise ValueError("e_b_erg must be finite and non-negative.")
    if np.any(~np.isfinite(r)) or np.any(r <= 0.0):
        raise ValueError("r_cm must be finite and positive.")
    vol = (4.0 * math.pi / 3.0) * np.power(r, 3.0)
    if closure == "isotropic":
        return eb / (3.0 * vol)
    if closure == "full_magnetic":
        return eb / vol
    raise ValueError(f"Unknown closure {closure!r}; expected 'isotropic' or 'full_magnetic'.")


def thin_shell_step(
    r_cm: float,
    v_cm_s: float,
    m_sw_g: float,
    p_in_dyn_cm2: float,
    rho_ext_g_cm3: float,
    v_ext_cm_s: float,
    p_ext_dyn_cm2: float,
    dt_s: float,
    *,
    mass_flux_mode: str = "relative",
) -> tuple[float, float, float, float, float]:
    """Advance a thin swept-up shell by one time step `dt_s` with momentum conservation.

    Solves:
        dR/dt = v
        dM/dt = 4 pi R^2 rho_ext * max(v - v_ext, 0)   [mass_flux_mode='relative']
        d(M v)/dt = 4 pi R^2 (P_in - P_ext) + v_ext * dM/dt

    Returns `(r_new_cm, v_new_cm_s, m_new_g, dm_sw_g, f_dp_dyn)`.
    """
    r_val = _positive_scalar("r_cm", r_cm)
    m_val = _positive_scalar("m_sw_g", m_sw_g)
    dt = _positive_scalar("dt_s", dt_s)
    v_val = float(v_cm_s)
    p_in = float(p_in_dyn_cm2)
    rho_ext = float(rho_ext_g_cm3)
    v_ext = float(v_ext_cm_s)
    p_ext = float(p_ext_dyn_cm2)
    if not all(math.isfinite(x) for x in (v_val, p_in, rho_ext, v_ext, p_ext)):
        raise ValueError("All thin_shell_step inputs must be finite.")
    if p_in < 0.0 or rho_ext < 0.0 or p_ext < 0.0:
        raise ValueError("Pressures and density must be non-negative.")

    r_new = r_val + v_val * dt
    if r_new <= 0.0:
        raise ValueError(
            f"Thin-shell radius collapsed below zero (r={r_val:.3e}, v={v_val:.3e}, dt={dt:.3e})."
        )

    if v_val > v_ext:
        if mass_flux_mode == "relative":
            # Exact midpoint-area relative mass flux crossing the moving shell
            r_mid = 0.5 * (r_val + r_new)
            dm_sw = 4.0 * math.pi * (r_mid * r_mid) * rho_ext * (v_val - v_ext) * dt
        elif mass_flux_mode == "stationary":
            # Stationary-medium spherical volume increment (for paper Step 4 audit)
            dm_sw = max((4.0 * math.pi / 3.0) * (r_new**3 - r_val**3) * rho_ext, 0.0)
        else:
            raise ValueError(
                f"Unknown mass_flux_mode {mass_flux_mode!r}; expected 'relative' or 'stationary'."
            )
    else:
        dm_sw = 0.0

    m_new = m_val + dm_sw
    r_mid = 0.5 * (r_val + r_new)
    f_dp = 4.0 * math.pi * (r_mid * r_mid) * (p_in - p_ext)
    v_new = (m_val * v_val + dm_sw * v_ext + f_dp * dt) / m_new
    return float(r_new), float(v_new), float(m_new), float(dm_sw), float(f_dp)


def thin_shell_acceleration(
    r_cm: float,
    v_cm_s: float,
    m_sw_g: float,
    p_in_dyn_cm2: float,
    rho_ext_g_cm3: float,
    v_ext_cm_s: float,
    p_ext_dyn_cm2: float,
    *,
    mass_flux_mode: str = "relative",
) -> float:
    """Instantaneous thin-shell acceleration `dv/dt = [F_dP + (v_ext - v) Mdot] / M`.

    Includes both the pressure-difference force and the ram-pressure mass-loading
    deceleration required for true second-order midpoint predictors.
    """
    r_val = _positive_scalar("r_cm", r_cm)
    m_val = _positive_scalar("m_sw_g", m_sw_g)
    v_val = float(v_cm_s)
    p_in = float(p_in_dyn_cm2)
    rho_ext = float(rho_ext_g_cm3)
    v_ext = float(v_ext_cm_s)
    p_ext = float(p_ext_dyn_cm2)
    if not all(math.isfinite(x) for x in (v_val, p_in, rho_ext, v_ext, p_ext)):
        raise ValueError("All thin_shell_acceleration inputs must be finite.")
    if p_in < 0.0 or rho_ext < 0.0 or p_ext < 0.0:
        raise ValueError("Pressures and density must be non-negative.")

    area = 4.0 * math.pi * (r_val * r_val)
    f_dp = area * (p_in - p_ext)
    if v_val > v_ext:
        if mass_flux_mode == "relative":
            mdot = area * rho_ext * (v_val - v_ext)
        elif mass_flux_mode == "stationary":
            mdot = area * rho_ext * max(v_val, 0.0)
        else:
            raise ValueError(
                f"Unknown mass_flux_mode {mass_flux_mode!r}; expected 'relative' or 'stationary'."
            )
    else:
        mdot = 0.0
    return float((f_dp + (v_ext - v_val) * mdot) / m_val)


def thin_shell_midpoint_step(
    r_cm: float,
    v_cm_s: float,
    m_sw_g: float,
    r_mid_cm: float,
    v_mid_cm_s: float,
    p_in_mid_dyn_cm2: float,
    rho_ext_mid_g_cm3: float,
    v_ext_mid_cm_s: float,
    p_ext_mid_dyn_cm2: float,
    dt_s: float,
    *,
    mass_flux_mode: str = "relative",
) -> tuple[float, float, float, float, float]:
    """Second-order conservative midpoint thin-shell step using predicted `(r_mid, v_mid)`.

    Updates `R_new = R + v_mid * dt` and evaluates pressure force and swept-up
    mass flux at the midpoint state `(r_mid, v_mid, p_in_mid, rho_ext_mid, v_ext_mid, p_ext_mid)`,
    preserving discrete momentum conservation `M_new v_new - M v = F_dp dt + dM v_ext`
    identically to machine precision while achieving `O(dt^2)` accuracy across sharp bounces.

    Returns `(r_new_cm, v_new_cm_s, m_new_g, dm_sw_g, f_dp_dyn)`.
    """
    r_val = _positive_scalar("r_cm", r_cm)
    r_mid = _positive_scalar("r_mid_cm", r_mid_cm)
    m_val = _positive_scalar("m_sw_g", m_sw_g)
    dt = _positive_scalar("dt_s", dt_s)
    v_val = float(v_cm_s)
    v_mid = float(v_mid_cm_s)
    p_in = float(p_in_mid_dyn_cm2)
    rho_ext = float(rho_ext_mid_g_cm3)
    v_ext = float(v_ext_mid_cm_s)
    p_ext = float(p_ext_mid_dyn_cm2)
    if not all(math.isfinite(x) for x in (v_val, v_mid, p_in, rho_ext, v_ext, p_ext)):
        raise ValueError("All thin_shell_midpoint_step inputs must be finite.")
    if p_in < 0.0 or rho_ext < 0.0 or p_ext < 0.0:
        raise ValueError("Pressures and density must be non-negative.")

    r_new = r_val + v_mid * dt
    if r_new <= 0.0:
        raise ValueError(
            f"Thin-shell midpoint radius collapsed below zero "
            f"(r={r_val:.3e}, v_mid={v_mid:.3e}, dt={dt:.3e})."
        )

    if v_mid > v_ext:
        if mass_flux_mode == "relative":
            dm_sw = 4.0 * math.pi * (r_mid * r_mid) * rho_ext * (v_mid - v_ext) * dt
        elif mass_flux_mode == "stationary":
            dm_sw = max((4.0 * math.pi / 3.0) * (r_new**3 - r_val**3) * rho_ext, 0.0)
        else:
            raise ValueError(
                f"Unknown mass_flux_mode {mass_flux_mode!r}; expected 'relative' or 'stationary'."
            )
    else:
        dm_sw = 0.0

    m_new = m_val + dm_sw
    f_dp = 4.0 * math.pi * (r_mid * r_mid) * (p_in - p_ext)
    v_new = (m_val * v_val + dm_sw * v_ext + f_dp * dt) / m_new
    return float(r_new), float(v_new), float(m_new), float(dm_sw), float(f_dp)


def rt_shell_density(
    m_sw_g: ArrayLike,
    r_cm: ArrayLike,
    shell_thickness_frac: float = 1.0 / 24.0,
) -> FloatArray:
    """Average mass density `rho_sw` (`g cm^-3`) of a spherical shell of thickness `f * R`."""
    frac = _positive_scalar("shell_thickness_frac", shell_thickness_frac)
    if frac >= 1.0:
        raise ValueError("shell_thickness_frac must be < 1.")
    m = np.asarray(m_sw_g, dtype=np.float64)
    r = np.asarray(r_cm, dtype=np.float64)
    if np.any(~np.isfinite(m)) or np.any(m <= 0.0):
        raise ValueError("m_sw_g must be finite and positive.")
    if np.any(~np.isfinite(r)) or np.any(r <= 0.0):
        raise ValueError("r_cm must be finite and positive.")
    vol_shell = (4.0 * math.pi / 3.0) * np.power(r, 3.0) * ((1.0 + frac) ** 3 - 1.0)
    return m / vol_shell


def rt_critical_wavenumber(
    a_cm_s2: ArrayLike,
    rho_heavy_g_cm3: ArrayLike,
    rho_light_g_cm3: ArrayLike,
    b_parallel_g: ArrayLike,
) -> FloatArray:
    """Critical magnetized Rayleigh-Taylor wavenumber `k_crit = 2 pi a (rho_h - rho_l) / B^2`.

    Returns `0.0` where acceleration `a <= 0` or `rho_heavy <= rho_light` (RT-stable).
    """
    a = np.asarray(a_cm_s2, dtype=np.float64)
    rh = np.asarray(rho_heavy_g_cm3, dtype=np.float64)
    rl = np.asarray(rho_light_g_cm3, dtype=np.float64)
    b = np.asarray(b_parallel_g, dtype=np.float64)
    if np.any(b <= 0.0):
        raise ValueError("b_parallel_g must be positive.")
    num = 2.0 * math.pi * np.maximum(a, 0.0) * np.maximum(rh - rl, 0.0)
    return num / (b * b)


def rt_growth_rate(
    k_cm_inv: ArrayLike,
    a_cm_s2: ArrayLike,
    rho_heavy_g_cm3: ArrayLike,
    rho_light_g_cm3: ArrayLike,
    b_parallel_g: ArrayLike,
) -> FloatArray:
    """Kruskal-Schwarzschild / magnetized Rayleigh-Taylor growth rate `omega_rt` (`s^-1`).

    Returns `0.0` for stabilized modes where `omega_rt^2 <= 0`.
    """
    k = np.asarray(k_cm_inv, dtype=np.float64)
    a = np.asarray(a_cm_s2, dtype=np.float64)
    rh = np.asarray(rho_heavy_g_cm3, dtype=np.float64)
    rl = np.asarray(rho_light_g_cm3, dtype=np.float64)
    b = np.asarray(b_parallel_g, dtype=np.float64)
    denom = rh + rl
    if np.any(denom <= 0.0) or np.any(k < 0.0):
        raise ValueError("Densities must be positive and wavenumber k non-negative.")
    omega2 = (a * k * (rh - rl) - (b * b * k * k) / (2.0 * math.pi)) / denom
    return np.sqrt(np.maximum(omega2, 0.0))


def rt_penetration_depth(
    time_s: ArrayLike,
    a_cm_s2: ArrayLike,
    *,
    atwood: float = 1.0,
    alpha_b: float = 0.061,
    reset_on_stable: bool = True,
) -> FloatArray:
    """Dimonte & Schneider (1996) Rayleigh-Taylor bubble penetration depth `h_rt(t)` (`cm`).

    Evaluates `h_rt(t) = alpha_b * A * [int sqrt(max(a, 0)) dt]^2`. When
    `reset_on_stable=True`, the cumulative integral resets to zero whenever `a <= 0`.
    """
    t = np.asarray(time_s, dtype=np.float64)
    a = np.asarray(a_cm_s2, dtype=np.float64)
    if t.ndim != 1 or t.size < 2 or a.shape != t.shape:
        raise ValueError("time_s and a_cm_s2 must be 1D arrays of matching length >= 2.")
    if np.any(~np.isfinite(t)) or np.any(~np.isfinite(a)) or np.any(np.diff(t) <= 0.0):
        raise ValueError("time_s must be finite and strictly increasing; a_cm_s2 must be finite.")
    if not (0.0 < atwood <= 1.0) or alpha_b <= 0.0:
        raise ValueError("atwood must lie in (0, 1] and alpha_b must be positive.")

    cum = np.zeros_like(t)
    for i in range(1, t.size):
        dt = float(t[i] - t[i - 1])
        a0, a1 = float(a[i - 1]), float(a[i])
        if a1 <= 0.0 and reset_on_stable:
            cum[i] = 0.0
        else:
            s0 = math.sqrt(max(a0, 0.0))
            s1 = math.sqrt(max(a1, 0.0))
            cum[i] = cum[i - 1] + 0.5 * (s0 + s1) * dt
    return float(alpha_b * atwood) * (cum * cum)
