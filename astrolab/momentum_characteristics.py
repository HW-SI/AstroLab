"""Exact characteristic momentum maps for adiabatic and quadratic radiative cooling.

Solves the ultra-relativistic Lagrangian momentum evolution equation

`dp / ds = p * (d ln L / ds) - b(s, t) * p^2`

in exact closed form for arbitrary time-dependent adiabatic expansion factor
`L(s, t) = (rho_down(s) / rho_down(t))^(1/3)` and quadratic synchrotron /
Thomson inverse-Compton cooling coefficient `b(s, t)`. Provides exact
forward/inverse maps, phase-space Jacobians `dp_init / dp_final`, `O(N_t)`
separable suffix cooling integrals for three physical downstream magnetic-field
histories, and number-conserving cumulative spectrum accumulation.

All dimensional quantities use Gaussian cgs units (`cm`, `s`, `g`, `erg`, `G`,
`g cm s^-1`).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import astropy.constants as const
import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

C_CGS: float = float(const.c.cgs.value)
M_E_G: float = float(const.m_e.cgs.value)
SIGMA_T_CM2: float = float(const.sigma_T.cgs.value)


def _positive_array(name: str, value: ArrayLike) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must contain finite strictly positive values.")
    return arr


def _nonneg_array(name: str, value: ArrayLike) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError(f"{name} must contain finite non-negative values.")
    return arr


def adiabatic_expansion_factor(
    rho_down_t: ArrayLike,
    rho_down_end: ArrayLike,
) -> FloatArray:
    """Adiabatic momentum-scaling factor `L(T, t) = (rho_down(T) / rho_down(t))^(1/3)`.

    For an adiabatically expanding fluid parcel (`P ~ rho^gamma`), a
    relativistic particle's momentum scales as `p(T) = L(T, t) * p(t)` in the
    absence of radiative losses.

    Args:
        rho_down_t: Downstream gas density (or pressure^(1/gamma) proxy) at injection `t`.
        rho_down_end: Downstream gas density (or same proxy) at final release time `T`.

    Returns:
        Dimensionless adiabatic factor `L(T, t) > 0`.
    """
    r_t = _positive_array("rho_down_t", rho_down_t)
    r_e = _positive_array("rho_down_end", rho_down_end)
    return np.cbrt(r_e / r_t)


def synchrotron_ic_loss_coeff(
    b_down_g: ArrayLike,
    u_ph_erg_cm3: ArrayLike = 0.0,
    *,
    particle_mass_g: float = M_E_G,
) -> FloatArray:
    """Quadratic momentum-loss coefficient `b` in `dp/dt = -b * p^2`.

    Evaluates the ultra-relativistic isotropic Thomson limit

    `b = (4 sigma_T / (3 m^2 c^2)) * (B^2 / (8 pi) + U_ph)`

    in `s^-1 (g cm s^-1)^-1`.

    Args:
        b_down_g: Magnetic field strength `B` in `G`.
        u_ph_erg_cm3: Isotropic target photon energy density `U_ph` in `erg cm^-3`.
        particle_mass_g: Particle mass `m` in `g` (default electron mass).

    Returns:
        Cooling coefficient `b` in `s^-1 (g cm s^-1)^-1`.
    """
    b_arr = _nonneg_array("b_down_g", b_down_g)
    u_arr = _nonneg_array("u_ph_erg_cm3", u_ph_erg_cm3)
    mass = float(particle_mass_g)
    if not math.isfinite(mass) or mass <= 0.0:
        raise ValueError(f"particle_mass_g must be finite and positive; got {particle_mass_g!r}.")

    pref = (4.0 * SIGMA_T_CM2) / (3.0 * mass * mass * C_CGS * C_CGS)
    return pref * (b_arr * b_arr / (8.0 * math.pi) + u_arr)


def linear_quadratic_loss_map(
    p_init: ArrayLike,
    l_factor: ArrayLike,
    j_integral: ArrayLike,
) -> FloatArray:
    """Exact forward characteristic map `p_final = L * p_init / (1 + J * p_init)`.

    Solves `dp/ds = p (d ln L / ds) - b(s, t) p^2` between injection time `t`
    and release time `T`, where `L = L(T, t)` and `J = int_t^T b(s, t) L(s, t) ds`.

    Args:
        p_init: Initial momentum(s) `p'` at injection time `t`.
        l_factor: Positive adiabatic scaling factor `L(T, t)`.
        j_integral: Non-negative cumulative radiative integral `J(t -> T)`.

    Returns:
        Final momentum(s) `p` at release time `T`.
    """
    p0 = _positive_array("p_init", p_init)
    l_val = _positive_array("l_factor", l_factor)
    j_val = _nonneg_array("j_integral", j_integral)
    return (l_val * p0) / (1.0 + j_val * p0)


def inverse_momentum_jacobian(
    p_final: ArrayLike,
    l_factor: ArrayLike,
    j_integral: ArrayLike,
) -> tuple[FloatArray, FloatArray, NDArray[np.bool_]]:
    """Exact inverse characteristic map `p_init(p_final)` and Jacobian `dp_init / dp_final`.

    Inverts `p = L p' / (1 + J p')` to obtain

    `p' = p / (L - J p)`, `dp' / dp = L / (L - J p)^2`

    for all final momenta strictly below the cooling cutoff `p_cut = L / J`
    (`L - J p > 0`).

    Args:
        p_final: Final observed/released momentum(s) `p`.
        l_factor: Positive adiabatic scaling factor `L(T, t)`.
        j_integral: Non-negative cumulative radiative integral `J(t -> T)`.

    Returns:
        Tuple `(p_init, jacobian, valid)` where `valid` is the boolean mask
        `L - J * p_final > 0`; invalid entries carry `p_init = np.nan` and
        `jacobian = 0.0`.
    """
    pf = _positive_array("p_final", p_final)
    l_val = _positive_array("l_factor", l_factor)
    j_val = _nonneg_array("j_integral", j_integral)

    denom = l_val - j_val * pf
    valid = denom > 0.0
    safe_denom = np.where(valid, denom, 1.0)
    p_init = np.where(valid, pf / safe_denom, np.nan)
    jac = np.where(valid, l_val / (safe_denom * safe_denom), 0.0)
    return p_init, jac, valid


def _suffix_trapezoid(time_s: FloatArray, y: FloatArray) -> FloatArray:
    """Compute suffix integrals `int_{t_i}^{t_end} y(s) ds` for every grid node `t_i`."""
    dt = np.diff(time_s)
    seg = 0.5 * (y[:-1] + y[1:]) * dt
    out = np.zeros_like(time_s, dtype=np.float64)
    out[:-1] = np.cumsum(seg[::-1])[::-1]
    return out


def separable_cooling_integral(
    time_s: ArrayLike,
    l_from_ref: ArrayLike,
    b_syn_time: ArrayLike,
    *,
    b_ic_time: ArrayLike = 0.0,
    field_history: str = "current",
) -> FloatArray:
    """Compute `J(t -> T) = int_t^T b(s, t) L(s, t) ds` in `O(N_t)` via suffix quadrature.

    Because `L(s, t) = L_ref(s) / L_ref(t)` for any positive reference scaling
    `L_ref(s) ~ rho_down(s)^(1/3)`, three standard downstream magnetic-field
    histories factorize exactly:

    - `"current"`: parcel experiences current post-shock field `B_d(s, t) = B_2(s)`,
      giving `J_syn(t) = L_ref(t)^(-1) int_t^T b_syn(s) L_ref(s) ds`.
    - `"flux_freezing"`: isotropic adiabatic flux freezing `B_d(s, t) = B_2(t) L(s, t)^2`,
      giving `b_syn(s, t) = b_syn(t) [L_ref(s) / L_ref(t)]^4` and
      `J_syn(t) = b_syn(t) L_ref(t)^(-5) int_t^T L_ref(s)^5 ds`.
    - `"frozen_injection"`: parcel retains its injection field `B_d(s, t) = B_2(t)`,
      giving `J_syn(t) = b_syn(t) L_ref(t)^(-1) int_t^T L_ref(s) ds`.

    The inverse-Compton contribution `b_ic_time(s)` is always integrated against
    `L(s, t) = L_ref(s) / L_ref(t)` and added cleanly.

    Args:
        time_s: Strictly increasing 1D array of shock ages `t` in `s`.
        l_from_ref: Positive adiabatic proxy `L_ref(t)` (e.g. `rho_down(t)^(1/3)`).
        b_syn_time: Synchrotron loss coefficient `b_syn(t)` at the shock in `s^-1 (g cm/s)^-1`.
        b_ic_time: Scalar or 1D array of IC loss coefficient `b_ic(t)` in `s^-1 (g cm/s)^-1`.
        field_history: One of `"current"`, `"flux_freezing"`, or `"frozen_injection"`.

    Returns:
        Array `J(t -> T)` of shape `(N_t,)` with `J[-1] == 0.0`.
    """
    t_arr = np.asarray(time_s, dtype=np.float64)
    if t_arr.ndim != 1 or t_arr.size < 2 or not np.all(np.isfinite(t_arr)):
        raise ValueError("time_s must be a 1D finite array with >= 2 points.")
    if np.any(np.diff(t_arr) <= 0.0):
        raise ValueError("time_s must be strictly increasing.")

    l_ref = _positive_array("l_from_ref", l_from_ref)
    b_syn = _nonneg_array("b_syn_time", b_syn_time)
    if l_ref.shape != t_arr.shape or b_syn.shape != t_arr.shape:
        raise ValueError("l_from_ref and b_syn_time must match time_s shape.")

    b_ic_arr = np.broadcast_to(_nonneg_array("b_ic_time", b_ic_time), t_arr.shape).astype(
        np.float64
    )

    # Normalize l_ref by its maximum to prevent extreme powers (L_ref^5) from overflowing.
    l_norm = l_ref / float(np.max(l_ref))

    if field_history == "current":
        j_syn = _suffix_trapezoid(t_arr, b_syn * l_norm) / l_norm
    elif field_history == "flux_freezing":
        j_syn = b_syn * _suffix_trapezoid(t_arr, np.power(l_norm, 5.0)) / np.power(l_norm, 5.0)
    elif field_history == "frozen_injection":
        j_syn = b_syn * _suffix_trapezoid(t_arr, l_norm) / l_norm
    else:
        raise ValueError(
            "field_history must be 'current', 'flux_freezing', or 'frozen_injection'; "
            f"got {field_history!r}."
        )

    j_ic = _suffix_trapezoid(t_arr, b_ic_arr * l_norm) / l_norm
    return j_syn + j_ic


def accumulate_cooled_spectrum(
    time_s: ArrayLike,
    weight_cm3_s: ArrayLike,
    p_grid_cgs: ArrayLike,
    l_to_end: ArrayLike,
    j_to_end: ArrayLike,
    eval_f_fn: Callable[[int, FloatArray], FloatArray],
    *,
    p_min_init_cgs: ArrayLike | None = None,
) -> FloatArray:
    """Accumulate the exact number-conserving downstream spectrum `N_loss(p)`.

    Evaluates

    `N_loss(p) = int_{t_0}^{T} W(t) * (p'(p, t) / p)^2 * f(p'(p, t), t) * (dp'/dp) dt`

    by trapezoidal integration in `t` over all valid characteristic pre-images
    `p' = p / (L(T, t) - J(t -> T) p)`.

    Args:
        time_s: Strictly increasing 1D time grid of length `N_t` in `s`.
        weight_cm3_s: Differential downstream volume advection rate
            `W(t) = 4 pi R_sh(t)^2 v_sh(t) / r` in `cm^3 s^-1` of length `N_t`.
        p_grid_cgs: Positive final momentum grid `p` in `g cm s^-1` of length `N_p`.
        l_to_end: Adiabatic scaling factor `L(T, t)` of length `N_t`.
        j_to_end: Cumulative radiative integral `J(t -> T)` of length `N_t`.
        eval_f_fn: Callable `(time_index, p_init_array) -> f(p_init, t_i)` returning
            phase-space density at time step `time_index`.
        p_min_init_cgs: Optional minimum valid injection momentum `p_min(t)` at each
            time step (entries with `p' < p_min(t)` contribute `0.0`).

    Returns:
        Cumulative phase-space spectrum `N_loss(p)` of shape `(N_p,)` such that
        `dN/dp = 4 pi p^2 N_loss(p)`.
    """
    t_arr = np.asarray(time_s, dtype=np.float64)
    if (
        t_arr.ndim != 1
        or t_arr.size < 2
        or not np.all(np.isfinite(t_arr))
        or np.any(np.diff(t_arr) <= 0.0)
    ):
        raise ValueError("time_s must be a strictly increasing 1D finite array with >= 2 points.")
    w_arr = _nonneg_array("weight_cm3_s", weight_cm3_s)
    p_arr = _positive_array("p_grid_cgs", p_grid_cgs)
    l_arr = _positive_array("l_to_end", l_to_end)
    j_arr = _nonneg_array("j_to_end", j_to_end)
    if not (w_arr.shape == t_arr.shape == l_arr.shape == j_arr.shape):
        raise ValueError("weight_cm3_s, l_to_end, and j_to_end must match time_s shape.")
    if p_arr.ndim != 1:
        raise ValueError("p_grid_cgs must be 1D.")

    p_min_arr: FloatArray | None = None
    if p_min_init_cgs is not None:
        p_min_arr = np.broadcast_to(
            _nonneg_array("p_min_init_cgs", p_min_init_cgs), t_arr.shape
        ).astype(np.float64)

    # Trapezoidal time weights
    dt = np.diff(t_arr)
    tw = np.zeros_like(t_arr)
    tw[0] = 0.5 * dt[0]
    tw[-1] = 0.5 * dt[-1]
    if t_arr.size > 2:
        tw[1:-1] = 0.5 * (dt[:-1] + dt[1:])

    n_loss = np.zeros_like(p_arr, dtype=np.float64)
    for idx in range(t_arr.size):
        wt = float(tw[idx] * w_arr[idx])
        if wt <= 0.0:
            continue
        p_init, jac, valid = inverse_momentum_jacobian(p_arr, float(l_arr[idx]), float(j_arr[idx]))
        if p_min_arr is not None:
            valid = valid & (p_init >= float(p_min_arr[idx]))
        if not np.any(valid):
            continue
        p_in_v = p_init[valid]
        f_vals = np.asarray(eval_f_fn(idx, p_in_v), dtype=np.float64)
        if f_vals.shape != p_in_v.shape:
            raise ValueError(f"eval_f_fn must return shape {p_in_v.shape}; got {f_vals.shape}.")
        if not np.all(np.isfinite(f_vals)) or np.any(f_vals < 0.0):
            raise ValueError("eval_f_fn returned negative or non-finite values.")
        ratio_sq = np.square(p_in_v / p_arr[valid])
        n_loss[valid] += wt * ratio_sq * f_vals * jac[valid]

    return n_loss
