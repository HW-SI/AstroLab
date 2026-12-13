"""Isotropic leptonic synchrotron and inverse-Compton radiative primitives.

All public functions follow strict Gaussian cgs units (`erg`, `cm`, `s`, `G`, `K`)
and treat electron energies `E = gamma * m_e * c^2` as total ultrarelativistic
electron energy. Photon number emission kernels return `dN_gamma / (dt dE_gamma)`
in `s^-1 erg^-1` per electron.
"""

from __future__ import annotations

from collections.abc import Sequence

import astropy.constants as const
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad
from scipy.special import exp1, kve

FloatArray = NDArray[np.float64]

# Fundamental physical constants in Gaussian cgs units (CODATA via Astropy).
C_CGS: float = float(const.c.cgs.value)
M_E_ERG: float = float((const.m_e * const.c**2).cgs.value)
E_CHARGE_ESU: float = float(const.e.esu.value)
H_PLANCK_ERG_S: float = float(const.h.cgs.value)
K_B_ERG_K: float = float(const.k_B.cgs.value)
SIGMA_T_CM2: float = float(const.sigma_T.cgs.value)
A_RAD_CGS: float = float((4.0 * const.sigma_sb / const.c).cgs.value)

# Exact energy and length/time conversion factors to Gaussian cgs.
EV_TO_ERG: float = 1.602176634e-12
KEV_TO_ERG: float = 1.602176634e-9
MEV_TO_ERG: float = 1.602176634e-6
GEV_TO_ERG: float = 1.602176634e-3
TEV_TO_ERG: float = 1.602176634
PC_TO_CM: float = float(const.pc.cgs.value)
YR_TO_S: float = 365.25 * 86400.0

_X_MAX_EXP: float = 700.0
_X_MAX_SYN: float = 650.0


def _positive_1d(values: ArrayLike, name: str) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must contain finite strictly positive values")
    return arr


def _positive_array(values: ArrayLike, name: str) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must contain finite strictly positive values")
    return arr


def _non_negative_1d(values: ArrayLike, name: str) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError(f"{name} must contain finite non-negative values")
    return arr


def _log_trapezoid_weights(grid: FloatArray) -> FloatArray:
    """Trapezoidal integration weights in `ln(grid)` for a strictly increasing 1D grid."""
    if grid.size < 2 or not np.all(np.diff(grid) > 0.0):
        raise ValueError("grid must be strictly increasing with at least 2 points")
    ln_g = np.log(grid)
    dln = np.diff(ln_g)
    w = np.zeros_like(grid)
    w[0] = 0.5 * dln[0]
    w[-1] = 0.5 * dln[-1]
    if grid.size > 2:
        w[1:-1] = 0.5 * (dln[:-1] + dln[1:])
    return w


def blackbody_photon_density(
    photon_energy_erg: ArrayLike,
    temperature_k: float,
    energy_density_erg_cm3: float | None = None,
) -> FloatArray:
    """Differential photon number density `n(eps) = dN/(dV d(eps))` in `cm^-3 erg^-1`.

    Parameters
    ----------
    photon_energy_erg : array_like
        Photon energies in erg (> 0).
    temperature_k : float
        Radiation temperature in Kelvin (> 0).
    energy_density_erg_cm3 : float or None, optional
        If None, returns the exact Planck blackbody density (`U = a_R T^4`).
        If provided (>= 0), returns a diluted greybody normalized to exact
        energy density `energy_density_erg_cm3` in `erg cm^-3`.
    """
    eps = _positive_array(photon_energy_erg, "photon_energy_erg")
    temp = float(temperature_k)
    if not np.isfinite(temp) or temp <= 0.0:
        raise ValueError("temperature_k must be finite and strictly positive")

    if energy_density_erg_cm3 is not None:
        u_target = float(energy_density_erg_cm3)
        if not np.isfinite(u_target) or u_target < 0.0:
            raise ValueError("energy_density_erg_cm3 must be finite and non-negative")
        if u_target == 0.0:
            return np.zeros_like(eps, dtype=np.float64)
        dilution = u_target / (A_RAD_CGS * temp**4)
    else:
        dilution = 1.0

    x = eps / (K_B_ERG_K * temp)
    prefactor = 8.0 * np.pi / ((H_PLANCK_ERG_S * C_CGS) ** 3)
    out = np.zeros_like(eps, dtype=np.float64)
    active = x < _X_MAX_EXP
    x_act = x[active]
    out[active] = dilution * prefactor * (eps[active] ** 2) / np.expm1(x_act)
    return out


def composite_thermal_field(
    photon_energy_erg: ArrayLike,
    components: Sequence[tuple[float, float | None]],
) -> FloatArray:
    """Sum multiple thermal/greybody photon fields `[(T_K, U_erg_cm3_or_None), ...]`."""
    eps = _positive_array(photon_energy_erg, "photon_energy_erg")
    if len(components) == 0:
        raise ValueError("components must contain at least one thermal component")
    total = np.zeros_like(eps, dtype=np.float64)
    for temperature_k, energy_density in components:
        total += blackbody_photon_density(eps, temperature_k, energy_density)
    return total


def synchrotron_loss_rate(electron_energy_erg: ArrayLike, b_gauss: float) -> FloatArray:
    """Isotropic pitch-angle synchrotron cooling rate `b_syn = -dE/dt` in `erg s^-1`.

    Uses total electron energy `E = gamma * m_e * c^2 >= m_e * c^2`.
    """
    energy = _positive_array(electron_energy_erg, "electron_energy_erg")
    if np.any(energy < M_E_ERG):
        raise ValueError("electron_energy_erg must be >= electron rest energy m_e c^2")
    b_val = float(b_gauss)
    if not np.isfinite(b_val) or b_val < 0.0:
        raise ValueError("b_gauss must be finite and non-negative")

    gamma = energy / M_E_ERG
    beta2 = np.maximum(1.0 - 1.0 / (gamma * gamma), 0.0)
    u_b = (b_val * b_val) / (8.0 * np.pi)
    return (4.0 / 3.0) * SIGMA_T_CM2 * C_CGS * u_b * (gamma * gamma) * beta2


def synchrotron_isotropic_g(x: ArrayLike) -> FloatArray:
    """Exact pitch-angle-averaged synchrotron spectral function `G_iso(x)`.

    Evaluates the Crusius & Schlickeiser (1986) / Aharonian, Kelner & Prosekin (2010)
    exact closed-form expression:
        G_iso(x) = (1/2) int_0^pi sin^2(psi) F(x / sin(psi)) dpsi
                 = (x^2 / 2) [K_{4/3}(x/2) K_{1/3}(x/2)
                              - (3/5)(x/2)(K_{4/3}^2(x/2) - K_{1/3}^2(x/2))]
    using exponentially scaled modified Bessel functions `scipy.special.kve` for
    overflow/underflow stability from x -> 0 to x = 650.
    """
    arr = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("x must contain finite values")

    out = np.zeros_like(arr, dtype=np.float64)
    mask = (arr > 0.0) & (arr <= _X_MAX_SYN)
    if not np.any(mask):
        return out

    xm = arr[mask]
    half = 0.5 * xm
    e43 = kve(4.0 / 3.0, half)
    e13 = kve(1.0 / 3.0, half)
    # Factored difference (e43 - e13)*(e43 + e13) reduces cancellation at large x.
    bracket = e43 * e13 - 0.6 * half * (e43 - e13) * (e43 + e13)
    val = 0.5 * (xm * xm) * np.exp(-xm) * bracket
    out[mask] = np.maximum(val, 0.0)
    return out


def synchrotron_kernel_isotropic(
    photon_energy_erg: ArrayLike,
    electron_energy_erg: ArrayLike,
    b_gauss: float,
) -> FloatArray:
    """Isotropic synchrotron photon emission rate `R_syn(k, E)` in `s^-1 erg^-1` per electron.

    Returns array of shape `(N_k, N_E)` such that
        dPhi_syn / dk = (1 / (4 pi d^2)) int N(E) R_syn(k, E) dE
    and int_0^inf k R_syn(k, E) dk = b_syn(E, B) in the ultrarelativistic limit.
    """
    k_arr = _positive_1d(photon_energy_erg, "photon_energy_erg")
    e_arr = _positive_1d(electron_energy_erg, "electron_energy_erg")
    if np.any(e_arr < M_E_ERG):
        raise ValueError("electron_energy_erg must be >= m_e c^2")
    b_val = float(b_gauss)
    if not np.isfinite(b_val) or b_val < 0.0:
        raise ValueError("b_gauss must be finite and non-negative")
    if b_val == 0.0:
        return np.zeros((k_arr.size, e_arr.size), dtype=np.float64)

    gamma = e_arr / M_E_ERG
    # Characteristic photon energy k_{c,max} = h * nu_{c,max} = 3 e h B gamma^2 / (4 pi m_e c).
    k_c_max = (3.0 * E_CHARGE_ESU * H_PLANCK_ERG_S * b_val / (4.0 * np.pi * (M_E_ERG / C_CGS))) * (
        gamma * gamma
    )
    x = k_arr[:, None] / k_c_max[None, :]
    g_val = synchrotron_isotropic_g(x)
    prefactor = (np.sqrt(3.0) * (E_CHARGE_ESU**3) * b_val) / (M_E_ERG * H_PLANCK_ERG_S)
    return (prefactor / k_arr[:, None]) * g_val


def ic_photon_kernel(
    photon_energy_erg: ArrayLike,
    electron_energy_erg: ArrayLike,
    seed_energy_erg: ArrayLike,
    seed_density_cgs: ArrayLike,
    electron_chunk_size: int = 64,
) -> FloatArray:
    """Blumenthal & Gould (1970) Klein-Nishina IC photon kernel `R_IC(k, E)`.

    Computes `R_IC(k, E) = int H(k, eps, E) d(eps)` in `s^-1 erg^-1` per electron
    for an arbitrary isotropic differential seed photon density `n(eps)` in
    `cm^-3 erg^-1` on a strictly increasing grid `seed_energy_erg`.

    Returns array of shape `(N_k, N_E)`.
    """
    k_arr = _positive_1d(photon_energy_erg, "photon_energy_erg")
    e_arr = _positive_1d(electron_energy_erg, "electron_energy_erg")
    eps_arr = _positive_1d(seed_energy_erg, "seed_energy_erg")
    n_eps = _non_negative_1d(seed_density_cgs, "seed_density_cgs")
    if eps_arr.size != n_eps.size:
        raise ValueError("seed_energy_erg and seed_density_cgs must have the same length")
    if np.any(e_arr <= M_E_ERG):
        raise ValueError("electron_energy_erg must be strictly greater than m_e c^2")
    if electron_chunk_size < 1:
        raise ValueError("electron_chunk_size must be >= 1")

    # Integral over d(eps) of [n(eps)/eps] * G = integral over d(ln eps) of n(eps) * G.
    w_ln_eps = _log_trapezoid_weights(eps_arr)
    seed_weights = w_ln_eps * n_eps

    gamma_all = e_arr / M_E_ERG
    prefactor_all = 0.75 * SIGMA_T_CM2 * C_CGS / (gamma_all * gamma_all)
    out = np.zeros((k_arr.size, e_arr.size), dtype=np.float64)

    for start in range(0, e_arr.size, electron_chunk_size):
        stop = min(start + electron_chunk_size, e_arr.size)
        e_sub = e_arr[start:stop]
        g_sub = gamma_all[start:stop]
        q_min = 1.0 / (4.0 * g_sub * g_sub)  # (C,)
        # xi[c, m] = 4 * gamma_c * eps_m / (m_e c^2)
        xi = (4.0 / M_E_ERG) * g_sub[:, None] * eps_arr[None, :]  # (C, M)

        # Broadcast to (N_k, C, M) inside chunk to keep memory bounded.
        denom_e = e_sub[None, :] - k_arr[:, None]  # (N_k, C)
        valid_ke = denom_e > 0.0
        safe_denom = np.where(valid_ke, denom_e, 1.0)
        ratio_ke = np.where(valid_ke, k_arr[:, None] / safe_denom, np.inf)  # (N_k, C)

        q = ratio_ke[:, :, None] / xi[None, :, :]  # (N_k, C, M)
        valid = valid_ke[:, :, None] & (q >= q_min[None, :, None]) & (q <= 1.0)

        q_safe = np.where(valid, q, 1.0)
        xi_q = xi[None, :, :] * q_safe
        g_kn = (
            2.0 * q_safe * np.log(q_safe)
            + (1.0 + 2.0 * q_safe) * (1.0 - q_safe)
            + 0.5 * (xi_q * xi_q) * (1.0 - q_safe) / (1.0 + xi_q)
        )
        g_kn = np.where(valid, g_kn, 0.0)

        integral = np.tensordot(g_kn, seed_weights, axes=([2], [0]))  # (N_k, C)
        out[:, start:stop] = prefactor_all[None, start:stop] * integral

    return out


def ic_loss_rate(
    electron_energy_erg: ArrayLike,
    seed_energy_erg: ArrayLike,
    seed_density_cgs: ArrayLike,
    n_q: int = 64,
) -> FloatArray:
    """Exact Klein-Nishina net electron energy loss rate `b_IC(E)` in `erg s^-1`.

    Evaluates `b_IC(E) = iint (k - eps) H(k, eps, E) dk d(eps)` using a change
    of variables `k = xi q E / (1 + xi q)` with `q = q_min + (1 - q_min) u^2`
    and Gauss-Legendre quadrature on `u in [0, 1]`, smoothly resolving the
    `q ln q` behavior near `q -> 0` from the Thomson limit to deep KN.
    """
    e_arr = _positive_1d(electron_energy_erg, "electron_energy_erg")
    eps_arr = _positive_1d(seed_energy_erg, "seed_energy_erg")
    n_eps = _non_negative_1d(seed_density_cgs, "seed_density_cgs")
    if eps_arr.size != n_eps.size:
        raise ValueError("seed_energy_erg and seed_density_cgs must have the same length")
    if np.any(e_arr <= M_E_ERG):
        raise ValueError("electron_energy_erg must be strictly greater than m_e c^2")
    if n_q < 8:
        raise ValueError("n_q must be >= 8")

    w_ln_eps = _log_trapezoid_weights(eps_arr)
    seed_weights = w_ln_eps * n_eps  # (M,)

    # Gauss-Legendre nodes/weights mapped from [-1, 1] to u in [0, 1].
    nodes_gl, weights_gl = np.polynomial.legendre.leggauss(n_q)
    u = 0.5 * (nodes_gl + 1.0)
    wu = 0.5 * weights_gl
    u2 = u * u
    du_factor = 2.0 * u * wu  # dq = (1 - q_min) * 2 u du

    gamma = e_arr / M_E_ERG
    q_min = 1.0 / (4.0 * gamma * gamma)  # (N_E,)
    prefactor = 0.75 * SIGMA_T_CM2 * C_CGS / (gamma * gamma)

    out = np.zeros_like(e_arr, dtype=np.float64)
    for i in range(e_arr.size):
        e_i = e_arr[i]
        qm = q_min[i]
        span = 1.0 - qm
        q = qm + span * u2  # (n_q,)
        wq = span * du_factor  # (n_q,)

        xi = (4.0 * gamma[i] / M_E_ERG) * eps_arr  # (M,)
        xi_q = xi[:, None] * q[None, :]  # (M, n_q)
        one_p = 1.0 + xi_q
        k_val = (xi_q * e_i) / one_p
        dk_dq = (xi[:, None] * e_i) / (one_p * one_p)
        g_kn = (
            2.0 * q[None, :] * np.log(q[None, :])
            + (1.0 + 2.0 * q[None, :]) * (1.0 - q[None, :])
            + 0.5 * (xi_q * xi_q) * (1.0 - q[None, :]) / one_p
        )
        integrand_q = (k_val - eps_arr[:, None]) * dk_dq * g_kn
        per_seed = integrand_q @ wq  # (M,)
        out[i] = prefactor[i] * float(np.dot(seed_weights, per_seed))

    return out


def cutoff_power_law_injection(
    energy_erg: ArrayLike,
    index: float,
    e_cut_erg: float,
    total_power_erg_s: float,
    e_min_erg: float,
) -> FloatArray:
    """Normalized exponential-cutoff power-law injection rate `q(E)` in `s^-1 erg^-1`.

    `q(E) = K E^(-index) exp(-E / e_cut_erg)` for `E >= e_min_erg` (0 below),
    with `K` chosen so that `int_{e_min_erg}^inf E q(E) dE = total_power_erg_s`.
    """
    e_arr = _positive_array(energy_erg, "energy_erg")
    idx = float(index)
    ec = float(e_cut_erg)
    power = float(total_power_erg_s)
    emin = float(e_min_erg)
    if not (np.isfinite(idx) and np.isfinite(ec) and np.isfinite(power) and np.isfinite(emin)):
        raise ValueError("injection parameters must be finite")
    if ec <= 0.0 or emin <= 0.0:
        raise ValueError("e_cut_erg and e_min_erg must be strictly positive")
    if power < 0.0:
        raise ValueError("total_power_erg_s must be non-negative")
    if power == 0.0:
        return np.zeros_like(e_arr, dtype=np.float64)

    x_min = emin / ec
    if abs(idx - 2.0) < 1e-12:
        # int_{E_min}^inf E^-1 exp(-E/E_c) dE = E_1(E_min / E_c)
        norm_integral = float(exp1(x_min))
    else:
        # Change variable y = ln(E / E_c) => int_{ln(x_min)}^inf exp((2-idx)*y - exp(y)) dy
        # Factor E_c^(2 - idx) explicitly for numerical conditioning.
        def _integrand(y: float) -> float:
            ey = np.exp(y)
            if ey > _X_MAX_EXP:
                return 0.0
            return float(np.exp((2.0 - idx) * y - ey))

        y_min = float(np.log(x_min))
        y_max = float(np.log(_X_MAX_EXP))
        val, _ = quad(_integrand, y_min, y_max, epsabs=0.0, epsrel=1e-11, limit=200)
        norm_integral = (ec ** (2.0 - idx)) * val

    if not np.isfinite(norm_integral) or norm_integral <= 0.0:
        raise ValueError("injection normalization integral failed to converge")

    k_norm = power / norm_integral
    out = np.zeros_like(e_arr, dtype=np.float64)
    mask = e_arr >= emin
    e_m = e_arr[mask]
    ratio = e_m / ec
    active = ratio < _X_MAX_EXP
    val_m = np.zeros_like(e_m)
    val_m[active] = k_norm * (e_m[active] ** (-idx)) * np.exp(-ratio[active])
    out[mask] = val_m
    return out


def _power_law_segment_integral(e0: float, e1: float, q0: float, q1: float) -> float:
    """Exact integral `int_{e0}^{e1} q(E) dE` for piecewise power-law `q(E)` on `[e0, e1]`.

    Falls back to trapezoidal integration in `E` if either endpoint is zero.
    """
    if e1 <= e0 or (q0 == 0.0 and q1 == 0.0):
        return 0.0
    if q0 > 0.0 and q1 > 0.0:
        dln_e = float(np.log(e1 / e0))
        slope = float(np.log(q1 / q0)) / dln_e
        alpha = slope + 1.0
        if abs(alpha * dln_e) < 1e-7:
            return q0 * e0 * dln_e * (1.0 + 0.5 * alpha * dln_e)
        return q0 * e0 * float(np.expm1(alpha * dln_e)) / alpha
    return 0.5 * (q0 + q1) * (e1 - e0)


def finite_age_one_zone_spectrum(
    energy_erg: ArrayLike,
    q_erg_s: ArrayLike,
    loss_rate_erg_s: ArrayLike,
    age_s: float,
) -> FloatArray:
    """Exact characteristic solution for finite-age continuous cooling in one zone.

    Solves `dN/dt + d(-b N)/dE = q(E) 1_{(0, age_s)}(t)` with `N(E, 0) = 0`:
        N(E, T) = (1 / b(E)) int_E^{E_u(E, T)} q(E') dE',
    where `int_E^{E_u} dE' / b(E') = T` (capped at `energy_erg[-1]`).

    Uses exact piecewise power-law cooling-time inversion on the log-energy grid
    and exact piecewise power-law quadrature of `q(E)` on positive segments
    (trapezoidal fallback on segments touching zero).
    """
    e_arr = _positive_1d(energy_erg, "energy_erg")
    q_arr = _non_negative_1d(q_erg_s, "q_erg_s")
    b_arr = _positive_1d(loss_rate_erg_s, "loss_rate_erg_s")
    t_age = float(age_s)
    if e_arr.size < 2 or not np.all(np.diff(e_arr) > 0.0):
        raise ValueError("energy_erg must be strictly increasing with at least 2 points")
    if q_arr.size != e_arr.size or b_arr.size != e_arr.size:
        raise ValueError("energy_erg, q_erg_s, and loss_rate_erg_s must share the same length")
    if not np.isfinite(t_age) or t_age < 0.0:
        raise ValueError("age_s must be finite and non-negative")
    if t_age == 0.0:
        return np.zeros_like(e_arr, dtype=np.float64)

    n = e_arr.size
    ln_e = np.log(e_arr)
    dln_e = np.diff(ln_e)

    # Piecewise power-law cooling time across each interval [E_i, E_{i+1}]:
    # b(E) = b_i * (E / E_i)^p_i.
    p_b = np.log(b_arr[1:] / b_arr[:-1]) / dln_e
    dtau = np.empty(n - 1, dtype=np.float64)
    near_one = np.abs(p_b - 1.0) < 1e-7
    dtau[near_one] = (e_arr[:-1][near_one] / b_arr[:-1][near_one]) * dln_e[near_one]
    om_p = 1.0 - p_b[~near_one]
    ratio_e = e_arr[1:][~near_one] / e_arr[:-1][~near_one]
    dtau[~near_one] = (e_arr[:-1][~near_one] / b_arr[:-1][~near_one]) * (ratio_e**om_p - 1.0) / om_p

    # tau[i] = cooling time from top edge E[-1] down to E[i] (strictly decreasing in i).
    tau = np.zeros(n, dtype=np.float64)
    tau[:-1] = np.cumsum(dtau[::-1])[::-1]

    # Exact piecewise power-law cumulative injection integral from E[i] up to E[-1].
    dq_seg = np.array(
        [
            _power_law_segment_integral(
                float(e_arr[k]), float(e_arr[k + 1]), float(q_arr[k]), float(q_arr[k + 1])
            )
            for k in range(n - 1)
        ],
        dtype=np.float64,
    )
    q_cum_from_top = np.zeros(n, dtype=np.float64)
    q_cum_from_top[:-1] = np.cumsum(dq_seg[::-1])[::-1]

    # For each E_i, find E_u where tau(E_u) = max(tau[i] - age_s, 0).
    tau_u = np.maximum(tau - t_age, 0.0)
    tau_asc = tau[::-1]
    idx_asc = np.searchsorted(tau_asc, tau_u, side="right") - 1
    idx_asc = np.clip(idx_asc, 0, n - 2)
    j_arr = (n - 2) - idx_asc

    integral_e_to_eu = np.zeros(n, dtype=np.float64)
    at_top = tau_u <= 0.0
    for i in range(n):
        if at_top[i]:
            integral_e_to_eu[i] = float(q_cum_from_top[i])
            continue
        j = int(j_arr[i])
        rem_from_j = t_age if j == i else max(tau[j] - tau_u[i], 0.0)
        pj = float(p_b[j])
        scale = float(b_arr[j] / e_arr[j])
        if abs(pj - 1.0) < 1e-7:
            ln_eu = float(ln_e[j]) + rem_from_j * scale
        else:
            omp = 1.0 - pj
            delta = omp * rem_from_j * scale
            ln_eu = (
                float(ln_e[j])
                + (float(np.log1p(delta)) if delta > -1.0 + 1e-300 else np.log(1e-300)) / omp
            )
        ln_eu = float(np.clip(ln_eu, float(ln_e[j]), float(ln_e[j + 1])))
        eu = float(np.exp(ln_eu))

        # Exact sub-cell piecewise power-law (or linear fallback) integral.
        qj, qj1 = float(q_arr[j]), float(q_arr[j + 1])
        if qj > 0.0 and qj1 > 0.0:
            frac = (ln_eu - float(ln_e[j])) / float(dln_e[j])
            qu = float(np.exp(np.log(qj) + frac * (np.log(qj1) - np.log(qj))))
        else:
            frac_e = (eu - float(e_arr[j])) / (float(e_arr[j + 1]) - float(e_arr[j]))
            qu = qj + frac_e * (qj1 - qj)

        if j == i:
            # Direct integration on [E[i], eu] avoids catastrophic cancellation as age_s -> 0.
            integral_e_to_eu[i] = _power_law_segment_integral(float(e_arr[i]), eu, qj, qu)
        else:
            sub_int = _power_law_segment_integral(eu, float(e_arr[j + 1]), qu, qj1)
            q_u_from_top = float(q_cum_from_top[j + 1]) + sub_int
            integral_e_to_eu[i] = max(float(q_cum_from_top[i]) - q_u_from_top, 0.0)

    return integral_e_to_eu / b_arr
