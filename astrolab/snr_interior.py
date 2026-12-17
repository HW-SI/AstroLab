"""Non-radiative supernova remnant interior profiles and dual-shock kinematics.

Provides:
- Exact self-similar Sedov-Taylor interior profiles `(rho/rho0, v/v_s, P/(rho0 v_s^2))`
  for arbitrary adiabatic index `gamma_ad > 1` solved via high-order DOP853 integration
  with exact central asymptotics.
- Core-envelope homologous supernova ejecta density, velocity, and enclosed mass
  profiles for outer power-law slope `n > 5`.
- Truelove & McKee (1999) non-radiative forward/reverse shock kinematics and
  Blondin et al. (1998) radiative cooling onset time.

All quantities use Gaussian CGS units (`cm`, `s`, `g`, `erg`, `dyn cm^-2`).
"""

from __future__ import annotations

import functools
import math

import astropy.constants as const
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import integrate

FloatArray = NDArray[np.float64]

M_P_G: float = float(const.m_p.cgs.value)
YR_TO_S: float = 365.25 * 86400.0


def _positive_scalar(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and positive; got {value!r}.")
    return val


@functools.lru_cache(maxsize=8)
def _solve_sedov_ode_table(
    gamma_ad: float = 5.0 / 3.0,
    xi_min: float = 1.0e-4,
    n_grid: int = 2400,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, float]:
    """Solve the exact 3D spherical Sedov-Taylor similarity ODEs from xi=1 inward."""
    g = float(gamma_ad)
    if not math.isfinite(g) or g <= 1.0:
        raise ValueError(f"gamma_ad must be finite and > 1; got {gamma_ad!r}.")

    def _rhs(xi_v: float, y: FloatArray) -> FloatArray:
        u_v, g_v, p_v = float(y[0]), float(y[1]), float(y[2])
        diff = u_v - xi_v
        a_mat = np.array(
            [
                [g_v, diff, 0.0],
                [diff, 0.0, 1.0 / g_v],
                [0.0, -g * diff / g_v, diff / p_v],
            ],
            dtype=np.float64,
        )
        b_vec = np.array([-2.0 * g_v * u_v / xi_v, 1.5 * u_v, 3.0], dtype=np.float64)
        return np.linalg.solve(a_mat, b_vec)

    y_shock = np.array([2.0 / (g + 1.0), (g + 1.0) / (g - 1.0), 2.0 / (g + 1.0)], dtype=np.float64)
    sol = integrate.solve_ivp(
        _rhs,
        (1.0, xi_min),
        y_shock,
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
        dense_output=True,
    )
    if not sol.success:
        raise RuntimeError(f"Sedov-Taylor similarity ODE failed: {sol.message}")

    # Combine geometric inner grid and linear outer grid for accurate interpolation & integration
    xi_lo = np.geomspace(xi_min, 0.2, n_grid // 2, endpoint=False)
    xi_hi = np.linspace(0.2, 1.0, n_grid - n_grid // 2)
    xi_grid = np.concatenate([xi_lo, xi_hi])
    u_arr, g_arr, p_arr = sol.sol(xi_grid)

    # Energy constant xi0^5 from E / (rho0 R^3 Rdot^2) = 4 pi int (0.5 G U^2 + P/(g-1)) xi^2 dxi
    integrand = (0.5 * g_arr * u_arr * u_arr + p_arr / (g - 1.0)) * (xi_grid * xi_grid)
    e_int = float(4.0 * math.pi * np.trapezoid(integrand, xi_grid))
    # Analytic central cap contribution from [0, xi_min] (P ~ const, G ~ xi^(3/(g-1)) -> 0)
    e_int += (4.0 * math.pi / 3.0) * (float(p_arr[0]) / (g - 1.0)) * (xi_min**3)
    xi0_5 = 6.25 / e_int
    return xi_grid, g_arr, u_arr, p_arr, xi0_5


def sedov_taylor_energy_constant(gamma_ad: float = 5.0 / 3.0) -> float:
    """Return the exact dimensionless Sedov-Taylor energy constant `xi0^5` (`~2.026` for `5/3`)."""
    _, _, _, _, xi0_5 = _solve_sedov_ode_table(float(gamma_ad))
    return float(xi0_5)


def sedov_taylor_profile(
    xi: ArrayLike,
    gamma_ad: float = 5.0 / 3.0,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Evaluate exact 3D Sedov-Taylor interior profiles at dimensionless radius `xi = r / R_s`.

    Parameters
    ----------
    xi : array_like
        Dimensionless radius `r / R_snr` in `[0, 1]`.
    gamma_ad : float, optional
        Monatomic/polytropic adiabatic index (`> 1`, default `5/3`).

    Returns
    -------
    rho_over_rho0 : ndarray
        Dimensionless density `rho(r) / rho_ISM`.
    v_over_vs : ndarray
        Dimensionless radial fluid velocity `v(r) / v_snr`.
    p_over_rho0_vs2 : ndarray
        Dimensionless thermal pressure `P(r) / (rho_ISM * v_snr^2)`.
    """
    xi_arr = np.asarray(xi, dtype=np.float64)
    if np.any(~np.isfinite(xi_arr)) or np.any(xi_arr < 0.0) or np.any(xi_arr > 1.0):
        raise ValueError("xi must be finite and within [0, 1].")

    g = float(gamma_ad)
    xi_tab, g_tab, u_tab, p_tab, _ = _solve_sedov_ode_table(g)
    xi_min = float(xi_tab[0])

    flat = xi_arr.ravel()
    rho_out = np.interp(flat, xi_tab, g_tab)
    u_out = np.interp(flat, xi_tab, u_tab)
    p_out = np.interp(flat, xi_tab, p_tab)

    # Exact central asymptotics for xi < xi_min: rho ~ xi^(3/(g-1)), U ~ xi/g, P -> P(0)
    inner = flat < xi_min
    if np.any(inner):
        ratio = flat[inner] / xi_min
        rho_out[inner] = float(g_tab[0]) * np.power(ratio, 3.0 / (g - 1.0))
        u_out[inner] = flat[inner] / g
        p_out[inner] = float(p_tab[0])

    return (
        rho_out.reshape(xi_arr.shape),
        u_out.reshape(xi_arr.shape),
        p_out.reshape(xi_arr.shape),
    )


def ejecta_transition_velocity(
    e_sn_erg: float,
    m_ej_g: float,
    outer_index: float = 9.0,
) -> float:
    """Core-envelope transition velocity `v_t` (`cm s^-1`) for homologous ejecta (`n > 5`).

    For uniform inner core (`v <= v_t`) and power-law envelope `rho ~ v^(-n)` (`v > v_t`),
    exact mass and kinetic-energy conservation gives:
    `v_t = sqrt(10 (n - 5) E_sn / [3 (n - 3) M_ej])`.
    """
    e_sn = _positive_scalar("e_sn_erg", e_sn_erg)
    m_ej = _positive_scalar("m_ej_g", m_ej_g)
    n = float(outer_index)
    if not math.isfinite(n) or n <= 5.0:
        raise ValueError(f"outer_index must be finite and > 5; got {outer_index!r}.")
    return math.sqrt((10.0 * (n - 5.0) * e_sn) / (3.0 * (n - 3.0) * m_ej))


def ejecta_core_envelope_density(
    r_cm: ArrayLike,
    t_s: float,
    e_sn_erg: float,
    m_ej_g: float,
    outer_index: float = 9.0,
) -> FloatArray:
    """Homologous core-envelope ejecta density `rho_ej(r, t)` in `g cm^-3`."""
    t_val = _positive_scalar("t_s", t_s)
    e_sn = _positive_scalar("e_sn_erg", e_sn_erg)
    m_ej = _positive_scalar("m_ej_g", m_ej_g)
    n = float(outer_index)
    v_t = ejecta_transition_velocity(e_sn, m_ej, outer_index=n)

    r_arr = np.asarray(r_cm, dtype=np.float64)
    if np.any(~np.isfinite(r_arr)) or np.any(r_arr < 0.0):
        raise ValueError("r_cm must be finite and non-negative.")

    r_t = v_t * t_val
    rho_core = (5.0 * (n - 5.0) / (2.0 * math.pi * n)) * e_sn * (v_t ** (-5.0)) * (t_val ** (-3.0))
    ratio = np.maximum(r_arr / r_t, 1.0)
    return np.where(r_arr <= r_t, rho_core, rho_core * np.power(ratio, -n))


def ejecta_core_envelope_enclosed_mass(
    r_cm: ArrayLike,
    t_s: float,
    e_sn_erg: float,
    m_ej_g: float,
    outer_index: float = 9.0,
) -> FloatArray:
    """Exact enclosed ejecta mass `M_enc(r, t)` (`g`) inside radius `r` for homologous ejecta."""
    t_val = _positive_scalar("t_s", t_s)
    e_sn = _positive_scalar("e_sn_erg", e_sn_erg)
    m_ej = _positive_scalar("m_ej_g", m_ej_g)
    n = float(outer_index)
    v_t = ejecta_transition_velocity(e_sn, m_ej, outer_index=n)

    r_arr = np.asarray(r_cm, dtype=np.float64)
    if np.any(~np.isfinite(r_arr)) or np.any(r_arr < 0.0):
        raise ValueError("r_cm must be finite and non-negative.")

    x = r_arr / (v_t * t_val)
    m_in = ((n - 3.0) / n) * m_ej * np.power(x, 3.0)
    m_out = m_ej * (1.0 - (3.0 / n) * np.power(np.maximum(x, 1.0), 3.0 - n))
    return np.where(x <= 1.0, m_in, m_out)


def tm99_scales(
    e_sn_erg: float,
    m_ej_g: float,
    rho_ism_g_cm3: float,
) -> tuple[float, float]:
    """Truelove & McKee (1999) characteristic length `R_ch` (`cm`) and time `t_ch` (`s`)."""
    e_sn = _positive_scalar("e_sn_erg", e_sn_erg)
    m_ej = _positive_scalar("m_ej_g", m_ej_g)
    rho = _positive_scalar("rho_ism_g_cm3", rho_ism_g_cm3)
    r_ch = (m_ej / rho) ** (1.0 / 3.0)
    t_ch = (e_sn ** (-0.5)) * (m_ej ** (5.0 / 6.0)) * (rho ** (-1.0 / 3.0))
    return float(r_ch), float(t_ch)


def blondin_radiative_time(
    e_sn_erg: float,
    rho_ism_g_cm3: float,
) -> float:
    """Blondin et al. (1998) radiative shell-formation onset time `t_rad` in seconds."""
    e_sn = _positive_scalar("e_sn_erg", e_sn_erg)
    rho = _positive_scalar("rho_ism_g_cm3", rho_ism_g_cm3)
    n_eff = rho / M_P_G
    t_yr = 2.9e4 * ((e_sn / 1.0e51) ** (4.0 / 17.0)) * (n_eff ** (-9.0 / 17.0))
    return float(t_yr * YR_TO_S)


def tm99_shock_state(
    t_s: float,
    e_sn_erg: float,
    m_ej_g: float,
    rho_ism_g_cm3: float,
    *,
    c_ed: float = 1.12,
    t_st_star: float = 0.52,
    t_core_star: float = 0.25,
    rs_ratio_ed: float = 1.19,
    xi0_5: float = 2.026,
) -> tuple[float, float, float, float]:
    """Truelove & McKee (1999) non-radiative `n = 9` forward and reverse shock kinematics.

    Returns `(r_snr_cm, v_snr_cm_s, r_rs_cm, v_rs_rel_cm_s)` at age `t_s`, where
    `r_rs_cm` is clamped at `0.0` once the reverse shock reaches the SNR center.
    """
    t_val = _positive_scalar("t_s", t_s)
    e_sn = _positive_scalar("e_sn_erg", e_sn_erg)
    m_ej = _positive_scalar("m_ej_g", m_ej_g)
    rho = _positive_scalar("rho_ism_g_cm3", rho_ism_g_cm3)

    r_ch, t_ch = tm99_scales(e_sn, m_ej, rho)
    v_ch = r_ch / t_ch
    t_star = t_val / t_ch

    # Forward shock: ejecta-dominated -> Sedov-Taylor transition at t_ST = t_st_star * t_ch
    r_st = c_ed * r_ch * (t_st_star ** (2.0 / 3.0))
    t_st = t_st_star * t_ch
    if t_val <= t_st:
        r_snr = c_ed * r_ch * (t_star ** (2.0 / 3.0))
        v_snr = (2.0 / 3.0) * c_ed * v_ch * (t_star ** (-1.0 / 3.0))
    else:
        st_coeff = math.sqrt(xi0_5 * e_sn / rho)
        r_pow = (r_st**2.5) + st_coeff * (t_val - t_st)
        r_snr = r_pow**0.4
        v_snr = 0.4 * st_coeff * (r_pow ** (-0.6))

    # Reverse shock: outer envelope -> uniform core transition at t_core = t_core_star * t_ch
    t_core = t_core_star * t_ch
    if t_val <= t_core:
        r_rs = r_snr / rs_ratio_ed
        v_rs_rel = v_snr / (2.0 * rs_ratio_ed)
    else:
        bracket = 1.49 - 0.16 * (t_star - t_core_star) - 0.46 * math.log(t_val / t_core)
        if bracket > 0.0:
            r_rs = bracket * v_ch * t_val
            v_rs_rel = (0.50 + 0.16 * (t_star - t_core_star)) * v_ch
        else:
            r_rs = 0.0
            v_rs_rel = 0.0

    return float(r_snr), float(v_snr), float(r_rs), float(v_rs_rel)


def snr_ambient_state(
    r_cm: float,
    t_s: float,
    e_sn_erg: float,
    m_ej_g: float,
    rho_ism_g_cm3: float,
    *,
    gamma_ad: float = 5.0 / 3.0,
    outer_index: float = 9.0,
    shocked_override: bool | None = None,
) -> dict[str, float | bool]:
    """Return local SNR medium `(rho, v, P)` at radius `r_cm` and age `t_s`.

    - Outside the forward shock (`r > R_snr`), returns cold unshocked ambient ISM
      (`rho = rho_ism`, `v = 0`, `P = 0`, `shocked = False`).
    - Inside the reverse shock (`r < R_rs` and not `shocked_override`), returns cold
      homologous core-envelope ejecta (`P = 0`, `v = r / t`).
    - In the shocked interior (`R_rs <= r <= R_snr`, or `shocked_override=True` for
      `r <= R_snr`), returns the numerical DOP853 self-similar Sedov-Taylor interior
      scaled to instantaneous `(R_snr, v_snr, rho_ism)`. Strictly applies once the
      reverse shock enters the uniform core (`t >= t_core`); pre-core Chevalier (1982)
      envelope structure is outside this approximation.
    """
    r_val = float(r_cm)
    if not math.isfinite(r_val) or r_val <= 0.0:
        raise ValueError(f"r_cm must be finite and positive; got {r_cm!r}.")
    t_val = _positive_scalar("t_s", t_s)
    r_snr, v_snr, r_rs, v_rs_rel = tm99_shock_state(t_val, e_sn_erg, m_ej_g, rho_ism_g_cm3)

    if r_val > r_snr:
        return {
            "rho_g_cm3": float(rho_ism_g_cm3),
            "v_cm_s": 0.0,
            "p_dyn_cm2": 0.0,
            "shocked": False,
            "r_snr_cm": r_snr,
            "v_snr_cm_s": v_snr,
            "r_rs_cm": r_rs,
            "v_rs_rel_cm_s": v_rs_rel,
        }

    is_shocked = bool(r_val >= r_rs) if shocked_override is None else bool(shocked_override)
    if not is_shocked:
        rho_loc = float(
            ejecta_core_envelope_density(r_val, t_val, e_sn_erg, m_ej_g, outer_index=outer_index)
        )
        v_loc = r_val / t_val
        p_loc = 0.0
    else:
        xi = min(max(r_val / r_snr, 0.0), 1.0)
        g_dim, u_dim, p_dim = sedov_taylor_profile(xi, gamma_ad=gamma_ad)
        rho_loc = float(g_dim) * rho_ism_g_cm3
        v_loc = float(u_dim) * v_snr
        p_loc = float(p_dim) * rho_ism_g_cm3 * (v_snr * v_snr)

    return {
        "rho_g_cm3": rho_loc,
        "v_cm_s": v_loc,
        "p_dyn_cm2": p_loc,
        "shocked": is_shocked,
        "r_snr_cm": r_snr,
        "v_snr_cm_s": v_snr,
        "r_rs_cm": r_rs,
        "v_rs_rel_cm_s": v_rs_rel,
    }
