"""General-relativistic oblate Schwarzschild pulse profiles and thin-disc occultation.

Implements relativistic ray bending, time delays, oblate stellar geometry
(AlGendy & Morsink 2014), Doppler/aberration/redshift surface transfer
(Poutanen & Beloborodov 2006; Bogdanov et al. 2019), and thin equatorial
accretion-disc geometric occultation (Beloborodov 2002; Ibragimov & Poutanen 2009;
Mao et al. 2026) cleanly from published equations under Apache-2.0.

Unit conventions:
- Lengths in `km`, times in `s`, angles in `rad`, frequencies in `Hz`,
  stellar mass in `Msun`, fluxes in arbitrary comoving-intensity units (`I'_0 = 1`).
"""

from __future__ import annotations

import astropy.constants as const
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.special import roots_legendre

FloatArray = NDArray[np.float64]

C_KM_S: float = float(const.c.to("km/s").value)
GM_SUN_KM3_S2: float = float(const.GM_sun.to("km3/s2").value)

# Fixed 48-point Gauss-Legendre rule on [0, 1] for singularity-free geodesic integrals.
_GL_X, _GL_W = roots_legendre(48)
_GL_S: FloatArray = 0.5 * (_GL_X + 1.0)
_GL_WS: FloatArray = 0.5 * _GL_W
_GL_S2: FloatArray = _GL_S * _GL_S
_GL_T: FloatArray = 1.0 - _GL_S2


def _pos_scalar(value: float, name: str) -> float:
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive")
    return val


def schwarzschild_radius_km(mass_msun: float) -> float:
    """Schwarzschild radius `r_s = 2 G M / c^2` in km."""
    m = _pos_scalar(mass_msun, "mass_msun")
    return 2.0 * m * GM_SUN_KM3_S2 / (C_KM_S * C_KM_S)


def corotation_radius_km(mass_msun: float, spin_hz: float) -> float:
    """Newtonian corotation radius `R_co = (G M / (4 pi^2 f^2))^(1/3)` in km."""
    m = _pos_scalar(mass_msun, "mass_msun")
    f = _pos_scalar(spin_hz, "spin_hz")
    return float(((m * GM_SUN_KM3_S2) / (4.0 * np.pi * np.pi * f * f)) ** (1.0 / 3.0))


def oblate_surface(
    mass_msun: float,
    r_eq_km: float,
    spin_hz: float,
    theta_rad: ArrayLike,
    oblate: bool = True,
) -> dict[str, FloatArray]:
    """Oblate Schwarzschild surface radius, slope, area weight, and rotational velocity.

    Uses the AlGendy & Morsink (2014) empirical oblateness relation
    `R(theta) = R_eq (1 + o_2 cos^2 theta)` with `o_2 = Omega_bar^2 (-0.788 + 1.030 x)`.
    Setting `oblate=False` yields a spherical star while keeping the specified spin speed.
    """
    m = _pos_scalar(mass_msun, "mass_msun")
    r_eq = _pos_scalar(r_eq_km, "r_eq_km")
    f = float(spin_hz)
    if not np.isfinite(f) or f < 0.0:
        raise ValueError("spin_hz must be finite and non-negative")

    theta = np.asarray(theta_rad, dtype=np.float64)
    if theta.size == 0 or not np.all(np.isfinite(theta)):
        raise ValueError("theta_rad must be finite and non-empty")
    if np.any(theta < 0.0) or np.any(theta > np.pi):
        raise ValueError("theta_rad must lie in [0, pi]")

    gm = m * GM_SUN_KM3_S2
    r_s = 2.0 * gm / (C_KM_S * C_KM_S)
    omega = 2.0 * np.pi * f
    x = gm / (C_KM_S * C_KM_S * r_eq)
    omega_bar_sq = (omega * omega * (r_eq**3)) / gm
    o2 = omega_bar_sq * (-0.788 + 1.030 * x) if oblate else 0.0

    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    r_km = r_eq * (1.0 + o2 * cos_t * cos_t)
    if np.any(r_km <= 1.5 * r_s):
        raise ValueError("stellar surface lies inside or on the photon sphere (R <= 1.5 r_s)")

    dr_dtheta = -2.0 * r_eq * o2 * cos_t * sin_t
    a_r = 1.0 - r_s / r_km
    sqrt_a = np.sqrt(a_r)
    q = dr_dtheta / (r_km * sqrt_a)
    sqrt_1pq2 = np.sqrt(1.0 + q * q)

    beta = (omega * r_km * sin_t) / (C_KM_S * sqrt_a)
    if np.any(beta >= 1.0):
        raise ValueError("surface velocity exceeds c (beta >= 1)")
    gamma = 1.0 / np.sqrt(1.0 - beta * beta)
    # Static proper area density per (dtheta dphi): R^2 sin(theta) sqrt(1 + q^2).
    area_factor_km2 = (r_km * r_km) * sin_t * sqrt_1pq2

    return {
        "r_km": r_km,
        "dr_dtheta_km": dr_dtheta,
        "r_s_km": np.full_like(r_km, r_s),
        "u": r_s / r_km,
        "a_r": a_r,
        "sqrt_a": sqrt_a,
        "q": q,
        "sqrt_1pq2": sqrt_1pq2,
        "beta": beta,
        "gamma": gamma,
        "area_factor_km2": area_factor_km2,
    }


def _outward_geodesic_integrals(
    u: float, sin_a: FloatArray, cos_a: FloatArray, r_emit_km: float, r_ref_km: float
) -> tuple[FloatArray, FloatArray]:
    """Singularity-free 48-pt Gauss-Legendre evaluation of outward bending Psi and delay dt.

    Substitutes `t = R / r = 1 - s^2`, cancelling the `1/sqrt(1 - t)` limb singularity
    analytically all the way to `alpha = pi / 2` and the `1/t^2` infinity factor in `dt`.
    """
    sin2 = sin_a * sin_a
    cos2 = cos_a * cos_a
    # Polynomial P(t) = 1 + t - u t^2 / (1 - u) on t = 1 - s^2.
    one_m_u = 1.0 - u
    p_t = 1.0 + _GL_T - (u / one_m_u) * (_GL_T * _GL_T)  # (N_gl,)

    # Broadcast shapes: (N_alpha, N_gl).
    q_val = cos2[:, None] + (sin2[:, None] * _GL_S2[None, :]) * p_t[None, :]
    sqrt_q = np.sqrt(q_val)

    # Psi(R; b) = (sin_a / sqrt(1 - u)) * int_0^1 [2 s / sqrt(Q)] ds.
    # For alpha == pi/2 (cos_a == 0), s cancels identically with sqrt(s^2) in sqrt_q!
    denom_psi = np.where(
        (cos2[:, None] == 0.0) & (sin2[:, None] > 0.0),
        sin_a[:, None] * np.sqrt(p_t[None, :]),
        sqrt_q / np.maximum(_GL_S[None, :], 1e-300),
    )
    psi = (2.0 * sin_a / np.sqrt(one_m_u)) * np.sum(_GL_WS[None, :] / denom_psi, axis=1)

    # Outward time delay relative to a radial photon from R, plus radial offset from r_ref_km.
    dt_bend = (
        (r_emit_km / C_KM_S)
        * (sin2 / one_m_u)
        * np.sum((2.0 * _GL_S[None, :] * _GL_WS[None, :]) / (sqrt_q * (1.0 + sqrt_q)), axis=1)
    )
    r_s = u * r_emit_km
    if r_s > 0.0:
        dt_radial = (
            (r_ref_km - r_emit_km) + r_s * np.log((r_ref_km - r_s) / (r_emit_km - r_s))
        ) / C_KM_S
    else:
        dt_radial = (r_ref_km - r_emit_km) / C_KM_S
    return psi, dt_bend + dt_radial


def outward_deflection_from_b(r_s_km: float, r_km: ArrayLike, b_km: ArrayLike) -> FloatArray:
    """Exact Schwarzschild outward deflection `Psi(r; b)` for `0 <= b <= r / sqrt(1 - r_s/r)`."""
    r_s = float(r_s_km)
    if not np.isfinite(r_s) or r_s < 0.0:
        raise ValueError("r_s_km must be finite and non-negative")
    r_arr = np.asarray(r_km, dtype=np.float64)
    b_arr = np.asarray(b_km, dtype=np.float64)
    r_arr, b_arr = np.broadcast_arrays(r_arr, b_arr)
    shape = r_arr.shape
    r_flat = r_arr.ravel()
    b_flat = b_arr.ravel()

    u = r_s / r_flat
    one_m_u = 1.0 - u
    sin_a = b_flat * np.sqrt(one_m_u) / r_flat
    if np.any(sin_a < 0.0) or np.any(sin_a > 1.0 + 1e-12):
        raise ValueError("impact parameter exceeds local escape maximum r / sqrt(1 - r_s/r)")
    sin_a = np.clip(sin_a, 0.0, 1.0)
    cos_a = np.sqrt(np.maximum(1.0 - sin_a * sin_a, 0.0))

    sin2 = sin_a * sin_a
    cos2 = cos_a * cos_a
    p_t = 1.0 + _GL_T[None, :] - (u[:, None] / one_m_u[:, None]) * (_GL_T[None, :] ** 2)
    q_val = cos2[:, None] + (sin2[:, None] * _GL_S2[None, :]) * p_t
    sqrt_q = np.sqrt(q_val)
    denom = np.where(
        (cos2[:, None] == 0.0) & (sin2[:, None] > 0.0),
        sin_a[:, None] * np.sqrt(p_t),
        sqrt_q / np.maximum(_GL_S[None, :], 1e-300),
    )
    psi = (2.0 * sin_a / np.sqrt(one_m_u)) * np.sum(_GL_WS[None, :] / denom, axis=1)
    return psi.reshape(shape)


def schwarzschild_ray_exact(
    r_s_km: float,
    r_emit_km: float,
    psi_e_rad: float,
    r_ref_km: float | None = None,
) -> dict[str, float | bool]:
    """Invert exact Schwarzschild outward geodesic `Psi(R; b) = psi_e` via Brent root finding."""
    r_s = float(r_s_km)
    if not np.isfinite(r_s) or r_s < 0.0:
        raise ValueError("r_s_km must be finite and non-negative")
    r_em = _pos_scalar(r_emit_km, "r_emit_km")
    if r_s > 0.0 and r_em <= 1.5 * r_s:
        raise ValueError("r_emit_km must exceed the photon sphere 1.5 * r_s")
    r_ref = r_em if r_ref_km is None else _pos_scalar(r_ref_km, "r_ref_km")
    psi_target = float(psi_e_rad)
    if not np.isfinite(psi_target) or psi_target < 0.0:
        raise ValueError("psi_e_rad must be finite and non-negative")

    u = r_s / r_em
    one_m_u = 1.0 - u
    if psi_target == 0.0:
        dt0 = (
            ((r_ref - r_em) + r_s * np.log((r_ref - r_s) / (r_em - r_s))) / C_KM_S
            if r_s > 0.0
            else (r_ref - r_em) / C_KM_S
        )
        return {
            "visible": True,
            "alpha_rad": 0.0,
            "b_km": 0.0,
            "jacobian": one_m_u,
            "delay_s": float(dt0),
            "psi_max_rad": float(
                _outward_geodesic_integrals(u, np.array([1.0]), np.array([0.0]), r_em, r_ref)[0][0]
            ),
        }

    psi_max = float(
        _outward_geodesic_integrals(u, np.array([1.0]), np.array([0.0]), r_em, r_ref)[0][0]
    )
    if psi_target > psi_max:
        return {
            "visible": False,
            "alpha_rad": np.nan,
            "b_km": np.nan,
            "jacobian": 0.0,
            "delay_s": np.nan,
            "psi_max_rad": psi_max,
        }

    if r_s == 0.0:
        alpha = psi_target
    elif abs(psi_target - psi_max) < 1e-14:
        alpha = 0.5 * np.pi
    else:

        def _f(al: float) -> float:
            p, _ = _outward_geodesic_integrals(
                u, np.array([np.sin(al)]), np.array([np.cos(al)]), r_em, r_ref
            )
            return float(p[0]) - psi_target

        alpha = float(brentq(_f, 0.0, 0.5 * np.pi, xtol=1e-14, rtol=1e-14))

    sin_a = np.sin(alpha)
    cos_a = np.cos(alpha)
    b_km = r_em * sin_a / np.sqrt(one_m_u)
    _, dt_arr = _outward_geodesic_integrals(u, np.array([sin_a]), np.array([cos_a]), r_em, r_ref)

    # Exact Jacobian J = |d cos(alpha) / d cos(psi)| via central diff in alpha away from poles.
    if r_s == 0.0:
        jac = 1.0
    else:
        da = 1e-6
        a_lo = max(0.0, alpha - da)
        a_hi = min(0.5 * np.pi, alpha + da)
        p_pair, _ = _outward_geodesic_integrals(
            u,
            np.array([np.sin(a_lo), np.sin(a_hi)]),
            np.array([np.cos(a_lo), np.cos(a_hi)]),
            r_em,
            r_ref,
        )
        dcos_a = np.cos(a_lo) - np.cos(a_hi)
        dcos_p = np.cos(p_pair[0]) - np.cos(p_pair[1])
        jac = float(abs(dcos_a / dcos_p)) if abs(dcos_p) > 0.0 else one_m_u

    return {
        "visible": True,
        "alpha_rad": alpha,
        "b_km": float(b_km),
        "jacobian": jac,
        "delay_s": float(dt_arr[0]),
        "psi_max_rad": psi_max,
    }


class SchwarzschildRayTable:
    """Monotone PCHIP lookup table for Schwarzschild outward rays at fixed `(r_s, R)`."""

    def __init__(
        self, r_s_km: float, r_emit_km: float, r_ref_km: float | None = None, n_alpha: int = 256
    ) -> None:
        self.r_s_km = float(r_s_km)
        self.r_emit_km = _pos_scalar(r_emit_km, "r_emit_km")
        self.r_ref_km = self.r_emit_km if r_ref_km is None else _pos_scalar(r_ref_km, "r_ref_km")
        if self.r_s_km > 0.0 and self.r_emit_km <= 1.5 * self.r_s_km:
            raise ValueError("r_emit_km must exceed the photon sphere 1.5 * r_s")
        self.u = self.r_s_km / self.r_emit_km
        self.a_r = 1.0 - self.u
        self.sqrt_a = float(np.sqrt(self.a_r))

        # Cosine-clustered alpha grid gives extra resolution near the limb (alpha -> pi/2)
        # where d(psi)/d(cos alpha) steepens.
        xi = np.linspace(0.0, 1.0, int(n_alpha))
        cos_a = 1.0 - xi * xi
        cos_a[-1] = 0.0
        sin_a = np.sqrt(np.maximum(1.0 - cos_a * cos_a, 0.0))
        alpha = np.arccos(np.clip(cos_a, 0.0, 1.0))

        psi, delay = _outward_geodesic_integrals(
            self.u, sin_a, cos_a, self.r_emit_km, self.r_ref_km
        )
        self.psi_max = float(psi[-1])
        self._cos_a_of_cos_psi = PchipInterpolator(
            np.cos(psi)[::-1], cos_a[::-1], extrapolate=False
        )
        self._dcos_a_dcos_psi = self._cos_a_of_cos_psi.derivative()
        self._delay_of_psi = PchipInterpolator(psi, delay, extrapolate=False)
        self._alpha_of_psi = PchipInterpolator(psi, alpha, extrapolate=False)

    def evaluate(self, psi_e_rad: ArrayLike) -> dict[str, FloatArray]:
        """Interpolate `(visible, alpha_rad, b_km, jacobian, delay_s)` for arbitrary `psi_e_rad`."""
        psi = np.asarray(psi_e_rad, dtype=np.float64)
        vis = (psi >= 0.0) & (psi <= self.psi_max)
        psi_safe = np.where(vis, psi, 0.0)
        cos_psi = np.cos(psi_safe)

        cos_a = np.where(vis, np.clip(self._cos_a_of_cos_psi(cos_psi), 0.0, 1.0), 0.0)
        sin_a = np.where(vis, np.sqrt(np.maximum(1.0 - cos_a * cos_a, 0.0)), 0.0)
        alpha = np.where(vis, self._alpha_of_psi(psi_safe), np.nan)
        jac = np.where(vis, np.maximum(self._dcos_a_dcos_psi(cos_psi), 0.0), 0.0)
        # Keep delay continuous at psi_max so arrival phase Phi_arr = Phi_em + f*dt stays monotone.
        delay = self._delay_of_psi(np.clip(psi, 0.0, self.psi_max))
        b_km = np.where(vis, self.r_emit_km * sin_a / self.sqrt_a, 0.0)

        return {
            "visible": vis,
            "alpha_rad": alpha,
            "cos_alpha": cos_a,
            "sin_alpha": sin_a,
            "b_km": b_km,
            "jacobian": jac,
            "delay_s": delay,
        }


def exact_geodesic_crossing_radius(r_s_km: float, b_km: float, psi_d_rad: float) -> float:
    """Invert exact outgoing Schwarzschild geodesic `Psi(r_d; b) = psi_d` for `r_d`."""
    r_s = float(r_s_km)
    b = _pos_scalar(b_km, "b_km")
    psi_d = _pos_scalar(psi_d_rad, "psi_d_rad")
    if r_s == 0.0:
        return b / float(np.sin(psi_d))

    # Minimum possible radius for this impact parameter is the periastron (or photon sphere).
    r_lo = max(1.5 * r_s * (1.0 + 1e-9), b * 0.5)
    # Find r_peri where r / sqrt(1 - r_s/r) = b if b > b_crit = 3 sqrt(3) r_s / 2.
    b_crit = 1.5 * np.sqrt(3.0) * r_s
    if b > b_crit:
        r_lo = float(
            brentq(
                lambda r: r / np.sqrt(1.0 - r_s / r) - b,
                1.5 * r_s * (1.0 + 1e-12),
                b * 1.5,
                xtol=1e-13,
            )
        )
        r_lo *= 1.0 + 1e-12
    else:
        r_lo = 1.5 * r_s * (1.0 + 1e-9)

    # Solve in inverse radius w = 1 / r in (0, 1 / r_lo] where Psi(1/w; b) is strictly increasing!
    w_hi = 1.0 / r_lo
    psi_hi = float(outward_deflection_from_b(r_s, r_lo, b))
    if psi_d > psi_hi:
        return r_lo
    w_sol = float(
        brentq(
            lambda w: float(outward_deflection_from_b(r_s, 1.0 / w, b)) - psi_d,
            1e-9 / max(b, 1.0),
            w_hi,
            xtol=1e-14,
            rtol=1e-14,
        )
    )
    return 1.0 / w_sol


def equatorial_crossing(
    theta_rad: ArrayLike,
    phi_rad: ArrayLike,
    inc_rad: float,
    b_km: ArrayLike,
    r_s_km: float,
    psi_e_rad: ArrayLike,
    r_in_km: float | ArrayLike,
    method: str = "beloborodov",
) -> dict[str, FloatArray]:
    """Test thin equatorial accretion-disc occultation for direct outgoing rays (Eqs. 2, 4-8).

    For an observer in the northern hemisphere (`0 <= inc_rad < pi/2`), an outgoing
    direct ray crosses the equatorial plane `z = 0` between emitter and observer iff
    `cos(theta) < 0`. Returns `has_crossing`, `psi_d_rad`, `r_d_km` (analytic Eq. 2),
    and boolean `transmitted` (`True` if unblocked).

    `method="beloborodov"` uses the cancellation-resistant closed form of Beloborodov (2002)
    Eq. (2) (`r_d < R_in`). `method="exact"` uses the exact radius-free geodesic inequality
    `psi_d > Psi(R_in; b)` (requiring `R_in >= R_emit` on the outward branch).
    """
    if method not in ("beloborodov", "exact"):
        raise ValueError("method must be 'beloborodov' or 'exact'")
    inc = float(inc_rad)
    if not np.isfinite(inc) or inc < 0.0 or inc >= 0.5 * np.pi:
        raise ValueError("inc_rad must lie in [0, pi/2)")
    r_s = float(r_s_km)
    if not np.isfinite(r_s) or r_s < 0.0:
        raise ValueError("r_s_km must be finite and non-negative")

    theta, phi, b, psi_e, r_in = np.broadcast_arrays(
        np.asarray(theta_rad, dtype=np.float64),
        np.asarray(phi_rad, dtype=np.float64),
        np.asarray(b_km, dtype=np.float64),
        np.asarray(psi_e_rad, dtype=np.float64),
        np.asarray(r_in_km, dtype=np.float64),
    )

    cos_i = np.cos(inc)
    sin_i = np.sin(inc)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    cos_p = np.cos(phi)

    c_val = cos_i * cos_t + sin_i * sin_t * cos_p
    h_sq = np.maximum(cos_i * cos_i + cos_t * cos_t - 2.0 * cos_i * cos_t * c_val, 0.0)
    h_val = np.sqrt(h_sq)

    # Intervening equatorial crossing occurs iff emitter is in the southern hemisphere (cos_t < 0).
    has_cross = (cos_t < 0.0) & (h_val > 1e-15) & (b > 0.0)
    h_safe = np.where(has_cross, h_val, 1.0)
    cos_psi_d = np.clip(np.where(has_cross, (cos_i * c_val - cos_t) / h_safe, 1.0), -1.0, 1.0)
    sin_psi_d = np.clip(np.where(has_cross, (cos_i * np.sin(psi_e)) / h_safe, 0.0), 0.0, 1.0)
    psi_d = np.arctan2(sin_psi_d, cos_psi_d)

    # Cancellation-resistant Beloborodov (2002) Eq. (2):
    # r_d = (b^2 / sin^2 psi_d) / (sqrt(B^2 + b^2 / sin^2 psi_d) + B).
    one_p_c = np.maximum(1.0 + cos_psi_d, 1e-30)
    b_term = 0.5 * r_s * (1.0 - cos_psi_d) / one_p_c
    sin2_d = np.maximum(sin_psi_d * sin_psi_d, 1e-30)
    x_term = np.where(has_cross, (b * b) / sin2_d, 0.0)
    denom_rd = np.where(has_cross, np.sqrt(b_term * b_term + x_term) + b_term, 1.0)
    r_d = np.where(has_cross, x_term / np.maximum(denom_rd, 1e-30), np.inf)

    if method == "beloborodov":
        blocked = has_cross & (r_d >= r_in)
    else:
        # Exact radius-free outgoing geodesic check:
        # If b >= R_in / sqrt(1 - r_s/R_in), the ray never enters r < R_in -> blocked.
        # Otherwise r_d >= R_in iff psi_d <= Psi(R_in; b).
        b_max_in = r_in / np.sqrt(np.maximum(1.0 - r_s / r_in, 1e-30))
        outside_hole = has_cross & (b >= b_max_in)
        need_psi = has_cross & (~outside_hole)
        psi_at_rin = np.zeros_like(psi_d)
        if np.any(need_psi):
            psi_at_rin[need_psi] = outward_deflection_from_b(r_s, r_in[need_psi], b[need_psi])
        blocked = outside_hole | (need_psi & (psi_d <= psi_at_rin))

    return {
        "has_crossing": has_cross,
        "psi_d_rad": np.where(has_cross, psi_d, np.nan),
        "r_d_km": np.where(has_cross, r_d, np.nan),
        "transmitted": ~blocked,
    }


def sample_circular_cap_mesh(
    theta_center_rad: float,
    phi_center_rad: float,
    zeta_rad: float,
    n_radial: int = 16,
    n_azim: int = 20,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Generate uniform solid-angle quadrature cells `(theta, phi, domega)` on a circular cap."""
    z = float(zeta_rad)
    if not np.isfinite(z) or z <= 0.0 or z >= np.pi:
        raise ValueError("zeta_rad must lie in (0, pi)")
    nr = int(n_radial)
    na = int(n_azim)
    if nr < 1 or na < 1:
        raise ValueError("n_radial and n_azim must be >= 1")

    # Midpoint rule in cos(rho) in [cos(zeta), 1] and local cap azimuth chi in [0, 2 pi).
    d_cos_rho = (1.0 - np.cos(z)) / nr
    cos_rho = np.cos(z) + (np.arange(nr, dtype=np.float64) + 0.5) * d_cos_rho
    sin_rho = np.sqrt(np.maximum(1.0 - cos_rho * cos_rho, 0.0))
    d_chi = (2.0 * np.pi) / na
    chi = (np.arange(na, dtype=np.float64) + 0.5) * d_chi

    # Local cap frame rotated so +z_cap aligns with (theta_c, phi_c).
    ct, st = np.cos(theta_center_rad), np.sin(theta_center_rad)
    cp, sp = np.cos(phi_center_rad), np.sin(phi_center_rad)
    # Basis vectors: e1 = theta_hat, e2 = phi_hat, e3 = r_hat at cap center.
    e1 = np.array([ct * cp, ct * sp, -st])
    e2 = np.array([-sp, cp, 0.0])
    e3 = np.array([st * cp, st * sp, ct])

    cr = cos_rho[:, None]
    sr = sin_rho[:, None]
    cc = np.cos(chi)[None, :]
    sc_v = np.sin(chi)[None, :]

    pts = ((sr * cc)[..., None] * e1 + (sr * sc_v)[..., None] * e2 + cr[..., None] * e3).reshape(
        -1, 3
    )

    theta_cells = np.arccos(np.clip(pts[:, 2], -1.0, 1.0))
    phi_cells = np.arctan2(pts[:, 1], pts[:, 0])
    domega = np.full(theta_cells.size, d_cos_rho * d_chi, dtype=np.float64)
    return theta_cells, phi_cells, domega


def compute_spot_pulse_profile(
    mass_msun: float,
    r_eq_km: float,
    spin_hz: float,
    inc_rad: float,
    theta_spot_rad: float,
    phi_spot_rad: float,
    zeta_rad: float,
    r_in_km: float,
    n_phases: int = 128,
    n_radial: int = 16,
    n_azim: int = 20,
    oblate: bool = True,
    beam_h: float = 0.0,
    crossing_method: str = "beloborodov",
    ray_table: SchwarzschildRayTable | None = None,
    oblate_cache: OblateRayCache | None = None,
    phase_shift: float = 0.0,
) -> dict[str, FloatArray]:
    """Compute paired `(flux_no_occ, flux_occ)` bolometric pulse profiles for one circular spot.

    Uses exact oblate/spherical Schwarzschild ray tables, Doppler boosting `delta^4`,
    aberration `mu' = delta mu`, periodic arrival-phase remapping `Phi_arr = Phi_em + f dt`,
    and linear beaming law `I'(mu') = 1 + beam_h * mu'`.

    Returns dict with `phases` in `[0, 1)`, `flux_no_occ`, `flux_occ` (units of `I'_0 * km^2 / D^2`,
    so dividing by `D_km^2` gives observed bolometric flux).
    """
    r_s = schwarzschild_radius_km(mass_msun)
    theta_c, phi_c, domega = sample_circular_cap_mesh(
        theta_spot_rad, phi_spot_rad, zeta_rad, n_radial=n_radial, n_azim=n_azim
    )
    surf = oblate_surface(mass_msun, r_eq_km, spin_hz, theta_c, oblate=oblate)
    r_cells = surf["r_km"]
    a_r = surf["a_r"]
    q_cells = surf["q"]
    sqrt_1pq2 = surf["sqrt_1pq2"]
    beta = surf["beta"]
    gamma = surf["gamma"]
    # Exact comoving area element: dS' = gamma * R^2 * sqrt(1 + q^2) * dOmega.
    ds_prime = gamma * (r_cells * r_cells) * sqrt_1pq2 * domega

    # Uniform emission-phase grid; output arrival phases share the same grid on [0, 1).
    n_ph = int(n_phases)
    phases = np.linspace(0.0, 1.0, n_ph, endpoint=False)
    phi_em_rad = 2.0 * np.pi * (phases + float(phase_shift))  # (n_ph,)

    # Pairwise cell-phase angles: shape (n_cells, n_ph).
    phi_tot = phi_c[:, None] + phi_em_rad[None, :]
    cos_i, sin_i = np.cos(inc_rad), np.sin(inc_rad)
    cos_t, sin_t = np.cos(theta_c)[:, None], np.sin(theta_c)[:, None]
    cos_p, sin_p = np.cos(phi_tot), np.sin(phi_tot)

    cos_psi = np.clip(cos_i * cos_t + sin_i * sin_t * cos_p, -1.0, 1.0)
    psi_e = np.arccos(cos_psi)
    sin_psi = np.sqrt(np.maximum(1.0 - cos_psi * cos_psi, 0.0))

    # Build ray tables grouped by unique colatitude rings if oblate, or single table if spherical.
    n_cells = theta_c.size
    vis = np.zeros((n_cells, n_ph), dtype=bool)
    cos_a = np.zeros((n_cells, n_ph), dtype=np.float64)
    sin_a = np.zeros((n_cells, n_ph), dtype=np.float64)
    b_km = np.zeros((n_cells, n_ph), dtype=np.float64)
    jac = np.zeros((n_cells, n_ph), dtype=np.float64)
    delay_s = np.zeros((n_cells, n_ph), dtype=np.float64)

    if not oblate:
        tbl = ray_table if ray_table is not None else SchwarzschildRayTable(r_s, r_eq_km, r_eq_km)
        ev = tbl.evaluate(psi_e)
        vis, cos_a, sin_a, b_km, jac, delay_s = (
            ev["visible"],
            ev["cos_alpha"],
            ev["sin_alpha"],
            ev["b_km"],
            ev["jacobian"],
            ev["delay_s"],
        )
    elif oblate_cache is not None:
        ev = oblate_cache.evaluate(r_cells[:, None], psi_e)
        vis, cos_a, sin_a, b_km, jac, delay_s = (
            ev["visible"],
            ev["cos_alpha"],
            ev["sin_alpha"],
            ev["b_km"],
            ev["jacobian"],
            ev["delay_s"],
        )
    else:
        # Quantize cell radii to ~1e-4 km bins (~15-30 tables) for fast exact oblate ray lookup.
        r_quant = np.round(r_cells, 4)
        for r_val in np.unique(r_quant):
            idx = np.flatnonzero(r_quant == r_val)
            tbl = SchwarzschildRayTable(r_s, float(r_val), r_eq_km, n_alpha=192)
            ev = tbl.evaluate(psi_e[idx])
            vis[idx] = ev["visible"]
            cos_a[idx] = ev["cos_alpha"]
            sin_a[idx] = ev["sin_alpha"]
            b_km[idx] = ev["b_km"]
            jac[idx] = ev["jacobian"]
            delay_s[idx] = ev["delay_s"]

    # Local static-frame ray projection onto normal n_hat = (r_hat - q theta_hat)/sqrt(1+q^2)
    # and rotational velocity direction phi_hat.
    ratio_sin = np.where(sin_psi > 1e-12, sin_a / np.where(sin_psi > 1e-12, sin_psi, 1.0), 0.0)
    k_dot_theta = cos_t * cos_p * sin_i - sin_t * cos_i
    p_dot_theta = ratio_sin * k_dot_theta
    mu = (cos_a - q_cells[:, None] * p_dot_theta) / sqrt_1pq2[:, None]
    vis = vis & (mu > 0.0)

    cos_xi = -ratio_sin * sin_i * sin_p
    delta = 1.0 / (gamma[:, None] * (1.0 - beta[:, None] * cos_xi))
    mu_prime = delta * mu
    intensity = np.maximum(1.0 + float(beam_h) * mu_prime, 0.0)

    # Bolometric flux contribution at emission phase: A_R * delta^4 * I'(mu') * mu' * J * dS'.
    df_no = np.where(
        vis,
        (a_r[:, None] * (delta**4) * intensity * mu_prime * jac) * ds_prime[:, None],
        0.0,
    )

    # Disc occultation mask evaluated on visible rays.
    cross = equatorial_crossing(
        theta_c[:, None],
        phi_tot,
        inc_rad,
        b_km,
        r_s,
        psi_e,
        r_in_km,
        method=crossing_method,
    )
    df_occ = np.where(cross["transmitted"], df_no, 0.0)

    # Remap each cell's emission-phase flux onto the common arrival-phase grid (periodic wrap).
    if spin_hz == 0.0:
        flux_no = np.sum(df_no, axis=0)
        flux_occ = np.sum(df_occ, axis=0)
    else:
        flux_no = np.zeros(n_ph, dtype=np.float64)
        flux_occ = np.zeros(n_ph, dtype=np.float64)
        for j in range(n_cells):
            row_no = df_no[j]
            if not np.any(row_no > 0.0):
                continue
            row_occ = df_occ[j]
            # Arrival phase for visible points; interpolate smoothly using finite delay.
            phi_arr = (phases + spin_hz * delay_s[j]) % 1.0
            order = np.argsort(phi_arr)
            pa_s = phi_arr[order]
            # Periodic padding at both ends for exact circular interpolation on [0, 1).
            pa_ext = np.concatenate(([pa_s[-1] - 1.0], pa_s, [pa_s[0] + 1.0]))
            fno_s = row_no[order]
            fno_ext = np.concatenate(([fno_s[-1]], fno_s, [fno_s[0]]))
            flux_no += np.interp(phases, pa_ext, fno_ext)

            focc_s = row_occ[order]
            focc_ext = np.concatenate(([focc_s[-1]], focc_s, [focc_s[0]]))
            flux_occ += np.interp(phases, pa_ext, focc_ext)

    return {"phases": phases, "flux_no_occ": flux_no, "flux_occ": flux_occ}


def trace_schwarzschild_ray(
    r_s_km: float,
    r_emit_km: float,
    theta_emit_rad: float,
    alpha_rad: float,
    r_max_km: float = 60.0,
    n_pts: int = 200,
    bend_sign: float = 1.0,
) -> dict[str, FloatArray]:
    """Trace an outgoing Schwarzschild null geodesic `(r, polar_angle)` from `r_emit` to `r_max`.

    Integrates `d(phi_ray) / dr = b / [r^2 sqrt(1 - b^2 (1 - r_s/r) / r^2)]` outward from
    `r_emit_km` to `r_max_km` via Gauss-Legendre sub-intervals, returning `(r_km, polar_rad)`
    starting at `polar_rad[0] = theta_emit_rad` sweeping with sign `bend_sign` (`+1` or `-1`).
    """
    r_s = float(r_s_km)
    r_em = _pos_scalar(r_emit_km, "r_emit_km")
    r_max = _pos_scalar(r_max_km, "r_max_km")
    al = float(alpha_rad)
    if r_max <= r_em:
        raise ValueError("r_max_km must exceed r_emit_km")
    if not np.isfinite(al) or al < 0.0 or al > 0.5 * np.pi:
        raise ValueError("alpha_rad must lie in [0, pi/2] for outgoing rays")

    u = r_s / r_em
    b = r_em * np.sin(al) / np.sqrt(1.0 - u)
    # Use s = sqrt(1 - R/r) grid so grazing rays (alpha -> pi/2) are smoothly resolved near r = R.
    s_max = float(np.sqrt(1.0 - r_em / r_max))
    s_grid = np.linspace(0.0, s_max, int(n_pts))
    r_grid = r_em / (1.0 - s_grid * s_grid)

    # Integrate dPsi = (2 sin_a / sqrt(1-u)) * ds / sqrt(cos^2 a + sin^2 a * s^2 * P(1 - s^2)).
    sin_a, cos_a = np.sin(al), np.cos(al)
    sin2, cos2 = sin_a * sin_a, cos_a * cos_a
    one_m_u = 1.0 - u
    dpsi = np.zeros(s_grid.size, dtype=np.float64)
    if sin_a > 0.0:
        # 8-point Gauss-Legendre per segment [s_k, s_{k+1}] for machine-precision trajectory.
        gx, gw = roots_legendre(8)
        s_lo = s_grid[:-1, None]
        s_hi = s_grid[1:, None]
        mid = 0.5 * (s_hi + s_lo)
        half = 0.5 * (s_hi - s_lo)
        ss = mid + half * gx[None, :]
        t_v = 1.0 - ss * ss
        p_t = 1.0 + t_v - (u / one_m_u) * (t_v * t_v)
        q_v = cos2 + (sin2 * ss * ss) * p_t
        if cos2 == 0.0:
            integrand = 2.0 / (np.sqrt(one_m_u) * np.sqrt(p_t))
        else:
            integrand = (2.0 * sin_a / np.sqrt(one_m_u)) * ss / np.sqrt(q_v)
        seg = np.sum(integrand * (half * gw[None, :]), axis=1)
        dpsi[1:] = np.cumsum(seg)

    polar = float(theta_emit_rad) + float(bend_sign) * dpsi
    return {"r_km": r_grid, "polar_rad": polar, "b_km": np.full_like(r_grid, b), "dpsi_rad": dpsi}


class OblateRayCache:
    """Precomputed 2D bilinear ray cache over `(R(theta), psi_e)` for fast oblate scans.

    Builds exact `SchwarzschildRayTable` slices across `n_r` radii spanning `[R_pole, R_eq]`
    and evaluates `(visible, cos_alpha, sin_alpha, b_km, jacobian, delay_s)` in pure NumPy.
    """

    def __init__(
        self,
        mass_msun: float,
        r_eq_km: float,
        spin_hz: float,
        oblate: bool = True,
        n_r: int = 24,
        n_psi: int = 256,
    ) -> None:
        self.mass_msun = float(mass_msun)
        self.r_eq_km = float(r_eq_km)
        self.spin_hz = float(spin_hz)
        self.oblate = bool(oblate)
        self.r_s_km = schwarzschild_radius_km(mass_msun)

        surf_end = oblate_surface(mass_msun, r_eq_km, spin_hz, np.array([0.0, 0.5 * np.pi]), oblate)
        self.r_min = float(np.min(surf_end["r_km"]))
        self.r_max = float(np.max(surf_end["r_km"]))
        if abs(self.r_max - self.r_min) < 1e-12:
            self.r_grid = np.array([self.r_eq_km], dtype=np.float64)
        else:
            self.r_grid = np.linspace(self.r_min, self.r_max, int(n_r))

        self.n_psi = int(n_psi)
        self.s_grid = np.linspace(0.0, 1.0, self.n_psi)
        self.psi_max_grid = np.zeros(self.r_grid.size, dtype=np.float64)
        self.cos_a_tab = np.zeros((self.r_grid.size, self.n_psi), dtype=np.float64)
        self.jac_tab = np.zeros((self.r_grid.size, self.n_psi), dtype=np.float64)
        self.dt_tab = np.zeros((self.r_grid.size, self.n_psi), dtype=np.float64)

        for i, r_val in enumerate(self.r_grid):
            tbl = SchwarzschildRayTable(self.r_s_km, float(r_val), self.r_eq_km, n_alpha=192)
            self.psi_max_grid[i] = tbl.psi_max
            psi_nodes = self.s_grid * tbl.psi_max
            ev = tbl.evaluate(psi_nodes)
            self.cos_a_tab[i] = ev["cos_alpha"]
            self.jac_tab[i] = ev["jacobian"]
            self.dt_tab[i] = ev["delay_s"]

    def evaluate(self, r_km: FloatArray, psi_e_rad: FloatArray) -> dict[str, FloatArray]:
        """Vectorized bilinear lookup of ray quantities for arbitrary broadcast `(r_km, psi_e)`."""
        r_arr, psi_arr = np.broadcast_arrays(
            np.asarray(r_km, dtype=np.float64), np.asarray(psi_e_rad, dtype=np.float64)
        )
        if self.r_grid.size == 1:
            ir0 = np.zeros_like(r_arr, dtype=np.int64)
            ir1 = ir0
            wr = np.zeros_like(r_arr, dtype=np.float64)
        else:
            pos_r = (r_arr - self.r_min) / (self.r_max - self.r_min) * (self.r_grid.size - 1)
            pos_r = np.clip(pos_r, 0.0, self.r_grid.size - 1 - 1e-12)
            ir0 = pos_r.astype(np.int64)
            ir1 = np.minimum(ir0 + 1, self.r_grid.size - 1)
            wr = pos_r - ir0

        psi_max = (1.0 - wr) * self.psi_max_grid[ir0] + wr * self.psi_max_grid[ir1]
        vis = (psi_arr >= 0.0) & (psi_arr <= psi_max)
        s_norm = np.clip(psi_arr / np.maximum(psi_max, 1e-12), 0.0, 1.0)
        pos_s = np.clip(s_norm * (self.n_psi - 1), 0.0, self.n_psi - 1 - 1e-12)
        is0 = pos_s.astype(np.int64)
        is1 = np.minimum(is0 + 1, self.n_psi - 1)
        ws = pos_s - is0

        def _bilin(tab: FloatArray) -> FloatArray:
            v00 = tab[ir0, is0]
            v01 = tab[ir0, is1]
            v10 = tab[ir1, is0]
            v11 = tab[ir1, is1]
            return (1.0 - wr) * ((1.0 - ws) * v00 + ws * v01) + wr * ((1.0 - ws) * v10 + ws * v11)

        cos_a = np.where(vis, np.clip(_bilin(self.cos_a_tab), 0.0, 1.0), 0.0)
        sin_a = np.where(vis, np.sqrt(np.maximum(1.0 - cos_a * cos_a, 0.0)), 0.0)
        jac = np.where(vis, np.maximum(_bilin(self.jac_tab), 0.0), 0.0)
        dt_s = _bilin(self.dt_tab)
        sqrt_a = np.sqrt(np.maximum(1.0 - self.r_s_km / r_arr, 1e-30))
        b_km = np.where(vis, r_arr * sin_a / sqrt_a, 0.0)
        return {
            "visible": vis,
            "cos_alpha": cos_a,
            "sin_alpha": sin_a,
            "b_km": b_km,
            "jacobian": jac,
            "delay_s": dt_s,
        }


def compute_spot_flux_totals(
    cache: OblateRayCache,
    inc_rad: float,
    theta_spot_rad: float,
    zeta_rad: float,
    r_in_km: float,
    n_phases: int = 32,
    n_radial: int = 6,
    n_azim: int = 10,
    beam_h: float = 0.0,
) -> tuple[float, float]:
    """Fast phase-integrated `(F_no_occ, F_occ)` for one circular spot using an `OblateRayCache`.

    Includes the exact arrival-phase Jacobian `(1 + f d(dt)/dPhi_em)` via circular central
    differences so phase-integrated flux matches full arrival-phase remapping without per-cell
    interpolation loops.
    """
    theta_c, phi_c, domega = sample_circular_cap_mesh(
        theta_spot_rad, 0.0, zeta_rad, n_radial=n_radial, n_azim=n_azim
    )
    surf = oblate_surface(
        cache.mass_msun, cache.r_eq_km, cache.spin_hz, theta_c, oblate=cache.oblate
    )
    r_cells = surf["r_km"]
    a_r = surf["a_r"]
    q_cells = surf["q"]
    sqrt_1pq2 = surf["sqrt_1pq2"]
    beta = surf["beta"]
    gamma = surf["gamma"]
    ds_prime = gamma * (r_cells * r_cells) * sqrt_1pq2 * domega

    n_ph = int(n_phases)
    phases = np.linspace(0.0, 1.0, n_ph, endpoint=False)
    phi_tot = phi_c[:, None] + (2.0 * np.pi * phases)[None, :]
    cos_i, sin_i = np.cos(inc_rad), np.sin(inc_rad)
    cos_t, sin_t = np.cos(theta_c)[:, None], np.sin(theta_c)[:, None]
    cos_p, sin_p = np.cos(phi_tot), np.sin(phi_tot)

    cos_psi = np.clip(cos_i * cos_t + sin_i * sin_t * cos_p, -1.0, 1.0)
    psi_e = np.arccos(cos_psi)
    sin_psi = np.sqrt(np.maximum(1.0 - cos_psi * cos_psi, 0.0))

    ev = cache.evaluate(r_cells[:, None], psi_e)
    vis = ev["visible"]
    cos_a, sin_a, b_km, jac, dt_s = (
        ev["cos_alpha"],
        ev["sin_alpha"],
        ev["b_km"],
        ev["jacobian"],
        ev["delay_s"],
    )

    ratio_sin = np.where(sin_psi > 1e-12, sin_a / np.where(sin_psi > 1e-12, sin_psi, 1.0), 0.0)
    k_dot_theta = cos_t * cos_p * sin_i - sin_t * cos_i
    mu = (cos_a - q_cells[:, None] * (ratio_sin * k_dot_theta)) / sqrt_1pq2[:, None]
    vis = vis & (mu > 0.0)

    cos_xi = -ratio_sin * sin_i * sin_p
    delta = 1.0 / (gamma[:, None] * (1.0 - beta[:, None] * cos_xi))
    mu_prime = delta * mu
    intensity = np.maximum(1.0 + float(beam_h) * mu_prime, 0.0)

    # Arrival-phase Jacobian dPhi_arr / dPhi_em = 1 + f * d(dt)/dPhi_em (circular central diff).
    if cache.spin_hz > 0.0 and n_ph >= 4:
        dphi = 1.0 / n_ph
        ddt_dphi = (np.roll(dt_s, -1, axis=1) - np.roll(dt_s, 1, axis=1)) / (2.0 * dphi)
        # Only differentiate across smoothly visible neighbors.
        both_vis = np.roll(vis, -1, axis=1) & np.roll(vis, 1, axis=1)
        arr_weight = np.where(both_vis, np.maximum(1.0 + cache.spin_hz * ddt_dphi, 0.0), 1.0)
    else:
        arr_weight = 1.0

    df_no = np.where(
        vis,
        (a_r[:, None] * (delta**4) * intensity * mu_prime * jac * arr_weight) * ds_prime[:, None],
        0.0,
    )
    cross = equatorial_crossing(
        theta_c[:, None], phi_tot, inc_rad, b_km, cache.r_s_km, psi_e, r_in_km, method="beloborodov"
    )
    df_occ = np.where(cross["transmitted"], df_no, 0.0)
    return float(np.mean(np.sum(df_no, axis=0))), float(np.mean(np.sum(df_occ, axis=0)))
