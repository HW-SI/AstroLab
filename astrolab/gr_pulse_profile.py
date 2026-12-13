"""General-relativistic oblate Schwarzschild pulse profiles and thin-disc occultation.

Implements relativistic ray bending (outward and oblate inward turning-point branches),
time delays, oblate stellar geometry (AlGendy & Morsink 2014), Doppler/aberration/redshift
surface transfer (Poutanen & Beloborodov 2006; Bogdanov et al. 2019), and thin equatorial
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
_GL_U01: FloatArray = 0.5 * (_GL_X + 1.0)
_GL_W01: FloatArray = 0.5 * _GL_W
_GL_S2: FloatArray = _GL_U01 * _GL_U01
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
    """Uniformly machine-precision outward bending Psi and delay dt for all alpha in [0, pi/2].

    Uses `t = R / r = 1 - s^2` away from the limb and the exact boundary-layer sinh substitution
    `s = c_0 sinh(eta)` (`c_0 = cos_a / (sin_a sqrt(P(1)))`) when `0 < cos_a < 0.15`, resolving
    the near-tangential `cos_a -> 0+` layer to `< 1e-13` accuracy without any adaptive loops.
    """
    one_m_u = 1.0 - u
    sin_a = np.asarray(sin_a, dtype=np.float64)
    cos_a = np.asarray(cos_a, dtype=np.float64)
    psi = np.empty_like(sin_a)
    dt_bend = np.empty_like(sin_a)

    # Branch 1: away from limb (cos_a >= 0.15) or exact limb (cos_a <= 1e-12) — direct s in [0, 1].
    cos_a = np.where(np.abs(cos_a) <= 1e-12, 0.0, cos_a)
    near_limb = (cos_a > 0.0) & (cos_a < 0.15) & (sin_a > 0.0)
    reg = ~near_limb
    if np.any(reg):
        sa = sin_a[reg]
        ca = cos_a[reg]
        sin2 = sa * sa
        cos2 = ca * ca
        p_t = 1.0 + _GL_T - (u / one_m_u) * (_GL_T * _GL_T)
        q_val = cos2[:, None] + (sin2[:, None] * _GL_S2[None, :]) * p_t[None, :]
        sqrt_q = np.sqrt(q_val)
        denom_psi = np.where(
            (cos2[:, None] == 0.0) & (sin2[:, None] > 0.0),
            sa[:, None] * np.sqrt(p_t[None, :]),
            sqrt_q / np.maximum(_GL_U01[None, :], 1e-300),
        )
        psi[reg] = (2.0 * sa / np.sqrt(one_m_u)) * np.sum(_GL_W01[None, :] / denom_psi, axis=1)
        dt_bend[reg] = (
            (r_emit_km / C_KM_S)
            * (sin2 / one_m_u)
            * np.sum(
                (2.0 * _GL_U01[None, :] * _GL_W01[None, :]) / (sqrt_q * (1.0 + sqrt_q)), axis=1
            )
        )

    # Branch 2: near-limb boundary layer (0 < cos_a < 0.15) via s = c0 * sinh(eta).
    if np.any(near_limb):
        sa = sin_a[near_limb]
        ca = cos_a[near_limb]
        sin2 = sa * sa
        cos2 = ca * ca
        p1 = 2.0 - u / one_m_u  # P(t=1) = (2 - 3 u) / (1 - u) > 0 for R > 1.5 r_s
        c0 = ca / (sa * np.sqrt(p1))
        eta_max = np.arcsinh(1.0 / c0)
        eta = eta_max[:, None] * _GL_U01[None, :]
        w_eta = eta_max[:, None] * _GL_W01[None, :]
        s_v = c0[:, None] * np.sinh(eta)
        ds_deta = c0[:, None] * np.cosh(eta)
        s2 = s_v * s_v
        t_v = 1.0 - s2
        p_t = 1.0 + t_v - (u / one_m_u) * (t_v * t_v)
        q_val = cos2[:, None] + (sin2[:, None] * s2) * p_t
        sqrt_q = np.sqrt(q_val)
        psi[near_limb] = (2.0 * sa / np.sqrt(one_m_u)) * np.sum(
            (s_v * ds_deta / sqrt_q) * w_eta, axis=1
        )
        dt_bend[near_limb] = (
            (r_emit_km / C_KM_S)
            * (sin2 / one_m_u)
            * np.sum((2.0 * s_v * ds_deta / (sqrt_q * (1.0 + sqrt_q))) * w_eta, axis=1)
        )

    r_s = u * r_emit_km
    if r_s > 0.0:
        dt_radial = (
            (r_ref_km - r_emit_km) + r_s * np.log((r_ref_km - r_s) / (r_emit_km - r_s))
        ) / C_KM_S
    else:
        dt_radial = (r_ref_km - r_emit_km) / C_KM_S
    return psi, dt_bend + dt_radial


def _turning_point_radius(r_s_km: float, b_km: float, r_emit_km: float) -> float | None:
    """Solve `1 - b^2 (1 - r_s / r_t) / r_t^2 = 0` for outer turning point `r_t in (1.5 r_s, R]`."""
    b_crit = 1.5 * np.sqrt(3.0) * r_s_km
    if b_km <= b_crit:
        return None
    r_lo = 1.5 * r_s_km * (1.0 + 1e-12)
    f_lo = 1.0 - (b_km * b_km) * (1.0 - r_s_km / r_lo) / (r_lo * r_lo)
    f_hi = 1.0 - (b_km * b_km) * (1.0 - r_s_km / r_emit_km) / (r_emit_km * r_emit_km)
    if f_lo >= 0.0 or f_hi < 0.0:
        return None
    if f_hi == 0.0:
        return r_emit_km
    return float(
        brentq(
            lambda r: 1.0 - (b_km * b_km) * (1.0 - r_s_km / r) / (r * r),
            r_lo,
            r_emit_km,
            xtol=1e-14,
            rtol=1e-14,
        )
    )


def _inward_geodesic_point(
    r_s_km: float, r_emit_km: float, r_ref_km: float, alpha_rad: float
) -> tuple[bool, float, float, float]:
    """Compute escaping inward ray `(ok, psi_in, dt_in, r_turn)` for `alpha_rad > pi/2`."""
    u = r_s_km / r_emit_km
    sin_a = float(np.sin(alpha_rad))
    cos_a_abs = abs(float(np.cos(alpha_rad)))
    b_km = r_emit_km * sin_a / np.sqrt(1.0 - u)
    r_t = _turning_point_radius(r_s_km, b_km, r_emit_km)
    if r_t is None:
        return False, np.nan, np.nan, np.nan
    u_t = r_s_km / r_t
    psi_t, dt_t = _outward_geodesic_integrals(u_t, np.array([1.0]), np.array([0.0]), r_t, r_ref_km)
    psi_r, dt_r = _outward_geodesic_integrals(
        u, np.array([sin_a]), np.array([cos_a_abs]), r_emit_km, r_ref_km
    )
    return True, float(2.0 * psi_t[0] - psi_r[0]), float(2.0 * dt_t[0] - dt_r[0]), r_t


def outward_deflection_from_b(r_s_km: float, r_km: ArrayLike, b_km: ArrayLike) -> FloatArray:
    """Exact Schwarzschild outward deflection `Psi(r; b)` for `0 <= b <= r / sqrt(1 - r_s/r)`."""
    r_s = float(r_s_km)
    if not np.isfinite(r_s) or r_s < 0.0:
        raise ValueError("r_s_km must be finite and non-negative")
    r_arr, b_arr = np.broadcast_arrays(
        np.asarray(r_km, dtype=np.float64), np.asarray(b_km, dtype=np.float64)
    )
    if not np.all(np.isfinite(r_arr)) or not np.all(np.isfinite(b_arr)):
        raise ValueError("r_km and b_km must be finite")
    if np.any(r_arr <= r_s):
        raise ValueError("r_km must strictly exceed Schwarzschild radius r_s_km")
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

    out = np.empty_like(sin_a)
    # Group by unique radius when scalar/repeated; otherwise evaluate cleanly per element.
    if r_flat.size > 1 and np.all(r_flat == r_flat[0]):
        out[:], _ = _outward_geodesic_integrals(
            float(u[0]), sin_a, cos_a, float(r_flat[0]), float(r_flat[0])
        )
    else:
        for i in range(r_flat.size):
            p_i, _ = _outward_geodesic_integrals(
                float(u[i]), sin_a[i : i + 1], cos_a[i : i + 1], float(r_flat[i]), float(r_flat[i])
            )
            out[i] = p_i[0]
    return out.reshape(shape)


def limb_jacobian_exact(r_s_km: float, r_emit_km: float) -> tuple[float, float]:
    """Exact tangential limb deflection `Psi_max` and Jacobian `J_limb` at `alpha = pi/2`.

    Uses the analytic identity `J_limb = (2 - 3 u) / (2 sqrt(1 - u) sin(Psi_max))`.
    """
    r_s = float(r_s_km)
    r_em = _pos_scalar(r_emit_km, "r_emit_km")
    u = r_s / r_em
    psi_max = float(
        _outward_geodesic_integrals(u, np.array([1.0]), np.array([0.0]), r_em, r_em)[0][0]
    )
    if r_s == 0.0:
        return 0.5 * np.pi, 1.0
    j_limb = (2.0 - 3.0 * u) / (2.0 * np.sqrt(1.0 - u) * np.sin(psi_max))
    return psi_max, float(j_limb)


def schwarzschild_ray_exact(
    r_s_km: float,
    r_emit_km: float,
    psi_e_rad: float,
    r_ref_km: float | None = None,
    allow_inward: bool = False,
    r_min_surface_km: float | None = None,
) -> dict[str, float | bool]:
    """Invert exact Schwarzschild geodesic `Psi(R; b) = psi_e` via Brent root finding.

    Covers the outward branch (`0 <= alpha <= pi/2`), plus the escaping inward turning-point
    branch (`alpha > pi/2`) when `allow_inward=True` and `psi_e > Psi_max(R)`.
    """
    r_s = float(r_s_km)
    if not np.isfinite(r_s) or r_s < 0.0:
        raise ValueError("r_s_km must be finite and non-negative")
    r_em = _pos_scalar(r_emit_km, "r_emit_km")
    if r_s > 0.0 and r_em <= 1.5 * r_s:
        raise ValueError("r_emit_km must exceed the photon sphere 1.5 * r_s")
    r_ref = r_em if r_ref_km is None else _pos_scalar(r_ref_km, "r_ref_km")
    psi_target = float(psi_e_rad)
    if not np.isfinite(psi_target) or psi_target < 0.0 or psi_target > np.pi:
        raise ValueError("psi_e_rad must lie in [0, pi]")

    u = r_s / r_em
    one_m_u = 1.0 - u
    psi_max, j_limb = limb_jacobian_exact(r_s, r_em)
    if psi_max >= np.pi:
        raise ValueError("stellar compactness exceeds single-image outward regime (Psi_max >= pi)")

    if psi_target == 0.0:
        dt0 = (
            ((r_ref - r_em) + r_s * np.log((r_ref - r_s) / (r_em - r_s))) / C_KM_S
            if r_s > 0.0
            else (r_ref - r_em) / C_KM_S
        )
        return {
            "visible": True,
            "inward": False,
            "alpha_rad": 0.0,
            "b_km": 0.0,
            "jacobian": one_m_u,
            "delay_s": float(dt0),
            "psi_max_rad": psi_max,
        }

    # Inward branch when psi_e > psi_max (e.g. oblate star normal tilted outward for alpha > pi/2).
    if psi_target > psi_max:
        if not allow_inward or r_s == 0.0:
            return {
                "visible": False,
                "inward": False,
                "alpha_rad": np.nan,
                "b_km": np.nan,
                "jacobian": 0.0,
                "delay_s": np.nan,
                "psi_max_rad": psi_max,
            }
        # Find maximum escaping inward angle where b > b_crit (and r_t >= r_min_surface_km).
        r_floor = 1.5 * r_s * (1.0 + 1e-6)
        if r_min_surface_km is not None:
            r_floor = max(r_floor, float(r_min_surface_km))
        b_floor = r_floor / np.sqrt(1.0 - r_s / r_floor)
        sin_min = min(b_floor * np.sqrt(one_m_u) / r_em, 1.0)
        al_hi = np.pi - float(np.arcsin(min(sin_min * (1.0 + 1e-9), 1.0)))
        if al_hi <= 0.5 * np.pi:
            return {
                "visible": False,
                "inward": False,
                "alpha_rad": np.nan,
                "b_km": np.nan,
                "jacobian": 0.0,
                "delay_s": np.nan,
                "psi_max_rad": psi_max,
            }
        ok_hi, psi_hi, _, _ = _inward_geodesic_point(r_s, r_em, r_ref, al_hi)
        if not ok_hi or psi_target > psi_hi:
            return {
                "visible": False,
                "inward": False,
                "alpha_rad": np.nan,
                "b_km": np.nan,
                "jacobian": 0.0,
                "delay_s": np.nan,
                "psi_max_rad": psi_max,
            }

        def _f_in(al: float) -> float:
            _, p_v, _, _ = _inward_geodesic_point(r_s, r_em, r_ref, al)
            return p_v - psi_target

        alpha = float(brentq(_f_in, 0.5 * np.pi, al_hi, xtol=1e-13, rtol=1e-13))
        _, _, dt_in, _ = _inward_geodesic_point(r_s, r_em, r_ref, alpha)
        b_km = r_em * np.sin(alpha) / np.sqrt(one_m_u)
        da = 1e-6
        _, p_lo, _, _ = _inward_geodesic_point(r_s, r_em, r_ref, max(0.5 * np.pi, alpha - da))
        _, p_hi2, _, _ = _inward_geodesic_point(r_s, r_em, r_ref, min(al_hi, alpha + da))
        jac = abs(
            (np.cos(max(0.5 * np.pi, alpha - da)) - np.cos(min(al_hi, alpha + da)))
            / (np.cos(p_lo) - np.cos(p_hi2))
        )
        return {
            "visible": True,
            "inward": True,
            "alpha_rad": alpha,
            "b_km": float(b_km),
            "jacobian": float(jac),
            "delay_s": float(dt_in),
            "psi_max_rad": psi_max,
        }

    # Outward branch (0 < psi_e <= psi_max).
    if r_s == 0.0:
        alpha = psi_target
    elif abs(psi_target - psi_max) < 1e-12:
        alpha = 0.5 * np.pi
    else:

        def _f(al: float) -> float:
            if al >= 0.5 * np.pi:
                return psi_max - psi_target
            p, _ = _outward_geodesic_integrals(
                u, np.array([np.sin(al)]), np.array([np.cos(al)]), r_em, r_ref
            )
            return float(p[0]) - psi_target

        alpha = float(brentq(_f, 0.0, 0.5 * np.pi, xtol=1e-14, rtol=1e-14))

    sin_a = float(np.sin(alpha))
    cos_a = float(np.cos(alpha))
    b_km = r_em * sin_a / np.sqrt(one_m_u)
    _, dt_arr = _outward_geodesic_integrals(u, np.array([sin_a]), np.array([cos_a]), r_em, r_ref)

    if r_s == 0.0:
        jac = 1.0
    elif 0.5 * np.pi - alpha < 1e-5:
        jac = j_limb
    else:
        da = min(1e-6, 0.25 * (0.5 * np.pi - alpha), 0.25 * alpha)
        a_lo, a_hi = alpha - da, alpha + da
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
        "inward": False,
        "alpha_rad": alpha,
        "b_km": float(b_km),
        "jacobian": jac,
        "delay_s": float(dt_arr[0]),
        "psi_max_rad": psi_max,
    }


class SchwarzschildRayTable:
    """Monotone PCHIP lookup table for Schwarzschild rays at fixed `(r_s, R)`.

    Supports both the outward branch (`0 <= alpha <= pi/2`) and, when `max_inward_rad > 0`,
    the escaping oblate inward branch (`pi/2 < alpha <= pi/2 + max_inward_rad`).
    """

    def __init__(
        self,
        r_s_km: float,
        r_emit_km: float,
        r_ref_km: float | None = None,
        n_alpha: int = 256,
        max_inward_rad: float = 0.0,
        r_min_surface_km: float | None = None,
    ) -> None:
        self.r_s_km = float(r_s_km)
        self.r_emit_km = _pos_scalar(r_emit_km, "r_emit_km")
        self.r_ref_km = self.r_emit_km if r_ref_km is None else _pos_scalar(r_ref_km, "r_ref_km")
        if self.r_s_km > 0.0 and self.r_emit_km <= 1.5 * self.r_s_km:
            raise ValueError("r_emit_km must exceed the photon sphere 1.5 * r_s")
        self.u = self.r_s_km / self.r_emit_km
        self.a_r = 1.0 - self.u
        self.sqrt_a = float(np.sqrt(self.a_r))

        psi_limb, j_limb = limb_jacobian_exact(self.r_s_km, self.r_emit_km)
        if psi_limb >= np.pi - 1e-6:
            raise ValueError(
                "stellar compactness exceeds single-image direct ray regime (Psi_max >= pi)"
            )
        self.psi_limb = psi_limb
        self.j_limb = j_limb

        # Smooth grid in alpha from 0 to pi/2 clustered near the limb.
        xi = np.linspace(0.0, 1.0, int(n_alpha))
        cos_a_out = 1.0 - xi * xi
        cos_a_out[-1] = 0.0
        sin_a_out = np.sqrt(np.maximum(1.0 - cos_a_out * cos_a_out, 0.0))
        alpha_out = np.arccos(np.clip(cos_a_out, 0.0, 1.0))
        psi_out, dt_out = _outward_geodesic_integrals(
            self.u, sin_a_out, cos_a_out, self.r_emit_km, self.r_ref_km
        )

        # Optional escaping inward branch (alpha > pi/2) for oblate surface elements with mu > 0.
        alpha_list = [alpha_out]
        cos_a_list = [cos_a_out]
        psi_list = [psi_out]
        dt_list = [dt_out]
        if max_inward_rad > 0.0 and self.r_s_km > 0.0:
            r_floor = 1.5 * self.r_s_km * (1.0 + 1e-6)
            if r_min_surface_km is not None:
                r_floor = max(r_floor, float(r_min_surface_km))
            in_angles = 0.5 * np.pi + np.geomspace(1e-4, float(max_inward_rad), 32)
            a_in, c_in, p_in, d_in = [], [], [], []
            prev_p = float(psi_out[-1])
            for al in in_angles:
                ok, pv, dv, rt = _inward_geodesic_point(
                    self.r_s_km, self.r_emit_km, self.r_ref_km, float(al)
                )
                if not ok or rt < r_floor or pv <= prev_p + 1e-12 or pv >= np.pi - 1e-4:
                    break
                a_in.append(float(al))
                c_in.append(float(np.cos(al)))
                p_in.append(pv)
                d_in.append(dv)
                prev_p = pv
            if a_in:
                alpha_list.append(np.array(a_in))
                cos_a_list.append(np.array(c_in))
                psi_list.append(np.array(p_in))
                dt_list.append(np.array(d_in))

        alpha_all = np.concatenate(alpha_list)
        cos_a_all = np.concatenate(cos_a_list)
        psi_all = np.concatenate(psi_list)
        dt_all = np.concatenate(dt_list)
        sin_a_all = np.sin(alpha_all)

        self.psi_max = float(psi_all[-1])
        # Interpolate smooth ratio sin(alpha) / psi (exact limit sqrt(1-u) as psi -> 0!)
        # so small-angle impact parameter b ~ R * psi has zero sqrt(1-cos^2) cancellation error.
        sin_over_psi = np.empty_like(psi_all)
        sin_over_psi[0] = self.sqrt_a
        sin_over_psi[1:] = sin_a_all[1:] / psi_all[1:]

        self._cos_a_of_cos_psi = PchipInterpolator(
            np.cos(psi_all)[::-1], cos_a_all[::-1], extrapolate=False
        )
        self._dcos_a_dcos_psi = self._cos_a_of_cos_psi.derivative()
        self._alpha_of_psi = PchipInterpolator(psi_all, alpha_all, extrapolate=False)
        self._sin_over_psi_fn = PchipInterpolator(psi_all, sin_over_psi, extrapolate=False)
        self._delay_of_psi = PchipInterpolator(psi_all, dt_all, extrapolate=False)

    def evaluate(self, psi_e_rad: ArrayLike) -> dict[str, FloatArray]:
        """Interpolate `(visible, alpha_rad, cos_alpha, sin_alpha, b_km, jacobian, delay_s)`."""
        psi = np.asarray(psi_e_rad, dtype=np.float64)
        vis = (psi >= 0.0) & (psi <= self.psi_max)
        psi_safe = np.where(vis, psi, 0.0)
        cos_psi = np.cos(psi_safe)

        alpha = np.where(vis, self._alpha_of_psi(psi_safe), np.nan)
        cos_a = np.where(vis, np.clip(self._cos_a_of_cos_psi(cos_psi), -1.0, 1.0), 0.0)
        sin_a = np.where(vis, np.clip(psi_safe * self._sin_over_psi_fn(psi_safe), 0.0, 1.0), 0.0)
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
    if not np.isfinite(r_s) or r_s < 0.0:
        raise ValueError("r_s_km must be finite and non-negative")
    b = _pos_scalar(b_km, "b_km")
    psi_d = _pos_scalar(psi_d_rad, "psi_d_rad")
    if psi_d >= np.pi:
        raise ValueError("psi_d_rad must lie in (0, pi)")
    if r_s == 0.0:
        return b / float(np.sin(psi_d))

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

    w_hi = 1.0 / r_lo
    psi_hi = float(outward_deflection_from_b(r_s, r_lo, b))
    if psi_d > psi_hi:
        raise ValueError("no outgoing geodesic crossing exists for the requested psi_d_rad")
    # Adaptive small lower inverse-radius bound handles arbitrarily small psi_d cleanly.
    w_lo = min(0.1 * float(np.sin(psi_d)) / b, 0.5 * w_hi)
    while float(outward_deflection_from_b(r_s, 1.0 / w_lo, b)) >= psi_d:
        w_lo *= 0.1
        if w_lo < 1e-30:
            raise ValueError("failed to bracket small-angle crossing radius")
    w_sol = float(
        brentq(
            lambda w: float(outward_deflection_from_b(r_s, 1.0 / w, b)) - psi_d,
            w_lo,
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
    direct ray crosses `z = 0` between emitter and observer iff `cos(theta) < 0`.
    Returns `has_crossing`, `psi_d_rad`, `r_d_approx_km` (Beloborodov Eq. 2), `r_d_km`
    (alias for `r_d_approx_km` in `'beloborodov'` mode; exact root only if explicitly solved
    via `exact_geodesic_crossing_radius`), and boolean `transmitted`.

    `method="exact"` evaluates the exact radius-free outgoing geodesic inequality
    `psi_d <= Psi(R_in; b)` (blocked) vs `psi_d > Psi(R_in; b)` (transmitted).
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
    if not (
        np.all(np.isfinite(theta))
        and np.all(np.isfinite(phi))
        and np.all(np.isfinite(b))
        and np.all(np.isfinite(psi_e))
        and np.all(np.isfinite(r_in))
    ):
        raise ValueError("equatorial_crossing inputs must be finite")
    if np.any(r_in <= r_s):
        raise ValueError("r_in_km must strictly exceed Schwarzschild radius r_s_km")

    cos_i = np.cos(inc)
    sin_i = np.sin(inc)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    cos_p = np.cos(phi)

    c_val = cos_i * cos_t + sin_i * sin_t * cos_p
    h_sq = np.maximum(cos_i * cos_i + cos_t * cos_t - 2.0 * cos_i * cos_t * c_val, 0.0)
    h_val = np.sqrt(h_sq)

    has_cross = (cos_t < 0.0) & (h_val > 1e-15) & (b > 0.0)
    h_safe = np.where(has_cross, h_val, 1.0)
    cos_psi_d = np.clip(np.where(has_cross, (cos_i * c_val - cos_t) / h_safe, 1.0), -1.0, 1.0)
    sin_psi_d = np.clip(np.where(has_cross, (cos_i * np.sin(psi_e)) / h_safe, 0.0), 0.0, 1.0)
    psi_d = np.arctan2(sin_psi_d, cos_psi_d)

    # Cancellation-resistant Beloborodov (2002) Eq. (2):
    one_p_c = np.maximum(1.0 + cos_psi_d, 1e-30)
    b_term = 0.5 * r_s * (1.0 - cos_psi_d) / one_p_c
    sin2_d = np.maximum(sin_psi_d * sin_psi_d, 1e-30)
    x_term = np.where(has_cross, (b * b) / sin2_d, 0.0)
    denom_rd = np.where(has_cross, np.sqrt(b_term * b_term + x_term) + b_term, 1.0)
    r_d_approx = np.where(has_cross, x_term / np.maximum(denom_rd, 1e-30), np.inf)

    if method == "beloborodov":
        blocked = has_cross & (r_d_approx >= r_in)
    else:
        b_max_in = r_in / np.sqrt(1.0 - r_s / r_in)
        outside_hole = has_cross & (b >= b_max_in)
        need_psi = has_cross & (~outside_hole)
        psi_at_rin = np.zeros_like(psi_d)
        if np.any(need_psi):
            psi_at_rin[need_psi] = outward_deflection_from_b(r_s, r_in[need_psi], b[need_psi])
        blocked = outside_hole | (need_psi & (psi_d <= psi_at_rin))

    r_d_out = np.where(has_cross, r_d_approx, np.nan)
    return {
        "has_crossing": has_cross,
        "psi_d_rad": np.where(has_cross, psi_d, np.nan),
        "r_d_approx_km": r_d_out,
        "r_d_km": r_d_out if method == "beloborodov" else np.full_like(r_d_out, np.nan),
        "transmitted": ~blocked,
    }


def _angular_separation_stable(
    cos_i: float,
    sin_i: float,
    cos_t: FloatArray,
    sin_t: FloatArray,
    cos_p: FloatArray,
    sin_p: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Compute `(psi_e, sin_psi_e, cos_psi_e)` accurately even at tiny alignments `psi_e -> 0`."""
    cos_psi = np.clip(cos_i * cos_t + sin_i * sin_t * cos_p, -1.0, 1.0)
    # Exact cross product r_hat x k_hat:
    cx = sin_t * sin_p * cos_i
    cy = cos_t * sin_i - sin_t * cos_p * cos_i
    cz = -sin_t * sin_p * sin_i
    sin_psi = np.sqrt(cx * cx + cy * cy + cz * cz)
    psi_e = np.arctan2(sin_psi, cos_psi)
    return psi_e, sin_psi, cos_psi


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

    d_cos_rho = (1.0 - np.cos(z)) / nr
    cos_rho = np.cos(z) + (np.arange(nr, dtype=np.float64) + 0.5) * d_cos_rho
    sin_rho = np.sqrt(np.maximum(1.0 - cos_rho * cos_rho, 0.0))
    d_chi = (2.0 * np.pi) / na
    chi = (np.arange(na, dtype=np.float64) + 0.5) * d_chi

    ct, st = np.cos(theta_center_rad), np.sin(theta_center_rad)
    cp, sp = np.cos(phi_center_rad), np.sin(phi_center_rad)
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


class OblateRayCache:
    """Precomputed 2D bilinear ray cache over `(R(theta), psi_e)` with exact radial limit.

    Stores `sin(alpha) / psi_e`, `cos(alpha)`, `jacobian`, and `delay_s` across `n_r` radii
    spanning `[R_pole, R_eq]`, including the escaping oblate inward branch when `oblate=True`.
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
        self.mass_msun = _pos_scalar(mass_msun, "mass_msun")
        self.r_eq_km = _pos_scalar(r_eq_km, "r_eq_km")
        self.spin_hz = float(spin_hz)
        if not np.isfinite(self.spin_hz) or self.spin_hz < 0.0:
            raise ValueError("spin_hz must be finite and non-negative")
        self.oblate = bool(oblate)
        self.r_s_km = schwarzschild_radius_km(mass_msun)

        th_probe = np.linspace(0.0, 0.5 * np.pi, 65)
        surf_p = oblate_surface(mass_msun, r_eq_km, spin_hz, th_probe, oblate)
        self.r_min = float(np.min(surf_p["r_km"]))
        self.r_max = float(np.max(surf_p["r_km"]))
        q_max = float(np.max(np.abs(surf_p["q"])))
        max_inward = float(np.arctan(q_max)) if oblate and q_max > 0.0 else 0.0

        if abs(self.r_max - self.r_min) < 1e-12:
            self.r_grid = np.array([self.r_eq_km], dtype=np.float64)
        else:
            self.r_grid = np.linspace(self.r_min, self.r_max, int(n_r))

        self.n_psi = int(n_psi)
        self.s_grid = np.linspace(0.0, 1.0, self.n_psi)
        self.psi_max_grid = np.zeros(self.r_grid.size, dtype=np.float64)
        self.cos_a_tab = np.zeros((self.r_grid.size, self.n_psi), dtype=np.float64)
        self.sin_over_psi_tab = np.zeros((self.r_grid.size, self.n_psi), dtype=np.float64)
        self.jac_tab = np.zeros((self.r_grid.size, self.n_psi), dtype=np.float64)
        self.dt_tab = np.zeros((self.r_grid.size, self.n_psi), dtype=np.float64)

        for i, r_val in enumerate(self.r_grid):
            tbl = SchwarzschildRayTable(
                self.r_s_km,
                float(r_val),
                self.r_eq_km,
                n_alpha=192,
                max_inward_rad=max_inward,
                r_min_surface_km=self.r_min,
            )
            self.psi_max_grid[i] = tbl.psi_max
            psi_nodes = self.s_grid * tbl.psi_max
            ev = tbl.evaluate(psi_nodes)
            self.cos_a_tab[i] = ev["cos_alpha"]
            self.sin_over_psi_tab[i, 0] = tbl.sqrt_a
            self.sin_over_psi_tab[i, 1:] = ev["sin_alpha"][1:] / psi_nodes[1:]
            self.jac_tab[i] = ev["jacobian"]
            self.dt_tab[i] = ev["delay_s"]

    def evaluate(self, r_km: FloatArray, psi_e_rad: FloatArray) -> dict[str, FloatArray]:
        """Vectorized bilinear lookup with exact small-angle `b -> R * psi_e` limit."""
        r_arr, psi_arr = np.broadcast_arrays(
            np.asarray(r_km, dtype=np.float64), np.asarray(psi_e_rad, dtype=np.float64)
        )
        tol_r = 1e-6 * max(self.r_eq_km, 1.0)
        if np.any(r_arr < self.r_min - tol_r) or np.any(r_arr > self.r_max + tol_r):
            raise ValueError("r_km lies outside OblateRayCache radius range [r_min, r_max]")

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

        cos_a = np.where(vis, np.clip(_bilin(self.cos_a_tab), -1.0, 1.0), 0.0)
        sin_a = np.where(vis, np.clip(psi_arr * _bilin(self.sin_over_psi_tab), 0.0, 1.0), 0.0)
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
    """Compute paired `(flux_no_occ, flux_occ)` bolometric pulse profiles for one circular spot."""
    if not np.isfinite(beam_h) or beam_h < -1.0:
        raise ValueError("beam_h must be finite and >= -1.0 so I'(mu') = 1 + h*mu' >= 0")
    r_s = schwarzschild_radius_km(mass_msun)
    if ray_table is not None:
        if oblate:
            raise ValueError("single-radius ray_table cannot be used with oblate=True")
        if abs(ray_table.r_s_km - r_s) > 1e-8 or abs(ray_table.r_emit_km - r_eq_km) > 1e-8:
            raise ValueError("ray_table parameters do not match (mass_msun, r_eq_km)")
    if oblate_cache is not None:
        if (
            abs(oblate_cache.mass_msun - mass_msun) > 1e-8
            or abs(oblate_cache.r_eq_km - r_eq_km) > 1e-8
            or abs(oblate_cache.spin_hz - spin_hz) > 1e-8
            or oblate_cache.oblate != bool(oblate)
        ):
            raise ValueError("oblate_cache parameters do not match stellar parameters")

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
    ds_prime = gamma * (r_cells * r_cells) * sqrt_1pq2 * domega

    n_ph = int(n_phases)
    phases = np.linspace(0.0, 1.0, n_ph, endpoint=False)
    phi_em_rad = 2.0 * np.pi * (phases + float(phase_shift))

    phi_tot = phi_c[:, None] + phi_em_rad[None, :]
    cos_i, sin_i = np.cos(inc_rad), np.sin(inc_rad)
    cos_t, sin_t = np.cos(theta_c)[:, None], np.sin(theta_c)[:, None]
    cos_p, sin_p = np.cos(phi_tot), np.sin(phi_tot)
    psi_e, sin_psi, _ = _angular_separation_stable(cos_i, sin_i, cos_t, sin_t, cos_p, sin_p)

    n_cells = theta_c.size
    if not oblate:
        tbl = ray_table if ray_table is not None else SchwarzschildRayTable(r_s, r_eq_km, r_eq_km)
        ev = tbl.evaluate(psi_e)
    elif oblate_cache is not None:
        ev = oblate_cache.evaluate(r_cells[:, None], psi_e)
    else:
        cache_loc = OblateRayCache(mass_msun, r_eq_km, spin_hz, oblate=True, n_r=20, n_psi=256)
        ev = cache_loc.evaluate(r_cells[:, None], psi_e)

    vis = ev["visible"]
    cos_a, sin_a, b_km, jac, delay_s = (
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
    intensity = 1.0 + float(beam_h) * mu_prime

    df_no = np.where(
        vis,
        (a_r[:, None] * (delta**4) * intensity * mu_prime * jac) * ds_prime[:, None],
        0.0,
    )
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
            phi_arr = (phases + spin_hz * delay_s[j]) % 1.0
            order = np.argsort(phi_arr)
            pa_s = phi_arr[order]
            pa_ext = np.concatenate(([pa_s[-1] - 1.0], pa_s, [pa_s[0] + 1.0]))
            fno_s = row_no[order]
            fno_ext = np.concatenate(([fno_s[-1]], fno_s, [fno_s[0]]))
            flux_no += np.interp(phases, pa_ext, fno_ext)

            focc_s = row_occ[order]
            focc_ext = np.concatenate(([focc_s[-1]], focc_s, [focc_s[0]]))
            flux_occ += np.interp(phases, pa_ext, focc_ext)

    return {"phases": phases, "flux_no_occ": flux_no, "flux_occ": flux_occ}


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
    """Fast phase-integrated `(F_no_occ, F_occ)` using the exact analytic arrival-phase Jacobian.

    Uses `dPhi_arr / dPhi_em = 1 - beta * cos(xi) = 1 / (gamma * delta)` (from `d(dt)/dpsi = b/c`)
    so phase-integrated flux matches full arrival-phase remapping without finite-difference jumps.
    """
    if not np.isfinite(beam_h) or beam_h < -1.0:
        raise ValueError("beam_h must be finite and >= -1.0")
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
    psi_e, sin_psi, _ = _angular_separation_stable(cos_i, sin_i, cos_t, sin_t, cos_p, sin_p)

    ev = cache.evaluate(r_cells[:, None], psi_e)
    vis = ev["visible"]
    cos_a, sin_a, b_km, jac = ev["cos_alpha"], ev["sin_alpha"], ev["b_km"], ev["jacobian"]

    ratio_sin = np.where(sin_psi > 1e-12, sin_a / np.where(sin_psi > 1e-12, sin_psi, 1.0), 0.0)
    k_dot_theta = cos_t * cos_p * sin_i - sin_t * cos_i
    mu = (cos_a - q_cells[:, None] * (ratio_sin * k_dot_theta)) / sqrt_1pq2[:, None]
    vis = vis & (mu > 0.0)

    cos_xi = -ratio_sin * sin_i * sin_p
    arr_weight = 1.0 - beta[:, None] * cos_xi  # exact dPhi_arr / dPhi_em = 1 / (gamma * delta)
    delta = 1.0 / (gamma[:, None] * arr_weight)
    mu_prime = delta * mu
    intensity = 1.0 + float(beam_h) * mu_prime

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


def trace_schwarzschild_ray(
    r_s_km: float,
    r_emit_km: float,
    theta_emit_rad: float,
    alpha_rad: float,
    r_max_km: float = 60.0,
    n_pts: int = 200,
    bend_sign: float = 1.0,
) -> dict[str, FloatArray]:
    """Trace an outgoing Schwarzschild null geodesic `(r, polar_angle)` from `r_emit` to `r_max`."""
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
    s_max = float(np.sqrt(1.0 - r_em / r_max))
    s_grid = np.linspace(0.0, s_max, int(n_pts))
    r_grid = r_em / (1.0 - s_grid * s_grid)

    sin_a, cos_a = np.sin(al), np.cos(al)
    sin2, cos2 = sin_a * sin_a, cos_a * cos_a
    one_m_u = 1.0 - u
    dpsi = np.zeros(s_grid.size, dtype=np.float64)
    if sin_a > 0.0:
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
