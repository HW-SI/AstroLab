"""3D relativistic intra-binary shock (IBS) geometry, MHD jumps, and synchrotron beaming.

General-purpose colliding-wind / intra-binary shock primitives for spider
millisecond pulsars (black widows and redbacks) and gamma-ray binaries:

- Exact implicit Cantó, Raga & Wilkin (1996, CRW96) thin-shell momentum-balance
  curve ``theta cot(theta) = 1 + beta (theta_1 cot(theta_1) - 1)`` and the
  convention-consistent closed-form CRW96 Eq. (28) approximation (adapted from
  Romani & Sanchez 2016 Section 2 with ``beta_eff = min(beta, 1 / beta)``),
  plus exact stagnation distance ``r_0 / d = 1 / (1 + sqrt(beta))`` and
  asymptotic half-opening angle ``theta_inf(beta)``.
- 3D axisymmetric and Archimedean-spiral Coriolis swept-back IBS surface mesh
  ``ibs_surface_mesh`` with exact facet area elements ``dA``, continuous
  globally-oriented unit normals (strictly masking facets past the tangent
  point with zero incident wind power), downstream flow tangents, incident wind
  obliquity ``delta_1``, separate wind-center nose radius ``r_nose_over_a`` and
  companion occultation radius ``r_companion_over_a``, and equatorial pulsar
  wind distributions ``sin^n(theta)`` (``n = 0, 2, 4`` with exact unit-sphere
  normalisations ``1``, ``3/2``, ``15/8``).
- Komissarov & Lyutikov (2011) oblique transverse-field relativistic MHD shock
  jump conditions ``chi(sigma)``, ``delta_2``, ``Gamma_2`` and Bogovalov et al.
  (2012) slow-cooling tangential acceleration ``Gamma_parallel(dr / r_0)``.
- 2D ``(phase, inclination)`` synchrotron beaming skymaps and 1D orbital X-ray
  light curves with companion geometric eclipsing, supporting both Gaussian
  beaming (Romani & Sanchez 2016 Section 2) and relativistic Doppler boosting
  ``D^(3 + alpha)``.
- Post-shock magnetic field ``B_IBS``, first-principles CGS synchrotron Lorentz
  factor and cooling time ``synchrotron_cooling_exact_cgs`` alongside the
  printed Romani & Sanchez (2016) Section 2 prescription
  ``synchrotron_cooling_scales``, and Roberts et al. (2014) shock-flux scaling.

Coordinate and phase conventions
--------------------------------
Right-handed counter-clockwise orbit (``Omega = +Omega z_hat``): the pulsar lies
at ``(0, 0, 0)``, the companion center at ``(+a, 0, 0)`` moving along ``+y``
(leading hemisphere ``+y``, trailing hemisphere ``-y``), and the companion wind
center at ``(+d, 0, 0)`` with ``d = a - lambda * r_nose``. Coriolis sweep-back
trails clockwise (toward ``-y``) behind the orbital motion around ``(d, 0, 0)``.
Binary phase ``phi_B = 0`` corresponds to companion inferior conjunction
(optical minimum / pulsar radio eclipse), where a fixed inertial observer rotates
clockwise in the co-rotating frame:
``k_hat(phi_B, i) = (sin i cos(2 pi phi_B), -sin i sin(2 pi phi_B), cos i)``
(viewing the trailing ``-y`` face at ``phi_B = 0.25`` and leading ``+y`` face
at ``phi_B = 0.75``).

References
----------
- Cantó, Raga & Wilkin (1996), ApJ 469, 729
- Parkin & Pittard (2008), MNRAS 388, 1047
- Komissarov & Lyutikov (2011), MNRAS 414, 2017
- Bogovalov et al. (2012), MNRAS 419, 4326
- Roberts et al. (2014), AN 335, 313 (arXiv:1402.5507)
- Romani & Sanchez (2016), ApJ 828, 7 (arXiv:1606.03518)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy import constants as const
from astropy import units as u
from scipy.optimize import brentq

__all__ = [
    "C_CGS",
    "E_CHARGE_ESU",
    "M_E_CGS",
    "SIGMA_T_CGS",
    "KEV_TO_HZ",
    "IBSProfile",
    "IBSSurfaceMesh",
    "MHDJumpState",
    "crw96_stagnation_radius",
    "crw96_asymptotic_angle",
    "crw96_shock_curve",
    "equatorial_wind_factor",
    "komissarov_lyutikov_jump",
    "bogovalov_tangential_gamma",
    "observer_direction",
    "ibs_surface_mesh",
    "ibs_synchrotron_skymap",
    "ibs_xray_light_curve",
    "post_shock_magnetic_field_g",
    "synchrotron_cooling_exact_cgs",
    "synchrotron_cooling_scales",
    "roberts_shock_flux_proxy",
]

C_CGS: float = float(const.c.to_value(u.cm / u.s))
E_CHARGE_ESU: float = float(const.e.esu.value)
M_E_CGS: float = float(const.m_e.to_value(u.g))
SIGMA_T_CGS: float = float(const.sigma_T.to_value(u.cm**2))
KEV_TO_HZ: float = float((1.0 * u.keV / const.h).to_value(u.Hz))


@dataclass(frozen=True)
class IBSProfile:
    """1D axisymmetric colliding-wind contact-discontinuity profile."""

    theta_rad: np.ndarray
    theta1_rad: np.ndarray
    radius_over_d: np.ndarray
    beta: float
    stagnation_over_d: float
    asymptotic_theta_rad: float
    method: str


@dataclass(frozen=True)
class MHDJumpState:
    """Komissarov & Lyutikov (2011) oblique relativistic MHD shock jump state."""

    sigma: float
    chi: float
    delta1_rad: np.ndarray
    delta2_rad: np.ndarray
    gamma2: np.ndarray
    small_angle_delta2: bool


@dataclass(frozen=True)
class IBSSurfaceMesh:
    """3D thin-shell IBS surface mesh with local kinematics and wind flux."""

    positions: np.ndarray  # (N_theta, N_phi, 3) in units of orbital separation a
    normals: np.ndarray  # (N_theta, N_phi, 3) unit normal pointing toward pulsar
    tangents: np.ndarray  # (N_theta, N_phi, 3) unit downstream tangent along shock
    area: np.ndarray  # (N_theta, N_phi) surface element dA in units of a^2
    theta_grid: np.ndarray  # (N_theta, N_phi)
    phi_grid: np.ndarray  # (N_theta, N_phi)
    r_from_pulsar: np.ndarray  # (N_theta, N_phi) in units of a
    delta1_rad: np.ndarray  # (N_theta, N_phi) incident wind grazing angle (0, pi/2]
    delta2_rad: np.ndarray  # (N_theta, N_phi) post-shock grazing angle
    gamma2: np.ndarray  # (N_theta, N_phi) prompt post-shock Lorentz factor
    gamma_parallel: np.ndarray  # (N_theta, N_phi) Bogovalov tangential Lorentz factor
    wind_flux_incident: np.ndarray  # (N_theta, N_phi) dimensionless pulsar wind flux per unit area
    prompt_dir: np.ndarray  # (N_theta, N_phi, 3) immediate post-shock flow unit vector
    backside_masked: np.ndarray  # (N_theta, N_phi) bool: True if past tangent or shadowed
    past_tangent_masked: np.ndarray  # (N_theta, N_phi) bool: True if wind hits backside
    beta: float
    v_rel: float
    sigma: float
    d_over_a: float
    r_companion_over_a: float
    r_nose_over_a: float
    sweep_angle_mode: str


def _as_positive_float(name: str, value: float) -> float:
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return val


def crw96_stagnation_radius(beta: float) -> float:
    """Dimensionless pulsar-to-apex standoff distance ``r_0 / d = 1 / (1 + sqrt(beta))``."""
    b = _as_positive_float("beta", beta)
    return float(1.0 / (1.0 + np.sqrt(b)))


def crw96_asymptotic_angle(beta: float) -> float:
    """Exact asymptotic shock half-opening angle ``theta_inf(beta)`` from the pulsar (rad).

    Uses ``beta = (Mdot_W v_W c) / Edot`` so ``theta_inf < pi/2`` when the
    pulsar wind dominates (``beta < 1``, shock wraps companion) and
    ``theta_inf > pi/2`` when the companion wind dominates (``beta > 1``, shock
    wraps pulsar), with ``theta_inf(1) = pi / 2``.
    """
    b = _as_positive_float("beta", beta)
    if abs(b - 1.0) < 1.0e-12:
        return 0.5 * np.pi

    def residual(th: float) -> float:
        # Exact CRW96 boundary condition at infinity (theta_c = pi - theta):
        # theta cot(theta) = 1 + beta * ((pi - theta) cot(pi - theta) - 1)
        return (b * np.pi + (1.0 - b) * th) * np.cos(th) - (1.0 - b) * np.sin(th)

    return float(brentq(residual, 1.0e-12, np.pi - 1.0e-12, xtol=1.0e-14))


def crw96_shock_curve(
    beta: float,
    *,
    n_theta: int = 120,
    max_theta_frac: float = 0.92,
    method: str = "exact",
) -> IBSProfile:
    """Compute the axisymmetric colliding-wind shock curve ``r(theta) / d`` from the pulsar.

    Uses the standard spider-pulsar convention ``beta = (Mdot_W v_W c) / Edot``
    so that for ``beta < 1`` the pulsar wind dominates and the shock wraps around
    the companion (apex ``r_0 / d = 1 / (1 + sqrt(beta)) > 0.5``), whereas for
    ``beta > 1`` the companion wind dominates and the shock wraps around the
    pulsar (``r_0 / d < 0.5``).

    Parameters
    ----------
    method:
        ``"exact"`` solves the exact CRW96 implicit equation
        ``theta cot(theta) = 1 + beta (theta_1 cot(theta_1) - 1)`` for each
        companion angle ``theta_1`` (or pulsar angle ``theta``);
        ``"rs16_approx"`` evaluates the CRW96 Eq. (28) closed-form algebraic
        approximation (applied in Romani & Sanchez 2016 Section 2).
    """
    b = _as_positive_float("beta", beta)
    if n_theta < 5:
        raise ValueError("n_theta must be >= 5.")
    if not (0.05 < max_theta_frac < 0.999):
        raise ValueError("max_theta_frac must lie in (0.05, 0.999).")
    if method not in ("exact", "rs16_approx"):
        raise ValueError("method must be 'exact' or 'rs16_approx'.")

    r0 = crw96_stagnation_radius(b)
    theta_inf = crw96_asymptotic_angle(b)

    if abs(b - 1.0) < 1.0e-12:
        theta = np.linspace(1.0e-4, max_theta_frac * 0.5 * np.pi, n_theta)
        theta1 = theta.copy()
        r_over_d = 0.5 / np.cos(theta)
        return IBSProfile(theta, theta1, r_over_d, b, r0, 0.5 * np.pi, method)

    if method == "exact":
        # Parameterize uniformly in the companion angle theta_1 in (0, pi - theta_inf)
        # when beta < 1, or in pulsar angle theta in (0, theta_inf) when beta > 1,
        # so resolution is smooth near both apex and asymptotic wing!
        theta1_max = max_theta_frac * (np.pi - theta_inf)
        theta_max = max_theta_frac * theta_inf
        if b < 1.0:
            theta1 = np.linspace(1.0e-4, theta1_max, n_theta)
            theta = np.empty_like(theta1)
            for i, t1 in enumerate(theta1):
                rhs = 1.0 + b * (t1 / np.tan(t1) - 1.0)
                # Solve t * cot(t) = rhs on (0, pi)
                theta[i] = brentq(
                    lambda t: t * np.cos(t) - rhs * np.sin(t),
                    1.0e-12,
                    np.pi - 1.0e-12,
                    xtol=1.0e-13,
                )
        else:
            theta = np.linspace(1.0e-4, theta_max, n_theta)
            theta1 = np.empty_like(theta)
            inv_b = 1.0 / b
            for i, th in enumerate(theta):
                rhs = 1.0 + inv_b * (th / np.tan(th) - 1.0)
                theta1[i] = brentq(
                    lambda t1: t1 * np.cos(t1) - rhs * np.sin(t1),
                    1.0e-12,
                    np.pi - 1.0e-12,
                    xtol=1.0e-13,
                )
        r_over_d = np.sin(theta1) / np.sin(theta + theta1)
        return IBSProfile(theta, theta1, r_over_d, b, r0, theta_inf, method)

    # Closed-form CRW96 Eq. (28) algebraic approximation (Romani & Sanchez 2016 L189)
    # applied with beta_eff = min(beta, 1/beta) <= 1 so the smaller angle is approximated cleanly.
    if b < 1.0:
        theta1 = np.linspace(1.0e-4, max_theta_frac * (np.pi - theta_inf), n_theta)
        arg = 1.0 + 0.8 * b * (1.0 - theta1 / np.tan(theta1))
        theta = np.sqrt(7.5 * (np.sqrt(np.maximum(arg, 1.0)) - 1.0))
        # Ensure theta + theta1 stays strictly < pi
        valid = (theta + theta1) < (np.pi - 1.0e-4)
        theta, theta1 = theta[valid], theta1[valid]
    else:
        inv_b = 1.0 / b
        theta = np.linspace(1.0e-4, max_theta_frac * theta_inf, n_theta)
        arg = 1.0 + 0.8 * inv_b * (1.0 - theta / np.tan(theta))
        theta1 = np.sqrt(7.5 * (np.sqrt(np.maximum(arg, 1.0)) - 1.0))
        valid = (theta + theta1) < (np.pi - 1.0e-4)
        theta, theta1 = theta[valid], theta1[valid]
    r_over_d = np.sin(theta1) / np.sin(theta + theta1)
    return IBSProfile(theta, theta1, r_over_d, b, r0, theta_inf, method)


def equatorial_wind_factor(
    polar_angle_rad: float | np.ndarray,
    *,
    power: int = 2,
    rs16_prefactor: bool = False,
) -> np.ndarray:
    """Dimensionless pulsar wind angular distribution ``W(theta_p)`` normalised to unit sphere mean.

    ``polar_angle_rad`` is the polar angle from the pulsar spin axis (``+z``),
    so ``polar_angle_rad = pi / 2`` in the orbital plane.
    Exact unit-sphere normalisations:
    - ``power = 0`` (isotropic): ``1``
    - ``power = 2`` (equatorial): ``(3 / 2) sin^2(theta_p)``
    - ``power = 4`` (oblique rotator, Tchekhovskoy+13): ``(15 / 8) sin^4(theta_p)``
    Setting ``rs16_prefactor=True`` with ``power=2`` reproduces the factor-of-2
    larger ``3 sin^2(theta_p)`` printed in Romani & Sanchez (2016) Section 2.
    """
    th = np.asarray(polar_angle_rad, dtype=float)
    if not np.all(np.isfinite(th)):
        raise ValueError("polar_angle_rad must be finite.")
    s = np.sin(th)
    if power == 0:
        return np.ones_like(s)
    if power == 2:
        pref = 3.0 if rs16_prefactor else 1.5
        return pref * (s**2)
    if power == 4:
        return 1.875 * (s**4)
    raise ValueError("power must be 0, 2, or 4.")


def komissarov_lyutikov_jump(
    delta1_rad: float | np.ndarray,
    *,
    sigma: float = 1.0,
    small_angle_delta2: bool = False,
) -> MHDJumpState:
    """Oblique transverse-field relativistic MHD shock jump (Komissarov & Lyutikov 2011).

    Computes ``chi(sigma) = [1 + 2 sigma + sqrt(16 sigma^2 + 16 sigma + 1)] / (6 + 6 sigma)``,
    post-shock obliquity ``tan(delta_2) = chi * tan(delta_1)`` (or
    ``arctan(chi * delta_1)`` when ``small_angle_delta2=True`` to compare with
    Romani & Sanchez 2016 L209), and bulk Lorentz factor
    ``Gamma_2 = (1 - chi^2)^(-1/2) / sin(delta_1)``.
    """
    sig = float(sigma)
    if not np.isfinite(sig) or sig < 0.0:
        raise ValueError("sigma must be finite and non-negative.")
    d1 = np.asarray(delta1_rad, dtype=float)
    if not np.all(np.isfinite(d1)) or np.any(d1 <= 0.0) or np.any(d1 > 0.5 * np.pi + 1e-12):
        raise ValueError("delta1_rad must lie strictly in (0, pi/2].")
    d1_safe = np.minimum(d1, 0.5 * np.pi)
    chi = float(
        (1.0 + 2.0 * sig + np.sqrt(16.0 * sig * sig + 16.0 * sig + 1.0)) / (6.0 + 6.0 * sig)
    )
    if small_angle_delta2:
        d2 = np.arctan(chi * d1_safe)
    else:
        # At d1 = pi/2 (normal shock), tan(d1) -> inf => d2 = pi/2
        d2 = np.where(
            d1_safe >= 0.5 * np.pi - 1.0e-12, 0.5 * np.pi, np.arctan(chi * np.tan(d1_safe))
        )
    gamma2 = (1.0 / np.sqrt(1.0 - chi * chi)) / np.sin(d1_safe)
    return MHDJumpState(
        sigma=sig,
        chi=chi,
        delta1_rad=np.asarray(d1_safe, dtype=float),
        delta2_rad=np.asarray(d2, dtype=float),
        gamma2=np.asarray(gamma2, dtype=float),
        small_angle_delta2=small_angle_delta2,
    )


def bogovalov_tangential_gamma(
    dr_over_r0: float | np.ndarray,
    *,
    gamma_nose: float = 1.2,
) -> np.ndarray:
    """Slow-cooling downstream bulk Lorentz factor ``Gamma_parallel = gamma_nose * (1 + dr / r_0)``.

    Implements the Bogovalov et al. (2012) approximation in Romani & Sanchez
    (2016) Section 2.
    """
    ratio = np.asarray(dr_over_r0, dtype=float)
    if not np.all(np.isfinite(ratio)) or np.any(ratio < 0.0):
        raise ValueError("dr_over_r0 must be finite and non-negative.")
    g0 = float(gamma_nose)
    if not np.isfinite(g0) or g0 < 1.0:
        raise ValueError("gamma_nose must be >= 1.0.")
    return np.asarray(g0 * (1.0 + ratio), dtype=float)


def observer_direction(
    phase: float | np.ndarray,
    inclination_rad: float | np.ndarray,
) -> np.ndarray:
    """Unit observer line-of-sight vector ``k_hat(phi_B, i)`` in the co-rotating binary frame.

    For a right-handed counter-clockwise binary orbit (``Omega = +Omega z_hat``,
    pulsar at ``(0, 0, 0)``, companion at ``(+a, 0, 0)`` moving along ``+y``),
    a fixed inertial observer rotates clockwise in the co-rotating frame:
    ``k_hat = (sin i cos(2 pi phi_B), -sin i sin(2 pi phi_B), cos i)``.
    At ``phase = 0`` (companion inferior conjunction / optical minimum),
    ``k_hat = (+sin i, 0, cos i)``; at ``phase = 0.25``, ``k_hat = (0, -sin i, cos i)``
    (observer views the trailing ``-y`` face of the receding companion); at
    ``phase = 0.50``, ``k_hat = (-sin i, 0, cos i)`` (optical maximum); and at
    ``phase = 0.75``, ``k_hat = (0, +sin i, cos i)`` (observer views the leading
    ``+y`` face of the approaching companion).
    """
    ph = np.asarray(phase, dtype=float)
    inc = np.asarray(inclination_rad, dtype=float)
    if not (np.all(np.isfinite(ph)) and np.all(np.isfinite(inc))):
        raise ValueError("phase and inclination_rad must be finite.")
    ph_b, inc_b = np.broadcast_arrays(ph, inc)
    ang = 2.0 * np.pi * ph_b
    si = np.sin(inc_b)
    return np.stack([si * np.cos(ang), -si * np.sin(ang), np.cos(inc_b)], axis=-1)


def ibs_surface_mesh(
    beta: float,
    v_rel: float,
    *,
    n_theta: int = 48,
    n_phi: int = 64,
    sigma: float = 1.0,
    wind_power: int = 2,
    lambda_shift: float = 0.7,
    r_companion_over_a: float = 0.20,
    r_nose_over_a: float | None = None,
    max_r_over_a: float = 1.25,
    max_theta_frac: float = 0.90,
    curve_method: str = "exact",
    sweep_angle_mode: str = "rs16_printed",
) -> IBSSurfaceMesh:
    """Build a 3D Archimedean-spiral swept-back IBS surface mesh in units of separation ``a``.

    Parameters
    ----------
    beta:
        Wind momentum flux ratio ``Mdot_W v_W c / Edot``.
    v_rel:
        Ratio of companion wind velocity to orbital velocity ``v_W / v_orb``
        (use ``np.inf`` for zero orbital sweep-back).
    lambda_shift:
        Companion wind origin shift toward L1 in units of nose radius
        (``d / a = 1 - lambda_shift * r_nose_over_a``).
    r_companion_over_a:
        Companion spherical occultation radius ``R_occ / a`` used for companion
        ray shadowing and X-ray eclipses.
    r_nose_over_a:
        Companion sub-pulsar nose radius ``r_C(0) / a`` used for the ``lambda_shift``
        wind-origin offset (Romani & Sanchez 2016 Section 2). Defaults to
        ``r_companion_over_a`` when omitted.
    max_r_over_a:
        Pre-sweep radial extent truncation ``r_unswept / a <= max_r_over_a``
        (strictly finite and positive).
    sweep_angle_mode:
        ``"rs16_printed"`` applies clockwise rotation angle
        ``alpha = r_c / (2 pi d v_Rel)`` (the literal formula printed in
        Romani & Sanchez 2016 Section 2); ``"kinematic_radians"`` applies the
        travel-time radian lag ``alpha = (r_c - r_c_nose) / v_Rel`` anchored at
        the shock apex.
    """
    b = _as_positive_float("beta", beta)
    vr = float(v_rel)
    if np.isnan(vr) or vr <= 0.0:
        raise ValueError("v_rel must be strictly positive (or +inf).")
    rc = float(r_companion_over_a)
    if not np.isfinite(rc) or rc < 0.0 or rc >= 0.8:
        raise ValueError("r_companion_over_a must lie in [0, 0.8).")
    rn = rc if r_nose_over_a is None else float(r_nose_over_a)
    if not np.isfinite(rn) or rn < 0.0 or rn >= 0.8:
        raise ValueError("r_nose_over_a must lie in [0, 0.8).")
    lam = float(lambda_shift)
    if not np.isfinite(lam) or lam < 0.0 or lam > 1.0:
        raise ValueError("lambda_shift must lie in [0, 1].")
    rmax = _as_positive_float("max_r_over_a", max_r_over_a)
    if int(n_phi) < 4:
        raise ValueError("n_phi must be >= 4 so azimuthal central differences are non-degenerate.")
    if sweep_angle_mode not in ("rs16_printed", "kinematic_radians"):
        raise ValueError("sweep_angle_mode must be 'rs16_printed' or 'kinematic_radians'.")
    d_over_a = 1.0 - lam * rn

    prof = crw96_shock_curve(b, n_theta=n_theta, max_theta_frac=max_theta_frac, method=curve_method)
    r_a = prof.radius_over_d * d_over_a
    keep = r_a <= rmax
    if int(np.sum(keep)) < 4:
        raise ValueError(
            f"max_r_over_a={rmax} excludes the shock apex (r0/a={r_a[0]:.3f}); "
            "increase max_r_over_a."
        )
    th_1d = prof.theta_rad[keep]
    r_1d = r_a[keep]
    nt = th_1d.size

    phi_1d = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    th_g, phi_g = np.meshgrid(th_1d, phi_1d, indexing="ij")
    r_g = np.broadcast_to(r_1d[:, None], (nt, n_phi))

    # Axisymmetric coordinates around binary axis (+x from pulsar to companion)
    x0 = r_g * np.cos(th_g)
    y0 = r_g * np.sin(th_g) * np.cos(phi_g)
    z0 = r_g * np.sin(th_g) * np.sin(phi_g)

    # Coriolis Archimedean spiral sweep-back in the right-handed counter-clockwise orbit:
    # Companion moves along +y, so the shock trails CLOCKWISE (-alpha) toward -y around (d, 0, 0).
    dx0 = x0 - d_over_a
    rc_dist = np.sqrt(dx0 * dx0 + y0 * y0 + z0 * z0)
    rc_nose = float(np.min(rc_dist[0]))
    if np.isinf(vr):
        alpha = np.zeros_like(r_g)
    elif sweep_angle_mode == "rs16_printed":
        alpha = rc_dist / (2.0 * np.pi * d_over_a * vr)
    else:
        alpha = np.maximum(rc_dist - rc_nose, 0.0) / vr
    ca, sa = np.cos(alpha), np.sin(alpha)
    # Clockwise rotation by angle +alpha: (dx', y') = (dx cos a + y sin a, -dx sin a + y cos a)
    xs = d_over_a + dx0 * ca + y0 * sa
    ys = -dx0 * sa + y0 * ca
    zs = z0
    pos = np.stack([xs, ys, zs], axis=-1)

    # Numerical surface derivatives dR/dtheta and dR/dphi for exact area, normals, tangents
    dth = np.gradient(th_1d)
    dph = 2.0 * np.pi / n_phi
    dpos_dth = np.gradient(pos, th_1d, axis=0)
    dpos_dph = (np.roll(pos, -1, axis=1) - np.roll(pos, 1, axis=1)) / (2.0 * dph)

    cross = np.cross(dpos_dth, dpos_dph)
    cross_norm = np.linalg.norm(cross, axis=-1)
    area = cross_norm * dth[:, None] * dph

    # Orient continuous surface normal GLOBALLY from the shock nose (theta -> 0) so
    # n_hat . r_hat_p < 0 at the apex, preserving the sign change past the tangent point!
    n_hat = cross / np.maximum(cross_norm[..., None], 1.0e-15)
    r_from_p = np.linalg.norm(pos, axis=-1)
    r_hat_p = pos / np.maximum(r_from_p[..., None], 1.0e-15)
    nose_dot = float(np.mean(np.sum(n_hat[0] * r_hat_p[0], axis=-1)))
    if nose_dot > 0.0:
        n_hat = -n_hat

    # Unit downstream flow tangent (along increasing theta)
    t_norm = np.linalg.norm(dpos_dth, axis=-1)
    t_hat = dpos_dth / np.maximum(t_norm[..., None], 1.0e-15)

    # Signed incident pulsar-wind projection: positive only on the pulsar-facing front side.
    # Enforce monotonic first-tangent truncation along each azimuth (RS16 ms_v1.tex L357-361):
    # once a swept-back streamline crosses raw_sin_d1 <= 0, all further downstream facets
    # remain masked (zero incident wind power, preventing unphysical tail re-illumination).
    raw_sin_d1 = -np.sum(r_hat_p * n_hat, axis=-1)
    past_tangent = np.logical_or.accumulate(raw_sin_d1 <= 0.0, axis=0)
    sin_d1_pos = np.clip(np.where(past_tangent, 1.0e-4, raw_sin_d1), 1.0e-4, 1.0)
    delta1 = np.arcsin(sin_d1_pos)
    jump = komissarov_lyutikov_jump(delta1, sigma=sigma)

    proj_t = r_hat_p - np.sum(r_hat_p * n_hat, axis=-1, keepdims=True) * n_hat
    proj_norm = np.linalg.norm(proj_t, axis=-1, keepdims=True)
    t_flow = np.where(proj_norm > 1.0e-8, proj_t / np.maximum(proj_norm, 1.0e-8), t_hat)
    prompt_dir = (
        np.cos(jump.delta2_rad)[..., None] * t_flow - np.sin(jump.delta2_rad)[..., None] * n_hat
    )
    prompt_dir /= np.maximum(np.linalg.norm(prompt_dir, axis=-1, keepdims=True), 1.0e-15)

    # Bogovalov et al. (2012) slow-cooling Gamma_parallel = 1.2 * (1 + dr / r_0)
    # Anchored at the actual swept shock apex (row 0) so Gamma_parallel(apex) == 1.2 exactly!
    r0_p = prof.stagnation_over_d * d_over_a
    r0_c = (1.0 - prof.stagnation_over_d) * d_over_a
    r0_weak = min(r0_p, r0_c)
    if b <= 1.0:
        r_apex_strong = float(np.mean(r_from_p[0]))
        dr = np.maximum(r_from_p - r_apex_strong, 0.0)
    else:
        c_pos = np.array([d_over_a, 0.0, 0.0])
        r_from_c = np.linalg.norm(pos - c_pos, axis=-1)
        r_apex_strong = float(np.mean(r_from_c[0]))
        dr = np.maximum(r_from_c - r_apex_strong, 0.0)
    gamma_par = bogovalov_tangential_gamma(dr / max(r0_weak, 1.0e-6))

    # Companion sphere shadowing from pulsar (0, 0, 0) to each facet
    t_proj = r_hat_p[..., 0]
    d2_perp = (
        (1.0 - t_proj * r_hat_p[..., 0]) ** 2
        + (t_proj * r_hat_p[..., 1]) ** 2
        + (t_proj * r_hat_p[..., 2]) ** 2
    )
    t_hit = t_proj - np.sqrt(np.maximum(rc * rc - d2_perp, 0.0))
    comp_shadow = (rc > 0.0) & (d2_perp < rc * rc) & (t_proj > 0.0) & (t_hit < r_from_p - 1.0e-5)
    backside = past_tangent | comp_shadow

    # Incident pulsar wind flux per unit shock area (strictly 0 on masked/backside facets!)
    polar_p = np.arccos(np.clip(pos[..., 2] / np.maximum(r_from_p, 1.0e-15), -1.0, 1.0))
    w_ang = equatorial_wind_factor(polar_p, power=wind_power)
    wind_flux = np.where(backside, 0.0, (w_ang / np.maximum(r_from_p**2, 1.0e-12)) * raw_sin_d1)

    return IBSSurfaceMesh(
        positions=pos,
        normals=n_hat,
        tangents=t_hat,
        area=area,
        theta_grid=th_g,
        phi_grid=phi_g,
        r_from_pulsar=r_from_p,
        delta1_rad=delta1,
        delta2_rad=jump.delta2_rad,
        gamma2=jump.gamma2,
        gamma_parallel=gamma_par,
        wind_flux_incident=wind_flux,
        prompt_dir=prompt_dir,
        backside_masked=backside,
        past_tangent_masked=past_tangent,
        beta=b,
        v_rel=vr,
        sigma=sigma,
        d_over_a=d_over_a,
        r_companion_over_a=rc,
        r_nose_over_a=rn,
        sweep_angle_mode=sweep_angle_mode,
    )


def _companion_eclipse_mask(
    facet_pos: np.ndarray,
    k_hat: np.ndarray,
    r_companion_over_a: float,
) -> np.ndarray:
    """Boolean mask (True = visible, False = eclipsed) for facets viewed along ``k_hat``.

    ``facet_pos`` has shape ``(M, 3)``; ``k_hat`` has shape ``(K, 3)``.
    Returns shape ``(K, M)``.
    """
    if r_companion_over_a <= 0.0:
        return np.ones((k_hat.shape[0], facet_pos.shape[0]), dtype=bool)
    # Vector from facet to companion center (1, 0, 0): u = C - P
    u_vec = np.array([1.0, 0.0, 0.0])[None, :] - facet_pos  # (M, 3)
    # Ray P + t * k_hat (t > 0) hits sphere of radius R_c around C iff
    # t_closest = u . k_hat > 0 and |u|^2 - (u . k_hat)^2 < R_c^2
    u_dot_k = k_hat @ u_vec.T  # (K, M)
    u_sq = np.sum(u_vec * u_vec, axis=-1)[None, :]  # (1, M)
    b_sq = u_sq - u_dot_k * u_dot_k
    eclipsed = (u_dot_k > 0.0) & (b_sq < r_companion_over_a * r_companion_over_a)
    return ~eclipsed


def ibs_synchrotron_skymap(
    mesh: IBSSurfaceMesh,
    phases: np.ndarray,
    inclinations_rad: np.ndarray,
    *,
    emission_mode: str = "slow_cooling",
    beaming_model: str = "gaussian",
    spectral_index_alpha: float = 0.5,
    include_eclipse: bool = True,
) -> np.ndarray:
    """Synthesize 2D ``(len(inclinations_rad), len(phases))`` IBS synchrotron skymap.

    Parameters
    ----------
    emission_mode:
        ``"slow_cooling"`` beams along the downstream shock tangent with
        Bogovalov ``Gamma_parallel`` (Romani & Sanchez 2016 Fig. 2 & Fig. 6);
        ``"prompt"`` beams along ``prompt_dir`` with ``Gamma_2``.
    beaming_model:
        ``"gaussian"`` uses the Romani & Sanchez (2016) Gaussian beam of width
        ``sigma_r = 1 / Gamma`` around the flow vector (normalised so peak
        scales as ``Gamma^2`` per unit solid angle);
        ``"doppler"`` uses relativistic Doppler boosting ``D^(3 + alpha)`` with
        ``D = [Gamma (1 - beta_flow cos theta)]^-1``.
    """
    ph = np.asarray(phases, dtype=float)
    inc = np.asarray(inclinations_rad, dtype=float)
    if ph.ndim != 1 or inc.ndim != 1:
        raise ValueError("phases and inclinations_rad must be 1D arrays.")
    if emission_mode not in ("slow_cooling", "prompt"):
        raise ValueError("emission_mode must be 'slow_cooling' or 'prompt'.")
    if beaming_model not in ("gaussian", "doppler"):
        raise ValueError("beaming_model must be 'gaussian' or 'doppler'.")
    alpha_val = float(spectral_index_alpha)
    if not np.isfinite(alpha_val):
        raise ValueError("spectral_index_alpha must be strictly finite.")

    active = ~mesh.backside_masked
    pos_m = mesh.positions[active]  # (M, 3)
    if emission_mode == "slow_cooling":
        dir_m = mesh.tangents[active]
        gam_m = mesh.gamma_parallel[active]
        # Surface brightness scaled by incident wind power per unit area * dA
        weight_m = mesh.wind_flux_incident[active] * mesh.area[active]
    else:
        dir_m = mesh.prompt_dir[active]
        gam_m = mesh.gamma2[active]
        weight_m = (mesh.wind_flux_incident[active] / gam_m) * mesh.area[active]

    beta_flow = np.sqrt(np.maximum(1.0 - 1.0 / (gam_m * gam_m), 0.0))

    # Build (N_inc * N_ph, 3) observer vectors
    inc_g, ph_g = np.meshgrid(inc, ph, indexing="ij")
    k_all = observer_direction(ph_g.ravel(), inc_g.ravel())  # (K, 3)

    # Process in chunks to keep memory tiny even on fine skymaps
    flux_flat = np.empty(k_all.shape[0], dtype=float)
    chunk = 256
    for start in range(0, k_all.shape[0], chunk):
        k_sub = k_all[start : start + chunk]
        cos_ang = np.clip(k_sub @ dir_m.T, -1.0, 1.0)
        if beaming_model == "gaussian":
            ang = np.arccos(cos_ang)
            sig_r = 1.0 / gam_m[None, :]
            beam = (gam_m[None, :] ** 2) * np.exp(-0.5 * (ang / sig_r) ** 2)
        else:
            doppler = 1.0 / (gam_m[None, :] * (1.0 - beta_flow[None, :] * cos_ang))
            beam = doppler ** (3.0 + float(spectral_index_alpha))
        if include_eclipse and mesh.r_companion_over_a > 0.0:
            vis = _companion_eclipse_mask(pos_m, k_sub, mesh.r_companion_over_a)
            beam = beam * vis
        flux_flat[start : start + chunk] = beam @ weight_m

    return flux_flat.reshape(inc.size, ph.size)


def ibs_xray_light_curve(
    mesh: IBSSurfaceMesh,
    phases: np.ndarray,
    inclination_rad: float,
    *,
    emission_mode: str = "slow_cooling",
    beaming_model: str = "gaussian",
    spectral_index_alpha: float = 0.5,
    include_eclipse: bool = True,
) -> np.ndarray:
    """1D orbital IBS synchrotron X-ray light curve at fixed inclination ``inclination_rad``."""
    skymap = ibs_synchrotron_skymap(
        mesh,
        np.asarray(phases, dtype=float),
        np.array([float(inclination_rad)]),
        emission_mode=emission_mode,
        beaming_model=beaming_model,
        spectral_index_alpha=spectral_index_alpha,
        include_eclipse=include_eclipse,
    )
    return skymap[0]


def post_shock_magnetic_field_g(
    b_surface_g: float | np.ndarray,
    spin_period_s: float | np.ndarray,
    shock_radius_cm: float | np.ndarray,
    *,
    r_ns_cm: float = 1.0e6,
) -> np.ndarray:
    """Post-shock toroidal pulsar-wind magnetic field ``B_IBS = 4 B_P (2 pi / (c P))^2 R_NS^3 / r``.

    Implements Romani & Sanchez (2016) Section 2 (gives ``~19.5 G`` for
    ``B_P = 1e8 G, P = 3 ms, r = 1e11 cm, R_NS = 10 km``).
    """
    bp = np.asarray(b_surface_g, dtype=float)
    ps = np.asarray(spin_period_s, dtype=float)
    rcm = np.asarray(shock_radius_cm, dtype=float)
    if (
        not (np.all(np.isfinite(bp)) and np.all(np.isfinite(ps)) and np.all(np.isfinite(rcm)))
        or not np.isfinite(r_ns_cm)
        or np.any(bp <= 0.0)
        or np.any(ps <= 0.0)
        or np.any(rcm <= 0.0)
        or r_ns_cm <= 0.0
    ):
        raise ValueError("All inputs must be finite and strictly positive.")
    return np.asarray(
        4.0 * bp * ((2.0 * np.pi / (C_CGS * ps)) ** 2) * (r_ns_cm**3) / rcm, dtype=float
    )


def synchrotron_cooling_exact_cgs(
    energy_kev: float | np.ndarray,
    b_ibs_g: float | np.ndarray,
    *,
    pitch_angle_mode: str = "isotropic",
    doppler_factor: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """First-principles CGS synchrotron Lorentz factor ``gamma`` and cooling time ``t_syn (s)``.

    Uses critical synchrotron frequency ``nu_c = (3 e B / (4 pi m_e c)) * gamma^2``
    (in the comoving frame ``E' = E / doppler_factor``) and radiative cooling time
    ``t_syn = gamma m_e c^2 / P_syn`` where:
    - ``pitch_angle_mode == "isotropic"``: pitch-angle-averaged
      ``P_syn = (4/3) sigma_T c gamma^2 (B^2 / 8 pi)`` giving
      ``t_syn = 6 pi m_e c / (sigma_T B^2 gamma)`` (``37.38 s`` at ``1 keV, 19.52 G``);
    - ``pitch_angle_mode == "perpendicular"``: ``sin(alpha) = 1`` giving
      ``P_syn = 2 sigma_T c gamma^2 (B^2 / 8 pi)`` and ``t_syn = 4 pi m_e c / (sigma_T B^2 gamma)``
      (``24.92 s`` at ``1 keV, 19.52 G``).
    """
    e_k = np.asarray(energy_kev, dtype=float)
    b_g = np.asarray(b_ibs_g, dtype=float)
    d_fac = float(doppler_factor)
    if (
        not (np.all(np.isfinite(e_k)) and np.all(np.isfinite(b_g)) and np.isfinite(d_fac))
        or np.any(e_k <= 0.0)
        or np.any(b_g <= 0.0)
        or d_fac <= 0.0
    ):
        raise ValueError("energy_kev, b_ibs_g, and doppler_factor must be finite and positive.")
    if pitch_angle_mode not in ("isotropic", "perpendicular"):
        raise ValueError("pitch_angle_mode must be 'isotropic' or 'perpendicular'.")

    nu_comoving = (e_k / d_fac) * KEV_TO_HZ
    nu_coef = (3.0 * E_CHARGE_ESU) / (4.0 * np.pi * M_E_CGS * C_CGS)
    gamma_e = np.sqrt(nu_comoving / (nu_coef * b_g))
    pref = 6.0 if pitch_angle_mode == "isotropic" else 4.0
    t_syn_comoving = (pref * np.pi * M_E_CGS * C_CGS) / (SIGMA_T_CGS * (b_g**2) * gamma_e)
    return np.asarray(gamma_e, dtype=float), np.asarray(t_syn_comoving / d_fac, dtype=float)


def synchrotron_cooling_scales(
    energy_kev: float | np.ndarray,
    b_ibs_g: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Romani & Sanchez (2016) Section 2 printed synchrotron scaling prescription.

    Evaluates the literal printed equations ``gamma = 5e4 (E_keV / B_IBS)^(1/2)``
    and ``tau_cool = 30 E_keV^(-1/2) B_IBS^(-3/2) s`` for paper comparison.
    Note: these printed coefficients differ by ~5x in ``gamma`` and ~100x in
    ``tau_cool`` from first-principles CGS synchrotron cooling; use
    ``synchrotron_cooling_exact_cgs`` for physically exact cooling timescales.
    """
    e_k = np.asarray(energy_kev, dtype=float)
    b_g = np.asarray(b_ibs_g, dtype=float)
    if (
        not (np.all(np.isfinite(e_k)) and np.all(np.isfinite(b_g)))
        or np.any(e_k <= 0.0)
        or np.any(b_g <= 0.0)
    ):
        raise ValueError("energy_kev and b_ibs_g must be finite and strictly positive.")
    gamma_e = 5.0e4 * np.sqrt(e_k / b_g)
    tau_s = 30.0 * (e_k ** (-0.5)) * (b_g ** (-1.5))
    return np.asarray(gamma_e, dtype=float), np.asarray(tau_s, dtype=float)


def roberts_shock_flux_proxy(
    edot_erg_s: float | np.ndarray,
    distance_kpc: float | np.ndarray,
    r_lobe_over_a: float | np.ndarray,
) -> np.ndarray:
    """Roberts et al. (2014) geometric shock-flux scaling ``(Edot / d^2) * (R_L / (2 a))^2``.

    Returns flux in ``erg s^-1 cm^-2`` representing the pulsar spin-down flux
    intercepted by a Roche-lobe-filling companion (up to a factor of ``4 pi``).
    """
    ed = np.asarray(edot_erg_s, dtype=float)
    dk = np.asarray(distance_kpc, dtype=float)
    rl = np.asarray(r_lobe_over_a, dtype=float)
    if (
        not (np.all(np.isfinite(ed)) and np.all(np.isfinite(dk)) and np.all(np.isfinite(rl)))
        or np.any(ed <= 0.0)
        or np.any(dk <= 0.0)
        or np.any(rl <= 0.0)
    ):
        raise ValueError("edot_erg_s, distance_kpc, and r_lobe_over_a must be finite and positive.")
    kpc_cm = float((1.0 * u.kpc).to_value(u.cm))
    return np.asarray((ed / ((dk * kpc_cm) ** 2)) * ((0.5 * rl) ** 2), dtype=float)
