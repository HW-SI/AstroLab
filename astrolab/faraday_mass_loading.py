"""Faraday-rotation baryonic mass loading, SSA sphere equipartition, and rotativity.

General-purpose plasma-physics and synchrotron-inversion primitives linking
broadband radio spectropolarimetric Faraday thickness ``W_rm`` to baryonic mass
loading, relativistic electron acceleration efficiency, and beaming geometry in
transient relativistic jets:

- Exact CGS Faraday rotation constant ``K_RM = e^3 / (2 pi m_e^2 c^4)`` and
  inversion from Faraday width ``W_rm``, line-of-sight field ``<B_parallel>``,
  and path length ``l`` to rotating electron density ``n_{e,rot}`` and baryonic
  mass ``M_rot`` for both cubic (``V = l^3``) and spherical
  (``V = (pi / 6) l^3``) geometries.
- Ordered-plus-isotropic-turbulent magnetic depolarisation mapping from
  synchrotron transverse field ``B_perp`` to ``<B_parallel> = sqrt(D) B_perp cot(theta_B)``.
- First-principles homogeneous synchrotron self-absorbed (SSA) sphere
  equipartition solver using Rybicki & Lightman (1979) synchrotron emission and
  absorption coefficients, supporting exact turnover optical depth
  ``tau_peak(p)`` (uniform slab ``1 - e^{-tau}`` and exact chord-integrated
  sphere ``Phi(tau)``) as well as the asymptotic ``tau = 1`` limit
  (cross-checked against ``astrolab.jet_synchrotron.equipartition_jet_base``).
- Accretion-rate mass budget ``M_acc`` and fractional rotating mass
  ``f_rot = M_rot / M_acc``, plus conical compact-jet photosphere diameter.
- Relativistic electron Faraday rotativity suppression (Jones & O'Dell 1977
  Eq. 10) and empirical electron acceleration efficiency
  ``epsilon_acc = n_{e,rel} / (n_{e,rel} + n_{e,rot} / kappa_M)``.
- Subluminal proper-motion inclination bound ``i_max(D)`` and approaching-to-
  receding relativistic beaming flux ratio ``R_F(beta, i, kappa)``.

Unit conventions
----------------
Internal physics uses CGS units (``cm``, ``s``, ``g``, ``G``, ``erg``, ``Hz``),
with astrophysical interface parameters clearly suffixed (``_mjy``, ``_kpc``,
``_rad_m2``, ``_mas_hr``).

Failure boundaries
------------------
Physical scales (fluxes, frequencies, distances, magnetic fields, lengths,
widths, efficiencies) must be finite and strictly positive. Electron power-law
index ``p`` must satisfy ``p > 1`` (and ``gamma_max > gamma_min >= 1``).
Relativistic rotativity requires ``gamma_min > 1`` and optically thin
``alpha_thin < 0`` (``S_nu propto nu^alpha``).

References
----------
- Jones & O'Dell (1977), ApJ 214, 522
- Rybicki & Lightman (1979), Radiative Processes in Astrophysics
- Blandford & Konigl (1979), ApJ 232, 34
- Fender & Bright (2019), MNRAS 489, 4836
- Hughes et al. (2026), MNRAS 551, stag1283 (arXiv:2607.05182)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy import constants as const
from astropy import units as u
from scipy.optimize import brentq
from scipy.special import gamma as gamma_fn

__all__ = [
    "C_CGS",
    "E_CHARGE_ESU",
    "M_E_CGS",
    "M_P_CGS",
    "PC_TO_CM",
    "KPC_TO_CM",
    "MJY_TO_CGS",
    "K_RM_RAD_M2_CGS",
    "K_RM_MG_PC",
    "FaradayMassResult",
    "SSASphereEquipartition",
    "faraday_rotating_density_and_mass",
    "turbulent_depolarization_b_parallel",
    "ssa_sphere_peak_tau",
    "ssa_sphere_equipartition",
    "compact_jet_photosphere_diameter",
    "accreted_mass_budget",
    "faraday_mass_fraction",
    "relativistic_rotativity_ratio",
    "electron_acceleration_efficiency",
    "max_subluminal_inclination",
    "approaching_receding_flux_ratio",
]

C_CGS: float = float(const.c.to_value(u.cm / u.s))
E_CHARGE_ESU: float = float(const.e.esu.value)
M_E_CGS: float = float(const.m_e.to_value(u.g))
M_P_CGS: float = float(const.m_p.to_value(u.g))
PC_TO_CM: float = float((1.0 * u.pc).to_value(u.cm))
KPC_TO_CM: float = float((1.0 * u.kpc).to_value(u.cm))
MJY_TO_CGS: float = 1.0e-26

# phi [rad m^-2] = K_RM_RAD_M2_CGS * n_e [cm^-3] * B_parallel [G] * l [cm]
K_RM_RAD_M2_CGS: float = (E_CHARGE_ESU**3 / (2.0 * np.pi * M_E_CGS**2 * C_CGS**4)) * 1.0e4
# Canonical astrophysical units: rad m^-2 cm^3 mG^-1 pc^-1 (~811.90)
K_RM_MG_PC: float = K_RM_RAD_M2_CGS * 1.0e-3 * PC_TO_CM


@dataclass(frozen=True)
class FaradayMassResult:
    """Inferred Faraday-rotating electron density and baryonic mass."""

    n_e_rot_cm3: np.ndarray
    volume_cm3: np.ndarray
    mass_g: np.ndarray
    geometry: str


@dataclass(frozen=True)
class SSASphereEquipartition:
    """Homogeneous synchrotron self-absorbed (SSA) sphere equipartition outputs."""

    b_perp_g: np.ndarray
    radius_cm: np.ndarray
    diameter_cm: np.ndarray
    n0_gamma_cm3: np.ndarray
    n_e_rel_cm3: np.ndarray
    u_e_erg_cm3: np.ndarray
    u_b_erg_cm3: np.ndarray
    tau_peak: np.ndarray
    gamma_char: np.ndarray
    asymptotic_domain_valid: np.ndarray
    tau_mode: str


def _as_positive(name: str, values: float | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must be finite and strictly positive.")
    return arr


def faraday_rotating_density_and_mass(
    faraday_width_rad_m2: float | np.ndarray,
    b_parallel_g: float | np.ndarray,
    path_length_cm: float | np.ndarray,
    *,
    geometry: str = "cube",
    mean_mass_per_electron_g: float = M_P_CGS,
) -> FaradayMassResult:
    """Invert Faraday width ``W_rm`` to rotating density ``n_{e,rot}`` and baryonic mass ``M_rot``.

    Implements Hughes et al. (2026) Eqs. (16)-(18):
    ``n_{e,rot} = W_rm / (K_RM <B_parallel> l)`` and ``M_rot = m_p n_{e,rot} V``,
    with ``V = l^3`` (``geometry="cube"``) or ``V = (pi / 6) l^3``
    (``geometry="sphere"`` for diameter ``l = 2 R``).
    """
    w_rm = _as_positive("faraday_width_rad_m2", faraday_width_rad_m2)
    b_par = _as_positive("b_parallel_g", b_parallel_g)
    length = _as_positive("path_length_cm", path_length_cm)
    m_per_e = float(mean_mass_per_electron_g)
    if not np.isfinite(m_per_e) or m_per_e <= 0.0:
        raise ValueError("mean_mass_per_electron_g must be finite and positive.")

    n_e_rot = w_rm / (K_RM_RAD_M2_CGS * b_par * length)
    if geometry == "cube":
        vol = length**3
    elif geometry == "sphere":
        vol = (np.pi / 6.0) * (length**3)
    else:
        raise ValueError("geometry must be 'cube' or 'sphere'.")
    mass = m_per_e * n_e_rot * vol
    return FaradayMassResult(
        n_e_rot_cm3=np.asarray(n_e_rot, dtype=float),
        volume_cm3=np.asarray(vol, dtype=float),
        mass_g=np.asarray(mass, dtype=float),
        geometry=geometry,
    )


def turbulent_depolarization_b_parallel(
    b_perp_g: float | np.ndarray,
    depol_fraction: float | np.ndarray,
    theta_b_rad: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ordered ``(B_bar_perp, <B_parallel>)`` from ``B_perp`` and depolarisation ``D``.

    Implements Hughes et al. (2026) Eqs. (20)-(23):
    ``B_bar_perp = sqrt(D) B_perp`` and ``<B_parallel> = sqrt(D) B_perp cot(theta_B)``.
    """
    b_p = _as_positive("b_perp_g", b_perp_g)
    depol = np.asarray(depol_fraction, dtype=float)
    theta = np.asarray(theta_b_rad, dtype=float)
    if not np.all(np.isfinite(depol)) or np.any(depol <= 0.0) or np.any(depol > 1.0):
        raise ValueError("depol_fraction must lie in (0, 1].")
    if not np.all(np.isfinite(theta)) or np.any(theta <= 0.0) or np.any(theta >= 0.5 * np.pi):
        raise ValueError("theta_b_rad must lie strictly inside (0, pi/2).")
    b_bar_perp = np.sqrt(depol) * b_p
    b_parallel = b_bar_perp / np.tan(theta)
    return np.asarray(b_bar_perp, dtype=float), np.asarray(b_parallel, dtype=float)


def _sphere_phi_and_derivs(
    t: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cancellation-free ``Phi(t) = 1 - (2/t^2)(1 - (1+t)e^-t)`` and 1st/2nd derivatives."""
    ta = np.asarray(t, dtype=float)
    small = ta < 0.25
    ts = np.where(small, ta, 1.0)
    tl = np.where(small, 1.0, ta)
    em = np.exp(-tl)
    t2 = tl * tl
    t3 = t2 * tl
    phi_l = 1.0 - (2.0 / t2) * (1.0 - (1.0 + tl) * em)
    dphi_l = (4.0 / t3) * (1.0 - (1.0 + tl + 0.5 * t2) * em)
    d2phi_l = (-12.0 / (t3 * tl)) * (1.0 - (1.0 + tl + 0.5 * t2 + (t3 / 6.0)) * em)

    # Exact alternating Taylor series: Phi(t) = sum_{n>=1} (-1)^(n-1) 2(n+1)/(n+2)! t^n
    # Evaluated up to n = 14 (truncation error < 1e-19 for all t < 0.25).
    phi_s = np.zeros_like(ts)
    dphi_s = np.zeros_like(ts)
    d2phi_s = np.zeros_like(ts)
    fact_np2 = 6.0  # 3!
    p_pow = ts.copy()
    p_pow_m1 = np.ones_like(ts)
    p_pow_m2 = np.zeros_like(ts)
    sign = 1.0
    for n in range(1, 15):
        coeff = sign * 2.0 * (n + 1) / fact_np2
        phi_s = phi_s + coeff * p_pow
        dphi_s = dphi_s + (n * coeff) * p_pow_m1
        if n >= 2:
            d2phi_s = d2phi_s + (n * (n - 1) * coeff) * p_pow_m2
        sign = -sign
        fact_np2 *= n + 3
        p_pow_m2 = p_pow_m1
        p_pow_m1 = p_pow
        p_pow = p_pow * ts
    return (
        np.where(small, phi_s, phi_l),
        np.where(small, dphi_s, dphi_l),
        np.where(small, d2phi_s, d2phi_l),
    )


def _solve_tau_scalar(p_val: float, mode: str) -> float:
    if mode == "uniform_slab":
        # Exact small-(p-1) leading root is 0.4 * (p - 1); bracket cleanly down to 1e-12
        lo = min(1.0e-12, 0.05 * (p_val - 1.0))
        return float(
            brentq(
                lambda t: np.expm1(t) - 0.2 * (p_val + 4.0) * t, lo, 30.0, xtol=1e-15, rtol=1e-14
            )
        )
    if mode == "sphere_exact":
        lo = min(1.0e-12, 0.05 * (p_val - 1.0))

        def eq(t: float) -> float:
            phi, dphi, _ = _sphere_phi_and_derivs(t)
            return float(5.0 * phi - (p_val + 4.0) * t * dphi)

        return float(brentq(eq, lo, 30.0, xtol=1e-15, rtol=1e-14))
    if mode == "asymptotic":
        return 1.0
    raise ValueError("tau_mode must be 'uniform_slab', 'sphere_exact', or 'asymptotic'.")


def ssa_sphere_peak_tau(
    p: float | np.ndarray,
    *,
    tau_mode: str = "uniform_slab",
) -> np.ndarray:
    """Exact optical depth ``tau_peak(p)`` at the SSA spectral turnover peak.

    - ``"uniform_slab"``: solves ``e^tau = 1 + [(p + 4) / 5] tau`` for
      ``F_nu propto nu^(5/2) (1 - e^{-tau})`` (e.g. ``0.3540, 0.5036, 0.6387``
      at ``p = 2, 2.5, 3``).
    - ``"sphere_exact"``: maximizes ``nu^(5/2) [1 - (2/tau^2)(1 - (1+tau)e^{-tau})]``
      for exact chord-integrated radiative transfer through a uniform sphere.
    - ``"asymptotic"``: returns ``tau = 1.0``.
    """
    p_arr = np.asarray(p, dtype=float)
    if not np.all(np.isfinite(p_arr)) or np.any(p_arr <= 1.0):
        raise ValueError("p must be finite and strictly greater than 1.0.")
    if tau_mode == "asymptotic":
        return np.ones_like(p_arr, dtype=float)
    if tau_mode not in ("uniform_slab", "sphere_exact"):
        raise ValueError("tau_mode must be 'uniform_slab', 'sphere_exact', or 'asymptotic'.")

    if p_arr.size <= 32:
        flat = np.array([_solve_tau_scalar(float(v), tau_mode) for v in p_arr.ravel()])
        return flat.reshape(p_arr.shape)

    # Vectorized residual-driven Newton polish seeded from a log-spaced (p - 1) table
    # so even near-1 inputs (p -> 1+) match scalar brentq to < 1e-13!
    dp_arr = p_arr - 1.0
    dp_lo = max(float(np.min(dp_arr)) * 0.5, 1.0e-10)
    dp_hi = float(np.max(dp_arr)) * 1.1
    dp_tab = np.geomspace(dp_lo, dp_hi, 256)
    p_tab = 1.0 + dp_tab
    tau_tab = np.array([_solve_tau_scalar(float(v), tau_mode) for v in p_tab])
    t = np.interp(np.log(dp_arr), np.log(dp_tab), tau_tab)
    if tau_mode == "uniform_slab":
        coeff = 0.2 * (p_arr + 4.0)
        for _ in range(20):
            f = np.expm1(t) - coeff * t
            df = np.expm1(t) + 1.0 - coeff
            step = f / df
            t = np.maximum(t - step, 1.0e-14)
            if float(np.max(np.abs(step) / np.maximum(t, 1.0e-15))) < 1.0e-14:
                break
    else:
        for _ in range(20):
            phi, dphi, d2phi = _sphere_phi_and_derivs(t)
            f = 5.0 * phi - (p_arr + 4.0) * t * dphi
            df = (1.0 - p_arr) * dphi - (p_arr + 4.0) * t * d2phi
            step = f / df
            t = np.maximum(t - step, 1.0e-14)
            if float(np.max(np.abs(step) / np.maximum(t, 1.0e-15))) < 1.0e-14:
                break
    return np.asarray(t, dtype=float)


def _synchrotron_rl_coefficients(
    p: np.ndarray,
    *,
    pitch_angle_averaged: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Rybicki & Lightman (1979) Eqs. (6.36) & (6.53) coefficients per ``N_{0,gamma}``."""
    cj = (
        (np.sqrt(3.0) * E_CHARGE_ESU**3 / (4.0 * np.pi * M_E_CGS * C_CGS**2 * (p + 1.0)))
        * gamma_fn(0.25 * p + 19.0 / 12.0)
        * gamma_fn(0.25 * p - 1.0 / 12.0)
        * (2.0 * np.pi * M_E_CGS * C_CGS / (3.0 * E_CHARGE_ESU)) ** (-0.5 * (p - 1.0))
    )
    ca = (
        (np.sqrt(3.0) * E_CHARGE_ESU**3 / (8.0 * np.pi * M_E_CGS))
        * (3.0 * E_CHARGE_ESU / (2.0 * np.pi * M_E_CGS**3 * C_CGS**5)) ** (0.5 * p)
        * (M_E_CGS * C_CGS**2) ** (p - 1.0)
        * gamma_fn((3.0 * p + 2.0) / 12.0)
        * gamma_fn((3.0 * p + 22.0) / 12.0)
    )
    if pitch_angle_averaged:
        cj = cj * (0.5 * np.sqrt(np.pi) * gamma_fn(0.25 * (p + 5.0)) / gamma_fn(0.25 * (p + 7.0)))
        ca = ca * (0.5 * np.sqrt(np.pi) * gamma_fn(0.25 * (p + 6.0)) / gamma_fn(0.25 * (p + 8.0)))
    return cj, ca


def ssa_sphere_equipartition(
    flux_mjy: float | np.ndarray,
    nu_peak_hz: float | np.ndarray,
    distance_kpc: float | np.ndarray,
    p: float | np.ndarray,
    gamma_min: float | np.ndarray,
    gamma_max: float | np.ndarray,
    *,
    equipartition_ratio: float | np.ndarray = 1.0,
    tau_mode: str = "uniform_slab",
    pitch_angle_averaged: bool = False,
    kinetic_energy: bool = False,
) -> SSASphereEquipartition:
    """Solve homogeneous SSA sphere equipartition for ``(B_perp, R, l=2R, n_{e,rel})``.

    Closes the two simultaneous SSA equations at peak frequency ``nu_peak_hz``:
    1. Peak flux ``F_nu = pi (R / D)^2 (j_nu / alpha_nu) G(tau_peak)``.
    2. Turnover optical depth ``path_factor * R * alpha_nu = tau_peak``,
       coupled to ``u_e = equipartition_ratio * B^2 / (8 pi)``.

    Parameters
    ----------
    equipartition_ratio:
        Ratio ``E_e / E_B = u_e / u_B`` (``1.0`` at strict equipartition).
    tau_mode:
        ``"uniform_slab"`` (``G = 1 - e^{-tau}``, ``path_factor = 2``),
        ``"sphere_exact"`` (exact chord-integrated sphere ``Phi(tau)``,
        ``path_factor = 2``), or ``"asymptotic"`` (``G = 1``, ``tau = 1``,
        ``path_factor = 1``, matching ``astrolab.jet_synchrotron.equipartition_jet_base``
        when ``pitch_angle_averaged=True``).
    pitch_angle_averaged:
        If False (default), returns ``B_perp = B sin(alpha)`` directly; if True,
        uses isotropic pitch-angle averaging so ``b_perp_g`` is total ``B``.
    """
    f_mjy = _as_positive("flux_mjy", flux_mjy)
    nu = _as_positive("nu_peak_hz", nu_peak_hz)
    d_kpc = _as_positive("distance_kpc", distance_kpc)
    p_arr = np.asarray(p, dtype=float)
    gmin = _as_positive("gamma_min", gamma_min)
    gmax = _as_positive("gamma_max", gamma_max)
    ratio = _as_positive("equipartition_ratio", equipartition_ratio)

    if not np.all(np.isfinite(p_arr)) or np.any(p_arr <= 1.0):
        raise ValueError("p must be finite and strictly greater than 1.0.")
    f_b, nu_b, d_b, p_b, gmin_b, gmax_b, ratio_b = np.broadcast_arrays(
        f_mjy, nu, d_kpc, p_arr, gmin, gmax, ratio
    )
    if np.any(gmin_b < 1.0) or np.any(gmax_b <= gmin_b):
        raise ValueError("Must satisfy 1 <= gamma_min < gamma_max everywhere.")

    tau = ssa_sphere_peak_tau(p_b, tau_mode=tau_mode)
    if tau_mode == "uniform_slab":
        geom_f = -np.expm1(-tau)
        path_factor = 2.0
    elif tau_mode == "sphere_exact":
        geom_f, _, _ = _sphere_phi_and_derivs(tau)
        path_factor = 2.0
    else:
        geom_f = np.ones_like(tau)
        path_factor = 1.0

    cj, ca = _synchrotron_rl_coefficients(p_b, pitch_angle_averaged=pitch_angle_averaged)

    # Electron energy integral: int (gamma - 1 if kinetic else gamma) * gamma^-p dgamma
    near_2 = np.abs(p_b - 2.0) < 1.0e-6
    safe_pm2 = np.where(near_2, 1.0, 2.0 - p_b)
    i_tot = np.where(
        near_2,
        np.log(gmax_b / gmin_b),
        (gmax_b**safe_pm2 - gmin_b**safe_pm2) / safe_pm2,
    )
    i_num = (gmin_b ** (1.0 - p_b) - gmax_b ** (1.0 - p_b)) / (p_b - 1.0)
    i_e = i_tot - i_num if kinetic_energy else i_tot

    k_n = ratio_b / (8.0 * np.pi * M_E_CGS * C_CGS**2 * i_e)
    f_cgs = f_b * MJY_TO_CGS
    d_cm = d_b * KPC_TO_CM

    a1 = f_cgs * (d_cm**2) / (np.pi * (cj / ca) * (nu_b**2.5) * geom_f)
    a2 = tau * (nu_b ** (0.5 * (p_b + 4.0))) / (path_factor * ca * k_n)

    b_field = (a2**2 / a1) ** (2.0 / (2.0 * p_b + 13.0))
    radius = np.sqrt(a1 * np.sqrt(b_field))
    n0_g = k_n * (b_field**2)
    n_rel = n0_g * i_num
    u_b = (b_field**2) / (8.0 * np.pi)
    u_e = ratio_b * u_b

    # Characteristic Lorentz factor radiating at nu_peak_hz: nu ~ 1.5 * nu_L * gamma^2
    nu_l = E_CHARGE_ESU * b_field / (2.0 * np.pi * M_E_CGS * C_CGS)
    gamma_char = np.sqrt(nu_b / (1.5 * nu_l))
    valid = (gamma_char >= gmin_b) & (gamma_char <= gmax_b)

    return SSASphereEquipartition(
        b_perp_g=np.asarray(b_field, dtype=float),
        radius_cm=np.asarray(radius, dtype=float),
        diameter_cm=np.asarray(2.0 * radius, dtype=float),
        n0_gamma_cm3=np.asarray(n0_g, dtype=float),
        n_e_rel_cm3=np.asarray(n_rel, dtype=float),
        u_e_erg_cm3=np.asarray(u_e, dtype=float),
        u_b_erg_cm3=np.asarray(u_b, dtype=float),
        tau_peak=np.asarray(tau, dtype=float),
        gamma_char=np.asarray(gamma_char, dtype=float),
        asymptotic_domain_valid=np.asarray(valid, dtype=bool),
        tau_mode=tau_mode,
    )


def compact_jet_photosphere_diameter(
    nu_hz: float | np.ndarray,
    distance_kpc: float | np.ndarray,
    opening_angle_rad: float | np.ndarray,
    *,
    z_ref_cm: float | np.ndarray,
    nu_ref_hz: float = 8.3e9,
    d_ref_kpc: float = 4.0,
) -> np.ndarray:
    """Conical self-absorbed compact-jet transverse diameter ``l_cj = z(nu) * phi_j``.

    Scales a reference VLBI photosphere distance ``z_ref_cm`` at ``(nu_ref_hz, d_ref_kpc)``
    using Blandford & Konigl (1979) ``z propto D / nu`` (Hughes et al. 2026 Eq. 19).
    """
    nu = _as_positive("nu_hz", nu_hz)
    dist = _as_positive("distance_kpc", distance_kpc)
    phi_j = _as_positive("opening_angle_rad", opening_angle_rad)
    z_ref = _as_positive("z_ref_cm", z_ref_cm)
    if not (
        np.isfinite(nu_ref_hz) and nu_ref_hz > 0.0 and np.isfinite(d_ref_kpc) and d_ref_kpc > 0.0
    ):
        raise ValueError("nu_ref_hz and d_ref_kpc must be finite and strictly positive.")
    z_nu = z_ref * (dist / float(d_ref_kpc)) * (float(nu_ref_hz) / nu)
    return np.asarray(z_nu * phi_j, dtype=float)


def accreted_mass_budget(
    distance_kpc: float | np.ndarray,
    *,
    flux_bol_cgs: float | None = None,
    m_acc_ref_g: float = 1.39e24,
    d_ref_kpc: float = 5.5,
    eta_rad: float | np.ndarray = 0.05,
    t_flare_s: float | np.ndarray = 12.0 * 3600.0,
) -> np.ndarray:
    """Available accreted mass ``M_acc = L_bol t_flare / (eta c^2)`` during a flare.

    If ``flux_bol_cgs`` is supplied, computes ``L_bol = 4 pi D^2 flux_bol_cgs``
    directly; otherwise scales ``m_acc_ref_g`` from ``(d_ref_kpc, eta=0.05, t=12 hr)``
    following Hughes et al. (2026) Eq. (24).
    """
    dist = _as_positive("distance_kpc", distance_kpc)
    eta = _as_positive("eta_rad", eta_rad)
    t_s = _as_positive("t_flare_s", t_flare_s)
    if flux_bol_cgs is not None:
        f_bol = float(flux_bol_cgs)
        if not np.isfinite(f_bol) or f_bol <= 0.0:
            raise ValueError("flux_bol_cgs must be finite and positive.")
        l_bol = 4.0 * np.pi * (dist * KPC_TO_CM) ** 2 * f_bol
        return np.asarray(l_bol * t_s / (eta * C_CGS**2), dtype=float)
    if not (
        np.isfinite(m_acc_ref_g)
        and m_acc_ref_g > 0.0
        and np.isfinite(d_ref_kpc)
        and d_ref_kpc > 0.0
    ):
        raise ValueError("m_acc_ref_g and d_ref_kpc must be finite and positive.")
    return np.asarray(
        float(m_acc_ref_g)
        * (dist / float(d_ref_kpc)) ** 2
        * (0.05 / eta)
        * (t_s / (12.0 * 3600.0)),
        dtype=float,
    )


def faraday_mass_fraction(
    m_rot_g: float | np.ndarray,
    m_acc_g: float | np.ndarray,
) -> np.ndarray:
    """Dimensionless ratio ``f_rot = M_rot / M_acc`` (Hughes et al. 2026 Eq. 25)."""
    return np.asarray(
        _as_positive("m_rot_g", m_rot_g) / _as_positive("m_acc_g", m_acc_g), dtype=float
    )


def relativistic_rotativity_ratio(
    gamma_min: float | np.ndarray,
    alpha_thin: float | np.ndarray,
) -> np.ndarray:
    """Relativistic-to-cold electron density ratio required for equal Faraday rotativity.

    Implements Jones & O'Dell (1977) Eq. (10) / Hughes et al. (2026) Eq. (26)
    under the flux convention ``S_nu propto nu^alpha_thin`` (``alpha_thin < 0``):
    ``[(1 - alpha) / (-2 alpha (1.5 - alpha))] * (gamma_min^2 / ln gamma_min)``.
    """
    gmin = np.asarray(gamma_min, dtype=float)
    alpha = np.asarray(alpha_thin, dtype=float)
    if not np.all(np.isfinite(gmin)) or np.any(gmin <= 1.0):
        raise ValueError("gamma_min must be finite and strictly greater than 1.0.")
    if not np.all(np.isfinite(alpha)) or np.any(alpha >= 0.0):
        raise ValueError("alpha_thin must be finite and strictly negative (S_nu propto nu^alpha).")
    pref = (1.0 - alpha) / (-2.0 * alpha * (1.5 - alpha))
    return np.asarray(pref * (gmin**2) / np.log(gmin), dtype=float)


def electron_acceleration_efficiency(
    n_e_rel_cm3: float | np.ndarray,
    n_e_rot_cm3: float | np.ndarray,
    *,
    kappa_m: float | np.ndarray = 1.0,
) -> np.ndarray:
    """Effective electron acceleration fraction by number ``epsilon_acc`` (Eq. 28).

    ``epsilon_acc = n_{e,rel} / (n_{e,rel} + n_{e,rot} / kappa_M)``, where
    ``kappa_M <= 1`` accounts for unmeasured rotating mass.
    """
    n_rel = _as_positive("n_e_rel_cm3", n_e_rel_cm3)
    n_rot = _as_positive("n_e_rot_cm3", n_e_rot_cm3)
    km = _as_positive("kappa_m", kappa_m)
    if np.any(km > 1.0):
        raise ValueError("kappa_m must lie in (0, 1] (<= 1 for unmeasured rotating mass).")
    return np.asarray(n_rel / (n_rel + n_rot / km), dtype=float)


def max_subluminal_inclination(
    mu_max_mas_hr: float | np.ndarray,
    distance_kpc: float | np.ndarray,
) -> np.ndarray:
    """Maximum inclination angle ``i_max(D) = 2 arctan(c / (mu_max D))`` in radians.

    Derived from ``beta_app = mu_max D / c = beta sin(i) / (1 - beta cos(i))``
    at the ultrarelativistic limit ``beta -> 1`` (Hughes et al. 2026 Section 4.1.2).
    """
    mu = _as_positive("mu_max_mas_hr", mu_max_mas_hr)
    dist = _as_positive("distance_kpc", distance_kpc)
    # Convert mas/hr to rad/s
    mas_to_rad = np.deg2rad(1.0 / (3600.0 * 1000.0))
    mu_rad_s = mu * mas_to_rad / 3600.0
    beta_app = mu_rad_s * (dist * KPC_TO_CM) / C_CGS
    return np.asarray(2.0 * np.arctan(1.0 / beta_app), dtype=float)


def approaching_receding_flux_ratio(
    beta: float | np.ndarray,
    inclination_rad: float | np.ndarray,
    kappa: float | np.ndarray,
) -> np.ndarray:
    """Relativistic Doppler flux ratio ``R_F = [(1 + beta cos i) / (1 - beta cos i)]^kappa``.

    Implements Hughes et al. (2026) Eq. (17) (Section 4.1.2).
    """
    b = np.asarray(beta, dtype=float)
    inc = np.asarray(inclination_rad, dtype=float)
    kap = np.asarray(kappa, dtype=float)
    if not np.all(np.isfinite(b)) or np.any(b < 0.0) or np.any(b >= 1.0):
        raise ValueError("beta must lie in [0, 1).")
    if not np.all(np.isfinite(inc)) or np.any(inc < 0.0) or np.any(inc > 0.5 * np.pi):
        raise ValueError("inclination_rad must lie in [0, pi/2].")
    if not np.all(np.isfinite(kap)):
        raise ValueError("kappa must be finite.")
    bc = b * np.cos(inc)
    return np.asarray(((1.0 + bc) / (1.0 - bc)) ** kap, dtype=float)
