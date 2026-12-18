"""3D Roche-lobe companion geometry, direct vs. IBS irradiation, and optical light curves.

General-purpose companion-irradiation primitives for spider pulsars (black
widows and redbacks), accreting X-ray binaries, and irradiated close binaries:

- Exact pulsar binary mass function ``f(M_P, q, i)``, Eggleton (1983)
  volume-equivalent Roche-lobe radius ``R_L(q) / a``, and exact Lagrange point
  ``L_1(q) / a`` solver.
- Exact 3D Roche equipotential surface mesh ``roche_lobe_surface_mesh`` with
  filling factor ``f_1 = r_nose / r_L1``, exact surface normals, area elements,
  local surface gravity ``|grad Phi|``, and gravity darkening (convective
  default ``beta_g = 0.08``; radiative von Zeipel ``0.25``).
- Direct pulsar irradiation heating ``direct_heating_temperature_map`` (with
  exact ``cos(chi)`` surface-normal obliquity) and 3D IBS-mediated companion
  irradiation ``ibs_heating_temperature_map`` coupling any ``IBSSurfaceMesh``
  to a ``RocheCompanionMesh`` (supporting power-conserving ``prompt_beamed``,
  Romani & Sanchez ``1/Gamma_2``-weighted ``prompt_beamed_rs16``, and
  ``isotropic_ibs`` prescriptions).
- Monochromatic effective-wavelength limb-darkened (B, V, R) Planckian optical
  light-curve synthesis ``synthesize_companion_light_curves`` with
  Cardelli/O'Donnell extinction and parabolic optical-maximum phase-shift
  measurement ``delta_phi``.
- Companion mass-loss rate ``Mdot``, evaporation timescale ``tau_evap`` (with
  explicit ``(1 + q)`` orbital-velocity bookkeeping), and companion dipole
  magnetospheric channeling threshold ``B_C``.

Coordinate convention
---------------------
Matches ``astrolab.intrabinary_shock``: pulsar at ``(0, 0, 0)``, companion
center of mass at ``(+1, 0, 0)`` in units of orbital separation ``a``, and
binary phase ``phi_B = 0`` at optical minimum (companion inferior conjunction).

References
----------
- Eggleton (1983), ApJ 268, 368
- Breton et al. (2013), ApJ 769, 108 (ICARUS)
- Romani & Sanchez (2016), ApJ 828, 7 (arXiv:1606.03518)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy import constants as const
from astropy import units as u
from scipy.optimize import brentq

from astrolab.intrabinary_shock import IBSSurfaceMesh, observer_direction

__all__ = [
    "C_CGS",
    "G_CGS",
    "H_CGS",
    "K_B_CGS",
    "SIGMA_SB_CGS",
    "M_SUN_G",
    "YR_S",
    "BAND_EFF_WAVELENGTH_CM",
    "BAND_EXTINCTION_AV_RATIO",
    "RocheCompanionMesh",
    "CompanionHeatingResult",
    "EvaporationBudget",
    "binary_mass_function_msun",
    "eggleton_roche_radius",
    "roche_l1_distance_from_companion",
    "roche_lobe_surface_mesh",
    "direct_heating_temperature_map",
    "ibs_heating_temperature_map",
    "synthesize_companion_light_curves",
    "measure_optical_max_phase_shift",
    "companion_evaporation_budget",
    "companion_dipole_channeling_field_g",
]

C_CGS: float = float(const.c.to_value(u.cm / u.s))
G_CGS: float = float(const.G.to_value(u.cm**3 / (u.g * u.s**2)))
H_CGS: float = float(const.h.to_value(u.erg * u.s))
K_B_CGS: float = float(const.k_B.to_value(u.erg / u.K))
SIGMA_SB_CGS: float = float(const.sigma_sb.to_value(u.erg / (u.cm**2 * u.s * u.K**4)))
M_SUN_G: float = float(const.M_sun.to_value(u.g))
YR_S: float = float((1.0 * u.yr).to_value(u.s))

# Effective central wavelengths (cm) for standard Johnson/Harris B, V, R passbands
BAND_EFF_WAVELENGTH_CM: dict[str, float] = {
    "B": 442.0e-7,
    "V": 540.0e-7,
    "R": 647.0e-7,
}
# Cardelli, Clayton & Mathis (1989) R_V = 3.1 extinction ratios A_lambda / A_V
BAND_EXTINCTION_AV_RATIO: dict[str, float] = {
    "B": 1.324,
    "V": 1.000,
    "R": 0.748,
}


@dataclass(frozen=True)
class RocheCompanionMesh:
    """Exact 3D Roche-equipotential companion surface mesh in units of separation ``a``."""

    positions: np.ndarray  # (N_theta, N_phi, 3), companion center at (1, 0, 0)
    normals: np.ndarray  # (N_theta, N_phi, 3), outward unit normal
    area: np.ndarray  # (N_theta, N_phi), facet area dA in units of a^2
    gravity: np.ndarray  # (N_theta, N_phi), dimensionless |grad Phi|
    r_from_comp: np.ndarray  # (N_theta, N_phi), distance from companion center in units of a
    q_mass_ratio: float  # M_P / M_C
    filling_factor: float  # f_1 = r_nose / r_L1
    r_l1_from_comp: float
    r_nose_from_comp: float
    r_equiv_over_a: float


@dataclass(frozen=True)
class CompanionHeatingResult:
    """Surface temperature map and bolometric heating diagnostics on a companion mesh."""

    t_eff_k: np.ndarray  # (N_theta, N_phi) effective temperature (K)
    t_base_k: np.ndarray  # (N_theta, N_phi) gravity-darkened night-side baseline (K)
    heating_flux_cgs: np.ndarray  # (N_theta, N_phi) absorbed irradiation flux (erg s^-1 cm^-2)
    t_day_flux_weighted_k: float  # flux-weighted day-side T_eff at phi_B = 0.5
    t_max_k: float
    absorbed_power_erg_s: float
    intercepted_fraction: float


@dataclass(frozen=True)
class EvaporationBudget:
    """Companion mass-loss rate and evaporation timescale."""

    v_pulsar_kms: float
    v_orb_relative_kms: float
    v_wind_kms: float
    mdot_exact_msun_yr: float
    mdot_v1_omitting_1pq_msun_yr: float
    tau_evap_myr: float


def binary_mass_function_msun(
    x_lt_s: float,
    period_s: float,
) -> float:
    """Pulsar timing mass function ``f(M_P, q, i) = 4 pi^2 (c x)^3 / (G P_B^2)`` in ``M_sun``."""
    x_v, p_v = float(x_lt_s), float(period_s)
    if not (np.isfinite(x_v) and np.isfinite(p_v)) or x_v <= 0.0 or p_v <= 0.0:
        raise ValueError("x_lt_s and period_s must be finite and strictly positive.")
    a_p_sin_i = C_CGS * x_v
    f_g = (4.0 * np.pi**2 * a_p_sin_i**3) / (G_CGS * p_v**2)
    return float(f_g / M_SUN_G)


def eggleton_roche_radius(q_comp_to_pulsar: float | np.ndarray) -> np.ndarray:
    """Eggleton (1983) volume-equivalent Roche-lobe radius ``R_L / a`` for ``M_c / M_p``."""
    qc = np.asarray(q_comp_to_pulsar, dtype=float)
    if not np.all(np.isfinite(qc)) or np.any(qc <= 0.0):
        raise ValueError("q_comp_to_pulsar must be finite and strictly positive.")
    q13 = qc ** (1.0 / 3.0)
    q23 = q13 * q13
    return np.asarray((0.49 * q23) / (0.6 * q23 + np.log(1.0 + q13)), dtype=float)


def _roche_potential(
    x: float | np.ndarray,
    y: float | np.ndarray,
    z: float | np.ndarray,
    q: float,
) -> np.ndarray:
    """Dimensionless Kopal/Roche potential: pulsar (mass ``q``) at origin, companion at ``(1,0,0)``.

    Uses ``Phi = -q / r_p - 1 / r_c - 0.5 * (1 + q) * [(x - x_cm)^2 + y^2]``
    where ``x_cm = 1 / (1 + q)`` is the binary center of mass.
    """
    rp = np.sqrt(x * x + y * y + z * z)
    rc = np.sqrt((x - 1.0) ** 2 + y * y + z * z)
    x_cm = 1.0 / (1.0 + q)
    return -q / rp - 1.0 / rc - 0.5 * (1.0 + q) * ((x - x_cm) ** 2 + y * y)


def _roche_grad(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    q: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact gradient ``(dPhi/dx, dPhi/dy, dPhi/dz)`` of the dimensionless Roche potential."""
    rp3 = (x * x + y * y + z * z) ** 1.5
    rc3 = ((x - 1.0) ** 2 + y * y + z * z) ** 1.5
    x_cm = 1.0 / (1.0 + q)
    gx = q * x / rp3 + (x - 1.0) / rc3 - (1.0 + q) * (x - x_cm)
    gy = q * y / rp3 + y / rc3 - (1.0 + q) * y
    gz = q * z / rp3 + z / rc3
    return gx, gy, gz


def roche_l1_distance_from_companion(q_mass_ratio: float) -> float:
    """Exact distance ``r_L1 / a`` from companion center ``(1,0,0)`` to Lagrange point ``L_1``.

    Here ``q_mass_ratio = M_P / M_C > 0`` (Romani & Sanchez 2016 convention).
    """
    q = float(q_mass_ratio)
    if not np.isfinite(q) or q <= 0.0:
        raise ValueError("q_mass_ratio = M_P / M_C must be finite and positive.")
    x_cm = 1.0 / (1.0 + q)

    def dphi_dx(x: float) -> float:
        return q / (x * x) - 1.0 / ((1.0 - x) ** 2) - (1.0 + q) * (x - x_cm)

    x_l1 = float(brentq(dphi_dx, 1.0e-6, 1.0 - 1.0e-6, xtol=1.0e-14))
    return 1.0 - x_l1


def roche_lobe_surface_mesh(
    q_mass_ratio: float,
    filling_factor: float,
    *,
    n_theta: int = 28,
    n_phi: int = 48,
) -> RocheCompanionMesh:
    """Construct exact 3D Roche equipotential surface mesh for the companion star.

    Parameters
    ----------
    q_mass_ratio:
        Binary mass ratio ``q = M_P / M_C``.
    filling_factor:
        Roche-lobe filling factor ``f_1 = r_nose / r_L1 in (0.05, 0.999]``.
    """
    q = float(q_mass_ratio)
    f1 = float(filling_factor)
    if not np.isfinite(q) or q <= 0.0:
        raise ValueError("q_mass_ratio must be finite and positive.")
    if not np.isfinite(f1) or not (0.05 < f1 <= 0.999):
        raise ValueError("filling_factor must lie in (0.05, 0.999].")
    if n_theta < 8 or n_phi < 12:
        raise ValueError("n_theta >= 8 and n_phi >= 12 are required.")

    r_l1 = roche_l1_distance_from_companion(q)
    r_nose = f1 * r_l1
    phi_surf = float(_roche_potential(1.0 - r_nose, 0.0, 0.0, q))

    # Spherical grid around companion center (1, 0, 0) with pole along -x (facing pulsar)
    # Using midpoint polar angles so no degenerate pole facets occur.
    th_edges = np.linspace(0.0, np.pi, n_theta + 1)
    th_1d = 0.5 * (th_edges[:-1] + th_edges[1:])
    dth = np.diff(th_edges)
    dph = 2.0 * np.pi / n_phi
    phi_1d = (np.arange(n_phi) + 0.5) * dph
    th_g, phi_g = np.meshgrid(th_1d, phi_1d, indexing="ij")

    # Unit ray direction u_hat from companion center (pole along -x toward pulsar)
    ux = -np.cos(th_g)
    uy = np.sin(th_g) * np.cos(phi_g)
    uz = np.sin(th_g) * np.sin(phi_g)

    r_grid = np.empty_like(th_g)
    for i in range(n_theta):
        for j in range(n_phi):
            dx, dy, dz = float(ux[i, j]), float(uy[i, j]), float(uz[i, j])
            # Along any ray, Phi(r) rises monotonically from -inf at r->0 to phi_surf <= Phi(L1)
            r_hi = min(r_nose * 1.0001, r_l1 * 0.9999)
            if float(_roche_potential(1.0 + r_hi * dx, r_hi * dy, r_hi * dz, q)) < phi_surf:
                r_hi = r_l1 * 0.9999
            r_grid[i, j] = brentq(
                lambda r: float(_roche_potential(1.0 + r * dx, r * dy, r * dz, q)) - phi_surf,
                1.0e-5,
                r_hi,
                xtol=1.0e-12,
            )

    x = 1.0 + r_grid * ux
    y = r_grid * uy
    z = r_grid * uz
    pos = np.stack([x, y, z], axis=-1)

    gx, gy, gz = _roche_grad(x, y, z, q)
    g_mag = np.sqrt(gx * gx + gy * gy + gz * gz)
    # Outward normal points along +grad(Phi) since Phi increases outward from companion center
    n_hat = np.stack([gx / g_mag, gy / g_mag, gz / g_mag], axis=-1)

    # Exact facet area dA = r^2 sin(theta) dtheta dphi / (n_hat . u_hat)
    cos_nu = np.clip(n_hat[..., 0] * ux + n_hat[..., 1] * uy + n_hat[..., 2] * uz, 0.1, 1.0)
    area = (r_grid**2) * np.sin(th_g) * dth[:, None] * dph / cos_nu

    # Volume-equivalent radius from exact surface-integral volume V = (1/3) sum (r_vec . n_hat) dA
    r_vec = np.stack([x - 1.0, y, z], axis=-1)
    vol = (1.0 / 3.0) * float(np.sum(np.sum(r_vec * n_hat, axis=-1) * area))
    r_equiv = float((3.0 * vol / (4.0 * np.pi)) ** (1.0 / 3.0))

    return RocheCompanionMesh(
        positions=pos,
        normals=n_hat,
        area=area,
        gravity=g_mag,
        r_from_comp=r_grid,
        q_mass_ratio=q,
        filling_factor=f1,
        r_l1_from_comp=r_l1,
        r_nose_from_comp=r_nose,
        r_equiv_over_a=r_equiv,
    )


def _gravity_darkened_baseline(
    mesh: RocheCompanionMesh,
    t_night_k: float,
    gravity_darkening_beta: float,
) -> np.ndarray:
    """Compute von Zeipel gravity-darkened baseline temperature ``T_base(g)``."""
    t_n = float(t_night_k)
    if not np.isfinite(t_n) or t_n <= 0.0:
        raise ValueError("t_night_k must be finite and positive.")
    bg = float(gravity_darkening_beta)
    if not np.isfinite(bg) or bg < 0.0:
        raise ValueError("gravity_darkening_beta must be finite and non-negative.")
    # Anchor T_base to T_night at the backside pole (furthest from pulsar, theta -> pi)
    g_ref = float(np.mean(mesh.gravity[-1, :]))
    return t_n * ((mesh.gravity / max(g_ref, 1.0e-12)) ** bg)


def _summarize_heating(
    mesh: RocheCompanionMesh,
    t_base: np.ndarray,
    heating_flux_cgs: np.ndarray,
    a_cm: float,
    l_heat_erg_s: float,
) -> CompanionHeatingResult:
    t_eff = (t_base**4 + heating_flux_cgs / SIGMA_SB_CGS) ** 0.25
    area_cm2 = mesh.area * (a_cm**2)
    p_abs = float(np.sum(heating_flux_cgs * area_cm2))
    # Flux-weighted day-side effective temperature as viewed at phi_B = 0.5, i = 90 deg (k = -x)
    mu_day = np.maximum(-mesh.normals[..., 0], 0.0)
    w_day = mu_day * area_cm2
    t_day = float((np.sum((t_eff**4) * w_day) / max(float(np.sum(w_day)), 1.0e-30)) ** 0.25)
    return CompanionHeatingResult(
        t_eff_k=t_eff,
        t_base_k=t_base,
        heating_flux_cgs=heating_flux_cgs,
        t_day_flux_weighted_k=t_day,
        t_max_k=float(np.max(t_eff)),
        absorbed_power_erg_s=p_abs,
        intercepted_fraction=p_abs / max(float(l_heat_erg_s), 1.0e-30),
    )


def direct_heating_temperature_map(
    comp_mesh: RocheCompanionMesh,
    t_night_k: float,
    l_heat_erg_s: float,
    a_cm: float,
    *,
    gravity_darkening_beta: float = 0.08,
    wind_power: int = 0,
) -> CompanionHeatingResult:
    """Direct pulsar irradiation heating with exact ``cos(chi)`` surface-normal obliquity.

    Computes ``F_heat = (L_H / (4 pi r^2)) * W(theta_p) * max(n_c . s_hat, 0)``
    where ``s_hat = -r_p / |r_p|`` points from the companion facet to the pulsar.
    """
    l_val, a_val = float(l_heat_erg_s), float(a_cm)
    if not (np.isfinite(l_val) and np.isfinite(a_val)) or l_val < 0.0 or a_val <= 0.0:
        raise ValueError("l_heat_erg_s must be finite >= 0 and a_cm must be finite > 0.")
    if wind_power not in (0, 2, 4):
        raise ValueError("wind_power must be 0, 2, or 4.")
    t_base = _gravity_darkened_baseline(comp_mesh, t_night_k, gravity_darkening_beta)
    r_p_a = np.linalg.norm(comp_mesh.positions, axis=-1)
    s_hat = -comp_mesh.positions / np.maximum(r_p_a[..., None], 1.0e-15)
    cos_chi = np.maximum(np.sum(comp_mesh.normals * s_hat, axis=-1), 0.0)
    if wind_power == 0:
        w_ang = np.ones_like(r_p_a)
    else:
        polar_p = np.arccos(
            np.clip(comp_mesh.positions[..., 2] / np.maximum(r_p_a, 1.0e-15), -1.0, 1.0)
        )
        w_ang = (1.5 if wind_power == 2 else 1.875) * (np.sin(polar_p) ** wind_power)
    r_cm = r_p_a * a_val
    f_heat = (l_val / (4.0 * np.pi * r_cm**2)) * w_ang * cos_chi
    return _summarize_heating(comp_mesh, t_base, f_heat, a_val, l_val)


def ibs_heating_temperature_map(
    comp_mesh: RocheCompanionMesh,
    ibs_mesh: IBSSurfaceMesh,
    t_night_k: float,
    l_heat_erg_s: float,
    a_cm: float,
    *,
    gravity_darkening_beta: float = 0.08,
    reprocess_mode: str = "prompt_beamed",
) -> CompanionHeatingResult:
    """3D IBS-mediated companion irradiation from a swept-back ``IBSSurfaceMesh``.

    Each active IBS facet intercepts pulsar wind power
    ``dP_j = (L_H / (4 pi)) * wind_flux_j * dA_j`` and re-radiates toward the
    companion surface under one of three prescriptions:
    - ``"prompt_beamed"``: power-conserving Gaussian beam of width
      ``sigma_r = 1 / Gamma_2`` around ``prompt_dir``, numerically normalised
      over 4 pi sr (accurate to ``< 0.1%`` across all ``Gamma_2 >= 1``);
    - ``"prompt_beamed_rs16"``: adds the Romani & Sanchez (2016) Section 2
      ``1 / Gamma_2`` shock-weakening surface-brightness factor on each facet;
    - ``"isotropic_ibs"``: isotropic re-radiation from the swept-back shock
      surface (``dP_j / (4 pi s^2)``).
    """
    l_val, a_val = float(l_heat_erg_s), float(a_cm)
    if not (np.isfinite(l_val) and np.isfinite(a_val)) or l_val < 0.0 or a_val <= 0.0:
        raise ValueError("l_heat_erg_s must be finite >= 0 and a_cm must be finite > 0.")
    if reprocess_mode not in ("prompt_beamed", "prompt_beamed_rs16", "isotropic_ibs"):
        raise ValueError(
            "reprocess_mode must be 'prompt_beamed', 'prompt_beamed_rs16', or 'isotropic_ibs'."
        )

    t_base = _gravity_darkened_baseline(comp_mesh, t_night_k, gravity_darkening_beta)

    active = ~ibs_mesh.backside_masked
    s_pos = ibs_mesh.positions[active]  # (M, 3)
    s_dir = ibs_mesh.prompt_dir[active]  # (M, 3)
    s_gam = ibs_mesh.gamma2[active]  # (M,)
    dp_j = (l_val / (4.0 * np.pi)) * (ibs_mesh.wind_flux_incident[active] * ibs_mesh.area[active])
    if reprocess_mode == "prompt_beamed_rs16":
        dp_j = dp_j / s_gam

    # Numerical normalisation of Gaussian beam exp(-0.5 * (theta * Gamma)^2) over 4 pi sr
    # using u = Gamma * theta on [0, min(Gamma * pi, 12)] (error < 0.1% for all Gamma >= 1).
    s_grid = np.linspace(0.0, 1.0, 129)[None, :]  # (1, 129)
    u_max = np.minimum(s_gam * np.pi, 12.0)[:, None]  # (M, 1)
    u_pts = s_grid * u_max  # (M, 129)
    t_pts = u_pts / s_gam[:, None]
    integrand = np.sin(t_pts) * np.exp(-0.5 * u_pts * u_pts)
    beam_norms = (2.0 * np.pi / s_gam) * np.trapezoid(integrand, u_pts, axis=1)
    beam_norms = np.maximum(beam_norms, 2.0 * np.pi / np.maximum(s_gam * s_gam, 1.0) * 1.0e-3)

    c_pos = comp_mesh.positions.reshape(-1, 3)  # (N, 3)
    c_norm = comp_mesh.normals.reshape(-1, 3)  # (N, 3)
    f_flat = np.zeros(c_pos.shape[0], dtype=float)

    chunk = 128
    a2 = a_val**2
    for start in range(0, c_pos.shape[0], chunk):
        cp = c_pos[start : start + chunk]  # (B, 3)
        cn = c_norm[start : start + chunk]  # (B, 3)
        d_vec = cp[:, None, :] - s_pos[None, :, :]
        dist2 = np.sum(d_vec * d_vec, axis=-1)  # (B, M) in units of a^2
        dist = np.sqrt(np.maximum(dist2, 1.0e-10))
        u_sc = d_vec / dist[..., None]  # unit ray from shock to companion

        cos_chi = np.maximum(-np.sum(u_sc * cn[:, None, :], axis=-1), 0.0)
        if reprocess_mode in ("prompt_beamed", "prompt_beamed_rs16"):
            cos_b = np.clip(np.sum(u_sc * s_dir[None, :, :], axis=-1), -1.0, 1.0)
            ang_b = np.arccos(cos_b)
            rad_per_sr = np.exp(-0.5 * (s_gam[None, :] * ang_b) ** 2) / beam_norms[None, :]
        else:
            rad_per_sr = 1.0 / (4.0 * np.pi)

        flux_bm = (dp_j[None, :] * rad_per_sr * cos_chi) / np.maximum(dist2 * a2, 1.0)
        f_flat[start : start + chunk] = np.sum(flux_bm, axis=1)

    f_heat = f_flat.reshape(comp_mesh.area.shape)
    return _summarize_heating(comp_mesh, t_base, f_heat, a_val, l_val)


def _planck_b_lambda(wavelength_cm: float, temp_k: np.ndarray) -> np.ndarray:
    """Planck specific intensity ``B_lambda(T)`` in ``erg s^-1 cm^-2 sr^-1 cm^-1``."""
    x = (H_CGS * C_CGS) / (float(wavelength_cm) * K_B_CGS * np.maximum(temp_k, 500.0))
    # Overflow-safe evaluation for very cold facets
    return (2.0 * H_CGS * C_CGS**2 / (float(wavelength_cm) ** 5)) / np.expm1(np.minimum(x, 700.0))


def synthesize_companion_light_curves(
    comp_mesh: RocheCompanionMesh,
    t_eff_k: np.ndarray,
    phases: np.ndarray,
    inclination_rad: float,
    a_cm: float,
    distance_kpc: float,
    *,
    bands: tuple[str, ...] = ("B", "V", "R"),
    limb_darkening_u: float = 0.5,
    a_v_mag: float = 0.0,
) -> dict[str, np.ndarray]:
    """Synthesize limb-darkened BVR apparent-magnitude orbital light curves.

    Uses exact facet projection ``mu = max(n_c . k_hat, 0)``, linear limb
    darkening ``I(mu) = B_lambda(T_eff) [1 - u (1 - mu)]`` (normalised by
    ``1 - u / 3`` for flux conservation), and Cardelli et al. (1989) extinction.
    Zero points follow standard Vega/Bessell effective fluxes so differential
    magnitudes, colors, and amplitudes are physically calibrated.
    """
    ph = np.asarray(phases, dtype=float)
    if ph.ndim != 1 or ph.size == 0 or not np.all(np.isfinite(ph)):
        raise ValueError("phases must be a finite non-empty 1D array.")
    if not (np.isfinite(a_cm) and np.isfinite(distance_kpc)) or a_cm <= 0.0 or distance_kpc <= 0.0:
        raise ValueError("a_cm and distance_kpc must be finite and strictly positive.")
    if not np.isfinite(limb_darkening_u) or not (0.0 <= limb_darkening_u <= 1.0):
        raise ValueError("limb_darkening_u must be finite and lie in [0, 1].")
    if not np.isfinite(a_v_mag) or a_v_mag < 0.0:
        raise ValueError("a_v_mag must be finite and non-negative.")

    k_vecs = observer_direction(ph, float(inclination_rad))  # (P, 3)
    normals = comp_mesh.normals.reshape(-1, 3)  # (N, 3)
    areas_cm2 = comp_mesh.area.reshape(-1) * (float(a_cm) ** 2)
    t_flat = np.asarray(t_eff_k, dtype=float).reshape(-1)
    if not np.all(np.isfinite(t_flat)) or np.any(t_flat <= 0.0):
        raise ValueError("t_eff_k must be finite and strictly positive.")

    mu = np.maximum(k_vecs @ normals.T, 0.0)  # (P, N)
    ld_factor = (1.0 - limb_darkening_u * (1.0 - mu)) / (1.0 - limb_darkening_u / 3.0)
    proj_area = (mu * ld_factor) * areas_cm2[None, :]  # (P, N)

    d_cm = float(distance_kpc) * float((1.0 * u.kpc).to_value(u.cm))
    # Bessell et al. (1998) Vega zero-point fluxes f_lambda,0 (erg s^-1 cm^-2 cm^-1)
    vega_flam0 = {
        "B": 6.32e-9 * 1.0e8,
        "V": 3.631e-9 * 1.0e8,
        "R": 2.177e-9 * 1.0e8,
    }

    mags: dict[str, np.ndarray] = {}
    for band in bands:
        b_key = band.upper()
        if b_key not in BAND_EFF_WAVELENGTH_CM:
            raise ValueError(f"Unsupported band {band!r}; use 'B', 'V', or 'R'.")
        lam_cm = BAND_EFF_WAVELENGTH_CM[b_key]
        b_lam = _planck_b_lambda(lam_cm, t_flat)
        f_lam = (proj_area @ b_lam) / (d_cm**2)
        ext_mag = float(a_v_mag) * BAND_EXTINCTION_AV_RATIO[b_key]
        mags[b_key] = -2.5 * np.log10(np.maximum(f_lam, 1.0e-300) / vega_flam0[b_key]) + ext_mag
    return mags


def measure_optical_max_phase_shift(
    phases: np.ndarray,
    magnitudes: np.ndarray,
) -> float:
    """Measure phase shift ``Delta phi = phi_max - 0.5`` of optical maximum (minimum magnitude).

    Uses parabolic sub-grid refinement around the brightest phase bin on ``[0, 1)``.
    """
    ph = np.asarray(phases, dtype=float)
    mag = np.asarray(magnitudes, dtype=float)
    if ph.ndim != 1 or mag.ndim != 1 or ph.size != mag.size or ph.size < 3:
        raise ValueError("phases and magnitudes must be 1D arrays of equal length >= 3.")
    if not (np.all(np.isfinite(ph)) and np.all(np.isfinite(mag))):
        raise ValueError("phases and magnitudes must be strictly finite.")
    if float(np.ptp(mag)) <= 1.0e-12:
        raise ValueError("magnitudes are constant; optical maximum phase is undefined.")
    ph = ph % 1.0
    order = np.argsort(ph)
    ph, mag = ph[order], mag[order]
    if np.any(np.diff(ph) <= 1.0e-12) or (1.0 - float(ph[-1]) + float(ph[0])) <= 1.0e-12:
        raise ValueError("phases modulo 1 must be strictly distinct.")
    idx = int(np.argmin(mag))
    n = ph.size
    i_prev = (idx - 1) % n
    i_next = (idx + 1) % n
    x0 = float(ph[idx])
    xm = float(ph[i_prev]) - (1.0 if i_prev > idx else 0.0)
    xp = float(ph[i_next]) + (1.0 if i_next < idx else 0.0)
    ym, y0, yp = float(mag[i_prev]), float(mag[idx]), float(mag[i_next])
    # Exact vertex of parabola through shifted points (xm - x0, ym), (0, y0), (xp - x0, yp)
    hm = xm - x0
    hp = xp - x0
    if abs(hm) < 1.0e-15 or abs(hp) < 1.0e-15 or abs(hp - hm) < 1.0e-15:
        phi_max = x0
    else:
        a_coef, b_coef, _ = np.polyfit([hm, 0.0, hp], [ym, y0, yp], 2)
        if a_coef > 0.0:
            dx_v = float(np.clip(-b_coef / (2.0 * a_coef), hm, hp))
            phi_max = x0 + dx_v
        else:
            phi_max = x0
    shift = ((phi_max - 0.5 + 0.5) % 1.0) - 0.5
    return float(shift)


def companion_evaporation_budget(
    beta: float,
    v_rel: float,
    edot_erg_s: float,
    x_lt_s: float,
    period_s: float,
    inclination_rad: float,
    q_mass_ratio: float,
    m_companion_msun: float,
) -> EvaporationBudget:
    """Compute companion wind speed, mass-loss rate ``Mdot``, and evaporation time ``tau_evap``.

    Computes both the physically exact relative-orbital-velocity budget
    ``v_orb = (1 + q) v_1`` and the pulsar-velocity formula
    ``(beta Edot P_B sin i) / (2 pi c^2 x v_Rel)`` printed in Romani & Sanchez
    (2016) Section 5 (which omits the ``(1 + q)`` denominator factor).
    """
    vals = (beta, v_rel, edot_erg_s, x_lt_s, period_s, q_mass_ratio, m_companion_msun)
    if any(not np.isfinite(v) or v <= 0.0 for v in vals):
        raise ValueError("All physical inputs must be finite and strictly positive.")
    inc_v = float(inclination_rad)
    if not np.isfinite(inc_v) or inc_v <= 0.0 or inc_v >= np.pi:
        raise ValueError("inclination_rad must lie strictly inside (0, pi).")
    sin_i = float(np.sin(inc_v))
    if sin_i <= 1.0e-6:
        raise ValueError("sin(inclination_rad) must be > 1e-6.")
    v1_cgs = (2.0 * np.pi * C_CGS * float(x_lt_s)) / (float(period_s) * sin_i)
    v_orb_cgs = (1.0 + float(q_mass_ratio)) * v1_cgs
    v_wind_cgs = float(v_rel) * v_orb_cgs
    if v1_cgs >= C_CGS or v_orb_cgs >= C_CGS or v_wind_cgs >= C_CGS:
        raise ValueError(
            "Unphysical superluminal orbital or wind speed implied by inclination_rad/v_rel."
        )
    mdot_exact_g_s = (float(beta) * float(edot_erg_s)) / (C_CGS * v_wind_cgs)
    mdot_v1_g_s = (float(beta) * float(edot_erg_s)) / (C_CGS * float(v_rel) * v1_cgs)

    mdot_exact_msun_yr = float(mdot_exact_g_s * YR_S / M_SUN_G)
    mdot_v1_msun_yr = float(mdot_v1_g_s * YR_S / M_SUN_G)
    tau_myr = float((float(m_companion_msun) / mdot_exact_msun_yr) / 1.0e6)
    return EvaporationBudget(
        v_pulsar_kms=float(v1_cgs / 1.0e5),
        v_orb_relative_kms=float(v_orb_cgs / 1.0e5),
        v_wind_kms=float(v_wind_cgs / 1.0e5),
        mdot_exact_msun_yr=mdot_exact_msun_yr,
        mdot_v1_omitting_1pq_msun_yr=mdot_v1_msun_yr,
        tau_evap_myr=tau_myr,
    )


def companion_dipole_channeling_field_g(
    edot_erg_s: float | np.ndarray,
    a_cm: float | np.ndarray,
    r0_over_rc: float | np.ndarray,
) -> np.ndarray:
    """Minimum companion surface dipole field ``B_C`` required to magnetically duct the IBS.

    Solves ``[B_C (r_0 / r_C)^(-3)]^2 / (8 pi) = Edot / (4 pi a^2 c)``, giving
    ``B_C = sqrt(2 Edot / (c a^2)) * (r_0 / r_C)^3`` (Romani & Sanchez 2016 Section 5).
    """
    ed = np.asarray(edot_erg_s, dtype=float)
    a = np.asarray(a_cm, dtype=float)
    rat = np.asarray(r0_over_rc, dtype=float)
    if (
        not (np.all(np.isfinite(ed)) and np.all(np.isfinite(a)) and np.all(np.isfinite(rat)))
        or np.any(ed <= 0.0)
        or np.any(a <= 0.0)
        or np.any(rat <= 0.0)
    ):
        raise ValueError("edot_erg_s, a_cm, and r0_over_rc must be finite and strictly positive.")
    return np.asarray(np.sqrt(2.0 * ed / (C_CGS * a * a)) * (rat**3), dtype=float)
