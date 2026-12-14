"""Hot-spot pulse profiles on rotating oblate neutron stars with disc occultation.

Integrates bolometric surface emission from circular hot spots over phase using the exact
Schwarzschild rays in `astrolab.schwarzschild_rays` with the Oblate Schwarzschild
approximation: Doppler boosting, aberration, gravitational redshift and light-travel-time
phase remapping (Poutanen & Beloborodov 2006; Bogdanov et al. 2019), plus thin equatorial
accretion-disc geometric occultation (Ibragimov & Poutanen 2009; Mao et al. 2026). Also
provides Poisson profile likelihood utilities for fixed-geometry inference diagnostics.

Unit conventions and frames:
- Lengths in `km`, times in `s`, angles in `rad`, spin frequency in `Hz`, mass in `Msun`.
- Spot colatitude `theta` is measured from the rotation axis; the observer lies at
  inclination `inc_rad` in the northern hemisphere (`0 <= inc < pi/2`).
- Phases are rotational phase in `[0, 1)`; fluxes are in arbitrary units for a comoving
  intensity `I'(mu') = 1 + h mu'` (isotropic for `h = 0`), so only profile shapes and
  ratios between profiles computed with identical settings are meaningful.
- Expected counts and observed counts in likelihood helpers are per phase bin.

Failure boundaries: inherits the photon-sphere / single-image limits of the ray module;
spots are sampled on finite solid-angle meshes (convergence is the caller's responsibility);
`beam_h < -1` (negative intensity) is rejected.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import gammaln

from astrolab.schwarzschild_rays import (
    SchwarzschildRayTable,
    equatorial_crossing,
    oblate_surface,
    schwarzschild_radius_km,
)

FloatArray = NDArray[np.float64]


def _pos_scalar(value: float, name: str) -> float:
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive")
    return val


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


def two_spot_bolometric_profile(
    mass_msun: float,
    r_eq_km: float,
    spin_hz: float,
    inc_rad: float,
    theta_p_rad: float,
    theta_s_rad: float,
    zeta_p_rad: float,
    zeta_s_rad: float,
    r_in_km: float,
    n_ph: int,
    n_rad: int,
    n_az: int,
    oblate: bool = True,
    beam_h: float = 0.0,
    crossing_method: str = "beloborodov",
    phase_shift: float = 0.0,
    ray_table: SchwarzschildRayTable | None = None,
    oblate_cache: OblateRayCache | None = None,
) -> dict[str, FloatArray]:
    """Sum a primary spot (azimuth 0) and a secondary spot (azimuth pi) bolometric profile.

    Both spots share the star, inclination, beaming, disc inner radius `r_in_km`, phase grid
    and ray machinery; their colatitudes (`theta_p_rad`, `theta_s_rad`) and angular radii
    (`zeta_p_rad`, `zeta_s_rad`) are independent (antipodal spots: `theta_s = pi - theta_p`).
    Returns `phases` plus unblocked (`*_no`) and disc-occulted (`*_occ`) profiles for the
    primary (`p1`), secondary (`p2`) and their sum (`tot`), in the arbitrary flux units of
    `compute_spot_pulse_profile`.
    """
    common = {
        "n_phases": n_ph,
        "n_radial": n_rad,
        "n_azim": n_az,
        "oblate": oblate,
        "beam_h": beam_h,
        "crossing_method": crossing_method,
        "ray_table": ray_table,
        "oblate_cache": oblate_cache,
        "phase_shift": phase_shift,
    }
    p1 = compute_spot_pulse_profile(
        mass_msun, r_eq_km, spin_hz, inc_rad, theta_p_rad, 0.0, zeta_p_rad, r_in_km, **common
    )
    p2 = compute_spot_pulse_profile(
        mass_msun, r_eq_km, spin_hz, inc_rad, theta_s_rad, np.pi, zeta_s_rad, r_in_km, **common
    )
    return {
        "phases": p1["phases"],
        "p1_no": p1["flux_no_occ"],
        "p1_occ": p1["flux_occ"],
        "p2_no": p2["flux_no_occ"],
        "p2_occ": p2["flux_occ"],
        "tot_no": p1["flux_no_occ"] + p2["flux_no_occ"],
        "tot_occ": p1["flux_occ"] + p2["flux_occ"],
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


def poisson_profile_nll(counts: ArrayLike, model: ArrayLike, floor: float = 1e-12) -> float:
    """Exact Poisson negative log-likelihood `-sum[n ln(lam) - lam - ln(n!)]` over phase bins.

    `counts` are observed (or Asimov expected, possibly non-integer) non-negative counts per bin
    and `model` are non-negative expected counts `lam`. Raises `ValueError` on shape mismatch,
    non-finite entries, negative counts/models, or non-positive `floor`; `floor` is applied only
    to valid zero/near-zero expected bins so `0 * ln(0)` remains finite.
    """
    if not np.isfinite(floor) or floor <= 0.0:
        raise ValueError(f"floor must be finite and strictly positive, got {floor!r}")
    n = np.asarray(counts, dtype=np.float64)
    lam_raw = np.asarray(model, dtype=np.float64)
    if n.ndim != 1 or lam_raw.shape != n.shape or n.size == 0:
        raise ValueError("counts and model must be non-empty 1D arrays of matching shape")
    if not (np.all(np.isfinite(n)) and np.all(np.isfinite(lam_raw))):
        raise ValueError("counts and model must be finite")
    if np.any(n < 0.0) or np.any(lam_raw < 0.0):
        raise ValueError("counts and model must be non-negative")
    lam = np.maximum(lam_raw, floor)
    return float(-np.sum(n * np.log(lam) - lam - gammaln(n + 1.0)))


def asimov_profile_likelihood_grid(
    counts: ArrayLike,
    templates: ArrayLike,
    valid: ArrayLike | None = None,
    relative: bool = False,
    norm_tol: float = 1e-6,
) -> FloatArray:
    """Poisson NLL of fixed-shape profile templates scaled to the observed total counts.

    `templates` has shape `(*grid_shape, n_bins)` with each valid template finite, non-negative,
    and normalized to unit sum (within `norm_tol`), so every grid point uses expected counts
    `lam = template * sum(counts)` (shape-only likelihood; total counts carry no information).
    `counts` may be Asimov (noiseless expected) or Poisson-drawn. Invalid grid points
    (`valid == False`, e.g. unphysical parameters) return NaN; unexpected NaN/negative/unnormalized
    values inside `valid == True` points raise `ValueError`. With `relative=True` returns
    `Delta(-ln L) = NLL - nanmin(NLL)`.
    """
    c = np.asarray(counts, dtype=np.float64)
    tmpl = np.asarray(templates, dtype=np.float64)
    if c.ndim != 1 or c.size == 0 or tmpl.shape[-1] != c.size:
        raise ValueError("templates must have shape (*grid_shape, n_bins) matching counts")
    if not np.all(np.isfinite(c)) or np.any(c < 0.0):
        raise ValueError("counts must be finite and non-negative")
    grid_shape = tmpl.shape[:-1]
    ok = np.ones(grid_shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if ok.shape != grid_shape:
        raise ValueError("valid must match the template grid shape")
    c_tot = float(np.sum(c))
    out = np.full(grid_shape, np.nan)
    for idx in np.ndindex(grid_shape):
        if ok[idx]:
            t_vec = tmpl[idx]
            if not np.all(np.isfinite(t_vec)) or np.any(t_vec < 0.0):
                raise ValueError(f"valid template at {idx} contains negative or non-finite values")
            t_sum = float(np.sum(t_vec))
            if not np.isclose(t_sum, 1.0, rtol=0.0, atol=norm_tol):
                raise ValueError(
                    f"valid template at {idx} must sum to 1 within {norm_tol:g}, got {t_sum:.6g}"
                )
            out[idx] = poisson_profile_nll(c, t_vec * c_tot)
    if relative:
        if not np.any(ok):
            raise ValueError("cannot compute relative NLL with zero valid grid points")
        out = out - np.nanmin(out)
    return out
