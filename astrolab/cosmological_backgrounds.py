"""Cosmological diffuse background integration and population attribution.

Evaluates isotropic extragalactic multimessenger intensities from comoving
source populations ``tilde_rho(x, u; z)`` convolved with rest-frame source
spectra ``S(eps; x, u) = eps * L_eps(eps; x, u)`` in flat Lambda-CDM, and
computes marginal contribution distributions and energy-dependent effective
source properties ``(lambda_Edd^eff, L_X^eff, z^eff)(E)``.

Units & conventions
-------------------
- ``E_obs``, ``eps_src`` : observed and source-frame particle energies [GeV]
- ``S_src`` : source-frame spectral luminosity ``eps * L_eps`` [erg s^-1]
- ``tilde_rho`` : comoving population density [Mpc^-3 dex^-2]
- ``E2_phi`` : diffuse intensity ``E^2 Phi(E)`` [GeV cm^-2 s^-1 sr^-1]
- ``Phi(E)`` : differential flux [GeV^-1 cm^-2 s^-1 sr^-1]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

C_KM_S: float = 299792.458
MPC_TO_CM: float = 3.0856775814913673e24
ERG_TO_GEV: float = 1.0 / 1.602176634e-3
LN10: float = float(np.log(10.0))


@dataclass(frozen=True)
class DiffuseBackgroundResult:
    """Output of a cosmological population-convolved diffuse background integral.

    ``log_lx_active`` and ``log_lambda_active`` record the exact subdomain grids
    (including interpolated boundary endpoints when limits are non-grid-aligned),
    so ``np.trapezoid(d_e2phi_dlog_lx_active, log_lx_active, axis=1)`` and
    ``np.trapezoid(d_e2phi_dlog_lambda_active, log_lambda_active, axis=1)``
    independently recover ``e2_phi_gev_cm2_s_sr`` with zero hidden masks.
    """

    e_obs_gev: FloatArray  # shape (N_E,)
    e2_phi_gev_cm2_s_sr: FloatArray  # shape (N_E,)
    phi_per_gev_cm2_s_sr: FloatArray  # shape (N_E,)
    log_lambda_active: FloatArray  # shape (N_u_act,)
    log_lx_active: FloatArray  # shape (N_x_act,)
    d_e2phi_dlog_lambda_active: FloatArray  # shape (N_E, N_u_act)
    d_e2phi_dlog_lx_active: FloatArray  # shape (N_E, N_x_act)
    d_e2phi_dlog_lambda: FloatArray  # shape (N_E, N_u_full), zero outside limits
    d_e2phi_dlog_lx: FloatArray  # shape (N_E, N_x_full), zero outside limits
    d_e2phi_dlog_z: FloatArray  # shape (N_E, N_z)
    d_e2phi_dz: FloatArray  # shape (N_E, N_z)


def hubble_ez_flat_lcdm(
    z: ArrayLike,
    *,
    omega_m: float = 0.3,
    omega_lambda: float = 0.7,
) -> FloatArray:
    """Dimensionless Hubble expansion rate ``h(z) = sqrt(Omega_m (1+z)^3 + Omega_Lambda)``."""
    zv = np.asarray(z, dtype=np.float64)
    return np.sqrt(omega_m * np.power(1.0 + zv, 3.0) + omega_lambda)


def hubble_distance_cm(h0_km_s_mpc: float = 70.0) -> float:
    """Hubble distance ``c / H_0`` in cm."""
    return (C_KM_S / h0_km_s_mpc) * MPC_TO_CM


def comoving_intensity_prefactor_cgs(h0_km_s_mpc: float = 70.0) -> float:
    """Prefactor ``(c / (4 pi H_0)) * Mpc^-3`` in ``cm^-2 sr^-1`` (per Mpc^-3 density)."""
    d_h_cm = hubble_distance_cm(h0_km_s_mpc)
    return d_h_cm / (4.0 * np.pi * (MPC_TO_CM**3))


def _log_interp_last_axis(
    eps_target: FloatArray,
    eps_grid: FloatArray,
    values: FloatArray,
) -> FloatArray:
    """Log-log linear interpolation of non-negative spectra along the last axis."""
    log_g = np.log(eps_grid)
    log_t = np.log(eps_target)
    in_bounds = (log_t >= log_g[0]) & (log_t <= log_g[-1])

    idx_hi = np.clip(np.searchsorted(log_g, log_t, side="right"), 1, log_g.size - 1)
    idx_lo = idx_hi - 1
    w = (log_t - log_g[idx_lo]) / (log_g[idx_hi] - log_g[idx_lo])
    w = np.clip(w, 0.0, 1.0)

    v_lo = np.take(values, idx_lo, axis=-1)
    v_hi = np.take(values, idx_hi, axis=-1)

    both_pos = (v_lo > 0.0) & (v_hi > 0.0)
    lin = (1.0 - w) * v_lo + w * v_hi
    log_interp = np.exp(
        (1.0 - w) * np.log(np.maximum(v_lo, 1.0e-300)) + w * np.log(np.maximum(v_hi, 1.0e-300))
    )
    out = np.where(both_pos, log_interp, lin)
    out = np.where(in_bounds, out, 0.0)
    return np.asarray(out, dtype=np.float64)


def _linear_interp_axis(
    grid: FloatArray,
    target_grid: FloatArray,
    arr: FloatArray,
    axis: int,
) -> FloatArray:
    """Linearly interpolate ``arr`` along ``axis`` from ``grid`` onto ``target_grid``."""
    idx_hi = np.clip(np.searchsorted(grid, target_grid, side="right"), 1, grid.size - 1)
    idx_lo = idx_hi - 1
    w = np.clip((target_grid - grid[idx_lo]) / (grid[idx_hi] - grid[idx_lo]), 0.0, 1.0)
    v_lo = np.take(arr, idx_lo, axis=axis)
    v_hi = np.take(arr, idx_hi, axis=axis)
    shape = [1] * arr.ndim
    shape[axis] = target_grid.size
    w_b = w.reshape(shape)
    return np.asarray((1.0 - w_b) * v_lo + w_b * v_hi, dtype=np.float64)


def _build_subdomain_grid(
    grid: FloatArray,
    limits: tuple[float, float] | None,
) -> tuple[FloatArray, NDArray[np.bool_]]:
    """Build exact subdomain grid inserting boundary endpoints if non-grid-aligned."""
    if limits is None:
        return grid.copy(), np.ones(grid.size, dtype=bool)
    lo = max(float(limits[0]), float(grid[0]))
    hi = min(float(limits[1]), float(grid[-1]))
    if hi <= lo:
        raise ValueError(
            f"Empty integration subdomain [{lo}, {hi}] on grid [{grid[0]}, {grid[-1]}]."
        )
    interior = grid[(grid > lo + 1.0e-12) & (grid < hi - 1.0e-12)]
    sub = np.concatenate([[lo], interior, [hi]])
    mask = (grid >= lo - 1.0e-12) & (grid <= hi + 1.0e-12)
    return sub.astype(np.float64), mask


def _trapz_weights(arr: FloatArray) -> FloatArray:
    if arr.size < 2:
        return np.zeros_like(arr)
    w = np.zeros_like(arr)
    dx = np.diff(arr)
    w[0] = 0.5 * dx[0]
    w[-1] = 0.5 * dx[-1]
    if arr.size > 2:
        w[1:-1] = 0.5 * (dx[:-1] + dx[1:])
    return w


def integrate_diffuse_background(
    e_obs_gev: ArrayLike,
    z_grid: ArrayLike,
    log_lx_grid: ArrayLike,
    log_lambda_grid: ArrayLike,
    rho_joint_mpc3_dex2: ArrayLike,
    eps_src_gev: ArrayLike,
    source_sed_erg_s: ArrayLike,
    *,
    f_ct: float = 1.5,
    h0_km_s_mpc: float = 70.0,
    omega_m: float = 0.3,
    omega_lambda: float = 0.7,
    log_lx_limits: tuple[float, float] | None = None,
    log_lambda_limits: tuple[float, float] | None = None,
    formulation: str = "sed",
) -> DiffuseBackgroundResult:
    """Integrate cosmological diffuse intensity and marginal population weights.

    Implements Wei et al. (2026) Eqs. (17) and (21)-(23). When ``log_lx_limits``
    or ``log_lambda_limits`` are provided, exact boundary endpoints are inserted
    via linear interpolation on the population/source tables without renormalizing
    ``rho_joint_mpc3_dex2``, preventing boundary shrinkage and ensuring exact
    closure when integrating ``d_e2phi_dlog_*_active`` over ``log_*_active``.
    """
    e_obs = np.asarray(e_obs_gev, dtype=np.float64)
    zv = np.asarray(z_grid, dtype=np.float64)
    xg = np.asarray(log_lx_grid, dtype=np.float64)
    ug = np.asarray(log_lambda_grid, dtype=np.float64)
    rho = np.asarray(rho_joint_mpc3_dex2, dtype=np.float64)
    eps_g = np.asarray(eps_src_gev, dtype=np.float64)
    s_src = np.asarray(source_sed_erg_s, dtype=np.float64)

    if rho.shape != (zv.size, xg.size, ug.size):
        raise ValueError(
            f"rho_joint shape {rho.shape} != (N_z={zv.size}, N_x={xg.size}, N_u={ug.size})."
        )
    if s_src.shape != (xg.size, ug.size, eps_g.size):
        raise ValueError(
            f"source_sed shape {s_src.shape} != (N_x={xg.size}, N_u={ug.size}, N_eps={eps_g.size})."
        )

    xg_sub, x_mask = _build_subdomain_grid(xg, log_lx_limits)
    ug_sub, u_mask = _build_subdomain_grid(ug, log_lambda_limits)

    rho_sub = _linear_interp_axis(xg, xg_sub, rho, axis=1)
    rho_sub = _linear_interp_axis(ug, ug_sub, rho_sub, axis=2)
    s_sub = _linear_interp_axis(xg, xg_sub, s_src, axis=0)
    s_sub = _linear_interp_axis(ug, ug_sub, s_sub, axis=1)

    s_sub_gev = s_sub * ERG_TO_GEV
    l_over_eps_sub = s_sub_gev / (eps_g[None, None, :] ** 2)

    pref = f_ct * comoving_intensity_prefactor_cgs(h0_km_s_mpc)
    ez = hubble_ez_flat_lcdm(zv, omega_m=omega_m, omega_lambda=omega_lambda)

    wz = _trapz_weights(zv)
    wx = _trapz_weights(xg_sub)
    wu = _trapz_weights(ug_sub)

    ne = e_obs.size
    d_e2phi_dz = np.zeros((ne, zv.size), dtype=np.float64)
    d_e2phi_dx_sub = np.zeros((ne, xg_sub.size), dtype=np.float64)
    d_e2phi_du_sub = np.zeros((ne, ug_sub.size), dtype=np.float64)

    for iz in range(zv.size):
        zp1 = 1.0 + zv[iz]
        eps_emit = zp1 * e_obs
        if formulation == "sed":
            spec_e = _log_interp_last_axis(eps_emit, eps_g, s_sub_gev)
            z_factor = pref / (ez[iz] * zp1**2)
            w_z = (z_factor * rho_sub[iz])[:, :, None] * spec_e
        elif formulation == "differential":
            lo_e = _log_interp_last_axis(eps_emit, eps_g, l_over_eps_sub)
            z_factor = pref / ez[iz]
            w_z = (z_factor * rho_sub[iz])[:, :, None] * lo_e * (e_obs[None, None, :] ** 2)
        else:
            raise ValueError("formulation must be 'sed' or 'differential'.")

        d_e2phi_dz[:, iz] = np.einsum("i,j,ije->e", wx, wu, w_z)
        d_e2phi_dx_sub += wz[iz] * np.einsum("j,ije->ei", wu, w_z)
        d_e2phi_du_sub += wz[iz] * np.einsum("i,ije->ej", wx, w_z)

    e2_phi = np.einsum("z,ez->e", wz, d_e2phi_dz)
    phi = np.where(e_obs > 0.0, e2_phi / np.maximum(e_obs**2, 1.0e-300), 0.0)

    # Full-grid embedding for convenience (interpolated onto full grid inside active limits)
    d_e2phi_dlog_lx = np.zeros((ne, xg.size), dtype=np.float64)
    if np.any(x_mask):
        d_e2phi_dlog_lx[:, x_mask] = _linear_interp_axis(xg_sub, xg[x_mask], d_e2phi_dx_sub, axis=1)
    d_e2phi_dlog_lambda = np.zeros((ne, ug.size), dtype=np.float64)
    if np.any(u_mask):
        d_e2phi_dlog_lambda[:, u_mask] = _linear_interp_axis(
            ug_sub, ug[u_mask], d_e2phi_du_sub, axis=1
        )

    d_e2phi_dlog_z = LN10 * zv[None, :] * d_e2phi_dz

    return DiffuseBackgroundResult(
        e_obs_gev=e_obs,
        e2_phi_gev_cm2_s_sr=e2_phi,
        phi_per_gev_cm2_s_sr=phi,
        log_lambda_active=ug_sub,
        log_lx_active=xg_sub,
        d_e2phi_dlog_lambda_active=d_e2phi_du_sub,
        d_e2phi_dlog_lx_active=d_e2phi_dx_sub,
        d_e2phi_dlog_lambda=d_e2phi_dlog_lambda,
        d_e2phi_dlog_lx=d_e2phi_dlog_lx,
        d_e2phi_dlog_z=d_e2phi_dlog_z,
        d_e2phi_dz=d_e2phi_dz,
    )


def _argmax_with_parabolic_refinement(
    grid: FloatArray,
    weights_2d: FloatArray,
    *,
    subgrid: bool = True,
) -> FloatArray:
    """Find per-row peak location along ``grid`` with optional 3-point log-parabolic refinement."""
    ne, ng = weights_2d.shape
    peaks = np.full(ne, np.nan, dtype=np.float64)
    for ie in range(ne):
        row = weights_2d[ie]
        k = int(np.argmax(row))
        if row[k] <= 0.0:
            continue
        if subgrid and 0 < k < ng - 1 and row[k - 1] > 0.0 and row[k + 1] > 0.0:
            y0, y1, y2 = np.log(row[k - 1 : k + 2])
            denom = y0 - 2.0 * y1 + y2
            if denom < -1.0e-12:
                shift = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
                step = grid[k + 1] - grid[k] if shift >= 0.0 else grid[k] - grid[k - 1]
                peaks[ie] = grid[k] + shift * step
                continue
        peaks[ie] = grid[k]
    return peaks


def effective_population_contributors(
    result: DiffuseBackgroundResult,
    log_lambda_grid: ArrayLike | None = None,
    log_lx_grid: ArrayLike | None = None,
    z_grid: ArrayLike | None = None,
    *,
    subgrid: bool = True,
) -> dict[str, FloatArray]:
    """Extract unsmoothed energy-dependent effective contributors (Wei+2026 Eq. 22).

    Uses the exact active subdomain marginals ``d_e2phi_dlog_lambda_active`` and
    ``d_e2phi_dlog_lx_active`` from ``result`` so peaks are never distorted by
    grid clipping.
    """
    if z_grid is None:
        raise ValueError("z_grid must be provided.")
    zv = np.asarray(z_grid, dtype=np.float64)

    u_pk = _argmax_with_parabolic_refinement(
        result.log_lambda_active, result.d_e2phi_dlog_lambda_active, subgrid=subgrid
    )
    x_pk = _argmax_with_parabolic_refinement(
        result.log_lx_active, result.d_e2phi_dlog_lx_active, subgrid=subgrid
    )
    pos_z = zv > 0.0
    z_pk_log = _argmax_with_parabolic_refinement(
        np.log10(zv[pos_z]), result.d_e2phi_dlog_z[:, pos_z], subgrid=subgrid
    )

    return {
        "lambda_eff": np.power(10.0, u_pk),
        "lx_eff": np.power(10.0, x_pk),
        "z_eff": np.power(10.0, z_pk_log),
    }
