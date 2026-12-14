"""Relativistic one-form (higher-form) resistive MHD constitutive layer.

Clean-room Apache-2.0 tensor algebra and state conversion for the BDNK-completed
one-form resistive RMHD formulation of Lier, Jain, Armas & Porth (2025,
Phys. Rev. D 112, 083059, arXiv:2501.04638).

Conventions
-----------
- Minkowski signature ``(-, +, +, +)``, flat Cartesian lab frame, Heaviside-Lorentz
  units with ``c = 1`` so that ``p_mag = b^2 / 2``.
- Fluid velocity enters as the spatial four-velocity ``u^i = Gamma v^i``
  (``Gamma = sqrt(1 + u^2)``); ``b^mu`` is the comoving magnetic four-vector
  with ``u_mu b^mu = 0`` and ``b^t = (u . b) / Gamma``.
- Ideal-gas closure ``w = rho + gamma_hat / (gamma_hat - 1) p`` with
  ``gamma_hat > 1``.
- Conserved 11-vector ``U = (D, m^k, E, B^k, b^k)`` where ``D = rho Gamma``,
  ``(E, m^k) = T^{t mu}`` (total energy *including* rest mass), and
  ``B^k = J^{tk}`` is the lab-frame field.
- Isotropic resistivity ``r >= 0`` and BDNK relaxation time ``tau > 0``; the
  explicit magnetic source ``b_dot`` exists only when the relaxation matrix
  ``M`` is positive definite (``tau + (tau - r) u^2 > 0``).

Contents
--------
- Orthogonal ``b^mu``, ideal stress-energy ``T^{mu nu}``, full isotropic
  dissipative + BDNK one-form current ``J^{mu nu}``.
- Relaxation matrix ``M`` and its exact Sherman-Morrison inverse for ``b_dot``.
- Primitive-to-conserved packing and both independent Appendix F
  conservative-to-primitive Newton-Raphson solvers: ``3Dui`` (Eqs. F5-F6)
  and ``3D-Gamma-xi-bt`` (Eqs. F1-F4), each with an independent ``T^{t mu}``
  reconstitution and thermal-pressure conditioning audit.

References
----------
- Lier, Jain, Armas & Porth (2025), Phys. Rev. D 112, 083059 (arXiv:2501.04638)
- Grozdanov, Hofman & Iqbal (2017), Phys. Rev. D 95, 096003
- Bemfica, Disconzi & Noronha (2018); Kovtun (2019) (BDNK causality)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "ETA_METRIC",
    "PrimitiveRecoveryResult",
    "lorentz_from_u",
    "magnetic_four_vector",
    "ideal_stress_energy",
    "one_form_current",
    "magnetic_source_matrix",
    "solve_magnetic_time_derivative",
    "primitive_to_conserved",
    "conserved_to_primitive_3dui",
    "conserved_to_primitive_scalar",
]

ETA_METRIC: np.ndarray = np.diag([-1.0, 1.0, 1.0, 1.0])


@dataclass(frozen=True)
class PrimitiveRecoveryResult:
    """Result of one-form RMHD conservative-to-primitive inversion."""

    rho: np.ndarray
    p: np.ndarray
    u_vec: np.ndarray  # shape (..., 3)
    gamma: np.ndarray
    b_t: np.ndarray
    converged: np.ndarray
    max_residual: np.ndarray
    n_iter: np.ndarray
    recon_residual: np.ndarray
    p_condition: np.ndarray


def _require_positive_scalar(value: float, name: str) -> float:
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return val


def _require_nonnegative_scalar(value: float, name: str) -> float:
    val = float(value)
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return val


def _require_finite_scalar(value: float, name: str) -> float:
    val = float(value)
    if not np.isfinite(val):
        raise ValueError(f"{name} must be finite.")
    return val


def _require_gamma_hat(gamma_hat: float) -> float:
    gh = float(gamma_hat)
    if not np.isfinite(gh) or gh <= 1.0:
        raise ValueError("Adiabatic index gamma_hat must be finite and > 1.")
    return gh


def _require_finite_array(arr: np.ndarray, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=float)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values.")
    return out


def lorentz_from_u(u_vec: np.ndarray) -> np.ndarray:
    """Compute Lorentz factor Gamma = sqrt(1 + u^2) from spatial four-velocity u^i."""
    u = np.asarray(u_vec, dtype=float)
    if u.shape[-1] != 3:
        raise ValueError("u_vec must have final axis of length 3.")
    if not np.all(np.isfinite(u)):
        raise ValueError("u_vec must be finite.")
    return np.sqrt(1.0 + np.sum(u * u, axis=-1))


def magnetic_four_vector(
    u_vec: np.ndarray, b_vec: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (Gamma, b^t, b^2) enforcing orthogonality u_mu b^mu = 0."""
    u = np.asarray(u_vec, dtype=float)
    b = np.asarray(b_vec, dtype=float)
    if u.shape[-1] != 3 or b.shape[-1] != 3:
        raise ValueError("u_vec and b_vec must have final axis of length 3.")
    if not (np.all(np.isfinite(u)) and np.all(np.isfinite(b))):
        raise ValueError("u_vec and b_vec must be finite.")
    gamma = np.sqrt(1.0 + np.sum(u * u, axis=-1))
    b_t = np.sum(u * b, axis=-1) / gamma
    # Numerically non-negative b^2 = |b|^2 - (u.b)^2/Gamma^2 >= |b|^2 / Gamma^2 >= 0
    b_sq = np.maximum(0.0, np.sum(b * b, axis=-1) - b_t * b_t)
    return gamma, b_t, b_sq


def ideal_stress_energy(
    rho: np.ndarray,
    p: np.ndarray,
    u_vec: np.ndarray,
    b_vec: np.ndarray,
    gamma_hat: float,
) -> dict[str, np.ndarray]:
    """Compute ideal RMHD stress-energy T^{mu nu} and conserved densities."""
    gh = _require_gamma_hat(gamma_hat)
    rho_a = _require_finite_array(rho, "rho")
    p_a = _require_finite_array(p, "p")
    u = _require_finite_array(u_vec, "u_vec")
    b = _require_finite_array(b_vec, "b_vec")
    if np.any(rho_a <= 0.0) or np.any(p_a <= 0.0):
        raise ValueError("rho and p must be strictly positive.")

    gamma, b_t, b_sq = magnetic_four_vector(u, b)
    a_g = gh / (gh - 1.0)
    w = rho_a + a_g * p_a
    w_tot = w + b_sq
    p_tot = p_a + 0.5 * b_sq

    u4 = np.concatenate([gamma[..., None], u], axis=-1)
    b4 = np.concatenate([b_t[..., None], b], axis=-1)
    t_mn = (
        w_tot[..., None, None] * u4[..., :, None] * u4[..., None, :]
        + p_tot[..., None, None] * ETA_METRIC
        - b4[..., :, None] * b4[..., None, :]
    )
    return {
        "gamma": gamma,
        "b_t": b_t,
        "b_sq": b_sq,
        "w": w,
        "D": rho_a * gamma,
        "m_vec": t_mn[..., 0, 1:],
        "E": t_mn[..., 0, 0],
        "T": t_mn,
    }


def magnetic_source_matrix(
    u_vec: np.ndarray, r: float, tau: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the 3x3 relaxation matrix M and its analytic eigenvalues.

    ``M = [tau + (tau - r) u^2] I + (r - tau) u u^T``
    has longitudinal eigenvalue ``tau`` and transverse eigenvalue
    ``tau + (tau - r) u^2`` (multiplicity 2).
    """
    r_val = float(r)
    if not np.isfinite(r_val) or r_val < 0.0:
        raise ValueError("r must be finite and non-negative.")
    tau_val = _require_positive_scalar(tau, "tau")
    u = np.asarray(u_vec, dtype=float)
    if u.shape[-1] != 3 or not np.all(np.isfinite(u)):
        raise ValueError("u_vec must be finite with final axis of length 3.")

    u_sq = np.sum(u * u, axis=-1)
    lam_perp = tau_val + (tau_val - r_val) * u_sq
    lam_par = np.full_like(lam_perp, tau_val)
    eye = np.eye(3, dtype=float)
    m_mat = lam_perp[..., None, None] * eye + (r_val - tau_val) * (
        u[..., :, None] * u[..., None, :]
    )
    return m_mat, lam_par, lam_perp


def solve_magnetic_time_derivative(
    u_vec: np.ndarray, rhs: np.ndarray, r: float, tau: float
) -> np.ndarray:
    """Solve M b_dot = rhs analytically via the exact Sherman-Morrison inverse."""
    r_val = _require_nonnegative_scalar(r, "r")
    tau_val = _require_positive_scalar(tau, "tau")
    u = _require_finite_array(u_vec, "u_vec")
    rhs_a = _require_finite_array(rhs, "rhs")
    if u.shape[-1] != 3 or rhs_a.shape[-1] != 3:
        raise ValueError("u_vec and rhs must have final axis of length 3.")

    u_sq = np.sum(u * u, axis=-1)
    alpha = tau_val + (tau_val - r_val) * u_sq
    if np.any(alpha <= 0.0):
        raise ValueError("Magnetic source matrix M is singular or non-positive-definite.")
    u_dot_rhs = np.sum(u * rhs_a, axis=-1)
    return (rhs_a + ((tau_val - r_val) / tau_val) * u_dot_rhs[..., None] * u) / alpha[..., None]


def one_form_current(
    u_vec: np.ndarray,
    b_vec: np.ndarray,
    du_dmu: np.ndarray,
    db_dmu: np.ndarray,
    dlnT_dmu: np.ndarray,
    r: float,
    tau: float,
) -> np.ndarray:
    """Evaluate full isotropic BDNK one-form antisymmetric current J^{mu nu}.

    Inputs
    ------
    u_vec, b_vec : shape ``(..., 3)``
        Spatial four-velocity ``u^i`` and comoving magnetic field ``b^i``.
    du_dmu, db_dmu : shape ``(..., 4, 3)``
        Spacetime derivatives ``d_mu u^i`` and ``d_mu b^i`` with ``mu = (t, x, y, z)``.
    dlnT_dmu : shape ``(..., 4)``
        Log-temperature gradient ``d_mu ln(T) = d_mu ln(p) - d_mu ln(rho)``.
    r, tau : float
        Isotropic resistivity ``r >= 0`` and BDNK relaxation time ``tau >= 0``.

    Returns
    -------
    J : shape ``(..., 4, 4)``
        Antisymmetric tensor ``J^{mu nu} = J_{(0)}^{mu nu} + J_{(1)}^{mu nu} + J_{BDNK}^{mu nu}``.
    """
    u = _require_finite_array(u_vec, "u_vec")
    b = _require_finite_array(b_vec, "b_vec")
    du = _require_finite_array(du_dmu, "du_dmu")
    db = _require_finite_array(db_dmu, "db_dmu")
    dlnt = _require_finite_array(dlnT_dmu, "dlnT_dmu")
    r_val = _require_nonnegative_scalar(r, "r")
    tau_val = _require_nonnegative_scalar(tau, "tau")
    if u.shape[-1] != 3 or b.shape[-1] != 3:
        raise ValueError("u_vec and b_vec must have final axis 3.")
    if du.shape[-2:] != (4, 3) or db.shape[-2:] != (4, 3) or dlnt.shape[-1] != 4:
        raise ValueError("Gradient shapes must end with (4, 3), (4, 3), and (4,).")
    r, tau = r_val, tau_val

    gamma, b_t, _ = magnetic_four_vector(u, b)
    u4 = np.concatenate([gamma[..., None], u], axis=-1)  # (..., 4)
    b4 = np.concatenate([b_t[..., None], b], axis=-1)  # (..., 4)
    # Covariant b_mu = (-b^t, b^i)
    b4_cov = np.concatenate([-b_t[..., None], b], axis=-1)

    # d_mu Gamma = (u . d_mu u) / Gamma
    dgamma = np.sum(u[..., None, :] * du, axis=-1) / gamma[..., None]  # (..., 4)
    # d_mu b^t = (u . d_mu b + b . d_mu u - b^t d_mu Gamma) / Gamma
    dbt = (
        np.sum(u[..., None, :] * db, axis=-1)
        + np.sum(b[..., None, :] * du, axis=-1)
        - b_t[..., None] * dgamma
    ) / gamma[..., None]

    # Full 4-vector derivatives d_mu u^nu and d_mu b^nu, shape (..., 4, 4)
    du4 = np.concatenate([dgamma[..., None], du], axis=-1)
    db4 = np.concatenate([dbt[..., None], db], axis=-1)
    # Covariant d_mu b_nu = (-d_mu b^t, d_mu b^i)
    db4_cov = np.concatenate([-dbt[..., None], db], axis=-1)

    # Ideal current J_(0)^{mu nu} = u^mu b^nu - u^nu b^mu
    j0 = u4[..., :, None] * b4[..., None, :] - u4[..., None, :] * b4[..., :, None]

    # Thermal curl K_{rho sigma} = (d_rho b_sigma - d_sigma b_rho)
    #   - (b_sigma d_rho lnT - b_rho d_sigma lnT)
    k_cov = (
        db4_cov
        - np.swapaxes(db4_cov, -2, -1)
        - (dlnt[..., :, None] * b4_cov[..., None, :] - dlnt[..., None, :] * b4_cov[..., :, None])
    )
    # Projector P^{mu rho} = g^{mu rho} + u^mu u^rho
    proj = ETA_METRIC + u4[..., :, None] * u4[..., None, :]
    j1 = -r * np.einsum("...mr,...ns,...rs->...mn", proj, proj, k_cov)

    # BDNK term: -tau * (u^mu d_lam J_(0)^{nu lam} - u^nu d_lam J_(0)^{mu lam})
    # d_lam J_(0)^{nu lam} = (d_lam u^nu) b^lam + u^nu (d_lam b^lam)
    #   - (d_lam b^nu) u^lam - b^nu (d_lam u^lam)
    div_b = np.einsum("...ll->...", db4)
    div_u = np.einsum("...ll->...", du4)
    div_j0 = (
        np.einsum("...ln,...l->...n", du4, b4)
        + u4 * div_b[..., None]
        - np.einsum("...ln,...l->...n", db4, u4)
        - b4 * div_u[..., None]
    )
    j_bdnk = -tau * (
        u4[..., :, None] * div_j0[..., None, :] - u4[..., None, :] * div_j0[..., :, None]
    )
    return j0 + j1 + j_bdnk


def primitive_to_conserved(
    rho: np.ndarray,
    p: np.ndarray,
    u_vec: np.ndarray,
    B_vec: np.ndarray,
    b_vec: np.ndarray,
    gamma_hat: float,
) -> np.ndarray:
    """Pack primitives into 11-component conserved state U = (D, m^k, E, B^k, b^k)."""
    st = ideal_stress_energy(rho, p, u_vec, b_vec, gamma_hat)
    b_lab = _require_finite_array(B_vec, "B_vec")
    b_com = _require_finite_array(b_vec, "b_vec")
    if b_lab.shape[-1] != 3 or b_com.shape[-1] != 3:
        raise ValueError("B_vec and b_vec must have final axis of length 3.")
    return np.concatenate(
        [st["D"][..., None], st["m_vec"], st["E"][..., None], b_lab, b_com],
        axis=-1,
    )


def _assess_inversion_closure(
    d_f: np.ndarray,
    m_f: np.ndarray,
    e_f: np.ndarray,
    b_f: np.ndarray,
    rho_out: np.ndarray,
    p_val: np.ndarray,
    u: np.ndarray,
    g: np.ndarray,
    zb: np.ndarray,
    a_g: float,
    gh: float,
    raw_err: np.ndarray,
    tol: float,
    p_cond_jac: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independently reconstitute (D, m, E) and audit exact pressure conditioning."""
    n_pts = len(d_f)
    k_b = np.sum(b_f * b_f, axis=-1)
    e_scale = np.maximum(np.abs(e_f), 1.0e-300)
    m_scale = np.maximum(np.linalg.norm(m_f, axis=-1), e_scale)
    d_scale = np.maximum(np.abs(d_f), 1.0e-300)

    recon_res = np.full(n_pts, np.inf, dtype=float)
    p_cond = np.full(n_pts, np.inf, dtype=float)

    finite_ok = (
        np.isfinite(rho_out)
        & np.isfinite(p_val)
        & np.isfinite(g)
        & np.isfinite(zb)
        & np.all(np.isfinite(u), axis=-1)
        & (rho_out > 0.0)
        & (p_val > 0.0)
        & (g >= 1.0)
        & (d_f > 0.0)
    )
    if np.any(finite_ok):
        idx = np.flatnonzero(finite_ok)
        st = ideal_stress_energy(rho_out[idx], p_val[idx], u[idx], b_f[idx], gh)
        err_d = np.abs(st["D"] - d_f[idx]) / d_scale[idx]
        err_m = np.linalg.norm(st["m_vec"] - m_f[idx], axis=-1) / m_scale[idx]
        err_e = np.abs(st["E"] - e_f[idx]) / e_scale[idx]
        g_err = np.abs(st["gamma"] - g[idx]) / np.maximum(st["gamma"], 1.0)
        bt_scale = np.maximum(np.sqrt(k_b[idx]) * st["gamma"], 1.0e-300)
        bt_err = np.where(k_b[idx] > 0.0, np.abs(st["b_t"] - zb[idx]) / bt_scale, np.abs(zb[idx]))
        recon_res[idx] = np.maximum.reduce([err_d, err_m, err_e, g_err, bt_err])

        # Cancellation condition number (scaled by Gamma^2 relativistic momentum-to-Gamma leverage)
        g_s = st["gamma"]
        zb_s = st["b_t"]
        num_mag = (
            np.abs(e_f[idx])
            + g_s * np.abs(d_f[idx])
            + (g_s * g_s + 0.5) * k_b[idx]
            + (g_s * g_s + 0.5) * zb_s * zb_s
        )
        den_p = np.maximum((a_g * g_s * g_s - 1.0) * p_val[idx], 1.0e-300)
        cond_cancel = (g_s * g_s) * (num_mag / den_p)
        if p_cond_jac is not None:
            p_cond[idx] = np.maximum(cond_cancel, p_cond_jac[idx])
        else:
            p_cond[idx] = cond_cancel

    # Require tight equation residual, T^{t mu} closure, and float64 pressure identifiability
    eps_mach = float(np.finfo(float).eps)
    recon_tol = max(100.0 * tol, 1.0e-10)
    eff_pert = np.maximum(np.maximum(raw_err, recon_res), eps_mach)
    converged = (
        finite_ok & (raw_err <= tol) & (recon_res <= recon_tol) & (p_cond * eff_pert < 1.0e-4)
    )
    return converged, recon_res, p_cond


def conserved_to_primitive_3dui(
    D: np.ndarray,
    m_vec: np.ndarray,
    E_tot: np.ndarray,
    b_vec: np.ndarray,
    gamma_hat: float,
    *,
    u_init: np.ndarray | None = None,
    tol: float = 1.0e-13,
    max_iter: int = 40,
) -> PrimitiveRecoveryResult:
    """Recover (rho, p, u^i) via Appendix F preferred ``3Dui`` Newton-Raphson (Eqs. F5-F6).

    Holds comoving ``b_vec`` fixed while solving the scale-invariant 3D momentum
    residual ``R(u) = D u + G u (a_g p(u) + K_b - z_b^2) - z_b b - m = 0``
    with analytical Jacobian, Armijo backtracking, independent ``T^{t mu}``
    reconstitution, and thermal-pressure conditioning diagnostics.
    """
    gh = _require_gamma_hat(gamma_hat)
    tol_v = _require_positive_scalar(tol, "tol")
    if not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer.")
    a_g = gh / (gh - 1.0)
    d_arr = _require_finite_array(D, "D")
    e_arr = _require_finite_array(E_tot, "E_tot")
    m_arr = _require_finite_array(m_vec, "m_vec")
    b_arr = _require_finite_array(b_vec, "b_vec")
    if m_arr.shape[-1] != 3 or b_arr.shape[-1] != 3:
        raise ValueError("m_vec and b_vec must have final axis 3.")
    if (
        d_arr.shape != e_arr.shape
        or m_arr.shape[:-1] != d_arr.shape
        or b_arr.shape[:-1] != d_arr.shape
    ):
        raise ValueError("D, E_tot, m_vec[..., 3], and b_vec[..., 3] must share batch shape.")

    orig_shape = d_arr.shape
    d_f = d_arr.reshape(-1)
    e_f = e_arr.reshape(-1)
    m_f = m_arr.reshape(-1, 3)
    b_f = b_arr.reshape(-1, 3)
    n_pts = len(d_f)
    k_b = np.sum(b_f * b_f, axis=-1)
    e_scale = np.maximum(np.abs(e_f), 1.0e-300)
    m_scale = np.maximum(np.linalg.norm(m_f, axis=-1), e_scale)

    if u_init is None:
        # Scale-invariant initial velocity estimate from m / |E|
        v0 = m_f / e_scale[:, None]
        v_norm = np.linalg.norm(v0, axis=-1, keepdims=True)
        v0 = np.where(v_norm > 0.99, v0 * (0.99 / np.maximum(v_norm, 1.0e-300)), v0)
        u = v0 / np.sqrt(np.maximum(1.0 - np.sum(v0 * v0, axis=-1, keepdims=True), 1.0e-12))
    else:
        u_in = _require_finite_array(u_init, "u_init")
        if u_in.shape != (*orig_shape, 3):
            raise ValueError("u_init shape must match m_vec shape.")
        u = u_in.reshape(n_pts, 3).copy()

    def _eval_res_and_p(u_cur: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        g = np.sqrt(1.0 + np.sum(u_cur * u_cur, axis=-1))
        zb = np.sum(b_f * u_cur, axis=-1) / g
        num = e_f - g * d_f - (g * g - 0.5) * k_b + (g * g + 0.5) * zb * zb
        den = a_g * g * g - 1.0
        p_val = num / den
        coeff = d_f + g * (a_g * p_val + k_b - zb * zb)
        res = coeff[:, None] * u_cur - zb[:, None] * b_f - m_f
        return res, p_val, g, zb

    def _eval_jac(
        idx: np.ndarray, u_cur: np.ndarray, p_val: np.ndarray, g: np.ndarray, zb: np.ndarray
    ) -> np.ndarray:
        b_s = b_f[idx]
        d_s = d_f[idx]
        kb_s = k_b[idx]
        dg_du = u_cur / g[:, None]
        dzb_du = (b_s - (zb / g)[:, None] * u_cur) / g[:, None]
        den = a_g * g * g - 1.0
        dnum_du = (-d_s - 2.0 * g * kb_s + 2.0 * g * zb * zb)[:, None] * dg_du + (
            2.0 * g * g + 1.0
        )[:, None] * zb[:, None] * dzb_du
        dden_du = (2.0 * a_g * g)[:, None] * dg_du
        dp_du = (dnum_du - p_val[:, None] * dden_du) / den[:, None]

        s_val = a_g * p_val + kb_s - zb * zb
        coeff = d_s + g * s_val
        dcoeff_du = s_val[:, None] * dg_du + g[:, None] * (a_g * dp_du - 2.0 * zb[:, None] * dzb_du)
        eye = np.eye(3, dtype=float)[None, :, :]
        return (
            coeff[:, None, None] * eye
            + u_cur[:, :, None] * dcoeff_du[:, None, :]
            - b_s[:, :, None] * dzb_du[:, None, :]
        )

    n_iter = np.zeros(n_pts, dtype=int)
    res, p_val, g, zb = _eval_res_and_p(u)
    err = np.linalg.norm(res, axis=-1) / m_scale

    for it in range(1, max_iter + 1):
        active = (err > tol_v) & np.isfinite(err)
        if not np.any(active):
            break
        idx = np.flatnonzero(active)
        jac = _eval_jac(idx, u[idx], p_val[idx], g[idx], zb[idx])
        try:
            du = np.linalg.solve(jac, -res[idx][..., None])[..., 0]
        except np.linalg.LinAlgError:
            du = np.zeros_like(u[idx])
            for k_i in range(len(idx)):
                du[k_i], *_ = np.linalg.lstsq(jac[k_i], -res[idx[k_i]], rcond=None)

        step = np.ones(len(idx), dtype=float)
        u_try = u[idx] + du
        for _ in range(12):
            g_s = np.sqrt(1.0 + np.sum(u_try * u_try, axis=-1))
            zb_s = np.sum(b_f[idx] * u_try, axis=-1) / g_s
            p_s = (
                e_f[idx]
                - g_s * d_f[idx]
                - (g_s * g_s - 0.5) * k_b[idx]
                + (g_s * g_s + 0.5) * zb_s * zb_s
            ) / (a_g * g_s * g_s - 1.0)
            c_s = d_f[idx] + g_s * (a_g * p_s + k_b[idx] - zb_s * zb_s)
            res_s = c_s[:, None] * u_try - zb_s[:, None] * b_f[idx] - m_f[idx]
            err_s = np.linalg.norm(res_s, axis=-1) / m_scale[idx]
            improve = np.isfinite(err_s) & (err_s < err[idx])
            if np.all(improve):
                break
            step = np.where(improve, step, 0.5 * step)
            u_try = u[idx] + step[:, None] * du

        u[idx] = u_try
        n_iter[idx] = it
        res, p_val, g, zb = _eval_res_and_p(u)
        err = np.linalg.norm(res, axis=-1) / m_scale

    rho_out = d_f / g
    # Exact Jacobian-propagated thermal-pressure sensitivity ||(dp/du) J^{-1}|| * m_scale / p
    p_cond_jac = np.full(n_pts, np.inf, dtype=float)
    valid_j = np.isfinite(p_val) & (p_val > 0.0) & np.all(np.isfinite(u), axis=-1)
    if np.any(valid_j):
        j_idx = np.flatnonzero(valid_j)
        jac_f = _eval_jac(j_idx, u[j_idx], p_val[j_idx], g[j_idx], zb[j_idx])
        dg_du = u[j_idx] / g[j_idx, None]
        dzb_du = (b_f[j_idx] - (zb[j_idx] / g[j_idx])[:, None] * u[j_idx]) / g[j_idx, None]
        den_f = a_g * g[j_idx] ** 2 - 1.0
        dnum_du = (-d_f[j_idx] - 2.0 * g[j_idx] * k_b[j_idx] + 2.0 * g[j_idx] * zb[j_idx] ** 2)[
            :, None
        ] * dg_du + (2.0 * g[j_idx] ** 2 + 1.0)[:, None] * zb[j_idx, None] * dzb_du
        dp_du = (dnum_du - p_val[j_idx, None] * (2.0 * a_g * g[j_idx])[:, None] * dg_du) / den_f[
            :, None
        ]
        try:
            sens = np.linalg.solve(np.swapaxes(jac_f, -2, -1), dp_du[..., None])[..., 0]
            p_cond_jac[j_idx] = (
                np.linalg.norm(sens, axis=-1) * m_scale[j_idx] / np.maximum(p_val[j_idx], 1.0e-300)
            )
        except np.linalg.LinAlgError:
            for k_i, pt in enumerate(j_idx):
                try:
                    s_i = np.linalg.solve(jac_f[k_i].T, dp_du[k_i])
                    p_cond_jac[pt] = float(
                        np.linalg.norm(s_i) * m_scale[pt] / max(p_val[pt], 1e-300)
                    )
                except np.linalg.LinAlgError:
                    p_cond_jac[pt] = np.inf

    converged, recon_res, p_cond = _assess_inversion_closure(
        d_f, m_f, e_f, b_f, rho_out, p_val, u, g, zb, a_g, gh, err, tol_v, p_cond_jac=p_cond_jac
    )
    return PrimitiveRecoveryResult(
        rho=rho_out.reshape(orig_shape),
        p=p_val.reshape(orig_shape),
        u_vec=u.reshape((*orig_shape, 3)),
        gamma=g.reshape(orig_shape),
        b_t=zb.reshape(orig_shape),
        converged=converged.reshape(orig_shape),
        max_residual=err.reshape(orig_shape),
        n_iter=n_iter.reshape(orig_shape),
        recon_residual=recon_res.reshape(orig_shape),
        p_condition=p_cond.reshape(orig_shape),
    )


def conserved_to_primitive_scalar(
    D: np.ndarray,
    m_vec: np.ndarray,
    E_tot: np.ndarray,
    b_vec: np.ndarray,
    gamma_hat: float,
    *,
    tol: float = 1.0e-13,
    max_iter: int = 60,
) -> PrimitiveRecoveryResult:
    """Independent Appendix F ``3D-Gamma-xi-bt`` inversion (Eqs. F1-F4).

    Solves the 3 scale-invariant scalar equations F_1, F_2, F_3 for
    x = (Gamma, xi, b^t) with analytical Jacobian, damped feasible backtracking,
    independent ``T^{t mu}`` reconstitution, and pressure-conditioning audit.
    """
    gh = _require_gamma_hat(gamma_hat)
    tol_v = _require_positive_scalar(tol, "tol")
    if not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer.")
    a_g = gh / (gh - 1.0)
    d_arr = _require_finite_array(D, "D")
    e_arr = _require_finite_array(E_tot, "E_tot")
    m_arr = _require_finite_array(m_vec, "m_vec")
    b_arr = _require_finite_array(b_vec, "b_vec")
    if m_arr.shape[-1] != 3 or b_arr.shape[-1] != 3:
        raise ValueError("m_vec and b_vec must have final axis 3.")
    if (
        d_arr.shape != e_arr.shape
        or m_arr.shape[:-1] != d_arr.shape
        or b_arr.shape[:-1] != d_arr.shape
    ):
        raise ValueError("D, E_tot, m_vec[..., 3], and b_vec[..., 3] must share batch shape.")
    orig_shape = d_arr.shape

    d_f = d_arr.reshape(-1)
    e_f = e_arr.reshape(-1)
    m_f = m_arr.reshape(-1, 3)
    b_f = b_arr.reshape(-1, 3)
    n_pts = len(d_f)
    k_b = np.sum(b_f * b_f, axis=-1)
    m_sq = np.sum(m_f * m_f, axis=-1)
    m_dot_b = np.sum(m_f * b_f, axis=-1)

    # Scale-invariant dimensional normalizers for F1 [E*b], F2 [E^2], F3 [E]
    e_scale = np.maximum(np.abs(e_f), 1.0e-300)
    b_norm = np.sqrt(np.maximum(k_b, 0.0))
    s1 = np.maximum.reduce(
        [np.abs(m_dot_b), np.sqrt(np.maximum(m_sq * k_b, 0.0)), e_scale * b_norm, e_scale * e_scale]
    )
    s2 = np.maximum(m_sq, e_scale * e_scale)
    s3 = e_scale
    xi_floor = 1.0e-30 * e_scale

    # Scale-invariant starts: rest-proximate guess + high-Gamma relativistic fallback
    def _run_scalar_newton(
        g0: np.ndarray, xi0: np.ndarray, zb0: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        g_c, xi_c, zb_c = g0.copy(), xi0.copy(), zb0.copy()
        it_c = np.zeros(n_pts, dtype=int)
        f_v, err_c, z_b, p_v = _eval(g_c, xi_c, zb_c)
        for it in range(1, max_iter + 1):
            active = (err_c > tol_v) & np.isfinite(err_c)
            if not np.any(active):
                break
            idx = np.flatnonzero(active)
            gv, xiv, zbv = g_c[idx], xi_c[idx], zb_c[idx]
            kbv, dfv, zv, pv = k_b[idx], d_f[idx], z_b[idx], p_v[idx]

            dz_dg = 2.0 * gv * (kbv - zbv * zbv)
            dz_dxi = np.ones_like(gv)
            dz_dzb = -2.0 * gv * gv * zbv
            dp_dg = -dfv / (a_g * gv * gv) - 2.0 * pv / gv
            dp_dxi = 1.0 / (a_g * gv * gv)

            jac = np.empty((len(idx), 3, 3), dtype=float)
            jac[:, 0, 0] = zbv * dz_dg
            jac[:, 0, 1] = zbv * dz_dxi
            jac[:, 0, 2] = (zv - kbv) + zbv * dz_dzb
            c_z2 = 2.0 * ((1.0 - 1.0 / (gv * gv)) * zv - zbv * zbv)
            jac[:, 1, 0] = 2.0 * zv * zv / (gv**3) + c_z2 * dz_dg
            jac[:, 1, 1] = c_z2 * dz_dxi
            jac[:, 1, 2] = c_z2 * dz_dzb - 2.0 * zbv * (2.0 * zv - kbv)
            jac[:, 2, 0] = dz_dg - dp_dg
            jac[:, 2, 1] = dz_dxi - dp_dxi
            jac[:, 2, 2] = dz_dzb - zbv

            row_s = np.stack([s1[idx], s2[idx], s3[idx]], axis=-1)
            jac_s = jac / row_s[:, :, None]
            rhs_s = -f_v[idx] / row_s
            try:
                dx = np.linalg.solve(jac_s, rhs_s[..., None])[..., 0]
            except np.linalg.LinAlgError:
                dx = np.zeros_like(rhs_s)
                for k_i in range(len(idx)):
                    if np.all(np.isfinite(jac_s[k_i])) and np.all(np.isfinite(rhs_s[k_i])):
                        dx[k_i], *_ = np.linalg.lstsq(jac_s[k_i], rhs_s[k_i], rcond=None)
            dx = np.where(np.isfinite(dx), dx, 0.0)

            step = np.ones(len(idx), dtype=float)
            for _ in range(14):
                g_t = np.clip(gv + step * dx[:, 0], 1.0, 1.0e6)
                xi_t = np.maximum(xi_floor[idx], xiv + step * dx[:, 1])
                zb_t = zbv + step * dx[:, 2]
                z_t = xi_t + g_t * g_t * (kbv - zb_t * zb_t)
                p_t = (xi_t - g_t * dfv) / (a_g * g_t * g_t)
                f1_t = zb_t * (z_t - kbv) - m_dot_b[idx]
                f2_t = (
                    (1.0 - 1.0 / (g_t * g_t)) * z_t * z_t
                    - zb_t * zb_t * (2.0 * z_t - kbv)
                    - m_sq[idx]
                )
                f3_t = (
                    xi_t
                    + (g_t * g_t - 0.5) * kbv
                    - (g_t * g_t + 0.5) * zb_t * zb_t
                    - p_t
                    - e_f[idx]
                )
                err_t = np.sqrt(
                    (f1_t / s1[idx]) ** 2 + (f2_t / s2[idx]) ** 2 + (f3_t / s3[idx]) ** 2
                )
                improve = np.isfinite(err_t) & (err_t < err_c[idx])
                if np.all(improve):
                    break
                step = np.where(improve, step, 0.5 * step)

            g_c[idx] = np.clip(gv + step * dx[:, 0], 1.0, 1.0e6)
            xi_c[idx] = np.maximum(xi_floor[idx], xiv + step * dx[:, 1])
            zb_c[idx] = zbv + step * dx[:, 2]
            it_c[idx] = it
            f_v, err_c, z_b, p_v = _eval(g_c, xi_c, zb_c)
        return g_c, xi_c, zb_c, err_c, z_b, p_v, it_c

    def _eval(
        gv: np.ndarray, xiv: np.ndarray, zbv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        z_big = xiv + gv * gv * (k_b - zbv * zbv)
        p_v = (xiv - gv * d_f) / (a_g * gv * gv)
        f1 = zbv * (z_big - k_b) - m_dot_b
        f2 = (1.0 - 1.0 / (gv * gv)) * z_big * z_big - zbv * zbv * (2.0 * z_big - k_b) - m_sq
        f3 = xiv + (gv * gv - 0.5) * k_b - (gv * gv + 0.5) * zbv * zbv - p_v - e_f
        f_raw = np.stack([f1, f2, f3], axis=-1)
        f_norm = np.sqrt((f1 / s1) ** 2 + (f2 / s2) ** 2 + (f3 / s3) ** 2)
        return f_raw, f_norm, z_big, p_v

    # Start 1: low-velocity rest-proximate guess (scale-invariant!)
    g_a = np.full(n_pts, 1.05, dtype=float)
    xi_a = np.maximum(e_f - 0.5 * k_b, np.maximum(1.05 * np.maximum(d_f, 0.0), xi_floor))
    zb_a = np.zeros(n_pts, dtype=float)
    g, xi, zb, err, z_big, p_val, n_iter = _run_scalar_newton(g_a, xi_a, zb_a)

    # Start 2: for any points not yet converged with valid p > 0, try high-Gamma relativistic guess
    need_b = ~((err <= tol_v) & np.isfinite(p_val) & (p_val > 0.0))
    if np.any(need_b):
        v_est = np.minimum(0.995, np.sqrt(m_sq) / e_scale)
        g_b = np.maximum(1.1, 1.0 / np.sqrt(np.maximum(1.0 - v_est * v_est, 1.0e-12)))
        z_b0 = np.maximum(e_f + 0.5 * k_b, xi_floor)
        zb_b = np.clip(
            m_dot_b / np.maximum(z_b0 - k_b, xi_floor), -0.95 * b_norm * g_b, 0.95 * b_norm * g_b
        )
        xi_b = np.maximum(
            e_f - (g_b * g_b - 0.5) * k_b + (g_b * g_b + 0.5) * zb_b * zb_b,
            np.maximum(1.05 * g_b * np.maximum(d_f, 0.0), xi_floor),
        )
        g2, xi2, zb2, err2, z2, p2, it2 = _run_scalar_newton(g_b, xi_b, zb_b)
        take_b = need_b & np.isfinite(err2) & ((err2 < err) | ~np.isfinite(err)) & (p2 > 0.0)
        g = np.where(take_b, g2, g)
        xi = np.where(take_b, xi2, xi)
        zb = np.where(take_b, zb2, zb)
        err = np.where(take_b, err2, err)
        z_big = np.where(take_b, z2, z_big)
        p_val = np.where(take_b, p2, p_val)
        n_iter = np.where(take_b, it2, n_iter)

    safe_z = np.where(np.abs(z_big) > 1.0e-300, z_big, np.nan)
    u_rec = (g / safe_z)[:, None] * (m_f + zb[:, None] * b_f)
    rho_out = d_f / g
    converged, recon_res, p_cond = _assess_inversion_closure(
        d_f, m_f, e_f, b_f, rho_out, p_val, u_rec, g, zb, a_g, gh, err, tol_v
    )
    return PrimitiveRecoveryResult(
        rho=rho_out.reshape(orig_shape),
        p=p_val.reshape(orig_shape),
        u_vec=u_rec.reshape((*orig_shape, 3)),
        gamma=g.reshape(orig_shape),
        b_t=zb.reshape(orig_shape),
        converged=converged.reshape(orig_shape),
        max_residual=err.reshape(orig_shape),
        n_iter=n_iter.reshape(orig_shape),
        recon_residual=recon_res.reshape(orig_shape),
        p_condition=p_cond.reshape(orig_shape),
    )
