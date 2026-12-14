"""Cold reproduction of Lier, Jain, Armas & Porth (2025), PRD 112, 083059.

Reproduces four core pillars cleanly from scratch in pure NumPy/SciPy under
Apache-2.0 (zero GPL/BHAC code):
1. Fig. 1 (b2-128.pdf): Boosted 1D one-form telegraph wave (u^x=1, r=tau=0.1,
   t_end=0.4) with TVD RK2, Koren reconstruction, centered interface gradients,
   exact analytic Lorentz-boosted ghost cells, and 1D mesh convergence.
2. Fig. 2 (Telegraph2DboostedConvergence.pdf): Rotated, boosted 2D one-form
   telegraph wave (tan(alpha)=2, u^y=0.5, r=tau=0.2, t_end=0.8) with Tóth (2000)
   cell-centered Flux-Constrained Transport (FCT) verifying second-order L1/Linf
   convergence and machine-precision corner divergence preservation.
3. Fig. 3 (BriuWu.pdf): Transverse relativistic Brio-Wu shock tube (gamma_hat=2,
   B^x=0, t_end=0.4) comparing three independent solvers across eta = 1e-2, 1e-3,
   1e-4: explicit One-form RMHD (no stiff Ampère source), Traditional Maxwell-Ohm
   RMHD (SSP2-IMEX2 implicit electric relaxation), and Ideal RMHD, with exact
   flux-compensated conservation audits.
4. Fig. 4 (Appendix B/F & Orszag-Tang audit): Finite-kappa Alfvén cubic dispersion,
   repaired Eq. (B9d) magnetosonic wavefronts vs. 6-variable generalized eigenproblem
   (exposing superluminal 1.3229c / 1.0300c states), causality map in (tau/r, b^2/w),
   3Dui vs. 3D-Gamma-xi-bt inversion stress test, and Orszag-Tang initial energy split.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from astrolab._io import add_output_argument, output_directory
from astrolab.resistive_rmhd import (
    alfven_dispersion_roots,
    boosted_telegraph_1d,
    conserved_to_primitive_3dui,
    conserved_to_primitive_scalar,
    hll_flux,
    koren_reconstruct_1d,
    linearized_front_eigenvalues,
    magnetosonic_front_speeds,
    one_form_current,
    primitive_to_conserved,
    rotated_boosted_telegraph_2d,
    solve_magnetic_time_derivative,
)

SCALES: dict[str, dict[str, object]] = {
    "test": {
        "n1d_list": (32, 64),
        "n1d_plot": 64,
        "n2d_list": (16, 32),
        "t2d_end": 0.4,
        "n_bw": 64,
        "t_bw": 0.16,
    },
    "default": {
        "n1d_list": (32, 64, 128),
        "n1d_plot": 128,
        "n2d_list": (64, 128, 256),
        "t2d_end": 0.8,
        "n_bw": 256,
        "t_bw": 0.4,
    },
    "paper": {
        "n1d_list": (32, 64, 128, 256),
        "n1d_plot": 128,
        "n2d_list": (64, 128, 256, 512),
        "t2d_end": 0.8,
        "n_bw": 512,
        "t_bw": 0.4,
    },
}


# ---------------------------------------------------------------------------
# 1. Boosted 1D One-Form Telegraph Wave (Paper Fig. 1)
# ---------------------------------------------------------------------------
def _evolve_telegraph_1d(
    nx: int,
    *,
    t_end: float = 0.4,
    cfl: float = 0.3,
    u_x: float = 1.0,
    k: float = float(2.0 * np.pi),
    r: float = 0.1,
    tau: float = 0.1,
) -> dict[str, np.ndarray]:
    """Evolve boosted 1D inert one-form wave on [-0.5, 0.5] with TVD RK2 + Koren."""
    ng = 2
    dx = 1.0 / nx
    x_full = -0.5 + (np.arange(-ng, nx + ng, dtype=float) + 0.5) * dx
    x_int = x_full[ng:-ng]

    init = boosted_telegraph_1d(x_int, 0.0, u_x=u_x, k=k, r=r, tau=tau)
    big_b = init["B_y"].copy()
    small_b = init["b_y"].copy()

    gamma = float(np.sqrt(1.0 + u_x * u_x))
    u_cell = np.zeros((nx + 2 * ng, 3), dtype=float)
    u_cell[:, 0] = u_x
    u_face = np.zeros((nx + 1, 3), dtype=float)
    u_face[:, 0] = u_x
    zero_du_c = np.zeros((nx + 2 * ng, 4, 3), dtype=float)
    zero_dt_c = np.zeros((nx + 2 * ng, 4), dtype=float)
    zero_du_f = np.zeros((nx + 1, 4, 3), dtype=float)
    zero_dt_f = np.zeros((nx + 1, 4), dtype=float)

    def _fill_ghosts(
        b_lab: np.ndarray, b_com: np.ndarray, t_val: float
    ) -> tuple[np.ndarray, np.ndarray]:
        bf = np.empty(nx + 2 * ng, dtype=float)
        sf = np.empty(nx + 2 * ng, dtype=float)
        bf[ng:-ng] = b_lab
        sf[ng:-ng] = b_com
        gl = boosted_telegraph_1d(x_full[:ng], t_val, u_x=u_x, k=k, r=r, tau=tau)
        gr = boosted_telegraph_1d(x_full[-ng:], t_val, u_x=u_x, k=k, r=r, tau=tau)
        bf[:ng], sf[:ng] = gl["B_y"], gl["b_y"]
        bf[-ng:], sf[-ng:] = gr["B_y"], gr["b_y"]
        return bf, sf

    def _rhs(b_lab: np.ndarray, b_com: np.ndarray, t_val: float) -> tuple[np.ndarray, np.ndarray]:
        bf, sf = _fill_ghosts(b_lab, b_com, t_val)
        # Centered spatial gradient d_x b^y at all cells (using 1-sided at outer ghost edge)
        dbx_c = np.zeros(nx + 2 * ng, dtype=float)
        dbx_c[1:-1] = (sf[2:] - sf[:-2]) / (2.0 * dx)
        dbx_c[0] = (sf[1] - sf[0]) / dx
        dbx_c[-1] = (sf[-1] - sf[-2]) / dx

        b_vec_c = np.zeros((nx + 2 * ng, 3), dtype=float)
        b_vec_c[:, 1] = sf
        db_dmu_c = np.zeros((nx + 2 * ng, 4, 3), dtype=float)
        db_dmu_c[:, 1, 1] = dbx_c  # d_x b^y
        j_prime_c = one_form_current(u_cell, b_vec_c, zero_du_c, db_dmu_c, zero_dt_c, r, tau)
        rhs_b = np.zeros((nx + 2 * ng, 3), dtype=float)
        rhs_b[:, 1] = bf - j_prime_c[:, 0, 2]
        b_dot_c = solve_magnetic_time_derivative(u_cell, rhs_b, r, tau)[:, 1]

        # Reconstruct (B^y, b^y, b_dot^y) to the nx+1 interior faces (i=ng-1..nx+ng-2)
        b_l, b_r = koren_reconstruct_1d(bf)
        s_l, s_r = koren_reconstruct_1d(sf)
        bd_l, bd_r = koren_reconstruct_1d(b_dot_c)
        # Exact centered spatial gradient at face i+1/2
        dbx_f = (sf[ng : ng + nx + 1] - sf[ng - 1 : ng + nx]) / dx

        def _face_jxy(s_f: np.ndarray, bd_f: np.ndarray) -> np.ndarray:
            bv = np.zeros((nx + 1, 3), dtype=float)
            bv[:, 1] = s_f
            dbm = np.zeros((nx + 1, 4, 3), dtype=float)
            dbm[:, 0, 1] = bd_f
            dbm[:, 1, 1] = dbx_f
            return one_form_current(u_face, bv, zero_du_f, dbm, zero_dt_f, r, tau)[:, 1, 2]

        f_l = _face_jxy(s_l, bd_l)
        f_r = _face_jxy(s_r, bd_r)
        flux = hll_flux(b_l, b_r, f_l, f_r, s_l=-1.0, s_r=1.0)
        dB_dt = -(flux[1:] - flux[:-1]) / dx
        return dB_dt, b_dot_c[ng:-ng]

    t = 0.0
    dt_nom = min(cfl * dx, 0.4 * tau)
    steps = 0
    while t < t_end - 1.0e-14:
        dt = min(dt_nom, t_end - t)
        k1_b, k1_s = _rhs(big_b, small_b, t)
        b1 = big_b + dt * k1_b
        s1 = small_b + dt * k1_s
        k2_b, k2_s = _rhs(b1, s1, t + dt)
        big_b = 0.5 * (big_b + b1 + dt * k2_b)
        small_b = 0.5 * (small_b + s1 + dt * k2_s)
        t += dt
        steps += 1

    exact = boosted_telegraph_1d(x_int, t_end, u_x=u_x, k=k, r=r, tau=tau)
    err_b = small_b - exact["b_y"]
    _ = gamma
    return {
        "x": x_int,
        "b_y_init": init["b_y"],
        "b_y_num": small_b,
        "b_y_exact": exact["b_y"],
        "B_y_num": big_b,
        "B_y_exact": exact["B_y"],
        "l1": np.array(float(np.mean(np.abs(err_b))), dtype=float),
        "linf": np.array(float(np.max(np.abs(err_b))), dtype=float),
        "steps": np.array(steps, dtype=int),
    }


# ---------------------------------------------------------------------------
# 2. Rotated, Boosted 2D One-Form Telegraph Wave + Tóth FCT (Paper Fig. 2)
# ---------------------------------------------------------------------------
def _evolve_telegraph_2d(
    nx: int,
    *,
    t_end: float = 0.8,
    cfl: float = 0.3,
    tan_alpha: float = 2.0,
    u_y_rot: float = 0.5,
    k: float = float(2.0 * np.pi),
    r: float = 0.2,
    tau: float = 0.2,
) -> dict[str, np.ndarray]:
    """Evolve rotated, boosted 2D one-form wave on [-0.5,0.5]x[-0.25,0.25] with FCT."""
    ny = nx // 2
    ng = 3
    dx = 1.0 / nx
    dy = 0.5 / ny
    x_full = -0.5 + (np.arange(-ng, nx + ng, dtype=float) + 0.5) * dx
    y_full = -0.25 + (np.arange(-ng, ny + ng, dtype=float) + 0.5) * dy
    xf, yf = np.meshgrid(x_full, y_full, indexing="ij")
    xi, yi = xf[ng:-ng, ng:-ng], yf[ng:-ng, ng:-ng]

    init = rotated_boosted_telegraph_2d(
        xi, yi, 0.0, tan_alpha=tan_alpha, u_y=u_y_rot, k=k, r=r, tau=tau
    )
    bx_lab = init["B_x"].copy()
    by_lab = init["B_y"].copy()
    bx_com = init["b_x"].copy()
    by_com = init["b_y"].copy()

    # Constant lab spatial four-velocity u = (u_x, u_y, 0)
    ux_val = float(init["u_x"][0, 0])
    uy_val = float(init["u_y"][0, 0])
    gamma = float(np.sqrt(1.0 + ux_val**2 + uy_val**2))
    inv_g = 1.0 / gamma
    # Exact constant 2D algebraic specialization of one_form_current
    # (verified in verify.py against one_form_current):
    # Since u = (ux, uy, 0) and T are constant:
    #   b_t = (ux*bx + uy*by)/G, J_(0)^{mu nu} = u^mu b^nu - u^nu b^mu
    # Precompute constant 3x3 M^{-1} (depends only on u, r, tau)
    u3 = np.array([ux_val, uy_val, 0.0], dtype=float)
    alpha_m = tau + (tau - r) * (ux_val**2 + uy_val**2)
    m_inv_2x2 = (
        np.eye(2) + ((tau - r) / tau) * np.outer([ux_val, uy_val], [ux_val, uy_val])
    ) / alpha_m

    # Precompute constant linear coefficients of (bx, by, dbx_dt, dby_dt,
    # dbx_dx, dby_dx, dbx_dy, dby_dy) by probing one_form_current on basis vectors.
    def _extract_linear_coeffs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract exact linear map from 8 features to (J^{tx}, J^{ty}, J^{xy})."""
        zero_du = np.zeros((4, 3), dtype=float)
        zero_dt = np.zeros(4, dtype=float)
        # Basis: 0:bx, 1:by, 2:dbx_dt, 3:dby_dt, 4:dbx_dx, 5:dby_dx, 6:dbx_dy, 7:dby_dy
        c_tx = np.zeros(8, dtype=float)
        c_ty = np.zeros(8, dtype=float)
        c_xy = np.zeros(8, dtype=float)
        for idx_f in range(8):
            b3 = np.zeros(3, dtype=float)
            db4 = np.zeros((4, 3), dtype=float)
            if idx_f == 0:
                b3[0] = 1.0
            elif idx_f == 1:
                b3[1] = 1.0
            elif idx_f == 2:
                db4[0, 0] = 1.0
            elif idx_f == 3:
                db4[0, 1] = 1.0
            elif idx_f == 4:
                db4[1, 0] = 1.0
            elif idx_f == 5:
                db4[1, 1] = 1.0
            elif idx_f == 6:
                db4[2, 0] = 1.0
            elif idx_f == 7:
                db4[2, 1] = 1.0
            j = one_form_current(u3, b3, zero_du, db4, zero_dt, r, tau)
            c_tx[idx_f] = j[0, 1]
            c_ty[idx_f] = j[0, 2]
            c_xy[idx_f] = j[1, 2]
        return c_tx, c_ty, c_xy

    c_tx, c_ty, c_xy = _extract_linear_coeffs()

    # Precompute ghost-only coordinates so analytic boundary evaluations skip the interior
    ghost_mask = np.ones((nx + 2 * ng, ny + 2 * ng), dtype=bool)
    ghost_mask[ng:-ng, ng:-ng] = False
    xg = xf[ghost_mask]
    yg = yf[ghost_mask]
    bxf_buf = np.empty((nx + 2 * ng, ny + 2 * ng), dtype=float)
    byf_buf = np.empty((nx + 2 * ng, ny + 2 * ng), dtype=float)
    sxf_buf = np.empty((nx + 2 * ng, ny + 2 * ng), dtype=float)
    syf_buf = np.empty((nx + 2 * ng, ny + 2 * ng), dtype=float)

    def _fill_ghosts(
        bxl: np.ndarray,
        byl: np.ndarray,
        bxc: np.ndarray,
        byc: np.ndarray,
        t_val: float,
        dt_stage1: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ex = rotated_boosted_telegraph_2d(
            xg, yg, t_val, tan_alpha=tan_alpha, u_y=u_y_rot, k=k, r=r, tau=tau
        )
        if dt_stage1 > 0.0:
            # Carpenter-Kennedy RK2 Stage-1 ghost compatibility:
            # U_ghost^(1) = U_exact(t) + dt * dU_exact/dt(t) removes O(dt^2/dx) boundary jump!
            eps_t = 1.0e-6
            ep = rotated_boosted_telegraph_2d(
                xg, yg, t_val + eps_t, tan_alpha=tan_alpha, u_y=u_y_rot, k=k, r=r, tau=tau
            )
            em = rotated_boosted_telegraph_2d(
                xg, yg, t_val - eps_t, tan_alpha=tan_alpha, u_y=u_y_rot, k=k, r=r, tau=tau
            )
            bxf_buf[ghost_mask] = ex["B_x"] + dt_stage1 * (ep["B_x"] - em["B_x"]) / (2.0 * eps_t)
            byf_buf[ghost_mask] = ex["B_y"] + dt_stage1 * (ep["B_y"] - em["B_y"]) / (2.0 * eps_t)
            sxf_buf[ghost_mask] = ex["b_x"] + dt_stage1 * (ep["b_x"] - em["b_x"]) / (2.0 * eps_t)
            syf_buf[ghost_mask] = ex["b_y"] + dt_stage1 * (ep["b_y"] - em["b_y"]) / (2.0 * eps_t)
        else:
            bxf_buf[ghost_mask] = ex["B_x"]
            byf_buf[ghost_mask] = ex["B_y"]
            sxf_buf[ghost_mask] = ex["b_x"]
            syf_buf[ghost_mask] = ex["b_y"]
        bxf_buf[ng:-ng, ng:-ng] = bxl
        byf_buf[ng:-ng, ng:-ng] = byl
        sxf_buf[ng:-ng, ng:-ng] = bxc
        syf_buf[ng:-ng, ng:-ng] = byc
        return bxf_buf, byf_buf, sxf_buf, syf_buf

    def _corner_div_field(bxl: np.ndarray, byl: np.ndarray) -> np.ndarray:
        return ((bxl[1:, :-1] + bxl[1:, 1:]) - (bxl[:-1, :-1] + bxl[:-1, 1:])) / (2.0 * dx) + (
            (byl[:-1, 1:] + byl[1:, 1:]) - (byl[:-1, :-1] + byl[1:, :-1])
        ) / (2.0 * dy)

    def _rhs(
        bxl: np.ndarray,
        byl: np.ndarray,
        bxc: np.ndarray,
        byc: np.ndarray,
        t_val: float,
        dt_stage1: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        bxf, byf, sxf, syf = _fill_ghosts(bxl, byl, bxc, byc, t_val, dt_stage1=dt_stage1)

        # Centered spatial gradients at all cells (interior + 1 ghost ring)
        dsx_dx = np.zeros_like(sxf)
        dsy_dx = np.zeros_like(syf)
        dsx_dy = np.zeros_like(sxf)
        dsy_dy = np.zeros_like(syf)
        dsx_dx[1:-1, :] = (sxf[2:, :] - sxf[:-2, :]) / (2.0 * dx)
        dsy_dx[1:-1, :] = (syf[2:, :] - syf[:-2, :]) / (2.0 * dx)
        dsx_dy[:, 1:-1] = (sxf[:, 2:] - sxf[:, :-2]) / (2.0 * dy)
        dsy_dy[:, 1:-1] = (syf[:, 2:] - syf[:, :-2]) / (2.0 * dy)
        # One-sided at outermost ghost row/col (never enters interior, keeps finite)
        dsx_dx[0, :], dsx_dx[-1, :] = (sxf[1, :] - sxf[0, :]) / dx, (sxf[-1, :] - sxf[-2, :]) / dx
        dsy_dx[0, :], dsy_dx[-1, :] = (syf[1, :] - syf[0, :]) / dx, (syf[-1, :] - syf[-2, :]) / dx
        dsx_dy[:, 0], dsx_dy[:, -1] = (sxf[:, 1] - sxf[:, 0]) / dy, (sxf[:, -1] - sxf[:, -2]) / dy
        dsy_dy[:, 0], dsy_dy[:, -1] = (syf[:, 1] - syf[:, 0]) / dy, (syf[:, -1] - syf[:, -2]) / dy

        # J'^{tx}, J'^{ty} (with b_dot = 0)
        jpx = (
            c_tx[0] * sxf
            + c_tx[1] * syf
            + c_tx[4] * dsx_dx
            + c_tx[5] * dsy_dx
            + c_tx[6] * dsx_dy
            + c_tx[7] * dsy_dy
        )
        jpy = (
            c_ty[0] * sxf
            + c_ty[1] * syf
            + c_ty[4] * dsx_dx
            + c_ty[5] * dsy_dx
            + c_ty[6] * dsx_dy
            + c_ty[7] * dsy_dy
        )
        rx = bxf - jpx
        ry = byf - jpy
        bdx = m_inv_2x2[0, 0] * rx + m_inv_2x2[0, 1] * ry
        bdy = m_inv_2x2[1, 0] * rx + m_inv_2x2[1, 1] * ry

        # X-faces: (nx+1) faces along x and (ny+2) rows along y (1 ghost row/side for FCT corners)
        ys = slice(ng - 1, ng + ny + 1)  # length ny+2
        x_in = slice(ng - 2, ng + nx + 2)  # exact 2-ghost window around interior -> nx+1 faces
        byl_x, byr_x = koren_reconstruct_1d(byf[x_in, ys], axis=0)
        sxl_x, sxr_x = koren_reconstruct_1d(sxf[x_in, ys], axis=0)
        syl_x, syr_x = koren_reconstruct_1d(syf[x_in, ys], axis=0)

        def _jxy_eval(sx, sy, bdx_a, bdy_a, dx_sx, dx_sy, dy_sx, dy_sy):
            return (
                c_xy[0] * sx
                + c_xy[1] * sy
                + c_xy[2] * bdx_a
                + c_xy[3] * bdy_a
                + c_xy[4] * dx_sx
                + c_xy[5] * dx_sy
                + c_xy[6] * dy_sx
                + c_xy[7] * dy_sy
            )

        # Side-local cell-centered gradients for L/R dissipative fluxes: avoids
        # coupling a 2-point face gradient to the wide 3-point source stencil in FCT.
        xl_s = slice(ng - 1, ng + nx)
        xr_s = slice(ng, ng + nx + 1)
        fx_l = _jxy_eval(
            sxl_x,
            syl_x,
            bdx[xl_s, ys],
            bdy[xl_s, ys],
            dsx_dx[xl_s, ys],
            dsy_dx[xl_s, ys],
            dsx_dy[xl_s, ys],
            dsy_dy[xl_s, ys],
        )
        fx_r = _jxy_eval(
            sxr_x,
            syr_x,
            bdx[xr_s, ys],
            bdy[xr_s, ys],
            dsx_dx[xr_s, ys],
            dsy_dx[xr_s, ys],
            dsx_dy[xr_s, ys],
            dsy_dy[xr_s, ys],
        )
        # HLL flux for F^x(B^y) = J^{xy}, shape (nx+1, ny+2)
        fx_hll = hll_flux(byl_x, byr_x, fx_l, fx_r, s_l=-1.0, s_r=1.0)

        # --- Y-faces: need (nx+2) cols along x, and (ny+1) faces along y ---
        xs = slice(ng - 1, ng + nx + 1)  # length nx+2
        y_in = slice(ng - 2, ng + ny + 2)  # exact 2-ghost window around interior -> ny+1 faces
        bxl_y, bxr_y = koren_reconstruct_1d(bxf[xs, y_in], axis=1)
        sxl_y, sxr_y = koren_reconstruct_1d(sxf[xs, y_in], axis=1)
        syl_y, syr_y = koren_reconstruct_1d(syf[xs, y_in], axis=1)
        yl_s = slice(ng - 1, ng + ny)
        yr_s = slice(ng, ng + ny + 1)

        # Remember F^y(B^x) = J^{yx} = -J^{xy}!
        fy_l = -_jxy_eval(
            sxl_y,
            syl_y,
            bdx[xs, yl_s],
            bdy[xs, yl_s],
            dsx_dx[xs, yl_s],
            dsy_dx[xs, yl_s],
            dsx_dy[xs, yl_s],
            dsy_dy[xs, yl_s],
        )
        fy_r = -_jxy_eval(
            sxr_y,
            syr_y,
            bdx[xs, yr_s],
            bdy[xs, yr_s],
            dsx_dx[xs, yr_s],
            dsy_dx[xs, yr_s],
            dsx_dy[xs, yr_s],
            dsy_dy[xs, yr_s],
        )
        # HLL flux for F^y(B^x) = J^{yx}, shape (nx+2, ny+1)
        fy_hll = hll_flux(bxl_y, bxr_y, fy_l, fy_r, s_l=-1.0, s_r=1.0)

        # Tóth (2000) Flux-CT shared corner EMF Omega_{i+1/2, j+1/2}, shape (nx+1, ny+1)
        omega = 0.25 * (fx_hll[:, :-1] + fx_hll[:, 1:] - fy_hll[:-1, :] - fy_hll[1:, :])
        fx_fct = 0.5 * (omega[:, :-1] + omega[:, 1:])  # shape (nx+1, ny)
        fy_fct = -0.5 * (omega[:-1, :] + omega[1:, :])  # shape (nx, ny+1)

        dBy_dt = -(fx_fct[1:, :] - fx_fct[:-1, :]) / dx
        dBx_dt = -(fy_fct[:, 1:] - fy_fct[:, :-1]) / dy
        return dBx_dt, dBy_dt, bdx[ng:-ng, ng:-ng], bdy[ng:-ng, ng:-ng]

    div_field_0 = _corner_div_field(bx_lab, by_lab)
    div_init = float(np.max(np.abs(div_field_0)))
    div_drift_max = 0.0
    t = 0.0
    dt_nom = min(cfl * min(dx, dy), 0.4 * tau)
    steps = 0
    while t < t_end - 1.0e-14:
        dt = min(dt_nom, t_end - t)
        k1_bx, k1_by, k1_sx, k1_sy = _rhs(bx_lab, by_lab, bx_com, by_com, t, dt_stage1=0.0)
        bx1, by1 = bx_lab + dt * k1_bx, by_lab + dt * k1_by
        sx1, sy1 = bx_com + dt * k1_sx, by_com + dt * k1_sy
        # Check Stage-1 per-corner discrete divergence drift
        div_drift_max = max(
            div_drift_max, float(np.max(np.abs(_corner_div_field(bx1, by1) - div_field_0)))
        )
        k2_bx, k2_by, k2_sx, k2_sy = _rhs(bx1, by1, sx1, sy1, t, dt_stage1=dt)
        bx_lab = 0.5 * (bx_lab + bx1 + dt * k2_bx)
        by_lab = 0.5 * (by_lab + by1 + dt * k2_by)
        bx_com = 0.5 * (bx_com + sx1 + dt * k2_sx)
        by_com = 0.5 * (by_com + sy1 + dt * k2_sy)
        # Check Stage-2 per-corner discrete divergence drift at EVERY step
        div_drift_max = max(
            div_drift_max, float(np.max(np.abs(_corner_div_field(bx_lab, by_lab) - div_field_0)))
        )
        t += dt
        steps += 1

    exact = rotated_boosted_telegraph_2d(
        xi, yi, t_end, tan_alpha=tan_alpha, u_y=u_y_rot, k=k, r=r, tau=tau
    )
    err_bx = bx_com - exact["b_x"]
    err_by = by_com - exact["b_y"]
    err_vec = np.hypot(err_bx, err_by)
    err_Bx = bx_lab - exact["B_x"]
    div_final = float(np.max(np.abs(_corner_div_field(bx_lab, by_lab))))
    _ = inv_g
    return {
        "x": xi[:, 0],
        "y": yi[0, :],
        "b_x_num": bx_com,
        "b_y_num": by_com,
        "B_x_num": bx_lab,
        "B_y_num": by_lab,
        "b_x_exact": exact["b_x"],
        "b_y_exact": exact["b_y"],
        "B_x_exact": exact["B_x"],
        "B_y_exact": exact["B_y"],
        "l1_b": np.array(float(np.mean(err_vec)), dtype=float),
        "linf_b": np.array(float(np.max(err_vec)), dtype=float),
        "l1_Bx": np.array(float(np.mean(np.abs(err_Bx))), dtype=float),
        "linf_Bx": np.array(float(np.max(np.abs(err_Bx))), dtype=float),
        "div_init": np.array(div_init, dtype=float),
        "div_final": np.array(div_final, dtype=float),
        "div_drift": np.array(div_drift_max, dtype=float),
        "steps": np.array(steps, dtype=int),
    }


# ---------------------------------------------------------------------------
# 3. Transverse Relativistic Brio-Wu Shock Tube: Ideal, One-Form, IMEX (Fig. 3)
# ---------------------------------------------------------------------------
def _brio_wu_ic(nx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dx = 1.0 / nx
    x = -0.5 + (np.arange(nx, dtype=float) + 0.5) * dx
    left = x < 0.0
    rho = np.where(left, 1.0, 0.125)
    p = np.where(left, 1.0, 0.1)
    ux = np.zeros(nx, dtype=float)
    by = np.where(left, 0.5, -0.5)
    return x, rho, p, ux, by


def _pad_const(arr: np.ndarray, ng: int = 2) -> np.ndarray:
    return np.pad(arr, (ng, ng), mode="edge")


def _hydro_1d_rec(
    D: np.ndarray, mx: np.ndarray, E_fl: np.ndarray, gamma_hat: float, ux_init: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, float]:
    """Fast 1D relativistic hydrodynamic primitive recovery (zero B) for IMEX stage."""
    n = len(D)
    m_vec = np.zeros((n, 3), dtype=float)
    m_vec[:, 0] = mx
    b_zero = np.zeros((n, 3), dtype=float)
    u0 = np.zeros((n, 3), dtype=float)
    u0[:, 0] = ux_init
    rec = conserved_to_primitive_3dui(D, m_vec, E_fl, b_zero, gamma_hat, u_init=u0, tol=1.0e-13)
    return (
        rec.rho,
        rec.p,
        rec.u_vec[:, 0],
        bool(np.all(rec.converged)),
        float(np.max(rec.recon_residual)),
    )


def _evolve_brio_wu_ideal(nx: int, t_end: float = 0.4, cfl: float = 0.3) -> dict[str, np.ndarray]:
    """Transverse 1D Ideal RMHD solver (B^x = 0, gamma_hat = 2)."""
    dx = 1.0 / nx
    x, rho, p, ux, By = _brio_wu_ic(nx)

    def _p2c(r_a, p_a, u_a, B_a):
        g = np.sqrt(1.0 + u_a * u_a)
        b_com = B_a / g
        w = r_a + 2.0 * p_a
        wt = w + b_com * b_com
        D = r_a * g
        mx = wt * g * u_a
        E = wt * g * g - (p_a + 0.5 * b_com * b_com)
        return np.stack([D, mx, E, B_a], axis=0)

    def _flux(r_a, p_a, u_a, B_a):
        g = np.sqrt(1.0 + u_a * u_a)
        b_com = B_a / g
        w = r_a + 2.0 * p_a
        wt = w + b_com * b_com
        pt = p_a + 0.5 * b_com * b_com
        return np.stack([r_a * u_a, wt * u_a * u_a + pt, wt * g * u_a, (u_a / g) * B_a], axis=0)

    def _c2p(U_a, u_guess):
        # Exact 1D transverse ideal RMHD Newton solver: b_y = B_y / Gamma, b^t = 0
        D, mx, E, B_a = U_a[0], U_a[1], U_a[2], U_a[3]
        u = u_guess.copy()
        m_scale = np.maximum(np.abs(mx), np.abs(E))
        res_rel = np.ones_like(u)
        for _ in range(30):
            g = np.sqrt(1.0 + u * u)
            g2 = g * g
            b2 = (B_a * B_a) / g2
            p_v = (E - D * g - (g2 - 0.5) * b2) / (2.0 * g2 - 1.0)
            res = (D + (2.0 * p_v + b2) * g) * u - mx
            res_rel = np.abs(res) / np.maximum(m_scale, 1.0e-300)
            if float(np.max(res_rel)) < 1.0e-13:
                break
            du_eps = 1.0e-7
            up = u + du_eps
            gp = np.sqrt(1.0 + up * up)
            gp2 = gp * gp
            b2p = (B_a * B_a) / gp2
            pp = (E - D * gp - (gp2 - 0.5) * b2p) / (2.0 * gp2 - 1.0)
            resp = (D + (2.0 * pp + b2p) * gp) * up - mx
            dres = (resp - res) / du_eps
            u = u - res / np.where(np.abs(dres) > 1.0e-14, dres, 1.0)
        g = np.sqrt(1.0 + u * u)
        b2 = (B_a * B_a) / (g * g)
        p_v = (E - D * g - (g * g - 0.5) * b2) / (2.0 * g * g - 1.0)
        rho_v = D / g
        U_rec = _p2c(rho_v, p_v, u, B_a)
        recon_err = float(
            np.max(np.abs(U_rec - U_a) / np.maximum(np.abs(U_a), np.maximum(E[None, :], 1.0e-300)))
        )
        ok = bool(
            np.all(np.isfinite(rho_v))
            and np.all(np.isfinite(p_v))
            and np.all(rho_v > 0.0)
            and np.all(p_v > 0.0)
            and float(np.max(res_rel)) < 1.0e-11
            and recon_err < 1.0e-11
        )
        if not ok:
            raise RuntimeError(
                f"Ideal RMHD c2p failed: max_res={np.max(res_rel):.2e}, min_p={np.min(p_v):.2e}"
            )
        return rho_v, p_v, u, recon_err

    U = _p2c(rho, p, ux, By)
    U0_int = np.sum(U, axis=1) * dx
    flux_acc = np.zeros(4, dtype=float)
    max_recon_err = 0.0
    t = 0.0
    dt_nom = cfl * dx
    while t < t_end - 1.0e-14:
        dt = min(dt_nom, t_end - t)
        # Stage 1
        rl, rr = koren_reconstruct_1d(_pad_const(rho))
        pl, pr = koren_reconstruct_1d(_pad_const(p))
        ul, ur = koren_reconstruct_1d(_pad_const(ux))
        Bl, Br = koren_reconstruct_1d(_pad_const(By))
        F1 = hll_flux(
            _p2c(rl, pl, ul, Bl), _p2c(rr, pr, ur, Br), _flux(rl, pl, ul, Bl), _flux(rr, pr, ur, Br)
        )
        U1 = U - (dt / dx) * (F1[:, 1:] - F1[:, :-1])
        r1, p1, u1, e1 = _c2p(U1, ux)
        B1 = U1[3]
        # Stage 2
        rl, rr = koren_reconstruct_1d(_pad_const(r1))
        pl, pr = koren_reconstruct_1d(_pad_const(p1))
        ul, ur = koren_reconstruct_1d(_pad_const(u1))
        Bl, Br = koren_reconstruct_1d(_pad_const(B1))
        F2 = hll_flux(
            _p2c(rl, pl, ul, Bl), _p2c(rr, pr, ur, Br), _flux(rl, pl, ul, Bl), _flux(rr, pr, ur, Br)
        )
        U = 0.5 * (U + U1 - (dt / dx) * (F2[:, 1:] - F2[:, :-1]))
        flux_acc += 0.5 * dt * ((F1[:, -1] - F1[:, 0]) + (F2[:, -1] - F2[:, 0]))
        rho, p, ux, e2 = _c2p(U, u1)
        By = U[3]
        max_recon_err = max(max_recon_err, e1, e2)
        t += dt

    U_end_int = np.sum(U, axis=1) * dx
    cons_err = float(np.max(np.abs((U_end_int - U0_int) + flux_acc)))
    return {
        "x": x,
        "rho": rho,
        "p": p,
        "ux": ux,
        "By": By,
        "U0_int": U0_int,
        "U_end_int": U_end_int,
        "flux_acc": flux_acc,
        "cons_err": np.array(cons_err, dtype=float),
        "max_recon_err": np.array(max_recon_err, dtype=float),
    }


def _evolve_brio_wu_oneform(
    nx: int,
    r: float,
    tau: float,
    *,
    t_end: float = 0.4,
    cfl: float = 0.3,
    s_max: float = 1.0,
    periodic_ic: bool = False,
    fixed_nsteps: int | None = None,
) -> dict[str, np.ndarray]:
    """Explicit 1D Transverse One-Form Resistive RMHD with exact instantaneous 4x4 stage solve.

    Solves the coupled 4x4 linear system for instantaneous ``(drho/dt, dp/dt, du/dt, b_dot)``
    directly from the hydrodynamic flux divergence ``div_F_hydro`` at every RK2 stage,
    eliminating history-lagged auxiliary time derivatives and restoring exact 2nd-order
    temporal accuracy without any stiff Ampère source.
    """
    gh = 2.0
    dx = 1.0 / nx
    if periodic_ic:
        x = -0.5 + (np.arange(nx, dtype=float) + 0.5) * dx
        ph = 2.0 * np.pi * x
        rho = 1.0 + 0.2 * np.sin(ph)
        p = 0.8 + 0.15 * np.cos(ph)
        ux = 0.3 * np.sin(ph)
        by_com = 0.4 + 0.1 * np.cos(ph)
        By = np.sqrt(1.0 + ux * ux) * by_com
    else:
        x, rho, p, ux, By = _brio_wu_ic(nx)
        by_com = By.copy()  # static initial state -> b^y = B^y

    def _pad(arr: np.ndarray, ng: int = 2) -> np.ndarray:
        if periodic_ic:
            return np.concatenate([arr[-ng:], arr, arr[:ng]])
        return np.pad(arr, (ng, ng), mode="edge")

    def _p2c_4(r_a, p_a, u_a, B_a, b_a):
        g = np.sqrt(1.0 + u_a * u_a)
        wt = r_a + 2.0 * p_a + b_a * b_a
        return np.stack([r_a * g, wt * g * u_a, wt * g * g - (p_a + 0.5 * b_a * b_a), B_a], axis=0)

    def _c2p_1d(U4, b_a, u_guess):
        n = len(b_a)
        m3 = np.zeros((n, 3), dtype=float)
        m3[:, 0] = U4[1]
        b3 = np.zeros((n, 3), dtype=float)
        b3[:, 1] = b_a
        u0 = np.zeros((n, 3), dtype=float)
        u0[:, 0] = u_guess
        rec = conserved_to_primitive_3dui(U4[0], m3, U4[2], b3, gh, u_init=u0, tol=1.0e-13)
        if not bool(np.all(rec.converged)):
            max_r = float(np.max(rec.max_residual))
            max_rc = float(np.max(rec.recon_residual))
            raise RuntimeError(
                f"One-Form c2p failed on {int(np.sum(~rec.converged))} cells "
                f"(max_res={max_r:.2e}, max_recon={max_rc:.2e})."
            )
        return rec.rho, rec.p, rec.u_vec[:, 0], float(np.max(rec.recon_residual))

    def _stage_rhs(r_a, p_a, u_a, B_a, b_a):
        ng = 2
        rf, pf, uf, Bf, bf = (_pad(z, ng) for z in (r_a, p_a, u_a, B_a, b_a))

        # 1. Hydrodynamic fluxes depend ONLY on instantaneous (rho, p, u, b) (zero time derivs!)
        rl, rr = koren_reconstruct_1d(rf)
        pl, pr = koren_reconstruct_1d(pf)
        ul, ur = koren_reconstruct_1d(uf)
        Bl, Br = koren_reconstruct_1d(Bf)
        bl, br = koren_reconstruct_1d(bf)

        def _hydro_u_and_f(ra, pa, ua, ba):
            gv = np.sqrt(1.0 + ua * ua)
            wt = ra + 2.0 * pa + ba * ba
            pt = pa + 0.5 * ba * ba
            u3_h = np.stack([ra * gv, wt * gv * ua, wt * gv * gv - pt], axis=0)
            f3_h = np.stack([ra * ua, wt * ua * ua + pt, wt * gv * ua], axis=0)
            return u3_h, f3_h

        u3l, f3l = _hydro_u_and_f(rl, pl, ul, bl)
        u3r, f3r = _hydro_u_and_f(rr, pr, ur, br)
        F_hyd = hll_flux(u3l, u3r, f3l, f3r, s_l=-s_max, s_r=s_max)
        div_hyd = -(F_hyd[:, 1:] - F_hyd[:, :-1]) / dx  # exact instantaneous (dD/dt, dm/dt, dE/dt)

        # 2. Exact instantaneous 4x4 linear solve for (drho_dt, dp_dt, du_dt, b_dot) at each cell
        lnt_f = np.log(pf / rf)
        du_dx = (uf[2:] - uf[:-2]) / (2.0 * dx)
        db_dx = (bf[2:] - bf[:-2]) / (2.0 * dx)
        dlnt_dx = (lnt_f[2:] - lnt_f[:-2]) / (2.0 * dx)
        # Interior slices matching cell centers [ng:-ng]
        du_dx_i = du_dx[ng - 1 : ng - 1 + nx]
        db_dx_i = db_dx[ng - 1 : ng - 1 + nx]
        dlnt_dx_i = dlnt_dx[ng - 1 : ng - 1 + nx]

        g_i = np.sqrt(1.0 + u_a * u_a)
        wt_i = r_a + 2.0 * p_a + b_a * b_a
        # Compute J'^{ty}(du_dt=0, dlnt_dt=0, b_dot=0) via astrolab.resistive_rmhd.one_form_current
        u3_i = np.zeros((nx, 3), dtype=float)
        u3_i[:, 0] = u_a
        b3_i = np.zeros((nx, 3), dtype=float)
        b3_i[:, 1] = b_a
        du4_i = np.zeros((nx, 4, 3), dtype=float)
        du4_i[:, 1, 0] = du_dx_i
        db4_i = np.zeros((nx, 4, 3), dtype=float)
        db4_i[:, 1, 1] = db_dx_i
        dl4_i = np.zeros((nx, 4), dtype=float)
        dl4_i[:, 1] = dlnt_dx_i
        jp_zero_t = one_form_current(u3_i, b3_i, du4_i, db4_i, dl4_i, r, tau)[:, 0, 2]

        # Exact 4x4 system A * [drho_dt, dp_dt, du_dt, b_dot]^T = [dD_dt, dm_dt, dE_dt, B - J'_0]
        a4 = np.zeros((nx, 4, 4), dtype=float)
        a4[:, 0, 0] = g_i
        a4[:, 0, 2] = r_a * u_a / g_i
        a4[:, 1, 0] = g_i * u_a
        a4[:, 1, 1] = 2.0 * g_i * u_a
        a4[:, 1, 2] = wt_i * (g_i + u_a * u_a / g_i)
        a4[:, 1, 3] = 2.0 * b_a * g_i * u_a
        a4[:, 2, 0] = g_i * g_i
        a4[:, 2, 1] = 2.0 * g_i * g_i - 1.0
        a4[:, 2, 2] = 2.0 * wt_i * g_i * u_a
        a4[:, 2, 3] = b_a * (2.0 * g_i * g_i - 1.0)
        a4[:, 3, 0] = -r * u_a * u_a * b_a / r_a
        a4[:, 3, 1] = r * u_a * u_a * b_a / p_a
        a4[:, 3, 2] = tau * u_a * b_a
        a4[:, 3, 3] = tau + (tau - r) * u_a * u_a
        rhs4 = np.stack([div_hyd[0], div_hyd[1], div_hyd[2], B_a - jp_zero_t], axis=-1)
        sol4 = np.linalg.solve(a4, rhs4[..., None])[..., 0]
        du_dt = sol4[:, 2]
        dlnt_dt = sol4[:, 1] / p_a - sol4[:, 0] / r_a
        b_dot = sol4[:, 3]

        # 3. Magnetic flux J^{xy} at faces with reconstructed states & instantaneous derivs
        b_dot_f = _pad(b_dot, ng)
        du_dt_f = _pad(du_dt, ng)
        dlnt_dt_f = _pad(dlnt_dt, ng)
        bdl, bdr = koren_reconstruct_1d(b_dot_f)
        dudt_l, dudt_r = koren_reconstruct_1d(du_dt_f)
        dlt_l, dlt_r = koren_reconstruct_1d(dlnt_dt_f)

        du_dx_f = (uf[ng : ng + nx + 1] - uf[ng - 1 : ng + nx]) / dx
        db_dx_f = (bf[ng : ng + nx + 1] - bf[ng - 1 : ng + nx]) / dx
        dlnt_dx_f = (lnt_f[ng : ng + nx + 1] - lnt_f[ng - 1 : ng + nx]) / dx

        def _jxy_face(ua, ba, bda, dudta, dlta):
            nf = len(ua)
            u3f = np.zeros((nf, 3), dtype=float)
            u3f[:, 0] = ua
            b3f = np.zeros((nf, 3), dtype=float)
            b3f[:, 1] = ba
            du4f = np.zeros((nf, 4, 3), dtype=float)
            du4f[:, 0, 0] = dudta
            du4f[:, 1, 0] = du_dx_f
            db4f = np.zeros((nf, 4, 3), dtype=float)
            db4f[:, 0, 1] = bda
            db4f[:, 1, 1] = db_dx_f
            dl4f = np.zeros((nf, 4), dtype=float)
            dl4f[:, 0] = dlta
            dl4f[:, 1] = dlnt_dx_f
            return one_form_current(u3f, b3f, du4f, db4f, dl4f, r, tau)[:, 1, 2]

        jxy_l = _jxy_face(ul, bl, bdl, dudt_l, dlt_l)
        jxy_r = _jxy_face(ur, br, bdr, dudt_r, dlt_r)
        F_B = hll_flux(Bl, Br, jxy_l, jxy_r, s_l=-s_max, s_r=s_max)
        F_all = np.vstack([F_hyd, F_B[None, :]])
        return F_all, b_dot

    U = _p2c_4(rho, p, ux, By, by_com)
    U0_int = np.sum(U, axis=1) * dx
    flux_acc = np.zeros(4, dtype=float)
    max_recon_err = 0.0
    t = 0.0
    dt_nom = (
        (t_end / fixed_nsteps) if fixed_nsteps is not None else min(cfl * dx / s_max, 0.35 * tau)
    )
    steps = 0
    while (steps < fixed_nsteps) if fixed_nsteps is not None else (t < t_end - 1.0e-14):
        dt = (t_end / fixed_nsteps) if fixed_nsteps is not None else min(dt_nom, t_end - t)
        F1, bd1 = _stage_rhs(rho, p, ux, By, by_com)
        U1 = U - (dt / dx) * (F1[:, 1:] - F1[:, :-1])
        b1 = by_com + dt * bd1
        r1, p1, u1, e1 = _c2p_1d(U1, b1, ux)
        B1 = U1[3]

        F2, bd2 = _stage_rhs(r1, p1, u1, B1, b1)
        U = 0.5 * (U + U1 - (dt / dx) * (F2[:, 1:] - F2[:, :-1]))
        by_com = 0.5 * (by_com + b1 + dt * bd2)
        flux_acc += 0.5 * dt * ((F1[:, -1] - F1[:, 0]) + (F2[:, -1] - F2[:, 0]))
        rho, p, ux, e2 = _c2p_1d(U, by_com, u1)
        By = U[3]
        max_recon_err = max(max_recon_err, e1, e2)
        t += dt
        steps += 1

    # Audit fraction of final cells whose comoving perpendicular wavefront exceeds c
    w_perp2 = np.maximum(
        (2.0 * p + by_com * by_com) / (rho + 2.0 * p + by_com * by_com),
        (r / tau) * (1.0 + (by_com * by_com) / p),
    )
    superlum_frac = float(np.mean(w_perp2 > 1.0 + 1.0e-12))
    U_end_int = np.sum(U, axis=1) * dx
    cons_err = float(np.max(np.abs((U_end_int - U0_int) + flux_acc)))
    return {
        "x": x,
        "rho": rho,
        "p": p,
        "ux": ux,
        "By": By,
        "by": by_com,
        "U0_int": U0_int,
        "U_end_int": U_end_int,
        "flux_acc": flux_acc,
        "cons_err": np.array(cons_err, dtype=float),
        "max_recon_err": np.array(max_recon_err, dtype=float),
        "superlum_frac": np.array(superlum_frac, dtype=float),
        "converged": np.array(1, dtype=np.int8),
        "steps": np.array(steps, dtype=int),
    }


def _evolve_brio_wu_imex(
    nx: int, eta: float, *, t_end: float = 0.4, cfl: float = 0.3
) -> dict[str, np.ndarray]:
    """Traditional 1D Transverse Resistive RMHD (L-stable ARS(2,2,2) Maxwell-Ohm IMEX)."""
    gh = 2.0
    sigma = 1.0 / eta
    dx = 1.0 / nx
    x, rho, p, ux, By = _brio_wu_ic(nx)
    Ez = np.zeros(nx, dtype=float)

    def _p2c_5(r_a, p_a, u_a, B_a, E_a):
        g = np.sqrt(1.0 + u_a * u_a)
        w = r_a + 2.0 * p_a
        D = r_a * g
        mx = w * g * u_a - E_a * B_a
        En = w * g * g - p_a + 0.5 * (B_a * B_a + E_a * E_a)
        return np.stack([D, mx, En, B_a, E_a], axis=0)

    def _flux_5(r_a, p_a, u_a, B_a, E_a):
        g = np.sqrt(1.0 + u_a * u_a)
        w = r_a + 2.0 * p_a
        return np.stack(
            [
                r_a * u_a,
                w * u_a * u_a + p_a + 0.5 * (B_a * B_a + E_a * E_a),
                w * g * u_a - E_a * B_a,
                -E_a,
                -B_a,
            ],
            axis=0,
        )

    def _solve_implicit_stage(U5_star, dt_imp, u_guess):
        """Tightly solve E_z = E_z* - dt_imp*sigma*Gamma*(E_z + v_x*B_y) without silent clipping."""
        D, mx_tot, E_tot, B_a, Ez_star = U5_star
        u_cur = u_guess.copy()
        Ez_cur = Ez_star.copy()
        r_new = np.empty_like(D)
        p_new = np.empty_like(D)
        imp_res = np.inf
        recon_err = np.inf
        converged = False
        for _ in range(80):
            g = np.sqrt(1.0 + u_cur * u_cur)
            vx = u_cur / g
            fac = dt_imp * sigma * g
            Ez_new = (Ez_star - fac * vx * B_a) / (1.0 + fac)
            mx_fl = mx_tot + Ez_new * B_a
            E_fl = E_tot - 0.5 * (B_a * B_a + Ez_new * Ez_new)
            if np.any(E_fl <= D) or np.any(np.abs(mx_fl) >= E_fl):
                raise RuntimeError("IMEX implicit stage exited physical fluid energy cone.")
            r_new, p_new, u_new, ok_h, recon_err = _hydro_1d_rec(D, mx_fl, E_fl, gh, u_cur)
            if not ok_h:
                raise RuntimeError(f"IMEX hydro recovery failed (recon_err={recon_err:.2e}).")
            # Evaluate exact implicit stage residual on (u_new, Ez_new)
            g_n = np.sqrt(1.0 + u_new * u_new)
            vx_n = u_new / g_n
            res_ez = Ez_new - Ez_star + dt_imp * sigma * g_n * (Ez_new + vx_n * B_a)
            ez_scale = np.maximum(1.0, np.abs(Ez_star) + dt_imp * sigma * g_n * np.abs(B_a))
            imp_res = float(np.max(np.abs(res_ez) / ez_scale))
            step_du = float(np.max(np.abs(u_new - u_cur)))
            step_ez = float(np.max(np.abs(Ez_new - Ez_cur)))
            if imp_res < 1.0e-12 and step_du < 1.0e-12 and step_ez < 1.0e-12:
                Ez_cur, u_cur = Ez_new, u_new
                converged = True
                break
            u_cur = u_cur + 0.75 * (u_new - u_cur)
            Ez_cur = Ez_new
        if not converged:
            raise RuntimeError(f"IMEX implicit stage did not converge (imp_res={imp_res:.2e}).")
        g = np.sqrt(1.0 + u_cur * u_cur)
        source_ez = -sigma * g * (Ez_cur + (u_cur / g) * B_a)
        return r_new, p_new, u_cur, Ez_cur, source_ez, imp_res, recon_err

    def _explicit_div(r_a, p_a, u_a, B_a, E_a):
        rl, rr = koren_reconstruct_1d(_pad_const(r_a))
        pl, pr = koren_reconstruct_1d(_pad_const(p_a))
        ul, ur = koren_reconstruct_1d(_pad_const(u_a))
        Bl, Br = koren_reconstruct_1d(_pad_const(B_a))
        El, Er = koren_reconstruct_1d(_pad_const(E_a))
        return hll_flux(
            _p2c_5(rl, pl, ul, Bl, El),
            _p2c_5(rr, pr, ur, Br, Er),
            _flux_5(rl, pl, ul, Bl, El),
            _flux_5(rr, pr, ur, Br, Er),
        )

    # Stiffly accurate L-stable ARS(2,2,2) IMEX-RK2 (Ascher, Ruuth & Spiteri 1997)
    gam_im = 1.0 - 1.0 / np.sqrt(2.0)
    delta_im = 1.0 - 1.0 / (2.0 * gam_im)
    U = _p2c_5(rho, p, ux, By, Ez)
    U0_int = np.sum(U[:4], axis=1) * dx
    flux_acc = np.zeros(4, dtype=float)
    max_imp_res = 0.0
    max_recon_err = 0.0
    t = 0.0
    dt_nom = cfl * dx
    steps = 0
    while t < t_end - 1.0e-14:
        dt = min(dt_nom, t_end - t)
        F0 = _explicit_div(rho, p, ux, By, Ez)
        div0 = -(F0[:, 1:] - F0[:, :-1]) / dx

        U1_star = U + gam_im * dt * div0
        r1, p1, u1, E1, S1, ir1, er1 = _solve_implicit_stage(U1_star, gam_im * dt, ux)
        B1 = U1_star[3]
        F1 = _explicit_div(r1, p1, u1, B1, E1)
        div1 = -(F1[:, 1:] - F1[:, :-1]) / dx

        U2_star = U + dt * (delta_im * div0 + (1.0 - delta_im) * div1)
        U2_star[4] += (1.0 - gam_im) * dt * S1
        rho, p, ux, Ez, S2, ir2, er2 = _solve_implicit_stage(U2_star, gam_im * dt, u1)
        U = U2_star.copy()
        U[4] = Ez
        By = U[3]
        flux_acc += dt * (
            delta_im * (F0[:4, -1] - F0[:4, 0]) + (1.0 - delta_im) * (F1[:4, -1] - F1[:4, 0])
        )
        max_imp_res = max(max_imp_res, ir1, ir2)
        max_recon_err = max(max_recon_err, er1, er2)
        t += dt
        steps += 1

    U_end_int = np.sum(U[:4], axis=1) * dx
    cons_err = float(np.max(np.abs((U_end_int - U0_int) + flux_acc)))
    return {
        "x": x,
        "rho": rho,
        "p": p,
        "ux": ux,
        "By": By,
        "Ez": Ez,
        "U0_int": U0_int,
        "U_end_int": U_end_int,
        "flux_acc": flux_acc,
        "cons_err": np.array(cons_err, dtype=float),
        "max_imp_res": np.array(max_imp_res, dtype=float),
        "max_recon_err": np.array(max_recon_err, dtype=float),
        "steps": np.array(steps, dtype=int),
    }


# ---------------------------------------------------------------------------
# 4. Dispersion, Appendix B Causality Audit, Inversion Stress Test & OT Split
# ---------------------------------------------------------------------------
def _run_dispersion_causality_and_audits() -> dict[str, np.ndarray]:
    # (a) Finite-kappa Alfvén cubic on Tube Left state (cos^2 = 0.5, r=0.01, tau=0.02)
    # Save ALL 3 complex roots sorted by real part (resolving overdamped 3-real-root gap)
    kappas = np.geomspace(1.0e-2, 1.0e4, 121)
    roots_re = np.empty((len(kappas), 3), dtype=float)
    roots_im = np.empty((len(kappas), 3), dtype=float)
    phase_spd = np.empty(len(kappas), dtype=float)
    is_overdamped = np.empty(len(kappas), dtype=np.int8)
    for i, kap in enumerate(kappas):
        rts = alfven_dispersion_roots(1.0, 1.0, 0.5, np.sqrt(0.5), float(kap), 2.0, 0.01, 0.02)
        order = np.lexsort((rts.imag, rts.real))
        rts_s = rts[order]
        roots_re[i] = rts_s.real
        roots_im[i] = rts_s.imag
        max_im = float(np.max(np.abs(rts_s.imag)))
        is_overdamped[i] = int(max_im < 1.0e-10)
        phase_spd[i] = 0.0 if max_im < 1.0e-10 else max_im / float(kap)

    # (b) Angular magnetosonic wavefront curves across theta in [0, 90] deg
    theta_deg = np.linspace(0.0, 90.0, 91)
    cth_arr = np.cos(np.deg2rad(theta_deg))

    def _scan_state(rho, p, b0, gh, r, tau):
        w_max = np.empty(len(cth_arr), dtype=float)
        w_eig_diff = 0.0
        for i, cth in enumerate(cth_arr):
            wf = magnetosonic_front_speeds(rho, p, b0, float(cth), gh, r, tau)
            w_max[i] = wf.max_speed
            ev = linearized_front_eigenvalues(rho, p, b0, float(cth), gh, r, tau)
            ev_pos = np.sort(np.abs(np.real(ev)))[0::2]
            w_eig_diff = max(w_eig_diff, float(np.max(np.abs(wf.w_ms_roots - ev_pos))))
        return w_max, w_eig_diff

    w_tube_r2, d1 = _scan_state(0.125, 0.1, -0.5, 2.0, 0.01, 0.02)
    w_tube_r4, d2 = _scan_state(0.125, 0.1, -0.5, 2.0, 0.01, 0.04)
    w_blast_ext, d3 = _scan_state(0.001, 0.001, 0.1, 4.0 / 3.0, 0.018, 0.09)
    w_tube_l2, d4 = _scan_state(1.0, 1.0, 0.5, 2.0, 0.01, 0.02)
    max_eig_diff = max(d1, d2, d3, d4)

    # (c) Causality map in (sigma_M = b^2/w, tau/r) plane for fixed rho=p=1 (p/w = 1/3, gamma_hat=2)
    # Full 31-angle scan across [0, 90] deg (avoids assuming endpoint extremum)
    sig_m_grid = np.geomspace(1.0e-2, 10.0, 61)
    tau_over_r_grid = np.linspace(1.05, 8.0, 71)
    cth_map = np.cos(np.linspace(0.0, 0.5 * np.pi, 31))
    max_w_map = np.empty((len(tau_over_r_grid), len(sig_m_grid)), dtype=float)
    for j, sm in enumerate(sig_m_grid):
        b0 = float(np.sqrt(sm * 3.0))
        for i, tr in enumerate(tau_over_r_grid):
            best = 0.0
            for cth in cth_map:
                wf_a = magnetosonic_front_speeds(1.0, 1.0, b0, float(cth), 2.0, 1.0, float(tr))
                if wf_a.max_speed > best:
                    best = wf_a.max_speed
            max_w_map[i, j] = best

    # (d) Dual primitive inversion stress test: 3Dui vs 3D-Gamma-xi-bt across 64 states
    rng = np.random.default_rng(20250104)
    n_inv = 64
    rho_i = 10.0 ** rng.uniform(-2.0, 1.0, n_inv)
    p_i = 10.0 ** rng.uniform(-2.0, 1.0, n_inv)
    u_mag = 10.0 ** rng.uniform(-2.0, 0.8, n_inv)
    u_dir = rng.normal(size=(n_inv, 3))
    u_dir /= np.linalg.norm(u_dir, axis=-1, keepdims=True)
    u_i = u_dir * u_mag[:, None]
    b_mag = 10.0 ** rng.uniform(-2.0, 0.8, n_inv)
    b_dir = rng.normal(size=(n_inv, 3))
    b_dir /= np.linalg.norm(b_dir, axis=-1, keepdims=True)
    b_i = b_dir * b_mag[:, None]
    U_i = primitive_to_conserved(rho_i, p_i, u_i, b_i, b_i, 4.0 / 3.0)
    r3 = conserved_to_primitive_3dui(U_i[:, 0], U_i[:, 1:4], U_i[:, 4], b_i, 4.0 / 3.0)
    rs = conserved_to_primitive_scalar(U_i[:, 0], U_i[:, 1:4], U_i[:, 4], b_i, 4.0 / 3.0)
    inv_err_3d = np.maximum(np.abs(r3.rho - rho_i) / rho_i, np.abs(r3.p - p_i) / p_i)
    inv_err_sc = np.maximum(np.abs(rs.rho - rho_i) / rho_i, np.abs(rs.p - p_i) / p_i)

    # (e) Survey Sec. 4.5 Orszag-Tang initial energy-fraction audit
    #     (inferred a = 0.8/sqrt(2), gamma_hat = 4/3, rest-mass excluded)
    n_ot = 256
    x_ot = (np.arange(n_ot, dtype=float) + 0.5) * (2.0 * np.pi / n_ot)
    xo, yo = np.meshgrid(x_ot, x_ot, indexing="ij")
    a_v = 0.8 / np.sqrt(2.0)
    vx_o, vy_o = -a_v * np.sin(yo), a_v * np.sin(xo)
    v2_o = vx_o**2 + vy_o**2
    g_o = 1.0 / np.sqrt(1.0 - v2_o)
    Bx_o, By_o = -np.sin(yo), np.sin(2.0 * xo)
    v_cross_b_z = vx_o * By_o - vy_o * Bx_o
    e_em = 0.5 * (Bx_o**2 + By_o**2 + v_cross_b_z**2)
    e_pake = 1.0 * g_o * (g_o - 1.0)
    e_en = 4.0 * 10.0 * g_o**2 - 10.0
    means_ot = np.array([np.mean(e_em), np.mean(e_pake), np.mean(e_en)], dtype=float)
    ot_fracs = means_ot / np.sum(means_ot)
    v2_lit = (0.8 * np.sin(yo)) ** 2 + (0.8 * np.sin(xo)) ** 2
    ot_literal_superluminal_frac = float(np.mean(v2_lit >= 1.0))

    # (f) Smooth periodic One-Form temporal convergence benchmark (verifying 2nd-order H2 fix!)
    of_time_nsteps = np.array([32, 64, 128, 256], dtype=int)
    of_time_sols = [
        _evolve_brio_wu_oneform(
            64, 0.01, 0.02, t_end=0.0625, periodic_ic=True, fixed_nsteps=int(ns)
        )["By"]
        for ns in of_time_nsteps
    ]
    of_time_diffs = np.array(
        [float(np.mean(np.abs(of_time_sols[k + 1] - of_time_sols[k]))) for k in range(3)],
        dtype=float,
    )
    of_time_orders = np.array(
        [float(np.log2(of_time_diffs[k] / of_time_diffs[k + 1])) for k in range(2)], dtype=float
    )

    return {
        "alf_kappa": kappas,
        "alf_roots_re": roots_re,
        "alf_roots_im": roots_im,
        "alf_is_overdamped": is_overdamped,
        "alf_phase_spd": phase_spd,
        "wf_theta_deg": theta_deg,
        "wf_tube_r2": w_tube_r2,
        "wf_tube_r4": w_tube_r4,
        "wf_blast_ext": w_blast_ext,
        "wf_tube_l2": w_tube_l2,
        "wf_max_eig_diff": np.array(max_eig_diff, dtype=float),
        "cmap_sigma_m": sig_m_grid,
        "cmap_tau_over_r": tau_over_r_grid,
        "cmap_max_w": max_w_map,
        "inv_err_3dui": inv_err_3d,
        "inv_err_scalar": inv_err_sc,
        "inv_iter_3dui": r3.n_iter,
        "inv_iter_scalar": rs.n_iter,
        "inv_all_conv": np.array(
            [int(np.all(r3.converged)), int(np.all(rs.converged))], dtype=np.int8
        ),
        "ot_energy_fracs": ot_fracs,
        "ot_literal_superluminal_frac": np.array(ot_literal_superluminal_frac, dtype=float),
        "of_time_nsteps": of_time_nsteps,
        "of_time_diffs": of_time_diffs,
        "of_time_orders": of_time_orders,
    }


def run_reproduction(out_dir: Path, scale: str = "default") -> tuple[Path, dict[str, np.ndarray]]:
    if scale not in SCALES:
        raise ValueError(f"Unknown scale {scale!r}; expected one of {tuple(SCALES)}.")
    cfg = SCALES[scale]
    t0 = time.perf_counter()

    # 1. Fig. 1: 1D boosted telegraph convergence + showcase grid
    n1d_list = tuple(cfg["n1d_list"])
    n1d_plot = int(cfg["n1d_plot"])
    l1_1d, linf_1d = [], []
    show_1d = None
    for n1 in n1d_list:
        res1 = _evolve_telegraph_1d(int(n1), t_end=0.4)
        l1_1d.append(float(res1["l1"]))
        linf_1d.append(float(res1["linf"]))
        if int(n1) == n1d_plot:
            show_1d = res1
    assert show_1d is not None
    log_n1 = np.log2(np.asarray(n1d_list, dtype=float))
    order_1d_l1_fit = float(-np.polyfit(log_n1, np.log2(l1_1d), 1)[0])
    order_1d_linf_fit = float(-np.polyfit(log_n1, np.log2(linf_1d), 1)[0])
    order_1d_l1_pair = float(np.log2(l1_1d[-2] / l1_1d[-1]) / np.log2(n1d_list[-1] / n1d_list[-2]))
    order_1d_linf_pair = float(
        np.log2(linf_1d[-2] / linf_1d[-1]) / np.log2(n1d_list[-1] / n1d_list[-2])
    )

    # 2. Fig. 2: 2D rotated boosted telegraph + FCT convergence
    n2d_list = tuple(cfg["n2d_list"])
    t2d_end = float(cfg["t2d_end"])
    l1_2d_b, linf_2d_b, l1_2d_Bx, linf_2d_Bx = [], [], [], []
    div_2d_init, div_2d_final, div_2d_drift = [], [], []
    show_2d = None
    for n2 in n2d_list:
        res2 = _evolve_telegraph_2d(int(n2), t_end=t2d_end)
        l1_2d_b.append(float(res2["l1_b"]))
        linf_2d_b.append(float(res2["linf_b"]))
        l1_2d_Bx.append(float(res2["l1_Bx"]))
        linf_2d_Bx.append(float(res2["linf_Bx"]))
        div_2d_init.append(float(res2["div_init"]))
        div_2d_final.append(float(res2["div_final"]))
        div_2d_drift.append(float(res2["div_drift"]))
        show_2d = res2
    assert show_2d is not None

    log_n2 = np.log2(np.asarray(n2d_list, dtype=float))
    order_2d_l1_fit = float(-np.polyfit(log_n2, np.log2(l1_2d_b), 1)[0])
    order_2d_linf_fit = float(-np.polyfit(log_n2, np.log2(linf_2d_b), 1)[0])
    order_2d_l1_pair = float(
        np.log2(l1_2d_b[-2] / l1_2d_b[-1]) / np.log2(n2d_list[-1] / n2d_list[-2])
    )
    order_2d_linf_pair = float(
        np.log2(linf_2d_b[-2] / linf_2d_b[-1]) / np.log2(n2d_list[-1] / n2d_list[-2])
    )

    # 3. Fig. 3: Brio-Wu shock tube across 3 resistivities (+ M1 s_max=1.4 control)
    n_bw = int(cfg["n_bw"])
    t_bw = float(cfg["t_bw"])
    bw_ideal = _evolve_brio_wu_ideal(n_bw, t_end=t_bw)
    etas = (1.0e-2, 1.0e-3, 1.0e-4)
    taus = (2.0e-2, 2.0e-3, 4.0e-4)
    bw_of = {}
    bw_im = {}
    for idx_e, (et, ta) in enumerate(zip(etas, taus)):
        bw_of[idx_e] = _evolve_brio_wu_oneform(n_bw, et, ta, t_end=t_bw)
        bw_im[idx_e] = _evolve_brio_wu_imex(n_bw, et, t_end=t_bw)
    bw_of_s14 = _evolve_brio_wu_oneform(n_bw, etas[0], taus[0], t_end=t_bw, s_max=1.4)

    # 4. Fig. 4: Dispersion, Appendix B causality audit, dual inversion, OT split & H2 time order
    audits = _run_dispersion_causality_and_audits()

    bundle: dict[str, np.ndarray] = {
        "t1d_n_list": np.asarray(n1d_list, dtype=int),
        "t1d_l1": np.asarray(l1_1d, dtype=float),
        "t1d_linf": np.asarray(linf_1d, dtype=float),
        "t1d_order_l1_fit": np.array(order_1d_l1_fit, dtype=float),
        "t1d_order_linf_fit": np.array(order_1d_linf_fit, dtype=float),
        "t1d_order_l1_pair": np.array(order_1d_l1_pair, dtype=float),
        "t1d_order_linf_pair": np.array(order_1d_linf_pair, dtype=float),
        "t1d_x": show_1d["x"],
        "t1d_by_init": show_1d["b_y_init"],
        "t1d_by_num": show_1d["b_y_num"],
        "t1d_by_exact": show_1d["b_y_exact"],
        "t1d_By_num": show_1d["B_y_num"],
        "t1d_By_exact": show_1d["B_y_exact"],
        "t2d_n_list": np.asarray(n2d_list, dtype=int),
        "t2d_end_time": np.array(t2d_end, dtype=float),
        "t2d_l1_b": np.asarray(l1_2d_b, dtype=float),
        "t2d_linf_b": np.asarray(linf_2d_b, dtype=float),
        "t2d_l1_Bx": np.asarray(l1_2d_Bx, dtype=float),
        "t2d_linf_Bx": np.asarray(linf_2d_Bx, dtype=float),
        "t2d_order_l1_fit": np.array(order_2d_l1_fit, dtype=float),
        "t2d_order_linf_fit": np.array(order_2d_linf_fit, dtype=float),
        "t2d_order_l1_pair": np.array(order_2d_l1_pair, dtype=float),
        "t2d_order_linf_pair": np.array(order_2d_linf_pair, dtype=float),
        "t2d_div_init": np.asarray(div_2d_init, dtype=float),
        "t2d_div_final": np.asarray(div_2d_final, dtype=float),
        "t2d_div_drift": np.asarray(div_2d_drift, dtype=float),
        "t2d_x": show_2d["x"],
        "t2d_y": show_2d["y"],
        "t2d_Bx_num": show_2d["B_x_num"],
        "t2d_By_num": show_2d["B_y_num"],
        "t2d_bx_num": show_2d["b_x_num"],
        "t2d_by_num": show_2d["b_y_num"],
        "bw_etas": np.asarray(etas, dtype=float),
        "bw_taus": np.asarray(taus, dtype=float),
        "bw_t_end": np.array(t_bw, dtype=float),
        "bw_x": bw_ideal["x"],
        "bw_ideal_By": bw_ideal["By"],
        "bw_ideal_p": bw_ideal["p"],
        "bw_ideal_rho": bw_ideal["rho"],
        "bw_ideal_ux": bw_ideal["ux"],
        "bw_ideal_U0_int": bw_ideal["U0_int"],
        "bw_ideal_U_end_int": bw_ideal["U_end_int"],
        "bw_ideal_flux_acc": bw_ideal["flux_acc"],
        "bw_ideal_cons_err": bw_ideal["cons_err"],
        "bw_ideal_max_recon_err": bw_ideal["max_recon_err"],
        "bw_of_e0_s14_By": bw_of_s14["By"],
        "bw_of_e0_s14_p": bw_of_s14["p"],
        "runtime_seconds": np.array(time.perf_counter() - t0, dtype=float),
    }
    for idx_e in range(3):
        tag = f"e{idx_e}"
        bundle[f"bw_of_{tag}_By"] = bw_of[idx_e]["By"]
        bundle[f"bw_of_{tag}_by"] = bw_of[idx_e]["by"]
        bundle[f"bw_of_{tag}_p"] = bw_of[idx_e]["p"]
        bundle[f"bw_of_{tag}_rho"] = bw_of[idx_e]["rho"]
        bundle[f"bw_of_{tag}_ux"] = bw_of[idx_e]["ux"]
        bundle[f"bw_of_{tag}_U0_int"] = bw_of[idx_e]["U0_int"]
        bundle[f"bw_of_{tag}_U_end_int"] = bw_of[idx_e]["U_end_int"]
        bundle[f"bw_of_{tag}_flux_acc"] = bw_of[idx_e]["flux_acc"]
        bundle[f"bw_of_{tag}_cons_err"] = bw_of[idx_e]["cons_err"]
        bundle[f"bw_of_{tag}_max_recon_err"] = bw_of[idx_e]["max_recon_err"]
        bundle[f"bw_of_{tag}_superlum_frac"] = bw_of[idx_e]["superlum_frac"]
        bundle[f"bw_of_{tag}_steps"] = bw_of[idx_e]["steps"]
        bundle[f"bw_of_{tag}_conv"] = bw_of[idx_e]["converged"]
        bundle[f"bw_im_{tag}_By"] = bw_im[idx_e]["By"]
        bundle[f"bw_im_{tag}_p"] = bw_im[idx_e]["p"]
        bundle[f"bw_im_{tag}_rho"] = bw_im[idx_e]["rho"]
        bundle[f"bw_im_{tag}_ux"] = bw_im[idx_e]["ux"]
        bundle[f"bw_im_{tag}_Ez"] = bw_im[idx_e]["Ez"]
        bundle[f"bw_im_{tag}_U0_int"] = bw_im[idx_e]["U0_int"]
        bundle[f"bw_im_{tag}_U_end_int"] = bw_im[idx_e]["U_end_int"]
        bundle[f"bw_im_{tag}_flux_acc"] = bw_im[idx_e]["flux_acc"]
        bundle[f"bw_im_{tag}_cons_err"] = bw_im[idx_e]["cons_err"]
        bundle[f"bw_im_{tag}_max_imp_res"] = bw_im[idx_e]["max_imp_res"]
        bundle[f"bw_im_{tag}_max_recon_err"] = bw_im[idx_e]["max_recon_err"]
        bundle[f"bw_im_{tag}_steps"] = bw_im[idx_e]["steps"]

    bundle.update(audits)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.npz"
    np.savez_compressed(out_path, **bundle)
    return out_path, bundle


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Lier et al. (2025) one-form RMHD reproduction."
    )
    parser.add_argument("--scale", choices=("test", "default", "paper"), default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out, scale=args.scale)
    out_path, d = run_reproduction(out_dir=out_dir, scale=args.scale)
    bw_max_cons = max(
        float(d["bw_ideal_cons_err"]),
        max(float(d[f"bw_of_e{i}_cons_err"]) for i in range(3)),
        max(float(d[f"bw_im_e{i}_cons_err"]) for i in range(3)),
    )
    o2_l1 = float(d["t2d_order_l1_fit"])
    o2_li = float(d["t2d_order_linf_fit"])
    ot0, ot1 = float(d["of_time_orders"][0]), float(d["of_time_orders"][1])
    print(
        f"[{args.scale}] Saved {out_path} in {float(d['runtime_seconds']):.2f}s | "
        f"2D fit(L1/Linf)=({o2_l1:.3f}/{o2_li:.3f}) | "
        f"FCT all-stage drift={float(np.max(d['t2d_div_drift'])):.2e} | "
        f"OF time orders=({ot0:.2f},{ot1:.2f}) | "
        f"BW cons_err max={bw_max_cons:.2e}"
    )


if __name__ == "__main__":
    main()
