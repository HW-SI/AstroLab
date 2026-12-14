"""Independent verification gate for the 2025 One-Form Resistive RMHD reproduction."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigvals, expm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from astrolab._io import add_output_argument, output_directory  # noqa: E402
from astrolab.resistive_rmhd import (  # noqa: E402
    alfven_dispersion_roots,
    boosted_telegraph_1d,
    conserved_to_primitive_3dui,
    conserved_to_primitive_scalar,
    ideal_stress_energy,
    linearized_front_eigenvalues,
    magnetic_source_matrix,
    magnetosonic_front_speeds,
    one_form_current,
    primitive_to_conserved,
    rotated_boosted_telegraph_2d,
    solve_magnetic_time_derivative,
    telegraph_amplitude,
)

EXPECTED_NPZ_KEYS: frozenset[str] = frozenset(
    {
        "runtime_seconds",
        "t1d_n_list",
        "t1d_l1",
        "t1d_linf",
        "t1d_x",
        "t1d_by_init",
        "t1d_by_num",
        "t1d_by_exact",
        "t1d_By_num",
        "t1d_By_exact",
        "t2d_n_list",
        "t2d_end_time",
        "t2d_l1_b",
        "t2d_linf_b",
        "t2d_l1_Bx",
        "t2d_linf_Bx",
        "t2d_div_init",
        "t2d_div_final",
        "t2d_div_drift",
        "t2d_order_l1",
        "t2d_order_linf",
        "t2d_x",
        "t2d_y",
        "t2d_bx_num",
        "t2d_bx_exact",
        "t2d_Bx_num",
        "t2d_By_num",
        "paper_fig2_nx",
        "paper_fig2_l1",
        "paper_fig2_linf",
        "bw_x",
        "bw_t_end",
        "bw_etas",
        "bw_taus",
        "bw_ideal_By",
        "bw_ideal_p",
        "bw_ideal_rho",
        "bw_ideal_cons_err",
        "bw_of_e0_By",
        "bw_of_e0_by",
        "bw_of_e0_p",
        "bw_of_e0_rho",
        "bw_of_e0_cons_err",
        "bw_of_e0_conv",
        "bw_of_e0_steps",
        "bw_of_e1_By",
        "bw_of_e1_by",
        "bw_of_e1_p",
        "bw_of_e1_rho",
        "bw_of_e1_cons_err",
        "bw_of_e1_conv",
        "bw_of_e1_steps",
        "bw_of_e2_By",
        "bw_of_e2_by",
        "bw_of_e2_p",
        "bw_of_e2_rho",
        "bw_of_e2_cons_err",
        "bw_of_e2_conv",
        "bw_of_e2_steps",
        "bw_im_e0_By",
        "bw_im_e0_p",
        "bw_im_e0_rho",
        "bw_im_e0_cons_err",
        "bw_im_e0_steps",
        "bw_im_e1_By",
        "bw_im_e1_p",
        "bw_im_e1_rho",
        "bw_im_e1_cons_err",
        "bw_im_e1_steps",
        "bw_im_e2_By",
        "bw_im_e2_p",
        "bw_im_e2_rho",
        "bw_im_e2_cons_err",
        "bw_im_e2_steps",
        "alf_kappa",
        "alf_phase_spd",
        "alf_damp_osc",
        "alf_damp_fast",
        "wf_theta_deg",
        "wf_tube_r2",
        "wf_tube_r4",
        "wf_blast_ext",
        "wf_tube_l2",
        "wf_max_eig_diff",
        "cmap_sigma_m",
        "cmap_tau_over_r",
        "cmap_max_w",
        "inv_err_3dui",
        "inv_err_scalar",
        "inv_iter_3dui",
        "inv_iter_scalar",
        "inv_all_conv",
        "ot_energy_fracs",
        "ot_literal_superluminal_frac",
    }
)

EXPECTED_FIGURES: tuple[str, ...] = (
    "fig1_boosted_telegraph_1d.png",
    "fig2_rotated_telegraph_2d_convergence.png",
    "fig3_brio_wu_shock_comparison.png",
    "fig4_dispersion_causality_audit.png",
)


def _independent_6var_max_wavefront(
    rho: float, p: float, gamma_hat: float, b0: float, r: float, tau: float, cos_theta: float
) -> float:
    """Independently assemble and solve the 6-variable linearized BDNK eigenproblem."""
    m = gamma_hat - 1.0
    h_mag = b0 * b0
    w0 = rho + (gamma_hat / m) * p
    rr = r / tau
    ct = cos_theta
    st = float(np.sqrt(max(0.0, 1.0 - ct * ct)))
    a_m = np.zeros((6, 6), dtype=float)
    b_m = np.zeros((6, 6), dtype=float)
    a_m[0, 0] = 1.0
    b_m[0, 2], b_m[0, 3] = st, ct
    a_m[1, 0], a_m[1, 1], a_m[1, 4] = rho, 1.0 / m, b0 * st
    b_m[1, 2], b_m[1, 3] = (w0 + h_mag) * st, w0 * ct
    a_m[2, 2] = w0 + h_mag
    b_m[2, 1], b_m[2, 4] = st, b0
    a_m[3, 3] = w0
    b_m[3, 1] = ct
    a_m[4, 4] = 1.0
    b_m[4, 2], b_m[4, 5] = b0, 1.0
    a_m[5, 5] = 1.0
    b_m[5, 0], b_m[5, 1], b_m[5, 4] = rr * b0 * st, -rr * b0 * st / p, rr
    vals = eigvals(b_m, a_m)
    return float(np.max(np.abs(vals)))


def _check_npz_schema(d: np.lib.npyio.NpzFile) -> tuple[bool, str]:
    keys = set(d.files)
    missing = sorted(EXPECTED_NPZ_KEYS - keys)
    extra = sorted(keys - EXPECTED_NPZ_KEYS)
    if missing or extra:
        return False, f"Key mismatch: missing={missing}, extra={extra}"
    nonfinite = [k for k in sorted(keys) if not np.all(np.isfinite(d[k]))]
    if nonfinite:
        return False, f"Non-finite values in keys: {nonfinite}"
    if float(d["runtime_seconds"]) <= 0.0:
        return False, "runtime_seconds must be positive"
    n_bw = len(d["bw_x"])
    for key in ("bw_ideal_By", "bw_ideal_p", "bw_ideal_rho"):
        if d[key].shape != (n_bw,):
            return False, f"Shape mismatch on {key}: {d[key].shape} != {(n_bw,)}"
    for i in range(3):
        for pfx in (f"bw_of_e{i}", f"bw_im_e{i}"):
            if d[f"{pfx}_By"].shape != (n_bw,) or d[f"{pfx}_p"].shape != (n_bw,):
                return False, f"Shape mismatch on {pfx}"
    nx2 = int(d["t2d_n_list"][-1])
    ny2 = nx2 // 2
    for key in ("t2d_bx_num", "t2d_bx_exact", "t2d_Bx_num", "t2d_By_num"):
        if d[key].shape != (nx2, ny2):
            return False, f"Shape mismatch on {key}: {d[key].shape} != {(nx2, ny2)}"
    if not np.allclose(d["paper_fig2_nx"], [64, 128, 256, 512]):
        return False, "paper_fig2_nx corrupted"
    if not np.allclose(d["paper_fig2_l1"], [5.0732e-4, 1.2497e-4, 3.0966e-5, 7.6857e-6], rtol=1e-4):
        return False, "paper_fig2_l1 corrupted"
    if not np.allclose(
        d["paper_fig2_linf"], [1.7029e-3, 4.5839e-4, 1.2659e-4, 3.1184e-5], rtol=1e-4
    ):
        return False, "paper_fig2_linf corrupted"
    return True, f"All {len(EXPECTED_NPZ_KEYS)} NPZ keys exact, shaped, and finite"


def _check_telegraph_and_pde() -> tuple[bool, str]:
    # 1. Matrix exponential reference across overdamped, critical, oscillatory regimes
    max_expm_err = 0.0
    for k, r, tau in ((0.2, 0.05, 0.2), (1.0 / np.sqrt(0.4), 0.1, 1.0), (2.0 * np.pi, 0.1, 0.1)):
        f0, g0, t_val = 1.3, -0.7, 0.35
        a_ode = np.array([[0.0, 1.0], [-r * k * k / tau, -1.0 / tau]], dtype=float)
        y_ref = expm(a_ode * t_val) @ np.array([f0, g0])
        f_num = telegraph_amplitude(np.array([t_val]), k=k, r=r, tau=tau, f0=f0, g0=g0)
        max_expm_err = max(max_expm_err, float(abs(f_num[0] - y_ref[0])))

    # 2. 1D boosted PDE residual: d_t B^y + d_x J^{xy} = 0
    eps = 1.0e-6
    x0, t0 = np.array([0.13, -0.27]), 0.25
    dB_dt = (
        boosted_telegraph_1d(x0, t0 + eps)["B_y"] - boosted_telegraph_1d(x0, t0 - eps)["B_y"]
    ) / (2.0 * eps)
    dJ_dx = (
        boosted_telegraph_1d(x0 + eps, t0)["J_xy"] - boosted_telegraph_1d(x0 - eps, t0)["J_xy"]
    ) / (2.0 * eps)
    res_1d = float(np.max(np.abs(dB_dt + dJ_dx)))

    # 3. 2D rotated boosted PDE residuals: div(B) = 0 and induction equations
    xp, yp = np.array([0.11, -0.23]), np.array([-0.07, 0.12])
    tp = 0.31
    dBx_dx = (
        rotated_boosted_telegraph_2d(xp + eps, yp, tp)["B_x"]
        - rotated_boosted_telegraph_2d(xp - eps, yp, tp)["B_x"]
    ) / (2.0 * eps)
    dBy_dy = (
        rotated_boosted_telegraph_2d(xp, yp + eps, tp)["B_y"]
        - rotated_boosted_telegraph_2d(xp, yp - eps, tp)["B_y"]
    ) / (2.0 * eps)
    div_2d = float(np.max(np.abs(dBx_dx + dBy_dy)))

    dBx_dt = (
        rotated_boosted_telegraph_2d(xp, yp, tp + eps)["B_x"]
        - rotated_boosted_telegraph_2d(xp, yp, tp - eps)["B_x"]
    ) / (2.0 * eps)
    dBy_dt = (
        rotated_boosted_telegraph_2d(xp, yp, tp + eps)["B_y"]
        - rotated_boosted_telegraph_2d(xp, yp, tp - eps)["B_y"]
    ) / (2.0 * eps)
    dJxy_dx = (
        rotated_boosted_telegraph_2d(xp + eps, yp, tp)["J_xy"]
        - rotated_boosted_telegraph_2d(xp - eps, yp, tp)["J_xy"]
    ) / (2.0 * eps)
    dJxy_dy = (
        rotated_boosted_telegraph_2d(xp, yp + eps, tp)["J_xy"]
        - rotated_boosted_telegraph_2d(xp, yp - eps, tp)["J_xy"]
    ) / (2.0 * eps)
    ind_2d = max(float(np.max(np.abs(dBx_dt - dJxy_dy))), float(np.max(np.abs(dBy_dt + dJxy_dx))))

    # 4. Verify one_form_current reproduces exact 2D Lorentz-boosted J^{tx}, J^{ty}, J^{xy}
    s0 = rotated_boosted_telegraph_2d(np.array([0.11]), np.array([-0.07]), tp)
    b3 = np.array([s0["b_x"][0], s0["b_y"][0], 0.0])
    u3 = np.array([s0["u_x"][0], s0["u_y"][0], 0.0])
    db4 = np.zeros((4, 3), dtype=float)
    st_p = rotated_boosted_telegraph_2d(np.array([0.11]), np.array([-0.07]), tp + eps)
    st_m = rotated_boosted_telegraph_2d(np.array([0.11]), np.array([-0.07]), tp - eps)
    sx_p = rotated_boosted_telegraph_2d(np.array([0.11 + eps]), np.array([-0.07]), tp)
    sx_m = rotated_boosted_telegraph_2d(np.array([0.11 - eps]), np.array([-0.07]), tp)
    sy_p = rotated_boosted_telegraph_2d(np.array([0.11]), np.array([-0.07 + eps]), tp)
    sy_m = rotated_boosted_telegraph_2d(np.array([0.11]), np.array([-0.07 - eps]), tp)
    db4[0, 0] = (st_p["b_x"][0] - st_m["b_x"][0]) / (2.0 * eps)
    db4[0, 1] = (st_p["b_y"][0] - st_m["b_y"][0]) / (2.0 * eps)
    db4[1, 0] = (sx_p["b_x"][0] - sx_m["b_x"][0]) / (2.0 * eps)
    db4[1, 1] = (sx_p["b_y"][0] - sx_m["b_y"][0]) / (2.0 * eps)
    db4[2, 0] = (sy_p["b_x"][0] - sy_m["b_x"][0]) / (2.0 * eps)
    db4[2, 1] = (sy_p["b_y"][0] - sy_m["b_y"][0]) / (2.0 * eps)
    j_eval = one_form_current(u3, b3, np.zeros((4, 3)), db4, np.zeros(4), r=0.2, tau=0.2)
    j_match = max(
        abs(j_eval[0, 1] - s0["B_x"][0]),
        abs(j_eval[0, 2] - s0["B_y"][0]),
        abs(j_eval[1, 2] - s0["J_xy"][0]),
    )

    ok = (
        max_expm_err < 1.0e-12
        and res_1d < 1.0e-8
        and div_2d < 1.0e-8
        and ind_2d < 1.0e-8
        and j_match < 1.0e-8
    )
    return ok, (
        f"expm_err={max_expm_err:.2e}, res_1d={res_1d:.2e}, div_2d={div_2d:.2e}, "
        f"ind_2d={ind_2d:.2e}, J_match={j_match:.2e}"
    )


def _check_tensors_and_inversion(d: np.lib.npyio.NpzFile) -> tuple[bool, str]:
    # 1. T^{mu nu} symmetry and ideal-gas trace identity (EM part is traceless in 4D)
    u_vec = np.array([1.2, -0.7, 0.5])
    b_vec = np.array([0.4, 0.8, -0.3])
    rho_v, p_v, gh = 1.7, 2.3, 4.0 / 3.0
    t_dict = ideal_stress_energy(np.array(rho_v), np.array(p_v), u_vec, b_vec, gh)
    t_mat = t_dict["T"]
    sym_err = float(np.max(np.abs(t_mat - t_mat.T)))
    eta = np.diag([-1.0, 1.0, 1.0, 1.0])
    trace_val = float(np.sum(eta * t_mat))
    # Exact trace: -(rho + p/(gh-1)) + 3p + 0 (EM part is traceless in 4D!)
    trace_ref = -(rho_v + p_v / (gh - 1.0)) + 3.0 * p_v
    trace_err = abs(trace_val - trace_ref)

    # 2. Source matrix M finite-difference Jacobian + Sherman-Morrison inverse
    r_v, tau_v = 0.03, 0.11
    m_mat, eig_par, eig_perp = magnetic_source_matrix(u_vec, r_v, tau_v)
    m_fd = np.zeros((3, 3), dtype=float)
    eps = 1.0e-6
    for j in range(3):
        db_p = np.zeros((4, 3), dtype=float)
        db_m = np.zeros((4, 3), dtype=float)
        db_p[0, j] = eps
        db_m[0, j] = -eps
        jp = one_form_current(u_vec, b_vec, np.zeros((4, 3)), db_p, np.zeros(4), r_v, tau_v)
        jm = one_form_current(u_vec, b_vec, np.zeros((4, 3)), db_m, np.zeros(4), r_v, tau_v)
        m_fd[:, j] = (jp[0, 1:] - jm[0, 1:]) / (2.0 * eps)
    m_fd_err = float(np.max(np.abs(m_mat - m_fd)))
    rhs = np.array([0.5, -1.2, 0.9])
    sol_sm = solve_magnetic_time_derivative(u_vec, rhs, r_v, tau_v)
    sol_np = np.linalg.solve(m_mat, rhs)
    eig_ref = np.sort(np.linalg.eigvalsh(m_mat))
    eig_exp = np.sort(np.array([float(eig_par), float(eig_perp), float(eig_perp)]))
    sm_err = max(float(np.max(np.abs(sol_sm - sol_np))), float(np.max(np.abs(eig_ref - eig_exp))))

    # 3. Live dual primitive inversion round-trip (rest + ultrarelativistic Gamma ~ 5)
    rho_t = np.array([1.0, 0.125, 2.5, 0.05])
    p_t = np.array([1.0, 0.1, 10.0, 0.2])
    u_t = np.array([[0.0, 0.0, 0.0], [0.5, -0.3, 0.2], [3.0, -2.5, 2.2], [-0.1, 4.0, 0.5]])
    b_t = np.array([[0.0, 0.5, 0.0], [0.2, -0.4, 0.1], [1.2, -0.8, 0.6], [0.3, 0.9, -0.5]])
    u_cons = primitive_to_conserved(rho_t, p_t, u_t, b_t, b_t, 5.0 / 3.0)
    r3 = conserved_to_primitive_3dui(u_cons[:, 0], u_cons[:, 1:4], u_cons[:, 4], b_t, 5.0 / 3.0)
    rs = conserved_to_primitive_scalar(u_cons[:, 0], u_cons[:, 1:4], u_cons[:, 4], b_t, 5.0 / 3.0)
    live_err = max(
        float(np.max(np.abs(r3.rho - rho_t))),
        float(np.max(np.abs(r3.p - p_t))),
        float(np.max(np.abs(r3.u_vec - u_t))),
        float(np.max(np.abs(rs.rho - rho_t))),
        float(np.max(np.abs(rs.p - p_t))),
        float(np.max(np.abs(rs.u_vec - u_t))),
    )
    stored_ok = (
        int(d["inv_all_conv"][0]) == 1
        and int(d["inv_all_conv"][1]) == 1
        and float(np.max(d["inv_err_3dui"])) < 1.0e-10
        and float(np.max(d["inv_err_scalar"])) < 1.0e-10
    )

    ok = (
        sym_err < 1.0e-14
        and trace_err < 1.0e-13
        and m_fd_err < 1.0e-10
        and sm_err < 1.0e-13
        and bool(np.all(r3.converged))
        and bool(np.all(rs.converged))
        and live_err < 1.0e-11
        and stored_ok
    )
    e3_max = float(np.max(d["inv_err_3dui"]))
    es_max = float(np.max(d["inv_err_scalar"]))
    return ok, (
        f"sym={sym_err:.1e}, trace={trace_err:.1e}, M_fd={m_fd_err:.1e}, SM={sm_err:.1e}, "
        f"live_inv={live_err:.1e}, stored_max=({e3_max:.1e},{es_max:.1e})"
    )


def _check_dispersion_and_causality(d: np.lib.npyio.NpzFile) -> tuple[bool, str]:
    # 1. Independent 6-var eigenproblem vs repaired Eq. (B9d)
    states = [
        (0.125, 0.1, 2.0, 0.5, 0.01, 0.02, float(np.sqrt(7.0 / 4.0))),  # Tube Right 2r
        (0.125, 0.1, 2.0, 0.5, 0.01, 0.04, float(np.sqrt(7.0 / 8.0))),  # Tube Right 4r
        (1.0e-3, 1.0e-3, 4.0 / 3.0, 0.1, 0.018, 0.09, 1.02995248),  # Blast Exterior
        (1.0, 1.0, 2.0, 0.5, 0.01, 0.02, 0.83205029),  # Tube Left 2r
    ]
    max_diff = 0.0
    max_target_err = 0.0
    for rho, p, gh, b0, r, tau, target_max in states:
        for ct in (0.0, 0.4, 0.8, 1.0):
            w_poly = magnetosonic_front_speeds(rho, p, b0, ct, gh, r, tau).max_speed
            w_ind = _independent_6var_max_wavefront(rho, p, gh, b0, r, tau, ct)
            w_mod = float(np.max(np.abs(linearized_front_eigenvalues(rho, p, b0, ct, gh, r, tau))))
            max_diff = max(max_diff, abs(w_poly - w_ind), abs(w_mod - w_ind))
        w_perp = magnetosonic_front_speeds(rho, p, b0, 0.0, gh, r, tau).max_speed
        max_target_err = max(max_target_err, abs(w_perp - target_max))

    # 2. Verify printed Eq. (B9d) typo (chi=1 instead of chi=rho) fails field-free H=0, rho=2 test!
    w_typo_res = magnetosonic_front_speeds(
        2.0, 1.0, 0.0, 0.0, 4.0 / 3.0, 0.01, 0.02, use_printed_typo=True
    )
    w_rep_res = magnetosonic_front_speeds(
        2.0, 1.0, 0.0, 0.0, 4.0 / 3.0, 0.01, 0.02, use_printed_typo=False
    )
    cs_exact = float(np.sqrt((4.0 / 3.0) * 1.0 / (2.0 + 4.0 * 1.0)))
    c_tel_exact = float(np.sqrt(0.5))
    typo_detected = (
        w_rep_res.is_real
        and np.allclose(w_rep_res.w_ms_roots, [0.0, cs_exact, c_tel_exact], atol=1.0e-12)
        and (not w_typo_res.is_real)
    )

    # 3. Verify stored arrays
    stored_checks = (
        float(d["wf_max_eig_diff"]) < 1.0e-12
        and abs(float(np.max(d["wf_tube_r2"])) - np.sqrt(7.0 / 4.0)) < 1.0e-5
        and abs(float(np.max(d["wf_tube_r4"])) - np.sqrt(7.0 / 8.0)) < 1.0e-5
        and abs(float(np.max(d["wf_blast_ext"])) - 1.02995248) < 1.0e-4
        and abs(float(np.max(d["wf_tube_l2"])) - 0.83205029) < 1.0e-4
        and float(np.max(d["wf_tube_r2"])) > 1.0
        and float(np.max(d["wf_tube_r4"])) < 1.0
        and float(np.max(d["wf_blast_ext"])) > 1.0
        and float(np.max(d["wf_tube_l2"])) < 1.0
    )

    # 4. Alfvén dispersion asymptotes
    v_lo_ref = float(np.sqrt(1.0 / 26.0))
    v_hi_ref = float(np.sqrt(1.0 / 26.0 + 0.5))
    alf_ok = (
        abs(float(d["alf_phase_spd"][0]) - v_lo_ref) < 1.0e-4
        and abs(float(d["alf_phase_spd"][-1]) - v_hi_ref) < 1.0e-4
        and float(d["alf_damp_osc"][0]) < 1.0e-5
        and abs(float(d["alf_damp_fast"][0]) - 50.0) < 1.0e-2
    )
    # Cross-check live alfven_dispersion_roots at midpoint
    r_mid = alfven_dispersion_roots(1.0, 1.0, 0.5, float(np.sqrt(0.5)), 10.0, 2.0, 0.01, 0.02)
    alf_live_ok = bool(np.all(np.real(r_mid) < 0.0))

    # 5. Causality map sanity: increasing tau/r lowers max wavefront speed at fixed sigma_M
    cmap = d["cmap_max_w"]
    cmap_ok = (
        bool(np.all(cmap[-1, :] < cmap[0, :]))
        and float(np.max(cmap)) > 1.5
        and float(np.min(cmap)) < 0.9
    )

    ok = (
        max_diff < 1.0e-12
        and max_target_err < 1.0e-4
        and typo_detected
        and stored_checks
        and alf_ok
        and alf_live_ok
        and cmap_ok
    )
    return ok, (
        f"max_eig_diff={max_diff:.2e}, target_err={max_target_err:.2e}, "
        f"typo_caught={typo_detected}, tubeR2={np.max(d['wf_tube_r2']):.5f}, "
        f"tubeR4={np.max(d['wf_tube_r4']):.5f}"
    )


def _check_telegraph_1d(d: np.lib.npyio.NpzFile) -> tuple[bool, str]:
    n_list = d["t1d_n_list"]
    l1 = d["t1d_l1"]
    linf = d["t1d_linf"]
    strict_dec = bool(np.all(np.diff(l1) < 0.0) and np.all(np.diff(linf) < 0.0))
    p_l1 = float(np.log2(l1[-2] / l1[-1]) / np.log2(n_list[-1] / n_list[-2]))
    p_linf = float(np.log2(linf[-2] / linf[-1]) / np.log2(n_list[-1] / n_list[-2]))
    # Verify exact t=0 wave minimum ~ -6.90425 and endpoint ~ 0.70489 at t=0.4
    min_init = float(np.min(d["t1d_by_init"]))
    end_exact = float(d["t1d_by_exact"][-1])
    # Recompute exact error on showcase grid to ensure stored l1/linf match showcase
    err_show = np.abs(d["t1d_by_num"] - d["t1d_by_exact"])
    idx_show = int(np.where(n_list == len(d["t1d_x"]))[0][0])
    l1_match = abs(float(np.mean(err_show)) - float(l1[idx_show])) < 1.0e-12
    linf_match = abs(float(np.max(err_show)) - float(linf[idx_show])) < 1.0e-12

    is_fine = int(n_list[-1]) >= 128
    ok = (
        strict_dec
        and l1_match
        and linf_match
        and p_l1 > 1.85
        and p_linf > 1.85
        and abs(min_init - (-6.90425)) < (0.02 if is_fine else 0.10)
        and abs(end_exact - 0.70489) < (0.01 if is_fine else 0.06)
        and (not is_fine or (float(l1[idx_show]) < 2.0e-4 and float(linf[idx_show]) < 1.0e-3))
    )
    return ok, (
        f"N={list(map(int, n_list))}, p_L1={p_l1:.2f}, p_Linf={p_linf:.2f}, "
        f"min_t0={min_init:.5f}, end_exact={end_exact:.5f}"
    )


def _check_telegraph_2d(d: np.lib.npyio.NpzFile) -> tuple[bool, str]:
    n_list = d["t2d_n_list"]
    l1_b = d["t2d_l1_b"]
    linf_b = d["t2d_linf_b"]
    l1_bx = d["t2d_l1_Bx"]
    linf_bx = d["t2d_linf_Bx"]
    div_drift = d["t2d_div_drift"]

    # Independent recomputation of fitted orders (catches tampered scalars)
    log_n = np.log2(n_list.astype(float))
    ord_l1_re = float(-np.polyfit(log_n, np.log2(l1_b), 1)[0])
    ord_linf_re = float(-np.polyfit(log_n, np.log2(linf_b), 1)[0])
    ord_match = (
        abs(ord_l1_re - float(d["t2d_order_l1"])) < 1.0e-12
        and abs(ord_linf_re - float(d["t2d_order_linf"])) < 1.0e-12
    )

    # Independent recomputation of Tóth corner div(B) on finest stored 2D field
    nx = int(n_list[-1])
    ny = nx // 2
    dx, dy = 1.0 / nx, 0.5 / ny
    bxl = d["t2d_Bx_num"]
    byl = d["t2d_By_num"]
    div_c = ((bxl[1:, :-1] + bxl[1:, 1:]) - (bxl[:-1, :-1] + bxl[:-1, 1:])) / (2.0 * dx) + (
        (byl[:-1, 1:] + byl[1:, 1:]) - (byl[:-1, :-1] + byl[1:, :-1])
    ) / (2.0 * dy)
    div_re = float(np.max(np.abs(div_c)))
    div_match = abs(div_re - float(d["t2d_div_final"][-1])) < 1.0e-12

    # Check Bx convergence as well
    p_bx_l1 = float(np.log2(l1_bx[-2] / l1_bx[-1]) / np.log2(n_list[-1] / n_list[-2]))
    p_bx_linf = float(np.log2(linf_bx[-2] / linf_bx[-1]) / np.log2(n_list[-1] / n_list[-2]))

    is_full = float(d["t2d_end_time"]) >= 0.75 and int(n_list[-1]) >= 128
    # Quantitative agreement with Paper Fig. 2 digitized values at overlapping grids
    paper_ok = True
    if is_full:
        p_nx = d["paper_fig2_nx"]
        p_l1 = d["paper_fig2_l1"]
        p_linf = d["paper_fig2_linf"]
        for i, n_val in enumerate(n_list):
            matches = np.where(p_nx == n_val)[0]
            if len(matches) == 1:
                j = int(matches[0])
                if not (0.65 * p_l1[j] <= l1_b[i] <= 1.35 * p_l1[j]):
                    paper_ok = False
                if not (0.65 * p_linf[j] <= linf_b[i] <= 1.35 * p_linf[j]):
                    paper_ok = False

    min_ord = 1.85 if is_full else 1.50
    ok = (
        ord_match
        and div_match
        and float(np.max(div_drift)) < 1.0e-11
        and ord_l1_re > min_ord
        and ord_linf_re > min_ord
        and p_bx_l1 > min_ord
        and p_bx_linf > min_ord
        and paper_ok
    )
    return ok, (
        f"N={list(map(int, n_list))}, orders(b)=({ord_l1_re:.3f},{ord_linf_re:.3f}), "
        f"orders(Bx)=({p_bx_l1:.3f},{p_bx_linf:.3f}), "
        f"max_div_drift={np.max(div_drift):.2e}, paper_match={paper_ok}"
    )


def _check_brio_wu(d: np.lib.npyio.NpzFile) -> tuple[bool, str]:
    x = d["bw_x"]
    t_end = float(d["bw_t_end"])
    by_id = d["bw_ideal_By"]
    p_id = d["bw_ideal_p"]

    cons_errs = [float(d["bw_ideal_cons_err"])]
    pos_ok = bool(np.all(d["bw_ideal_rho"] > 0.05) and np.all(p_id > 0.05))
    conv_ok = True
    l1_of, l1_im = [], []
    of_steps, im_steps = [], []
    for i in range(3):
        of_by = d[f"bw_of_e{i}_By"]
        of_p = d[f"bw_of_e{i}_p"]
        of_rho = d[f"bw_of_e{i}_rho"]
        im_by = d[f"bw_im_e{i}_By"]
        im_p = d[f"bw_im_e{i}_p"]
        im_rho = d[f"bw_im_e{i}_rho"]
        cons_errs.append(float(d[f"bw_of_e{i}_cons_err"]))
        cons_errs.append(float(d[f"bw_im_e{i}_cons_err"]))
        if int(d[f"bw_of_e{i}_conv"]) != 1:
            conv_ok = False
        if not (
            np.all(of_rho > 0.05)
            and np.all(of_p > 0.05)
            and np.all(im_rho > 0.05)
            and np.all(im_p > 0.05)
        ):
            pos_ok = False
        l1_of.append(float(np.mean(np.abs(of_by - by_id))))
        l1_im.append(float(np.mean(np.abs(im_by - by_id))))
        of_steps.append(int(d[f"bw_of_e{i}_steps"]))
        im_steps.append(int(d[f"bw_im_e{i}_steps"]))

    mono_of = l1_of[0] > l1_of[1] > l1_of[2]
    mono_im = l1_im[0] > l1_im[1] > l1_im[2]
    max_cons = max(cons_errs)

    # Probe comparison against Lier+25 Fig. 3 vector diagnostics at x=0.15, 0.30 (full t_end=0.4)
    probe_ok = True
    probe_msg = "short-t test scale"
    if t_end >= 0.35 and len(x) >= 128:
        # Paper targets at x=0.15 (Survey Sec. 4.3):
        # eta=1e-2: OF=(-0.454, 0.382), IMEX=(-0.268, 0.443)
        # eta=1e-3: OF=(-0.581, 0.326), IMEX=(-0.492, 0.370)
        # eta=1e-4: OF=(-0.732, 0.242), IMEX=(-0.770, 0.215)
        # At x=0.30: Ideal & eta<=1e-3 give (-0.771, 0.215)
        of0_15 = float(np.interp(0.15, x, d["bw_of_e0_By"]))
        im0_15 = float(np.interp(0.15, x, d["bw_im_e0_By"]))
        of1_15 = float(np.interp(0.15, x, d["bw_of_e1_By"]))
        im1_15 = float(np.interp(0.15, x, d["bw_im_e1_By"]))
        id_30 = float(np.interp(0.30, x, by_id))
        of2_30 = float(np.interp(0.30, x, d["bw_of_e2_By"]))
        im2_30 = float(np.interp(0.30, x, d["bw_im_e2_By"]))
        probe_ok = (
            abs(of0_15 - (-0.454)) < 0.08
            and abs(im0_15 - (-0.268)) < 0.08
            and abs(of1_15 - (-0.581)) < 0.08
            and abs(im1_15 - (-0.492)) < 0.08
            and abs(id_30 - (-0.771)) < 0.02
            and abs(of2_30 - (-0.771)) < 0.02
            and abs(im2_30 - (-0.771)) < 0.02
            and (of_steps[2] > of_steps[1] >= of_steps[0])
            and (im_steps[0] == im_steps[1] == im_steps[2])
        )
        probe_msg = (
            f"x=0.15 OF/IMEX(1e-2)=({of0_15:.3f},{im0_15:.3f}), x=0.30=({id_30:.3f},{of2_30:.3f})"
        )

    ok = max_cons < 1.0e-12 and pos_ok and conv_ok and mono_of and mono_im and probe_ok
    return ok, (
        f"max_cons={max_cons:.2e}, L1_OF={[round(v, 4) for v in l1_of]}, "
        f"L1_IM={[round(v, 4) for v in l1_im]}, {probe_msg}"
    )


def _check_orszag_tang(d: np.lib.npyio.NpzFile) -> tuple[bool, str]:
    fracs = d["ot_energy_fracs"]
    lit_sup = float(d["ot_literal_superluminal_frac"])
    # Independent 128x128 quadrature check of inferred a = 0.8/sqrt(2), gamma_hat = 4/3
    n = 128
    xs = (np.arange(n, dtype=float) + 0.5) * (2.0 * np.pi / n)
    xo, yo = np.meshgrid(xs, xs, indexing="ij")
    a_v = 0.8 / np.sqrt(2.0)
    vx, vy = -a_v * np.sin(yo), a_v * np.sin(xo)
    g = 1.0 / np.sqrt(1.0 - (vx * vx + vy * vy))
    bx, by = -np.sin(yo), np.sin(2.0 * xo)
    e_em = 0.5 * (bx * bx + by * by + (vx * by - vy * bx) ** 2)
    e_ke = g * (g - 1.0)
    e_en = 40.0 * g * g - 10.0
    ref = np.array([np.mean(e_em), np.mean(e_ke), np.mean(e_en)], dtype=float)
    ref /= np.sum(ref)
    diff = float(np.max(np.abs(fracs - ref)))
    ok = (
        abs(float(np.sum(fracs)) - 1.0) < 1.0e-12
        and diff < 1.0e-5
        and abs(float(fracs[0]) - 0.01084827) < 1.0e-5
        and abs(float(fracs[1]) - 0.00605159) < 1.0e-5
        and abs(float(fracs[2]) - 0.98310017) < 1.0e-5
        and 0.15 < lit_sup < 0.17
    )
    f_round = [round(float(v), 6) for v in fracs]
    return ok, f"fracs={f_round}, ref_diff={diff:.2e}, lit_superlum={lit_sup:.4f}"


def _check_figures(out_dir: Path) -> tuple[bool, str]:
    tracked_dir = (Path(__file__).resolve().parent / "outputs").resolve()
    if out_dir.resolve() != tracked_dir:
        return (
            True,
            f"Cold/alternate output dir ({out_dir.name}); figure PNG check applies to outputs/",
        )
    missing = [f for f in EXPECTED_FIGURES if not (out_dir / f).is_file()]
    if missing:
        return False, f"Missing figure PNGs: {missing}"
    small = [f for f in EXPECTED_FIGURES if (out_dir / f).stat().st_size < 25_000]
    if small:
        return False, f"Unexpectedly small PNGs (<25 KiB): {small}"
    sizes_kb = {f: round((out_dir / f).stat().st_size / 1024.0, 1) for f in EXPECTED_FIGURES}
    return True, f"All 4 figures present and non-trivial (KiB): {sizes_kb}"


def run_verification(out_dir: Path) -> tuple[bool, list[dict[str, object]]]:
    npz_path = out_dir / "results.npz"
    if not npz_path.is_file():
        return False, [{"name": "results_exists", "passed": False, "detail": f"Missing {npz_path}"}]

    with np.load(npz_path) as d:
        raw_checks = [
            ("npz_schema_and_finiteness", _check_npz_schema(d)),
            ("telegraph_exact_and_pde_residuals", _check_telegraph_and_pde()),
            ("constitutive_tensors_and_dual_inversion", _check_tensors_and_inversion(d)),
            ("dispersion_and_causality_audit", _check_dispersion_and_causality(d)),
            ("telegraph_1d_convergence", _check_telegraph_1d(d)),
            ("telegraph_2d_fct_convergence", _check_telegraph_2d(d)),
            ("brio_wu_conservation_and_convergence", _check_brio_wu(d)),
            ("orszag_tang_audit", _check_orszag_tang(d)),
            ("figures_and_artifacts", _check_figures(out_dir)),
        ]

    checks = [
        {"name": name, "passed": bool(passed), "detail": detail}
        for name, (passed, detail) in raw_checks
    ]
    all_passed = all(c["passed"] for c in checks)
    report = {"all_passed": all_passed, "checks": checks}
    (out_dir / "verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return all_passed, checks


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify One-Form Resistive RMHD reproduction.")
    parser.add_argument("--scale", default="default", choices=("test", "default", "paper"))
    add_output_argument(parser)
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out, scale=args.scale)
    all_passed, checks = run_verification(out_dir)
    for c in checks:
        tag = "PASS" if c["passed"] else "FAIL"
        print(f"[{tag}] {c['name']}: {c['detail']}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
