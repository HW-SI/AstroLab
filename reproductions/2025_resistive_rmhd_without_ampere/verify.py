"""Independent fortress verification gate for the 2025 One-Form Resistive RMHD reproduction."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigvals, expm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from astrolab._io import add_output_argument, output_directory  # noqa: E402
from astrolab.rmhd_constitutive import (  # noqa: E402
    conserved_to_primitive_3dui,
    conserved_to_primitive_scalar,
    ideal_stress_energy,
    magnetic_source_matrix,
    one_form_current,
    primitive_to_conserved,
    solve_magnetic_time_derivative,
)
from astrolab.rmhd_waves import (  # noqa: E402
    boosted_telegraph_1d,
    linearized_front_eigenvalues,
    magnetosonic_front_speeds,
    rotated_boosted_telegraph_2d,
    telegraph_amplitude,
    telegraph_modes,
)

REPRO_DIR = Path(__file__).resolve().parent
REF_TARGETS_PATH = REPRO_DIR / "reference" / "paper_targets.json"

EXPECTED_FIGURES: tuple[str, ...] = (
    "fig1_boosted_telegraph_1d.png",
    "fig2_rotated_telegraph_2d_convergence.png",
    "fig3_brio_wu_shock_comparison.png",
    "fig4_dispersion_causality_audit.png",
)


def _load_paper_targets() -> dict[str, object]:
    return json.loads(REF_TARGETS_PATH.read_text(encoding="utf-8"))


def _build_expected_schema(d: np.lib.npyio.NpzFile) -> dict[str, tuple[tuple[int, ...], str]]:
    """Build exact (shape, dtype_kind) map for EVERY key in results.npz."""
    n1_len = int(len(d["t1d_n_list"]))
    n1_plot = int(len(d["t1d_x"]))
    n2_len = int(len(d["t2d_n_list"]))
    nx2 = int(d["t2d_n_list"][-1])
    ny2 = nx2 // 2
    n_bw = int(len(d["bw_x"]))

    schema: dict[str, tuple[tuple[int, ...], str]] = {
        "runtime_seconds": ((), "f"),
        "t1d_n_list": ((n1_len,), "i"),
        "t1d_l1": ((n1_len,), "f"),
        "t1d_linf": ((n1_len,), "f"),
        "t1d_order_l1_fit": ((), "f"),
        "t1d_order_linf_fit": ((), "f"),
        "t1d_order_l1_pair": ((), "f"),
        "t1d_order_linf_pair": ((), "f"),
        "t1d_x": ((n1_plot,), "f"),
        "t1d_by_init": ((n1_plot,), "f"),
        "t1d_by_num": ((n1_plot,), "f"),
        "t1d_by_exact": ((n1_plot,), "f"),
        "t1d_By_num": ((n1_plot,), "f"),
        "t1d_By_exact": ((n1_plot,), "f"),
        "t2d_n_list": ((n2_len,), "i"),
        "t2d_end_time": ((), "f"),
        "t2d_l1_b": ((n2_len,), "f"),
        "t2d_linf_b": ((n2_len,), "f"),
        "t2d_l1_Bx": ((n2_len,), "f"),
        "t2d_linf_Bx": ((n2_len,), "f"),
        "t2d_order_l1_fit": ((), "f"),
        "t2d_order_linf_fit": ((), "f"),
        "t2d_order_l1_pair": ((), "f"),
        "t2d_order_linf_pair": ((), "f"),
        "t2d_div_init": ((n2_len,), "f"),
        "t2d_div_final": ((n2_len,), "f"),
        "t2d_div_drift": ((n2_len,), "f"),
        "t2d_x": ((nx2,), "f"),
        "t2d_y": ((ny2,), "f"),
        "t2d_Bx_num": ((nx2, ny2), "f"),
        "t2d_By_num": ((nx2, ny2), "f"),
        "t2d_bx_num": ((nx2, ny2), "f"),
        "t2d_by_num": ((nx2, ny2), "f"),
        "bw_etas": ((3,), "f"),
        "bw_taus": ((3,), "f"),
        "bw_t_end": ((), "f"),
        "bw_x": ((n_bw,), "f"),
        "bw_ideal_By": ((n_bw,), "f"),
        "bw_ideal_p": ((n_bw,), "f"),
        "bw_ideal_rho": ((n_bw,), "f"),
        "bw_ideal_ux": ((n_bw,), "f"),
        "bw_ideal_U0_int": ((4,), "f"),
        "bw_ideal_U_end_int": ((4,), "f"),
        "bw_ideal_flux_acc": ((4,), "f"),
        "bw_ideal_cons_err": ((), "f"),
        "bw_ideal_max_recon_err": ((), "f"),
        "bw_of_e0_s14_By": ((n_bw,), "f"),
        "bw_of_e0_s14_p": ((n_bw,), "f"),
        "alf_kappa": ((121,), "f"),
        "alf_roots_re": ((121, 3), "f"),
        "alf_roots_im": ((121, 3), "f"),
        "alf_is_overdamped": ((121,), "i"),
        "alf_phase_spd": ((121,), "f"),
        "wf_theta_deg": ((91,), "f"),
        "wf_tube_r2": ((91,), "f"),
        "wf_tube_r4": ((91,), "f"),
        "wf_blast_ext": ((91,), "f"),
        "wf_tube_l2": ((91,), "f"),
        "wf_max_eig_diff": ((), "f"),
        "cmap_sigma_m": ((61,), "f"),
        "cmap_tau_over_r": ((71,), "f"),
        "cmap_max_w": ((71, 61), "f"),
        "inv_err_3dui": ((64,), "f"),
        "inv_err_scalar": ((64,), "f"),
        "inv_iter_3dui": ((64,), "i"),
        "inv_iter_scalar": ((64,), "i"),
        "inv_all_conv": ((2,), "i"),
        "ot_energy_fracs": ((3,), "f"),
        "ot_literal_superluminal_frac": ((), "f"),
        "of_time_nsteps": ((4,), "i"),
        "of_time_diffs": ((3,), "f"),
        "of_time_orders": ((2,), "f"),
    }
    for i in range(3):
        t = f"e{i}"
        schema.update(
            {
                f"bw_of_{t}_By": ((n_bw,), "f"),
                f"bw_of_{t}_by": ((n_bw,), "f"),
                f"bw_of_{t}_p": ((n_bw,), "f"),
                f"bw_of_{t}_rho": ((n_bw,), "f"),
                f"bw_of_{t}_ux": ((n_bw,), "f"),
                f"bw_of_{t}_U0_int": ((4,), "f"),
                f"bw_of_{t}_U_end_int": ((4,), "f"),
                f"bw_of_{t}_flux_acc": ((4,), "f"),
                f"bw_of_{t}_cons_err": ((), "f"),
                f"bw_of_{t}_max_recon_err": ((), "f"),
                f"bw_of_{t}_superlum_frac": ((), "f"),
                f"bw_of_{t}_steps": ((), "i"),
                f"bw_of_{t}_conv": ((), "i"),
                f"bw_im_{t}_By": ((n_bw,), "f"),
                f"bw_im_{t}_p": ((n_bw,), "f"),
                f"bw_im_{t}_rho": ((n_bw,), "f"),
                f"bw_im_{t}_ux": ((n_bw,), "f"),
                f"bw_im_{t}_Ez": ((n_bw,), "f"),
                f"bw_im_{t}_U0_int": ((4,), "f"),
                f"bw_im_{t}_U_end_int": ((4,), "f"),
                f"bw_im_{t}_flux_acc": ((4,), "f"),
                f"bw_im_{t}_cons_err": ((), "f"),
                f"bw_im_{t}_max_imp_res": ((), "f"),
                f"bw_im_{t}_max_recon_err": ((), "f"),
                f"bw_im_{t}_steps": ((), "i"),
            }
        )
    return schema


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
    if not REF_TARGETS_PATH.is_file():
        return False, f"Missing reference targets file: {REF_TARGETS_PATH}"
    for req_base in ("t1d_n_list", "t1d_x", "t2d_n_list", "bw_x"):
        if req_base not in d.files:
            return False, f"Missing core shape key: {req_base}"
    schema = _build_expected_schema(d)
    keys = set(d.files)
    expected_keys = set(schema)
    missing = sorted(expected_keys - keys)
    extra = sorted(keys - expected_keys)
    if missing or extra:
        return False, f"Key mismatch: missing={missing}, extra={extra}"
    bad_shape = []
    bad_dtype = []
    nonfinite = []
    for k, (exp_shape, exp_kind) in sorted(schema.items()):
        arr = d[k]
        if arr.shape != exp_shape:
            bad_shape.append(f"{k}:{arr.shape}!={exp_shape}")
        if arr.dtype.kind != exp_kind:
            bad_dtype.append(f"{k}:{arr.dtype}!={exp_kind}")
        if not np.all(np.isfinite(arr)):
            nonfinite.append(k)
    if bad_shape or bad_dtype or nonfinite:
        return False, f"shape={bad_shape[:4]}, dtype={bad_dtype[:4]}, nonfinite={nonfinite[:4]}"
    if float(d["runtime_seconds"]) <= 0.0:
        return False, "runtime_seconds must be positive"
    if not np.allclose(d["bw_etas"], [1.0e-2, 1.0e-3, 1.0e-4]):
        return False, "bw_etas mismatch"
    if not np.allclose(d["bw_taus"], [2.0e-2, 2.0e-3, 4.0e-4]):
        return False, "bw_taus mismatch"
    return True, f"All {len(schema)} NPZ keys exact in name, shape, dtype, and finiteness"


def _check_telegraph_and_pde() -> tuple[bool, str]:
    # 1. Exact expm across overdamped, critical, near-critical, and oscillatory regimes
    max_expm_err = 0.0
    for k, r, tau in (
        (0.2, 0.05, 0.2),
        (5.0, 0.1, 0.1),
        (4.999999999995, 0.1, 0.1),
        (2.0 * np.pi, 0.1, 0.1),
    ):
        f0, g0, t_val = 1.3, -0.7, 0.35
        a_ode = np.array([[0.0, 1.0], [-r * k * k / tau, -1.0 / tau]], dtype=float)
        y_ref = expm(a_ode * t_val) @ np.array([f0, g0])
        f_num = telegraph_amplitude(np.array([t_val]), k=k, r=r, tau=tau, f0=f0, g0=g0)
        max_expm_err = max(max_expm_err, float(abs(f_num[0] - y_ref[0])))
    sp_c, sm_c = telegraph_modes(5.0, 0.1, 0.1)
    crit_real_ok = sp_c.imag == 0.0 and sm_c.imag == 0.0 and abs(sp_c.real + 5.0) < 1.0e-14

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
        crit_real_ok
        and max_expm_err < 1.0e-13
        and res_1d < 1.0e-8
        and div_2d < 1.0e-8
        and ind_2d < 1.0e-8
        and j_match < 1.0e-8
    )
    return ok, (
        f"expm_err={max_expm_err:.2e}, crit_ok={crit_real_ok}, res_1d={res_1d:.2e}, "
        f"div_2d={div_2d:.2e}, ind_2d={ind_2d:.2e}, J_match={j_match:.2e}"
    )


def _check_tensors_and_inversion(d: np.lib.npyio.NpzFile) -> tuple[bool, str]:
    u_vec = np.array([1.2, -0.7, 0.5])
    b_vec = np.array([0.4, 0.8, -0.3])
    rho_v, p_v, gh = 1.7, 2.3, 4.0 / 3.0
    t_mat = ideal_stress_energy(np.array(rho_v), np.array(p_v), u_vec, b_vec, gh)["T"]
    sym_err = float(np.max(np.abs(t_mat - t_mat.T)))
    eta = np.diag([-1.0, 1.0, 1.0, 1.0])
    trace_err = abs(float(np.sum(eta * t_mat)) - (-(rho_v + p_v / (gh - 1.0)) + 3.0 * p_v))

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

    # Live inversion check + BOTH Codex H1 counterexamples (A: ill-cond rejected; B: 1e-15)
    u_a = np.array([[np.sqrt(9999.0), 0.0, 0.0]])
    b_a = np.array([[0.0, np.sqrt(3.0e6), 0.0]])
    ua_c = primitive_to_conserved(np.array([1.0]), np.array([1.0]), u_a, b_a, b_a, 2.0)
    r3_a = conserved_to_primitive_3dui(ua_c[:, 0], ua_c[:, 1:4], ua_c[:, 4], b_a, 2.0)
    rs_a = conserved_to_primitive_scalar(ua_c[:, 0], ua_c[:, 1:4], ua_c[:, 4], b_a, 2.0)
    ca_rejected = (not bool(r3_a.converged[0])) and (not bool(rs_a.converged[0]))

    sc = 1.0e-15
    u_b = np.array([[np.sqrt(99.0), 0.0, 0.0]])
    b_b = np.array([[np.sqrt(3.0 * sc) * 0.6, np.sqrt(3.0 * sc) * 0.8, 0.0]])
    ub_c = primitive_to_conserved(np.array([sc]), np.array([sc]), u_b, b_b, b_b, 2.0)
    r3_b = conserved_to_primitive_3dui(ub_c[:, 0], ub_c[:, 1:4], ub_c[:, 4], b_b, 2.0)
    rs_b = conserved_to_primitive_scalar(ub_c[:, 0], ub_c[:, 1:4], ub_c[:, 4], b_b, 2.0)
    cb_err = max(abs(float(r3_b.p[0]) / sc - 1.0), abs(float(rs_b.p[0]) / sc - 1.0))
    cb_ok = bool(r3_b.converged[0]) and bool(rs_b.converged[0]) and cb_err < 1.0e-10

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
        and ca_rejected
        and cb_ok
        and stored_ok
    )
    return ok, (
        f"sym={sym_err:.1e}, trace={trace_err:.1e}, M_fd={m_fd_err:.1e}, SM={sm_err:.1e}, "
        f"H1_A_rej={ca_rejected}, H1_B_err={cb_err:.1e}"
    )


def _check_dispersion_and_causality(d: np.lib.npyio.NpzFile) -> tuple[bool, str]:
    # 1. Independent 6-var eigenproblem vs repaired Eq. (B9d)
    states = [
        (0.125, 0.1, 2.0, 0.5, 0.01, 0.02, float(np.sqrt(7.0 / 4.0))),
        (0.125, 0.1, 2.0, 0.5, 0.01, 0.04, float(np.sqrt(7.0 / 8.0))),
        (1.0e-3, 1.0e-3, 4.0 / 3.0, 0.1, 0.018, 0.09, 1.02995248),
        (1.0, 1.0, 2.0, 0.5, 0.01, 0.02, 0.83205029),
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

    # 2. Verify printed Eq. (B9d) typo fails field-free H=0, rho=2 check
    w_typo = magnetosonic_front_speeds(
        2.0, 1.0, 0.0, 0.0, 4.0 / 3.0, 0.01, 0.02, use_printed_typo=True
    )
    w_rep = magnetosonic_front_speeds(
        2.0, 1.0, 0.0, 0.0, 4.0 / 3.0, 0.01, 0.02, use_printed_typo=False
    )
    cs_exact = float(np.sqrt((4.0 / 3.0) * 1.0 / (2.0 + 4.0 * 1.0)))
    typo_ok = (
        w_rep.is_real
        and np.allclose(w_rep.w_ms_roots, [0.0, cs_exact, float(np.sqrt(0.5))], atol=1.0e-12)
        and (not w_typo.is_real)
    )

    # 3. Full 121-point Alfvén stability & cubic polynomial residual check (kills MT6!)
    kappas = d["alf_kappa"]
    re_s = d["alf_roots_re"]
    im_s = d["alf_roots_im"]
    s_all = re_s + 1j * im_s
    a_val = (0.25 / (3.0 + 0.25)) * 0.5  # 1/26
    r_a, tau_a = 0.01, 0.02
    k2 = (kappas * kappas)[:, None]
    poly = (1.0 + tau_a * s_all) * (s_all * s_all + a_val * k2) + r_a * k2 * s_all
    poly_scale = np.maximum(
        1.0, np.abs(tau_a * s_all**3) + np.abs((a_val + r_a / tau_a) * k2 * s_all)
    )
    max_alf_poly_res = float(np.max(np.abs(poly) / poly_scale))
    alf_stable = bool(np.all(re_s < 0.0))
    # Verify phase speed & overdamped mask consistency across all 121 points
    max_im_per_k = np.max(np.abs(im_s), axis=1)
    over_re = (max_im_per_k < 1.0e-10).astype(np.int8)
    phase_re = np.where(max_im_per_k < 1.0e-10, 0.0, max_im_per_k / kappas)
    alf_meta_ok = bool(
        np.array_equal(over_re, d["alf_is_overdamped"])
        and np.allclose(phase_re, d["alf_phase_spd"], atol=1.0e-12)
        and abs(float(d["alf_phase_spd"][0]) - np.sqrt(1.0 / 26.0)) < 1.0e-4
        and abs(float(d["alf_phase_spd"][-1]) - np.sqrt(1.0 / 26.0 + 0.5)) < 1.0e-4
    )

    # 4. Stored wavefronts & causality map monotonicity
    stored_ok = (
        float(d["wf_max_eig_diff"]) < 1.0e-12
        and abs(float(np.max(d["wf_tube_r2"])) - np.sqrt(7.0 / 4.0)) < 1.0e-5
        and abs(float(np.max(d["wf_tube_r4"])) - np.sqrt(7.0 / 8.0)) < 1.0e-5
        and abs(float(np.max(d["wf_blast_ext"])) - 1.02995248) < 1.0e-4
        and abs(float(np.max(d["wf_tube_l2"])) - 0.83205029) < 1.0e-4
        and bool(np.all(d["cmap_max_w"][-1, :] < d["cmap_max_w"][0, :]))
    )
    ok = (
        max_diff < 1.0e-12
        and max_target_err < 1.0e-4
        and typo_ok
        and alf_stable
        and max_alf_poly_res < 1.0e-11
        and alf_meta_ok
        and stored_ok
    )
    return ok, (
        f"eig_diff={max_diff:.1e}, typo_ok={typo_ok}, alf_stable={alf_stable}, "
        f"alf_poly={max_alf_poly_res:.1e}, tubeR2={np.max(d['wf_tube_r2']):.5f}"
    )


def _check_telegraph_1d(d: np.lib.npyio.NpzFile) -> tuple[bool, str]:
    n_list = d["t1d_n_list"]
    l1 = d["t1d_l1"]
    linf = d["t1d_linf"]
    strict_dec = bool(np.all(np.diff(l1) < 0.0) and np.all(np.diff(linf) < 0.0))

    # Recompute exact solution independently on t1d_x to catch tampered exact or num arrays (MT1!)
    x = d["t1d_x"]
    ex0 = boosted_telegraph_1d(x, 0.0)["b_y"]
    ex4 = boosted_telegraph_1d(x, 0.4)
    exact_ok = bool(
        np.allclose(d["t1d_by_init"], ex0, atol=1.0e-12)
        and np.allclose(d["t1d_by_exact"], ex4["b_y"], atol=1.0e-12)
        and np.allclose(d["t1d_By_exact"], ex4["B_y"], atol=1.0e-12)
    )
    err_show = np.abs(d["t1d_by_num"] - ex4["b_y"])
    idx_show = int(np.where(n_list == len(x))[0][0])
    norm_match = (
        abs(float(np.mean(err_show)) - float(l1[idx_show])) < 1.0e-12
        and abs(float(np.max(err_show)) - float(linf[idx_show])) < 1.0e-12
    )
    log_n = np.log2(n_list.astype(float))
    p_l1_fit = float(-np.polyfit(log_n, np.log2(l1), 1)[0])
    p_li_fit = float(-np.polyfit(log_n, np.log2(linf), 1)[0])
    p_l1_pair = float(np.log2(l1[-2] / l1[-1]) / np.log2(n_list[-1] / n_list[-2]))
    p_li_pair = float(np.log2(linf[-2] / linf[-1]) / np.log2(n_list[-1] / n_list[-2]))
    ord_ok = (
        abs(p_l1_fit - float(d["t1d_order_l1_fit"])) < 1.0e-12
        and abs(p_li_fit - float(d["t1d_order_linf_fit"])) < 1.0e-12
        and abs(p_l1_pair - float(d["t1d_order_l1_pair"])) < 1.0e-12
        and abs(p_li_pair - float(d["t1d_order_linf_pair"])) < 1.0e-12
    )
    is_fine = int(n_list[-1]) >= 128
    ok = (
        strict_dec
        and exact_ok
        and norm_match
        and ord_ok
        and p_l1_pair > 1.85
        and p_li_pair > 1.85
        and (not is_fine or (float(l1[idx_show]) < 2.0e-4 and float(linf[idx_show]) < 1.0e-3))
    )
    return ok, (
        f"N={list(map(int, n_list))}, fit=({p_l1_fit:.2f},{p_li_fit:.2f}), "
        f"pair=({p_l1_pair:.2f},{p_li_pair:.2f}), min_t0={np.min(ex0):.5f}"
    )


def _check_telegraph_2d(d: np.lib.npyio.NpzFile, ref: dict[str, object]) -> tuple[bool, str]:
    n_list = d["t2d_n_list"]
    l1_b = d["t2d_l1_b"]
    linf_b = d["t2d_linf_b"]
    l1_bx = d["t2d_l1_Bx"]
    linf_bx = d["t2d_linf_Bx"]
    div_drift = d["t2d_div_drift"]
    t_end = float(d["t2d_end_time"])

    # Independently evaluate exact 2D wave on finest grid & recompute ALL 4 norms (kills MT3)
    xi, yi = np.meshgrid(d["t2d_x"], d["t2d_y"], indexing="ij")
    ex = rotated_boosted_telegraph_2d(
        xi, yi, t_end, tan_alpha=2.0, u_y=0.5, k=2.0 * np.pi, r=0.2, tau=0.2
    )
    eb_re = np.hypot(d["t2d_bx_num"] - ex["b_x"], d["t2d_by_num"] - ex["b_y"])
    eBx_re = np.abs(d["t2d_Bx_num"] - ex["B_x"])
    eBy_re = np.abs(d["t2d_By_num"] - ex["B_y"])
    norms_re_match = (
        abs(float(np.mean(eb_re)) - float(l1_b[-1])) < 1.0e-12
        and abs(float(np.max(eb_re)) - float(linf_b[-1])) < 1.0e-12
        and abs(float(np.mean(eBx_re)) - float(l1_bx[-1])) < 1.0e-12
        and abs(float(np.max(eBx_re)) - float(linf_bx[-1])) < 1.0e-12
        and float(np.max(eBy_re)) < 5.0 * float(linf_bx[-1]) + 1.0e-3
    )

    # Independent corner divergence recomputation
    nx = int(n_list[-1])
    ny = nx // 2
    dx, dy = 1.0 / nx, 0.5 / ny
    bxl, byl = d["t2d_Bx_num"], d["t2d_By_num"]
    div_c = ((bxl[1:, :-1] + bxl[1:, 1:]) - (bxl[:-1, :-1] + bxl[:-1, 1:])) / (2.0 * dx) + (
        (byl[:-1, 1:] + byl[1:, 1:]) - (byl[:-1, :-1] + byl[1:, :-1])
    ) / (2.0 * dy)
    div_match = abs(float(np.max(np.abs(div_c))) - float(d["t2d_div_final"][-1])) < 1.0e-12

    log_n = np.log2(n_list.astype(float))
    ord_l1_fit = float(-np.polyfit(log_n, np.log2(l1_b), 1)[0])
    ord_li_fit = float(-np.polyfit(log_n, np.log2(linf_b), 1)[0])
    ord_l1_pair = float(np.log2(l1_b[-2] / l1_b[-1]) / np.log2(n_list[-1] / n_list[-2]))
    ord_li_pair = float(np.log2(linf_b[-2] / linf_b[-1]) / np.log2(n_list[-1] / n_list[-2]))
    ord_match = (
        abs(ord_l1_fit - float(d["t2d_order_l1_fit"])) < 1.0e-12
        and abs(ord_li_fit - float(d["t2d_order_linf_fit"])) < 1.0e-12
        and abs(ord_l1_pair - float(d["t2d_order_l1_pair"])) < 1.0e-12
        and abs(ord_li_pair - float(d["t2d_order_linf_pair"])) < 1.0e-12
    )
    p_bx_l1 = float(np.log2(l1_bx[-2] / l1_bx[-1]) / np.log2(n_list[-1] / n_list[-2]))
    p_bx_li = float(np.log2(linf_bx[-2] / linf_bx[-1]) / np.log2(n_list[-1] / n_list[-2]))

    is_full = t_end >= 0.75 and int(n_list[-1]) >= 128
    paper_ok = True
    if is_full:
        f2 = ref["fig2"]
        p_nx = np.asarray(f2["nx"], dtype=int)
        p_l1 = np.asarray(f2["l1"], dtype=float)
        p_li = np.asarray(f2["linf"], dtype=float)
        for i, nv in enumerate(n_list):
            m = np.where(p_nx == nv)[0]
            if len(m) == 1:
                j = int(m[0])
                if not (0.75 * p_l1[j] <= l1_b[i] <= 1.25 * p_l1[j]):
                    paper_ok = False
                if not (0.75 * p_li[j] <= linf_b[i] <= 1.25 * p_li[j]):
                    paper_ok = False

    min_ord = 1.80 if is_full else 1.50
    ok = (
        norms_re_match
        and div_match
        and ord_match
        and float(np.max(div_drift)) < 1.0e-11
        and ord_l1_fit > min_ord
        and ord_li_fit > min_ord
        and p_bx_l1 > min_ord
        and p_bx_li > min_ord
        and paper_ok
    )
    return ok, (
        f"N={list(map(int, n_list))}, b_fit=({ord_l1_fit:.3f},{ord_li_fit:.3f}), "
        f"Bx_pair=({p_bx_l1:.3f},{p_bx_li:.3f}), all_stage_drift={np.max(div_drift):.2e}"
    )


def _check_brio_wu(d: np.lib.npyio.NpzFile, ref: dict[str, object]) -> tuple[bool, str]:
    x = d["bw_x"]
    dx = 1.0 / len(x)
    t_end = float(d["bw_t_end"])

    # Independent conserved-state reconstruction from stored primitives (kills MT4!)
    def _reconstruct_cons_err_ideal() -> float:
        r_a, p_a, u_a, B_a = d["bw_ideal_rho"], d["bw_ideal_p"], d["bw_ideal_ux"], d["bw_ideal_By"]
        g = np.sqrt(1.0 + u_a * u_a)
        b_c = B_a / g
        wt = r_a + 2.0 * p_a + b_c * b_c
        u_rec = np.stack([r_a * g, wt * g * u_a, wt * g * g - (p_a + 0.5 * b_c * b_c), B_a], axis=0)
        u_int = np.sum(u_rec, axis=1) * dx
        return max(
            float(np.max(np.abs(u_int - d["bw_ideal_U_end_int"]))),
            float(np.max(np.abs((u_int - d["bw_ideal_U0_int"]) + d["bw_ideal_flux_acc"]))),
        )

    def _reconstruct_cons_err_of(tag: str) -> float:
        r_a = d[f"bw_of_{tag}_rho"]
        p_a = d[f"bw_of_{tag}_p"]
        u_a = d[f"bw_of_{tag}_ux"]
        B_a = d[f"bw_of_{tag}_By"]
        b_a = d[f"bw_of_{tag}_by"]
        g = np.sqrt(1.0 + u_a * u_a)
        wt = r_a + 2.0 * p_a + b_a * b_a
        u_rec = np.stack([r_a * g, wt * g * u_a, wt * g * g - (p_a + 0.5 * b_a * b_a), B_a], axis=0)
        u_int = np.sum(u_rec, axis=1) * dx
        return max(
            float(np.max(np.abs(u_int - d[f"bw_of_{tag}_U_end_int"]))),
            float(np.max(np.abs((u_int - d[f"bw_of_{tag}_U0_int"]) + d[f"bw_of_{tag}_flux_acc"]))),
        )

    def _reconstruct_cons_err_im(tag: str) -> float:
        r_a = d[f"bw_im_{tag}_rho"]
        p_a = d[f"bw_im_{tag}_p"]
        u_a = d[f"bw_im_{tag}_ux"]
        B_a = d[f"bw_im_{tag}_By"]
        E_a = d[f"bw_im_{tag}_Ez"]
        g = np.sqrt(1.0 + u_a * u_a)
        w = r_a + 2.0 * p_a
        u_rec = np.stack(
            [
                r_a * g,
                w * g * u_a - E_a * B_a,
                w * g * g - p_a + 0.5 * (B_a * B_a + E_a * E_a),
                B_a,
            ],
            axis=0,
        )
        u_int = np.sum(u_rec, axis=1) * dx
        return max(
            float(np.max(np.abs(u_int - d[f"bw_im_{tag}_U_end_int"]))),
            float(np.max(np.abs((u_int - d[f"bw_im_{tag}_U0_int"]) + d[f"bw_im_{tag}_flux_acc"]))),
        )

    re_cons = [_reconstruct_cons_err_ideal()]
    max_recon_stage = float(d["bw_ideal_max_recon_err"])
    max_imp_res = 0.0
    pos_ok = bool(np.all(d["bw_ideal_rho"] > 0.05) and np.all(d["bw_ideal_p"] > 0.05))
    conv_ok = True
    l1_of_b, l1_im_b, l1_of_p, l1_im_p = [], [], [], []
    of_steps, im_steps = [], []
    for i in range(3):
        t = f"e{i}"
        re_cons.append(_reconstruct_cons_err_of(t))
        re_cons.append(_reconstruct_cons_err_im(t))
        max_recon_stage = max(
            max_recon_stage,
            float(d[f"bw_of_{t}_max_recon_err"]),
            float(d[f"bw_im_{t}_max_recon_err"]),
        )
        max_imp_res = max(max_imp_res, float(d[f"bw_im_{t}_max_imp_res"]))
        if int(d[f"bw_of_{t}_conv"]) != 1:
            conv_ok = False
        if not (
            np.all(d[f"bw_of_{t}_rho"] > 0.05)
            and np.all(d[f"bw_of_{t}_p"] > 0.05)
            and np.all(d[f"bw_im_{t}_rho"] > 0.05)
            and np.all(d[f"bw_im_{t}_p"] > 0.05)
        ):
            pos_ok = False
        l1_of_b.append(float(np.mean(np.abs(d[f"bw_of_{t}_By"] - d["bw_ideal_By"]))))
        l1_im_b.append(float(np.mean(np.abs(d[f"bw_im_{t}_By"] - d["bw_ideal_By"]))))
        l1_of_p.append(float(np.mean(np.abs(d[f"bw_of_{t}_p"] - d["bw_ideal_p"]))))
        l1_im_p.append(float(np.mean(np.abs(d[f"bw_im_{t}_p"] - d["bw_ideal_p"]))))
        of_steps.append(int(d[f"bw_of_{t}_steps"]))
        im_steps.append(int(d[f"bw_im_{t}_steps"]))

    mono_ok = (
        l1_of_b[0] > l1_of_b[1] > l1_of_b[2]
        and l1_im_b[0] > l1_im_b[1] > l1_im_b[2]
        and l1_of_p[0] > l1_of_p[1] > l1_of_p[2]
        and l1_im_p[0] > l1_im_p[1] > l1_im_p[2]
    )
    max_re_cons = max(re_cons)

    probe_ok = True
    probe_msg = "short-t test scale"
    if t_end >= 0.35 and len(x) >= 128:
        p15 = ref["fig3_probes_x015"]
        p30 = ref["fig3_probes_x030"]
        # Check BOTH B^y AND p probes across all 3 resistivities + Ideal + M1 sensitivity!
        for i in range(3):
            t = f"e{i}"
            of_b = float(np.interp(0.15, x, d[f"bw_of_{t}_By"]))
            of_p = float(np.interp(0.15, x, d[f"bw_of_{t}_p"]))
            im_b = float(np.interp(0.15, x, d[f"bw_im_{t}_By"]))
            im_p = float(np.interp(0.15, x, d[f"bw_im_{t}_p"]))
            tol_b = 0.06 if i < 2 else 0.08
            tol_p = 0.04 if i < 2 else 0.05
            if (
                abs(of_b - float(p15["oneform_By"][i])) > tol_b
                or abs(of_p - float(p15["oneform_p"][i])) > tol_p
                or abs(im_b - float(p15["imex_By"][i])) > tol_b
                or abs(im_p - float(p15["imex_p"][i])) > tol_p
            ):
                probe_ok = False
        for arr_b, arr_p in (
            (d["bw_ideal_By"], d["bw_ideal_p"]),
            (d["bw_of_e2_By"], d["bw_of_e2_p"]),
            (d["bw_im_e2_By"], d["bw_im_e2_p"]),
        ):
            if (
                abs(float(np.interp(0.30, x, arr_b)) - float(p30["ideal_By"])) > 0.02
                or abs(float(np.interp(0.30, x, arr_p)) - float(p30["ideal_p"])) > 0.02
            ):
                probe_ok = False
        # Verify M1 HLL sensitivity control and superluminal cell fractions
        s14_shift = float(np.max(np.abs(d["bw_of_e0_s14_By"] - d["bw_of_e0_By"])))
        sup_ok = (
            float(d["bw_of_e0_superlum_frac"]) > 0.2
            and float(d["bw_of_e1_superlum_frac"]) > 0.2
            and float(d["bw_of_e2_superlum_frac"]) == 0.0
            and 0.003 < s14_shift < 0.08
        )
        steps_ok = (of_steps[2] > of_steps[1] >= of_steps[0]) and (
            im_steps[0] == im_steps[1] == im_steps[2]
        )
        probe_ok = probe_ok and sup_ok and steps_ok
        s0_f = float(d["bw_of_e0_superlum_frac"])
        s2_f = float(d["bw_of_e2_superlum_frac"])
        probe_msg = f"s14_dBy={s14_shift:.4f}, sup_e0/e2=({s0_f:.2f},{s2_f:.2f})"

    ok = (
        max_re_cons < 1.0e-11
        and max_recon_stage < 1.0e-11
        and max_imp_res < 1.0e-11
        and pos_ok
        and conv_ok
        and mono_ok
        and probe_ok
    )
    return ok, (
        f"re_cons={max_re_cons:.2e}, stage_recon={max_recon_stage:.2e}, "
        f"imex_res={max_imp_res:.2e}, {probe_msg}"
    )


def _check_oneform_temporal(d: np.lib.npyio.NpzFile) -> tuple[bool, str]:
    diffs = d["of_time_diffs"]
    ords = d["of_time_orders"]
    ords_re = np.array([np.log2(diffs[0] / diffs[1]), np.log2(diffs[1] / diffs[2])], dtype=float)
    ok = (
        bool(np.all(np.diff(diffs) < 0.0))
        and bool(np.allclose(ords, ords_re, atol=1.0e-12))
        and float(ords_re[0]) > 1.80
        and float(ords_re[1]) > 1.80
    )
    d_r = [round(float(v), 9) for v in diffs]
    o_r = [round(float(v), 3) for v in ords_re]
    return ok, f"diffs={d_r}, orders={o_r}"


def _check_orszag_tang(d: np.lib.npyio.NpzFile, ref: dict[str, object]) -> tuple[bool, str]:
    fracs = d["ot_energy_fracs"]
    lit_sup = float(d["ot_literal_superluminal_frac"])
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
    ref_q = np.array([np.mean(e_em), np.mean(e_ke), np.mean(e_en)], dtype=float)
    ref_q /= np.sum(ref_q)
    ot_ref = ref["orszag_tang_fig6_t0"]
    diff = float(np.max(np.abs(fracs - ref_q)))
    ok = (
        abs(float(np.sum(fracs)) - 1.0) < 1.0e-12
        and diff < 1.0e-5
        and abs(float(fracs[0]) - float(ot_ref["f_em"])) < 1.0e-5
        and abs(float(fracs[1]) - float(ot_ref["f_pake"])) < 1.0e-5
        and abs(float(fracs[2]) - float(ot_ref["f_en"])) < 1.0e-5
        and 0.15 < lit_sup < 0.17
    )
    f_round = [round(float(v), 6) for v in fracs]
    return ok, f"fracs={f_round}, ref_diff={diff:.2e}, lit_superlum={lit_sup:.4f}"


def _check_figures(out_dir: Path) -> tuple[bool, str]:
    tracked_dir = (REPRO_DIR / "outputs").resolve()
    if out_dir.resolve() != tracked_dir:
        return True, f"Cold/alternate output dir ({out_dir.name}); PNG check applies to outputs/"
    missing = [f for f in EXPECTED_FIGURES if not (out_dir / f).is_file()]
    if missing:
        return False, f"Missing figure PNGs: {missing}"
    small = [f for f in EXPECTED_FIGURES if (out_dir / f).stat().st_size < 25_000]
    if small:
        return False, f"Unexpectedly small PNGs (<25 KiB): {small}"
    sizes_kb = {f: round((out_dir / f).stat().st_size / 1024.0, 1) for f in EXPECTED_FIGURES}
    return True, f"All 4 figures present and non-trivial (KiB): {sizes_kb}"


def run_verification(out_dir: Path) -> tuple[bool, list[dict[str, object]]]:
    t0 = time.perf_counter()
    npz_path = out_dir / "results.npz"
    if not npz_path.is_file():
        return False, [{"name": "results_exists", "ok": False, "detail": f"Missing {npz_path}"}]

    ref = _load_paper_targets()
    with np.load(npz_path) as d:
        schema_ok, schema_msg = _check_npz_schema(d)
        if not schema_ok:
            checks = [{"name": "npz_schema_and_finiteness", "ok": False, "detail": schema_msg}]
            report = {
                "passed": 0,
                "total": len(checks),
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "all_passed": False,
                "checks": checks,
            }
            (out_dir / "verification.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
            return False, checks

        raw_checks = [
            ("npz_schema_and_finiteness", (schema_ok, schema_msg)),
            ("telegraph_exact_and_pde_residuals", _check_telegraph_and_pde()),
            ("constitutive_tensors_and_dual_inversion", _check_tensors_and_inversion(d)),
            ("dispersion_and_causality_audit", _check_dispersion_and_causality(d)),
            ("telegraph_1d_convergence", _check_telegraph_1d(d)),
            ("telegraph_2d_fct_convergence", _check_telegraph_2d(d, ref)),
            ("brio_wu_conservation_closure_and_probes", _check_brio_wu(d, ref)),
            ("oneform_temporal_convergence", _check_oneform_temporal(d)),
            ("orszag_tang_audit", _check_orszag_tang(d, ref)),
            ("figures_and_artifacts", _check_figures(out_dir)),
        ]

    checks = [
        {"name": name, "ok": bool(passed), "detail": detail}
        for name, (passed, detail) in raw_checks
    ]
    passed_count = sum(1 for c in checks if c["ok"])
    all_passed = passed_count == len(checks)
    report = {
        "passed": passed_count,
        "total": len(checks),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "all_passed": all_passed,
        "checks": checks,
    }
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
        tag = "PASS" if c["ok"] else "FAIL"
        print(f"[{tag}] {c['name']}: {c['detail']}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
