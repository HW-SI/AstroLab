"""Cold reproduction of Lier, Jain, Armas & Porth (2025), PRD 112, 083059.

Lean driver over the clean-room Apache-2.0 components ``astrolab.fv_schemes``,
``astrolab.rmhd_constitutive`` and ``astrolab.rmhd_waves`` (zero GPL/BHAC code):
1. Fig. 1 (b2-128.pdf): Boosted 1D one-form telegraph wave (u^x=1, r=tau=0.1,
   t_end=0.4) and 1D mesh convergence (``evolve_telegraph_1d``).
2. Fig. 2 (Telegraph2DboostedConvergence.pdf): Rotated, boosted 2D one-form
   telegraph wave (tan(alpha)=2, u^y=0.5, r=tau=0.2, t_end=0.8) with Tóth (2000)
   flux-CT second-order convergence and corner-divergence preservation
   (``evolve_telegraph_2d_fct``).
3. Fig. 3 (BriuWu.pdf): Transverse relativistic Brio-Wu shock tube (gamma_hat=2,
   B^x=0, t_end=0.4) across eta = 1e-2, 1e-3, 1e-4 for explicit One-form RMHD,
   Traditional Maxwell-Ohm RMHD (ARS(2,2,2) IMEX) and Ideal RMHD
   (``evolve_brio_wu_{oneform,imex,ideal}``) with flux-compensated conservation audits.
4. Fig. 4 (Appendix B/F & Orszag-Tang audit): Finite-kappa Alfvén cubic dispersion,
   repaired Eq. (B9d) magnetosonic wavefronts vs. 6-variable generalized eigenproblem
   (exposing superluminal 1.3229c / 1.0300c states), causality map in (tau/r, b^2/w),
   3Dui vs. 3D-Gamma-xi-bt inversion stress test, Orszag-Tang initial energy split,
   and the smooth periodic One-form temporal convergence benchmark.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from astrolab._io import add_output_argument, output_directory
from astrolab.rmhd_constitutive import (
    conserved_to_primitive_3dui,
    conserved_to_primitive_scalar,
    primitive_to_conserved,
)
from astrolab.rmhd_waves import (
    alfven_dispersion_roots,
    evolve_brio_wu_ideal,
    evolve_brio_wu_imex,
    evolve_brio_wu_oneform,
    evolve_telegraph_1d,
    evolve_telegraph_2d_fct,
    linearized_front_eigenvalues,
    magnetosonic_front_speeds,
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

# Per-run Brio-Wu arrays/diagnostics saved as bw_{of,im}_e{i}_<key> in results.npz
BW_OF_KEYS: tuple[str, ...] = (
    "By",
    "by",
    "p",
    "rho",
    "ux",
    "U0_int",
    "U_end_int",
    "flux_acc",
    "cons_err",
    "max_recon_err",
    "superlum_frac",
    "steps",
)
BW_IM_KEYS: tuple[str, ...] = (
    "By",
    "p",
    "rho",
    "ux",
    "Ez",
    "U0_int",
    "U_end_int",
    "flux_acc",
    "cons_err",
    "max_imp_res",
    "max_recon_err",
    "steps",
)
BW_IDEAL_KEYS: tuple[str, ...] = (
    "By",
    "p",
    "rho",
    "ux",
    "U0_int",
    "U_end_int",
    "flux_acc",
    "cons_err",
    "max_recon_err",
)


def _convergence_orders(n_list: tuple[int, ...], err: list[float]) -> tuple[float, float]:
    """Least-squares log-log fit order and last-pair order of an error sequence."""
    fit = float(-np.polyfit(np.log2(np.asarray(n_list, dtype=float)), np.log2(err), 1)[0])
    pair = float(np.log2(err[-2] / err[-1]) / np.log2(n_list[-1] / n_list[-2]))
    return fit, pair


# ---------------------------------------------------------------------------
# Fig. 4: Dispersion, Appendix B Causality Audit, Inversion Stress Test & OT Split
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
        evolve_brio_wu_oneform(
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
        res1 = evolve_telegraph_1d(int(n1), t_end=0.4)
        l1_1d.append(float(res1["l1"]))
        linf_1d.append(float(res1["linf"]))
        if int(n1) == n1d_plot:
            show_1d = res1
    assert show_1d is not None
    order_1d_l1_fit, order_1d_l1_pair = _convergence_orders(n1d_list, l1_1d)
    order_1d_linf_fit, order_1d_linf_pair = _convergence_orders(n1d_list, linf_1d)

    # 2. Fig. 2: 2D rotated boosted telegraph + FCT convergence (finest grid shown)
    n2d_list = tuple(cfg["n2d_list"])
    t2d_end = float(cfg["t2d_end"])
    res2d = [evolve_telegraph_2d_fct(int(n2), t_end=t2d_end) for n2 in n2d_list]
    show_2d = res2d[-1]
    l1_2d_b = [float(r2["l1_b"]) for r2 in res2d]
    linf_2d_b = [float(r2["linf_b"]) for r2 in res2d]
    order_2d_l1_fit, order_2d_l1_pair = _convergence_orders(n2d_list, l1_2d_b)
    order_2d_linf_fit, order_2d_linf_pair = _convergence_orders(n2d_list, linf_2d_b)

    # 3. Fig. 3: Brio-Wu shock tube across 3 resistivities (+ M1 s_max=1.4 control)
    n_bw = int(cfg["n_bw"])
    t_bw = float(cfg["t_bw"])
    bw_ideal = evolve_brio_wu_ideal(n_bw, t_end=t_bw)
    etas = (1.0e-2, 1.0e-3, 1.0e-4)
    taus = (2.0e-2, 2.0e-3, 4.0e-4)
    bw_of = [evolve_brio_wu_oneform(n_bw, et, ta, t_end=t_bw) for et, ta in zip(etas, taus)]
    bw_im = [evolve_brio_wu_imex(n_bw, et, t_end=t_bw) for et in etas]
    bw_of_s14 = evolve_brio_wu_oneform(n_bw, etas[0], taus[0], t_end=t_bw, s_max=1.4)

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
        "t2d_order_l1_fit": np.array(order_2d_l1_fit, dtype=float),
        "t2d_order_linf_fit": np.array(order_2d_linf_fit, dtype=float),
        "t2d_order_l1_pair": np.array(order_2d_l1_pair, dtype=float),
        "t2d_order_linf_pair": np.array(order_2d_linf_pair, dtype=float),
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
        "bw_of_e0_s14_By": bw_of_s14["By"],
        "bw_of_e0_s14_p": bw_of_s14["p"],
        "runtime_seconds": np.array(time.perf_counter() - t0, dtype=float),
    }
    for key in ("l1_Bx", "linf_Bx", "div_init", "div_final", "div_drift"):
        bundle[f"t2d_{key}"] = np.asarray([float(r2[key]) for r2 in res2d], dtype=float)
    for key in BW_IDEAL_KEYS:
        bundle[f"bw_ideal_{key}"] = bw_ideal[key]
    for idx_e in range(3):
        tag = f"e{idx_e}"
        for key in BW_OF_KEYS:
            bundle[f"bw_of_{tag}_{key}"] = bw_of[idx_e][key]
        bundle[f"bw_of_{tag}_conv"] = bw_of[idx_e]["converged"]
        for key in BW_IM_KEYS:
            bundle[f"bw_im_{tag}_{key}"] = bw_im[idx_e][key]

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
