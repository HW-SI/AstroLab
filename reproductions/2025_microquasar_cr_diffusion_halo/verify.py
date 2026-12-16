"""Independent verification suite for Ohira (2025) microquasar CR diffusion halo reproduction.

Recomputes every check directly from raw numerical arrays in `outputs/results.npz` and
independent digitized vector EPS benchmarks in `reference/*.csv` (never trusting
pre-computed pass flags or summary scalars). Writes `outputs/verification.json`.

Usage:
    python reproductions/2025_microquasar_cr_diffusion_halo/verify.py [--out DIR]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
import time

import numpy as np

from astrolab.cr_diffusion_3d import PC_TO_CM, YEAR_TO_S, diffusion_break_momentum
from astrolab.spherical_projection import projected_containment_radius, projected_enclosed_flux

HERE = pathlib.Path(__file__).resolve().parent
REF_DIR = HERE / "reference"
DEFAULT_OUT_DIR = HERE / "outputs"

B_GAUSS = 10.0e-6
R1_PC = 30.0
R2_PC = 60.0

FIG1_CURVES = [
    ("solid_black", 1.0e5, 30.0, 40.0),
    ("solid_red", 1.0e5, 30.0, 50.0),
    ("solid_blue", 1.0e5, 30.0, 60.0),
    ("dashed_black", 1.0e7, 30.0, 40.0),
    ("dashed_red", 1.0e7, 30.0, 50.0),
    ("dashed_blue", 1.0e7, 30.0, 60.0),
]

SOURCE_AGE_INDEX: dict[str, int] = {
    "V4641 Sgr": 0,
    "SS 433": 1,
    "GRS 1915+105": 2,
    "MAXI J1820+070": 2,
    "Cygnus X-1": 2,
}


def _load_fig1_eps() -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    grouped: dict[str, list[tuple[float, float, bool]]] = {}
    with (REF_DIR / "fig1_modification_eps.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            eps_y = int(row["eps_y"])
            grouped.setdefault(row["curve"], []).append(
                (float(row["E_cr_TeV"]), float(row["M_value"]), eps_y <= 705)
            )
    return {
        k: (
            np.array([p[0] for p in v], dtype=np.float64),
            np.array([p[1] for p in v], dtype=np.float64),
            np.array([p[2] for p in v], dtype=bool),
        )
        for k, v in grouped.items()
    }


def _load_sed_model_eps() -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    grouped: dict[str, list[tuple[float, float, bool]]] = {}
    with (REF_DIR / "fig2_6_model_sed_eps.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            grouped.setdefault(row["source"], []).append(
                (
                    float(row["E_gamma_TeV"]),
                    float(row["E2dNdE_erg_cm2_s"]),
                    row["clipped_endpoint"].strip().lower() == "true",
                )
            )
    return {
        k: (
            np.array([p[0] for p in v], dtype=np.float64),
            np.array([p[1] for p in v], dtype=np.float64),
            np.array([p[2] for p in v], dtype=bool),
        )
        for k, v in grouped.items()
    }


def _load_obs_eps() -> dict[str, list[dict[str, object]]]:
    grouped: dict[str, list[dict[str, object]]] = {}
    with (REF_DIR / "fig2_6_observed_sed_eps.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            grouped.setdefault(row["source"], []).append(
                {
                    "experiment": row["experiment"],
                    "point_type": row["point_type"],
                    "e_tev": float(row["E_gamma_TeV"]),
                    "flux": float(row["E2dNdE_erg_cm2_s"]),
                    "flux_lo": (
                        float(row["E2dNdE_lo_erg_cm2_s"]) if row["E2dNdE_lo_erg_cm2_s"] else None
                    ),
                    "flux_hi": (
                        float(row["E2dNdE_hi_erg_cm2_s"]) if row["E2dNdE_hi_erg_cm2_s"] else None
                    ),
                }
            )
    return grouped


def _log_interp(x_new: np.ndarray, x_grid: np.ndarray, y_grid: np.ndarray) -> np.ndarray:
    if np.any(y_grid <= 0.0) or not np.all(np.isfinite(y_grid)):
        return np.full_like(x_new, np.nan, dtype=np.float64)
    return np.exp(np.interp(np.log(x_new), np.log(x_grid), np.log(y_grid)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Ohira (2025) reproduction outputs.")
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    out_dir: pathlib.Path = args.out

    t0 = time.perf_counter()
    npz_path = out_dir / "results.npz"
    summary_path = out_dir / "summary.json"
    if not npz_path.exists() or not summary_path.exists():
        raise FileNotFoundError(f"Missing results.npz or summary.json in {out_dir}")

    data = np.load(npz_path)
    strict_ok = True
    try:
        json.loads(
            summary_path.read_text(encoding="utf-8"),
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-strict JSON: {c}")),
        )
    except Exception:
        strict_ok = False

    checks: list[dict[str, object]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name}: {detail}")

    # ------------------------------------------------------------------
    # V01: Corrected 3D Green kernel conservation & 2nd moments (recomputed from samples)
    # ------------------------------------------------------------------
    rd_t = float(data["rd_test_cm"])
    a_t = float(data["r_shell_test_cm"])
    t_chk = float(data["t_check_s"])

    r_pt, w_pt, g_pt = data["r_green_pt"], data["w_green_pt"], data["g_pt_vals"]
    r_sh, w_sh, k_sh = data["r_green_sh"], data["w_green_sh"], data["k_sh_vals"]
    r_ct, w_ct, f_ct = data["r_cont"], data["w_cont"], data["f_cont_vals"]

    pt_norm = float(np.dot(4.0 * math.pi * (r_pt**2) * g_pt, w_pt))
    pt_r2 = float(np.dot(4.0 * math.pi * (r_pt**4) * g_pt, w_pt)) / (1.5 * rd_t * rd_t)
    sh_norm = float(np.dot(4.0 * math.pi * (r_sh**2) * k_sh, w_sh))
    sh_r2 = float(np.dot(4.0 * math.pi * (r_sh**4) * k_sh, w_sh)) / (a_t * a_t + 1.5 * rd_t * rd_t)
    cont_norm = float(np.dot((4.0 * math.pi / t_chk) * (r_ct**2) * f_ct, w_ct))

    pt_err = abs(pt_norm - 1.0)
    pt_r2_err = abs(pt_r2 - 1.0)
    sh_err = abs(sh_norm - 1.0)
    sh_r2_err = abs(sh_r2 - 1.0)
    cont_err = abs(cont_norm - 1.0)
    nonneg_kernels = bool(np.all(g_pt >= 0.0) and np.all(k_sh >= 0.0) and np.all(f_ct >= 0.0))
    ok1 = (
        nonneg_kernels
        and pt_err < 1.0e-11
        and pt_r2_err < 1.0e-11
        and sh_err < 1.0e-11
        and sh_r2_err < 1.0e-11
        and cont_err < 1.0e-10
    )
    record(
        "V01 Green kernel conservation & 2nd moments (from radial samples)",
        ok1,
        f"pt_norm={pt_err:.2e}, pt_r2={pt_r2_err:.2e}, sh_norm={sh_err:.2e}, "
        f"sh_r2={sh_r2_err:.2e}, cont_norm={cont_err:.2e}",
    )

    # ------------------------------------------------------------------
    # V02: Three-way M(t, p) solver equivalence & r -> 0 continuity
    # ------------------------------------------------------------------
    mu = data["m_xcheck_u"]
    mr = data["m_xcheck_r"]
    ma = data["m_xcheck_a"]
    valid_m = bool(
        np.all((ma > 0.0) & (ma <= 1.0))
        and np.all((mu > 0.0) & (mu <= 1.0))
        and np.all((mr > 0.0) & (mr <= 1.0))
    )
    rel_ua = float(np.max(np.abs(mu - ma) / np.maximum(ma, 1e-30))) if valid_m else 1.0
    rel_ra = float(np.max(np.abs(mr - ma) / np.maximum(ma, 1e-30))) if valid_m else 1.0
    f0 = float(data["origin_f0"])
    ftiny = float(data["origin_f_tiny"])
    origin_rel = abs(ftiny - f0) / max(abs(f0), 1e-300) if f0 > 0.0 else 1.0
    ok2 = valid_m and rel_ua < 1.0e-10 and rel_ra < 1.0e-10 and origin_rel < 1.0e-11
    record(
        "V02 three-way M(t,p) equivalence & origin continuity",
        ok2,
        f"max_rel(time_u,ana)={rel_ua:.2e}, max_rel(radial,ana)={rel_ra:.2e}, "
        f"origin_rel={origin_rel:.2e}",
    )

    # ------------------------------------------------------------------
    # V03: Asymptotic slopes, full solid-ball profile & recomputed break scales
    # ------------------------------------------------------------------
    rd_rat = data["rd_asymp_ratio"]
    m_thin = data["m_cont_thin"]
    m_std = data["m_cont_std"]
    m_imp = data["m_imp_std"]
    rd_ball = data["rd_ball_ratio"]
    m_ball = data["m_ball_std"]
    m_sh_b = data["m_shell_on_ball_grid"]

    asymp_grids_ok = bool(
        rd_rat.ndim == 1
        and rd_rat.size >= 50
        and np.all(rd_rat > 0.0)
        and np.all(np.diff(rd_rat) > 0.0)
        and m_thin.shape == rd_rat.shape
        and m_std.shape == rd_rat.shape
        and m_imp.shape == rd_rat.shape
        and np.all((m_thin > 0.0) & (m_thin <= 1.0))
        and np.all((m_std > 0.0) & (m_std <= 1.0))
        and np.all((m_imp > 0.0) & (m_imp <= 1.0))
        and rd_ball.ndim == 1
        and np.all(rd_ball > 0.0)
        and np.all(np.diff(rd_ball) > 0.0)
        and m_ball.shape == rd_ball.shape
        and m_sh_b.shape == rd_ball.shape
    )

    idx_low = int(np.argmin(np.abs(rd_rat - 0.05)))
    m_low_meas = float(m_std[idx_low])
    m_low_pred = 0.5 + float(rd_rat[idx_low]) / (3.0 * math.sqrt(math.pi))
    low_rel = abs(m_low_meas - m_low_pred) / m_low_pred

    i1a = int(np.argmin(np.abs(rd_rat - 0.06)))
    i1b = int(np.argmin(np.abs(rd_rat - 0.12)))
    slope_1d = (
        0.5 * float(np.log(m_thin[i1b] / m_thin[i1a]) / np.log(rd_rat[i1b] / rd_rat[i1a]))
        if (m_thin[i1a] > 0.0 and m_thin[i1b] > 0.0)
        else 0.0
    )

    i3a = int(np.argmin(np.abs(rd_rat - 100.0)))
    i3b = int(np.argmin(np.abs(rd_rat - 250.0)))
    slope_3d = (
        0.5 * float(np.log(m_std[i3b] / m_std[i3a]) / np.log(rd_rat[i3b] / rd_rat[i3a]))
        if (m_std[i3a] > 0.0 and m_std[i3b] > 0.0)
        else 0.0
    )
    slope_imp = (
        0.5 * float(np.log(m_imp[i3b] / m_imp[i3a]) / np.log(rd_rat[i3b] / rd_rat[i3a]))
        if (m_imp[i3a] > 0.0 and m_imp[i3b] > 0.0)
        else 0.0
    )

    # Full-array validity for solid ball vs shell (guards against corrupt interior elements)
    ball_bounds_ok = bool(np.all((m_ball > 0.0) & (m_ball <= 1.0)) and np.all(m_sh_b > 0.0))
    ball_hi_agree = abs(float(m_ball[-1] / m_sh_b[-1]) - 1.0) if ball_bounds_ok else 1.0
    m_ball_min = float(m_ball[0])
    m_shell_min = float(m_sh_b[0])

    # Independently recompute ALL break momenta (R1 at 1e5 yr and R2 across all 3 ages)
    ages_yr = data["unified_ages_yr"]
    pb_r1_stored = float(data["pb_r1_1e5_tev"])
    pb_r1_ref = (
        float(diffusion_break_momentum(R1_PC * PC_TO_CM, 1.0e5 * YEAR_TO_S, B_GAUSS)) / 1.0e3
    )
    pb_r2_stored = data["pb_r2_ages_tev"]
    pb_r2_ref = np.array(
        [
            float(diffusion_break_momentum(R2_PC * PC_TO_CM, float(ty) * YEAR_TO_S, B_GAUSS))
            / 1.0e3
            for ty in ages_yr
        ],
        dtype=np.float64,
    )
    pb_err = max(
        abs(pb_r1_stored - pb_r1_ref) / pb_r1_ref,
        float(np.max(np.abs(pb_r2_stored - pb_r2_ref) / pb_r2_ref)),
    )
    ok3 = (
        asymp_grids_ok
        and low_rel < 1.0e-4
        and abs(slope_1d - (-0.5)) < 0.06
        and abs(slope_3d - (-1.0)) < 0.02
        and abs(slope_imp - (-1.5)) < 0.02
        and ball_bounds_ok
        and 0.0 < m_ball_min < 0.02
        and m_shell_min > 0.5
        and ball_hi_agree < 0.01
        and pb_err < 1.0e-12
    )
    record(
        "V03 asymptotic slopes, break scales & full solid-ball profile",
        ok3,
        f"low_rel={low_rel:.2e}, s1D={slope_1d:.3f}, s3D={slope_3d:.3f}, sImp={slope_imp:.3f}, "
        f"ball0={m_ball_min:.4f}, ball_hi_err={ball_hi_agree:.2e}, pb_err={pb_err:.2e}",
    )

    # ------------------------------------------------------------------
    # V04: Fig. 1 benchmark vs 384 EPS vertices (all & interior-381; BOTH rounded branches)
    # ------------------------------------------------------------------
    eps_fig1 = _load_fig1_eps()
    e_cr = data["e_cr_tev"]
    m_exact_all = data["fig1_m_exact"]
    m_rg01_all = data["fig1_m_rg01"]
    m_3e27_all = data["fig1_m_3e27"]

    rms_exact_list = []
    rms_exact_int_list = []
    max_exact_list = []
    rms_rg01_list = []
    rms_3e27_list = []
    total_fig1_pts = 0
    total_fig1_int = 0
    for idx, (cname, _ty, _r1, _r2) in enumerate(FIG1_CURVES):
        e_ref, m_ref, is_bnd = eps_fig1[cname]
        total_fig1_pts += e_ref.size
        interior = ~is_bnd
        total_fig1_int += int(np.sum(interior))
        m_ex = _log_interp(e_ref, e_cr, m_exact_all[idx])
        m_rg = _log_interp(e_ref, e_cr, m_rg01_all[idx])
        m_30 = _log_interp(e_ref, e_cr, m_3e27_all[idx])
        if np.any(~np.isfinite(m_ex)) or np.any(~np.isfinite(m_rg)) or np.any(~np.isfinite(m_30)):
            rms_exact_list.append(9.9)
            rms_exact_int_list.append(9.9)
            max_exact_list.append(9.9)
            rms_rg01_list.append(9.9)
            rms_3e27_list.append(9.9)
            continue
        d_ex = np.log10(m_ex / m_ref)
        d_rg = np.log10(m_rg / m_ref)
        d_30 = np.log10(m_30 / m_ref)
        rms_exact_list.append(float(np.sqrt(np.mean(d_ex**2))))
        rms_exact_int_list.append(float(np.sqrt(np.mean(d_ex[interior] ** 2))))
        max_exact_list.append(float(np.max(np.abs(d_ex))))
        rms_rg01_list.append(float(np.sqrt(np.mean(d_rg**2))))
        rms_3e27_list.append(float(np.sqrt(np.mean(d_30**2))))

    max_rms_exact = max(rms_exact_list)
    max_rms_int = max(rms_exact_int_list)
    max_abs_exact = max(max_exact_list)
    max_rms_rg01 = max(rms_rg01_list)
    max_rms_3e27 = max(rms_3e27_list)
    # Restore original plan thresholds (< 0.030 exact Bohm, < 0.010 BOTH rounded branches)
    ok4 = (
        total_fig1_pts == 384
        and total_fig1_int == 381
        and max_rms_exact < 0.030
        and max_abs_exact < 0.045
        and max_rms_rg01 < 0.010
        and max_rms_3e27 < 0.010
    )
    record(
        "V04 Fig. 1 vs 384 EPS vertices (exact Bohm & both rounded sensitivities)",
        ok4,
        f"pts={total_fig1_pts} (int={total_fig1_int}), exact_RMS={max_rms_exact:.4f} "
        f"(int={max_rms_int:.4f}, max={max_abs_exact:.4f}), "
        f"rg0.1pc={max_rms_rg01:.4f}, D3e27={max_rms_3e27:.4f} dex",
    )

    # ------------------------------------------------------------------
    # V05: Hadronic pp quadrature, Tp_max convergence, Jacobian & UR kinematics
    # ------------------------------------------------------------------
    sed_base = data["sed_unified_exact"]
    sed_n96 = data["sed_unified_n96"]
    sed_tp8 = data["sed_unified_tp1e8"]
    sed_tp10 = data["sed_unified_tp1e10"]
    sed_ur = data["sed_unified_ur"]
    sed_beta = data["sed_unified_beta_explicit"]

    positive_sed = bool(
        np.all(sed_base > 0.0)
        and np.all(sed_n96 > 0.0)
        and np.all(sed_tp8 > 0.0)
        and np.all(sed_tp10 > 0.0)
        and np.all(sed_ur > 0.0)
        and np.all(sed_beta > 0.0)
    )
    quad_conv = float(np.max(np.abs(sed_n96 - sed_base) / sed_base)) if positive_sed else 1.0
    tp8_to_9 = float(np.max(np.abs(sed_tp8 - sed_base) / sed_base)) if positive_sed else 1.0
    tp9_to_10 = float(np.max(np.abs(sed_tp10 - sed_base) / sed_base)) if positive_sed else 1.0
    beta_cancel = float(np.max(np.abs(sed_beta - sed_base) / sed_base)) if positive_sed else 1.0
    ur_diff = float(np.max(np.abs(sed_ur - sed_base) / sed_base)) if positive_sed else 1.0
    ok5 = (
        positive_sed
        and quad_conv < 1.0e-5
        and tp9_to_10 < 1.0e-3
        and 0.005 < tp8_to_9 < 0.03
        and beta_cancel < 1.0e-14
        and 1.0e-4 < ur_diff < 1.0e-3
    )
    record(
        "V05 hadronic pp quadrature, Tp_max, beta-Jacobian & UR kinematics",
        ok5,
        f"quad={quad_conv:.2e}, tp(1e9->1e10)={tp9_to_10:.2e} (1e8->1e9={100*tp8_to_9:.2f}%), "
        f"beta_cancel={beta_cancel:.2e}, exact_vs_UR={ur_diff:.2e}",
    )

    # ------------------------------------------------------------------
    # V06: Unified 5-microquasar SED shape reproduction vs 192 unclipped EPS pts
    # ------------------------------------------------------------------
    eps_models = _load_sed_model_eps()
    e_g = data["e_gamma_tev"]
    sed_rg01 = data["sed_unified_rg01"]
    sed_3e27 = data["sed_unified_3e27"]

    per_src_rms_exact: dict[str, float] = {}
    per_src_rms_rg01: dict[str, float] = {}
    per_src_rms_3e27: dict[str, float] = {}
    per_src_norm_exact: dict[str, float] = {}
    total_unclipped = 0
    for src, i_age in SOURCE_AGE_INDEX.items():
        e_ref, s_ref, clipped = eps_models[src]
        keep = ~clipped
        total_unclipped += int(np.sum(keep))
        e_k = e_ref[keep]
        s_k = s_ref[keep]
        s_mod = _log_interp(e_k, e_g, sed_base[i_age])
        s_mod_rg = _log_interp(e_k, e_g, sed_rg01[i_age])
        s_mod_30 = _log_interp(e_k, e_g, sed_3e27[i_age])
        if (
            np.any(~np.isfinite(s_mod))
            or np.any(~np.isfinite(s_mod_rg))
            or np.any(~np.isfinite(s_mod_30))
        ):
            per_src_rms_exact[src] = 9.9
            per_src_rms_rg01[src] = 9.9
            per_src_rms_3e27[src] = 9.9
            per_src_norm_exact[src] = 1.0
            continue
        log_norm = float(np.mean(np.log10(s_k / s_mod)))
        per_src_norm_exact[src] = 10.0**log_norm
        per_src_rms_exact[src] = float(
            np.sqrt(np.mean(np.log10((s_mod * (10.0**log_norm)) / s_k) ** 2))
        )

        log_norm_rg = float(np.mean(np.log10(s_k / s_mod_rg)))
        per_src_rms_rg01[src] = float(
            np.sqrt(np.mean(np.log10((s_mod_rg * (10.0**log_norm_rg)) / s_k) ** 2))
        )

        log_norm_30 = float(np.mean(np.log10(s_k / s_mod_30)))
        per_src_rms_3e27[src] = float(
            np.sqrt(np.mean(np.log10((s_mod_30 * (10.0**log_norm_30)) / s_k) ** 2))
        )

    worst_sed_rms = max(per_src_rms_exact.values())
    worst_sed_rms_rg = max(per_src_rms_rg01.values())
    worst_sed_rms_30 = max(per_src_rms_3e27.values())
    # Original plan threshold (< 0.040 dex exact Bohm) + verify both rounded branches
    ok6 = (
        total_unclipped == 192
        and worst_sed_rms < 0.040
        and worst_sed_rms_rg < 0.040
        and worst_sed_rms_30 < 0.040
    )
    detail6 = ", ".join(f"{s}={v:.3f}" for s, v in per_src_rms_exact.items())
    record(
        "V06 unified 5-source SED shape vs 192 unclipped EPS vertices",
        ok6,
        f"unclipped={total_unclipped}, exact_RMS[dex]({detail6}), "
        f"rg0.1pc_max={worst_sed_rms_rg:.4f}, D3e27_max={worst_sed_rms_30:.4f}",
    )

    # ------------------------------------------------------------------
    # V07: Observational benchmark (strict UL count, error-bar integrity & containment)
    # ------------------------------------------------------------------
    obs_all = _load_obs_eps()
    n_det = 0
    n_det_in_err = 0
    n_ul = 0
    n_ul_strict = 0
    ebar_valid = True
    det_log_residuals = []
    ul_exceeds: list[str] = []
    max_ul_ratio = 0.0
    for src, i_age in SOURCE_AGE_INDEX.items():
        norm_s = per_src_norm_exact[src]
        for pt in obs_all[src]:
            e_pt = float(pt["e_tev"])
            f_pt = float(pt["flux"])
            f_mod = float(_log_interp(np.array([e_pt]), e_g, sed_base[i_age])[0]) * norm_s
            if not np.isfinite(f_mod) or f_mod <= 0.0:
                max_ul_ratio = 99.0
                det_log_residuals.append(9.9)
                ebar_valid = False
                continue
            if pt["point_type"] == "detection":
                n_det += 1
                flo, fhi = pt["flux_lo"], pt["flux_hi"]
                if flo is None or fhi is None or not (0.0 < float(flo) <= f_pt <= float(fhi)):
                    ebar_valid = False
                elif float(flo) <= f_mod <= float(fhi):
                    n_det_in_err += 1
                det_log_residuals.append(abs(math.log10(f_mod / f_pt)))
            elif pt["point_type"] == "upper_limit":
                n_ul += 1
                if pt["flux_lo"] is not None or pt["flux_hi"] is not None:
                    ebar_valid = False
                ratio = f_mod / f_pt
                max_ul_ratio = max(max_ul_ratio, ratio)
                if ratio <= 1.0:
                    n_ul_strict += 1
                else:
                    ul_exceeds.append(f"{src}@{e_pt:.1f}TeV={ratio:.2f}x")
            else:
                ebar_valid = False

    med_det_res = float(np.median(det_log_residuals)) if det_log_residuals else 9.9
    # Paper's own EPS exceeds 2 ULs (Cyg X-1 @ 79.4 TeV = 1.27x, MAXI J1820 @ 331.9 TeV = 1.06x)
    ok7 = (
        ebar_valid
        and n_det == 37
        and n_ul == 12
        and n_ul_strict >= 10
        and max_ul_ratio < 1.30
        and med_det_res < 0.20
    )
    record(
        "V07 LHAASO/HAWC 37 detections & 12 upper limits (strict + error bars)",
        ok7,
        f"det={n_det} (in_1sig={n_det_in_err}/37, med|dlog10|={med_det_res:.3f} dex), "
        f"strict_UL={n_ul_strict}/{n_ul} (exceeds: {', '.join(ul_exceeds)})",
    )

    # ------------------------------------------------------------------
    # V08: Full-grid PeV extrapolation, nuclear enhancement & cutoff ordering
    # ------------------------------------------------------------------
    frac_1pev = data["frac_above_1pev"]
    sed_enh = data["sed_unified_enh"]
    sed_tp7 = data["sed_unified_tp1e7"]

    frac_bounds_ok = bool(
        frac_1pev.shape == sed_base.shape
        and np.all((frac_1pev >= 0.0) & (frac_1pev <= 1.0))
        and np.all(np.diff(frac_1pev, axis=1) >= -1.0e-12)
    )
    f100_v4641 = float(np.interp(100.0, e_g, frac_1pev[0]))
    f500_v4641 = float(np.interp(500.0, e_g, frac_1pev[0]))
    f1000_v4641 = float(frac_1pev[0, -1])

    enh_ratio = sed_enh / np.maximum(sed_base, 1e-300)
    enh_min = float(np.min(enh_ratio))
    enh_max = float(np.max(enh_ratio))

    # Physical ordering across ALL ages: 0 < sed(1e7) <= sed(1e8) <= sed(1e9) <= sed(1e10)
    cutoff_order_ok = bool(
        np.all(sed_tp7 > 0.0)
        and np.all(sed_tp7 <= sed_tp8 * (1.0 + 1e-12))
        and np.all(sed_tp8 <= sed_base * (1.0 + 1e-12))
        and np.all(sed_base <= sed_tp10 * (1.0 + 1e-12))
    )
    tp7_drop_1pev = float(1.0 - sed_tp7[0, -1] / max(sed_base[0, -1], 1e-300))
    ok8 = (
        frac_bounds_ok
        and cutoff_order_ok
        and 0.35 < f100_v4641 < 0.85
        and f500_v4641 > 0.90
        and f1000_v4641 > 0.99
        and 1.65 < enh_min < enh_max < 2.40
        and 0.10 < tp7_drop_1pev < 0.50
    )
    record(
        "V08 full-grid PeV extrapolation, nuclear enhancement & cutoff ordering",
        ok8,
        f"V4641 f(Tp>1PeV)@100/500/1000TeV={100*f100_v4641:.1f}%/"
        f"{100*f500_v4641:.1f}%/{100*f1000_v4641:.1f}%, "
        f"nuc_enh=[{enh_min:.2f},{enh_max:.2f}]x, Tpmax_1e7_drop={100*tp7_drop_1pev:.1f}%",
    )

    # ------------------------------------------------------------------
    # V09: Projection benchmarks, ALL 15 R39/R68 recomputed & 2D-3D-SED closure
    # ------------------------------------------------------------------
    b_pc = data["b_pc"]
    sb_u_num = data["sb_uniform_num"]
    sb_u_ana = data["sb_uniform_ana"]
    sb_i_num = data["sb_invr_num"]
    sb_i_ana = data["sb_invr_ana"]
    inside_b = b_pc < 59.999

    u_err = float(
        np.max(
            np.abs(sb_u_num[inside_b] - sb_u_ana[inside_b]) / np.maximum(sb_u_ana[inside_b], 1e-30)
        )
    )
    i_err = float(
        np.max(
            np.abs(sb_i_num[inside_b] - sb_i_ana[inside_b]) / np.maximum(sb_i_ana[inside_b], 1e-30)
        )
    )
    idx_r1 = int(np.argmin(np.abs(b_pc - 30.0)))
    limb_u_err = abs(
        float(sb_u_num[idx_r1] / max(sb_u_num[0], 1e-300)) - math.sqrt(3.0)
    ) / math.sqrt(3.0)
    limb_i_target = math.acosh(2.0) / math.log(2.0)
    limb_i_err = (
        abs(float(sb_i_num[idx_r1] / max(sb_i_num[0], 1e-300)) - limb_i_target) / limb_i_target
    )

    sb_prof = data["sb_profiles"]
    r39 = data["r39_pc"]
    r68 = data["r68_pc"]
    r39_c = data["r39_pc_coarse"]
    r68_c = data["r68_pc_coarse"]
    l3d = data["l3d_morph"]
    l2d = data["l2d_morph"]
    sed_morph = data["sed_at_morph_energies"]

    b_in_mask = b_pc <= R2_PC
    b_pc_in = b_pc[b_in_mask]
    r39_recomp_all = np.empty_like(r39)
    r68_recomp_all = np.empty_like(r68)
    grid_flux_rel_errs = []
    all_sb_positive = True
    for ia in range(sb_prof.shape[0]):
        for ie in range(sb_prof.shape[1]):
            prof_in = sb_prof[ia, ie, b_in_mask]
            if float(np.max(prof_in)) <= 0.0:
                all_sb_positive = False
                r39_recomp_all[ia, ie] = 0.0
                r68_recomp_all[ia, ie] = 0.0
                grid_flux_rel_errs.append(1.0)
                continue
            r39_recomp_all[ia, ie] = projected_containment_radius(b_pc_in, prof_in, fraction=0.39)
            r68_recomp_all[ia, ie] = projected_containment_radius(b_pc_in, prof_in, fraction=0.68)
            # Independent grid-integrated 2D luminosity vs l3d (in cm^2)
            l2d_grid = float(
                projected_enclosed_flux(b_pc_in * PC_TO_CM, prof_in, per_steradian=True)[-1]
            )
            grid_flux_rel_errs.append(
                abs(l2d_grid - float(l3d[ia, ie])) / max(float(l3d[ia, ie]), 1e-300)
            )

    r_order_ok = bool(
        all_sb_positive
        and np.all(r39_recomp_all > 0.0)
        and np.all(r39_recomp_all < r68_recomp_all)
        and np.all(r68_recomp_all < R2_PC)
    )
    r39_recomp_err = (
        float(np.max(np.abs(r39_recomp_all - r39) / np.maximum(r39_recomp_all, 1e-30)))
        if r_order_ok
        else 1.0
    )
    r68_recomp_err = (
        float(np.max(np.abs(r68_recomp_all - r68) / np.maximum(r68_recomp_all, 1e-30)))
        if r_order_ok
        else 1.0
    )
    r39_conv = (
        float(np.max(np.abs(r39 - r39_c) / np.maximum(r39, 1e-30)))
        if (r_order_ok and np.all(r39_c > 0.0))
        else 1.0
    )
    r68_conv = (
        float(np.max(np.abs(r68 - r68_c) / np.maximum(r68, 1e-30)))
        if (r_order_ok and np.all(r68_c > 0.0))
        else 1.0
    )
    # Independent 2D-to-3D AND 3D-to-regional-SED closure across ALL 15 (age, energy) pairs
    l_pos = bool(np.all(l3d > 0.0) and np.all(l2d > 0.0) and np.all(sed_morph > 0.0))
    closure_quad = float(np.max(np.abs(l2d - l3d) / l3d)) if l_pos else 1.0
    closure_grid = max(grid_flux_rel_errs) if l_pos else 1.0
    closure_sed = float(np.max(np.abs(l3d - sed_morph) / sed_morph)) if l_pos else 1.0

    ok9 = (
        u_err < 1.0e-8
        and i_err < 1.0e-6
        and limb_u_err < 1.0e-8
        and limb_i_err < 1.0e-6
        and r_order_ok
        and r39_recomp_err < 1.0e-12
        and r68_recomp_err < 1.0e-12
        and r39_conv < 5.0e-3
        and r68_conv < 5.0e-3
        and closure_quad < 1.0e-6
        and closure_grid < 5.0e-3
        and closure_sed < 1.0e-10
    )
    record(
        "V09 projection benchmarks, all-15 R39/R68 & 2D-3D-SED closure",
        ok9,
        f"unif={u_err:.2e}, invr={i_err:.2e}, 2D-3D={closure_quad:.2e} "
        f"(grid={100*closure_grid:.3f}%), 3D-SED={closure_sed:.2e}, "
        f"R39/R68_conv={100*r39_conv:.3f}%/{100*r68_conv:.3f}%",
    )

    # ------------------------------------------------------------------
    # V10: Morphology boundary, monotonic filling, LHAASO angles & output hygiene
    # ------------------------------------------------------------------
    morph_e = data["morph_energies_tev"]
    expected_morph_e = np.array([1.0, 10.0, 50.0, 100.0, 1000.0], dtype=np.float64)
    axes_valid = bool(
        morph_e.shape == expected_morph_e.shape
        and np.allclose(morph_e, expected_morph_e, rtol=1.0e-12, atol=0.0)
        and np.all(e_cr > 0.0)
        and np.all(np.diff(e_cr) > 0.0)
        and np.all(e_g > 0.0)
        and np.all(np.diff(e_g) > 0.0)
        and np.all(b_pc >= 0.0)
        and np.all(np.diff(b_pc) > 0.0)
        and sb_prof.shape == (ages_yr.size, morph_e.size, b_pc.size)
    )
    outside_b = b_pc > R2_PC
    ext_zero = bool(np.all(sb_prof[:, :, outside_b] == 0.0))
    nonneg_sb = bool(np.all(sb_prof >= 0.0) and np.all(np.isfinite(sb_prof)))
    # Higher energy CRs diffuse further into [R1, R2], so R39 grows monotonically with E_gamma
    monotonic_fill = bool(np.all(np.diff(r39_recomp_all, axis=1) >= 0.0))

    r39_50 = float(r39_recomp_all[2, 2])
    th_maxi_ref = math.degrees(r39_50 / 2960.0)
    th_cygx1_ref = math.degrees(r39_50 / 2200.0)
    th_maxi_stored = float(data["theta39_maxij1820_deg"])
    th_cygx1_stored = float(data["theta39_cygx1_deg"])
    angle_match = (
        abs(th_maxi_stored - th_maxi_ref) < 1.0e-12
        and abs(th_cygx1_stored - th_cygx1_ref) < 1.0e-12
    )
    tension_present = (th_maxi_ref > 0.50) and (th_cygx1_ref > 0.70)

    bad_arrays = [k for k in data.files if not np.all(np.isfinite(data[k]))]
    max_mib = max(p.stat().st_size for p in out_dir.iterdir() if p.is_file()) / (1024.0 * 1024.0)
    ok10 = (
        axes_valid
        and ext_zero
        and nonneg_sb
        and all_sb_positive
        and monotonic_fill
        and angle_match
        and tension_present
        and strict_ok
        and not bad_arrays
        and max_mib < 2.0
    )
    record(
        "V10 halo bounds, monotonic filling, LHAASO angles & hygiene",
        ok10,
        f"ext_zero={ext_zero}, mono_R39={monotonic_fill}, angle_match={angle_match}, "
        f"R39={r39_50:.2f}pc -> MAXI={th_maxi_ref:.2f}deg, CygX1={th_cygx1_ref:.2f}deg, "
        f"max_file={max_mib:.3f} MiB",
    )

    elapsed = time.perf_counter() - t0
    passed = sum(1 for ch in checks if ch["ok"])
    report = {
        "passed": passed,
        "total": len(checks),
        "elapsed_s": round(elapsed, 2),
        "checks": checks,
    }
    (out_dir / "verification.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"\nVerification: {passed}/{len(checks)} passed in {elapsed:.2f} s")
    if passed != len(checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
