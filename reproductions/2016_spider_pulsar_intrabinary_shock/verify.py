"""Hardened independent 10-check verification suite for Romani & Sanchez (2016) + Roberts (2014)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from astropy import constants as const
from astropy import units as u

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from astrolab.intrabinary_shock import (  # noqa: E402
    C_CGS,
    crw96_asymptotic_angle,
    ibs_surface_mesh,
    ibs_xray_light_curve,
)
from astrolab.irradiated_companion import (  # noqa: E402
    G_CGS,
    M_SUN_G,
    YR_S,
    eggleton_roche_radius,
    ibs_heating_temperature_map,
    roche_lobe_surface_mesh,
    synthesize_companion_light_curves,
)

HERE = Path(__file__).resolve().parent
REF_DIR = HERE / "reference"
MAIN_SCRIPT = HERE / "main.py"

EXPECTED_SCALES: dict[str, dict[str, int]] = {
    "test": {
        "n_theta_ibs": 28,
        "n_phi_ibs": 36,
        "n_phase": 96,
        "n_inc": 37,
        "n_theta_comp": 18,
        "n_phi_comp": 30,
        "n_vrel_scan": 9,
    },
    "default": {
        "n_theta_ibs": 44,
        "n_phi_ibs": 60,
        "n_phase": 160,
        "n_inc": 61,
        "n_theta_comp": 26,
        "n_phi_comp": 44,
        "n_vrel_scan": 13,
    },
    "paper": {
        "n_theta_ibs": 64,
        "n_phi_ibs": 84,
        "n_phase": 240,
        "n_inc": 91,
        "n_theta_comp": 32,
        "n_phi_comp": 56,
        "n_vrel_scan": 17,
    },
}

J2215_PB_S = 4.14015 * 3600.0
J2215_X_LT_S = 0.468141433
J2215_EDOT = 7.4e34
J2215_Q_RS16 = 5.94
J2215_MC = 0.23

M_E_G = float(const.m_e.to_value(u.g))
E_ESU = float(const.e.esu.value)
H_CGS = float(const.h.to_value(u.erg * u.s))
SIGMA_T_CM2 = float(const.sigma_T.to_value(u.cm**2))
KEV_TO_ERG = float((1.0 * u.keV).to_value(u.erg))


def _is_strict_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if not isinstance(val, (int, float, np.integer, np.floating)):
        return False
    return math.isfinite(float(val))


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, bool)


def _fmt(val: Any, spec: str = ".3f") -> str:
    return format(float(val), spec) if _is_strict_number(val) else repr(val)


def _safe_abs_diff(a: Any, b: Any) -> float:
    if not (_is_strict_number(a) and _is_strict_number(b)):
        return float("inf")
    return abs(float(a) - float(b))


def _safe_rel_diff(a: Any, b: Any) -> float:
    if not (_is_strict_number(a) and _is_strict_number(b)):
        return float("inf")
    fb = float(b)
    if fb == 0.0:
        return float("inf") if float(a) != 0.0 else 0.0
    return abs(float(a) - fb) / abs(fb)


def _check_json_finiteness_and_strings(obj: Any, prefix: str = "") -> list[str]:
    """Reject non-finite floats, booleans (no boolean fields exist in summary.json),
    and stringified numbers or NaN/Inf anywhere in the JSON tree.
    """
    bad: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_check_json_finiteness_and_strings(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_check_json_finiteness_and_strings(v, f"{prefix}[{i}]"))
    elif isinstance(obj, bool):
        bad.append(f"unexpected_bool:{prefix}")
    elif isinstance(obj, float) and not math.isfinite(obj):
        bad.append(f"nonfinite:{prefix}")
    elif isinstance(obj, str):
        s = obj.strip()
        if s.lower().lstrip("+-") in ("nan", "inf", "infinity"):
            bad.append(f"str_nonfinite:{prefix}")
        else:
            try:
                float(s)
                bad.append(f"numeric_str:{prefix}")
            except ValueError:
                pass
    return bad


def _expected_npz_contract(cfg: dict[str, int]) -> dict[str, tuple[tuple[int, ...], str]]:
    n_ph = int(cfg["n_phase"])
    n_inc = int(cfg["n_inc"])
    n_tc = int(cfg["n_theta_comp"])
    n_pc = int(cfg["n_phi_comp"])
    n_vr = int(cfg["n_vrel_scan"])
    return {
        "crw_beta_grid": ((7,), "float"),
        "crw_x_exact": ((7, 140), "float"),
        "crw_y_exact": ((7, 140), "float"),
        "crw_x_approx": ((7, 140), "float"),
        "crw_y_approx": ((7, 140), "float"),
        "spiral_vrel_values": ((4,), "float"),
        "spiral_x": ((4, 160), "float"),
        "spiral_y": ((4, 160), "float"),
        "mhd_sigma_grid": ((121,), "float"),
        "mhd_chi_grid": ((121,), "float"),
        "mhd_delta1_deg": ((100,), "float"),
        "mhd_delta2_exact_s1_deg": ((100,), "float"),
        "mhd_delta2_small_s1_deg": ((100,), "float"),
        "mhd_gamma2_s0": ((100,), "float"),
        "mhd_gamma2_s1": ((100,), "float"),
        "mhd_gamma2_s10": ((100,), "float"),
        "cool_energy_kev": ((100,), "float"),
        "cool_gamma_e_rs16": ((100,), "float"),
        "cool_tau_rs16_s": ((100,), "float"),
        "cool_gamma_e_exact": ((100,), "float"),
        "cool_tau_exact_iso_s": ((100,), "float"),
        "cool_tau_exact_perp_s": ((100,), "float"),
        "fig2_betas": ((5,), "float"),
        "fig2_phases": ((n_ph,), "float"),
        "fig2_inc_deg": ((n_inc,), "float"),
        "fig2_cut_degs": ((3,), "float"),
        "fig2_skymaps": ((5, n_inc, n_ph), "float"),
        "fig2_cuts_lc": ((5, 3, n_ph), "float"),
        "fig2_cuts_lc_i90_no_eclipse": ((5, n_ph), "float"),
        "fig2_doppler_cuts_b01_b10": ((2, n_ph), "float"),
        "j1959_obs_phase": ((15,), "float"),
        "j1959_obs_rate": ((15,), "float"),
        "j1959_obs_err": ((15,), "float"),
        "j1959_mod_nominal": ((n_ph,), "float"),
        "j1959_mod_best": ((n_ph,), "float"),
        "j1959_tpl_nominal": ((n_ph,), "float"),
        "j1959_tpl_best": ((n_ph,), "float"),
        "j2129_obs_phase": ((79,), "float"),
        "j2129_obs_rate": ((79,), "float"),
        "j2129_obs_err": ((79,), "float"),
        "j2129_mod_nominal": ((n_ph,), "float"),
        "j2129_mod_best": ((n_ph,), "float"),
        "j2129_tpl_nominal": ((n_ph,), "float"),
        "j2129_tpl_best": ((n_ph,), "float"),
        "j2215_obs_phase": ((17,), "float"),
        "j2215_obs_rate": ((17,), "float"),
        "j2215_obs_err": ((17,), "float"),
        "j2215_mod_nominal": ((n_ph,), "float"),
        "j2215_mod_best": ((n_ph,), "float"),
        "j2215_tpl_nominal": ((n_ph,), "float"),
        "j2215_tpl_best": ((n_ph,), "float"),
        "j2215_kin_mod_nominal": ((n_ph,), "float"),
        "j2215_kin_mod_best": ((n_ph,), "float"),
        "j2215_kin_tpl_nominal": ((n_ph,), "float"),
        "j2215_kin_tpl_best": ((n_ph,), "float"),
        "j2215_ibs_shape_norm": ((n_ph,), "float"),
        "comp_pos_x": ((n_tc, n_pc), "float"),
        "comp_pos_y": ((n_tc, n_pc), "float"),
        "comp_pos_z": ((n_tc, n_pc), "float"),
        "comp_t_dir_k": ((n_tc, n_pc), "float"),
        "comp_t_ibs_k": ((n_tc, n_pc), "float"),
        "comp_lc_dir_B": ((n_ph,), "float"),
        "comp_lc_dir_V": ((n_ph,), "float"),
        "comp_lc_dir_R": ((n_ph,), "float"),
        "comp_lc_ibs_B": ((n_ph,), "float"),
        "comp_lc_ibs_V": ((n_ph,), "float"),
        "comp_lc_ibs_R": ((n_ph,), "float"),
        "comp_lc_ibs_rs16_B": ((n_ph,), "float"),
        "comp_lc_ibs_rs16_V": ((n_ph,), "float"),
        "comp_lc_ibs_rs16_R": ((n_ph,), "float"),
        "comp_lc_ibs_sin4_B": ((n_ph,), "float"),
        "comp_lc_ibs_sin4_V": ((n_ph,), "float"),
        "comp_lc_ibs_sin4_R": ((n_ph,), "float"),
        "comp_lc_ibs_rs16_sin4_B": ((n_ph,), "float"),
        "comp_lc_ibs_rs16_sin4_V": ((n_ph,), "float"),
        "comp_lc_ibs_rs16_sin4_R": ((n_ph,), "float"),
        "comp_lc_ibs_kin_B": ((n_ph,), "float"),
        "comp_lc_ibs_kin_V": ((n_ph,), "float"),
        "comp_lc_ibs_kin_R": ((n_ph,), "float"),
        "vrel_scan": ((n_vr,), "float"),
        "vrel_scan_dphi_B": ((n_vr,), "float"),
        "vrel_scan_dphi_V": ((n_vr,), "float"),
        "vrel_scan_dphi_R": ((n_vr,), "float"),
        "vrel_scan_dphi_V_rs16": ((n_vr,), "float"),
        "vrel_scan_l_penalty": ((n_vr,), "float"),
        "vrel_scan_l_penalty_rs16": ((n_vr,), "float"),
        "channeling_r0_over_rc": ((81,), "float"),
        "channeling_bc_g": ((81,), "float"),
    }


def _load_obs_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ph, rt, er = [], [], []
    with path.open("r", newline="") as f:
        for row in csv.DictReader(f):
            ph.append(float(row["phase"]))
            if "rate_cnts_ks" in row:
                rt.append(float(row["rate_cnts_ks"]))
                er.append(float(row["err_lo"]))
            else:
                rt.append(float(row["rate"]))
                er.append(float(row["err"]))
    return np.asarray(ph, dtype=float), np.asarray(rt, dtype=float), np.asarray(er, dtype=float)


def _solve_weighted_nnls_2param(
    t_obs: np.ndarray, y_obs: np.ndarray, er_obs: np.ndarray
) -> tuple[float, float, float]:
    """Independent exact 2-parameter weighted NNLS solver via KKT active-set enumeration."""
    w2 = 1.0 / (er_obs * er_obs)
    s00 = float(np.sum(w2))
    s01 = float(np.sum(w2 * t_obs))
    s11 = float(np.sum(w2 * t_obs * t_obs))
    b0 = float(np.sum(w2 * y_obs))
    b1 = float(np.sum(w2 * t_obs * y_obs))

    cands: list[tuple[float, float]] = [(0.0, 0.0)]
    if s00 > 0.0:
        cands.append((max(0.0, b0 / s00), 0.0))
    if s11 > 0.0:
        cands.append((0.0, max(0.0, b1 / s11)))
    det = s00 * s11 - s01 * s01
    if abs(det) > 1.0e-30:
        c0_u = (s11 * b0 - s01 * b1) / det
        c1_u = (s00 * b1 - s01 * b0) / det
        if c0_u >= 0.0 and c1_u >= 0.0:
            cands.append((c0_u, c1_u))

    best_c0, best_c1, best_chi2 = 0.0, 0.0, float("inf")
    for c0, c1 in cands:
        chi2 = float(np.sum(((y_obs - (c0 + c1 * t_obs)) / er_obs) ** 2))
        if chi2 < best_chi2:
            best_c0, best_c1, best_chi2 = c0, c1, chi2
    return best_c0, best_c1, best_chi2


def _independent_phase_shift(phases: np.ndarray, mags: np.ndarray) -> float:
    """Independent 3-point parabolic vertex optical-maximum phase shift relative to phi=0.5."""
    ph = phases % 1.0
    order = np.argsort(ph)
    ph, mag = ph[order], mags[order]
    n = ph.size
    idx = int(np.argmin(mag))
    im = (idx - 1) % n
    ip = (idx + 1) % n
    x0 = float(ph[idx])
    hm = float(ph[im]) - (1.0 if im > idx else 0.0) - x0
    hp = float(ph[ip]) + (1.0 if ip < idx else 0.0) - x0
    ym, y0, yp = float(mag[im]), float(mag[idx]), float(mag[ip])
    # Exact Lagrange quadratic derivatives at x=0: y(h) = y0 + b*h + a*h^2
    denom = hm * hp * (hp - hm)
    a = (hm * (yp - y0) - hp * (ym - y0)) / denom
    b = ((hp * hp) * (ym - y0) - (hm * hm) * (yp - y0)) / denom
    dx = float(np.clip(-b / (2.0 * a), hm, hp)) if a > 0.0 else 0.0
    phi_max = x0 + dx
    return float(((phi_max - 0.5 + 0.5) % 1.0) - 0.5)


def _find_two_peaks_independent(phases: np.ndarray, flux: np.ndarray) -> tuple[float, float, float]:
    n = flux.size
    cand = [k for k in range(n) if flux[k] >= flux[(k - 1) % n] and flux[k] > flux[(k + 1) % n]]
    cand.sort(key=lambda k: float(flux[k]), reverse=True)
    if not cand:
        return float("nan"), float("nan"), float("nan")
    i1 = cand[0]
    p1, f1 = float(phases[i1] % 1.0), float(flux[i1])
    for idx in cand[1:]:
        p2 = float(phases[idx] % 1.0)
        if abs(((p2 - p1 + 0.5) % 1.0) - 0.5) >= 0.12:
            return p1, p2, float(flux[idx]) / f1
    return p1, p1, 0.0


def _preflight_validate(
    out_dir: Path,
) -> tuple[dict[str, Any] | None, Any | None, list[str], dict[str, Any]]:
    errors: list[str] = []
    meta: dict[str, Any] = {"scale": None, "n_got": 0, "n_exp": 0, "npz_mb": float("inf")}
    sum_path = out_dir / "summary.json"
    npz_path = out_dir / "results.npz"
    if not sum_path.exists() or not npz_path.exists():
        errors.append("missing_output_files")
        return None, None, errors, meta
    try:
        summary = json.loads(sum_path.read_text())
    except Exception as exc:  # noqa: BLE001
        errors.append(f"json_parse:{exc}")
        return None, None, errors, meta
    if not isinstance(summary, dict):
        errors.append("summary_not_dict")
        return None, None, errors, meta
    scale_name = summary.get("scale")
    meta["scale"] = scale_name
    if not (
        isinstance(scale_name, str)
        and scale_name in EXPECTED_SCALES
        and summary.get("config") == EXPECTED_SCALES[scale_name]
    ):
        errors.append(f"invalid_scale_or_config:{scale_name}")
    if not _is_strict_number(summary.get("runtime_s")) or float(summary["runtime_s"]) <= 0.0:
        errors.append("invalid_runtime_s")
    bad_json = _check_json_finiteness_and_strings(summary)
    if bad_json:
        errors.extend(bad_json[:8])
    try:
        npz = np.load(npz_path, allow_pickle=False)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"npz_load:{exc}")
        return summary, None, errors, meta
    meta["npz_mb"] = npz_path.stat().st_size / (1024.0 * 1024.0)
    if meta["npz_mb"] >= 2.0:
        errors.append(f"npz_too_large:{meta['npz_mb']:.2f}MiB")
    if isinstance(scale_name, str) and scale_name in EXPECTED_SCALES:
        contract = _expected_npz_contract(EXPECTED_SCALES[scale_name])
        got_keys = set(npz.files)
        exp_keys = set(contract.keys())
        meta["n_got"] = len(got_keys)
        meta["n_exp"] = len(exp_keys)
        if got_keys != exp_keys:
            missing = sorted(exp_keys - got_keys)
            extra = sorted(got_keys - exp_keys)
            errors.append(f"keys_mismatch:missing={missing[:4]},extra={extra[:4]}")
        for k, (exp_shape, exp_kind) in contract.items():
            if k not in npz.files:
                continue
            try:
                arr = npz[k]
            except Exception as exc:  # noqa: BLE001
                errors.append(f"read:{k}:{exc}")
                continue
            if arr.shape != exp_shape or arr.size == 0:
                errors.append(f"shape:{k}:{arr.shape}!={exp_shape}")
            if exp_kind == "float":
                if not np.issubdtype(arr.dtype, np.floating) or arr.dtype.itemsize < 4:
                    errors.append(f"dtype:{k}:{arr.dtype}")
                elif not np.all(np.isfinite(arr)):
                    errors.append(f"nonfinite:{k}")
    return summary, npz, errors, meta


def run_checks(out_dir: Path, *, skip_cold_test: bool = False) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    def add(cid: str, name: str, ok: bool, detail: str) -> None:
        checks.append({"id": cid, "name": name, "ok": bool(ok), "detail": detail})

    summary, npz, pre_errors, pre_meta = _preflight_validate(out_dir)
    if summary is None or npz is None or pre_errors:
        msg = f"preflight failed: {pre_errors[:6]}"
        for cid, cname in (
            ("V01", "Direct NPZ CRW96 implicit residual, duality & clockwise spiral"),
            ("V02", "Direct KL11 MHD jump, wind sphere mean & exact CGS vs. RS16 cooling"),
            ("V03", "5-panel beta flip, skymap-cut consistency & true eclipse depth"),
            ("V04", "Independent raw-CSV exact match & KKT NNLS solver (all 8 fits)"),
            ("V05", "External Romani & Sanchez Fig. 6 J2215 IBS shape benchmark"),
            ("V06", "Roche equipotential, 9000 K T_day, heating sign & all power ratios"),
            ("V07", "Independent BVR phase shifts, kinematic/RS16 branches & v_Rel scan"),
            ("V08", "Direct CGS evaporation budgets, timing closure, (1+q) audit & B_C"),
            ("V09", "Independent Roberts (2014) shock-flux scaling & RB/BW interception"),
            ("V10", "Strict JSON/NPZ shape/dtype contract & full cold test suite"),
        ):
            add(cid, cname, False, msg)
        return checks

    try:
        # V01: Direct NPZ CRW96 implicit residual (NaN-safe!), duality, & clockwise sweep spiral
        crw = summary["crw96_geometry"]
        exp_betas = np.array([0.05, 0.1, 0.3, 0.5, 1.0, 3.0, 10.0], dtype=float)
        betas_npz = npz["crw_beta_grid"]
        xe_all = npz["crw_x_exact"]
        ye_all = npz["crw_y_exact"]
        xa_all = npz["crw_x_approx"]
        ya_all = npz["crw_y_approx"]
        max_imp_resid = 0.0
        max_r0_diff = 0.0
        max_inner_err = 0.0
        max_inner_diff = 0.0
        crw_types_ok = bool(np.allclose(betas_npz, exp_betas, atol=1e-13))
        for idx_b, b_val in enumerate(exp_betas):
            entry = crw[f"beta_{b_val:g}"]
            if not (
                _is_strict_number(entry.get("beta"))
                and _safe_abs_diff(entry["beta"], float(b_val)) < 1e-13
                and _is_strict_number(entry.get("r0_over_d"))
                and _is_strict_number(entry.get("theta_inf_deg"))
                and _is_strict_number(entry.get("approx_max_rel_err_inner"))
                and _is_strict_number(entry.get("approx_max_rel_err_full"))
            ):
                crw_types_ok = False
                continue
            r0_dir = 1.0 / (1.0 + math.sqrt(float(b_val)))
            xe, ye = xe_all[idx_b], ye_all[idx_b]
            xa, ya = xa_all[idx_b], ya_all[idx_b]
            r0_npz = float(math.hypot(float(xe[0]), float(ye[0])))
            max_r0_diff = max(
                max_r0_diff,
                _safe_abs_diff(entry["r0_over_d"], r0_dir),
                abs(r0_npz - r0_dir),
            )
            if abs(float(ye[0])) > 1.5e-4 or np.any(ye[1:] <= 0.0):
                max_imp_resid = float("inf")
            r_p = np.hypot(xe, ye)
            r_a = np.hypot(xa, ya)
            if float(b_val) == 1.0:
                resid = float(np.max(np.abs(xe - 0.5)))
            else:
                th = np.arctan2(ye[1:], xe[1:])
                th1 = np.arctan2(ye[1:], 1.0 - xe[1:])
                if np.any(np.abs(np.tan(th)) < 1e-12) or np.any(np.abs(np.tan(th1)) < 1e-12):
                    resid = float("inf")
                else:
                    lhs = th / np.tan(th)
                    rhs = 1.0 + float(b_val) * (th1 / np.tan(th1) - 1.0)
                    if not (np.all(np.isfinite(lhs)) and np.all(np.isfinite(rhs))):
                        resid = float("inf")
                    else:
                        resid = float(np.max(np.abs(lhs - rhs)))
            max_imp_resid = max(max_imp_resid, resid)
            inner = r_p <= 2.0
            rel_inner_npz = float(np.max(np.abs(r_a[inner] - r_p[inner]) / r_p[inner]))
            # Also check BOTH Cartesian coordinates (xa, ya) against (xe, ye) to reject reflections!
            coord_diff_inner = float(
                np.max(np.hypot(xa[inner] - xe[inner], ya[inner] - ye[inner]) / r_p[inner])
            )
            if coord_diff_inner > 0.025:
                max_inner_err = float("inf")
            max_inner_err = max(max_inner_err, rel_inner_npz)
            max_inner_diff = max(
                max_inner_diff, _safe_abs_diff(entry["approx_max_rel_err_inner"], rel_inner_npz)
            )
        # Verify right-handed CCW Coriolis sweep bends trailing wing clockwise toward -y
        sp_y = npz["spiral_y"]
        sp_x = npz["spiral_x"]
        spiral_ok = bool(
            np.allclose(npz["spiral_vrel_values"], [0.28, 1.0, 3.0, 1.0e6], rtol=1e-12)
            and float(sp_y[0, 0]) < -0.5
            and float(sp_y[0, -1]) > 0.5
            and float(sp_x[0, 0]) < 0.0
            and float(sp_x[0, -1]) > 1.2
        )
        duality_err = abs(crw96_asymptotic_angle(0.1) + crw96_asymptotic_angle(10.0) - math.pi)
        v01_ok = (
            crw_types_ok
            and spiral_ok
            and max_imp_resid < 1e-9
            and max_r0_diff < 1e-7
            and duality_err < 1e-13
            and max_inner_err < 0.015
            and max_inner_diff < 1e-12
        )
        add(
            "V01",
            "Direct NPZ CRW96 implicit residual, duality & clockwise spiral",
            v01_ok,
            (
                f"imp_resid={max_imp_resid:.1e}, r0_diff={max_r0_diff:.1e}, "
                f"spiral_cw={spiral_ok}, max_inner_approx={max_inner_err:.4f}"
            ),
        )

        # V02: Direct KL11 MHD jump (all sigma=0,1,10 arrays!), wind mean & exact CGS cooling
        mc = summary["mhd_and_cooling"]
        sig_g = npz["mhd_sigma_grid"]
        chi_g_dir = (1.0 + 2.0 * sig_g + np.sqrt(1.0 + 16.0 * sig_g + 16.0 * sig_g * sig_g)) / (
            6.0 * (1.0 + sig_g)
        )
        chi0_dir = 1.0 / 3.0
        chi1_dir = (1.0 + 2.0 + math.sqrt(33.0)) / 12.0
        chi10_dir = (1.0 + 20.0 + math.sqrt(1.0 + 160.0 + 1600.0)) / (6.0 * 11.0)
        g2_30_dir = (1.0 / math.sqrt(1.0 - chi1_dir**2)) / math.sin(math.radians(30.0))
        d2_60_ex = math.degrees(math.atan(chi1_dir * math.tan(math.radians(60.0))))
        d2_60_sm = math.degrees(math.atan(chi1_dir * math.radians(60.0)))
        d1_rad = np.deg2rad(npz["mhd_delta1_deg"])
        mhd_npz_ok = bool(
            np.allclose(npz["mhd_chi_grid"], chi_g_dir, rtol=1e-12)
            and np.allclose(
                npz["mhd_delta2_exact_s1_deg"],
                np.rad2deg(np.arctan(chi1_dir * np.tan(d1_rad))),
                atol=1e-11,
            )
            and np.allclose(
                npz["mhd_delta2_small_s1_deg"],
                np.rad2deg(np.arctan(chi1_dir * d1_rad)),
                atol=1e-11,
            )
            and np.allclose(
                npz["mhd_gamma2_s0"],
                (1.0 / math.sqrt(1.0 - chi0_dir**2)) / np.sin(d1_rad),
                rtol=1e-12,
            )
            and np.allclose(
                npz["mhd_gamma2_s1"],
                (1.0 / math.sqrt(1.0 - chi1_dir**2)) / np.sin(d1_rad),
                rtol=1e-12,
            )
            and np.allclose(
                npz["mhd_gamma2_s10"],
                (1.0 / math.sqrt(1.0 - chi10_dir**2)) / np.sin(d1_rad),
                rtol=1e-12,
            )
        )
        b_ibs_dir = 4.0 * 1.0e8 * ((2.0 * math.pi / (C_CGS * 3.0e-3)) ** 2) * (1.0e6**3) / 1.0e11
        gam_ex_dir = math.sqrt(
            4.0 * math.pi * M_E_G * C_CGS * KEV_TO_ERG / (3.0 * H_CGS * E_ESU * b_ibs_dir)
        )
        u_b_dir = (b_ibs_dir**2) / (8.0 * math.pi)
        p_iso_dir = (4.0 / 3.0) * SIGMA_T_CM2 * C_CGS * (gam_ex_dir**2) * u_b_dir
        t_iso_dir = (gam_ex_dir * M_E_G * C_CGS**2) / p_iso_dir
        t_perp_dir = (2.0 / 3.0) * t_iso_dir
        t_rs16_dir = 30.0 * (b_ibs_dir ** (-1.5))
        t_flow_c_dir = 1.0e11 / C_CGS
        t_flow_c3_dir = 3.0 * t_flow_c_dir
        e_grid = npz["cool_energy_kev"]
        cool_npz_ok = bool(
            np.allclose(npz["cool_tau_exact_iso_s"], t_iso_dir / np.sqrt(e_grid), rtol=1e-12)
            and np.allclose(npz["cool_tau_exact_perp_s"], t_perp_dir / np.sqrt(e_grid), rtol=1e-12)
            and np.allclose(npz["cool_tau_rs16_s"], t_rs16_dir / np.sqrt(e_grid), rtol=1e-12)
            and np.allclose(npz["cool_gamma_e_exact"], gam_ex_dir * np.sqrt(e_grid), rtol=1e-12)
            and np.allclose(
                npz["cool_gamma_e_rs16"], 5.0e4 * np.sqrt(e_grid / b_ibs_dir), rtol=1e-12
            )
        )
        v02_ok = (
            mhd_npz_ok
            and cool_npz_ok
            and _safe_abs_diff(mc["chi_sigma_0"], chi0_dir) < 1e-13
            and _safe_abs_diff(mc["chi_sigma_1"], chi1_dir) < 1e-13
            and _safe_abs_diff(mc["chi_sigma_10"], chi10_dir) < 1e-13
            and _safe_abs_diff(mc["gamma2_30deg_sigma_1"], g2_30_dir) < 1e-12
            and _safe_abs_diff(mc["delta2_60deg_exact_deg"], d2_60_ex) < 1e-12
            and _safe_abs_diff(mc["delta2_60deg_rs16_small_angle_deg"], d2_60_sm) < 1e-12
            and (d2_60_ex - d2_60_sm) > 10.0
            and _safe_abs_diff(mc["wind_sphere_mean_n2_exact"], 1.0) < 1e-5
            and _safe_abs_diff(mc["wind_sphere_mean_n2_rs16_l155"], 2.0) < 1e-5
            and _safe_rel_diff(mc["b_ibs_fiducial_g"], b_ibs_dir) < 1e-13
            and _safe_rel_diff(mc["gamma_e_1kev_exact_iso"], gam_ex_dir) < 1e-12
            and _safe_rel_diff(mc["tau_cool_1kev_exact_iso_s"], t_iso_dir) < 1e-12
            and _safe_rel_diff(mc["tau_cool_1kev_exact_perp_s"], t_perp_dir) < 1e-12
            and _safe_rel_diff(mc["tau_cool_1kev_rs16_printed_s"], t_rs16_dir) < 1e-12
            and _safe_rel_diff(mc["tau_ratio_exact_iso_to_rs16"], t_iso_dir / t_rs16_dir) < 1e-12
            and _safe_rel_diff(mc["t_flow_c_fiducial_s"], t_flow_c_dir) < 1e-13
            and _safe_rel_diff(mc["t_flow_c3_fiducial_s"], t_flow_c3_dir) < 1e-13
            and t_iso_dir > t_flow_c3_dir > t_flow_c_dir
            and t_rs16_dir < t_flow_c_dir
        )
        add(
            "V02",
            "Direct KL11 MHD jump, wind sphere mean & exact CGS vs. RS16 cooling",
            v02_ok,
            (
                f"mhd_all={mhd_npz_ok}, B_IBS={_fmt(b_ibs_dir, '.2f')} G, "
                f"t_exact_iso={_fmt(t_iso_dir, '.2f')} s "
                f"(> a/(c/3)={_fmt(t_flow_c3_dir, '.1f')} s) "
                f"vs RS16={_fmt(t_rs16_dir, '.3f')} s"
            ),
        )

        # V03: 5-panel beta<1 -> beta>1 phase flip, skymap-cut consistency & true eclipse depth
        bt = summary["beta_transition_vrel3"]
        ph_grid = npz["fig2_phases"]
        inc_deg = npz["fig2_inc_deg"]
        cuts = npz["fig2_cuts_lc"]
        cuts_noecl = npz["fig2_cuts_lc_i90_no_eclipse"]
        smaps = npz["fig2_skymaps"]
        dopp = npz["fig2_doppler_cuts_b01_b10"]
        n_ph = cuts.shape[2]
        exp_f2_betas = (0.1, 0.3, 1.0, 3.0, 10.0)
        cuts_match_smaps = (
            bool(np.allclose(npz["fig2_betas"], exp_f2_betas, atol=1e-13))
            and bool(np.allclose(npz["fig2_cut_degs"], [90.0, 70.0, 50.0], atol=1e-13))
            and bool(np.all(cuts >= 0.0))
            and bool(np.all(cuts_noecl >= cuts[:, 0, :] - 1e-12))
            and bool(np.all(smaps >= 0.0))
            and bool(np.allclose(np.max(smaps, axis=(1, 2)), 1.0, atol=1e-12))
            and bool(np.all(np.std(smaps, axis=(1, 2)) > 0.08))
            and bool(np.allclose(np.max(cuts[:, 0, :], axis=1), 1.0, atol=1e-12))
            and bool(np.allclose(np.max(dopp, axis=1), 1.0, atol=1e-12))
            and bool(np.all(np.std(dopp, axis=1) > 0.10))
            and float(ph_grid[int(np.argmax(dopp[0]))]) < 0.25
            and 0.30 < float(ph_grid[int(np.argmax(dopp[1]))]) < 0.48
        )
        p1_seq: list[float] = []
        ecl_seq: list[float] = []
        for ib, b_val in enumerate(exp_f2_betas):
            entry = bt[f"beta_{b_val:g}"]
            # Reconstruct 90, 70, 50 deg slices directly from 2D skymap (catches order/sign tamper!)
            for ic, deg in enumerate((90.0, 70.0, 50.0)):
                idx_hi = int(np.searchsorted(inc_deg, deg))
                if idx_hi == 0:
                    sl = smaps[ib, 0]
                elif idx_hi >= inc_deg.size:
                    sl = smaps[ib, -1]
                else:
                    w_hi = (deg - inc_deg[idx_hi - 1]) / (inc_deg[idx_hi] - inc_deg[idx_hi - 1])
                    sl = (1.0 - w_hi) * smaps[ib, idx_hi - 1] + w_hi * smaps[ib, idx_hi]
                sl_norm = sl / max(
                    float(np.max(smaps[ib, int(np.argmin(np.abs(inc_deg - 90.0)))])), 1e-30
                )
                if float(np.max(np.abs(sl_norm - cuts[ib, ic]))) > 0.025:
                    cuts_match_smaps = False
            p1_re, p2_re, rat_re = _find_two_peaks_independent(ph_grid, cuts[ib, 1])
            p1_90_re, p2_90_re, rat_90_re = _find_two_peaks_independent(ph_grid, cuts[ib, 0])
            def_re = 1.0 - float(cuts[ib, 0, 0])
            ecl_re = 1.0 - float(cuts[ib, 0, 0]) / max(float(cuts_noecl[ib, 0]), 1e-30)
            if not (
                _is_strict_number(entry.get("beta"))
                and _safe_abs_diff(entry["beta"], b_val) < 1e-13
                and _safe_abs_diff(entry.get("peak1_phase_i70"), p1_re) < 1e-12
                and _safe_abs_diff(entry.get("peak2_phase_i70"), p2_re) < 1e-12
                and _safe_abs_diff(entry.get("peak_ratio_i70"), rat_re) < 1e-12
                and _safe_abs_diff(entry.get("peak1_phase_i90"), p1_90_re) < 1e-12
                and _safe_abs_diff(entry.get("peak2_phase_i90"), p2_90_re) < 1e-12
                and _safe_abs_diff(entry.get("peak_ratio_i90"), rat_90_re) < 1e-12
                and _safe_abs_diff(entry.get("flux_phi0_i70"), float(cuts[ib, 1, 0])) < 1e-12
                and _safe_abs_diff(entry.get("flux_phi05_i70"), float(cuts[ib, 1, n_ph // 2]))
                < 1e-12
                and _safe_abs_diff(entry.get("phase0_deficit_relative_to_peak_i90"), def_re) < 1e-12
                and _safe_abs_diff(entry.get("true_eclipse_depth_i90"), ecl_re) < 1e-12
                and _is_strict_int(entry.get("n_past_tangent_masked"))
            ):
                cuts_match_smaps = False
            p1_seq.append(p1_re)
            ecl_seq.append(ecl_re)
        mono_drift = all(p1_seq[k] < p1_seq[k + 1] for k in range(4))
        v03_ok = (
            cuts_match_smaps
            and mono_drift
            and float(cuts[0, 1, 0]) > 3.0 * float(cuts[0, 1, n_ph // 2])
            and float(cuts[4, 1, n_ph // 2]) > 3.0 * float(cuts[4, 1, 0])
            and 0.10 < p1_seq[0] < 0.22
            and 0.32 < p1_seq[-1] < 0.44
            and 0.15 < ecl_seq[0] < 0.50
            and 0.70 < ecl_seq[-1] < 0.99
        )
        add(
            "V03",
            "5-panel beta flip, skymap-cut consistency & true eclipse depth",
            v03_ok,
            (
                f"smap_cuts={cuts_match_smaps}, mono={mono_drift} "
                f"({p1_seq[0]:.3f}->{p1_seq[-1]:.3f}), "
                f"true_ecl(0.1->10)={ecl_seq[0]:.2f}->{ecl_seq[-1]:.2f}"
            ),
        )

        # V04: Independent raw-CSV exact match & exact KKT NNLS solver on ALL 8 fits
        fits = summary["spider_xray_fits"]
        ph_ext = np.concatenate([ph_grid, [1.0]])
        max_fit_err = 0.0
        raw_match = True
        nnls_ok = True
        fit_specs = (
            ("j1959", "j1959_xmm_xray.csv", "j1959"),
            ("j2129", "j2129_xmm_xray.csv", "j2129"),
            ("j2215", "j2215_chandra_xray.csv", "j2215"),
            ("j2215_kinematic_sweep", "j2215_chandra_xray.csv", "j2215_kin"),
        )
        for sum_key, fname, npz_pref in fit_specs:
            if sum_key not in fits or not isinstance(fits[sum_key], dict):
                nnls_ok = False
                continue
            ph_r, rt_r, er_r = _load_obs_csv(REF_DIR / fname)
            if sum_key != "j2215_kinematic_sweep":
                if not (
                    np.array_equal(npz[f"{npz_pref}_obs_phase"], ph_r)
                    and np.array_equal(npz[f"{npz_pref}_obs_rate"], rt_r)
                    and np.array_equal(npz[f"{npz_pref}_obs_err"], er_r)
                ):
                    raw_match = False
            w = 1.0 / er_r
            y_mean = float(np.sum(rt_r * w * w) / np.sum(w * w))
            chi2_flat_re = float(np.sum(((rt_r - y_mean) / er_r) ** 2))
            for mode_name, suf in (("nominal", "nominal"), ("grid_best", "best")):
                rec = fits[sum_key][mode_name]
                tpl = npz[f"{npz_pref}_tpl_{suf}"]
                mod_dense = npz[f"{npz_pref}_mod_{suf}"]
                if not (
                    np.all(tpl >= 0.0)
                    and abs(float(np.max(tpl)) - 1.0) < 1e-12
                    and float(np.std(tpl)) > 0.05
                ):
                    nnls_ok = False
                tpl_pk_re = float(ph_grid[int(np.argmax(tpl))])
                tpl_ext = np.concatenate([tpl, [tpl[0]]])
                t_obs = np.interp(ph_r % 1.0, ph_ext, tpl_ext)
                c0_re, c1_re, chi2_re = _solve_weighted_nnls_2param(t_obs, rt_r, er_r)
                mod_re = c0_re + c1_re * tpl
                dof_re = int(ph_r.size - 2)
                errs_local = [
                    _safe_abs_diff(rec.get("c0_baseline"), c0_re),
                    _safe_abs_diff(rec.get("c1_scale"), c1_re),
                    _safe_abs_diff(rec.get("chi2_ibs"), chi2_re),
                    _safe_abs_diff(rec.get("chi2_flat"), chi2_flat_re),
                    _safe_abs_diff(rec.get("delta_chi2_vs_flat"), chi2_flat_re - chi2_re),
                    _safe_abs_diff(rec.get("reduced_chi2_ibs"), chi2_re / dof_re),
                    _safe_abs_diff(rec.get("template_peak_phase"), tpl_pk_re),
                    float(np.max(np.abs(mod_dense - mod_re))),
                ]
                max_fit_err = max(max_fit_err, max(errs_local))
                if not (
                    _is_strict_number(rec.get("beta"))
                    and float(rec["beta"]) > 0.0
                    and _is_strict_number(rec.get("v_rel"))
                    and float(rec["v_rel"]) > 0.0
                    and _is_strict_number(rec.get("inclination_deg"))
                    and 0.0 < float(rec["inclination_deg"]) <= 90.0
                    and _is_strict_int(rec.get("n_bins"))
                    and int(rec["n_bins"]) == int(ph_r.size)
                    and _is_strict_int(rec.get("dof_ibs"))
                    and int(rec["dof_ibs"]) == dof_re
                ):
                    nnls_ok = False
            if float(fits[sum_key]["grid_best"]["chi2_ibs"]) > (
                float(fits[sum_key]["nominal"]["chi2_ibs"]) + 1e-9
            ):
                nnls_ok = False
        if not np.array_equal(npz["j2215_ibs_shape_norm"], npz["j2215_tpl_nominal"]):
            nnls_ok = False
        # Independently replay ALL 6 J2215 kinematic candidates to bind grid_best & nominal
        cfg = summary["config"]
        c_mesh_852 = roche_lobe_surface_mesh(
            J2215_Q_RS16, 0.852, n_theta=int(cfg["n_theta_comp"]), n_phi=int(cfg["n_phi_comp"])
        )
        ph_22, rt_22, er_22 = _load_obs_csv(REF_DIR / "j2215_chandra_xray.csv")
        kin_nom_re: dict[str, Any] | None = None
        kin_best_re: dict[str, Any] | None = None
        for vr_c in (0.28, 0.50, 1.0, 1.5, 2.0, 3.0):
            m_k = ibs_surface_mesh(
                0.5,
                vr_c,
                n_theta=int(cfg["n_theta_ibs"]),
                n_phi=int(cfg["n_phi_ibs"]),
                sigma=1.0,
                wind_power=2,
                lambda_shift=0.7,
                r_companion_over_a=float(c_mesh_852.r_equiv_over_a),
                r_nose_over_a=float(c_mesh_852.r_nose_from_comp),
                max_r_over_a=1.25,
                sweep_angle_mode="kinematic_radians",
            )
            lc_k = ibs_xray_light_curve(m_k, ph_grid, np.deg2rad(89.0))
            tpl_k = lc_k / max(float(np.max(lc_k)), 1.0e-30)
            t_obs_k = np.interp(ph_22 % 1.0, ph_ext, np.concatenate([tpl_k, [tpl_k[0]]]))
            c0_k, c1_k, chi2_k = _solve_weighted_nnls_2param(t_obs_k, rt_22, er_22)
            cand_k = {
                "beta": 0.5,
                "v_rel": vr_c,
                "inclination_deg": 89.0,
                "c0_baseline": c0_k,
                "c1_scale": c1_k,
                "chi2_ibs": chi2_k,
                "template_peak_phase": float(ph_grid[int(np.argmax(lc_k))]),
                "n_past_tangent_masked": int(np.sum(m_k.past_tangent_masked)),
                "tpl": tpl_k,
            }
            if vr_c == 0.28:
                kin_nom_re = cand_k
            if kin_best_re is None or chi2_k < kin_best_re["chi2_ibs"]:
                kin_best_re = cand_k
        kin_sweep_ok = kin_nom_re is not None and kin_best_re is not None
        if kin_sweep_ok:
            for mode_k, suf_k, ref_k in (
                ("nominal", "nominal", kin_nom_re),
                ("grid_best", "best", kin_best_re),
            ):
                assert ref_k is not None
                rec_k = fits["j2215_kinematic_sweep"][mode_k]
                tpl_saved_k = npz[f"j2215_kin_tpl_{suf_k}"]
                kin_errs = [
                    _safe_abs_diff(rec_k.get("beta"), ref_k["beta"]),
                    _safe_abs_diff(rec_k.get("v_rel"), ref_k["v_rel"]),
                    _safe_abs_diff(rec_k.get("inclination_deg"), ref_k["inclination_deg"]),
                    _safe_abs_diff(rec_k.get("c0_baseline"), ref_k["c0_baseline"]),
                    _safe_abs_diff(rec_k.get("c1_scale"), ref_k["c1_scale"]),
                    _safe_abs_diff(rec_k.get("chi2_ibs"), ref_k["chi2_ibs"]),
                    _safe_abs_diff(rec_k.get("template_peak_phase"), ref_k["template_peak_phase"]),
                    float(np.max(np.abs(tpl_saved_k - ref_k["tpl"]))),
                ]
                if not (
                    max(kin_errs) < 1e-10
                    and _is_strict_int(rec_k.get("n_past_tangent_masked"))
                    and int(rec_k["n_past_tangent_masked"]) == ref_k["n_past_tangent_masked"]
                ):
                    kin_sweep_ok = False
        kin_best = fits["j2215_kinematic_sweep"]["grid_best"]
        if not (
            kin_sweep_ok
            and float(kin_best["chi2_ibs"]) < 24.0
            and float(kin_best["c1_scale"]) > 0.1
        ):
            nnls_ok = False
        d19 = float(fits["j1959"]["grid_best"]["delta_chi2_vs_flat"])
        d21 = float(fits["j2129"]["nominal"]["delta_chi2_vs_flat"])
        d22 = float(fits["j2215"]["nominal"]["delta_chi2_vs_flat"])
        d22_b = float(fits["j2215"]["grid_best"]["delta_chi2_vs_flat"])
        v04_ok = (
            raw_match
            and nnls_ok
            and max_fit_err < 1e-8
            and d19 > 15.0
            and d21 > 800.0
            and d22 > 18.0
            and d22_b >= d22 - 1e-9
        )
        add(
            "V04",
            "Independent raw-CSV exact match & KKT NNLS solver (all 8 fits)",
            v04_ok,
            (
                f"raw_ok={raw_match}, kkt_nnls_ok={nnls_ok}, max_err={max_fit_err:.1e}, "
                f"dchi2: J1959={d19:+.1f}, J2129={d21:+.0f}, J2215={d22:+.1f} (best {d22_b:+.1f})"
            ),
        )

        # V05: External Romani & Sanchez Fig. 6 J2215 IBS curve comparison
        p_ref, y_ref = [], []
        with (REF_DIR / "j2215_paper_ibs_xray_model.csv").open("r", newline="") as f:
            for row in csv.DictReader(f):
                p_ref.append(float(row["phase"]))
                y_ref.append(float(row["ibs_model_norm"]))
        p_ref_arr = np.asarray(p_ref, dtype=float)
        y_ref_arr = np.asarray(y_ref, dtype=float)
        j22_shape = npz["j2215_ibs_shape_norm"]
        j22_ext = np.concatenate([j22_shape, [j22_shape[0]]])
        our_at_ref = np.interp(p_ref_arr % 1.0, ph_ext, j22_ext)
        corr_fig6 = float(np.corrcoef(our_at_ref, y_ref_arr)[0, 1])
        our_peak_ph = float(ph_grid[int(np.argmax(j22_shape))])
        ref_peak_ph = float(p_ref_arr[int(np.argmax(y_ref_arr))])
        shape_norm_ok = bool(
            np.all(j22_shape >= 0.0) and abs(float(np.max(j22_shape)) - 1.0) < 1e-12
        )
        v05_ok = (
            shape_norm_ok
            and math.isfinite(corr_fig6)
            and corr_fig6 > 0.72
            and abs(our_peak_ph - ref_peak_ph) < 0.09
            and 0.25 < our_peak_ph < 0.42
            and float(j22_shape[0]) < 0.25
        )
        add(
            "V05",
            "External Romani & Sanchez Fig. 6 J2215 IBS shape benchmark",
            v05_ok,
            (
                f"norm_ok={shape_norm_ok}, Pearson r={corr_fig6:.3f}, "
                f"our_peak={our_peak_ph:.3f} vs RS16={ref_peak_ph:.3f}, "
                f"phi0_flux={float(j22_shape[0]):.3f}"
            ),
        )

        # V06: Roche equipotential residual, 9000 K T_day closure, heating sign & ALL power ratios
        ch = summary["j2215_companion_heating"]
        f_mass_dir = (4.0 * math.pi**2 * (C_CGS * J2215_X_LT_S) ** 3) / (
            G_CGS * (J2215_PB_S**2) * M_SUN_G
        )
        a_dir = C_CGS * J2215_X_LT_S * (1.0 + J2215_Q_RS16) / math.sin(math.radians(83.0))
        rl_egg_dir = float(eggleton_roche_radius(1.0 / J2215_Q_RS16))
        cx, cy, cz = npz["comp_pos_x"], npz["comp_pos_y"], npz["comp_pos_z"]
        r1_c = np.sqrt((cx - 1.0) ** 2 + cy**2 + cz**2)
        r2_c = np.sqrt(cx**2 + cy**2 + cz**2)
        x_cm = 1.0 / (1.0 + J2215_Q_RS16)
        phi_roche = (
            1.0 / r1_c
            + J2215_Q_RS16 / r2_c
            + 0.5 * (1.0 + J2215_Q_RS16) * ((cx - x_cm) ** 2 + cy**2)
        )
        roche_ok = bool(
            float(np.std(phi_roche)) < 1e-8
            and float(np.max(cz)) > 0.15
            and float(np.min(cz)) < -0.15
        )
        # Reconstruct exact companion mesh to independently check flux-weighted T_day == 9000 K
        c_mesh = roche_lobe_surface_mesh(
            J2215_Q_RS16, 0.905, n_theta=int(cfg["n_theta_comp"]), n_phi=int(cfg["n_phi_comp"])
        )
        t_dir_map = npz["comp_t_dir_k"]
        t_ibs_map = npz["comp_t_ibs_k"]
        w_day = np.maximum(-c_mesh.normals[..., 0], 0.0) * c_mesh.area
        tday_dir_re = float((np.sum((t_dir_map**4) * w_day) / np.sum(w_day)) ** 0.25)
        tday_ibs_re = float((np.sum((t_ibs_map**4) * w_day) / np.sum(w_day)) ** 0.25)
        day_mask = cx < 1.0
        dt_map = t_ibs_map - t_dir_map
        tr_m = day_mask & (cy < -1e-4)
        ld_m = day_mask & (cy > 1e-4)
        dt_grid_re = float(np.mean(dt_map[tr_m]) - np.mean(dt_map[ld_m]))
        dt_area_re = float(
            np.sum(dt_map[tr_m] * c_mesh.area[tr_m]) / np.sum(c_mesh.area[tr_m])
            - np.sum(dt_map[ld_m] * c_mesh.area[ld_m]) / np.sum(c_mesh.area[ld_m])
        )
        # Strictly check all heating luminosities, ratios & eta values
        req_pos_l = (
            "l_heat_direct_sin2_erg_s",
            "l_heat_direct_sin4_erg_s",
            "l_heat_ibs_prompt_sin2_erg_s",
            "l_heat_ibs_prompt_rs16_sin2_erg_s",
            "l_heat_ibs_isotropic_sin2_erg_s",
            "l_heat_ibs_prompt_sin4_erg_s",
            "l_heat_ibs_prompt_rs16_sin4_erg_s",
            "l_heat_ibs_kinematic_sin2_erg_s",
        )
        l_ok = all(_is_strict_number(ch.get(k)) and float(ch[k]) > 1e33 for k in req_pos_l)
        ratios_ok = False
        if l_ok:
            ld2 = float(ch["l_heat_direct_sin2_erg_s"])
            ld4 = float(ch["l_heat_direct_sin4_erg_s"])
            li2 = float(ch["l_heat_ibs_prompt_sin2_erg_s"])
            lr2 = float(ch["l_heat_ibs_prompt_rs16_sin2_erg_s"])
            liso = float(ch["l_heat_ibs_isotropic_sin2_erg_s"])
            li4 = float(ch["l_heat_ibs_prompt_sin4_erg_s"])
            lr4 = float(ch["l_heat_ibs_prompt_rs16_sin4_erg_s"])
            lkin = float(ch["l_heat_ibs_kinematic_sin2_erg_s"])
            ratio_checks = [
                _safe_rel_diff(ch.get("prompt_ibs_luminosity_penalty_sin2"), li2 / ld2),
                _safe_rel_diff(ch.get("prompt_rs16_ibs_luminosity_penalty_sin2"), lr2 / ld2),
                _safe_rel_diff(ch.get("prompt_ibs_luminosity_penalty_sin4_same_wind"), li4 / ld4),
                _safe_rel_diff(ch.get("prompt_ibs_luminosity_penalty_sin4_vs_sin2"), li4 / ld2),
                _safe_rel_diff(
                    ch.get("prompt_rs16_ibs_luminosity_penalty_sin4_same_wind"), lr4 / ld4
                ),
                _safe_rel_diff(ch.get("l_ibs_sin4_to_sin2_ratio"), li4 / li2),
                _safe_rel_diff(ch.get("l_ibs_rs16_sin4_to_sin2_ratio"), lr4 / lr2),
                _safe_rel_diff(ch.get("isotropic_ibs_luminosity_penalty_sin2"), liso / ld2),
                _safe_rel_diff(ch.get("kinematic_sweep_ibs_luminosity_penalty_sin2"), lkin / ld2),
                _safe_rel_diff(ch.get("eta_direct_sin2"), ld2 / J2215_EDOT),
                _safe_rel_diff(ch.get("eta_direct_sin4"), ld4 / J2215_EDOT),
                _safe_rel_diff(ch.get("eta_ibs_prompt_sin2"), li2 / J2215_EDOT),
                _safe_rel_diff(ch.get("eta_ibs_prompt_rs16_sin2"), lr2 / J2215_EDOT),
                _safe_rel_diff(ch.get("eta_ibs_prompt_sin4"), li4 / J2215_EDOT),
                _safe_rel_diff(ch.get("eta_ibs_prompt_rs16_sin4"), lr4 / J2215_EDOT),
            ]
            ratios_ok = (
                max(ratio_checks) < 1e-12
                and 1.30 < li2 / ld2 < 2.20
                and lr2 > li2
                and lr2 / J2215_EDOT > 1.0
                and liso > li2
            )
        inter_keys = (
            "direct_intercepted_frac",
            "direct_sin4_intercepted_frac",
            "ibs_prompt_intercepted_frac",
            "ibs_prompt_rs16_intercepted_frac",
            "ibs_isotropic_intercepted_frac",
        )
        inter_ok = (
            all(_is_strict_number(ch.get(k)) and 0.0 < float(ch[k]) < 1.0 for k in inter_keys)
            and 0.0
            < float(ch["ibs_prompt_intercepted_frac"])
            < float(ch["direct_intercepted_frac"])
            < 0.10
        )
        v06_ok = (
            roche_ok
            and l_ok
            and ratios_ok
            and inter_ok
            and _safe_rel_diff(ch.get("mass_function_msun"), f_mass_dir) < 1e-13
            and _safe_rel_diff(ch.get("a_cm"), a_dir) < 1e-13
            and _safe_rel_diff(ch.get("r_lobe_eggleton_over_a"), rl_egg_dir) < 1e-13
            and _safe_abs_diff(ch.get("t_day_target_k"), 9000.0) < 1e-12
            and abs(tday_dir_re - 9000.0) < 1e-5
            and abs(tday_ibs_re - 9000.0) < 1e-5
            and bool(np.all(t_dir_map > 3000.0) and np.all(t_ibs_map > 3000.0))
            and dt_area_re > 100.0
            and _safe_abs_diff(ch.get("dt_trail_minus_lead_grid_mean_k"), dt_grid_re) < 1e-9
            and _safe_abs_diff(ch.get("dt_trail_minus_lead_area_weighted_k"), dt_area_re) < 1e-9
        )
        add(
            "V06",
            "Roche equipotential, 9000 K T_day, heating sign & all power ratios",
            v06_ok,
            (
                f"roche={roche_ok}, Tday=({tday_dir_re:.1f},{tday_ibs_re:.1f}) K, "
                f"dT_area={dt_area_re:+.1f} K, ratios_ok={ratios_ok}"
            ),
        )

        # V07: Independent BVR phase shifts across ALL 6 branches (18 curves) & v_Rel scan replay
        dphi_ok = True
        branch_specs = (
            ("dphi_direct_bvr", "comp_lc_dir", True),
            ("dphi_ibs_bvr", "comp_lc_ibs", False),
            ("dphi_ibs_rs16_bvr", "comp_lc_ibs_rs16", False),
            ("dphi_ibs_sin4_bvr", "comp_lc_ibs_sin4", False),
            ("dphi_ibs_rs16_sin4_bvr", "comp_lc_ibs_rs16_sin4", False),
            ("dphi_ibs_kinematic_bvr", "comp_lc_ibs_kin", False),
        )
        for sum_k, npz_pref, is_direct in branch_specs:
            br = ch.get(sum_k)
            if not isinstance(br, dict):
                dphi_ok = False
                continue
            for b_key in ("B", "V", "R"):
                lc_arr = npz[f"{npz_pref}_{b_key}"]
                dp_re = _independent_phase_shift(ph_grid, lc_arr)
                if _safe_abs_diff(br.get(b_key), dp_re) >= 1e-10:
                    dphi_ok = False
                if is_direct and abs(dp_re) >= 1e-4:
                    dphi_ok = False
                if not is_direct and not (-0.06 < dp_re < -0.002):
                    dphi_ok = False
                if not (
                    17.5 < float(np.min(lc_arr)) < 20.5 and 18.8 < float(np.max(lc_arr)) < 21.8
                ):
                    dphi_ok = False
        # Verify vrel_scan grid exactly + independently recompute both scan endpoints (0.20, 5.0)
        n_vr = int(cfg["n_vrel_scan"])
        v_scan = npz["vrel_scan"]
        vscan_grid_ok = bool(np.allclose(v_scan, np.geomspace(0.20, 5.0, n_vr), rtol=1e-12))
        ep_ok = vscan_grid_ok
        if vscan_grid_ok:
            for idx_ep in (0, n_vr - 1):
                vr_ep = float(v_scan[idx_ep])
                m_ep = ibs_surface_mesh(
                    0.5,
                    vr_ep,
                    n_theta=max(int(cfg["n_theta_ibs"]) - 8, 20),
                    n_phi=max(int(cfg["n_phi_ibs"]) - 12, 24),
                    sigma=1.0,
                    wind_power=2,
                    lambda_shift=0.7,
                    r_companion_over_a=float(c_mesh.r_equiv_over_a),
                    r_nose_over_a=float(c_mesh.r_nose_from_comp),
                    max_r_over_a=1.25,
                )
                for mode_ep, pen_k, band_map in (
                    (
                        "prompt_beamed",
                        "vrel_scan_l_penalty",
                        (
                            ("B", "vrel_scan_dphi_B"),
                            ("V", "vrel_scan_dphi_V"),
                            ("R", "vrel_scan_dphi_R"),
                        ),
                    ),
                    (
                        "prompt_beamed_rs16",
                        "vrel_scan_l_penalty_rs16",
                        (("V", "vrel_scan_dphi_V_rs16"),),
                    ),
                ):
                    r_ref = ibs_heating_temperature_map(
                        c_mesh, m_ep, 6416.0, 1.0e35, a_dir, reprocess_mode=mode_ep
                    )
                    tb4 = r_ref.t_base_k**4
                    fu = np.maximum(r_ref.t_eff_k**4 - tb4, 0.0) / 1.0e35
                    l_ep = (
                        (9000.0**4) * float(np.sum(w_day)) - float(np.sum(tb4 * w_day))
                    ) / float(np.sum(fu * w_day))
                    r_best = ibs_heating_temperature_map(
                        c_mesh, m_ep, 6416.0, l_ep, a_dir, reprocess_mode=mode_ep
                    )
                    lc_ep = synthesize_companion_light_curves(
                        c_mesh,
                        r_best.t_eff_k,
                        ph_grid,
                        np.deg2rad(83.0),
                        a_dir,
                        3.0,
                        a_v_mag=0.79,
                        bands=tuple(b for b, _ in band_map),
                    )
                    pen_ep = l_ep / float(ch["l_heat_direct_sin2_erg_s"])
                    if abs(pen_ep - float(npz[pen_k][idx_ep])) / pen_ep > 1e-10:
                        ep_ok = False
                    for b_ep, dphi_k in band_map:
                        dp_ep = _independent_phase_shift(ph_grid, lc_ep[b_ep])
                        if abs(dp_ep - float(npz[dphi_k][idx_ep])) > 1e-10:
                            ep_ok = False
        dphi_ibs_v = _independent_phase_shift(ph_grid, npz["comp_lc_ibs_V"])
        v_min_npz = float(np.min(npz["comp_lc_ibs_V"]))
        v_max_npz = float(np.max(npz["comp_lc_ibs_V"]))
        mono_all = all(
            bool(np.all(np.diff(npz[k]) > 0.0) and np.all(npz[k] < 0.0))
            for k in (
                "vrel_scan_dphi_B",
                "vrel_scan_dphi_V",
                "vrel_scan_dphi_R",
                "vrel_scan_dphi_V_rs16",
            )
        )
        pen_scan_ok = bool(
            np.all(npz["vrel_scan_l_penalty"] > 1.2)
            and np.all(npz["vrel_scan_l_penalty_rs16"] > npz["vrel_scan_l_penalty"])
            and np.all(npz["vrel_scan_dphi_V_rs16"] < npz["vrel_scan_dphi_V"])
        )
        v07_ok = (
            dphi_ok
            and ep_ok
            and mono_all
            and pen_scan_ok
            and _safe_abs_diff(v_min_npz, ch.get("ibs_v_min_mag")) < 1e-10
            and _safe_abs_diff(v_max_npz, ch.get("ibs_v_max_mag")) < 1e-10
            and -0.030 < dphi_ibs_v < -0.008
            and 18.4 < v_min_npz < 19.1
            and 19.6 < v_max_npz < 20.5
            and abs(float(npz["vrel_scan_dphi_V"][-1])) < 0.003
        )
        add(
            "V07",
            "Independent BVR phase shifts (all 18 curves) & v_Rel scan replay",
            v07_ok,
            (
                f"all18_ok={dphi_ok}, endpoints_ok={ep_ok}, mono_4={mono_all}, "
                f"dphi_V={dphi_ibs_v:+.4f}, V=[{v_min_npz:.2f}, {v_max_npz:.2f}]"
            ),
        )

        # V08: Direct CGS evaporation budgets (ALL fields), timing closure, (1+q) audit & B_C
        ev = summary["j2215_evaporation_and_channeling"]
        sin89 = math.sin(math.radians(89.0))
        v1_dir = (2.0 * math.pi * C_CGS * J2215_X_LT_S) / (J2215_PB_S * sin89)
        vorb_594 = (1.0 + J2215_Q_RS16) * v1_dir
        vw_594 = 0.28 * vorb_594
        mdot_594 = (0.5 * J2215_EDOT) / (C_CGS * vw_594) * YR_S / M_SUN_G
        mdot_v1 = mdot_594 * (1.0 + J2215_Q_RS16)
        mc_594 = f_mass_dir * ((1.0 + J2215_Q_RS16) ** 2) / (sin89**3)
        mp_594 = J2215_Q_RS16 * mc_594
        tau_594_mc023 = (J2215_MC / mdot_594) / 1.0e6
        tau_594_closed = (mc_594 / mdot_594) / 1.0e6
        q_cl_dir = math.sqrt(J2215_MC * (sin89**3) / f_mass_dir) - 1.0
        mp_cl_dir = q_cl_dir * J2215_MC
        vorb_cl = (1.0 + q_cl_dir) * v1_dir
        vw_cl = 0.28 * vorb_cl
        mdot_cl = (0.5 * J2215_EDOT) / (C_CGS * vw_cl) * YR_S / M_SUN_G
        tau_cl = (J2215_MC / mdot_cl) / 1.0e6
        bc_dir = math.sqrt(2.0 * J2215_EDOT / (C_CGS * a_dir * a_dir))
        bc_npz_ok = bool(
            np.allclose(
                npz["channeling_bc_g"],
                bc_dir * (npz["channeling_r0_over_rc"] ** 3),
                rtol=1e-12,
            )
        )
        ev_diffs = [
            _safe_rel_diff(ev.get("q_rs16_vw_match"), J2215_Q_RS16),
            _safe_rel_diff(ev.get("v_pulsar_kms"), v1_dir / 1.0e5),
            _safe_rel_diff(ev.get("v_orb_relative_kms"), vorb_594 / 1.0e5),
            _safe_rel_diff(ev.get("v_wind_kms"), vw_594 / 1.0e5),
            _safe_rel_diff(ev.get("mdot_exact_msun_yr"), mdot_594),
            _safe_rel_diff(ev.get("mdot_v1_omitting_1pq_msun_yr"), mdot_v1),
            _safe_rel_diff(ev.get("mdot_ratio_v1_to_exact"), 1.0 + J2215_Q_RS16),
            _safe_rel_diff(ev.get("tau_evap_q594_mc023_myr"), tau_594_mc023),
            _safe_rel_diff(ev.get("m_c_implied_at_q594_msun"), mc_594),
            _safe_rel_diff(ev.get("m_p_implied_at_q594_msun"), mp_594),
            _safe_rel_diff(ev.get("tau_evap_q594_timing_closed_myr"), tau_594_closed),
            _safe_rel_diff(ev.get("q_timing_closed_mc023"), q_cl_dir),
            _safe_rel_diff(ev.get("m_p_timing_closed_mc023_msun"), mp_cl_dir),
            _safe_rel_diff(ev.get("v_orb_timing_closed_kms"), vorb_cl / 1.0e5),
            _safe_rel_diff(ev.get("v_wind_timing_closed_kms"), vw_cl / 1.0e5),
            _safe_rel_diff(ev.get("mdot_timing_closed_msun_yr"), mdot_cl),
            _safe_rel_diff(ev.get("tau_evap_timing_closed_myr"), tau_cl),
            _safe_rel_diff(ev.get("bc_channeling_r0_eq_rc_g"), bc_dir),
            _safe_rel_diff(ev.get("bc_channeling_r0_eq_2rc_g"), bc_dir * 8.0),
        ]
        v08_ok = bc_npz_ok and max(ev_diffs) < 1e-12 and 140.0 < tau_cl < 165.0
        add(
            "V08",
            "Direct CGS evaporation budgets, timing closure, (1+q) audit & B_C",
            v08_ok,
            (
                f"max_err={max(ev_diffs):.1e}, q_closed={q_cl_dir:.2f} (tau={tau_cl:.1f} Myr), "
                f"q_RS16=5.94 (v_W={vw_594/1e5:.1f} km/s, tau_cl={tau_594_closed:.1f} Myr), "
                f"B_C={bc_dir:.1f} G"
            ),
        )

        # V09: Independent Roberts et al. (2014) shock-flux scaling & RB vs. BW wind interception
        rob = summary["roberts_2014_scaling"]
        kpc_cm = float((1.0 * u.kpc).to_value(u.cm))
        rob_errs: list[float] = []
        bw_fracs: list[float] = []
        rb_fracs: list[float] = []
        for entry in rob:
            if not (
                _is_strict_number(entry.get("edot_erg_s"))
                and _is_strict_number(entry.get("distance_kpc"))
                and _is_strict_number(entry.get("q_comp_to_pulsar"))
            ):
                rob_errs.append(float("inf"))
                continue
            rl_e = float(eggleton_roche_radius(float(entry["q_comp_to_pulsar"])))
            sf_dir = (
                float(entry["edot_erg_s"]) / ((float(entry["distance_kpc"]) * kpc_cm) ** 2)
            ) * (0.25 * rl_e * rl_e)
            rob_errs.append(_safe_rel_diff(entry.get("r_lobe_over_a"), rl_e))
            rob_errs.append(_safe_rel_diff(entry.get("shock_flux_proxy_cgs"), sf_dir))
            rob_errs.append(_safe_rel_diff(entry.get("wind_solid_angle_frac"), 0.25 * rl_e * rl_e))
            if entry["spider_class"] == "BW":
                bw_fracs.append(float(entry["wind_solid_angle_frac"]))
            else:
                rb_fracs.append(float(entry["wind_solid_angle_frac"]))
        ratio_rb_bw = min(rb_fracs) / max(bw_fracs) if (bw_fracs and rb_fracs) else 0.0
        v09_ok = len(rob) == 6 and max(rob_errs) < 1e-12 and ratio_rb_bw > 4.0
        add(
            "V09",
            "Independent Roberts (2014) shock-flux scaling & RB/BW interception",
            v09_ok,
            (
                f"n={len(rob)}, max_rel_err={max(rob_errs):.1e}, "
                f"min(RB)/max(BW) f_Omega={ratio_rb_bw:.2f}x"
            ),
        )

        # V10: Strict JSON/NPZ contract + full cold --scale test verification
        cold_ok = True
        cold_msg = "skipped"
        if not skip_cold_test:
            with tempfile.TemporaryDirectory() as td:
                res = subprocess.run(
                    [sys.executable, str(MAIN_SCRIPT), "--scale", "test", "--out", td],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if res.returncode != 0:
                    cold_ok = False
                    cold_msg = f"rc={res.returncode}: {res.stderr.strip()[:120]}"
                else:
                    sub_checks = run_checks(Path(td), skip_cold_test=True)
                    sub_failed = [c["id"] for c in sub_checks if not c["ok"]]
                    t_sum = json.loads((Path(td) / "summary.json").read_text())
                    rel_pen = _safe_rel_diff(
                        t_sum["j2215_companion_heating"]["prompt_ibs_luminosity_penalty_sin2"],
                        ch["prompt_ibs_luminosity_penalty_sin2"],
                    )
                    abs_dp = _safe_abs_diff(
                        t_sum["j2215_companion_heating"]["dphi_ibs_bvr"]["V"],
                        ch["dphi_ibs_bvr"]["V"],
                    )
                    cold_ok = (
                        t_sum.get("scale") == "test"
                        and len(sub_failed) == 0
                        and rel_pen < 0.04
                        and abs_dp < 0.004
                    )
                    cold_msg = f"ok (sub_fail={sub_failed}, dPen={rel_pen:.3f}, dPhi={abs_dp:.4f})"

        add(
            "V10",
            "Strict JSON/NPZ shape/dtype contract & full cold test suite",
            cold_ok,
            (
                f"scale={pre_meta['scale']}(True), "
                f"contract={pre_meta['n_got']}/{pre_meta['n_exp']}, "
                f"npz={pre_meta['npz_mb']:.2f} MiB, cold={cold_msg}"
            ),
        )
    except Exception as exc:  # noqa: BLE001
        add("V_EXC", "Unexpected schema/runtime exception", False, f"{type(exc).__name__}: {exc}")

    return checks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify Romani & Sanchez (2016) + Roberts et al. (2014) reproduction outputs."
    )
    parser.add_argument("--out", type=Path, default=HERE / "outputs")
    parser.add_argument("--skip-cold-test", action="store_true")
    args = parser.parse_args()
    out_dir = args.out.resolve()
    t0 = time.perf_counter()
    checks = run_checks(out_dir, skip_cold_test=args.skip_cold_test)
    elapsed = time.perf_counter() - t0
    passed = sum(1 for c in checks if c["ok"])
    report = {
        "ok": passed == len(checks),
        "passed": passed,
        "total": len(checks),
        "elapsed_s": round(elapsed, 3),
        "checks": checks,
    }
    (out_dir / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    for c in checks:
        tag = "PASS" if c["ok"] else "FAIL"
        print(f"[{tag}] {c['id']}: {c['detail']}")
    if not report["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
