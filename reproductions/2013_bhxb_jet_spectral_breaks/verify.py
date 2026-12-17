"""Independent 10-point verification suite for Russell et al. (2013) reproduction.

Independently checks analytical scale-invariant compact-jet algebra, first-principles
one-zone synchrotron equipartition scaling and optical-depth/flux closure, broken
power-law SED fitting and branch intersections, 4U 1543-47 soft-state exponential disc
subtraction, all empirical population regressions (including pivots), doubly-censored
Kendall tau_K point/MC/permutation statistics, external vector plot coordinates
(Figs. 4b & 5 via 1-to-1 matching), high-energy synchrotron cooling-break inversion
across all 13 epochs, and complete 43-key NPZ + JSON finiteness & scale-identity audit.

All checks recompute reference quantities directly from raw inputs and external
digitizations using NaN-safe error aggregation (never trusting ``summary.json`` or
``results.npz`` blindly) and guarantee writing ``verification.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
import tempfile
import time
from typing import Any

import numpy as np
from scipy import integrate
from scipy.optimize import linear_sum_assignment
from scipy.special import gamma as sp_gamma

from astrolab import broken_powerlaw_sed as bps
from astrolab import censored_stats as cs
from astrolab import jet_synchrotron as js
from astrolab import scale_invariant_jet as sij

ROOT = pathlib.Path(__file__).resolve().parent
REF_DIR = ROOT / "reference"
DEFAULT_OUT = ROOT / "outputs"

C_EDD_PAPER = 1.38e38
FOUR_PI_KPC2_MJY = 4.0 * math.pi * (js.KPC_TO_CM**2) * js.MJY_TO_CGS


def _load_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _record(checks: list[dict[str, Any]], cid: str, name: str, passed: bool, detail: str) -> None:
    checks.append({"id": cid, "name": name, "ok": bool(passed), "detail": detail})
    tag = "PASS" if passed else "FAIL"
    print(f"[{tag}] {cid}: {detail}")


def _safe_abs_diff(actual: Any, expected: float) -> float:
    """Return ``|float(actual) - expected|``, or ``+inf`` if either value is non-finite."""
    try:
        a = float(actual)
        e = float(expected)
    except (TypeError, ValueError):
        return math.inf
    if not (math.isfinite(a) and math.isfinite(e)):
        return math.inf
    return abs(a - e)


def _safe_rel_diff(actual: Any, expected: float) -> float:
    """Return ``|actual - expected| / |expected|``, or ``+inf`` on non-finite input."""
    d = _safe_abs_diff(actual, expected)
    if not math.isfinite(d) or expected == 0.0:
        return math.inf
    return d / abs(expected)


def _safe_max(vals: list[float]) -> float:
    """NaN-safe maximum: returns ``+inf`` if the list is empty or contains any NaN/Inf."""
    if not vals:
        return math.inf
    if any(not math.isfinite(v) for v in vals):
        return math.inf
    return max(vals)


def _safe_array_max_abs(actual: np.ndarray, expected: np.ndarray) -> float:
    """NaN-safe elementwise max absolute difference with shape enforcement."""
    if actual.shape != expected.shape:
        return math.inf
    if not (bool(np.all(np.isfinite(actual))) and bool(np.all(np.isfinite(expected)))):
        return math.inf
    return float(np.max(np.abs(actual - expected)))


def _nonfinite_json_paths(obj: Any, prefix: str = "") -> list[str]:
    """Return paths of any non-finite float values inside a decoded JSON tree."""
    bad: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            bad.extend(_nonfinite_json_paths(v, p))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_nonfinite_json_paths(v, f"{prefix}[{i}]"))
    elif isinstance(obj, float) and not math.isfinite(obj):
        bad.append(prefix or "<root>")
    return bad


def _bipartite_max_dist(our_pts: np.ndarray, ref_pts: np.ndarray) -> float:
    """Compute max Euclidean distance under optimal 1-to-1 assignment (n_our <= n_ref)."""
    if (
        our_pts.shape[0] == 0
        or ref_pts.shape[0] < our_pts.shape[0]
        or not bool(np.all(np.isfinite(our_pts)))
        or not bool(np.all(np.isfinite(ref_pts)))
    ):
        return math.inf
    diff = our_pts[:, None, :] - ref_pts[None, :, :]
    cost = np.hypot(diff[:, :, 0], diff[:, :, 1])
    row_ind, col_ind = linear_sum_assignment(cost)
    return float(np.max(cost[row_ind, col_ind]))


def verify(out_dir: pathlib.Path) -> tuple[bool, list[dict[str, Any]]]:
    t0 = time.perf_counter()
    checks: list[dict[str, Any]] = []
    summary_path = out_dir / "summary.json"
    npz_path = out_dir / "results.npz"

    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        res = dict(np.load(npz_path, allow_pickle=False))
        t1_rows = _load_csv(REF_DIR / "table1_sources.csv")
        t2_rows = _load_csv(REF_DIR / "table2_jet_breaks.csv")
        sed_rows = _load_csv(REF_DIR / "fig1_sed_points.csv")
        lc_rows = _load_csv(REF_DIR / "fig2_4u1543_lc.csv")
        f35_rows = _load_csv(REF_DIR / "fig3_to_5_vector_points.csv")
    except Exception as exc:  # noqa: BLE001
        _record(
            checks, "V00", "Artifact loading", False, f"Failed to load outputs/reference: {exc}"
        )
        _write_report(out_dir, False, checks, time.perf_counter() - t0)
        return False, checks

    t1_map = {r["source"]: r for r in t1_rows}

    # ------------------------------------------------------------------
    # V01: Exact Heinz & Sunyaev (2003) algebra, Eq. (6) factor-of-2 audit & beta inversion
    # ------------------------------------------------------------------
    try:
        th = summary["theory_scaling"]
        p_grid = np.linspace(2.0, 3.0, 201)
        a_grid = np.linspace(0.0, 0.5, 201)
        P, A = np.meshgrid(p_grid, a_grid)
        e8 = (6.0 / (17.0 - 8.0 * A)) * ((P + 6.0) / (P + 4.0))
        e9 = (-6.0 / (17.0 + 4.0 * A)) * ((P + 2.0) / (P + 4.0))
        e8_gen = (P + 6.0) / (2.0 * P + 13.0 - (P + 6.0) * A)
        e9_gen = -(P + 2.0) / (2.0 * P + 13.0 + (P + 2.0) * A)
        e10_mid, e10_hw = 0.5 * (e8.min() + e8.max()), 0.5 * (e8.max() - e8.min())
        e11_mid, e11_hw = 0.5 * (e9.min() + e9.max()), 0.5 * (e9.max() - e9.min())
        e10g_mid, e10g_hw = 0.5 * (e8_gen.min() + e8_gen.max()), 0.5 * (e8_gen.max() - e8_gen.min())
        e11g_mid, e11g_hw = 0.5 * (e9_gen.min() + e9_gen.max()), 0.5 * (e9_gen.max() - e9_gen.min())
        m_ex_p2, m_ex_p3 = 10.0 ** (1.0 / 3.0), 10.0 ** (5.0 / 14.0)
        m_ty_p2, m_ty_p3 = 10.0 ** (2.0 / 3.0), 10.0 ** (5.0 / 7.0)
        beta_ref = (8.0 / 0.05 - 17.0) / 12.0
        eq12_ind_mid = 0.5 * ((1.0 / 3.0) / e8.max() + (1.0 / 3.0) / e8.min())
        eq12_ind_hw = 0.5 * ((1.0 / 3.0) / e8.min() - (1.0 / 3.0) / e8.max())
        eff_ind_mid = 2.0 * eq12_ind_mid
        eff_ind_hw = 2.0 * eq12_ind_hw

        err_env = _safe_max(
            [
                _safe_abs_diff(th["eq10_const_m_mid"], e10_mid),
                _safe_abs_diff(th["eq10_const_m_hw"], e10_hw),
                _safe_abs_diff(th["eq11_const_mdot_exact_mid"], e11_mid),
                _safe_abs_diff(th["eq11_const_mdot_exact_hw"], e11_hw),
                _safe_abs_diff(th["eq11_const_mdot_eq6typo_mid"], 2.0 * e11_mid),
                _safe_abs_diff(th["eq11_const_mdot_eq6typo_hw"], 2.0 * e11_hw),
                _safe_abs_diff(th["eq10_hs03_general_mid"], e10g_mid),
                _safe_abs_diff(th["eq10_hs03_general_hw"], e10g_hw),
                _safe_abs_diff(th["eq11_hs03_general_mid"], e11g_mid),
                _safe_abs_diff(th["eq11_hs03_general_hw"], e11g_hw),
                _safe_abs_diff(th["eq12_indirect_mid"], eq12_ind_mid),
                _safe_abs_diff(th["eq12_indirect_hw"], eq12_ind_hw),
                _safe_abs_diff(th["eff_flow_indirect_mid"], eff_ind_mid),
                _safe_abs_diff(th["eff_flow_indirect_hw"], eff_ind_hw),
                _safe_abs_diff(th["eff_flow_direct_mid"], 1.25),
                _safe_abs_diff(th["eff_flow_direct_hw"], 1.0 / 6.0),
            ]
        )
        err_exact = _safe_max(
            [
                _safe_abs_diff(th["mass_scatter_3_30_exact_p2"], m_ex_p2),
                _safe_abs_diff(th["mass_scatter_3_30_exact_p3"], m_ex_p3),
                _safe_abs_diff(th["mass_scatter_3_30_eq6typo_p2"], m_ty_p2),
                _safe_abs_diff(th["mass_scatter_3_30_eq6typo_p3"], m_ty_p3),
                _safe_abs_diff(th["variable_eta_beta"], beta_ref),
                _safe_abs_diff(th["variable_eta_implied_lnu_lx"], 20.0 / 3.0),
                _safe_abs_diff(th["eff_flow_nub_lx_p2"], 2.0 / 3.0),
                _safe_abs_diff(th["disc_anchored_faz_nub_lx_p2"], 2.0 / 3.0),
                _safe_abs_diff(th["eq12_direct_riaf_lo"], 13.0 / 24.0),
                _safe_abs_diff(th["eq12_direct_riaf_hi"], 17.0 / 24.0),
                _safe_abs_diff(th["eq12_direct_riaf_mid"], 15.0 / 24.0),
            ]
        )
        ratio_eq6 = float(th["eq11_const_mdot_eq6typo_mid"]) / float(
            th["eq11_const_mdot_exact_mid"]
        )
        ok_v01 = (
            err_env < 1e-4
            and err_exact < 1e-12
            and math.isfinite(ratio_eq6)
            and abs(ratio_eq6 - 2.0) < 1e-12
        )
        _record(
            checks,
            "V01",
            "HS03 scaling algebra & Eq. (6) audit",
            ok_v01,
            f"err(env/exact)=({err_env:.2e}/{err_exact:.2e}), "
            f"Eq10={th['eq10_const_m_mid']:.4f}+/-{th['eq10_const_m_hw']:.4f} "
            f"(HS03-gen {th['eq10_hs03_general_mid']:.4f}+/-{th['eq10_hs03_general_hw']:.4f}), "
            f"Eq6/HS03={ratio_eq6:.6f}, beta={th['variable_eta_beta']:.3f}",
        )
    except Exception as exc:  # noqa: BLE001
        _record(checks, "V01", "HS03 scaling algebra & Eq. (6) audit", False, f"Error: {exc}")

    # ------------------------------------------------------------------
    # V02: First-principles equipartition B_eq, R_FAZ, gamma_char, closure & physical bounds
    # ------------------------------------------------------------------
    try:
        pop = summary["population"]
        det_t2 = [r for r in t2_rows if r["nub_limit"] == "det"]
        b_arr = np.asarray(res["det_b_eq_g"], dtype=np.float64)
        b_lo = np.asarray(res["det_b_eq_lo_g"], dtype=np.float64)
        b_hi = np.asarray(res["det_b_eq_hi_g"], dtype=np.float64)
        r_cm = np.asarray(res["det_r_faz_cm"], dtype=np.float64)
        r_rg = np.asarray(res["det_r_faz_rg"], dtype=np.float64)
        r_lo = np.asarray(res["det_r_faz_lo_cm"], dtype=np.float64)
        r_hi = np.asarray(res["det_r_faz_hi_cm"], dtype=np.float64)
        p_used = np.asarray(res["det_p_used"], dtype=np.float64)
        g_char = np.asarray(res["det_gamma_char"], dtype=np.float64)
        det_log_nub = np.asarray(res["det_log_nub"], dtype=np.float64)
        det_log_lnu = np.asarray(res["det_log_lnu"], dtype=np.float64)
        det_log_lx = np.asarray(res["det_log_lx_ledd"], dtype=np.float64)
        is_bh_raw = res["det_is_bh"]
        is_br_raw = res["det_is_bright"]
        det_ep = [str(s) for s in res["det_epoch_id"]]

        int_flags_ok = (
            np.issubdtype(is_bh_raw.dtype, np.integer)
            and np.issubdtype(is_br_raw.dtype, np.integer)
            and is_bh_raw.shape == (12,)
            and is_br_raw.shape == (12,)
        )
        rg_per_msun = 6.67430e-8 * 1.98847e33 / (js.C_CGS**2)
        b_errs: list[float] = []
        r_errs: list[float] = []
        rg_errs: list[float] = []
        g_errs: list[float] = []
        p_errs: list[float] = []
        coord_errs: list[float] = []
        tau_errs: list[float] = []
        flux_errs: list[float] = []
        meta_ok = (
            int_flags_ok and (det_ep == [r["epoch_id"] for r in det_t2]) and b_arr.shape == (12,)
        )

        if meta_ok:
            for i, row in enumerate(det_t2):
                d_kpc = float(t1_map[row["source"]]["d_kpc"])
                m_msun = float(t1_map[row["source"]]["m_msun"])
                ath_s = row["alpha_thin"].strip()
                p_exp = (
                    max(1.0 - 2.0 * float(ath_s), 1.5) if ath_s and ath_s.lower() != "nan" else 2.5
                )
                lnub_exp = float(row["log_nub_hz"])
                lnu_exp = float(row["l_nu_jet"])
                lx_exp = float(row["lx_ledd"])
                p_errs.append(_safe_abs_diff(p_used[i], p_exp))
                coord_errs.extend(
                    [
                        _safe_abs_diff(det_log_nub[i], lnub_exp),
                        _safe_abs_diff(det_log_lnu[i], math.log10(lnu_exp)),
                        _safe_abs_diff(det_log_lx[i], math.log10(lx_exp)),
                    ]
                )
                nu_b = 10.0**lnub_exp
                s_mjy = lnu_exp / (FOUR_PI_KPC2_MJY * d_kpc * d_kpc)
                base = js.equipartition_jet_base(
                    s_mjy, d_kpc, p_exp, nu_break_hz=nu_b, gamma_min=1.0, gamma_max=1.0e6, xi_eq=1.0
                )
                b_errs.append(_safe_rel_diff(b_arr[i], float(base.b_eq_g)))
                r_errs.append(_safe_rel_diff(r_cm[i], float(base.r_transverse_cm)))
                r_rg_exp = float(base.r_transverse_cm) / (rg_per_msun * m_msun)
                rg_errs.append(_safe_rel_diff(r_rg[i], r_rg_exp))
                g_errs.append(_safe_rel_diff(g_char[i], float(base.gamma_char_break)))

                # Independent Rybicki & Lightman (1979) optical-depth (tau_nu = 1) & flux closure
                b_v = float(b_arr[i])
                r_v = float(r_cm[i])
                y_int = (
                    math.log(1.0e6)
                    if abs(p_exp - 2.0) < 1e-12
                    else (1.0e6 ** (2.0 - p_exp) - 1.0) / (2.0 - p_exp)
                )
                k_e = (b_v * b_v / (8.0 * math.pi * js.M_E_CGS * js.C_CGS**2)) / y_int
                ang_j = (
                    0.5
                    * math.sqrt(math.pi)
                    * sp_gamma((p_exp + 5.0) / 4.0)
                    / sp_gamma((p_exp + 7.0) / 4.0)
                )
                ang_a = (
                    0.5
                    * math.sqrt(math.pi)
                    * sp_gamma((p_exp + 6.0) / 4.0)
                    / sp_gamma((p_exp + 8.0) / 4.0)
                )
                c_j = (
                    (
                        math.sqrt(3.0)
                        * js.E_CHARGE_ESU**3
                        / (4.0 * math.pi * js.M_E_CGS * js.C_CGS**2)
                    )
                    / (p_exp + 1.0)
                    * sp_gamma(p_exp / 4.0 + 19.0 / 12.0)
                    * sp_gamma(p_exp / 4.0 - 1.0 / 12.0)
                    * ang_j
                    * (2.0 * math.pi * js.M_E_CGS * js.C_CGS / (3.0 * js.E_CHARGE_ESU))
                    ** (-0.5 * (p_exp - 1.0))
                )
                c_a = (
                    (math.sqrt(3.0) * js.E_CHARGE_ESU**3 / (8.0 * math.pi * js.M_E_CGS))
                    * (3.0 * js.E_CHARGE_ESU / (2.0 * math.pi * js.M_E_CGS**3 * js.C_CGS**5))
                    ** (0.5 * p_exp)
                    * (js.M_E_CGS * js.C_CGS**2) ** (p_exp - 1.0)
                    * sp_gamma((3.0 * p_exp + 2.0) / 12.0)
                    * sp_gamma((3.0 * p_exp + 22.0) / 12.0)
                    * ang_a
                )
                j_nu = c_j * k_e * (b_v ** (0.5 * (p_exp + 1.0))) * (nu_b ** (-0.5 * (p_exp - 1.0)))
                alpha_nu = (
                    c_a * k_e * (b_v ** (0.5 * (p_exp + 2.0))) * (nu_b ** (-0.5 * (p_exp + 4.0)))
                )
                tau_b = alpha_nu * r_v
                d_cm = d_kpc * js.KPC_TO_CM
                s_pred_mjy = (
                    (j_nu / alpha_nu) * math.pi * (r_v * r_v) / (d_cm * d_cm) / js.MJY_TO_CGS
                )
                tau_errs.append(_safe_abs_diff(tau_b, 1.0))
                flux_errs.append(_safe_rel_diff(s_pred_mjy, s_mjy))
                meta_ok = (
                    meta_ok
                    and (int(is_bh_raw[i]) == (1 if row["kind"] == "BH" else 0))
                    and (int(is_br_raw[i]) == (1 if row["radio_track"] == "bright" else 0))
                )

        bh_mask = np.asarray(is_bh_raw, dtype=np.int64) == 1
        max_b_rel = _safe_max(b_errs)
        max_r_rel = _safe_max(r_errs)
        max_rg_rel = _safe_max(rg_errs)
        max_g_rel = _safe_max(g_errs)
        max_p_err = _safe_max(p_errs)
        max_coord_err = _safe_max(coord_errs)
        max_tau_err = _safe_max(tau_errs)
        max_flux_err = _safe_max(flux_errs)

        pop_eq_err = _safe_max(
            [
                _safe_abs_diff(pop["eq_b_exp_nu_p25"], 1.0),
                _safe_abs_diff(pop["eq_b_exp_lnu_p25"], -1.0 / 9.0),
                _safe_abs_diff(pop["eq_b_min_g"], float(np.min(b_arr[bh_mask]))),
                _safe_abs_diff(pop["eq_b_max_g"], float(np.max(b_arr[bh_mask]))),
                _safe_abs_diff(pop["eq_r_min_rg"], float(np.min(r_rg[bh_mask]))),
                _safe_abs_diff(pop["eq_r_max_rg"], float(np.max(r_rg[bh_mask]))),
            ]
        )
        mc_bounds_ok = bool(
            np.all(
                np.isfinite(b_lo)
                & np.isfinite(b_hi)
                & (b_lo > 0.0)
                & (b_lo < b_arr)
                & (b_arr < b_hi)
            )
            and np.all(
                np.isfinite(r_lo) & np.isfinite(r_hi) & (r_lo > 0.0) & (r_lo < r_cm) & (r_cm < r_hi)
            )
        )
        ok_v02 = (
            meta_ok
            and max_p_err < 1e-12
            and max_coord_err < 1e-12
            and max_b_rel < 1e-12
            and max_r_rel < 1e-12
            and max_rg_rel < 1e-12
            and max_g_rel < 1e-12
            and max_tau_err < 1e-12
            and max_flux_err < 1e-12
            and mc_bounds_ok
            and pop_eq_err < 1e-6
        )
        _record(
            checks,
            "V02",
            "First-principles equipartition B_eq, R_FAZ & closure",
            ok_v02,
            f"max_rel(B/R/Rg/g)=({max_b_rel:.1e}/{max_r_rel:.1e}/"
            f"{max_rg_rel:.1e}/{max_g_rel:.1e}), "
            f"closure(tau/S)=({max_tau_err:.1e}/{max_flux_err:.1e}), "
            f"mc_pos={mc_bounds_ok}, BH B_eq=[{pop['eq_b_min_g']:.0f}, {pop['eq_b_max_g']:.0f}] G",
        )
    except Exception as exc:  # noqa: BLE001
        _record(
            checks,
            "V02",
            "First-principles equipartition B_eq, R_FAZ & closure",
            False,
            f"Error: {exc}",
        )

    # ------------------------------------------------------------------
    # V03: Analytical broken power-law intersection, smooth limit (incl. nu_b) & NaN envelope
    # ------------------------------------------------------------------
    try:
        nu_b0, f_b0, a1_0, a2_0 = 4.2e13, 25.0, 0.28, -0.82
        nu_lo = np.array([1.4e9, 4.9e9, 8.5e9, 15.0e9])
        nu_hi = np.array([1.0e14, 1.8e14, 2.5e14, 5.0e14])
        f_lo = bps.fit_log_power_law(
            nu_lo, f_b0 * (nu_lo / nu_b0) ** a1_0, log10_flux_err_dex=np.full(4, 0.03)
        )
        f_hi = bps.fit_log_power_law(
            nu_hi, f_b0 * (nu_hi / nu_b0) ** a2_0, log10_flux_err_dex=np.full(4, 0.04)
        )
        inter = bps.intersect_power_law_branches(f_lo, f_hi, n_sigma=1.0)
        nu_err = _safe_rel_diff(inter.nu_break_hz, nu_b0)
        fl_err = _safe_rel_diff(inter.flux_break_mjy, f_b0)
        nu_grid = np.sort(np.append(np.geomspace(1e9, 1e15, 25), nu_b0))
        f_sharp = bps.broken_power_law_flux(nu_grid, nu_b0, f_b0, a1_0, a2_0, smoothness=None)
        f_s400 = bps.broken_power_law_flux(nu_grid, nu_b0, f_b0, a1_0, a2_0, smoothness=400.0)
        f_smax = bps.broken_power_law_flux(nu_grid, nu_b0, f_b0, a1_0, a2_0, smoothness=1.0e308)
        smooth_diff = float(np.max(np.abs(f_s400 / f_sharp - 1.0)))
        smooth_exact_peak = 1.0 - 2.0 ** (-1.0 / 400.0)
        extreme_s_diff = float(np.max(np.abs(f_smax / f_sharp - 1.0)))
        inter_2pt = bps.intersect_power_law_branches(
            bps.fit_log_power_law(nu_lo[:2], f_b0 * (nu_lo[:2] / nu_b0) ** a1_0),
            bps.fit_log_power_law(nu_hi[:2], f_b0 * (nu_hi[:2] / nu_b0) ** a2_0),
        )
        ok_v03 = (
            nu_err < 1e-12
            and fl_err < 1e-12
            and abs(smooth_diff - smooth_exact_peak) < 1e-9
            and extreme_s_diff < 1e-14
            and math.isnan(inter_2pt.log10_nu_min_env)
            and inter.log10_nu_min_env < inter.log10_nu_break_hz < inter.log10_nu_max_env
            and inter.log10_nu_err_gauss > 0.0
        )
        _record(
            checks,
            "V03",
            "Broken power-law intersection & smooth limit",
            ok_v03,
            f"nu_b_err={nu_err:.2e}, F_b_err={fl_err:.2e}, "
            f"smooth(s=400, incl nu_b)={smooth_diff:.6f} (exact {smooth_exact_peak:.6f}), "
            f"s=1e308 diff={extreme_s_diff:.1e}",
        )
    except Exception as exc:  # noqa: BLE001
        _record(
            checks, "V03", "Broken power-law intersection & smooth limit", False, f"Error: {exc}"
        )

    # ------------------------------------------------------------------
    # V04: Complete independent rebuild of ALL 9 Fig. 1 BHXB SED fits vs. Table 2
    # ------------------------------------------------------------------
    try:
        sf = summary["sed_fits"]
        req_sed_keys = {
            "xtej1118_00",
            "xtej1118_05",
            "4u1543_02",
            "xtej1550_00",
            "v404_89",
            "a0620_q",
            "v4641_03",
            "gs1354_97",
            "groj0422",
        }
        sed_keys_ok = req_sed_keys <= set(sf.keys())

        def _ep_xye(src: str, ep: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            sub = [r for r in sed_rows if r["source"] == src and r["epoch_tag"] == ep]
            x = np.array([float(r["log_nu_hz"]) for r in sub], dtype=np.float64)
            y = np.array([float(r["log_flux_mjy"]) for r in sub], dtype=np.float64)
            e = 0.5 * (
                np.array([float(r["err_lo_dex"]) for r in sub], dtype=np.float64)
                + np.array([float(r["err_hi_dex"]) for r in sub], dtype=np.float64)
            )
            return x, y, e

        def _fit_line_full(
            x: np.ndarray, y: np.ndarray, e: np.ndarray | None
        ) -> tuple[float, float, float, float, float]:
            if e is None:
                w = np.ones_like(x)
                weighted = False
            else:
                w = 1.0 / (e * e)
                weighted = True
            ws = float(np.sum(w))
            xm = float(np.sum(w * x) / ws)
            ym = float(np.sum(w * y) / ws)
            dx, dy = x - xm, y - ym
            sxx = float(np.sum(w * dx * dx))
            sl = float(np.sum(w * dx * dy) / sxx)
            if weighted:
                s2 = 1.0
            elif x.size > 2:
                s2 = float(np.sum(w * (dy - sl * dx) ** 2)) / float(x.size - 2)
            else:
                s2 = math.nan
            a_err = math.sqrt(s2 / ws) if math.isfinite(s2) else math.nan
            sl_err = math.sqrt(s2 / sxx) if math.isfinite(s2) else math.nan
            return sl, sl_err, ym, a_err, xm

        def _fit_line(
            x: np.ndarray, y: np.ndarray, e: np.ndarray | None
        ) -> tuple[float, float, float]:
            sl, sl_err, ym, _, xm = _fit_line_full(x, y, e)
            return sl, sl_err, ym - sl * xm

        def _line_inter(
            x1: np.ndarray,
            y1: np.ndarray,
            e1: np.ndarray | None,
            x2: np.ndarray,
            y2: np.ndarray,
            e2: np.ndarray | None,
        ) -> tuple[float, float, float, float]:
            m1, _, b1 = _fit_line(x1, y1, e1)
            m2, _, b2 = _fit_line(x2, y2, e2)
            xb = float((b2 - b1) / (m1 - m2))
            yb = float(b1 + m1 * xb)
            return m1, m2, xb, yb

        def _corner_env(
            x1: np.ndarray,
            y1: np.ndarray,
            e1: np.ndarray | None,
            x2: np.ndarray,
            y2: np.ndarray,
            e2: np.ndarray | None,
        ) -> tuple[float, float, float, float]:
            m1, dm1, a1, da1, xr1 = _fit_line_full(x1, y1, e1)
            m2, dm2, a2, da2, xr2 = _fit_line_full(x2, y2, e2)
            xs_c, ys_c = [], []
            for sa1 in (-1.0, 1.0):
                for sm1 in (-1.0, 1.0):
                    for sa2 in (-1.0, 1.0):
                        for sm2 in (-1.0, 1.0):
                            c1, sl1 = a1 + sa1 * da1, m1 + sm1 * dm1
                            c2, sl2 = a2 + sa2 * da2, m2 + sm2 * dm2
                            xc = ((c2 - sl2 * xr2) - (c1 - sl1 * xr1)) / (sl1 - sl2)
                            yc = c1 + sl1 * (xc - xr1)
                            xs_c.append(xc)
                            ys_c.append(yc)
            return min(xs_c), max(xs_c), min(ys_c), max(ys_c)

        # Rebuild ALL 9 SED entries directly from fig1_sed_points.csv
        x0, y0, e0 = _ep_xye("XTE J1118+480", "hard_2000_51649")
        j11_a1, j11_a2, j11_xb, j11_yb = _line_inter(
            x0[x0 < 11],
            y0[x0 < 11],
            e0[x0 < 11],
            x0[(x0 > 13.7) & (x0 < 14.48)],
            y0[(x0 > 13.7) & (x0 < 14.48)],
            e0[(x0 > 13.7) & (x0 < 14.48)],
        )
        j11_env = _corner_env(
            x0[x0 < 11],
            y0[x0 < 11],
            e0[x0 < 11],
            x0[(x0 > 13.7) & (x0 < 14.48)],
            y0[(x0 > 13.7) & (x0 < 14.48)],
            e0[(x0 > 13.7) & (x0 < 14.48)],
        )
        x5, y5, e5 = _ep_xye("XTE J1118+480", "hard_2005_53386")
        j11_05_a1, j11_05_a1e, _ = _fit_line(x5[x5 < 11], y5[x5 < 11], e5[x5 < 11])

        x4, y4, e4 = _ep_xye("4U 1543-47", "hard_52490")
        u4_a1, u4_a2, u4_xb, u4_yb = _line_inter(
            x4[x4 < 11], y4[x4 < 11], e4[x4 < 11], x4[x4 > 13], y4[x4 > 13], None
        )
        u4_env = _corner_env(x4[x4 < 11], y4[x4 < 11], e4[x4 < 11], x4[x4 > 13], y4[x4 > 13], None)
        x15, y15, e15 = _ep_xye("XTE J1550-564", "hard_51697")
        j15_a1, j15_a2w, j15_xb, j15_yb = _line_inter(
            x15[x15 < 11],
            y15[x15 < 11],
            e15[x15 < 11],
            x15[x15 > 13],
            y15[x15 > 13],
            e15[x15 > 13],
        )
        j15_env = _corner_env(
            x15[x15 < 11],
            y15[x15 < 11],
            e15[x15 < 11],
            x15[x15 > 13],
            y15[x15 > 13],
            e15[x15 > 13],
        )
        _, j15_a2o, j15_xb_ols, _ = _line_inter(
            x15[x15 < 11], y15[x15 < 11], e15[x15 < 11], x15[x15 > 13], y15[x15 > 13], None
        )

        xv, yv, ev = _ep_xye("V404 Cyg", "hard_47728")
        v4_ar, v4_ao, v4_xb_noir, _ = _line_inter(
            xv[xv < 11], yv[xv < 11], ev[xv < 11], xv[xv > 14.23], yv[xv > 14.23], ev[xv > 14.23]
        )
        v4_air, _, v4_xb, v4_yb = _line_inter(
            xv[(xv > 13) & (xv < 14.3)],
            yv[(xv > 13) & (xv < 14.3)],
            ev[(xv > 13) & (xv < 14.3)],
            xv[xv > 14.23],
            yv[xv > 14.23],
            ev[xv > 14.23],
        )
        v4_env = _corner_env(
            xv[(xv > 13) & (xv < 14.3)],
            yv[(xv > 13) & (xv < 14.3)],
            ev[(xv > 13) & (xv < 14.3)],
            xv[xv > 14.23],
            yv[xv > 14.23],
            ev[xv > 14.23],
        )
        # Independent central finite-difference verification of V404 shared-H-band joint covariance
        m_io = xv > 13.0
        x_io, y_io, e_io = xv[m_io], yv[m_io], ev[m_io]
        m_ir_sub = x_io < 14.3
        m_op_sub = x_io > 14.23
        var_xb_fd = 0.0
        var_yb_fd = 0.0
        eps_fd = 1.0e-6
        for k in range(x_io.size):
            yp = y_io.copy()
            ym = y_io.copy()
            yp[k] += eps_fd
            ym[k] -= eps_fd
            _, _, xbp, ybp = _line_inter(
                x_io[m_ir_sub],
                yp[m_ir_sub],
                e_io[m_ir_sub],
                x_io[m_op_sub],
                yp[m_op_sub],
                e_io[m_op_sub],
            )
            _, _, xbm, ybm = _line_inter(
                x_io[m_ir_sub],
                ym[m_ir_sub],
                e_io[m_ir_sub],
                x_io[m_op_sub],
                ym[m_op_sub],
                e_io[m_op_sub],
            )
            var_xb_fd += (((xbp - xbm) / (2.0 * eps_fd)) * e_io[k]) ** 2
            var_yb_fd += (((ybp - ybm) / (2.0 * eps_fd)) * e_io[k]) ** 2
        v4_sx_joint_fd = math.sqrt(var_xb_fd)
        v4_sy_joint_fd = math.sqrt(var_yb_fd)

        xa, ya, _ = _ep_xye("A0620-00", "quiescence")
        a06_a1, a06_a1e, _ = _fit_line(xa[xa < 14.0], ya[xa < 14.0], None)

        x46, y46, _ = _ep_xye("V4641 Sgr", "hard_52857")
        v46_ar, _, _ = _fit_line(x46[x46 < 11], y46[x46 < 11], None)
        v46_ao, _, _ = _fit_line(x46[x46 > 13], y46[x46 > 13], None)
        v46_all, _, _ = _fit_line(x46, y46, None)
        v46_ll = float(np.min(x46[x46 > 13]))

        xg, yg, _ = _ep_xye("GS 1354-64", "hard_50772")
        gs_ar, gs_are, _ = _fit_line(xg[xg < 11], yg[xg < 11], None)
        gs_ll = float(np.min(xg[xg > 13]))

        x04o, y04o, _ = _ep_xye("GRO J0422+32", "hard_48874")
        gro_out_a, _, _ = _fit_line(x04o[x04o < 14.0], y04o[x04o < 14.0], None)
        xgq, ygq, _ = _ep_xye("GRO J0422+32", "quiescence")
        idx_8 = int(np.argmin(np.abs(xgq - 13.574)))
        gro_amin = float((ygq[idx_8] - ygq[0]) / (xgq[idx_8] - xgq[0]))
        gro_xb_min = float(((ygq[idx_8] + 0.4 * xgq[idx_8]) - (ygq[0] - 0.5 * xgq[0])) / 0.9)
        gro_xb_steep = float(((ygq[idx_8] + 1.0 * xgq[idx_8]) - (ygq[0] - 0.5 * xgq[0])) / 1.5)
        gro_xb_max = float(xgq[idx_8])
        gro_xb_mid = 0.5 * (gro_xb_min + gro_xb_max)
        gro_xb_hw = 0.5 * (gro_xb_max - gro_xb_min)
        gro_fb_max = float(ygq[0] + 0.5 * (gro_xb_steep - xgq[0]))

        rebuild_err = (
            _safe_max(
                [
                    _safe_abs_diff(sf["xtej1118_00"]["alpha_thick"], j11_a1),
                    _safe_abs_diff(sf["xtej1118_00"]["alpha_thin"], j11_a2),
                    _safe_abs_diff(sf["xtej1118_00"]["log_nub"], j11_xb),
                    _safe_abs_diff(sf["xtej1118_00"]["log_nub_env_lo"], j11_env[0]),
                    _safe_abs_diff(sf["xtej1118_00"]["log_nub_env_hi"], j11_env[1]),
                    _safe_abs_diff(sf["xtej1118_00"]["log_fb_mjy"], j11_yb),
                    _safe_abs_diff(sf["xtej1118_00"]["log_fb_env_lo"], j11_env[2]),
                    _safe_abs_diff(sf["xtej1118_00"]["log_fb_env_hi"], j11_env[3]),
                    _safe_abs_diff(sf["xtej1118_05"]["alpha_thick"], j11_05_a1),
                    _safe_abs_diff(sf["xtej1118_05"]["alpha_thick_err"], j11_05_a1e),
                    _safe_abs_diff(sf["4u1543_02"]["alpha_thick"], u4_a1),
                    _safe_abs_diff(sf["4u1543_02"]["alpha_thin"], u4_a2),
                    _safe_abs_diff(sf["4u1543_02"]["log_nub"], u4_xb),
                    _safe_abs_diff(sf["4u1543_02"]["log_nub_env_lo"], u4_env[0]),
                    _safe_abs_diff(sf["4u1543_02"]["log_nub_env_hi"], u4_env[1]),
                    _safe_abs_diff(sf["4u1543_02"]["log_fb_mjy"], u4_yb),
                    _safe_abs_diff(sf["4u1543_02"]["log_fb_env_lo"], u4_env[2]),
                    _safe_abs_diff(sf["4u1543_02"]["log_fb_env_hi"], u4_env[3]),
                    _safe_abs_diff(sf["xtej1550_00"]["alpha_thick"], j15_a1),
                    _safe_abs_diff(sf["xtej1550_00"]["alpha_thin_wls"], j15_a2w),
                    _safe_abs_diff(sf["xtej1550_00"]["alpha_thin"], j15_a2o),
                    _safe_abs_diff(sf["xtej1550_00"]["log_nub"], j15_xb),
                    _safe_abs_diff(sf["xtej1550_00"]["log_nub_env_lo"], j15_env[0]),
                    _safe_abs_diff(sf["xtej1550_00"]["log_nub_env_hi"], j15_env[1]),
                    _safe_abs_diff(sf["xtej1550_00"]["log_nub_ols"], j15_xb_ols),
                    _safe_abs_diff(sf["xtej1550_00"]["log_fb_mjy"], j15_yb),
                    _safe_abs_diff(sf["v404_89"]["alpha_radio"], v4_ar),
                    _safe_abs_diff(sf["v404_89"]["alpha_ir_flat"], v4_air),
                    _safe_abs_diff(sf["v404_89"]["alpha_thin"], v4_ao),
                    _safe_abs_diff(sf["v404_89"]["log_nub"], v4_xb),
                    _safe_abs_diff(sf["v404_89"]["log_nub_env_lo"], v4_env[0]),
                    _safe_abs_diff(sf["v404_89"]["log_nub_env_hi"], v4_env[1]),
                    _safe_abs_diff(sf["v404_89"]["log_fb_mjy"], v4_yb),
                    _safe_abs_diff(sf["v404_89"]["log_nub_no_ir_interp"], v4_xb_noir),
                    _safe_abs_diff(sf["v404_89"]["curvature_shift_dex"], v4_xb - v4_xb_noir),
                    _safe_abs_diff(sf["v404_89"]["log_nub_err_gauss"], v4_sx_joint_fd),
                    _safe_abs_diff(sf["v404_89"]["log_fb_err_gauss"], v4_sy_joint_fd),
                    _safe_abs_diff(sf["a0620_q"]["alpha_thick"], a06_a1),
                    _safe_abs_diff(sf["a0620_q"]["alpha_thick_err"], a06_a1e),
                    _safe_abs_diff(sf["v4641_03"]["alpha_radio"], v46_ar),
                    _safe_abs_diff(sf["v4641_03"]["alpha_opt"], v46_ao),
                    _safe_abs_diff(sf["v4641_03"]["alpha_rad_to_opt"], v46_all),
                    _safe_abs_diff(sf["v4641_03"]["log_nub_lower_hz"], v46_ll),
                    _safe_abs_diff(sf["gs1354_97"]["alpha_radio"], gs_ar),
                    _safe_abs_diff(sf["gs1354_97"]["alpha_radio_err"], gs_are),
                    _safe_abs_diff(sf["gs1354_97"]["log_nub_lower_hz"], gs_ll),
                    _safe_abs_diff(sf["groj0422"]["outburst_alpha_rad_mir"], gro_out_a),
                    _safe_abs_diff(sf["groj0422"]["quies_alpha_thick_min"], gro_amin),
                    _safe_abs_diff(sf["groj0422"]["quies_log_nub_min"], gro_xb_min),
                    _safe_abs_diff(sf["groj0422"]["quies_log_nub_steep"], gro_xb_steep),
                    _safe_abs_diff(sf["groj0422"]["quies_log_nub_max"], gro_xb_max),
                    _safe_abs_diff(sf["groj0422"]["quies_log_nub_mid"], gro_xb_mid),
                    _safe_abs_diff(sf["groj0422"]["quies_log_nub_halfwidth"], gro_xb_hw),
                    _safe_abs_diff(sf["groj0422"]["quies_log_fb_max_mjy"], gro_fb_max),
                ]
            )
            if sed_keys_ok
            else math.inf
        )
        max_paper_dx = max(
            abs(j11_xb - 13.43), abs(u4_xb - 13.98), abs(j15_xb - 13.68), abs(v4_xb - 14.26)
        )
        env_bracket_ok = all(
            float(sf[k]["log_nub_env_lo"])
            < float(sf[k]["log_nub"])
            < float(sf[k]["log_nub_env_hi"])
            for k in ("xtej1118_00", "4u1543_02", "xtej1550_00", "v404_89")
        )
        ok_v04 = (
            sed_keys_ok
            and env_bracket_ok
            and rebuild_err < 1e-8
            and max_paper_dx < 0.08
            and abs(gro_xb_mid - 12.94) < 0.01
            and abs(gro_xb_hw - 0.63) < 0.01
            and abs(a06_a1 - 0.19) < 0.015
            and abs(v46_ar - (-0.16)) < 0.015
            and 0.30 < (v4_xb - v4_xb_noir) < 0.80
        )
        _record(
            checks,
            "V04",
            "Individual BHXB Fig. 1 SED fits vs. Table 2 (all 9 entries)",
            ok_v04,
            f"all-9 rebuild_err={rebuild_err:.2e}, max|dlog_nub|={max_paper_dx:.3f} dex, "
            f"GRO={gro_xb_mid:.3f}+/-{gro_xb_hw:.3f}, V404 sigma_joint={v4_sx_joint_fd:.4f}",
        )
    except Exception as exc:  # noqa: BLE001
        _record(
            checks, "V04", "Individual BHXB Fig. 1 SED fits vs. Table 2", False, f"Error: {exc}"
        )

    # ------------------------------------------------------------------
    # V05: 4U 1543-47 soft-state disc subtraction independently rebuilt from fig2_4u1543_lc.csv
    # ------------------------------------------------------------------
    try:
        ds = summary["disc_subtraction_4u1543"]
        bands = ["B", "V", "I", "J", "K"]
        paper_disc = {"B": 0.76, "V": 0.72, "I": 0.58, "J": 0.35, "K": 0.17}
        lc_by_band: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for b in (*bands, "K_soft"):
            sub = [(float(r["mjd"]), float(r["mag"])) for r in lc_rows if r["band"] == b]
            arr = np.asarray(sub, dtype=np.float64)
            order = np.argsort(arr[:, 0])
            lc_by_band[b] = (arr[order, 0], arr[order, 1])
        t_ks, m_ks = lc_by_band["K_soft"]
        t_min, t_max = float(t_ks.min()), float(t_ks.max())

        reb_fracs, reb_taus, reb_mext, reb_mobs = [], [], [], []
        json_errs: list[float] = []
        for b in bands:
            t_all, m_all = lc_by_band[b]
            if b == "K":
                tf, mf = t_ks, m_ks
            else:
                msk = (t_all >= t_min - 0.5) & (t_all <= t_max + 0.5)
                tf, mf = t_all[msk], m_all[msk]
            k_slope, intercept = np.polyfit(tf, mf, 1)
            m_ext = float(intercept + k_slope * 52490.0)
            m_obs = float(m_all[int(np.argmin(np.abs(t_all - 52490.0)))])
            f_disc = 10.0 ** (-0.4 * (m_ext - m_obs))
            tau_d = 2.5 / (float(k_slope) * math.log(10.0))
            reb_fracs.append(f_disc)
            reb_taus.append(tau_d)
            reb_mext.append(m_ext)
            reb_mobs.append(m_obs)
            json_errs.extend(
                [
                    _safe_abs_diff(ds[b]["disc_fraction"], f_disc),
                    _safe_abs_diff(ds[b]["excess_fraction"], 1.0 - f_disc),
                    _safe_abs_diff(ds[b]["tau_days"], tau_d),
                    _safe_abs_diff(ds[b]["decay_rate_mag_day"], float(k_slope)),
                    _safe_abs_diff(ds[b]["mag_disc_extrap"], m_ext),
                    _safe_abs_diff(ds[b]["mag_obs"], m_obs),
                    _safe_abs_diff(ds[b]["n_soft"], float(tf.size)),
                ]
            )

        bands_order_ok = [str(s) for s in res["lc_4u1543_bands"]] == bands
        reb_err = _safe_max(
            json_errs
            + [
                _safe_array_max_abs(
                    np.asarray(res["lc_4u1543_disc_frac"], dtype=np.float64), np.array(reb_fracs)
                ),
                _safe_array_max_abs(
                    np.asarray(res["lc_4u1543_tau_days"], dtype=np.float64), np.array(reb_taus)
                ),
                _safe_array_max_abs(
                    np.asarray(res["lc_4u1543_mag_extrap"], dtype=np.float64), np.array(reb_mext)
                ),
                _safe_array_max_abs(
                    np.asarray(res["lc_4u1543_mag_obs"], dtype=np.float64), np.array(reb_mobs)
                ),
            ]
        )
        max_abs_diff = max(abs(f - paper_disc[b]) for f, b in zip(reb_fracs, bands))
        mono_dec = all(reb_fracs[i] > reb_fracs[i + 1] for i in range(4))
        ok_v05 = (
            bands_order_ok
            and reb_err < 1e-10
            and mono_dec
            and max_abs_diff < 0.09
            and all(25.0 < t < 60.0 for t in reb_taus)
        )
        _record(
            checks,
            "V05",
            "4U 1543-47 soft-state exponential disc subtraction",
            ok_v05,
            f"bands_ok={bands_order_ok}, rebuild_err={reb_err:.2e}, "
            f"disc(B..K)=({', '.join(f'{v*100:.1f}%' for v in reb_fracs)}) "
            f"vs paper (76%,72%,58%,35%,17%), max_diff={max_abs_diff*100:.1f} pp",
        )
    except Exception as exc:  # noqa: BLE001
        _record(
            checks,
            "V05",
            "4U 1543-47 soft-state exponential disc subtraction",
            False,
            f"Error: {exc}",
        )

    # ------------------------------------------------------------------
    # V06: All empirical regressions (slopes, errs, intercepts, pivots, RMS, crossover)
    # ------------------------------------------------------------------
    try:
        pop = summary["population"]
        bh_det = [r for r in t2_rows if r["kind"] == "BH" and r["nub_limit"] == "det"]
        bh_15 = [
            r
            for r in t2_rows
            if r["kind"] == "BH"
            and r["l_nu_limit"] == "det"
            and r["l_nu_jet"].strip().lower() != "nan"
        ]
        bh_br = [r for r in bh_det if r["radio_track"] == "bright"]
        bh_fa = [r for r in bh_det if r["radio_track"] == "faint"]

        def _ols_full(xv: np.ndarray, yv: np.ndarray) -> tuple[float, float, float, float, float]:
            xm, ym = float(np.mean(xv)), float(np.mean(yv))
            dx, dy = xv - xm, yv - ym
            sxx = float(np.sum(dx * dx))
            sl = float(np.sum(dx * dy) / sxx)
            resid = dy - sl * dx
            s2 = float(np.sum(resid * resid)) / float(xv.size - 2)
            return sl, math.sqrt(s2 / sxx), ym, xm, float(np.sqrt(np.mean(resid * resid)))

        r13 = _ols_full(
            np.array([math.log10(float(r["l_nu_jet"])) for r in bh_det]),
            np.array([float(r["log_nub_hz"]) for r in bh_det]),
        )
        r3r = _ols_full(
            np.array([math.log10(float(r["lx_ledd"])) for r in bh_det]),
            np.array([float(r["log_nub_hz"]) for r in bh_det]),
        )
        r4a = _ols_full(
            np.array([math.log10(float(r["lx_ledd"])) for r in bh_15]),
            np.array([math.log10(float(r["l_nu_jet"])) for r in bh_15]),
        )
        r4b = _ols_full(
            np.array(
                [
                    math.log10(
                        float(r["lx_ledd"]) * C_EDD_PAPER * float(t1_map[r["source"]]["m_msun"])
                    )
                    for r in bh_br
                ]
            ),
            np.array([float(r["log_nub_hz"]) + math.log10(float(r["l_nu_jet"])) for r in bh_br]),
        )
        r4b_ph = _ols_full(
            np.array(
                [
                    math.log10(
                        float(r["lx_ledd"])
                        * sij.C_EDD_PURE_H_ERG_S
                        * float(t1_map[r["source"]]["m_msun"])
                    )
                    for r in bh_br
                ]
            ),
            np.array([float(r["log_nub_hz"]) + math.log10(float(r["l_nu_jet"])) for r in bh_br]),
        )
        cross_ref = (r4b[2] - r4b[0] * r4b[3]) / (1.0 - r4b[0])
        rebuilt_err = _safe_max(
            [
                _safe_abs_diff(pop["n_bh_det"], float(len(bh_det))),
                _safe_abs_diff(pop["n_bh_all_lnu"], float(len(bh_15))),
                _safe_abs_diff(pop["n_bh_bright_det"], float(len(bh_br))),
                _safe_abs_diff(pop["n_bh_faint_det"], float(len(bh_fa))),
                _safe_abs_diff(pop["eq13_slope"], r13[0]),
                _safe_abs_diff(pop["eq13_slope_err"], r13[1]),
                _safe_abs_diff(pop["eq13_intercept"], r13[2]),
                _safe_abs_diff(pop["eq13_x_pivot"], r13[3]),
                _safe_abs_diff(pop["eq13_rms_dex"], r13[4]),
                _safe_abs_diff(pop["fig3r_slope"], r3r[0]),
                _safe_abs_diff(pop["fig3r_slope_err"], r3r[1]),
                _safe_abs_diff(pop["fig4a_slope"], r4a[0]),
                _safe_abs_diff(pop["fig4a_slope_err"], r4a[1]),
                _safe_abs_diff(pop["fig4a_intercept"], r4a[2]),
                _safe_abs_diff(pop["fig4a_x_pivot"], r4a[3]),
                _safe_abs_diff(pop["fig4a_rms_dex"], r4a[4]),
                _safe_abs_diff(pop["fig4b_bright_slope"], r4b[0]),
                _safe_abs_diff(pop["fig4b_bright_slope_err"], r4b[1]),
                _safe_abs_diff(pop["fig4b_bright_intercept"], r4b[2]),
                _safe_abs_diff(pop["fig4b_bright_x_pivot"], r4b[3]),
                _safe_abs_diff(pop["fig4b_bright_rms_dex"], r4b[4]),
                _safe_abs_diff(pop["fig4b_bright_pure_h_slope"], r4b_ph[0]),
                _safe_abs_diff(pop["fig4b_bright_log_lx_crossover"], cross_ref),
            ]
        )
        ok_v06 = (
            rebuilt_err < 1e-12
            and abs(r13[0] - 0.05) < 0.01
            and abs(r13[1] - 0.11) < 0.01
            and abs(r4a[0] - 0.56) < 0.01
            and abs(r4a[1] - 0.05) < 0.01
            and abs(r4b[0] - 0.53) < 0.01
            and abs(r4b[1] - 0.01) < 0.005
            and 32.7 < cross_ref < 33.3
        )
        _record(
            checks,
            "V06",
            "Empirical power-law regressions (Eq. 13, Fig. 4a, Fig. 4b)",
            ok_v06,
            f"rebuilt_err={rebuilt_err:.2e}, "
            f"Eq13={r13[0]:.3f}+/-{r13[1]:.3f}, Fig4a={r4a[0]:.3f}+/-{r4a[1]:.3f}, "
            f"Fig4b={r4b[0]:.3f}+/-{r4b[1]:.3f}, cross=10^{cross_ref:.2f}",
        )
    except Exception as exc:  # noqa: BLE001
        _record(checks, "V06", "Empirical power-law regressions", False, f"Error: {exc}")

    # ------------------------------------------------------------------
    # V07: Doubly-censored Kendall tau_K (point, MC mean & permutation p rebuilt from Table 2)
    # ------------------------------------------------------------------
    try:
        pop = summary["population"]
        cfg = summary["config"]
        lim_map = {"det": 0, "upper": -1, "lower": 1}
        bh_15 = [
            r
            for r in t2_rows
            if r["kind"] == "BH"
            and r["l_nu_limit"] == "det"
            and r["l_nu_jet"].strip().lower() != "nan"
        ]
        exp_ep15 = [r["epoch_id"] for r in bh_15]
        exp_lnu15 = np.array([math.log10(float(r["l_nu_jet"])) for r in bh_15], dtype=np.float64)
        exp_lnu15_e = np.array(
            [float(r["l_nu_jet_err"]) / (float(r["l_nu_jet"]) * math.log(10.0)) for r in bh_15],
            dtype=np.float64,
        )
        exp_lx15 = np.array([math.log10(float(r["lx_ledd"])) for r in bh_15], dtype=np.float64)
        exp_lx15_e = np.array(
            [float(r["lx_ledd_err"]) / (float(r["lx_ledd"]) * math.log(10.0)) for r in bh_15],
            dtype=np.float64,
        )
        exp_nb15 = np.array([float(r["log_nub_hz"]) for r in bh_15], dtype=np.float64)
        exp_nb15_e = np.array(
            [
                0.0 if r["log_nub_err"].strip().lower() in {"", "nan"} else float(r["log_nub_err"])
                for r in bh_15
            ],
            dtype=np.float64,
        )
        exp_yc15 = np.array([lim_map[r["nub_limit"]] for r in bh_15], dtype=np.int64)

        yc_raw = res["bh15_nub_cens"]
        cens_dtype_ok = (
            np.issubdtype(yc_raw.dtype, np.integer)
            and yc_raw.shape == exp_yc15.shape
            and np.array_equal(yc_raw, exp_yc15)
        )
        npz_align_err = _safe_max(
            [
                _safe_array_max_abs(np.asarray(res["bh15_log_lnu"], dtype=np.float64), exp_lnu15),
                _safe_array_max_abs(
                    np.asarray(res["bh15_log_lnu_err"], dtype=np.float64), exp_lnu15_e
                ),
                _safe_array_max_abs(
                    np.asarray(res["bh15_log_lx_ledd"], dtype=np.float64), exp_lx15
                ),
                _safe_array_max_abs(
                    np.asarray(res["bh15_log_lx_ledd_err"], dtype=np.float64), exp_lx15_e
                ),
                _safe_array_max_abs(np.asarray(res["bh15_log_nub"], dtype=np.float64), exp_nb15),
                _safe_array_max_abs(
                    np.asarray(res["bh15_log_nub_err"], dtype=np.float64), exp_nb15_e
                ),
            ]
        )
        errs_nonneg = bool(
            np.all(np.asarray(res["bh15_log_lnu_err"], dtype=np.float64) > 0.0)
            and np.all(np.asarray(res["bh15_log_lx_ledd_err"], dtype=np.float64) > 0.0)
            and np.all(np.asarray(res["bh15_log_nub_err"], dtype=np.float64) >= 0.0)
        )
        ep_ok = [str(s) for s in res["bh15_epoch_id"]] == exp_ep15

        # Independently rebuild ALL 3 point, MC mean, and permutation p-values from Table 2
        n_mc_t = int(cfg["n_mc_tau"])
        n_perm_t = int(cfg["n_perm_tau"])
        z15 = np.zeros(len(bh_15), dtype=np.int64)
        k1 = cs.censored_kendall_permutation(
            exp_lnu15,
            exp_nb15,
            x_cens=z15,
            y_cens=exp_yc15,
            x_err=(exp_lnu15_e, exp_lnu15_e),
            y_err=(exp_nb15_e, exp_nb15_e),
            n_mc=n_mc_t,
            n_perm=n_perm_t,
            seed=201,
        )
        k2 = cs.censored_kendall_permutation(
            exp_lx15,
            exp_nb15,
            x_cens=z15,
            y_cens=exp_yc15,
            x_err=(exp_lx15_e, exp_lx15_e),
            y_err=(exp_nb15_e, exp_nb15_e),
            n_mc=n_mc_t,
            n_perm=n_perm_t,
            seed=202,
        )
        k3 = cs.censored_kendall_permutation(
            exp_lx15,
            exp_lnu15,
            x_cens=z15,
            y_cens=z15,
            x_err=(exp_lx15_e, exp_lx15_e),
            y_err=(exp_lnu15_e, exp_lnu15_e),
            n_mc=n_mc_t,
            n_perm=n_perm_t,
            seed=203,
        )
        err_tau = _safe_max(
            [
                _safe_abs_diff(pop["tau_nub_lnu_point"], k1.tau_point),
                _safe_abs_diff(pop["tau_nub_lnu_mean"], k1.tau_mean),
                _safe_abs_diff(pop["tau_nub_lnu_p"], k1.p_value_plus1),
                _safe_abs_diff(pop["tau_nub_lnu_n_inf"], float(k1.n_inf)),
                _safe_abs_diff(pop["tau_nub_lx_point"], k2.tau_point),
                _safe_abs_diff(pop["tau_nub_lx_mean"], k2.tau_mean),
                _safe_abs_diff(pop["tau_nub_lx_p"], k2.p_value_plus1),
                _safe_abs_diff(pop["tau_lnu_lx_point"], k3.tau_point),
                _safe_abs_diff(pop["tau_lnu_lx_mean"], k3.tau_mean),
                _safe_abs_diff(pop["tau_lnu_lx_p"], k3.p_value_plus1),
            ]
        )
        ok_v07 = (
            ep_ok
            and cens_dtype_ok
            and errs_nonneg
            and npz_align_err < 1e-12
            and err_tau < 1e-12
            and k1.n_inf >= 70
            and k1.p_value_plus1 > 0.05
            and k2.p_value_plus1 > 0.05
            and k3.p_value_plus1 < 0.01
            and k3.tau_point > 0.65
        )
        _record(
            checks,
            "V07",
            "Doubly-censored Kendall tau_K (15 epochs / 11 BHs)",
            ok_v07,
            f"align={npz_align_err:.1e}, mc_perm_err={err_tau:.1e}, "
            f"tau(nub,Lnu)={k1.tau_point:+.3f}/{k1.tau_mean:+.3f} (p={k1.p_value_plus1:.3f}), "
            f"tau(nub,Lx)={k2.tau_point:+.3f}/{k2.tau_mean:+.3f} (p={k2.p_value_plus1:.3f}), "
            f"tau(Lnu,Lx)={k3.tau_point:+.3f}/{k3.tau_mean:+.3f} (p={k3.p_value_plus1:.4f})",
        )
    except Exception as exc:  # noqa: BLE001
        _record(checks, "V07", "Doubly-censored Kendall tau_K", False, f"Error: {exc}")

    # ------------------------------------------------------------------
    # V08: External Fig. 4b 1-to-1 vector audit (L_Edd = 1.38e38 M_BH) & GRO J0422
    # ------------------------------------------------------------------
    try:
        pop = summary["population"]
        f4l = [r for r in f35_rows if r["panel"] == "fig4_lower"]
        det_t2 = [r for r in t2_rows if r["nub_limit"] == "det"]
        br_rows = [r for r in det_t2 if r["kind"] == "BH" and r["radio_track"] == "bright"]
        fa_rows = [r for r in det_t2 if r["kind"] == "BH" and r["radio_track"] == "faint"]
        ns_rows = [r for r in det_t2 if r["kind"] == "NS"]

        def _xy4b(rows: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray]:
            xs = np.array(
                [
                    math.log10(
                        float(r["lx_ledd"]) * C_EDD_PAPER * float(t1_map[r["source"]]["m_msun"])
                    )
                    for r in rows
                ],
                dtype=np.float64,
            )
            ys = np.array(
                [float(r["log_nub_hz"]) + math.log10(float(r["l_nu_jet"])) for r in rows],
                dtype=np.float64,
            )
            return xs, ys

        xb_ref, yb_ref = _xy4b(br_rows)
        xf_ref, yf_ref = _xy4b(fa_rows)
        xn_ref, yn_ref = _xy4b(ns_rows)

        xb_out = np.asarray(res["fig4b_bright_log_lx_paper"], dtype=np.float64)
        yb_out = np.asarray(res["fig4b_bright_log_ljet"], dtype=np.float64)
        xf_out = np.asarray(res["fig4b_faint_log_lx_paper"], dtype=np.float64)
        yf_out = np.asarray(res["fig4b_faint_log_ljet"], dtype=np.float64)
        xn_out = np.asarray(res["fig4b_ns_log_lx_paper"], dtype=np.float64)
        yn_out = np.asarray(res["fig4b_ns_log_ljet"], dtype=np.float64)

        shapes_ok = (
            xb_out.shape == (6,)
            and yb_out.shape == (6,)
            and xf_out.shape == (5,)
            and yf_out.shape == (5,)
            and xn_out.shape == (1,)
            and yn_out.shape == (1,)
            and len(f4l) == 12
        )
        reb_4b_err = (
            _safe_max(
                [
                    _safe_array_max_abs(xb_out, xb_ref),
                    _safe_array_max_abs(yb_out, yb_ref),
                    _safe_array_max_abs(xf_out, xf_ref),
                    _safe_array_max_abs(yf_out, yf_ref),
                    _safe_array_max_abs(xn_out, xn_ref),
                    _safe_array_max_abs(yn_out, yn_ref),
                ]
            )
            if shapes_ok
            else math.inf
        )
        our_pts = np.column_stack(
            [np.concatenate([xb_out, xf_out, xn_out]), np.concatenate([yb_out, yf_out, yn_out])]
        )
        ref_pts = np.array([[float(r["x_val"]), float(r["y_val"])] for r in f4l], dtype=np.float64)
        max_fig4b_dist = _bipartite_max_dist(our_pts, ref_pts) if shapes_ok else math.inf
        gro_lx_exp = 7.06e-8 * 3.97 * C_EDD_PAPER
        scalar_err = _safe_max(
            [
                _safe_abs_diff(
                    pop["edd_ratio_paper_to_pure_h"], C_EDD_PAPER / sij.C_EDD_PURE_H_ERG_S
                ),
                _safe_rel_diff(pop["groj0422_lx_table_erg_s"], gro_lx_exp),
                _safe_rel_diff(pop["groj0422_lx_prose_erg_s"], 2.3e31),
                _safe_abs_diff(pop["groj0422_lx_ratio_table_to_prose"], gro_lx_exp / 2.3e31),
            ]
        )
        ok_v08 = shapes_ok and reb_4b_err < 1e-12 and max_fig4b_dist < 0.015 and scalar_err < 1e-12
        _record(
            checks,
            "V08",
            "Fig. 4b Eddington constant & GRO J0422 audit",
            ok_v08,
            f"1-to-1 12-pt max_dist={max_fig4b_dist:.4f} dex, reb_err={reb_4b_err:.1e}, "
            f"scalar_err={scalar_err:.1e}, "
            f"GRO table/prose={pop['groj0422_lx_ratio_table_to_prose']:.3f}x",
        )
    except Exception as exc:  # noqa: BLE001
        _record(
            checks, "V08", "Fig. 4b Eddington constant & GRO J0422 audit", False, f"Error: {exc}"
        )

    # ------------------------------------------------------------------
    # V09: Fig. 5 direct 2-10 keV vs. 5x bolometric-midpoint & all-13 E_cool inversion
    # ------------------------------------------------------------------
    try:
        pop = summary["population"]
        lx5 = np.asarray(res["fig5_lx_ledd"], dtype=np.float64)
        p_ex = np.asarray(res["fig5_pred_2_10_ledd"], dtype=np.float64)
        p_5e = np.asarray(res["fig5_pred_5x_exact_ledd"], dtype=np.float64)
        p_5b = np.asarray(res["fig5_pred_5x_box_ledd"], dtype=np.float64)
        ec_bol = np.asarray(res["fig5_ecool_kev_bol5"], dtype=np.float64)
        ec_ex = np.asarray(res["fig5_ecool_kev_exact"], dtype=np.float64)
        is_ll_raw = res["fig5_is_lower"]
        is_bh5_raw = res["fig5_is_bh"]
        ep5 = [str(s) for s in res["fig5_epoch_id"]]

        fig5_rows = [
            r
            for r in t2_rows
            if r["nub_limit"] in {"det", "lower"}
            and r["l_nu_limit"] == "det"
            and r["lx_ledd"].strip().lower() != "nan"
            and r["epoch_id"] != "gx339_10a"
        ]
        f5_meta_ok = (
            len(fig5_rows) == 13
            and ep5 == [r["epoch_id"] for r in fig5_rows]
            and np.issubdtype(is_ll_raw.dtype, np.integer)
            and np.issubdtype(is_bh5_raw.dtype, np.integer)
            and np.array_equal(
                is_ll_raw, np.array([1 if r["nub_limit"] == "lower" else 0 for r in fig5_rows])
            )
            and np.array_equal(
                is_bh5_raw, np.array([1 if r["kind"] == "BH" else 0 for r in fig5_rows])
            )
        )
        f5_reb_errs: list[float] = []
        ec_rt_errs: list[float] = []
        ec_status_ok = f5_meta_ok
        if f5_meta_ok:
            for i, row in enumerate(fig5_rows):
                m_msun = float(t1_map[row["source"]]["m_msun"])
                l_edd_p = m_msun * C_EDD_PAPER
                nu_b = 10.0 ** float(row["log_nub_hz"])
                l_nu_b = float(row["l_nu_jet"])
                lx_v = float(row["lx_ledd"])
                l_2_10 = bps.extrapolate_synchrotron_band_luminosity(
                    nu_b, l_nu_b, -0.8, 2.0, 10.0, method="exact_integral", bolometric_factor=1.0
                )
                l_5b = bps.extrapolate_synchrotron_band_luminosity(
                    nu_b, l_nu_b, -0.8, 2.0, 10.0, method="midpoint_box", bolometric_factor=5.0
                )
                f5_reb_errs.extend(
                    [
                        _safe_rel_diff(lx5[i], lx_v),
                        _safe_rel_diff(p_ex[i], l_2_10 / l_edd_p),
                        _safe_rel_diff(p_5e[i], 5.0 * l_2_10 / l_edd_p),
                        _safe_rel_diff(p_5b[i], l_5b / l_edd_p),
                    ]
                )
                l_obs_bol = lx_v * l_edd_p
                l_unb = 5.0 * l_2_10
                l_flr = bps.extrapolate_synchrotron_band_luminosity(
                    nu_b,
                    l_nu_b,
                    -0.8,
                    2.0,
                    10.0,
                    nu_cool_hz=nu_b,
                    delta_alpha_cool=-0.5,
                    bolometric_factor=5.0,
                )
                ec_val = float(ec_bol[i])
                ec_val_ex = float(ec_ex[i])
                if l_unb <= l_obs_bol:
                    ec_status_ok = (
                        ec_status_ok
                        and math.isinf(ec_val)
                        and ec_val > 0.0
                        and math.isinf(ec_val_ex)
                        and ec_val_ex > 0.0
                    )
                elif l_flr > l_obs_bol:
                    ec_status_ok = ec_status_ok and math.isnan(ec_val) and math.isnan(ec_val_ex)
                else:
                    if not (math.isfinite(ec_val) and math.isfinite(ec_val_ex) and ec_val > 0.0):
                        ec_status_ok = False
                    else:
                        l_rt = bps.extrapolate_synchrotron_band_luminosity(
                            nu_b,
                            l_nu_b,
                            -0.8,
                            2.0,
                            10.0,
                            nu_cool_hz=ec_val * bps.KEV_TO_HZ,
                            delta_alpha_cool=-0.5,
                            bolometric_factor=5.0,
                        )
                        ec_rt_errs.append(_safe_rel_diff(l_rt, l_obs_bol))
                        ec_rt_errs.append(_safe_rel_diff(ec_val_ex, ec_val))

        max_f5_reb = _safe_max(f5_reb_errs)
        max_ec_rt = _safe_max(ec_rt_errs) if ec_rt_errs else math.inf

        nu1, nu2 = 2.0 * bps.KEV_TO_HZ, 10.0 * bps.KEV_TO_HZ
        nu_a = 10.0**14.09
        l_quad_a, _ = integrate.quad(
            lambda v: 5.01e17 * (v / nu_a) ** (-0.8), nu1, nu2, epsrel=1e-12
        )
        idx_a = ep5.index("a0620_q")
        quad_err = _safe_rel_diff(p_ex[idx_a], l_quad_a / (6.61 * C_EDD_PAPER))

        f5_ref = np.array(
            [[float(r["x_val"]), float(r["y_val"])] for r in f35_rows if r["panel"] == "fig5"],
            dtype=np.float64,
        )
        ll_mask = np.asarray(is_ll_raw, dtype=np.int64) == 1
        our_f5_det = np.column_stack([np.log10(lx5[~ll_mask]), np.log10(p_5b[~ll_mask])])
        our_f5_all = np.column_stack([np.log10(lx5), np.log10(p_5b)])
        max_f5_det_dist = _bipartite_max_dist(our_f5_det, f5_ref)
        max_f5_all_dist = _bipartite_max_dist(our_f5_all, f5_ref)
        ratio_5b_ex = float(np.mean(p_5b / p_ex))
        sum_ratio_err = _safe_abs_diff(pop["fig5_box5_to_exact_ratio"], ratio_5b_ex)

        ec_map = dict(zip(ep5, ec_bol))
        ok_v09 = (
            f5_meta_ok
            and max_f5_reb < 1e-12
            and ec_status_ok
            and max_ec_rt < 1e-10
            and quad_err < 1e-11
            and sum_ratio_err < 1e-12
            and max_f5_det_dist < 0.010
            and max_f5_all_dist < 0.080
            and abs(ratio_5b_ex - 5.5335) < 0.01
            and 0.002 < float(ec_map["groj0422_q"]) < 0.05
            and math.isnan(float(ec_map["a0620_q"]))
            and 1.0 < float(ec_map["xtej1118_00"]) < 10.0
            and 1.0 < float(ec_map["4u1543_02"]) < 10.0
            and math.isinf(float(ec_map["v404_89"]))
            and float(ec_map["v404_89"]) > 0.0
        )
        _record(
            checks,
            "V09",
            "Fig. 5 X-ray prediction & cooling-break inversion",
            ok_v09,
            f"reb={max_f5_reb:.1e}, ratio_err={sum_ratio_err:.1e}, quad={quad_err:.1e}, "
            f"1-to-1 det11={max_f5_det_dist:.4f}/all13={max_f5_all_dist:.4f} dex, "
            f"box5/exact={ratio_5b_ex:.3f}x, E_cool_rt={max_ec_rt:.1e}",
        )
    except Exception as exc:  # noqa: BLE001
        _record(
            checks,
            "V09",
            "Fig. 5 X-ray prediction & cooling-break inversion",
            False,
            f"Error: {exc}",
        )

    # ------------------------------------------------------------------
    # V10: Scale identity, JSON finiteness, 43-key NPZ schema & cold test convergence
    # ------------------------------------------------------------------
    try:
        sys.path.insert(0, str(ROOT))
        import main as repro_main  # noqa: PLC0415

        scale_name = summary.get("scale")
        scale_cfg_ok = (
            isinstance(scale_name, str)
            and scale_name in repro_main.SCALES
            and summary.get("config") == repro_main.SCALES[scale_name]
        )
        bad_json = _nonfinite_json_paths(summary)

        with tempfile.TemporaryDirectory(prefix="russell2013_v10_") as tmp:
            test_sum = repro_main.run_reproduction("test", pathlib.Path(tmp))
        p_cur = summary["population"]
        p_tst = test_sum["population"]
        det_diff = _safe_max(
            [
                _safe_abs_diff(p_cur["eq13_slope"], p_tst["eq13_slope"]),
                _safe_abs_diff(p_cur["fig4a_slope"], p_tst["fig4a_slope"]),
                _safe_abs_diff(p_cur["fig4b_bright_slope"], p_tst["fig4b_bright_slope"]),
            ]
        )
        boot_diff = _safe_max(
            [
                _safe_abs_diff(p_cur["eq13_boot_std"], p_tst["eq13_boot_std"]),
                _safe_abs_diff(p_cur["fig4a_boot_std"], p_tst["fig4a_boot_std"]),
                _safe_abs_diff(p_cur["fig4b_bright_boot_std"], p_tst["fig4b_bright_boot_std"]),
            ]
        )
        tau_p_diff = _safe_max(
            [
                _safe_abs_diff(p_cur["tau_nub_lnu_p"], p_tst["tau_nub_lnu_p"]),
                _safe_abs_diff(p_cur["tau_nub_lx_p"], p_tst["tau_nub_lx_p"]),
                _safe_abs_diff(p_cur["tau_lnu_lx_p"], p_tst["tau_lnu_lx_p"]),
            ]
        )
        expected_shapes: dict[str, tuple[int, ...]] = {
            "bh15_epoch_id": (15,),
            "bh15_log_lnu": (15,),
            "bh15_log_lnu_err": (15,),
            "bh15_log_lx_ledd": (15,),
            "bh15_log_lx_ledd_err": (15,),
            "bh15_log_nub": (15,),
            "bh15_log_nub_err": (15,),
            "bh15_nub_cens": (15,),
            "fig4b_bright_log_lx_paper": (6,),
            "fig4b_bright_log_ljet": (6,),
            "fig4b_faint_log_lx_paper": (5,),
            "fig4b_faint_log_ljet": (5,),
            "fig4b_ns_log_lx_paper": (1,),
            "fig4b_ns_log_ljet": (1,),
            "det_epoch_id": (12,),
            "det_b_eq_g": (12,),
            "det_b_eq_lo_g": (12,),
            "det_b_eq_hi_g": (12,),
            "det_r_faz_cm": (12,),
            "det_r_faz_rg": (12,),
            "det_r_faz_lo_cm": (12,),
            "det_r_faz_hi_cm": (12,),
            "det_p_used": (12,),
            "det_gamma_char": (12,),
            "det_log_nub": (12,),
            "det_log_lnu": (12,),
            "det_log_lx_ledd": (12,),
            "det_is_bh": (12,),
            "det_is_bright": (12,),
            "fig5_epoch_id": (13,),
            "fig5_lx_ledd": (13,),
            "fig5_pred_2_10_ledd": (13,),
            "fig5_pred_5x_exact_ledd": (13,),
            "fig5_pred_5x_box_ledd": (13,),
            "fig5_ecool_kev_exact": (13,),
            "fig5_ecool_kev_bol5": (13,),
            "fig5_is_lower": (13,),
            "fig5_is_bh": (13,),
            "lc_4u1543_bands": (5,),
            "lc_4u1543_disc_frac": (5,),
            "lc_4u1543_tau_days": (5,),
            "lc_4u1543_mag_extrap": (5,),
            "lc_4u1543_mag_obs": (5,),
        }
        missing = sorted(set(expected_shapes.keys()) - set(res.keys()))
        extra = sorted(set(res.keys()) - set(expected_shapes.keys()))
        bad_shapes = [
            k for k, shp in expected_shapes.items() if k in res and tuple(res[k].shape) != shp
        ]
        nonfinite_keys = [
            k
            for k in expected_shapes
            if k in res
            and k not in {"fig5_ecool_kev_exact", "fig5_ecool_kev_bol5"}
            and np.issubdtype(res[k].dtype, np.number)
            and not bool(np.all(np.isfinite(res[k])))
        ]
        ok_v10 = (
            scale_cfg_ok
            and not bad_json
            and det_diff < 1e-14
            and boot_diff < 0.03
            and tau_p_diff < 0.05
            and not missing
            and not extra
            and not bad_shapes
            and not nonfinite_keys
        )
        _record(
            checks,
            "V10",
            "Scale identity, JSON finiteness & 43-key schema",
            ok_v10,
            f"scale={scale_name} (cfg_ok={scale_cfg_ok}), bad_json={len(bad_json)}, "
            f"det_diff={det_diff:.2e}, boot_diff={boot_diff:.4f}, tau_p_diff={tau_p_diff:.4f}, "
            f"keys={len(res)}/{len(expected_shapes)}",
        )
    except Exception as exc:  # noqa: BLE001
        _record(
            checks, "V10", "Scale identity, JSON finiteness & 43-key schema", False, f"Error: {exc}"
        )

    all_ok = len(checks) == 10 and all(c["ok"] for c in checks)
    _write_report(out_dir, all_ok, checks, time.perf_counter() - t0)
    return all_ok, checks


def _write_report(
    out_dir: pathlib.Path, all_ok: bool, checks: list[dict[str, Any]], elapsed_s: float
) -> None:
    report = {
        "ok": bool(all_ok),
        "passed": sum(1 for c in checks if c["ok"]),
        "total": len(checks),
        "elapsed_s": round(float(elapsed_s), 4),
        "checks": checks,
    }
    (out_dir / "verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Russell et al. (2013) reproduction.")
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    ok, _ = verify(args.out)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
