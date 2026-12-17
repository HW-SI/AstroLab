"""Independent reproduction of Russell et al. (2013), MNRAS 429, 815 (arXiv:1211.1655).

Reconstructs multi-wavelength synchrotron jet spectral breaks in black hole X-ray binaries
(BHXBs) from observational photometry and catalog tables staged in ``reference/``:

1. Individual BHXB radio-to-optical broken power-law SED fits, error-envelope break
   intersections, and V404 Cyg direct/curved break analysis (Fig. 1, §2).
2. 4U 1543-47 soft-state exponential disc decay subtraction across B, V, I, J, K bands
   on MJD 52490 (Fig. 2, §2.5).
3. Exact Heinz & Sunyaev (2003) / Falcke & Biermann (1995) scale-invariant compact-jet
   exponents, Eq. (6) factor-of-two typo audit, BH-mass scatter, and variable radiative
   efficiency inversion (Eqs. 1-12, §3.2).
4. Global population log-log power-law regressions (Eq. 13, Fig. 4a, Fig. 4b) paired with
   doubly-censored Kendall tau_K rank tests across detections and upper/lower limits
   (Figs. 3-4, §3.2).
5. First-principles one-zone equipartition magnetic field B_eq and first-acceleration-zone
   radius R_FAZ inversion across the sample using ``astrolab.jet_synchrotron`` (§3.2.3).
6. Synchrotron X-ray extrapolation (exact 2-10 keV integral vs. 5x bolometric midpoint
   convention) and monotonic high-energy cooling-break frequency inversion (Fig. 5, §3.2.5).

This script reads ONLY observational inputs (``table1_sources.csv``, ``table2_jet_breaks.csv``,
``fig1_sed_points.csv``, ``fig2_4u1543_lc.csv``) and never reads external verification plot
digitizations (``fig3_to_5_vector_points.csv``).

Usage
-----
    python main.py --scale test
    python main.py --scale default
    python main.py --scale paper
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import time
from typing import Any

import numpy as np

from astrolab import broken_powerlaw_sed as bps
from astrolab import censored_stats as cs
from astrolab import jet_synchrotron as js
from astrolab import scale_invariant_jet as sij
from astrolab._io import add_output_argument, output_directory

ROOT = pathlib.Path(__file__).resolve().parent
REF_DIR = ROOT / "reference"

SCALES: dict[str, dict[str, int]] = {
    "test": {"n_boot": 300, "n_mc_tau": 120, "n_perm_tau": 800, "n_mc_eq": 250},
    "default": {"n_boot": 2000, "n_mc_tau": 400, "n_perm_tau": 4000, "n_mc_eq": 1000},
    "paper": {"n_boot": 5000, "n_mc_tau": 1000, "n_perm_tau": 10000, "n_mc_eq": 2000},
}

# Paper Eddington convention identified in Fig. 4b (L_Edd = 1.38e38 M_BH / M_sun)
C_EDD_PAPER = 1.38e38
# Conversion between monochromatic luminosity L_nu (erg s^-1 Hz^-1) and flux density S_nu (mJy)
# L_nu = 4 pi D^2 S_nu, with 1 mJy = 1e-26 erg s^-1 cm^-2 Hz^-1
FOUR_PI_KPC2_MJY = 4.0 * math.pi * (js.KPC_TO_CM**2) * js.MJY_TO_CGS


def _f(val: str) -> float:
    s = val.strip()
    if not s or s.lower() == "nan":
        return math.nan
    return float(s)


def _load_table1(path: pathlib.Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out[row["source"]] = {
                "alt_name": row["alt_name"],
                "kind": row["kind"],
                "av_mag": _f(row["av_mag"]),
                "av_err": _f(row["av_err"]),
                "d_kpc": _f(row["d_kpc"]),
                "d_lo_kpc": _f(row["d_lo_kpc"]),
                "d_hi_kpc": _f(row["d_hi_kpc"]),
                "m_msun": _f(row["m_msun"]),
                "m_lo_msun": _f(row["m_lo_msun"]),
                "m_hi_msun": _f(row["m_hi_msun"]),
            }
    return out


def _load_table2(path: pathlib.Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append(
                {
                    "epoch_id": r["epoch_id"],
                    "source": r["source"],
                    "mjd": r["mjd"],
                    "kind": r["kind"],
                    "radio_track": r["radio_track"],
                    "alpha_thick": _f(r["alpha_thick"]),
                    "alpha_thick_err": _f(r["alpha_thick_err"]),
                    "alpha_thick_limit": r["alpha_thick_limit"],
                    "alpha_thin": _f(r["alpha_thin"]),
                    "alpha_thin_err": _f(r["alpha_thin_err"]),
                    "log_nub_hz": _f(r["log_nub_hz"]),
                    "log_nub_err": _f(r["log_nub_err"]),
                    "nub_limit": r["nub_limit"],
                    "l_nu_jet": _f(r["l_nu_jet"]),
                    "l_nu_jet_err": _f(r["l_nu_jet_err"]),
                    "l_nu_limit": r["l_nu_limit"],
                    "lx_ledd": _f(r["lx_ledd"]),
                    "lx_ledd_err": _f(r["lx_ledd_err"]),
                    "ref_id": int(r["ref_id"]),
                }
            )
    return rows


def _load_sed_points(path: pathlib.Path) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    grouped: dict[tuple[str, str], list[tuple[float, float, float, float]]] = {}
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            key = (r["source"], r["epoch_tag"])
            grouped.setdefault(key, []).append(
                (
                    float(r["log_nu_hz"]),
                    float(r["log_flux_mjy"]),
                    _f(r["err_lo_dex"]),
                    _f(r["err_hi_dex"]),
                )
            )
    out: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for key, vals in grouped.items():
        arr = np.asarray(vals, dtype=np.float64)
        out[key] = {
            "log_nu_hz": arr[:, 0],
            "nu_hz": 10.0 ** arr[:, 0],
            "log_flux_mjy": arr[:, 1],
            "flux_mjy": 10.0 ** arr[:, 1],
            "err_lo_dex": arr[:, 2],
            "err_hi_dex": arr[:, 3],
            "err_dex": 0.5 * (arr[:, 2] + arr[:, 3]),
        }
    return out


def _load_4u1543_lc(path: pathlib.Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    grouped: dict[str, list[tuple[float, float]]] = {}
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            grouped.setdefault(r["band"], []).append((float(r["mjd"]), float(r["mag"])))
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for band, vals in grouped.items():
        arr = np.asarray(vals, dtype=np.float64)
        order = np.argsort(arr[:, 0])
        out[band] = (arr[order, 0], arr[order, 1])
    return out


def _fit_individual_seds(
    sed_data: dict[tuple[str, str], dict[str, np.ndarray]],
) -> dict[str, dict[str, float]]:
    """Re-fit optically thick/thin branches & jet breaks on the Fig. 1 BHXB SEDs."""
    results: dict[str, dict[str, float]] = {}

    # 1. XTE J1118+480 (2000): 4 radio points + 4 NIR synchrotron points (excl. blue optical)
    d = sed_data[("XTE J1118+480", "hard_2000_51649")]
    mr = d["nu_hz"] < 1.0e11
    mi = (d["nu_hz"] > 5.0e13) & (d["nu_hz"] < 3.0e14)
    f_r = bps.fit_log_power_law(
        d["nu_hz"][mr], d["flux_mjy"][mr], log10_flux_err_dex=d["err_dex"][mr]
    )
    f_i = bps.fit_log_power_law(
        d["nu_hz"][mi], d["flux_mjy"][mi], log10_flux_err_dex=d["err_dex"][mi]
    )
    bi = bps.intersect_power_law_branches(f_r, f_i, n_sigma=1.0)
    results["xtej1118_00"] = {
        "alpha_thick": f_r.alpha,
        "alpha_thick_err": f_r.alpha_err,
        "alpha_thin": f_i.alpha,
        "alpha_thin_err": f_i.alpha_err,
        "log_nub": bi.log10_nu_break_hz,
        "log_nub_err_gauss": bi.log10_nu_err_gauss,
        "log_nub_env_lo": bi.log10_nu_min_env,
        "log_nub_env_hi": bi.log10_nu_max_env,
        "log_fb_mjy": bi.log10_flux_break_mjy,
        "log_fb_env_lo": bi.log10_flux_min_env,
        "log_fb_env_hi": bi.log10_flux_max_env,
    }

    # 2. XTE J1118+480 (2005 outburst): radio power law from Fig. 1c (black points)
    d5 = sed_data[("XTE J1118+480", "hard_2005_53386")]
    mr5 = d5["nu_hz"] < 1.0e11
    f_r5 = bps.fit_log_power_law(
        d5["nu_hz"][mr5], d5["flux_mjy"][mr5], log10_flux_err_dex=d5["err_dex"][mr5]
    )
    results["xtej1118_05"] = {
        "alpha_thick": f_r5.alpha,
        "alpha_thick_err": f_r5.alpha_err,
    }

    # 3. 4U 1543-47 (2002 hard state): 2 weighted radio + 5 disc-subtracted optical/NIR points
    d4 = sed_data[("4U 1543-47", "hard_52490")]
    mr4 = d4["nu_hz"] < 1.0e11
    mi4 = d4["nu_hz"] > 1.0e13
    f_r4 = bps.fit_log_power_law(
        d4["nu_hz"][mr4], d4["flux_mjy"][mr4], log10_flux_err_dex=d4["err_dex"][mr4]
    )
    f_i4 = bps.fit_log_power_law(d4["nu_hz"][mi4], d4["flux_mjy"][mi4])
    bi4 = bps.intersect_power_law_branches(f_r4, f_i4, n_sigma=1.0)
    results["4u1543_02"] = {
        "alpha_thick": f_r4.alpha,
        "alpha_thick_err": f_r4.alpha_err,
        "alpha_thin": f_i4.alpha,
        "alpha_thin_err": f_i4.alpha_err,
        "log_nub": bi4.log10_nu_break_hz,
        "log_nub_err_gauss": bi4.log10_nu_err_gauss,
        "log_nub_env_lo": bi4.log10_nu_min_env,
        "log_nub_env_hi": bi4.log10_nu_max_env,
        "log_fb_mjy": bi4.log10_flux_break_mjy,
        "log_fb_env_lo": bi4.log10_flux_min_env,
        "log_fb_env_hi": bi4.log10_flux_max_env,
    }

    # 4. XTE J1550-564 (2000 hard state): 4 weighted radio + 3 disc-subtracted opt/NIR points
    d15 = sed_data[("XTE J1550-564", "hard_51697")]
    mr15 = d15["nu_hz"] < 1.0e11
    mi15 = d15["nu_hz"] > 1.0e13
    f_r15 = bps.fit_log_power_law(
        d15["nu_hz"][mr15], d15["flux_mjy"][mr15], log10_flux_err_dex=d15["err_dex"][mr15]
    )
    f_i15 = bps.fit_log_power_law(
        d15["nu_hz"][mi15], d15["flux_mjy"][mi15], log10_flux_err_dex=d15["err_dex"][mi15]
    )
    f_i15_ols = bps.fit_log_power_law(d15["nu_hz"][mi15], d15["flux_mjy"][mi15])
    bi15 = bps.intersect_power_law_branches(f_r15, f_i15, n_sigma=1.0)
    bi15_ols = bps.intersect_power_law_branches(f_r15, f_i15_ols, n_sigma=1.0)
    results["xtej1550_00"] = {
        "alpha_thick": f_r15.alpha,
        "alpha_thick_err": f_r15.alpha_err,
        "alpha_thin_wls": f_i15.alpha,
        "alpha_thin_wls_err": f_i15.alpha_err,
        "alpha_thin": f_i15_ols.alpha,
        "alpha_thin_err": f_i15_ols.alpha_err,
        "log_nub": bi15.log10_nu_break_hz,
        "log_nub_ols": bi15_ols.log10_nu_break_hz,
        "log_nub_err_gauss": bi15.log10_nu_err_gauss,
        "log_nub_env_lo": bi15.log10_nu_min_env,
        "log_nub_env_hi": bi15.log10_nu_max_env,
        "log_fb_mjy": bi15.log10_flux_break_mjy,
    }

    # 5. V404 Cyg (1989 hard state MJD 47728-9): direct break in IR-optical + radio-to-IR curvature
    dv = sed_data[("V404 Cyg", "hard_47728")]
    mrv = dv["nu_hz"] < 1.0e11
    mirv = (dv["nu_hz"] > 1.0e13) & (dv["nu_hz"] < 2.0e14)
    moptv = dv["nu_hz"] > 1.7e14
    f_rv = bps.fit_log_power_law(
        dv["nu_hz"][mrv], dv["flux_mjy"][mrv], log10_flux_err_dex=dv["err_dex"][mrv]
    )
    f_irv = bps.fit_log_power_law(
        dv["nu_hz"][mirv], dv["flux_mjy"][mirv], log10_flux_err_dex=dv["err_dex"][mirv]
    )
    f_optv = bps.fit_log_power_law(
        dv["nu_hz"][moptv], dv["flux_mjy"][moptv], log10_flux_err_dex=dv["err_dex"][moptv]
    )
    bi_v404_direct = bps.intersect_power_law_branches(f_irv, f_optv, n_sigma=1.0)
    bi_v404_no_ir = bps.intersect_power_law_branches(f_rv, f_optv, n_sigma=1.0)

    # Exact joint-observation covariance propagation accounting for the shared H-band point
    # (log_nu = 14.2574 belongs to both mirv and moptv, making the two WLS fits correlated).
    m_ir_opt = mirv | moptv
    x_io = dv["log_nu_hz"][m_ir_opt]
    sig_io = dv["err_dex"][m_ir_opt]
    in_ir = mirv[m_ir_opt]
    in_op = moptv[m_ir_opt]
    w_ir = np.where(in_ir, 1.0 / (sig_io**2), 0.0)
    w_op = np.where(in_op, 1.0 / (sig_io**2), 0.0)
    xbar_ir = float(np.sum(w_ir * x_io) / np.sum(w_ir))
    xbar_op = float(np.sum(w_op * x_io) / np.sum(w_op))
    sxx_ir = float(np.sum(w_ir * (x_io - xbar_ir) ** 2))
    sxx_op = float(np.sum(w_op * (x_io - xbar_op) ** 2))
    # Linear estimator matrix L (4 x n_io) mapping y_io -> [a_ir, m_ir, a_op, m_op]
    lin_mat = np.vstack(
        [
            w_ir / float(np.sum(w_ir)),
            w_ir * (x_io - xbar_ir) / sxx_ir,
            w_op / float(np.sum(w_op)),
            w_op * (x_io - xbar_op) / sxx_op,
        ]
    )
    cov_joint_4 = (lin_mat * (sig_io**2)) @ lin_mat.T
    da_v = f_irv.alpha - f_optv.alpha
    xb_v = bi_v404_direct.log10_nu_break_hz
    gx_v = np.array(
        [-1.0 / da_v, (xbar_ir - xb_v) / da_v, 1.0 / da_v, (xb_v - xbar_op) / da_v],
        dtype=np.float64,
    )
    gy_v = np.array(
        [
            -f_optv.alpha / da_v,
            f_optv.alpha * (xbar_ir - xb_v) / da_v,
            f_irv.alpha / da_v,
            f_irv.alpha * (xb_v - xbar_op) / da_v,
        ],
        dtype=np.float64,
    )
    v404_sx_joint = math.sqrt(max(float(gx_v @ cov_joint_4 @ gx_v), 0.0))
    v404_sy_joint = math.sqrt(max(float(gy_v @ cov_joint_4 @ gy_v), 0.0))

    bpl_v404 = bps.fit_smooth_broken_power_law(
        dv["nu_hz"][dv["nu_hz"] > 1.0e13],
        dv["flux_mjy"][dv["nu_hz"] > 1.0e13],
        log10_flux_err_dex=dv["err_dex"][dv["nu_hz"] > 1.0e13],
        smoothness=None,
        p0=(14.26, 2.25, -0.04, -0.89),
    )
    results["v404_89"] = {
        "alpha_radio": f_rv.alpha,
        "alpha_radio_err": f_rv.alpha_err,
        "alpha_ir_flat": f_irv.alpha,
        "alpha_ir_flat_err": f_irv.alpha_err,
        "alpha_thin": f_optv.alpha,
        "alpha_thin_err": f_optv.alpha_err,
        "log_nub": bi_v404_direct.log10_nu_break_hz,
        "log_nub_err_gauss": v404_sx_joint,
        "log_nub_err_gauss_indep": bi_v404_direct.log10_nu_err_gauss,
        "log_fb_err_gauss": v404_sy_joint,
        "log_nub_env_lo": bi_v404_direct.log10_nu_min_env,
        "log_nub_env_hi": bi_v404_direct.log10_nu_max_env,
        "log_fb_mjy": bi_v404_direct.log10_flux_break_mjy,
        "log_nub_no_ir_interp": bi_v404_no_ir.log10_nu_break_hz,
        "curvature_shift_dex": bi_v404_direct.log10_nu_break_hz - bi_v404_no_ir.log10_nu_break_hz,
        "log_nub_bpl_fit": math.log10(bpl_v404.nu_break_hz),
    }

    # 6. A0620-00 (quiescence): radio + mid-IR optically thick power law
    da = sed_data[("A0620-00", "quiescence")]
    m_rm = da["nu_hz"] < 1.0e14
    f_a = bps.fit_log_power_law(da["nu_hz"][m_rm], da["flux_mjy"][m_rm])
    results["a0620_q"] = {
        "alpha_thick": f_a.alpha,
        "alpha_thick_err": f_a.alpha_err,
    }

    # 7. V4641 Sgr (2003 hard state MJD 52857): flat/slightly negative radio to optical
    dv4 = sed_data[("V4641 Sgr", "hard_52857")]
    m_r46 = dv4["nu_hz"] < 1.0e11
    m_o46 = dv4["nu_hz"] > 1.0e13
    f_r46 = bps.fit_log_power_law(dv4["nu_hz"][m_r46], dv4["flux_mjy"][m_r46])
    f_o46 = bps.fit_log_power_law(dv4["nu_hz"][m_o46], dv4["flux_mjy"][m_o46])
    f_all46 = bps.fit_log_power_law(dv4["nu_hz"], dv4["flux_mjy"])
    results["v4641_03"] = {
        "alpha_radio": f_r46.alpha,
        "alpha_opt": f_o46.alpha,
        "alpha_rad_to_opt": f_all46.alpha,
        "log_nub_lower_hz": float(np.log10(np.min(dv4["nu_hz"][m_o46]))),
    }

    # 8. GS 1354-64 (1997 hard state): radio slope & K-band lower limit
    dg = sed_data[("GS 1354-64", "hard_50772")]
    m_rg = dg["nu_hz"] < 1.0e11
    m_ng = dg["nu_hz"] > 1.0e13
    f_rg = bps.fit_log_power_law(dg["nu_hz"][m_rg], dg["flux_mjy"][m_rg])
    results["gs1354_97"] = {
        "alpha_radio": f_rg.alpha,
        "alpha_radio_err": f_rg.alpha_err,
        "log_nub_lower_hz": float(np.log10(np.min(dg["nu_hz"][m_ng]))),
    }

    # 9. GRO J0422+32 (1992 outburst radio-to-mid-IR & quiescence lower bound)
    d04 = sed_data[("GRO J0422+32", "hard_48874")]
    m_rm04 = d04["nu_hz"] < 1.0e14
    f_rm04 = bps.fit_log_power_law(d04["nu_hz"][m_rm04], d04["flux_mjy"][m_rm04])
    d04q = sed_data[("GRO J0422+32", "quiescence")]
    # Radio 3-sigma UL (8.4 GHz) + 8 um mid-IR detection -> radio-to-8um slope lower limit
    f_r_ul = d04q["flux_mjy"][0]
    nu_r_ul = d04q["nu_hz"][0]
    idx_8um = int(np.argmin(np.abs(d04q["log_nu_hz"] - 13.574)))
    nu_8um = float(d04q["nu_hz"][idx_8um])
    f_8um = float(d04q["flux_mjy"][idx_8um])
    alpha_min_q = math.log10(f_8um / f_r_ul) / math.log10(nu_8um / nu_r_ul)
    # Full optically thin slope envelope alpha_thin in [-1.0, -0.4] against steepest thick (+0.5):
    # - Flatter alpha_thin = -0.4 sets the minimum break frequency nu_b (Russell+2013 §2.1, Table 2)
    # - Steeper alpha_thin = -1.0 gives the maximum break flux F_b along the +0.5 radio UL branch
    log_nu_r = math.log10(nu_r_ul)
    log_f_r = math.log10(f_r_ul)
    log_nu_8 = math.log10(nu_8um)
    log_f_8 = math.log10(f_8um)
    log_nub_flat = ((log_f_8 - (-0.4) * log_nu_8) - (log_f_r - 0.5 * log_nu_r)) / (0.5 - (-0.4))
    log_nub_steep = ((log_f_8 - (-1.0) * log_nu_8) - (log_f_r - 0.5 * log_nu_r)) / (0.5 - (-1.0))
    log_nub_min_q = min(log_nub_flat, log_nub_steep)
    log_fb_max_q = log_f_r + 0.5 * (max(log_nub_flat, log_nub_steep) - log_nu_r)
    results["groj0422"] = {
        "outburst_alpha_rad_mir": f_rm04.alpha,
        "quies_alpha_thick_min": alpha_min_q,
        "quies_log_nub_min": log_nub_min_q,
        "quies_log_nub_steep": log_nub_steep,
        "quies_log_nub_max": log_nu_8,
        "quies_log_nub_mid": 0.5 * (log_nub_min_q + log_nu_8),
        "quies_log_nub_halfwidth": 0.5 * (log_nu_8 - log_nub_min_q),
        "quies_log_fb_max_mjy": log_fb_max_q,
    }

    return results


def _analyze_4u1543_disc_subtraction(
    lc_data: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict[str, dict[str, float]]:
    """Reproduce Fig. 2 soft-state exponential disc decay subtraction on MJD 52490."""
    t_ks, m_ks = lc_data["K_soft"]
    t_soft_min = float(np.min(t_ks))
    t_soft_max = float(np.max(t_ks))
    t_radio = 52490.0

    out: dict[str, dict[str, float]] = {}
    for band in ("B", "V", "I", "J", "K"):
        t_all, m_all = lc_data[band]
        if band == "K":
            t_fit, m_fit = t_ks, m_ks
        else:
            # Match K_soft pre-rebrightening window (excluding soft-state flare)
            mask = (t_all >= t_soft_min - 0.5) & (t_all <= t_soft_max + 0.5)
            t_fit, m_fit = t_all[mask], m_all[mask]
        idx_tgt = int(np.argmin(np.abs(t_all - t_radio)))
        t_tgt = float(t_all[idx_tgt])
        m_tgt = float(m_all[idx_tgt])
        sub = bps.subtract_exponential_decay_component(t_fit, m_fit, t_radio, m_tgt)
        out[band] = {
            "n_soft": float(sub.n_soft_points),
            "tau_days": sub.tau_days,
            "tau_err_days": sub.tau_err_days,
            "decay_rate_mag_day": sub.decay_rate_mag_per_day,
            "t_nearest_mjd": t_tgt,
            "mag_obs": m_tgt,
            "mag_disc_extrap": sub.mag_extrap,
            "mag_disc_err": sub.mag_extrap_err,
            "disc_fraction": sub.disc_fraction,
            "disc_fraction_err": sub.disc_fraction_err,
            "excess_fraction": sub.excess_fraction,
        }
    return out


def _analyze_theory_scaling() -> dict[str, Any]:
    """Compute exact Heinz & Sunyaev (2003) scaling envelopes & audit Eq. (6) factor-of-2 typo."""
    env_exact_riaf = sij.hs03_exponent_envelope((2.0, 3.0), (0.0, 0.5), accretion_exponent_q=2.0)
    env_hs03_general = sij.hs03_exponent_envelope(
        (2.0, 3.0), (0.0, 0.5), accretion_exponent_q=2.0, luminosity_formula="hs03_general"
    )
    env_typo_riaf = sij.hs03_exponent_envelope(
        (2.0, 3.0), (0.0, 0.5), accretion_exponent_q=2.0, convention="russell2013_eq6"
    )
    env_eff = sij.hs03_exponent_envelope((2.0, 3.0), (0.0, 0.5), accretion_exponent_q=1.0)
    ex_canon = sij.hs03_break_vs_luminosity_exponents(2.0, 0.0, accretion_exponent_q=2.0)
    ex_eff_p2 = sij.hs03_break_vs_luminosity_exponents(2.0, 0.0, accretion_exponent_q=1.0)
    ex_faz_disc = sij.hs03_break_vs_luminosity_exponents(
        2.0, 0.0, accretion_exponent_q=2.0, r_faz_lx_exponent=-1.0 / 3.0
    )
    eff_inv = sij.invert_efficiency_exponent_beta(
        0.05, p=2.0, alpha_thick=0.0, accretion_exponent_q=2.0
    )

    # Indirect Eq. (12) from combining Eq. (4) (1/3) with Eq. (10) (0.53 +/- 0.08),
    # and indirect radiatively efficient slope (2/3) / Eq. (10) = 1.29 +/- 0.19
    s_lo = env_exact_riaf["dln_nub_dln_lnu_const_m"].vmin
    s_hi = env_exact_riaf["dln_nub_dln_lnu_const_m"].vmax
    eq12_ind_lo, eq12_ind_hi = (1.0 / 3.0) / s_hi, (1.0 / 3.0) / s_lo
    eff_ind_lo, eff_ind_hi = (2.0 / 3.0) / s_hi, (2.0 / 3.0) / s_lo

    return {
        "canonical_p2_a0": {
            "dln_nub_dln_mdot": ex_canon.dln_nub_dln_mdot,
            "dln_nub_dln_mass": ex_canon.dln_nub_dln_mass,
            "dln_lnu_dln_mdot": ex_canon.dln_lnu_dln_mdot,
            "dln_nub_dln_lnu_const_m": ex_canon.dln_nub_dln_lnu_const_m,
            "dln_nub_dln_lnu_const_mdot": ex_canon.dln_nub_dln_lnu_const_mdot,
            "dln_nub_dln_lx": ex_canon.dln_nub_dln_lx,
            "dln_lnu_dln_lx": ex_canon.dln_lnu_dln_lx,
        },
        "eq10_const_m_mid": env_exact_riaf["dln_nub_dln_lnu_const_m"].mid,
        "eq10_const_m_hw": env_exact_riaf["dln_nub_dln_lnu_const_m"].half_width,
        "eq10_hs03_general_mid": env_hs03_general["dln_nub_dln_lnu_const_m"].mid,
        "eq10_hs03_general_hw": env_hs03_general["dln_nub_dln_lnu_const_m"].half_width,
        "eq11_const_mdot_exact_mid": env_exact_riaf["dln_nub_dln_lnu_const_mdot"].mid,
        "eq11_const_mdot_exact_hw": env_exact_riaf["dln_nub_dln_lnu_const_mdot"].half_width,
        "eq11_hs03_general_mid": env_hs03_general["dln_nub_dln_lnu_const_mdot"].mid,
        "eq11_hs03_general_hw": env_hs03_general["dln_nub_dln_lnu_const_mdot"].half_width,
        "eq11_const_mdot_eq6typo_mid": env_typo_riaf["dln_nub_dln_lnu_const_mdot"].mid,
        "eq11_const_mdot_eq6typo_hw": env_typo_riaf["dln_nub_dln_lnu_const_mdot"].half_width,
        "eq12_direct_riaf_lo": env_exact_riaf["dln_lnu_dln_lx"].vmin,
        "eq12_direct_riaf_hi": env_exact_riaf["dln_lnu_dln_lx"].vmax,
        "eq12_direct_riaf_mid": env_exact_riaf["dln_lnu_dln_lx"].mid,
        "eq12_indirect_mid": 0.5 * (eq12_ind_lo + eq12_ind_hi),
        "eq12_indirect_hw": 0.5 * (eq12_ind_hi - eq12_ind_lo),
        "eff_flow_direct_mid": env_eff["dln_lnu_dln_lx"].mid,
        "eff_flow_direct_hw": env_eff["dln_lnu_dln_lx"].half_width,
        "eff_flow_indirect_mid": 0.5 * (eff_ind_lo + eff_ind_hi),
        "eff_flow_indirect_hw": 0.5 * (eff_ind_hi - eff_ind_lo),
        "eff_flow_nub_lx_p2": ex_eff_p2.dln_nub_dln_lx,
        "disc_anchored_faz_nub_lx_p2": ex_faz_disc.dln_nub_dln_lx,
        "mass_scatter_3_30_exact_p2": sij.mass_scatter_factor(3.0, 30.0, 2.0, convention="exact"),
        "mass_scatter_3_30_exact_p3": sij.mass_scatter_factor(3.0, 30.0, 3.0, convention="exact"),
        "mass_scatter_3_30_eq6typo_p2": sij.mass_scatter_factor(
            3.0, 30.0, 2.0, convention="russell2013_eq6"
        ),
        "mass_scatter_3_30_eq6typo_p3": sij.mass_scatter_factor(
            3.0, 30.0, 3.0, convention="russell2013_eq6"
        ),
        "variable_eta_beta": eff_inv.beta,
        "variable_eta_implied_lnu_lx": eff_inv.implied_dln_lnu_dln_lx,
    }


def _analyze_population_and_equipartition(
    table1: dict[str, dict[str, Any]],
    table2: list[dict[str, Any]],
    *,
    n_boot: int,
    n_mc_tau: int,
    n_perm_tau: int,
    n_mc_eq: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run global regressions, censored Kendall tau_K, equipartition inversion & X-ray audit."""
    # Filter BHXB rows with valid L_nu_jet and L_X/L_Edd
    bh_det = [r for r in table2 if r["kind"] == "BH" and r["nub_limit"] == "det"]
    bh_all_lnu = [
        r
        for r in table2
        if r["kind"] == "BH"
        and math.isfinite(r["l_nu_jet"])
        and r["l_nu_limit"] == "det"
        and math.isfinite(r["lx_ledd"])
    ]
    bh_bright_det = [r for r in bh_det if r["radio_track"] == "bright"]
    bh_faint_det = [r for r in bh_det if r["radio_track"] == "faint"]

    # 1. Empirical log-log OLS regressions (+ deterministic bootstrap)
    fit_eq13 = sij.fit_loglog_scaling(
        [r["l_nu_jet"] for r in bh_det],
        [r["log_nub_hz"] for r in bh_det],
        x_log10=False,
        y_log10=True,
        n_bootstrap=n_boot,
        seed=101,
    )
    fit_fig3r = sij.fit_loglog_scaling(
        [r["lx_ledd"] for r in bh_det],
        [r["log_nub_hz"] for r in bh_det],
        x_log10=False,
        y_log10=True,
        n_bootstrap=n_boot,
        seed=102,
    )
    fit_fig4a = sij.fit_loglog_scaling(
        [r["lx_ledd"] for r in bh_all_lnu],
        [r["l_nu_jet"] for r in bh_all_lnu],
        x_log10=False,
        y_log10=False,
        n_bootstrap=n_boot,
        seed=103,
    )

    # Fig. 4b under BOTH paper Eddington constant (1.38e38) and pure-H (1.257e38)
    lx_br_paper = np.array(
        [
            r["lx_ledd"]
            * sij.edd_luminosity_erg_s(table1[r["source"]]["m_msun"], c_edd_override=C_EDD_PAPER)
            for r in bh_bright_det
        ],
        dtype=np.float64,
    )
    lx_br_pure_h = np.array(
        [
            r["lx_ledd"]
            * sij.edd_luminosity_erg_s(table1[r["source"]]["m_msun"], hydrogen_mass_fraction=1.0)
            for r in bh_bright_det
        ],
        dtype=np.float64,
    )
    ljet_br = np.array(
        [(10.0 ** r["log_nub_hz"]) * r["l_nu_jet"] for r in bh_bright_det],
        dtype=np.float64,
    )
    fit_fig4b = sij.fit_loglog_scaling(
        lx_br_paper, ljet_br, x_log10=False, y_log10=False, n_bootstrap=n_boot, seed=104
    )
    fit_fig4b_pure_h = sij.fit_loglog_scaling(
        lx_br_pure_h, ljet_br, x_log10=False, y_log10=False, n_bootstrap=n_boot, seed=105
    )
    # Crossover where L_jet_peak == L_X along the radio-bright fit:
    # intercept + slope * (log_Lx - x_piv) = log_Lx
    log_lx_cross_paper = (fit_fig4b.intercept - fit_fig4b.slope * fit_fig4b.x_pivot_log10) / (
        1.0 - fit_fig4b.slope
    )

    # 2. Doubly-censored Kendall tau_K across ALL 15 BHXB constraints (11 det + 4 limits)
    # Censoring convention: 0 = det, -1 = upper limit, +1 = lower limit
    lim_map = {"det": 0, "upper": -1, "lower": 1}
    x_lnu_15 = np.array([math.log10(r["l_nu_jet"]) for r in bh_all_lnu], dtype=np.float64)
    x_lnu_err_15 = np.array(
        [r["l_nu_jet_err"] / (r["l_nu_jet"] * math.log(10.0)) for r in bh_all_lnu], dtype=np.float64
    )
    x_lx_15 = np.array([math.log10(r["lx_ledd"]) for r in bh_all_lnu], dtype=np.float64)
    x_lx_err_15 = np.array(
        [r["lx_ledd_err"] / (r["lx_ledd"] * math.log(10.0)) for r in bh_all_lnu], dtype=np.float64
    )
    y_nub_15 = np.array([r["log_nub_hz"] for r in bh_all_lnu], dtype=np.float64)
    y_nub_err_15 = np.array(
        [0.0 if not math.isfinite(r["log_nub_err"]) else r["log_nub_err"] for r in bh_all_lnu],
        dtype=np.float64,
    )
    y_cens_15 = np.array([lim_map[r["nub_limit"]] for r in bh_all_lnu], dtype=np.int64)

    tau_nub_lnu = cs.censored_kendall_permutation(
        x_lnu_15,
        y_nub_15,
        x_cens=np.zeros(len(bh_all_lnu), dtype=np.int64),
        y_cens=y_cens_15,
        x_err=(x_lnu_err_15, x_lnu_err_15),
        y_err=(y_nub_err_15, y_nub_err_15),
        n_mc=n_mc_tau,
        n_perm=n_perm_tau,
        seed=201,
    )
    tau_nub_lx = cs.censored_kendall_permutation(
        x_lx_15,
        y_nub_15,
        x_cens=np.zeros(len(bh_all_lnu), dtype=np.int64),
        y_cens=y_cens_15,
        x_err=(x_lx_err_15, x_lx_err_15),
        y_err=(y_nub_err_15, y_nub_err_15),
        n_mc=n_mc_tau,
        n_perm=n_perm_tau,
        seed=202,
    )
    tau_lnu_lx = cs.censored_kendall_permutation(
        x_lx_15,
        x_lnu_15,
        x_cens=np.zeros(len(bh_all_lnu), dtype=np.int64),
        y_cens=np.zeros(len(bh_all_lnu), dtype=np.int64),
        x_err=(x_lx_err_15, x_lx_err_15),
        y_err=(x_lnu_err_15, x_lnu_err_15),
        n_mc=n_mc_tau,
        n_perm=n_perm_tau,
        seed=203,
    )

    # 3. First-principles one-zone equipartition (B_eq, R_FAZ) across all 12 detections
    all_det = [r for r in table2 if r["nub_limit"] == "det"]
    n_det = len(all_det)
    eq_b = np.empty(n_det, dtype=np.float64)
    eq_b_lo = np.empty(n_det, dtype=np.float64)
    eq_b_hi = np.empty(n_det, dtype=np.float64)
    eq_r = np.empty(n_det, dtype=np.float64)
    eq_r_rg = np.empty(n_det, dtype=np.float64)
    eq_r_lo = np.empty(n_det, dtype=np.float64)
    eq_r_hi = np.empty(n_det, dtype=np.float64)
    eq_p_used = np.empty(n_det, dtype=np.float64)
    eq_gchar = np.empty(n_det, dtype=np.float64)
    eq_log_nub = np.empty(n_det, dtype=np.float64)
    eq_log_lnu = np.empty(n_det, dtype=np.float64)
    eq_log_lx_ledd = np.empty(n_det, dtype=np.float64)
    eq_is_bh = np.empty(n_det, dtype=np.int64)
    eq_is_bright = np.empty(n_det, dtype=np.int64)

    rng_eq = np.random.default_rng(301)
    g_grav_cgs = 6.67430e-8
    m_sun_g = 1.98847e33
    rg_per_msun = g_grav_cgs * m_sun_g / (js.C_CGS**2)

    for i, r in enumerate(all_det):
        src_info = table1[r["source"]]
        d_kpc = src_info["d_kpc"]
        m_msun = src_info["m_msun"]
        # Use measured optically thin index when available, else canonical p = 2.5 (-0.75)
        p_val = 1.0 - 2.0 * r["alpha_thin"] if math.isfinite(r["alpha_thin"]) else 2.5
        p_val = max(p_val, 1.5)
        nu_b = 10.0 ** r["log_nub_hz"]
        s_mjy = r["l_nu_jet"] / (FOUR_PI_KPC2_MJY * d_kpc * d_kpc)
        base = js.equipartition_jet_base(
            flux_mjy=s_mjy,
            dist_kpc=d_kpc,
            p=p_val,
            nu_break_hz=nu_b,
            gamma_min=1.0,
            gamma_max=1.0e6,
            xi_eq=1.0,
        )
        b_c = float(base.b_eq_g)
        r_c = float(base.r_transverse_cm)
        eq_b[i] = b_c
        eq_r[i] = r_c
        eq_r_rg[i] = r_c / (rg_per_msun * m_msun)
        eq_p_used[i] = p_val
        eq_gchar[i] = float(base.gamma_char_break)
        eq_log_nub[i] = r["log_nub_hz"]
        eq_log_lnu[i] = math.log10(r["l_nu_jet"])
        eq_log_lx_ledd[i] = math.log10(r["lx_ledd"])
        eq_is_bh[i] = 1 if r["kind"] == "BH" else 0
        eq_is_bright[i] = 1 if r["radio_track"] == "bright" else 0

        # Monte Carlo uncertainty propagation from (log_nub, L_nu_jet)
        lnub_mc = rng_eq.normal(r["log_nub_hz"], r["log_nub_err"], size=n_mc_eq)
        rel_l = min(r["l_nu_jet_err"] / r["l_nu_jet"], 0.8)
        lnu_mc = r["l_nu_jet"] * np.exp(rng_eq.normal(0.0, rel_l, size=n_mc_eq))
        s_mc = lnu_mc / (FOUR_PI_KPC2_MJY * d_kpc * d_kpc)
        base_mc = js.equipartition_jet_base(
            flux_mjy=s_mc,
            dist_kpc=d_kpc,
            p=p_val,
            nu_break_hz=10.0**lnub_mc,
            gamma_min=1.0,
            gamma_max=1.0e6,
            xi_eq=1.0,
        )
        eq_b_lo[i], eq_b_hi[i] = np.percentile(base_mc.b_eq_g, [15.865, 84.135])
        eq_r_lo[i], eq_r_hi[i] = np.percentile(base_mc.r_transverse_cm, [15.865, 84.135])

    # Verify analytical equipartition scaling B_eq ~ nu_b^1 * L_nu^(-2/(2p+13)) at p = 2.5
    b_ref_1 = float(js.equipartition_jet_base(10.0, 5.0, 2.5, nu_break_hz=1.0e14).b_eq_g)
    b_ref_nu = float(js.equipartition_jet_base(10.0, 5.0, 2.5, nu_break_hz=1.0e15).b_eq_g)
    b_ref_fl = float(js.equipartition_jet_base(100.0, 5.0, 2.5, nu_break_hz=1.0e14).b_eq_g)
    eq_exp_nu_p25 = math.log10(b_ref_nu / b_ref_1)
    eq_exp_lnu_p25 = math.log10(b_ref_fl / b_ref_1)

    # 4. Fig. 5 X-ray jet extrapolation & high-energy cooling-break inversion
    # Include 10 BH detections (excluding GX 339-4 WISE epoch 12, gx339_10a, since Fig. 5 plots
    # WISE epoch 13, gx339_10b) + 2 lower-limit BHs (GS 1354, V4641) + 1 NS (4U 0614) = 13 epochs
    fig5_rows = [
        r
        for r in table2
        if (r["nub_limit"] in {"det", "lower"})
        and r["l_nu_limit"] == "det"
        and math.isfinite(r["lx_ledd"])
        and r["epoch_id"] != "gx339_10a"  # Fig. 5 plots GX 339-4 2010 WISE epoch 13 (gx339_10b)
    ]
    n_f5 = len(fig5_rows)
    f5_lx_ledd = np.empty(n_f5, dtype=np.float64)
    f5_pred_2_10 = np.empty(n_f5, dtype=np.float64)
    f5_pred_5x_exact = np.empty(n_f5, dtype=np.float64)
    f5_pred_5x_box = np.empty(n_f5, dtype=np.float64)
    f5_ecool_kev_exact = np.empty(n_f5, dtype=np.float64)
    f5_ecool_kev_bol5 = np.empty(n_f5, dtype=np.float64)
    f5_is_lower = np.empty(n_f5, dtype=np.int64)
    f5_is_bh = np.empty(n_f5, dtype=np.int64)

    for i, r in enumerate(fig5_rows):
        m_msun = table1[r["source"]]["m_msun"]
        l_edd_p = float(sij.edd_luminosity_erg_s(m_msun, c_edd_override=C_EDD_PAPER))
        nu_b = 10.0 ** r["log_nub_hz"]
        l_nu_b = r["l_nu_jet"]
        l_2_10 = bps.extrapolate_synchrotron_band_luminosity(
            nu_b, l_nu_b, -0.8, 2.0, 10.0, method="exact_integral", bolometric_factor=1.0
        )
        l_5x_ex = 5.0 * l_2_10
        l_5x_bx = bps.extrapolate_synchrotron_band_luminosity(
            nu_b, l_nu_b, -0.8, 2.0, 10.0, method="midpoint_box", bolometric_factor=5.0
        )
        f5_lx_ledd[i] = r["lx_ledd"]
        f5_pred_2_10[i] = l_2_10 / l_edd_p
        f5_pred_5x_exact[i] = l_5x_ex / l_edd_p
        f5_pred_5x_box[i] = l_5x_bx / l_edd_p
        f5_is_lower[i] = 1 if r["nub_limit"] == "lower" else 0
        f5_is_bh[i] = 1 if r["kind"] == "BH" else 0

        # Invert maximum allowed cooling break assuming delta_alpha = -0.5:
        # (a) comparing 5x bolometric extrapolated jet against observed bolometric L_X
        l_obs_bol = r["lx_ledd"] * l_edd_p
        nu_c_bol5 = bps.infer_cooling_break_frequency(
            nu_b, l_nu_b, l_obs_bol, -0.8, 2.0, 10.0, delta_alpha_cool=-0.5, bolometric_factor=5.0
        )
        # (b) comparing direct 2-10 keV jet against direct 2-10 keV observed (= L_obs_bol / 5)
        nu_c_ex = bps.infer_cooling_break_frequency(
            nu_b,
            l_nu_b,
            l_obs_bol / 5.0,
            -0.8,
            2.0,
            10.0,
            delta_alpha_cool=-0.5,
            bolometric_factor=1.0,
        )
        f5_ecool_kev_bol5[i] = nu_c_bol5 / bps.KEV_TO_HZ if math.isfinite(nu_c_bol5) else nu_c_bol5
        f5_ecool_kev_exact[i] = nu_c_ex / bps.KEV_TO_HZ if math.isfinite(nu_c_ex) else nu_c_ex

    # Full 15-point arrays for plotting/verification
    all_bh_15_epochs = np.array([r["epoch_id"] for r in bh_all_lnu])
    all_det_epochs = np.array([r["epoch_id"] for r in all_det])
    f5_epochs = np.array([r["epoch_id"] for r in fig5_rows])

    # Radio-faint L_jet vs L_X arrays (for Fig. 4b)
    lx_faint_paper = np.array(
        [
            r["lx_ledd"]
            * sij.edd_luminosity_erg_s(table1[r["source"]]["m_msun"], c_edd_override=C_EDD_PAPER)
            for r in bh_faint_det
        ],
        dtype=np.float64,
    )
    ljet_faint = np.array(
        [(10.0 ** r["log_nub_hz"]) * r["l_nu_jet"] for r in bh_faint_det], dtype=np.float64
    )
    ns_row = [r for r in table2 if r["kind"] == "NS"][0]
    lx_ns_paper = float(
        ns_row["lx_ledd"]
        * sij.edd_luminosity_erg_s(table1[ns_row["source"]]["m_msun"], c_edd_override=C_EDD_PAPER)
    )
    ljet_ns = float((10.0 ** ns_row["log_nub_hz"]) * ns_row["l_nu_jet"])

    # GRO J0422+32 prose-vs-table luminosity audit
    gro_row = [r for r in table2 if r["epoch_id"] == "groj0422_q"][0]
    gro_lx_table_paper = float(
        gro_row["lx_ledd"]
        * sij.edd_luminosity_erg_s(table1["GRO J0422+32"]["m_msun"], c_edd_override=C_EDD_PAPER)
    )
    gro_lx_prose = 2.3e31

    summary_pop: dict[str, Any] = {
        "n_bh_det": len(bh_det),
        "n_bh_all_lnu": len(bh_all_lnu),
        "n_bh_bright_det": len(bh_bright_det),
        "n_bh_faint_det": len(bh_faint_det),
        "eq13_slope": fit_eq13.slope,
        "eq13_slope_err": fit_eq13.slope_err,
        "eq13_intercept": fit_eq13.intercept,
        "eq13_x_pivot": fit_eq13.x_pivot_log10,
        "eq13_rms_dex": fit_eq13.rms_scatter_dex,
        "eq13_boot_std": fit_eq13.boot_slope_std,
        "fig3r_slope": fit_fig3r.slope,
        "fig3r_slope_err": fit_fig3r.slope_err,
        "fig4a_slope": fit_fig4a.slope,
        "fig4a_slope_err": fit_fig4a.slope_err,
        "fig4a_intercept": fit_fig4a.intercept,
        "fig4a_x_pivot": fit_fig4a.x_pivot_log10,
        "fig4a_rms_dex": fit_fig4a.rms_scatter_dex,
        "fig4a_boot_std": fit_fig4a.boot_slope_std,
        "fig4b_bright_slope": fit_fig4b.slope,
        "fig4b_bright_slope_err": fit_fig4b.slope_err,
        "fig4b_bright_intercept": fit_fig4b.intercept,
        "fig4b_bright_x_pivot": fit_fig4b.x_pivot_log10,
        "fig4b_bright_rms_dex": fit_fig4b.rms_scatter_dex,
        "fig4b_bright_boot_std": fit_fig4b.boot_slope_std,
        "fig4b_bright_pure_h_slope": fit_fig4b_pure_h.slope,
        "fig4b_bright_log_lx_crossover": log_lx_cross_paper,
        "tau_nub_lnu_point": tau_nub_lnu.tau_point,
        "tau_nub_lnu_mean": tau_nub_lnu.tau_mean,
        "tau_nub_lnu_p": tau_nub_lnu.p_value_plus1,
        "tau_nub_lnu_n_inf": tau_nub_lnu.n_inf,
        "tau_nub_lx_point": tau_nub_lx.tau_point,
        "tau_nub_lx_mean": tau_nub_lx.tau_mean,
        "tau_nub_lx_p": tau_nub_lx.p_value_plus1,
        "tau_lnu_lx_point": tau_lnu_lx.tau_point,
        "tau_lnu_lx_mean": tau_lnu_lx.tau_mean,
        "tau_lnu_lx_p": tau_lnu_lx.p_value_plus1,
        "eq_b_exp_nu_p25": eq_exp_nu_p25,
        "eq_b_exp_lnu_p25": eq_exp_lnu_p25,
        "eq_b_min_g": float(np.min(eq_b[eq_is_bh == 1])),
        "eq_b_max_g": float(np.max(eq_b[eq_is_bh == 1])),
        "eq_r_min_rg": float(np.min(eq_r_rg[eq_is_bh == 1])),
        "eq_r_max_rg": float(np.max(eq_r_rg[eq_is_bh == 1])),
        "fig5_box5_to_exact_ratio": float(np.mean(f5_pred_5x_box / f5_pred_2_10)),
        "edd_ratio_paper_to_pure_h": C_EDD_PAPER / sij.C_EDD_PURE_H_ERG_S,
        "groj0422_lx_table_erg_s": gro_lx_table_paper,
        "groj0422_lx_prose_erg_s": gro_lx_prose,
        "groj0422_lx_ratio_table_to_prose": gro_lx_table_paper / gro_lx_prose,
    }

    arrays: dict[str, np.ndarray] = {
        "bh15_epoch_id": all_bh_15_epochs,
        "bh15_log_lnu": x_lnu_15,
        "bh15_log_lnu_err": x_lnu_err_15,
        "bh15_log_lx_ledd": x_lx_15,
        "bh15_log_lx_ledd_err": x_lx_err_15,
        "bh15_log_nub": y_nub_15,
        "bh15_log_nub_err": y_nub_err_15,
        "bh15_nub_cens": y_cens_15,
        "fig4b_bright_log_lx_paper": np.log10(lx_br_paper),
        "fig4b_bright_log_ljet": np.log10(ljet_br),
        "fig4b_faint_log_lx_paper": np.log10(lx_faint_paper),
        "fig4b_faint_log_ljet": np.log10(ljet_faint),
        "fig4b_ns_log_lx_paper": np.array([math.log10(lx_ns_paper)]),
        "fig4b_ns_log_ljet": np.array([math.log10(ljet_ns)]),
        "det_epoch_id": all_det_epochs,
        "det_b_eq_g": eq_b,
        "det_b_eq_lo_g": eq_b_lo,
        "det_b_eq_hi_g": eq_b_hi,
        "det_r_faz_cm": eq_r,
        "det_r_faz_rg": eq_r_rg,
        "det_r_faz_lo_cm": eq_r_lo,
        "det_r_faz_hi_cm": eq_r_hi,
        "det_p_used": eq_p_used,
        "det_gamma_char": eq_gchar,
        "det_log_nub": eq_log_nub,
        "det_log_lnu": eq_log_lnu,
        "det_log_lx_ledd": eq_log_lx_ledd,
        "det_is_bh": eq_is_bh,
        "det_is_bright": eq_is_bright,
        "fig5_epoch_id": f5_epochs,
        "fig5_lx_ledd": f5_lx_ledd,
        "fig5_pred_2_10_ledd": f5_pred_2_10,
        "fig5_pred_5x_exact_ledd": f5_pred_5x_exact,
        "fig5_pred_5x_box_ledd": f5_pred_5x_box,
        "fig5_ecool_kev_exact": f5_ecool_kev_exact,
        "fig5_ecool_kev_bol5": f5_ecool_kev_bol5,
        "fig5_is_lower": f5_is_lower,
        "fig5_is_bh": f5_is_bh,
    }
    return summary_pop, arrays


def run_reproduction(scale: str, out_dir: pathlib.Path) -> dict[str, Any]:
    """Execute the full Russell et al. (2013) analysis pipeline and write outputs."""
    t0 = time.perf_counter()
    cfg = SCALES[scale]
    out_dir.mkdir(parents=True, exist_ok=True)

    table1 = _load_table1(REF_DIR / "table1_sources.csv")
    table2 = _load_table2(REF_DIR / "table2_jet_breaks.csv")
    sed_data = _load_sed_points(REF_DIR / "fig1_sed_points.csv")
    lc_data = _load_4u1543_lc(REF_DIR / "fig2_4u1543_lc.csv")

    sed_fits = _fit_individual_seds(sed_data)
    disc_sub = _analyze_4u1543_disc_subtraction(lc_data)
    theory = _analyze_theory_scaling()
    pop_summary, arrays = _analyze_population_and_equipartition(
        table1,
        table2,
        n_boot=cfg["n_boot"],
        n_mc_tau=cfg["n_mc_tau"],
        n_perm_tau=cfg["n_perm_tau"],
        n_mc_eq=cfg["n_mc_eq"],
    )

    # Save 4U 1543-47 disc subtraction arrays for figures & verification
    bands = ["B", "V", "I", "J", "K"]
    arrays["lc_4u1543_bands"] = np.array(bands)
    arrays["lc_4u1543_disc_frac"] = np.array([disc_sub[b]["disc_fraction"] for b in bands])
    arrays["lc_4u1543_tau_days"] = np.array([disc_sub[b]["tau_days"] for b in bands])
    arrays["lc_4u1543_mag_extrap"] = np.array([disc_sub[b]["mag_disc_extrap"] for b in bands])
    arrays["lc_4u1543_mag_obs"] = np.array([disc_sub[b]["mag_obs"] for b in bands])

    elapsed_s = time.perf_counter() - t0
    summary: dict[str, Any] = {
        "scale": scale,
        "config": cfg,
        "elapsed_s": round(elapsed_s, 3),
        "sed_fits": sed_fits,
        "disc_subtraction_4u1543": disc_sub,
        "theory_scaling": theory,
        "population": pop_summary,
    }

    np.savez_compressed(out_dir / "results.npz", **arrays)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Russell et al. (2013) BHXB jet break reproduction."
    )
    parser.add_argument("--scale", choices=sorted(SCALES.keys()), default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out, scale=args.scale)
    summary = run_reproduction(args.scale, out_dir)
    print(json.dumps(summary["population"], indent=2))
    print(f"Completed scale={args.scale} in {summary['elapsed_s']:.2f} s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
