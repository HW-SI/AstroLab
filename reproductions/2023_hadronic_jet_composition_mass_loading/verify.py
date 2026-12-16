"""Independent quantitative verification for Kantzas et al. (2023) reproduction.

Reads cold numerical outputs from `<out>/results.npz` and compares them against
lossless vector PDF benchmarks in `reference/` plus exact conservation,
invariance, independent `scipy.integrate.quad` quadrature closure, universal
array finiteness, and physical-admissibility laws (V01-V10).

Command:
    python reproductions/2023_hadronic_jet_composition_mass_loading/verify.py
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import time
from collections import defaultdict

import numpy as np
from scipy.integrate import quad

from astrolab.jet_mass_loading import solve_mass_loaded_jet_profile
from astrolab.jet_thermodynamics import (
    C_CGS,
    M_E_CGS,
    M_P_CGS,
    ME_C2_KEV,
    MP_C2_ERG,
    MP_ME_RATIO,
    maxwell_juttner_mean_lorentz,
    specific_enthalpy,
)

BASE_DIR = pathlib.Path(__file__).resolve().parent
REF_DIR = BASE_DIR / "reference"


def _load_eta_pdf() -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray]]:
    grouped: dict[tuple[str, int], list[tuple[float, float]]] = defaultdict(list)
    with open(REF_DIR / "fig1_a1_specific_enthalpy_pdf.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            grouped[(row["panel"], int(row["curve_index"]))].append(
                (float(row["eta_e"]), float(row["h_pdf"]))
            )
    return {
        k: (np.array([p[0] for p in v]), np.array([p[1] for p in v])) for k, v in grouped.items()
    }


def _load_b4_pdf() -> dict[str, np.ndarray]:
    cols: dict[str, list[float]] = defaultdict(list)
    with open(REF_DIR / "figb4_steady_mu_evolution_pdf.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for k in ("z_rg", "mu", "gamma", "sigma", "h"):
                cols[k].append(float(row[k]))
    return {k: np.array(v, dtype=np.float64) for k, v in cols.items()}


def _all_finite(*arrays: np.ndarray) -> bool:
    return all(bool(np.all(np.isfinite(a))) for a in arrays)


def verify(out_dir: pathlib.Path | None = None) -> dict[str, object]:
    t0 = time.perf_counter()
    target_dir = BASE_DIR / "outputs" if out_dir is None else out_dir.resolve()
    data = np.load(target_dir / "results.npz")
    ref_eta = _load_eta_pdf()
    ref_b4 = _load_b4_pdf()

    # Universal upfront finiteness gate over EVERY saved numeric array in results.npz
    non_finite_keys = [
        k
        for k in data.files
        if np.issubdtype(data[k].dtype, np.number) and not np.all(np.isfinite(data[k]))
    ]
    all_npz_finite = len(non_finite_keys) == 0

    checks: list[dict[str, object]] = []

    def record(cid: str, name: str, passed: bool, metric: str, detail: str) -> None:
        checks.append(
            {
                "id": cid,
                "name": name,
                "ok": bool(passed and all_npz_finite),
                "metric": (
                    metric if all_npz_finite else f"NON-FINITE NPZ KEYS: {non_finite_keys[:4]}"
                ),
                "detail": detail,
            }
        )

    # ------------------------------------------------------------------
    # V01: Fig. 1 & Fig. A1 specific enthalpy vs. 900 vector PDF vertices
    # ------------------------------------------------------------------
    eta_grid = data["eta_grid"]
    finite_ok = _all_finite(eta_grid)
    max_rel_all = 0.0
    n_vertices = 0
    n_groups = 0
    eta_range_ok = True
    for (pid, c_idx), (eta_ref, h_ref) in ref_eta.items():
        h_arr = data[f"{pid}_h"][c_idx]
        if not (_all_finite(h_arr) and bool(np.all(h_arr > 0.0))):
            finite_ok = False
        if eta_ref.size != 50 or eta_ref[0] < 0.09 or eta_ref[-1] > 1.1e7:
            eta_range_ok = False
        h_model = np.interp(np.log10(eta_ref), np.log10(eta_grid), h_arr)
        rel = float(np.max(np.abs(h_model - h_ref) / h_ref))
        if not np.isfinite(rel):
            finite_ok = False
        max_rel_all = max(max_rel_all, rel)
        n_vertices += eta_ref.size
        n_groups += 1
    record(
        "V01",
        "Fig. 1 & A1 vector PDF specific enthalpy match",
        finite_ok
        and eta_range_ok
        and n_groups == 18
        and n_vertices == 900
        and max_rel_all < 5.0e-5,
        f"max_rel_err={max_rel_all:.2e} ({n_groups}x50={n_vertices} vertices)",
        (
            "Cold h(eta_e) across 6 panels of Fig. 1 (p=2.2) & Fig. A1 (p=1.7) "
            "vs. lossless vector PDFs."
        ),
    )

    # ------------------------------------------------------------------
    # V02: Fig. 1c proton-mean forensic discriminator (eps_p,max=1e7 vs caption 100)
    # ------------------------------------------------------------------
    eta_1c, h_1c_ref = ref_eta[("fig1c_p2.2_gemin1.5_gpav5", 0)]
    h_1c_inferred = np.interp(
        np.log10(eta_1c), np.log10(eta_grid), data["fig1c_p2.2_gemin1.5_gpav5_h"][0]
    )
    h_1c_cap_hard = np.interp(np.log10(eta_1c), np.log10(eta_grid), data["fig1c_caption100_h_c0"])
    h_1c_cap_exp = np.interp(
        np.log10(eta_1c), np.log10(eta_grid), data["fig1c_caption100_exp_h_c0"]
    )
    err_inferred = float(np.max(np.abs(h_1c_inferred - h_1c_ref) / h_1c_ref))
    err_cap_hard = float(abs(h_1c_cap_hard[0] - h_1c_ref[0]) / h_1c_ref[0])
    err_cap_exp = float(abs(h_1c_cap_exp[0] - h_1c_ref[0]) / h_1c_ref[0])
    gp_inferred = float(data["fig1c_p2.2_gemin1.5_gpav5_gp_mean"])
    gp_cap_hard = float(data["fig1c_caption100_gp_mean_hard"])
    gp_cap_exp = float(data["fig1c_caption100_gp_mean_exp"])
    record(
        "V02",
        "Fig. 1c caption vs. vector PDF proton-mean discriminator",
        err_inferred < 5.0e-5
        and err_cap_hard > 0.40
        and err_cap_exp > 0.45
        and abs(gp_inferred - 5.761135) < 1.0e-4,
        f"err_1e7={err_inferred:.2e}, err_cap100(hard/exp)={err_cap_hard:.1%}/{err_cap_exp:.1%}",
        (
            f"Vector PDF matches hard eps_p,max=1e7 (<eps_p>={gp_inferred:.4f}) "
            f"vs caption eps_p,max=100 (hard={gp_cap_hard:.4f}, exp={gp_cap_exp:.4f})."
        ),
    )

    # ------------------------------------------------------------------
    # V03: Fig. B4 steady-state 80-point vector benchmark & exact Bernoulli conservation
    # ------------------------------------------------------------------
    z_b4 = data["z_b4"]
    g_b4 = data["b4_gamma"]
    s_b4 = data["b4_sigma"]
    h_b4 = data["b4_h"]
    mu_b4 = data["b4_mu"]

    z_b4_match = float(np.max(np.abs(z_b4 - ref_b4["z_rg"]) / ref_b4["z_rg"]))
    mu_recomp = g_b4 * (1.0 + s_b4) * (1.0 + h_b4)
    mu_cons_err = float(np.max(np.abs(mu_recomp - mu_b4[0]) / mu_b4[0]))
    mu_arr_err = float(np.max(np.abs(mu_b4 - mu_recomp) / mu_recomp))

    pre_b4 = z_b4 <= 1.0e3
    post_b4 = ~pre_b4
    g_rel_err = float(np.max(np.abs(g_b4 - ref_b4["gamma"]) / ref_b4["gamma"]))
    s_pre_err = float(
        np.max(np.abs(s_b4[pre_b4] - ref_b4["sigma"][pre_b4]) / ref_b4["sigma"][pre_b4])
    )
    h_pre_err = float(np.max(np.abs(h_b4[pre_b4] - ref_b4["h"][pre_b4]) / ref_b4["h"][pre_b4]))
    s_post_err = float(
        np.max(np.abs(s_b4[post_b4] - ref_b4["sigma"][post_b4]) / ref_b4["sigma"][post_b4])
    )
    h_post_err = float(np.max(np.abs(h_b4[post_b4] - ref_b4["h"][post_b4]) / ref_b4["h"][post_b4]))
    mu_b4_err = float(np.max(np.abs(mu_b4 - ref_b4["mu"]) / ref_b4["mu"]))
    record(
        "V03",
        "Fig. B4 steady-state vector benchmark & Bernoulli conservation",
        _all_finite(z_b4, g_b4, s_b4, h_b4, mu_b4)
        and z_b4_match < 1.0e-3
        and mu_cons_err < 1.0e-10
        and mu_arr_err < 1.0e-12
        and g_rel_err < 0.015
        and s_pre_err < 0.08
        and h_pre_err < 0.02
        and s_post_err < 0.02
        and h_post_err < 0.05
        and mu_b4_err < 0.035,
        (
            f"cons={mu_cons_err:.1e}, mu={mu_b4_err:.3f}, g={g_rel_err:.3f}, "
            f"s(pre/post)={s_pre_err:.3f}/{s_post_err:.3f}, "
            f"h(pre/post)={h_pre_err:.3f}/{h_post_err:.3f}"
        ),
        (
            "Exact multiplicative Bernoulli conservation; 2.8% mu & 3.7% h_post offsets "
            "match filename int(32.9)->32 truncation & dge=1.001 drift."
        ),
    )

    # ------------------------------------------------------------------
    # V04: Full-domain hot vs. cold magnetization parameterization audit
    # ------------------------------------------------------------------
    b4_pdf_mult_err = float(
        np.max(
            np.abs(ref_b4["gamma"] * (1.0 + ref_b4["sigma"]) * (1.0 + ref_b4["h"]) - ref_b4["mu"])
            / ref_b4["mu"]
        )
    )
    b4_pdf_add_err = float(
        np.max(
            np.abs(ref_b4["gamma"] * (ref_b4["sigma"] + ref_b4["h"] + 1.0) - ref_b4["mu"])
            / ref_b4["mu"]
        )
    )
    b10_add_rel = (
        data["gam_b10"] * (data["sig_b10"] + data["h_b10"] + 1.0) - data["mu_b10_poly"]
    ) / data["mu_b10_poly"]
    b10_mult_rel = (
        data["gam_b10"] * (1.0 + data["sig_b10"]) * (1.0 + data["h_b10"]) - data["mu_b10_poly"]
    ) / data["mu_b10_poly"]
    b10_add_rms = float(np.sqrt(np.mean(b10_add_rel**2)))
    b10_mult_rms = float(np.sqrt(np.mean(b10_mult_rel**2)))
    b10_add_max = float(np.max(np.abs(b10_add_rel)))
    b10_mult_max = float(np.max(np.abs(b10_mult_rel)))
    record(
        "V04",
        "Full-domain Bernoulli parameterization audit (B4 hot vs. B10 cold sigma)",
        b4_pdf_mult_err < 1.0e-4
        and b4_pdf_add_err > 0.50
        and b10_add_rms < 0.05
        and b10_mult_rms > 0.12
        and b10_mult_max > 0.25,
        (
            f"B4_mult={b4_pdf_mult_err:.1e}/add={b4_pdf_add_err:.2f}; "
            f"B10_RMS(add/mult)={b10_add_rms:.3f}/{b10_mult_rms:.3f} "
            f"(max {b10_add_max:.3f}/{b10_mult_max:.3f})"
        ),
        (
            "Across full domains, B4's sigma curve uses hot sigma (multiplicative mu), "
            "whereas B10's polynomials use cold sigma_c (additive mu)."
        ),
    )

    # ------------------------------------------------------------------
    # V05: Fig. 4 mass-loading density boost f_rho=10 & full wind-dilution law
    # ------------------------------------------------------------------
    z_ml = data["z_ml"]
    rho_ratio = data["ml_eta1_rho_rel"] / data["ml_eta1_rho_noload_rel"]
    pre_m = z_ml <= 100.0
    post_m = z_ml >= 1.0e4
    err_pre_boost = float(np.max(np.abs(rho_ratio[pre_m] - 1.0)))
    err_post_boost = float(np.max(np.abs(rho_ratio[post_m] - 10.0)))
    mono_boost = bool(np.all(np.diff(rho_ratio) >= -1.0e-12))

    boost_1e4 = data["ml_eta1e4_boost"]
    eta0_val = 1.0e4
    added_ep = (boost_1e4 - 1.0) * (M_P_CGS + eta0_val * M_E_CGS) / (M_P_CGS + M_E_CGS)
    eta_expected = (eta0_val + added_ep) / (1.0 + added_ep)
    eta_formula_err = float(np.max(np.abs(data["ml_eta1e4_eta_e"] - eta_expected) / eta_expected))
    mass_flux_err = float(np.max(np.abs(data["ml_eta1_mass_flux_ratio"] - rho_ratio)))
    record(
        "V05",
        "Fig. 4 density boost f_rho=10 & full-grid neutral wind dilution",
        err_pre_boost < 1.0e-12
        and err_post_boost < 1.0e-12
        and mono_boost
        and eta_formula_err < 1.0e-12
        and mass_flux_err < 1.0e-12,
        (
            f"pre={err_pre_boost:.1e}, post={err_post_boost:.1e}, "
            f"eta_law_err={eta_formula_err:.1e}, eta_end={data['ml_eta1e4_eta_e'][-1]:.1f}"
        ),
        (
            "Density boost transitions monotonically 1->10 across [1e2, 1e4] r_g "
            "and neutral e-p wind dilution matches analytic law across all z."
        ),
    )

    # ------------------------------------------------------------------
    # V06: Raw B10 x=2 discontinuity, saved-vs-recomputed mu & post-loading re-acceleration
    # ------------------------------------------------------------------
    sig_jump = float((data["sig_post_raw"][0] - data["sig_b10"][-1]) / data["sig_b10"][-1])
    h_jump = float((data["h_post_raw"][0] - data["h_b10"][-1]) / data["h_b10"][-1])
    sig_x0_err = abs(float(data["sig_b10"][0]) - 10.0**0.563) / (10.0**0.563)
    h_x0_err = abs(float(data["h_b10"][0]) - 10.0 ** (-1.826)) / (10.0 ** (-1.826))

    mu_saved = data["ml_eta1_mu"]
    mu_recomp_all = data["ml_eta1_gamma"] * (data["ml_eta1_sigma"] + data["ml_eta1_h"] + 1.0)
    mu_save_err = float(np.max(np.abs(mu_saved - mu_recomp_all) / mu_recomp_all))
    post_ml = z_ml > 1.0e4
    mu_post_const_err = float(
        np.max(
            np.abs(mu_recomp_all[post_ml] - mu_recomp_all[post_ml][0]) / mu_recomp_all[post_ml][0]
        )
    )
    reaccel = bool(np.all(np.diff(data["ml_eta1_gamma"][post_ml]) > 0.0))
    record(
        "V06",
        "Raw B10 x=2 discontinuity, mu consistency & post-loading re-acceleration",
        abs(sig_jump - 0.01158) < 2.0e-3
        and abs(h_jump + 0.2449) < 5.0e-3
        and sig_x0_err < 1.0e-12
        and h_x0_err < 1.0e-12
        and mu_save_err < 1.0e-12
        and mu_post_const_err < 1.0e-11
        and reaccel,
        (
            f"x=2 jump: dsig={sig_jump:+.2%}, dh={h_jump:+.2%}; "
            f"mu_err={mu_save_err:.1e}; post_const={mu_post_const_err:.1e}"
        ),
        (
            "Verifies analytic B10 endpoints, raw x=2 jump, saved-vs-recomputed mu "
            "across all z, and post-loading d gamma/dz > 0."
        ),
    )

    # ------------------------------------------------------------------
    # V07: Appendix C guard (Figs. C1 & C2) + cross-grid invariance test
    # ------------------------------------------------------------------
    post_diss = z_ml > 100.0
    raw3_ratio = float(np.max(data["appc_gacc3_raw_mu"]) / data["appc_gacc3_raw_mu"][0])
    raw10_ratio = float(np.max(data["appc_gacc10_raw_mu"]) / data["appc_gacc10_raw_mu"][0])
    grd3_mu_saved = data["appc_gacc3_grd_mu"]
    grd10_mu_saved = data["appc_gacc10_grd_mu"]
    grd3_mu = data["appc_gacc3_grd_gamma"] * (
        data["appc_gacc3_grd_sigma"] + data["appc_gacc3_grd_h"] + 1.0
    )
    grd10_mu = data["appc_gacc10_grd_gamma"] * (
        data["appc_gacc10_grd_sigma"] + data["appc_gacc10_grd_h"] + 1.0
    )
    grd3_save_err = float(np.max(np.abs(grd3_mu_saved - grd3_mu) / grd3_mu))
    grd10_save_err = float(np.max(np.abs(grd10_mu_saved - grd10_mu) / grd10_mu))
    grd3_dmu = float(np.max(np.diff(grd3_mu)))
    grd10_dmu = float(np.max(np.diff(grd10_mu)))
    floor3 = float(
        np.min(
            data["appc_gacc3_grd_h"][post_diss] / (data["appc_gacc3_grd_sigma"][post_diss] / 100.0)
        )
    )
    floor10 = float(
        np.min(
            data["appc_gacc10_grd_h"][post_diss]
            / (data["appc_gacc10_grd_sigma"][post_diss] / 100.0)
        )
    )

    h0_100 = float(
        specific_enthalpy(1.0e4, float(maxwell_juttner_mean_lorentz(100.0 / ME_C2_KEV)), 1.0)
    )
    z_sp = np.array([100.0, 10000.0, 10001.0])
    z_dn = np.unique(
        np.concatenate([np.geomspace(6.0, 1.0e8, 300), z_sp, [100.0 * 10.0**1.92197381]])
    )
    p_sp = solve_mass_loaded_jet_profile(
        z_sp, sigma0=5.0, gamma_acc=3.0, h0=h0_100, eta_e0=1.0e4, constrain_h=True
    )
    p_dn = solve_mass_loaded_jet_profile(
        z_dn, sigma0=5.0, gamma_acc=3.0, h0=h0_100, eta_e0=1.0e4, constrain_h=True
    )
    grid_inv_err = max(
        float(abs(p_sp.mu[j] - p_dn.mu[int(np.argmin(np.abs(z_dn - zv)))]) / p_sp.mu[j])
        for j, zv in enumerate(z_sp)
    )
    dn_dmu = float(np.max(np.diff(p_dn.mu)))
    record(
        "V07",
        "Appendix C artificial mass-loss guard & cross-grid invariance",
        _all_finite(grd3_mu_saved, grd10_mu_saved, grd3_mu, grd10_mu)
        and raw3_ratio > 2.0
        and raw10_ratio > 1.4
        and grd3_save_err < 1.0e-12
        and grd10_save_err < 1.0e-12
        and grd3_dmu <= 1.0e-12
        and grd10_dmu <= 1.0e-12
        and dn_dmu <= 1.0e-12
        and floor3 >= 1.0 - 1.0e-12
        and floor10 >= 1.0 - 1.0e-12
        and grid_inv_err < 1.0e-13,
        (
            f"raw={raw3_ratio:.2f}x/{raw10_ratio:.2f}x; "
            f"max_dmu={max(grd3_dmu, grd10_dmu, dn_dmu):.1e}; grid_inv={grid_inv_err:.1e}"
        ),
        (
            "Continuous Eq. (C1) running-minimum envelope enforces non-increasing mu, "
            "h >= sigma/100, and exact cross-grid invariance."
        ),
    )

    # ------------------------------------------------------------------
    # V08: Discussion Fig. 9 f_heat dissipation invariance & exact ramp shape
    # ------------------------------------------------------------------
    fh_vals = data["f_heat_values"]
    fh_s = data["fheat_sigma"]
    fh_h = data["fheat_h"]
    fh_g = data["fheat_gamma"]
    fh_mu = data["fheat_mu"]
    sum_base = fh_s[0] + fh_h[0]
    ramp_expected = np.where(z_ml >= 100.0, np.tanh((z_ml - 100.0) / 100.0) ** 2, 0.0)
    max_sum_err = 0.0
    max_mu_err = 0.0
    max_ramp_err = 0.0
    h_peaks = [float(np.max(fh_h[0]))]
    for i in range(1, fh_s.shape[0]):
        max_sum_err = max(
            max_sum_err, float(np.max(np.abs((fh_s[i] + fh_h[i]) - sum_base) / sum_base))
        )
        mu_i = fh_g[i] * (fh_s[i] + fh_h[i] + 1.0)
        max_mu_err = max(max_mu_err, float(np.max(np.abs(mu_i - fh_mu[0]) / fh_mu[0])))
        dh_expected = float(fh_vals[i]) * fh_s[0] * ramp_expected
        dh_got = fh_h[i] - fh_h[0]
        max_ramp_err = max(
            max_ramp_err,
            float(np.max(np.abs(dh_got - dh_expected) / np.maximum(fh_s[0], 1.0e-30))),
        )
        h_peaks.append(float(np.max(fh_h[i])))
    peaks_strict_inc = all(b > a for a, b in zip(h_peaks[:-1], h_peaks[1:]))
    record(
        "V08",
        "Discussion Fig. 9 f_heat invariance & pointwise ramp shape",
        _all_finite(fh_s, fh_h, fh_g, fh_mu)
        and max_sum_err < 1.0e-12
        and max_mu_err < 1.0e-12
        and max_ramp_err < 1.0e-12
        and peaks_strict_inc
        and h_peaks[-1] > 10.0 * h_peaks[0],
        f"sum_err={max_sum_err:.1e}, mu_err={max_mu_err:.1e}, ramp_err={max_ramp_err:.1e}",
        (
            "Conserves sigma + h, gamma, and mu identically while matching "
            "pointwise f_heat * sigma_0 * tanh^2((z-z_diss)/z_diss)."
        ),
    )

    # ------------------------------------------------------------------
    # V09: Proton budget, closed-form h_crit_matrix & full-zone scipy.quad audit (all 6 SEDs)
    # ------------------------------------------------------------------
    h_cr = data["h_crisis_grid"]
    ge_cr = data["eps_e_crisis_grid"]
    eta_cr = data["eta_crisis_values"]
    pfrac = data["proton_power_fraction"]
    hcrit_saved = data["h_crit_matrix"]
    mu_ref = float(data["mu_crisis_ref"])

    cutoff_ok = _all_finite(h_cr, ge_cr, eta_cr, pfrac, hcrit_saved)
    max_linear_err = 0.0
    max_hcrit_err = 0.0
    for i_e, eta_v in enumerate(eta_cr):
        for i_g, ge_v in enumerate(ge_cr):
            # Independent closed-form h_crit reconstruction (no call to production helper)
            hc = (4.0 / 3.0) * (float(ge_v) - 1.0) / (1.0 + MP_ME_RATIO / float(eta_v))
            max_hcrit_err = max(max_hcrit_err, abs(float(hcrit_saved[i_e, i_g]) - hc))
            y = pfrac[i_e, i_g, :]
            below = h_cr <= hc * (1.0 - 1.0e-9)
            above = h_cr >= hc * (1.0 + 1.0e-6)
            if np.any(below) and np.max(np.abs(y[below])) > 0.0:
                cutoff_ok = False
            if np.any(above):
                y_th = (h_cr[above] - hc) / mu_ref
                max_linear_err = max(max_linear_err, float(np.max(np.abs(y[above] - y_th) / y_th)))

    sed_ids = (
        "sed_steady_eta1",
        "sed_steady_eta1e4",
        "sed_ml_eta1",
        "sed_ml_eta1_guarded",
        "sed_ml_eta1e4",
        "sed_ml_eta1e4_guarded",
    )
    z_sed = data["z_sed"]
    max_nt_frac = 0.0
    max_ue_over_budget = 0.0
    max_base_th_err = 0.0
    max_down_budget_res = 0.0
    max_signed_res = 0.0
    max_rho_err = 0.0
    max_quad_up_err = 0.0
    max_quad_np_err = 0.0
    all_zone_states_ok = True
    n_active_zones_checked = 0

    for sid in sed_ids:
        rho_s = data[f"{sid}_rho"]
        ne_s = data[f"{sid}_n_e"]
        np_s = data[f"{sid}_n_p"]
        h_s = data[f"{sid}_h"]
        ue_s = data[f"{sid}_u_e"]
        up_s = data[f"{sid}_u_p"]
        up_sig_s = data[f"{sid}_u_p_signed"]
        kp_s = data[f"{sid}_k_p"]
        np_nt_s = data[f"{sid}_n_p_nt"]
        np_cold_s = data[f"{sid}_n_p_cold"]
        emin_s = data[f"{sid}_eps_p_min"]
        emax_s = data[f"{sid}_eps_p_max"]
        fpl_s = data[f"{sid}_f_pl_eff"]
        feas_s = data[f"{sid}_feasible"]

        if not _all_finite(
            rho_s,
            ne_s,
            np_s,
            h_s,
            ue_s,
            up_s,
            up_sig_s,
            kp_s,
            np_nt_s,
            np_cold_s,
            emin_s,
            emax_s,
            fpl_s,
        ):
            all_zone_states_ok = False
            continue
        if not (
            bool(np.all(feas_s == 1))
            and bool(np.all(ne_s > 0.0))
            and bool(np.all(np_s > 0.0))
            and bool(np.all(rho_s > 0.0))
            and bool(np.all(ue_s > 0.0))
            and bool(np.all((fpl_s >= 0.0) & (fpl_s <= 0.1 + 1.0e-12)))
        ):
            all_zone_states_ok = False

        rho_recomp = ne_s * M_E_CGS + np_s * M_P_CGS
        max_rho_err = max(max_rho_err, float(np.max(np.abs(rho_s - rho_recomp) / rho_recomp)))

        h_tot_e = h_s * rho_s * C_CGS**2
        ue_ratio = (4.0 / 3.0) * ue_s / h_tot_e
        max_ue_over_budget = max(max_ue_over_budget, float(np.max(ue_ratio)))

        for j in range(rho_s.size):
            if (
                np_nt_s[j] < 0.0
                or np_cold_s[j] < 0.0
                or abs(np_nt_s[j] + np_cold_s[j] - np_s[j]) / np_s[j] > 1.0e-11
            ):
                all_zone_states_ok = False
            max_nt_frac = max(max_nt_frac, float(np_nt_s[j] / np_s[j]))

            if z_sed[j] < 100.0:
                # Base zones: pure thermal electrons matching h0, zero non-thermal protons
                base_err = abs(float(ue_ratio[j]) - 1.0)
                max_base_th_err = max(max_base_th_err, base_err)
                if (
                    up_s[j] != 0.0
                    or up_sig_s[j] != 0.0
                    or kp_s[j] != 0.0
                    or np_nt_s[j] != 0.0
                    or fpl_s[j] != 0.0
                ):
                    all_zone_states_ok = False
            else:
                signed_exp = (float(h_tot_e[j]) - (4.0 / 3.0) * float(ue_s[j])) / (5.0 / 3.0)
                max_signed_res = max(
                    max_signed_res,
                    abs(float(up_sig_s[j]) - signed_exp) / max(float(h_tot_e[j]), 1.0e-30),
                )
                up_exp = max(0.0, signed_exp)
                max_down_budget_res = max(
                    max_down_budget_res,
                    abs(float(up_s[j]) - up_exp) / max(float(h_tot_e[j]), 1.0e-30),
                )
                if up_s[j] <= 0.0:
                    if kp_s[j] != 0.0 or np_nt_s[j] != 0.0:
                        all_zone_states_ok = False
                else:
                    if kp_s[j] <= 0.0:
                        all_zone_states_ok = False
                    else:
                        n_active_zones_checked += 1
                        lo_j = float(emin_s[j])
                        hi_j = float(emax_s[j])
                        kp_j = float(kp_s[j])
                        u_lo = float(np.log(lo_j))
                        u_hi = float(np.log(lo_j + 60.0 * hi_j))
                        i_n_q, _ = quad(
                            lambda u, eh=hi_j: np.exp((1.0 - 2.2) * u - np.exp(u) / eh),
                            u_lo,
                            u_hi,
                            epsrel=1.0e-9,
                            limit=200,
                        )
                        i_k_q, _ = quad(
                            lambda u, eh=hi_j: np.expm1(u)
                            * np.exp((1.0 - 2.2) * u - np.exp(u) / eh),
                            u_lo,
                            u_hi,
                            epsrel=1.0e-9,
                            limit=200,
                        )
                        max_quad_np_err = max(
                            max_quad_np_err,
                            abs(kp_j * i_n_q - float(np_nt_s[j])) / float(np_nt_s[j]),
                        )
                        max_quad_up_err = max(
                            max_quad_up_err,
                            abs(kp_j * MP_C2_ERG * i_k_q - float(up_s[j])) / float(up_s[j]),
                        )

    record(
        "V09",
        "Full-zone proton/electron budget, h_crit & independent scipy.quad audit",
        cutoff_ok
        and max_hcrit_err < 1.0e-13
        and max_linear_err < 1.0e-12
        and all_zone_states_ok
        and n_active_zones_checked >= 50
        and max_rho_err < 1.0e-12
        and max_base_th_err < 1.0e-5
        and max_ue_over_budget <= 1.0 + 1.0e-5
        and max_signed_res < 1.0e-12
        and max_down_budget_res < 1.0e-12
        and max_nt_frac <= 0.5 + 1.0e-8
        and max_quad_up_err < 1.0e-6
        and max_quad_np_err < 1.0e-6,
        (
            f"zones={n_active_zones_checked}, max(n_NT/n_p)={max_nt_frac:.3f}, "
            f"base_err={max_base_th_err:.1e}, down_err={max_down_budget_res:.1e}, "
            f"quad(Up/np)={max_quad_up_err:.1e}/{max_quad_np_err:.1e}"
        ),
        (
            "Audits all base/downstream/inactive zones across 6 SEDs, "
            "closed-form h_crit, density closure, and independent scipy.quad."
        ),
    )

    # ------------------------------------------------------------------
    # V10: Clean-room multi-zone SED scaling across all 3 guard regimes at fixed 1 & 10 TeV
    # ------------------------------------------------------------------
    e_gam = data["e_gamma_gev"]
    idx_1tev = int(np.argmin(np.abs(e_gam - 1.0e3)))
    idx_10tev = int(np.argmin(np.abs(e_gam - 1.0e4)))
    band_mask = (e_gam >= 1.0e2) & (e_gam <= 1.0e4)

    all_arrays_valid = True
    for sid in sed_ids:
        for arr_key in ("nu_fnu_syn_base", "nu_fnu_syn_outer", "nu_fnu_pp", "l_syn_lab_zones"):
            arr = data[f"{sid}_{arr_key}"]
            if not (_all_finite(arr) and bool(np.all(arr >= 0.0))):
                all_arrays_valid = False
        l_tot = float(data[f"{sid}_l_syn_lab_total"])
        l_sum = float(np.sum(data[f"{sid}_l_syn_lab_zones"]))
        if not (
            np.isfinite(l_tot) and l_tot >= 0.0 and abs(l_tot - l_sum) <= 1.0e-12 * max(l_sum, 1.0)
        ):
            all_arrays_valid = False

    s_st_1 = float(np.max(data["sed_steady_eta1_nu_fnu_syn_base"]))
    s_st_1e4 = float(np.max(data["sed_steady_eta1e4_nu_fnu_syn_base"]))
    pp_st_1_1tev = float(data["sed_steady_eta1_nu_fnu_pp"][idx_1tev])
    pp_st_1e4_1tev = float(data["sed_steady_eta1e4_nu_fnu_pp"][idx_1tev])
    pp_ml_1_1tev = float(data["sed_ml_eta1_nu_fnu_pp"][idx_1tev])
    pp_ml_1_grd_1tev = float(data["sed_ml_eta1_guarded_nu_fnu_pp"][idx_1tev])
    pp_ml_1e4_1tev = float(data["sed_ml_eta1e4_nu_fnu_pp"][idx_1tev])
    pp_ml_1e4_grd_1tev = float(data["sed_ml_eta1e4_guarded_nu_fnu_pp"][idx_1tev])
    pp_ml_1_10tev = float(data["sed_ml_eta1_nu_fnu_pp"][idx_10tev])
    pp_ml_1e4_10tev = float(data["sed_ml_eta1e4_nu_fnu_pp"][idx_10tev])
    pp_ml_1_grd_10tev = float(data["sed_ml_eta1_guarded_nu_fnu_pp"][idx_10tev])
    pp_ml_1e4_grd_10tev = float(data["sed_ml_eta1e4_guarded_nu_fnu_pp"][idx_10tev])

    def _band_flux(sid: str) -> float:
        y = data[f"{sid}_nu_fnu_pp"][band_mask]
        e = e_gam[band_mask]
        return float(np.trapezoid(y / e, e))

    syn_pair_boost = s_st_1e4 / s_st_1
    steady_1tev_ratio = pp_st_1_1tev / pp_st_1e4_1tev
    ml_ungrd_1tev = pp_ml_1e4_1tev / pp_ml_1_1tev
    ml_ungrd_10tev = pp_ml_1e4_10tev / pp_ml_1_10tev
    ml_cond_1tev = pp_ml_1e4_grd_1tev / pp_ml_1_1tev
    ml_sym_1tev = pp_ml_1e4_grd_1tev / pp_ml_1_grd_1tev
    ml_sym_10tev = pp_ml_1e4_grd_10tev / pp_ml_1_grd_10tev
    band_ungrd = _band_flux("sed_ml_eta1e4") / _band_flux("sed_ml_eta1")

    # Explicit global synchrotron power diagnostic (non-cooling optically thin check)
    l_base = float(data["l_base_one_sided_lab"])
    l_syn_steady_1e4_ratio = float(data["sed_steady_eta1e4_l_syn_lab_total"]) / l_base
    l_syn_ml_1e4_ratio = float(data["sed_ml_eta1e4_l_syn_lab_total"]) / l_base

    edges = data["z_sed_edges"]
    domain_ok = (
        abs(float(edges[0]) - 6.0) < 1.0e-12
        and abs(float(edges[-1]) - 1.0e6) < 1.0e-6
        and bool(np.any(np.abs(edges - 100.0) < 1.0e-10))
        and bool(np.any(np.abs(edges - 1.0e4) < 1.0e-8))
    )

    record(
        "V10",
        "Multi-zone SED scaling at 1 & 10 TeV across unguarded, conditional & symmetric guard",
        all_arrays_valid
        and domain_ok
        and abs(float(e_gam[idx_1tev]) - 1.0e3) < 1.0e-6
        and abs(float(e_gam[idx_10tev]) - 1.0e4) < 1.0e-6
        and syn_pair_boost > 100.0
        and steady_1tev_ratio > 1.5
        and ml_ungrd_1tev > 50.0
        and ml_ungrd_10tev > 50.0
        and ml_cond_1tev > 20.0
        and 0.1 < ml_sym_1tev < 1.0
        and 0.1 < ml_sym_10tev < 1.0
        and band_ungrd > 50.0
        and l_syn_steady_1e4_ratio > 1.0
        and l_syn_ml_1e4_ratio > 1.0,
        (
            f"syn={syn_pair_boost:.0f}x; 1TeV steady={steady_1tev_ratio:.1f}x; "
            f"ML ungrd={ml_ungrd_1tev:.0f}x, cond={ml_cond_1tev:.0f}x, "
            f"sym={ml_sym_1tev:.3f}x; Lsyn/Lbase={l_syn_ml_1e4_ratio:.1f}x"
        ),
        (
            "Verifies unguarded & conditional-guard TeV reversal, symmetric-guard flip "
            "(<1x), and logs optically thin global L_syn/L_base."
        ),
    )

    all_ok = all(bool(c["ok"]) for c in checks) and all_npz_finite
    report: dict[str, object] = {
        "ok": all_ok,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "passed": sum(1 for c in checks if c["ok"]),
        "total": len(checks),
        "checks": checks,
    }
    (target_dir / "verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Kantzas et al. (2023) reproduction.")
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()
    res = verify(args.out)
    print(json.dumps(res, indent=2))
    if not res["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
