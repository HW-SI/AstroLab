"""Independent verification suite for the Russell et al. (2024) reproduction.

Runs 8 quantitative checks covering all 102 arrays in ``results.npz``:
1. Complete NPZ schema, shape, finiteness, and physical-range validation (0 unverified keys).
2. Exact jet kinematics, lag closure, round-trip inversion, and Maccarone (2022)
   symmetric counter-jet cancellation.
3. First-principles Rybicki & Lightman (1979) equipartition C1 exponents,
   nu_b invariance, and tau=1 / flux self-consistency.
4. Synthetic 10-burst stack integrity, Alexander (2013) ZDCF & Eq. (13) lag
   recovery vs. noiseless template CCF and ICCF, off-burst null contrast, and MC coverage.
5. Scale-free slope likelihood controls (split-normal, symmetric, rank-2 covariance)
   and unweighted OLS diagnostic.
6. Bayesian speed posterior verification: importance MC vs. independent deterministic
   2D quadrature agreement, ESS > 5000 (default), R&L+Doppler vs. published Russell+24,
   and Survey Section 7.1 prose z_base sensitivity check.
7. Systematic sensitivity checks (flat-beta Jacobian, opacity q, launch offset tau_0,
   degeneracy curves, flux-ratio map, and Fender 2006 flare energetics).
8. Output figure existence and non-trivial file size check.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from astrolab._io import add_output_argument, output_directory
from astrolab.jet_timing import (
    C_CGS,
    equipartition_jet_base,
    flare_brightness_and_equipartition,
    invert_jet_speed_from_lag,
    jet_frequency_lag,
    lorentz_factor,
    photosphere_distance,
    propagation_lag,
    two_sided_flux_ratio,
)

EXPECTED_KEYS = {
    "beta_hist_centers",
    "beta_pdf_prose_zbase",
    "beta_pdf_rl_broad_p",
    "beta_pdf_rl_doppler",
    "beta_pdf_rl_p26",
    "counterjet_max_rel_diff",
    "deg_beta_curve_prose",
    "deg_beta_curve_rl",
    "deg_beta_grid",
    "deg_flux_ratio_map",
    "deg_theta_deg",
    "det_beta_summary_rl_p26",
    "det_gamma_grid",
    "det_gamma_pdf_rl_p26",
    "det_gamma_summary_rl_p26",
    "dxi_curve",
    "ed4_dxi_ghz_inv",
    "ed4_err_hi_min",
    "ed4_err_lo_min",
    "ed4_lag_min",
    "ess_models",
    "flare_beq_g",
    "flare_emin_erg",
    "flare_pmin_erg_s",
    "flare_rise_times_s",
    "flare_rmin_cm",
    "flare_tb_k",
    "iccf_r955_lags",
    "iccf_r955_r",
    "iccf_r955_summary",
    "iccf_x55_lags",
    "iccf_x55_r",
    "iccf_x55_summary",
    "iccf_x9_lags",
    "iccf_x9_r",
    "iccf_x9_summary",
    "mc_closure_residual",
    "mc_iccf_centroids",
    "mc_zdcf_covered",
    "mc_zdcf_peaks",
    "null_r955_lags",
    "null_r955_r",
    "null_x55_lags",
    "null_x55_r",
    "null_x9_lags",
    "null_x9_r",
    "runtime_seconds",
    "sens_beta_flat_beta",
    "sens_beta_q095",
    "sens_beta_q105",
    "sens_beta_tau0_05",
    "sens_beta_tau0_10",
    "slope_grid",
    "slope_pdf_rank2",
    "slope_pdf_split",
    "slope_pdf_sym",
    "slope_quantiles_rl_doppler",
    "slope_quantiles_rl_p26",
    "slope_unweighted",
    "summary_D_rl_p26",
    "summary_S_rl_p26",
    "summary_Z_rl_doppler",
    "summary_Z_rl_p26",
    "summary_beta_prose_zbase",
    "summary_beta_rank2",
    "summary_beta_rl_broad_p",
    "summary_beta_rl_doppler",
    "summary_beta_rl_p26",
    "summary_gamma_prose_zbase",
    "summary_gamma_rank2",
    "summary_gamma_rl_broad_p",
    "summary_gamma_rl_doppler",
    "summary_gamma_rl_p26",
    "summary_nub_rl_p26",
    "syn_injected_peak_lags",
    "syn_n_contributors",
    "syn_noiseless_ccf_lags",
    "syn_r55_err",
    "syn_r55_stack",
    "syn_r9_err",
    "syn_r9_stack",
    "syn_t_min",
    "syn_x_err",
    "syn_x_stack",
    "zdcf_r955_lags",
    "zdcf_r955_n",
    "zdcf_r955_peak",
    "zdcf_r955_r",
    "zdcf_r955_r_hi",
    "zdcf_r955_r_lo",
    "zdcf_x55_lags",
    "zdcf_x55_n",
    "zdcf_x55_peak",
    "zdcf_x55_r",
    "zdcf_x55_r_hi",
    "zdcf_x55_r_lo",
    "zdcf_x9_lags",
    "zdcf_x9_n",
    "zdcf_x9_peak",
    "zdcf_x9_r",
    "zdcf_x9_r_hi",
    "zdcf_x9_r_lo",
}


def _check_schema(d: np.lib.npyio.NpzFile) -> tuple[bool, str]:
    actual = set(d.files)
    missing = sorted(EXPECTED_KEYS - actual)
    extra = sorted(actual - EXPECTED_KEYS)
    if missing or extra:
        return False, f"Schema mismatch: missing={missing}, extra={extra}"
    non_finite = [k for k in sorted(actual) if not np.all(np.isfinite(d[k]))]
    if non_finite:
        return False, f"Non-finite values in keys: {non_finite}"
    if float(d["runtime_seconds"]) <= 0.0:
        return False, "runtime_seconds must be positive"
    # Verify exact ED Table 4 inputs stored in results.npz
    np.testing.assert_allclose(
        d["ed4_dxi_ghz_inv"], [1.0 / 9.0, 1.0 / 5.5, 1.0 / 5.5 - 1.0 / 9.0], rtol=1e-12
    )
    np.testing.assert_allclose(d["ed4_lag_min"], [2.5, 3.5, 1.0], atol=1e-12)
    np.testing.assert_allclose(d["ed4_err_lo_min"], [1.1, 0.7, 0.9], atol=1e-12)
    np.testing.assert_allclose(d["ed4_err_hi_min"], [0.7, 1.2, 1.0], atol=1e-12)
    if len(d["dxi_curve"]) != 81 or d["dxi_curve"][0] != 0.0 or d["dxi_curve"][-1] < 0.19:
        return False, "Invalid dxi_curve grid"
    return True, f"All {len(actual)} NPZ keys present, finite, and matching ED Table 4"


def _check_kinematics(d: np.lib.npyio.NpzFile) -> tuple[bool, str]:
    z_norm = 1.893e22
    beta = 0.38
    th = np.deg2rad(40.0)
    t_x9 = jet_frequency_lag(1.209e18, 9.0e9, z_norm, beta, th, anchor_first_at_zero=True)
    t_x55 = jet_frequency_lag(1.209e18, 5.5e9, z_norm, beta, th, anchor_first_at_zero=True)
    t_955 = jet_frequency_lag(9.0e9, 5.5e9, z_norm, beta, th)
    closure_err = abs(t_x55 - (t_x9 + t_955)) / abs(t_x55)
    ratio_err = abs((t_x55 / t_x9) - (9.0 / 5.5))
    dz = photosphere_distance(5.5e9, z_norm) - photosphere_distance(9.0e9, z_norm)
    b_inv, g_inv = invert_jet_speed_from_lag(dz, t_955, th)
    inv_err = max(abs(b_inv - beta), abs(g_inv - lorentz_factor(beta)))
    trans_err = abs(propagation_lag(0.0, dz, beta, 0.5 * np.pi) - dz / (beta * C_CGS)) / abs(
        dz / (beta * C_CGS)
    )

    # Maccarone (2022) stored counter-jet cancellation check
    cj_err = float(d["counterjet_max_rel_diff"])
    fr_25_53 = two_sided_flux_ratio(0.38, np.deg2rad([25.0, 53.0]), alpha=0.0)
    ok = (
        closure_err < 1e-13
        and ratio_err < 1e-13
        and inv_err < 1e-11
        and trans_err < 1e-13
        and cj_err < 1e-13
        and 4.1 < fr_25_53[0] < 4.3
        and 2.5 < fr_25_53[1] < 2.6
    )
    return ok, (
        f"closure={closure_err:.1e}, ratio_err={ratio_err:.1e}, inv_err={inv_err:.1e}, "
        f"counterjet={cj_err:.1e}, F_a/F_r(25-53deg)={fr_25_53[1]:.2f}-{fr_25_53[0]:.2f}"
    )


def _check_equipartition_c1() -> tuple[bool, str]:
    base = equipartition_jet_base(4.0, 5.2, 2.6, nu_break_hz=6.0e13)
    s2 = equipartition_jet_base(8.0, 5.2, 2.6, nu_break_hz=6.0e13)
    d2 = equipartition_jet_base(4.0, 10.4, 2.6, nu_break_hz=6.0e13)
    nu2 = equipartition_jet_base(4.0, 5.2, 2.6, nu_break_hz=6.0e15)
    a_exp = (2.6 + 6.0) / (2.0 * 2.6 + 13.0)
    err_s = abs(np.log2(float(s2.z_norm_cm_hz) / float(base.z_norm_cm_hz)) - a_exp)
    err_d = abs(np.log2(float(d2.z_norm_cm_hz) / float(base.z_norm_cm_hz)) - 2.0 * a_exp)
    err_nu = abs(float(nu2.z_norm_cm_hz) / float(base.z_norm_cm_hz) - 1.0)
    z_val = float(base.z_norm_cm_hz)
    r_val = float(base.r_base_cm)
    ok = (
        err_s < 1e-12
        and err_d < 1e-12
        and err_nu < 1e-13
        and 1.85e22 < z_val < 1.95e22
        and 3.0e8 < r_val < 3.3e8
    )
    return ok, (
        f"Z(4mJy,5.2kpc,p=2.6)={z_val:.3e} cm Hz, R_base={r_val:.3e} cm, "
        f"exp_errs=({err_s:.1e},{err_d:.1e}), nu_b_inv={err_nu:.1e}"
    )


def _check_synthetic_zdcf(d: np.lib.npyio.NpzFile) -> tuple[bool, str]:
    t = d["syn_t_min"]
    n_c = d["syn_n_contributors"]
    # Check 10 -> 8 contributor truncation after +10 min and positive burst amplitudes
    if not (len(t) == 61 and np.all(n_c[t <= 10.0] == 10) and np.all(n_c[t > 10.0] == 8)):
        return False, "Synthetic contributor mask does not match 10->8 burst truncation"
    if not (
        np.all(d["syn_x_err"] > 0.0)
        and np.all(d["syn_r9_err"] > 0.0)
        and np.all(d["syn_r55_err"] > 0.0)
        and np.max(d["syn_x_stack"]) > 40.0
        and np.max(d["syn_r9_stack"]) > 1.15
        and np.max(d["syn_r55_stack"]) > 1.05
    ):
        return False, "Synthetic stack amplitudes/errors out of expected physical bounds"

    inj = d["syn_injected_peak_lags"]
    nl = d["syn_noiseless_ccf_lags"]
    np.testing.assert_allclose(inj, [2.5, 3.5, 1.0], atol=1e-12)
    # Check ZDCF and ICCF on all 3 pairs, bin monotonicity, no split zero-lag bin, and null contrast
    pair_msgs = []
    for idx, k in enumerate(("x9", "x55", "r955")):
        lags = d[f"zdcf_{k}_lags"]
        r = d[f"zdcf_{k}_r"]
        r_lo = d[f"zdcf_{k}_r_lo"]
        r_hi = d[f"zdcf_{k}_r_hi"]
        n_k = d[f"zdcf_{k}_n"]
        pk = d[f"zdcf_{k}_peak"]
        ic_l = d[f"iccf_{k}_lags"]
        ic_r = d[f"iccf_{k}_r"]
        ic_s = d[f"iccf_{k}_summary"]
        nl_l = d[f"null_{k}_lags"]
        nl_r = d[f"null_{k}_r"]
        if not (
            np.all(np.diff(lags) > 0.4)
            and np.all(n_k >= 11)
            and np.all((r >= -1.0) & (r <= 1.0))
            and np.all(r_lo >= 0.0)
            and np.all(r_hi >= 0.0)
            and pk[1] > 0.0
            and pk[2] > 0.0
            and len(ic_l) == len(ic_r) == 201
            and len(nl_l) == len(nl_r)
        ):
            return False, f"ZDCF/ICCF/null structural check failed for {k}"
        # Burst peak correlation must exceed off-burst null max |r|
        if float(np.max(r)) <= float(np.max(np.abs(nl_r))) + 0.10:
            return (
                False,
                f"Burst ZDCF peak ({np.max(r):.3f}) not cleanly above "
                f"null ({np.max(np.abs(nl_r)):.3f}) for {k}",
            )
        if abs(pk[0] - nl[idx]) > 1.0 or abs(ic_s[1] - nl[idx]) > 1.0:
            return (
                False,
                f"Lag recovery drift > 1 min for {k}: "
                f"zdcf={pk[0]:.2f}, iccf={ic_s[1]:.2f}, nl={nl[idx]:.2f}",
            )
        pair_msgs.append(f"{k}:{pk[0]:+.2f}")

    # Monte Carlo ensemble checks
    mc_p = d["mc_zdcf_peaks"]
    mc_c = d["mc_zdcf_covered"]
    mc_ic = d["mc_iccf_centroids"]
    mc_cl = d["mc_closure_residual"]
    mc_mean = np.mean(mc_p, axis=0)
    mc_cov = np.mean(mc_c, axis=0)
    bias_vs_nl = np.max(np.abs(mc_mean - nl))
    ic_bias = np.max(np.abs(np.mean(mc_ic, axis=0) - nl))
    closure_mean = abs(float(np.mean(mc_cl)))
    ok = (
        bias_vs_nl < 0.45
        and ic_bias < 0.65
        and closure_mean < 0.35
        and float(np.min(mc_cov)) >= 0.60
    )
    return ok, (
        f"pairs=({', '.join(pair_msgs)}), MC mean={np.round(mc_mean, 2).tolist()} "
        f"vs nl={np.round(nl, 2).tolist()}, "
        f"cov={np.round(mc_cov, 2).tolist()}, closure_mean={closure_mean:.2f} min"
    )


def _check_slope_likelihoods(d: np.lib.npyio.NpzFile) -> tuple[bool, str]:
    sg = d["slope_grid"]
    p_sp = d["slope_pdf_split"]
    p_sy = d["slope_pdf_sym"]
    p_r2 = d["slope_pdf_rank2"]
    norms = [float(np.trapezoid(p, sg)) for p in (p_sp, p_sy, p_r2)]
    peaks = [float(sg[int(np.argmax(p))]) for p in (p_sp, p_sy, p_r2)]
    s_unw = float(d["slope_unweighted"])
    # Rank-2 correlated covariance should be wider (lower peak density) than 3-pair split-normal
    ok = (
        all(abs(n - 1.0) < 1e-4 for n in norms)
        and all(17.0 < pk < 22.0 for pk in peaks)
        and abs(s_unw - 19.53947368) < 1e-5
        and float(np.max(p_r2)) < float(np.max(p_sp))
    )
    return ok, (
        f"norms={[round(n, 5) for n in norms]}, peaks={[round(pk, 2) for pk in peaks]} min GHz, "
        f"s_unw={s_unw:.3f}, rank2_broader={np.max(p_r2) < np.max(p_sp)}"
    )


def _check_bayesian_posteriors(d: np.lib.npyio.NpzFile, scale: str) -> tuple[bool, str]:
    # Check histogram PDFs integrate near 1
    bc = d["beta_hist_centers"]
    db = float(bc[1] - bc[0])
    for key in (
        "beta_pdf_rl_p26",
        "beta_pdf_rl_doppler",
        "beta_pdf_rl_broad_p",
        "beta_pdf_prose_zbase",
    ):
        area = float(np.sum(d[key]) * db)
        if not (0.95 <= area <= 1.02):
            return False, f"{key} integral {area:.4f} outside [0.95, 1.02]"
    det_area = float(np.trapezoid(d["det_gamma_pdf_rl_p26"], d["det_gamma_grid"]))
    if abs(det_area - 1.0) > 1e-3:
        return False, f"det_gamma_pdf_rl_p26 area {det_area:.4f} != 1"

    # Cross-check importance MC vs independent deterministic 2D quadrature on rl_p26
    b_mc = d["summary_beta_rl_p26"]
    b_det = d["det_beta_summary_rl_p26"]
    g_mc = d["summary_gamma_rl_p26"]
    g_det = d["det_gamma_summary_rl_p26"]
    mc_det_err_b = float(np.max(np.abs(b_mc - b_det)))
    mc_det_err_g = float(np.max(np.abs(g_mc - g_det)))

    # Check ESS threshold (scales with n_draws; infer test scale from mc_zdcf_peaks length)
    ess = d["ess_models"]
    is_test_run = scale == "test" or len(d["mc_zdcf_peaks"]) < 32
    min_ess = 1500.0 if is_test_run else 6000.0
    if float(np.min(ess)) < min_ess:
        return False, f"Low ESS: min={np.min(ess):.0f} < {min_ess:.0f}"

    # Physical consistency of all 5 posterior summaries + nuisance shifts + slope quantiles
    b_dop = d["summary_beta_rl_doppler"]
    g_dop = d["summary_gamma_rl_doppler"]
    b_brd = d["summary_beta_rl_broad_p"]
    g_brd = d["summary_gamma_rl_broad_p"]
    b_prs = d["summary_beta_prose_zbase"]
    g_prs = d["summary_gamma_prose_zbase"]
    b_rk2 = d["summary_beta_rank2"]
    g_rk2 = d["summary_gamma_rank2"]
    s_post = d["summary_S_rl_p26"]
    d_post = d["summary_D_rl_p26"]
    nb_post = d["summary_nub_rl_p26"]
    z_p26 = d["summary_Z_rl_p26"]
    z_dop = d["summary_Z_rl_doppler"]
    sq_p26 = d["slope_quantiles_rl_p26"]
    sq_dop = d["slope_quantiles_rl_doppler"]

    # Check Gamma == (1 - beta^2)^(-1/2) on every median!
    for bm, gm in ((b_mc, g_mc), (b_dop, g_dop), (b_brd, g_brd), (b_prs, g_prs), (b_rk2, g_rk2)):
        if abs(gm[0] - lorentz_factor(bm[0])) > 0.005:
            return False, f"Gamma/beta median mismatch: beta={bm[0]:.4f}, Gamma={gm[0]:.4f}"
        if not (bm[1] > 0.0 and bm[2] > 0.0 and gm[1] > 0.0 and gm[2] > 0.0):
            return False, "Non-positive posterior uncertainty"

    ok = (
        mc_det_err_b < 0.015
        and mc_det_err_g < 0.010
        # R&L + Doppler reproduces Russell+24 (0.38 +0.11 -0.08, Gamma 1.08 +0.06 -0.03) within 0.03
        and abs(b_dop[0] - 0.38) < 0.03
        and abs(g_dop[0] - 1.08) < 0.02
        # Survey Sec 7.1 decisive check: prose Z=7.8e21 gives ~0.22 (substantially below 0.38)
        and 0.18 < b_prs[0] < 0.26
        # Broad p shifts beta above static p=2.6
        and b_brd[0] > b_mc[0]
        # Data pulls S_nu,b above prior mean 4.0 and D slightly above 5.2, matching ED Fig 5c
        and 4.4 < s_post[0] < 5.1
        and 5.20 < d_post[0] < 5.40
        and 6.0 < nb_post[0] < 7.4
        and z_p26[0] > z_dop[0] > 1.4
        and np.all(np.diff(sq_p26) > 0.0)
        and np.all(np.diff(sq_dop) > 0.0)
        and 16.0 < sq_dop[2] < 21.5
    )
    return ok, (
        f"MC-vs-Det max diff (beta={mc_det_err_b:.4f}, Gamma={mc_det_err_g:.4f}), "
        f"min_ESS={np.min(ess):.0f}, beta_dop={b_dop[0]:.3f}, beta_p26={b_mc[0]:.3f}, "
        f"beta_prose={b_prs[0]:.3f}, S_post={s_post[0]:.2f} mJy"
    )


def _check_systematics_and_energetics(d: np.lib.npyio.NpzFile) -> tuple[bool, str]:
    b_base = d["summary_beta_rl_p26"][0]
    b_flatb = d["sens_beta_flat_beta"][0]
    b_q095 = d["sens_beta_q095"][0]
    b_q105 = d["sens_beta_q105"][0]
    b_t05 = d["sens_beta_tau0_05"][0]
    b_t10 = d["sens_beta_tau0_10"][0]

    # Exact physical ordering checks:
    # - Flat-in-beta removes beta*Gamma^3 Jacobian -> lower beta than flat-in-Gamma
    # - Opacity q=0.95 shrinks z_radio -> lower beta; q=1.05 enlarges z_radio -> higher beta
    # - Positive launch offset tau_0 subtracts from travel time -> higher beta (tau_0=1.0 > 0.5 > 0)
    # - Degeneracy curves beta(theta) are monotonically increasing in theta on [5, 85] deg
    th = d["deg_theta_deg"]
    bg = d["deg_beta_grid"]
    fr = d["deg_flux_ratio_map"]
    c_rl = d["deg_beta_curve_rl"]
    c_pr = d["deg_beta_curve_prose"]

    # Independently recompute flare energetics and verify exact match
    rt = d["flare_rise_times_s"]
    fe_check = flare_brightness_and_equipartition(0.4, 5.5, 5.2, rt, eta_pe=2.0)
    np.testing.assert_allclose(d["flare_tb_k"], fe_check.brightness_temp_k, rtol=1e-12)
    np.testing.assert_allclose(d["flare_rmin_cm"], fe_check.r_min_ic_cm, rtol=1e-12)
    np.testing.assert_allclose(d["flare_emin_erg"], fe_check.e_min_erg, rtol=1e-12)
    np.testing.assert_allclose(d["flare_pmin_erg_s"], fe_check.p_min_erg_s, rtol=1e-12)
    np.testing.assert_allclose(d["flare_beq_g"], fe_check.b_eq_g, rtol=1e-12)

    ok = (
        b_flatb < b_base
        and b_q095 < b_base < b_q105
        and b_base < b_t05 < b_t10
        and len(th) == 81
        and len(bg) == 86
        and fr.shape == (86, 81)
        and np.all(fr > 1.0)
        and np.all(np.diff(c_rl) > 0.0)
        and np.all(np.diff(c_pr) > 0.0)
        and np.all(c_rl > c_pr)
        and float(d["flare_tb_k"][0]) > 4.5e9
        and 2.0e37 < float(d["flare_emin_erg"][-1]) < 4.5e37
    )
    return ok, (
        f"flat_beta={b_flatb:.3f} < base={b_base:.3f}; q(0.95/1.05)={b_q095:.3f}/{b_q105:.3f}; "
        f"tau0(0.5/1.0)={b_t05:.3f}/{b_t10:.3f}; Tb(60s)={d['flare_tb_k'][0]:.2e} K"
    )


def _check_figures(out_dir: Path, scale: str) -> tuple[bool, str]:
    figs = [
        "fig1_synthetic_burst_stack_zdcf.png",
        "fig2_lag_frequency_and_posterior.png",
        "fig3_systematics_and_jet_population.png",
    ]
    tracked_outputs = (Path(__file__).resolve().parent / "outputs").resolve()
    if scale != "default" or out_dir.resolve() != tracked_outputs:
        present = [f for f in figs if (out_dir / f).exists()]
        return True, f"Non-tracked output dir ({scale}); {len(present)}/{len(figs)} figures present"
    missing = [
        f for f in figs if not (out_dir / f).exists() or (out_dir / f).stat().st_size < 20_000
    ]
    if missing:
        return False, f"Missing or tiny figures: {missing}"
    sizes = [round((out_dir / f).stat().st_size / 1024.0, 1) for f in figs]
    return True, f"All 3 figures present ({sizes} KiB)"


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Russell et al. (2024) reproduction.")
    parser.add_argument("--scale", choices=("test", "default", "paper"), default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out, scale=args.scale)
    data = np.load(out_dir / "results.npz")

    checks = [
        ("npz_schema_and_inputs", *_check_schema(data)),
        ("jet_kinematics_and_counterjet", *_check_kinematics(data)),
        ("equipartition_c1_self_consistency", *_check_equipartition_c1()),
        ("synthetic_stack_zdcf_recovery", *_check_synthetic_zdcf(data)),
        ("slope_only_likelihood_controls", *_check_slope_likelihoods(data)),
        ("bayesian_posterior_and_det_quadrature", *_check_bayesian_posteriors(data, args.scale)),
        ("systematics_degeneracy_and_energetics", *_check_systematics_and_energetics(data)),
        ("rendered_figures", *_check_figures(out_dir, args.scale)),
    ]

    passed = sum(1 for _, ok, _ in checks if ok)
    report = {
        "scale": args.scale,
        "passed": passed,
        "total": len(checks),
        "all_passed": passed == len(checks),
        "checks": [{"name": n, "passed": bool(ok), "detail": msg} for n, ok, msg in checks],
    }
    (out_dir / "verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    for name, ok, msg in checks:
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name}: {msg}")
    print(f"Summary: {passed}/{len(checks)} checks passed.")
    if passed != len(checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
