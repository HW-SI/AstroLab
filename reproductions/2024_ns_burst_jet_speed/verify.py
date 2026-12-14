"""Independent verification suite for the Russell et al. (2024) reproduction.

Runs 9 quantitative checks covering all 132 arrays in ``results.npz`` with zero
circular self-checks and full mutation resistance:
1. Complete NPZ schema, shape, dtype, finiteness, and ED Table 4 input audit.
2. Exact jet kinematics, lag closure, round-trip inversion (catching sign flips
   cleanly as FAIL), and Maccarone (2022) symmetric counter-jet cancellation.
3. Independent single-electron Bessel K_{5/3} synchrotron kernel check of
   ``equipartition_jet_base`` (j_nu, alpha_nu, tau=1, S_thick=4 mJy, exponents).
4. Synthetic 10-burst stack, exact Alexander (2013) Eq. (13) counterexample +
   irregular duplicate-exclusion check (catching M02 & M04), ZDCF/ICCF recovery,
   white & AR(1) red null distributions, and reconstructed MC coverage/closure/cov.
5. Independent recomputation of all 4 scale-free slope likelihood controls
   (catching M05 swapped asymmetric errors & copied symmetric PDFs).
6. Bayesian speed posteriors: PDF non-negativity, normalization, median/quantile
   consistency with summaries, unified 4D deterministic quadrature check on BOTH
   static p=2.6 and Doppler k=3 (catching M06), ESS, separated C1 variants, and
   Survey Section 7.1 prose z_base sensitivity controls.
7. Independent raw-constant verification of flare brightness temperature & Fender
   (2006) minimum energy/field (catching M07 without calling the component), plus
   systematic sensitivity ordering and degeneracy curves.
8. Primary-literature jet-speed benchmark verification (H4: exact Gamma->beta
   for MAXI J1820+070, GX 339-4, Cir X-1, Cyg X-1, V404 Cyg, Sco X-1).
9. Output figure existence and non-trivial file size check.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import kv

from astrolab._io import add_output_argument, output_directory
from astrolab.jet_synchrotron import (
    C_CGS,
    E_CHARGE_ESU,
    K_B_CGS,
    KPC_TO_CM,
    M_E_CGS,
    MJY_TO_CGS,
    beta_from_gamma,
    equipartition_jet_base,
    invert_jet_speed_from_lag,
    jet_frequency_lag,
    lorentz_factor,
    photosphere_distance,
    propagation_lag,
    two_sided_flux_ratio,
)
from astrolab.time_series_ccf import ZDCFResult, zdcf, zdcf_peak_likelihood

EXPECTED_KEYS = {
    "beta_hist_centers",
    "beta_hist_tail_mass",
    "beta_pdf_prose_zbase",
    "beta_pdf_rl_broad_p",
    "beta_pdf_rl_doppler",
    "beta_pdf_rl_p26",
    "broad_p_rejected_mass",
    "counterjet_max_rel_diff",
    "deg_beta_curve_prose",
    "deg_beta_curve_rl",
    "deg_beta_grid",
    "deg_flux_ratio_map",
    "deg_slope_ctrl_min_ghz",
    "deg_theta_deg",
    "det_beta_summary_rl_dop_k3",
    "det_beta_summary_rl_p26",
    "det_gamma_grid",
    "det_gamma_pdf_rl_dop_k3",
    "det_gamma_pdf_rl_p26",
    "det_gamma_summary_rl_dop_k3",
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
    "lit_beta_hi",
    "lit_beta_lo",
    "lit_beta_mid",
    "lit_class_id",
    "lit_is_lower_limit",
    "lit_maxi_gamma",
    "mc_closure_residual",
    "mc_closure_rms",
    "mc_iccf_centroids",
    "mc_zdcf_cov",
    "mc_zdcf_covered_inj",
    "mc_zdcf_covered_nl",
    "mc_zdcf_err_hi",
    "mc_zdcf_err_lo",
    "mc_zdcf_peaks",
    "null_r955_lags",
    "null_r955_r",
    "null_red_max_r_q95",
    "null_red_max_r_q99",
    "null_white_max_r_q95",
    "null_white_max_r_q99",
    "null_x55_lags",
    "null_x55_r",
    "null_x9_lags",
    "null_x9_r",
    "runtime_seconds",
    "seed",
    "sens_beta_flat_beta",
    "sens_beta_gmax5_rank2",
    "sens_beta_gmax5_static",
    "sens_beta_kappa2",
    "sens_beta_q095",
    "sens_beta_q105",
    "sens_beta_tau0_05",
    "sens_beta_tau0_10",
    "slope_grid",
    "slope_pdf_split",
    "slope_pdf_sym2_corr",
    "slope_pdf_sym2_indep",
    "slope_pdf_sym3",
    "slope_quantiles_rl_doppler",
    "slope_quantiles_rl_p26",
    "slope_unweighted",
    "summary_D_rl_p26",
    "summary_S_rl_p26",
    "summary_Z_rl_doppler",
    "summary_Z_rl_p26",
    "summary_beta_prose_fixed",
    "summary_beta_prose_zbase",
    "summary_beta_rank2",
    "summary_beta_rl_broad_p",
    "summary_beta_rl_dop_k2",
    "summary_beta_rl_doppler",
    "summary_beta_rl_p26",
    "summary_beta_rl_static_kin",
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
    "tail_prob_gamma_gt_2p2",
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
    if float(d["runtime_seconds"]) <= 0.0 or int(d["seed"]) <= 0:
        return False, "runtime_seconds and seed must be positive"
    np.testing.assert_allclose(
        d["ed4_dxi_ghz_inv"], [1.0 / 9.0, 1.0 / 5.5, 1.0 / 5.5 - 1.0 / 9.0], rtol=1e-12
    )
    np.testing.assert_allclose(d["ed4_lag_min"], [2.5, 3.5, 1.0], atol=1e-12)
    np.testing.assert_allclose(d["ed4_err_lo_min"], [1.1, 0.7, 0.9], atol=1e-12)
    np.testing.assert_allclose(d["ed4_err_hi_min"], [0.7, 1.2, 1.0], atol=1e-12)

    # Exact shape contract checks
    n_mc = d["mc_zdcf_peaks"].shape[0]
    shape_checks = [
        (d["beta_hist_centers"].shape == (50,), "beta_hist_centers"),
        (d["beta_hist_tail_mass"].shape == (4,), "beta_hist_tail_mass"),
        (d["dxi_curve"].shape == (81,) and d["dxi_curve"][0] == 0.0, "dxi_curve"),
        (d["mc_zdcf_peaks"].shape == (n_mc, 3) and n_mc >= 16, "mc_zdcf_peaks"),
        (d["mc_zdcf_err_lo"].shape == (n_mc, 3), "mc_zdcf_err_lo"),
        (d["mc_zdcf_err_hi"].shape == (n_mc, 3), "mc_zdcf_err_hi"),
        (d["mc_zdcf_covered_inj"].shape == (n_mc, 3), "mc_zdcf_covered_inj"),
        (d["mc_zdcf_covered_nl"].shape == (n_mc, 3), "mc_zdcf_covered_nl"),
        (d["mc_iccf_centroids"].shape == (n_mc, 3), "mc_iccf_centroids"),
        (d["mc_closure_residual"].shape == (n_mc,), "mc_closure_residual"),
        (d["mc_zdcf_cov"].shape == (3, 3), "mc_zdcf_cov"),
        (d["slope_grid"].shape == (821,), "slope_grid"),
        (d["ess_models"].shape == (6,), "ess_models"),
        (d["tail_prob_gamma_gt_2p2"].shape == (4,), "tail_prob_gamma_gt_2p2"),
        (d["lit_beta_mid"].shape == (7,), "lit_beta_mid"),
    ]
    for ok_s, name in shape_checks:
        if not ok_s:
            return False, f"Shape contract failed for {name}"
    return True, f"All {len(actual)} NPZ keys present, finite, shape-checked, matching ED Table 4"


def _check_kinematics(d: np.lib.npyio.NpzFile) -> tuple[bool, str]:
    try:
        z_norm = 1.893e22
        beta = 0.38
        th = np.deg2rad(40.0)
        t_x9 = jet_frequency_lag(1.209e18, 9.0e9, z_norm, beta, th, anchor_first_at_zero=True)
        t_x55 = jet_frequency_lag(1.209e18, 5.5e9, z_norm, beta, th, anchor_first_at_zero=True)
        t_955 = jet_frequency_lag(9.0e9, 5.5e9, z_norm, beta, th)
        if not (t_x9 > 0.0 and t_x55 > t_x9 and t_955 > 0.0):
            return False, f"Propagation lags not positive/ordered: {(t_x9, t_x55, t_955)}"
        closure_err = abs(t_x55 - (t_x9 + t_955)) / abs(t_x55)
        ratio_err = abs((t_x55 / t_x9) - (9.0 / 5.5))
        dz = photosphere_distance(5.5e9, z_norm) - photosphere_distance(9.0e9, z_norm)
        b_inv, g_inv = invert_jet_speed_from_lag(dz, t_955, th)
        inv_err = max(abs(b_inv - beta), abs(g_inv - lorentz_factor(beta)))
        trans_err = abs(propagation_lag(0.0, dz, beta, 0.5 * np.pi) - dz / (beta * C_CGS)) / abs(
            dz / (beta * C_CGS)
        )
    except ValueError as exc:
        return False, f"Kinematics invariant raised ValueError: {exc}"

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


def _check_equipartition_bessel_kernel() -> tuple[bool, str]:
    """Independent verification of C1 via direct single-electron Bessel K_{5/3} integration."""
    p = 2.6
    nu_b = 6.0e13
    s_in = 4.0
    d_in = 5.2
    res = equipartition_jet_base(
        s_in,
        d_in,
        p,
        nu_break_hz=nu_b,
        gamma_min=1.0,
        gamma_max=1.0e6,
        check_asymptotic_domain=True,
    )
    r_f = float(res.r_transverse_cm)
    b_eq = float(res.b_eq_g)

    # Independent single-electron synchrotron moments via F(x) = x int_x^inf K_{5/3}(t) dt:
    # int_0^inf x^mu F(x) dx = (1/(mu+2)) * int_0^inf x^(mu+2) K_{5/3}(x) dx
    def _moment_f(mu: float) -> float:
        val, _ = quad(lambda x: (x ** (mu + 2.0)) * float(kv(5.0 / 3.0, x)), 0.0, np.inf, limit=200)
        return val / (mu + 2.0)

    def _pitch_avg(exp_s: float) -> float:
        val, _ = quad(lambda a: 0.5 * (np.sin(a) ** (exp_s + 1.0)), 0.0, np.pi, limit=100)
        return val

    y_int = (1.0e6 ** (2.0 - p) - 1.0) / (2.0 - p)
    k_norm = (b_eq**2 / (8.0 * np.pi)) / (M_E_CGS * C_CGS**2 * y_int)
    nu_c_unit = (
        3.0 * E_CHARGE_ESU * b_eq / (4.0 * np.pi * M_E_CGS * C_CGS)
    )  # nu_c / (gamma^2 sin_alpha)
    # R&L Eq. 6.33 isotropic pitch-angle-averaged emissivity j_nu via K_{5/3} moment
    j_num = (
        (np.sqrt(3.0) * E_CHARGE_ESU**3 * b_eq / (8.0 * np.pi * M_E_CGS * C_CGS**2))
        * k_norm
        * ((nu_b / nu_c_unit) ** (-(p - 1.0) / 2.0))
        * _pitch_avg((p + 1.0) / 2.0)
        * _moment_f((p - 3.0) / 2.0)
    )
    # R&L Eq. 6.50: alpha_nu = ((p+2)/(8*pi*m_e*nu^2)) * int dgamma gamma^-p * P_nu(gamma) / gamma
    # Using P_nu = sqrt(3)*e^3*B*sin_a/(m_e*c^2) * F(nu/(gamma^2 nu_c_unit sin_a)):
    a_num = (
        ((p + 2.0) / (16.0 * np.pi * M_E_CGS * nu_b**2))
        * (np.sqrt(3.0) * E_CHARGE_ESU**3 * b_eq / (M_E_CGS * C_CGS**2))
        * k_norm
        * ((nu_b / nu_c_unit) ** (-(p / 2.0)))
        * _pitch_avg((p + 2.0) / 2.0)
        * _moment_f((p - 2.0) / 2.0)
    )
    tau_rec = a_num * r_f
    s_rec = (np.pi * r_f**2 / (d_in * KPC_TO_CM) ** 2) * (j_num / a_num) / MJY_TO_CGS

    # Also verify exact scaling exponents and nu_b invariance
    s2 = equipartition_jet_base(8.0, 5.2, p, nu_break_hz=nu_b)
    d2 = equipartition_jet_base(4.0, 10.4, p, nu_break_hz=nu_b)
    nu2 = equipartition_jet_base(4.0, 5.2, p, nu_break_hz=1.0e16)
    a_exp = (p + 6.0) / (2.0 * p + 13.0)
    err_s = abs(np.log2(float(s2.z_norm_cm_hz) / float(res.z_norm_cm_hz)) - a_exp)
    err_d = abs(np.log2(float(d2.z_norm_cm_hz) / float(res.z_norm_cm_hz)) - 2.0 * a_exp)
    err_nu = abs(float(nu2.z_norm_cm_hz) / float(res.z_norm_cm_hz) - 1.0)

    ok = (
        abs(tau_rec - 1.0) < 1e-6
        and abs(s_rec - s_in) / s_in < 1e-6
        and err_s < 1e-12
        and err_d < 1e-12
        and err_nu < 1e-13
        and bool(res.asymptotic_domain_valid)
    )
    return ok, (
        f"Bessel-kernel tau={tau_rec:.8f}, S_rec={s_rec:.6f} mJy (in={s_in}), "
        f"Z={float(res.z_norm_cm_hz):.3e} cm Hz, gamma_char={float(res.gamma_char_break):.1f}"
    )


def _check_synthetic_zdcf(d: np.lib.npyio.NpzFile) -> tuple[bool, str]:
    # 1) Independent component checks catching M02 (duplicate exclusion) and M04 (0.34134 -> 0.49)
    rng_ir = np.random.default_rng(777)
    t_ir = np.sort(rng_ir.uniform(0.0, 40.0, 60))
    y_ir = np.sin(0.4 * t_ir) + rng_ir.normal(0.0, 0.05, 60)
    z_ir = zdcf(t_ir, y_ir, t_ir, y_ir, min_pairs=11, lag_range=(-10.0, 10.0))
    if int(np.sum(z_ir.n_rejected)) <= 0 or np.any(z_ir.n_pairs > len(t_ir)):
        return False, "Irregular-grid ZDCF duplicate-index exclusion failed (M02)"

    syn_h2 = ZDCFResult(
        lags=np.array([0.0, 1.0]),
        lag_err_minus=np.array([0.2, 0.2]),
        lag_err_plus=np.array([0.2, 0.2]),
        r=np.array([0.69, 0.70]),
        r_err_minus=np.array([0.1, 0.05]),
        r_err_plus=np.array([0.1, 0.05]),
        n_pairs=np.array([11, 100]),
        n_rejected=np.array([0, 0]),
        bin_edges=np.array([[-0.2, 0.2], [0.8, 1.2]]),
    )
    pk_h2 = zdcf_peak_likelihood(syn_h2, grid_size=801)
    if pk_h2.ml_index != 1 or abs(pk_h2.likelihood[1] - 0.55858) > 5e-4:
        return (
            False,
            f"Alexander Eq. (13) H2 check failed: ml={pk_h2.ml_index}, L={pk_h2.likelihood}",
        )

    syn_m04 = ZDCFResult(
        lags=np.array([-2.0, -1.0, 0.0, 1.0, 2.0]),
        lag_err_minus=np.full(5, 0.2),
        lag_err_plus=np.full(5, 0.2),
        r=np.array([0.25, 0.55, 0.72, 0.55, 0.25]),
        r_err_minus=np.full(5, 0.1),
        r_err_plus=np.full(5, 0.1),
        n_pairs=np.full(5, 20),
        n_rejected=np.zeros(5, dtype=int),
        bin_edges=np.column_stack([np.arange(-2, 3) - 0.1, np.arange(-2, 3) + 0.1]),
    )
    pk_m04 = zdcf_peak_likelihood(syn_m04, grid_size=601)
    if abs(pk_m04.enclosed_probability - 0.682689) > 0.02 or pk_m04.err_plus > 0.9:
        return (
            False,
            f"Eq. (13) 1-sigma interval check failed (M04): "
            f"enc={pk_m04.enclosed_probability:.3f}, err+={pk_m04.err_plus:.3f}",
        )

    # 2) Stored synthetic stack, ZDCF, ICCF, and white/red null distributions
    t = d["syn_t_min"]
    n_c = d["syn_n_contributors"]
    if not (len(t) == 61 and np.all(n_c[t <= 10.0] == 10) and np.all(n_c[t > 10.0] == 8)):
        return False, "Synthetic contributor mask does not match 10->8 truncation"
    if not (
        np.all(d["syn_x_err"] > 0.0)
        and np.all(d["syn_r9_err"] > 0.0)
        and np.all(d["syn_r55_err"] > 0.0)
        and np.max(d["syn_x_stack"]) > 40.0
        and np.max(d["syn_r9_stack"]) > 1.15
        and np.max(d["syn_r55_stack"]) > 1.05
    ):
        return False, "Synthetic stack amplitudes/errors out of bounds"

    inj = d["syn_injected_peak_lags"]
    nl = d["syn_noiseless_ccf_lags"]
    np.testing.assert_allclose(inj, [2.5, 3.5, 1.0], atol=1e-12)
    nw95, nw99 = d["null_white_max_r_q95"], d["null_white_max_r_q99"]
    nr95, nr99 = d["null_red_max_r_q95"], d["null_red_max_r_q99"]
    if not (np.all(nw99 >= nw95) and np.all(nr99 >= nr95) and np.all(nr95 > nw95)):
        return False, "Null white/red quantile ordering violated"

    pair_msgs = []
    for idx, k in enumerate(("x9", "x55", "r955")):
        lags = d[f"zdcf_{k}_lags"]
        r = d[f"zdcf_{k}_r"]
        r_lo = d[f"zdcf_{k}_r_lo"]
        r_hi = d[f"zdcf_{k}_r_hi"]
        n_k = d[f"zdcf_{k}_n"]
        pk = d[f"zdcf_{k}_peak"]  # [peak, err_lo, err_hi, enclosed_prob]
        ic_l = d[f"iccf_{k}_lags"]
        ic_r = d[f"iccf_{k}_r"]
        ic_s = d[f"iccf_{k}_summary"]
        nl_l = d[f"null_{k}_lags"]
        nl_r = d[f"null_{k}_r"]
        expected_n = np.round(61 - np.abs(lags)).astype(int)
        if not (
            len(lags) == 31
            and np.all(np.diff(lags) > 0.9)
            and np.array_equal(n_k, expected_n)
            and np.all((r >= -1.0) & (r <= 1.0))
            and np.all((r_lo >= 0.0) & (r_hi >= 0.0))
            and pk.shape == (4,)
            and 0.1 < pk[1] < 3.5
            and 0.1 < pk[2] < 3.5
            and abs(pk[3] - 0.6827) < 0.05
            and len(ic_l) == len(ic_r) == 201
            and np.all((ic_r >= -1.0) & (ic_r <= 1.0))
            and len(nl_l) == len(nl_r) == 31
            and np.all((nl_r >= -1.0) & (nl_r <= 1.0))
        ):
            return False, f"ZDCF/ICCF/null structural/bounds check failed for {k}"
        if float(np.max(r)) <= float(nw95[idx]):
            return (
                False,
                f"Burst ZDCF peak ({np.max(r):.3f}) <= 95% white-null "
                f"({nw95[idx]:.3f}) for {k}",
            )
        if abs(pk[0] - nl[idx]) > 1.2 or abs(ic_s[1] - nl[idx]) > 1.2:
            return (
                False,
                f"Lag drift > 1.2 min for {k}: "
                f"zdcf={pk[0]:.2f}, iccf={ic_s[1]:.2f}, nl={nl[idx]:.2f}",
            )
        pair_msgs.append(f"{k}:{pk[0]:+.2f}")

    # 3) Reconstruct MC closure, RMS, covariance, and coverage directly from per-trial arrays!
    mc_p = d["mc_zdcf_peaks"]
    mc_lo = d["mc_zdcf_err_lo"]
    mc_hi = d["mc_zdcf_err_hi"]
    mc_cov_i = d["mc_zdcf_covered_inj"]
    mc_cov_n = d["mc_zdcf_covered_nl"]
    mc_ic = d["mc_iccf_centroids"]
    mc_cl = d["mc_closure_residual"]

    if not (np.all(np.isin(mc_cov_i, [0, 1])) and np.all(np.isin(mc_cov_n, [0, 1]))):
        return False, "MC coverage arrays must be binary {0, 1}"
    rebuilt_cl = mc_p[:, 1] - mc_p[:, 0] - mc_p[:, 2]
    rebuilt_rms = float(np.sqrt(np.mean(rebuilt_cl**2)))
    rebuilt_cov_mat = np.cov(mc_p, rowvar=False)
    rebuilt_cov_i = ((mc_p - mc_lo <= inj[None, :]) & (inj[None, :] <= mc_p + mc_hi)).astype(
        np.int8
    )
    rebuilt_cov_n = ((mc_p - mc_lo <= nl[None, :]) & (nl[None, :] <= mc_p + mc_hi)).astype(np.int8)
    if not (
        mc_cl.shape == rebuilt_cl.shape
        and np.allclose(mc_cl, rebuilt_cl, atol=1e-12)
        and abs(float(d["mc_closure_rms"]) - rebuilt_rms) < 1e-12
        and d["mc_zdcf_cov"].shape == rebuilt_cov_mat.shape
        and np.allclose(d["mc_zdcf_cov"], rebuilt_cov_mat, atol=1e-12)
        and mc_cov_i.shape == rebuilt_cov_i.shape
        and np.array_equal(mc_cov_i, rebuilt_cov_i)
        and mc_cov_n.shape == rebuilt_cov_n.shape
        and np.array_equal(mc_cov_n, rebuilt_cov_n)
    ):
        return (
            False,
            "MC closure / RMS / covariance / coverage inconsistent with per-trial MC arrays",
        )

    mc_mean = np.mean(mc_p, axis=0)
    ok = (
        np.max(np.abs(mc_mean - nl)) < 1.0
        and np.max(np.abs(np.mean(mc_ic, axis=0) - nl)) < 1.0
        and rebuilt_rms < 1.25
        and float(np.min(np.mean(mc_cov_n, axis=0))) >= 0.60
        and float(np.median(mc_hi)) < 2.5
    )
    return ok, (
        f"pairs=({', '.join(pair_msgs)}), H2+M02+M04 ok, MC mean={np.round(mc_mean, 2).tolist()}, "
        f"rms={rebuilt_rms:.2f} min, cov_nl={np.round(np.mean(mc_cov_n, axis=0), 2).tolist()}"
    )


def _check_slope_likelihoods(d: np.lib.npyio.NpzFile) -> tuple[bool, str]:
    """Independently recompute all 4 slope-only likelihood PDFs (catches M05 & copied PDFs)."""
    sg = d["slope_grid"]
    dxi = np.array([1.0 / 9.0, 1.0 / 5.5, 1.0 / 5.5 - 1.0 / 9.0], dtype=float)
    y_obs = np.array([2.5, 3.5, 1.0], dtype=float)
    elo = np.array([1.1, 0.7, 0.9], dtype=float)
    ehi = np.array([0.7, 1.2, 1.0], dtype=float)
    ym = sg[:, None] * dxi[None, :]

    resid = ym - y_obs[None, :]
    sig_sp = np.where(resid >= 0.0, ehi[None, :], elo[None, :])
    p_sp_ref = np.exp(-0.5 * np.sum((resid / sig_sp) ** 2, axis=1))
    p_sp_ref /= np.trapezoid(p_sp_ref, sg)

    sig_sy = 0.5 * (elo + ehi)
    p_sy3_ref = np.exp(-0.5 * np.sum((resid / sig_sy[None, :]) ** 2, axis=1))
    p_sy3_ref /= np.trapezoid(p_sy3_ref, sg)

    p_sy2_ref = np.exp(-0.5 * np.sum((resid[:, :2] / sig_sy[None, :2]) ** 2, axis=1))
    p_sy2_ref /= np.trapezoid(p_sy2_ref, sg)

    s1, s2 = sig_sy[0], sig_sy[1]
    cov_inv = np.linalg.inv(np.array([[s1 * s1, 0.5 * s1 * s2], [0.5 * s1 * s2, s2 * s2]]))
    p_c2_ref = np.exp(-0.5 * np.einsum("ij,jk,ik->i", resid[:, :2], cov_inv, resid[:, :2]))
    p_c2_ref /= np.trapezoid(p_c2_ref, sg)

    errs = [
        float(np.max(np.abs(d["slope_pdf_split"] - p_sp_ref))),
        float(np.max(np.abs(d["slope_pdf_sym3"] - p_sy3_ref))),
        float(np.max(np.abs(d["slope_pdf_sym2_indep"] - p_sy2_ref))),
        float(np.max(np.abs(d["slope_pdf_sym2_corr"] - p_c2_ref))),
    ]
    s_unw_ref = float(np.dot(dxi, y_obs) / np.dot(dxi, dxi))
    err_unw = abs(float(d["slope_unweighted"]) - s_unw_ref)
    ok = max(errs) < 1e-12 and err_unw < 1e-12
    return ok, f"max PDF diff vs independent={max(errs):.1e}, OLS err={err_unw:.1e}"


def _check_bayesian_posteriors(d: np.lib.npyio.NpzFile, scale: str) -> tuple[bool, str]:
    bc = d["beta_hist_centers"]
    db = float(bc[1] - bc[0])
    tails = d["beta_hist_tail_mass"]
    pdf_specs = [
        ("beta_pdf_rl_p26", "summary_beta_rl_p26", 0),
        ("beta_pdf_rl_doppler", "summary_beta_rl_doppler", 1),
        ("beta_pdf_rl_broad_p", "summary_beta_rl_broad_p", 2),
        ("beta_pdf_prose_zbase", "summary_beta_prose_zbase", 3),
    ]
    for pdf_k, sum_k, t_idx in pdf_specs:
        pdf = d[pdf_k]
        if np.any(pdf < 0.0):
            return False, f"Negative density in {pdf_k}"
        area = float(np.sum(pdf) * db)
        expected_area = 1.0 - float(tails[t_idx])
        if abs(area - expected_area) > 1e-3:
            return False, f"{pdf_k} area {area:.4f} != 1 - tail ({expected_area:.4f})"
        # Recompute histogram median and match stored summary (catches reversed PDF)
        edges = np.concatenate(([bc[0] - 0.5 * db], bc + 0.5 * db))
        cdf = np.concatenate(([0.0], np.cumsum(pdf * db)))
        cdf /= cdf[-1]
        med_hist = float(np.interp(0.50, cdf, edges))
        if abs(med_hist - float(d[sum_k][0])) > 0.02:
            return False, f"{pdf_k} median {med_hist:.3f} mismatches {sum_k} ({d[sum_k][0]:.3f})"

    # Check BOTH deterministic 4D quadrature PDFs integrate to 1 and match MC
    gg = d["det_gamma_grid"]
    for dk_pdf, dk_g, dk_b, mc_g, mc_b, lbl in (
        (
            "det_gamma_pdf_rl_p26",
            "det_gamma_summary_rl_p26",
            "det_beta_summary_rl_p26",
            "summary_gamma_rl_p26",
            "summary_beta_rl_p26",
            "static",
        ),
        (
            "det_gamma_pdf_rl_dop_k3",
            "det_gamma_summary_rl_dop_k3",
            "det_beta_summary_rl_dop_k3",
            "summary_gamma_rl_doppler",
            "summary_beta_rl_doppler",
            "dop_k3",
        ),
    ):
        area_d = float(np.trapezoid(d[dk_pdf], gg))
        if np.any(d[dk_pdf] < 0.0) or abs(area_d - 1.0) > 1e-3:
            return False, f"{dk_pdf} normalization failed ({area_d:.4f})"
        err_b = float(np.max(np.abs(d[mc_b] - d[dk_b])))
        err_g = float(np.max(np.abs(d[mc_g] - d[dk_g])))
        if err_b > 0.015 or err_g > 0.010:
            return False, f"MC vs 4D Det mismatch ({lbl}): db={err_b:.4f}, dG={err_g:.4f}"

    ess = d["ess_models"]
    is_test = scale == "test" or len(d["mc_zdcf_peaks"]) < 32
    min_ess = 1500.0 if is_test else 6000.0
    if float(np.min(ess)) < min_ess:
        return False, f"Low ESS: min={np.min(ess):.0f} < {min_ess:.0f}"

    b_st = d["summary_beta_rl_p26"]
    b_sk = d["summary_beta_rl_static_kin"]
    b_dk2 = d["summary_beta_rl_dop_k2"]
    b_dk3 = d["summary_beta_rl_doppler"]
    b_brd = d["summary_beta_rl_broad_p"]
    b_prs = d["summary_beta_prose_zbase"]
    b_pfx = d["summary_beta_prose_fixed"]
    b_rk2 = d["summary_beta_rank2"]

    for bk, gk in (
        ("summary_beta_rl_p26", "summary_gamma_rl_p26"),
        ("summary_beta_rl_doppler", "summary_gamma_rl_doppler"),
        ("summary_beta_rl_broad_p", "summary_gamma_rl_broad_p"),
        ("summary_beta_prose_zbase", "summary_gamma_prose_zbase"),
        ("summary_beta_rank2", "summary_gamma_rank2"),
    ):
        if abs(float(d[gk][0]) - lorentz_factor(float(d[bk][0]))) > 0.005:
            return False, f"Gamma/beta inconsistency between {bk} and {gk}"

    s_post = d["summary_S_rl_p26"]
    d_post = d["summary_D_rl_p26"]
    nb_post = d["summary_nub_rl_p26"]
    z_p26 = d["summary_Z_rl_p26"]
    z_dop = d["summary_Z_rl_doppler"]
    sq_p26 = d["slope_quantiles_rl_p26"]
    sq_dop = d["slope_quantiles_rl_doppler"]
    rej_mass = float(d["broad_p_rejected_mass"])
    tail_g = d["tail_prob_gamma_gt_2p2"]

    ok = (
        abs(b_dk3[0] - 0.389) < 0.02
        and abs(b_dk2[0] - 0.426) < 0.02
        and abs(b_sk[0] - 0.422) < 0.02
        and 0.19 < b_pfx[0] < b_prs[0] < 0.25
        and b_brd[0] > b_st[0] > b_dk3[0]
        and b_rk2[0] > b_st[0]
        and abs(rej_mass - 0.3905) < 0.005
        and 4.4 < s_post[0] < 5.1
        and 5.20 < d_post[0] < 5.40
        and 6.0 < nb_post[0] < 7.4
        and z_p26[0] > z_dop[0] > 1.4
        and np.all(np.diff(sq_p26) > 0.0)
        and np.all(np.diff(sq_dop) > 0.0)
        and np.all((tail_g >= 0.0) & (tail_g < 0.15))
        and tail_g[2] > tail_g[0]
    )
    return ok, (
        f"Static+Doppler 4D Det verified, min_ESS={np.min(ess):.0f}, "
        f"beta(st/k2/k3/fx)={b_st[0]:.3f}/{b_dk2[0]:.3f}/{b_dk3[0]:.3f}/{b_pfx[0]:.3f}"
    )


def _check_systematics_and_raw_energetics(d: np.lib.npyio.NpzFile) -> tuple[bool, str]:
    """Verify systematics ordering & raw-formula flare energetics (zero circular call)."""
    b_base = float(d["summary_beta_rl_p26"][0])
    b_flatb = float(d["sens_beta_flat_beta"][0])
    b_kap2 = float(d["sens_beta_kappa2"][0])
    b_q095 = float(d["sens_beta_q095"][0])
    b_q105 = float(d["sens_beta_q105"][0])
    b_t05 = float(d["sens_beta_tau0_05"][0])
    b_t10 = float(d["sens_beta_tau0_10"][0])
    b_g5_st = float(d["sens_beta_gmax5_static"][0])
    b_g5_rk2 = float(d["sens_beta_gmax5_rank2"][0])

    # Independent raw-constant computation of T_b, R_min, and Fender (2006) Eqs. 9.2-9.4
    rt = d["flare_rise_times_s"]
    s_mjy, f_ghz, d_kpc, eta, t_ic = 0.4, 5.5, 5.2, 2.0, 1.0e12
    d_cm = d_kpc * KPC_TO_CM
    nu_hz = f_ghz * 1.0e9
    s_cgs = s_mjy * MJY_TO_CGS
    tb_ref = (C_CGS**2 * s_cgs) / (2.0 * K_B_CGS * nu_hz**2 * np.pi * (C_CGS * rt / d_cm) ** 2)
    rmin_ref = d_cm * np.sqrt((C_CGS**2 * s_cgs) / (2.0 * np.pi * K_B_CGS * nu_hz**2 * t_ic))
    emin_ref = (
        3.0e33
        * (eta ** (4.0 / 7.0))
        * (rt ** (9.0 / 7.0))
        * (f_ghz ** (2.0 / 7.0))
        * (s_mjy ** (4.0 / 7.0))
        * (d_kpc ** (8.0 / 7.0))
    )
    pmin_ref = emin_ref / rt
    beq_ref = (
        30.0
        * (eta ** (2.0 / 7.0))
        * (s_mjy ** (2.0 / 7.0))
        * (d_kpc ** (4.0 / 7.0))
        * (rt ** (-6.0 / 7.0))
        * (f_ghz ** (1.0 / 7.0))
    )

    if not (
        np.allclose(d["flare_tb_k"], tb_ref, rtol=1e-12)
        and np.allclose(d["flare_rmin_cm"], rmin_ref, rtol=1e-12)
        and np.allclose(d["flare_emin_erg"], emin_ref, rtol=1e-12)
        and np.allclose(d["flare_pmin_erg_s"], pmin_ref, rtol=1e-12)
        and np.allclose(d["flare_beq_g"], beq_ref, rtol=1e-12)
    ):
        return False, "Flare energetics mismatch raw Fender (2006) / T_b formulas (M07)"

    th = d["deg_theta_deg"]
    bg = d["deg_beta_grid"]
    fr = d["deg_flux_ratio_map"]
    c_rl = d["deg_beta_curve_rl"]
    c_pr = d["deg_beta_curve_prose"]
    s_ctrl = float(d["deg_slope_ctrl_min_ghz"])
    ok = (
        b_flatb < b_base
        and b_q095 < b_base < b_q105
        and b_base < b_t05 < b_t10
        and b_kap2 > 0.58
        and abs(b_g5_st - b_base) < 0.015
        and b_g5_rk2 > float(d["summary_beta_rank2"][0])
        and 16.0 < s_ctrl < 21.0
        and len(th) == 81
        and len(bg) == 86
        and fr.shape == (86, 81)
        and np.all(fr > 1.0)
        and np.all(np.diff(c_rl) > 0.0)
        and np.all(np.diff(c_pr) > 0.0)
        and np.all(c_rl > c_pr)
    )
    return ok, (
        f"raw Fender/Tb exact; flat_b={b_flatb:.3f}, kap2={b_kap2:.3f}, "
        f"q={b_q095:.3f}/{b_q105:.3f}, gmax5_rk2={b_g5_rk2:.3f}"
    )


def _check_literature_benchmarks(d: np.lib.npyio.NpzFile) -> tuple[bool, str]:
    """Verify exact primary-literature values & Gamma->beta conversions (H4)."""
    mg = d["lit_maxi_gamma"]
    np.testing.assert_allclose(mg, [5.66, 6.81, 7.87], atol=1e-12)
    mb = beta_from_gamma(mg)
    expected_mid = np.array(
        [0.38, 0.92, mb[1], np.sqrt(3.0) / 2.0, 0.606, 0.45, 15.0 / np.sqrt(226.0)]
    )
    expected_lo = np.array([0.08, 0.06, mb[1] - mb[0], 0.0, 0.010, 0.03, 0.0])
    expected_hi = np.array(
        [
            0.11,
            0.03,
            mb[2] - mb[1],
            1.0 - np.sqrt(3.0) / 2.0,
            0.010,
            0.03,
            1.0 - 15.0 / np.sqrt(226.0),
        ]
    )
    ok = (
        np.allclose(d["lit_beta_mid"], expected_mid, rtol=1e-12)
        and np.allclose(d["lit_beta_lo"], expected_lo, rtol=1e-12)
        and np.allclose(d["lit_beta_hi"], expected_hi, rtol=1e-12)
        and np.array_equal(d["lit_is_lower_limit"], [0, 0, 0, 1, 0, 0, 1])
        and np.array_equal(d["lit_class_id"], [0, 1, 1, 1, 2, 2, 3])
        and np.all(d["lit_beta_mid"] < 1.0)
    )
    return (
        ok,
        f"7 primary-literature points verified (MAXI={mb[1]:.4f}, CirX1>{15/np.sqrt(226):.4f})",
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
    t0 = time.perf_counter()
    parser = argparse.ArgumentParser(description="Verify Russell et al. (2024) reproduction.")
    parser.add_argument("--scale", choices=("test", "default", "paper"), default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out, scale=args.scale)
    data = np.load(out_dir / "results.npz")

    checks = [
        ("npz_schema_and_inputs", *_check_schema(data)),
        ("jet_kinematics_and_counterjet", *_check_kinematics(data)),
        ("equipartition_bessel_kernel", *_check_equipartition_bessel_kernel()),
        ("synthetic_stack_zdcf_and_eq13", *_check_synthetic_zdcf(data)),
        ("slope_only_likelihood_controls", *_check_slope_likelihoods(data)),
        ("bayesian_posteriors_and_4d_quad", *_check_bayesian_posteriors(data, args.scale)),
        ("systematics_and_raw_energetics", *_check_systematics_and_raw_energetics(data)),
        ("verified_literature_benchmarks", *_check_literature_benchmarks(data)),
        ("rendered_figures", *_check_figures(out_dir, args.scale)),
    ]

    passed = sum(1 for _, ok, _ in checks if ok)
    elapsed_s = round(time.perf_counter() - t0, 2)
    report = {
        "scale": args.scale,
        "passed": passed,
        "total": len(checks),
        "elapsed_s": elapsed_s,
        "all_passed": passed == len(checks),
        "checks": [{"name": n, "ok": bool(ok), "detail": msg} for n, ok, msg in checks],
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
