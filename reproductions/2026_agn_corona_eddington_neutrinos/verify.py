"""Independent L4 verification for Wei, Al-Fadhel & Murase (2026), arXiv:2612.49088v1.

Runs ten independent mathematical, physical, convergence, and vector-benchmark
checks (V01-V10) and writes ``verification.json`` in the target output directory.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from astrolab._io import add_output_argument, output_directory  # noqa: E402
from astrolab.agn_population import (  # noqa: E402
    L_EDD_PER_MSUN_ERG_S,
    _refine_hybrid_mu_vectorized,
    bolometric_correction_hybrid,
    boxcox_log_shape,
    construct_joint_agn_population,
    invert_stellar_mass_from_bh,
    log_stellar_mass_jacobian,
    solve_hybrid_accretion_parameters,
)
from astrolab.coronal_reconnection import gravitational_radius_cm  # noqa: E402
from astrolab.cosmological_backgrounds import (  # noqa: E402
    integrate_diffuse_background,
)
from astrolab.hadronic_pp import M_PROTON_GEV, pp_inelastic_cross_section  # noqa: E402
from astrolab.photomeson import C_CGS, GEV_TO_ERG  # noqa: E402
from astrolab.turbulent_corona import (  # noqa: E402
    MB_TO_CM2,
    compute_turbulent_corona_spectrum,
    schwarzschild_radius_cm,
    solve_chang_cooper_steady_state,
)

REPRO_DIR = Path(__file__).resolve().parent
BENCHMARK_PATH = REPRO_DIR / "reference" / "paper_benchmarks.json"
ZOU24_PATH = REPRO_DIR / "reference" / "zou2024_params.npz"


def verify(out_dir: Path) -> dict[str, Any]:
    """Run V01-V10 verification suite against outputs in ``out_dir``."""
    t_start = time.perf_counter()
    pop = np.load(out_dir / "population_results.npz")
    diff = np.load(out_dir / "diffuse_results.npz")
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    bm = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    zou_npz = np.load(ZOU24_PATH)
    zou_maps = {k: zou_npz[k] for k in zou_npz.files}

    checks: list[dict[str, Any]] = []

    def record(cid: str, name: str, passed: bool, metric: str, detail: dict[str, Any]) -> None:
        checks.append(
            {
                "id": cid,
                "name": f"{cid} {name}",
                "ok": bool(passed),
                "detail": metric,
                "metrics": detail,
            }
        )

    # V01: Bolometric correction values, 5.4% jump at 1e45, and NGC 1068 lambda_Edd
    kx_43 = float(bolometric_correction_hybrid(4.0e43))
    kx_45_lo = float(bolometric_correction_hybrid(1.0e45))
    kx_45_hi = float(bolometric_correction_hybrid(1.0e45 * (1.0 + 1.0e-9)))
    kx_46 = float(bolometric_correction_hybrid(1.0e46))
    jump = (kx_45_hi - kx_45_lo) / kx_45_lo
    lam_1068 = (kx_43 * 4.0e43) / (L_EDD_PER_MSUN_ERG_S * 1.0e7)
    v01_ok = (
        abs(kx_43 - 14.39845) < 1e-3
        and abs(kx_45_lo - 99.07870) < 5e-3
        and abs(kx_45_hi - 104.42429) < 5e-3
        and abs(kx_46 - 244.9402) < 5e-2
        and abs(jump - 0.05395) < 1e-3
        and abs(lam_1068 - 0.457094) < 1e-4
    )
    record(
        "V01",
        "Hybrid bolometric correction, 1e45 jump & NGC 1068",
        v01_ok,
        f"jump={jump*100:.2f}%, lambda_1068={lam_1068:.6f}",
        {"kx_43": kx_43, "kx_45_lo": kx_45_lo, "kx_45_hi": kx_45_hi, "kx_46": kx_46},
    )

    # V02: Analytic Jacobian vs centered finite difference
    lx_t = 1.0e44
    lbol_t = float(bolometric_correction_hybrid(lx_t)) * lx_t
    eps = 1.0e-6
    max_j_rel = 0.0
    for u_val in (-2.0, -1.5, -1.0, -0.5):
        mbh_c = lbol_t / (L_EDD_PER_MSUN_ERG_S * 10.0**u_val)
        mbh_p = lbol_t / (L_EDD_PER_MSUN_ERG_S * 10.0 ** (u_val + eps))
        mbh_m = lbol_t / (L_EDD_PER_MSUN_ERG_S * 10.0 ** (u_val - eps))
        j_fd = abs(
            float(invert_stellar_mass_from_bh(mbh_p, lx_t))
            - float(invert_stellar_mass_from_bh(mbh_m, lx_t))
        ) / (2.0 * eps)
        j_ana = float(log_stellar_mass_jacobian(mbh_c, lx_t))
        max_j_rel = max(max_j_rel, abs(j_ana - j_fd) / j_fd)
    record(
        "V02",
        "Analytic Jacobian vs finite difference",
        max_j_rel < 1.0e-7,
        f"max_rel_err={max_j_rel:.2e}",
        {"max_rel_err": max_j_rel},
    )

    # V03: Hybrid Zou24+Zou25 continuity & normalization across interpolated (m, z) midpoints
    from scipy.interpolate import RegularGridInterpolator

    interps_z = {
        k: RegularGridInterpolator(
            (zou_maps["logm_grid"], zou_maps["log1pz_grid"]),
            zou_maps[k],
            bounds_error=False,
            fill_value=None,
        )
        for k in ("logA", "loglambdac", "gamma1", "gamma2")
    }
    max_cont_err = 0.0
    max_norm_err = 0.0
    v_lo = np.linspace(27.0, 31.5, 400)
    ln10 = float(np.log(10.0))
    m_mids = np.linspace(9.625, 11.875, 10)
    for z_chk in (0.05, 0.5, 2.0, 3.5):
        pts_c = np.column_stack([m_mids, np.full(m_mids.size, np.log10(1.0 + z_chk))])
        a_v = np.power(10.0, interps_z["logA"](pts_c))
        lc_v = interps_z["loglambdac"](pts_c)
        g1_v = interps_z["gamma1"](pts_c)
        g2_v = interps_z["gamma2"](pts_c)
        i_hi_v = np.where(
            lc_v > 31.5,
            a_v * (np.power(10.0, -g1_v * (31.5 - lc_v)) - 1.0) / (g1_v * ln10)
            + a_v / (g2_v * ln10),
            a_v * np.power(10.0, -g2_v * (31.5 - lc_v)) / (g2_v * ln10),
        )
        p_join_v = np.where(
            lc_v > 31.5,
            a_v * np.power(10.0, -g1_v * (31.5 - lc_v)),
            a_v * np.power(10.0, -g2_v * (31.5 - lc_v)),
        )
        mu0_0, _, _ = solve_hybrid_accretion_parameters(
            float(np.log10(a_v[0])), float(lc_v[0]), float(g1_v[0]), float(g2_v[0])
        )
        mu_r, lamp_r = _refine_hybrid_mu_vectorized(
            np.full(m_mids.size, mu0_0), p_join_v, np.maximum(1.0 - i_hi_v, 1.0e-6)
        )
        for im in range(m_mids.size):
            p_lo_j = float(np.exp(lamp_r[im] + boxcox_log_shape(31.5, float(mu_r[im]))))
            max_cont_err = max(
                max_cont_err, abs(p_lo_j - float(p_join_v[im])) / float(p_join_v[im])
            )
            tot = float(
                np.trapezoid(np.exp(lamp_r[im] + boxcox_log_shape(v_lo, float(mu_r[im]))), v_lo)
            ) + float(i_hi_v[im])
            max_norm_err = max(max_norm_err, abs(tot - 1.0))
    record(
        "V03",
        "Hybrid accretion continuity & normalization (40 midpoints)",
        max_cont_err < 1.0e-10 and max_norm_err < 1.0e-3,
        f"cont_err={max_cont_err:.2e}, norm_err={max_norm_err:.2e}",
        {"max_cont_err": max_cont_err, "max_norm_err": max_norm_err},
    )

    # V04: CERPDF normalization & exact Ueda+2014 XLF recovery vs Fig. 3(b)
    x_grid = pop["log_lx_grid"]
    u_grid = pop["log_lambda_grid"]
    z_grid = pop["z_grid"]
    rho_joint_f64 = pop["rho_joint"].astype(np.float64)
    xlf_in = pop["xlf_input"]
    cerpdf_from_rho = np.where(
        xlf_in[:, :, None] > 0.0, rho_joint_f64 / np.maximum(xlf_in[:, :, None], 1.0e-300), 0.0
    )
    cer_int = np.trapezoid(cerpdf_from_rho, u_grid, axis=2)
    active = cer_int > 0.0
    max_cer_err = float(np.max(np.abs(cer_int[active] - 1.0)))
    xlf_rel_err = float(
        np.max(
            np.abs(pop["xlf_reconstructed"][active] - xlf_in[active])
            / np.maximum(xlf_in[active], 1.0e-300)
        )
    )
    # Check Fig. 3(b) vector anchors
    f3 = bm["fig3_erdf_xlf"]
    max_xlf_bm_err = 0.0
    for iz, bkey in zip(pop["iz_anchors"], ("z0p3", "z2p0", "z3p5")):
        for lx_val, ref in zip(f3["xlf_anchors"]["Lx_erg_s"], f3["xlf_anchors"][bkey]):
            calc = float(np.interp(np.log10(lx_val), x_grid, pop["xlf_reconstructed"][int(iz)]))
            max_xlf_bm_err = max(max_xlf_bm_err, abs(calc - ref) / ref)
    record(
        "V04",
        "CERPDF unit norm & Ueda+2014 XLF recovery",
        max_cer_err < 1.0e-5 and xlf_rel_err < 1.0e-6 and max_xlf_bm_err < 5.0e-3,
        f"cer_err={max_cer_err:.1e}, xlf_bm_err={max_xlf_bm_err*100:.3f}%",
        {"max_cer_err": max_cer_err, "xlf_rel_err": xlf_rel_err, "max_xlf_bm_err": max_xlf_bm_err},
    )

    # V05: Independent ERDF & effective lambda_Edd vs Figs. 2 & 3(a) vector benchmarks
    max_erdf_rel = 0.0
    for iz, bkey in zip(pop["iz_anchors"], ("z0p3", "z2p0", "z3p5")):
        for lam_val, ref in zip(f3["erdf_anchors"]["lambda"], f3["erdf_anchors"][bkey]):
            calc = float(
                10.0
                ** np.interp(
                    np.log10(lam_val), u_grid, np.log10(np.maximum(pop["erdf"][int(iz)], 1.0e-300))
                )
            )
            max_erdf_rel = max(max_erdf_rel, abs(calc - ref) / ref)

    f2_anc = bm["fig2_effective_lambda"]["anchors"]
    max_lam_dex = 0.0
    for lx_val, ref in zip(f2_anc["Lx_erg_s"], f2_anc["population_z0"]):
        calc = float(10.0 ** np.interp(np.log10(lx_val), x_grid, np.log10(pop["lam_eff_z0"])))
        max_lam_dex = max(max_lam_dex, abs(np.log10(calc / ref)))
    # Test scale uses coarser grids; allow 0.12 dex / 12%
    tol_erdf = 0.12 if summary["scale"] == "test" else 0.08
    tol_lam_dex = 0.12 if summary["scale"] == "test" else 0.09
    record(
        "V05",
        "ERDF & effective lambda_Edd vs Figs. 2 & 3(a)",
        max_erdf_rel < tol_erdf and max_lam_dex < tol_lam_dex,
        f"max_erdf_rel={max_erdf_rel*100:.2f}%, max_lam_dex={max_lam_dex:.3f}",
        {"max_erdf_rel": max_erdf_rel, "max_lam_dex": max_lam_dex},
    )

    # V06: Cosmological Eq. 17 SED vs differential equivalence & non-renormalization cut
    e_test = np.geomspace(1.0e3, 1.0e6, 12)
    eps_test = np.geomspace(1.0e2, 1.0e8, 40)
    sed_test = np.broadcast_to(
        1.0e42 * np.power(eps_test / 1.0e4, -0.5)[None, None, :],
        (x_grid.size, u_grid.size, eps_test.size),
    ).copy()
    r_sed = integrate_diffuse_background(
        e_test, z_grid, x_grid, u_grid, pop["rho_joint"], eps_test, sed_test, formulation="sed"
    )
    r_dif = integrate_diffuse_background(
        e_test,
        z_grid,
        x_grid,
        u_grid,
        pop["rho_joint"],
        eps_test,
        sed_test,
        formulation="differential",
    )
    eq17_diff = float(
        np.max(
            np.abs(r_sed.e2_phi_gev_cm2_s_sr - r_dif.e2_phi_gev_cm2_s_sr)
            / np.maximum(r_sed.e2_phi_gev_cm2_s_sr, 1.0e-300)
        )
    )
    # Restricted lambda cut must strictly reduce flux relative to full support
    r_cut = integrate_diffuse_background(
        e_test,
        z_grid,
        x_grid,
        u_grid,
        pop["rho_joint"],
        eps_test,
        sed_test,
        log_lambda_limits=(float(np.log10(3.0e-3)), float(np.log10(10.0))),
    )
    cut_strictly_smaller = bool(np.all(r_cut.e2_phi_gev_cm2_s_sr < r_sed.e2_phi_gev_cm2_s_sr))
    record(
        "V06",
        "Eq. 17 SED-vs-differential equivalence & cut weight",
        eq17_diff < 1.0e-10 and cut_strictly_smaller,
        f"rel_diff={eq17_diff:.2e}, cut_preserves_weight={cut_strictly_smaller}",
        {"eq17_rel_diff": eq17_diff, "cut_strictly_smaller": cut_strictly_smaller},
    )

    # V07: Self-contained active marginal closure (no hidden mask) & redshift Jacobian
    e2_a = diff["A_prime_e2phi_nu"]
    m_pos = e2_a > 1.0e-15
    u_act = diff["A_prime_log_lambda_active"]
    x_act = diff["A_prime_log_lx_active"]
    err_u = float(
        np.max(
            np.abs(
                np.trapezoid(diff["A_prime_d_e2phi_dlog_lambda_active"][m_pos], u_act, axis=1)
                - e2_a[m_pos]
            )
            / e2_a[m_pos]
        )
    )
    err_x = float(
        np.max(
            np.abs(
                np.trapezoid(diff["A_prime_d_e2phi_dlog_lx_active"][m_pos], x_act, axis=1)
                - e2_a[m_pos]
            )
            / e2_a[m_pos]
        )
    )
    err_z = float(
        np.max(
            np.abs(np.trapezoid(diff["A_prime_d_e2phi_dz"][m_pos], z_grid, axis=1) - e2_a[m_pos])
            / e2_a[m_pos]
        )
    )
    jac_err = float(
        np.max(
            np.abs(
                diff["A_prime_d_e2phi_dlog_z"][m_pos]
                - np.log(10.0) * z_grid[None, :] * diff["A_prime_d_e2phi_dz"][m_pos]
            )
        )
    )
    record(
        "V07",
        "Self-contained marginal closure & redshift Jacobian",
        max(err_u, err_x, err_z) < 1.0e-12 and jac_err < 1.0e-15,
        f"closure_err={max(err_u, err_x, err_z):.2e}, jac_err={jac_err:.1e}",
        {"err_u": err_u, "err_x": err_x, "err_z": err_z, "jac_err": jac_err},
    )

    # V08: R_S = 2 r_g, raw unclipped Chang-Cooper conservation & exact 0.5*L_pp neutrino yield
    r_ratio = float(schwarzschild_radius_cm(1.0e7)) / float(gravitational_radius_cm(1.0e7))
    y_cc = np.linspace(0.0, 14.0, 201)
    dy_cc = float(y_cc[1] - y_cc[0])
    e_cc = np.exp(y_cc)
    q_cc = np.zeros_like(e_cc)
    q_cc[60] = 1.0 / dy_cc
    u_cc = solve_chang_cooper_steady_state(
        y_cc,
        np.power(e_cc / e_cc[60], -1.0 / 3.0),
        1.0e-4 * e_cc / e_cc[-1],
        np.full_like(e_cc, 0.05),
        q_cc,
    )
    min_raw_u = float(np.min(u_cc))
    cons_err = abs(float(np.sum(0.05 * u_cc) * dy_cc) - 1.0)
    # Discriminating pure-pp test: L_nu,pp == 0.5 * L_pp,loss without meson cooling
    spec_pp = compute_turbulent_corona_spectrum(
        4.0e43,
        0.457,
        k_x=14.39845,
        r_cal=3.0,
        q=5.0 / 3.0,
        eta_tur=18.0,
        f_inj_1tev=4.0e-5,
        alpha=0.1,
        beta=1.0,
        n_p_grid=109,
        include_pgamma=False,
        include_pp=True,
        include_meson_cooling=False,
    )
    tp_pp = np.maximum(spec_pp.eps_p_gev - M_PROTON_GEV, 0.0)
    r_pp_chk = 0.5 * spec_pp.state.n_p_cm3 * C_CGS * (pp_inelastic_cross_section(tp_pp) * MB_TO_CM2)
    l_pp_loss = spec_pp.state.volume_cm3 * float(
        np.trapezoid(
            spec_pp.u_p_cm3 * spec_pp.eps_p_gev * GEV_TO_ERG * r_pp_chk, np.log(spec_pp.eps_p_gev)
        )
    )
    l_nu_pp = float(np.trapezoid(spec_pp.nu_sed_erg_s, np.log(spec_pp.eps_nu_gev)))
    pp_yield_err = abs(l_nu_pp - 0.5 * l_pp_loss) / max(0.5 * l_pp_loss, 1.0e-300)
    record(
        "V08",
        "R_S = 2 r_g, raw Chang-Cooper conservation & pp 1/2 yield",
        abs(r_ratio - 2.0) < 1.0e-12
        and min_raw_u >= -1.0e-12 * float(np.max(u_cc))
        and cons_err < 1.0e-11
        and pp_yield_err < 1.0e-11,
        f"R_S/r_g={r_ratio:.6f}, min_u={min_raw_u:.1e}, "
        f"cons={cons_err:.1e}, pp_err={pp_yield_err:.1e}",
        {
            "r_s_over_r_g": r_ratio,
            "min_raw_u": min_raw_u,
            "conservation_err": cons_err,
            "pp_half_yield_err": pp_yield_err,
        },
    )

    # V09: Plan-level diffuse neutrino thresholds (factor-of-3 across all 3 models, PeV > 2x)
    ma = summary["models"]["A_prime"]
    mc = summary["models"]["C_prime"]
    md = summary["models"]["D_prime"]
    f7_a = bm["fig7_diffuse_flux"]["anchors_nu"]
    ratios_10_100 = {
        "A_10": ma["e2phi_nu_10TeV"] / f7_a["A_prime"][0],
        "A_100": ma["e2phi_nu_100TeV"] / f7_a["A_prime"][1],
        "C_10": mc["e2phi_nu_10TeV"] / f7_a["C_prime"][0],
        "C_100": mc["e2phi_nu_100TeV"] / f7_a["C_prime"][1],
        "D_10": md["e2phi_nu_10TeV"] / f7_a["D_prime"][0],
        "D_100": md["e2phi_nu_100TeV"] / f7_a["D_prime"][1],
    }
    in_factor_3 = all((1.0 / 3.0) < r < 3.0 for r in ratios_10_100.values())
    pev_c_over_a = mc["e2phi_nu_1PeV"] / max(ma["e2phi_nu_1PeV"], 1.0e-30)
    pev_d_over_a = md["e2phi_nu_1PeV"] / max(ma["e2phi_nu_1PeV"], 1.0e-30)
    pev_ordering = (pev_c_over_a > 2.0) and (pev_d_over_a > 2.0)
    # Check downward trend across 10 TeV -> 100 TeV -> 1 PeV on all 3 models
    trend_ok = all(
        (m["eff_1PeV"]["lambda_eff"] < m["eff_100TeV"]["lambda_eff"] < m["eff_10TeV"]["lambda_eff"])
        and (m["eff_1PeV"]["lx_eff"] < m["eff_100TeV"]["lx_eff"] < m["eff_10TeV"]["lx_eff"])
        and (m["eff_1PeV"]["z_eff"] < m["eff_100TeV"]["z_eff"] < m["eff_10TeV"]["z_eff"])
        for m in (ma, mc, md)
    )
    v09_ok = in_factor_3 and pev_ordering and trend_ok
    record(
        "V09",
        "Diffuse neutrino factor-of-3 scale, PeV ordering & 3-point trends",
        v09_ok,
        f"10-100TeV={min(ratios_10_100.values()):.2f}x..{max(ratios_10_100.values()):.2f}x, "
        f"PeV_C/A={pev_c_over_a:.1f}x",
        {
            "ratios_10_100TeV": ratios_10_100,
            "pev_C_over_A": pev_c_over_a,
            "pev_D_over_A": pev_d_over_a,
            "strict_3pt_decrease_all_models": trend_ok,
        },
    )

    # V10: Population ERDF + single-source proton-grid convergence (n_p = 109 -> 217)
    x_coarse = np.unique(
        np.round(np.concatenate([np.linspace(41.0, 46.5, 55), [42.0, 43.0, 44.0, 45.0, 46.0]]), 8)
    )
    u_coarse = np.linspace(-4.0, 2.0, 91)
    z_coarse = np.unique(
        np.round(np.concatenate([np.linspace(0.0, 4.0, 17), [0.0, 0.05, 0.3, 2.0, 3.5, 4.0]]), 8)
    )
    pop_c = construct_joint_agn_population(
        x_coarse, u_coarse, z_coarse, zou_maps, smooth=True, target_edf=8.0, n_m_tab=31
    )
    iz_03_c = int(np.argmin(np.abs(z_coarse - 0.3)))
    erdf_c = np.trapezoid(pop_c.rho_joint[iz_03_c], x_coarse, axis=0)
    iz_03 = int(pop["iz_anchors"][0])
    conv_errs = []
    for lv in (0.01, 0.1):
        v_c = float(np.interp(np.log10(lv), u_coarse, erdf_c))
        v_f = float(np.interp(np.log10(lv), u_grid, pop["erdf"][iz_03]))
        conv_errs.append(abs(v_c - v_f) / v_f)
    max_erdf_conv = max(conv_errs)

    s_109 = compute_turbulent_corona_spectrum(
        4.0e43,
        0.457,
        k_x=14.39845,
        r_cal=3.0,
        q=5.0 / 3.0,
        eta_tur=18.0,
        f_inj_1tev=4.0e-5,
        n_p_grid=109,
    ).l_nu_1_100_tev_erg_s
    s_217 = compute_turbulent_corona_spectrum(
        4.0e43,
        0.457,
        k_x=14.39845,
        r_cal=3.0,
        q=5.0 / 3.0,
        eta_tur=18.0,
        f_inj_1tev=4.0e-5,
        n_p_grid=217,
    ).l_nu_1_100_tev_erg_s
    np_conv_err = abs(s_109 - s_217) / s_217
    tol_conv = 0.08 if summary["scale"] == "test" else 0.05
    record(
        "V10",
        "Population ERDF & single-source proton-grid convergence",
        max_erdf_conv < tol_conv and np_conv_err < 0.01,
        f"erdf_conv={max_erdf_conv*100:.2f}%, n_p_conv={np_conv_err*100:.3f}%",
        {
            "erdf_z0p3_conv_rel_diffs": conv_errs,
            "ngc1068_np109_vs_217_rel_diff": np_conv_err,
            "tolerance": tol_conv,
        },
    )

    n_passed = sum(int(c["ok"]) for c in checks)
    all_passed = n_passed == len(checks)
    elapsed_s = round(time.perf_counter() - t_start, 3)
    report = {
        "reproduction": "2026_agn_corona_eddington_neutrinos",
        "scale": summary["scale"],
        "passed": n_passed,
        "total": len(checks),
        "elapsed_s": elapsed_s,
        "all_passed": all_passed,
        "checks": checks,
    }
    (out_dir / "verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Wei+2026 reproduction outputs.")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out)
    report = verify(out)
    for c in report["checks"]:
        mark = "PASS" if c["ok"] else "FAIL"
        print(f"  [{mark}] {c['name']}: {c['detail']}")
    print(
        f"Verification summary: {report['passed']}/{report['total']} passed "
        f"in {report['elapsed_s']:.2f}s."
    )
    if not report["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
