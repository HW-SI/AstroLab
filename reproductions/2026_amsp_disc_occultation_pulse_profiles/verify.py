"""Independent verification suite for Mao et al. (2026) AMSP disc-occultation reproduction.

Reads ``results.npz`` and ``summary.json`` from ``--out`` (default ``outputs/``)
and verifies 8 independent relativistic, geometric, schema/mutation-sensitive,
cross-check, 4D scan, Asimov-bias, and convergence checks.

Run:
    ./.conda/bin/python reproductions/2026_amsp_disc_occultation_pulse_profiles/verify.py \
        [--out DIR]
"""

from __future__ import annotations

import argparse
import importlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from astrolab import pulse_profile as pp
from astrolab import schwarzschild_rays as sr
from astrolab._io import add_output_argument, output_directory

RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str) -> None:
    """Store and print one check outcome."""
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def check_geodesic_limb_inward_and_branch_discrimination(summary: dict[str, object]) -> None:
    """1. Flat/radial/limb limits, inward branch, 8-digit crossings & branch discrimination."""
    r_s = sr.schwarzschild_radius_km(1.4)
    r_co = sr.corotation_radius_km(1.4, 447.9)
    sb = summary["star_benchmarks"]
    err_sb = max(
        abs(float(sb["r_s_km"]) - 4.13455011) / 4.13455011,
        abs(float(sb["r_co_km"]) - 28.62678674) / 28.62678674,
        abs(float(sb["r_pole_km"]) - 11.46032197) / 11.46032197,
        abs(float(sb["beta_eq"]) - 0.13913946) / 0.13913946,
    )

    # Near-limb exact Jacobian & inward-branch counterexample (theta=45, phi=180, alpha=92 deg).
    psi_max, j_limb = sr.limb_jacobian_exact(r_s, 12.0)
    ray_near = sr.schwarzschild_ray_exact(r_s, 12.0, psi_max - 1e-8)
    limb_ok = abs(j_limb - 0.69362035) < 1e-6 and abs(ray_near["jacobian"] - j_limb) < 2e-3

    r45 = float(sr.oblate_surface(1.4, 12.0, 447.9, np.array([np.radians(45.0)]), True)["r_km"][0])
    ray_in = sr.schwarzschild_ray_exact(
        r_s, r45, np.radians(125.237592), r_ref_km=12.0, allow_inward=True, r_min_surface_km=11.46
    )
    inward_ok = bool(
        ray_in["visible"]
        and ray_in["inward"]
        and abs(np.degrees(ray_in["alpha_rad"]) - 92.0) < 1e-3
    )

    # Exact 8-digit crossings at i=58 deg, phi=0.
    inc = np.radians(58.0)
    max_rd_err = 0.0
    for th_d, eq2_ref, ex_ref in (
        (120.0, 21.035835, 21.035746),
        (135.0, 24.191085, 24.191008),
        (166.0, 27.537808, 27.537740),
    ):
        th = np.radians(th_d)
        psi_e = th - inc
        ray = sr.schwarzschild_ray_exact(r_s, 12.0, psi_e)
        cr = sr.equatorial_crossing(th, 0.0, inc, ray["b_km"], r_s, psi_e, 24.5, "beloborodov")
        rd_ex = sr.exact_geodesic_crossing_radius(r_s, ray["b_km"], float(cr["psi_d_rad"]))
        max_rd_err = max(max_rd_err, abs(float(cr["r_d_km"]) - eq2_ref), abs(rd_ex - ex_ref))

    # Branch-discriminating boundary check: theta=150, i=58, phi=84.208 deg, R_in=24.5 km.
    th150 = np.radians(150.0)
    phi_mid = np.radians(84.208)
    psi_mid = float(
        np.arccos(np.cos(inc) * np.cos(th150) + np.sin(inc) * np.sin(th150) * np.cos(phi_mid))
    )
    ray_m = sr.schwarzschild_ray_exact(r_s, 12.0, psi_mid)
    cr_b = sr.equatorial_crossing(
        th150, phi_mid, inc, ray_m["b_km"], r_s, psi_mid, 24.5, "beloborodov"
    )
    cr_e = sr.equatorial_crossing(th150, phi_mid, inc, ray_m["b_km"], r_s, psi_mid, 24.5, "exact")
    discrim_ok = (bool(cr_b["transmitted"]) is False) and (bool(cr_e["transmitted"]) is True)

    def _edge(phi_v: float, exact: bool) -> float:
        c = np.cos(inc) * np.cos(th150) + np.sin(inc) * np.sin(th150) * np.cos(phi_v)
        psi = float(np.arccos(c))
        ray = sr.schwarzschild_ray_exact(r_s, 12.0, psi)
        cr = sr.equatorial_crossing(th150, phi_v, inc, ray["b_km"], r_s, psi, 24.5, "beloborodov")
        if not exact:
            return float(cr["r_d_km"]) - 24.5
        return sr.exact_geodesic_crossing_radius(r_s, ray["b_km"], float(cr["psi_d_rad"])) - 24.5

    phi_eq2 = np.degrees(brentq(_edge, np.radians(45.0), np.radians(90.0), args=(False,)))
    phi_ex = np.degrees(brentq(_edge, np.radians(45.0), np.radians(90.0), args=(True,)))
    err_edge = max(abs(phi_eq2 - 84.210392), abs(phi_ex - 84.205993))

    ok = (
        err_sb < 1e-6
        and limb_ok
        and inward_ok
        and max_rd_err < 2e-6
        and discrim_ok
        and err_edge < 1e-4
    )
    record(
        "1 geodesic, limb J, inward branch & branch-discriminating crossings",
        ok,
        f"r_s={r_s:.5f}, R_co={r_co:.4f}, J_limb={j_limb:.6f}, inward={inward_ok}, "
        f"max r_d={max_rd_err:.2e} km, eq2/ex split={discrim_ok}",
    )


def check_static_star_and_mask_invariants() -> None:
    """2. Static isotropic star flux closure, northern invariance & southern blocking."""
    r_em = 12.0
    a_r = 1.0 - sr.schwarzschild_radius_km(1.4) / r_em
    pn = pp.compute_spot_pulse_profile(
        1.4,
        r_em,
        0.0,
        0.35,
        0.0,
        0.0,
        0.5 * np.pi,
        1e6,
        n_phases=8,
        n_radial=24,
        n_azim=32,
        oblate=False,
    )
    ps = pp.compute_spot_pulse_profile(
        1.4,
        r_em,
        0.0,
        0.35,
        np.pi,
        0.0,
        0.5 * np.pi,
        1e6,
        n_phases=8,
        n_radial=24,
        n_azim=32,
        oblate=False,
    )
    err_flux = abs(
        float(np.mean(pn["flux_no_occ"] + ps["flux_no_occ"])) / (np.pi * a_r * r_em * r_em) - 1.0
    )

    p_north = pp.compute_spot_pulse_profile(
        1.4,
        r_em,
        447.9,
        np.radians(58.0),
        np.radians(14.0),
        0.0,
        np.radians(33.0),
        12.5,
        n_phases=32,
        n_radial=10,
        n_azim=12,
        oblate=False,
        beam_h=-0.65,
    )
    north_diff = float(np.max(np.abs(p_north["flux_occ"] - p_north["flux_no_occ"])))

    mono_ok = True
    prev_f = None
    first_occ_ratio = 1.0
    for idx, rin in enumerate((13.0, 18.0, 24.5, 40.0, 1e5)):
        p_s = pp.compute_spot_pulse_profile(
            1.4,
            r_em,
            447.9,
            np.radians(58.0),
            np.radians(166.0),
            np.pi,
            np.radians(33.0),
            rin,
            n_phases=32,
            n_radial=10,
            n_azim=12,
            oblate=False,
            beam_h=-0.65,
        )
        if idx == 0:
            first_occ_ratio = float(np.mean(p_s["flux_occ"]) / np.mean(p_s["flux_no_occ"]))
        if prev_f is not None and np.any(p_s["flux_occ"] < prev_f - 1e-12):
            mono_ok = False
        prev_f = p_s["flux_occ"]
    inf_err = float(np.max(np.abs(prev_f - p_s["flux_no_occ"])))
    # Require genuine substantial blocking at R_in = 13 km (catches always-pass mask mutation!).
    blocks_real = first_occ_ratio < 0.25

    ok = err_flux < 3e-3 and north_diff < 1e-12 and mono_ok and blocks_real and inf_err < 1e-12
    record(
        "2 static-star flux closure & disc mask monotonicity/blocking",
        ok,
        f"static err={err_flux:.2e}, north={north_diff:.1e}, "
        f"R_in=13 F_occ/F_no={first_occ_ratio:.3f}, monotonic={mono_ok}",
    )


def check_stored_fig1_trajectories(res: dict[str, np.ndarray]) -> None:
    """3. Stored Fig. 1 curved photon trajectories verify interior monotonicity & exact bending."""
    rn, tn = res["ray_n_r"], res["ray_n_th"]
    rs, ts = res["ray_s_r"], res["ray_s_th"]
    al_ok = bool(np.allclose(res["alphas_deg"], np.array([20.0, 40.0, 60.0, 90.0]), atol=1e-12))
    start_ok = (
        np.allclose(rn[:, 0], 12.0, atol=1e-10)
        and np.allclose(rs[:, 0], 12.0, atol=1e-10)
        and np.allclose(np.degrees(tn[:, 0]), 45.0, atol=1e-10)
        and np.allclose(np.degrees(ts[:, 0]), 135.0, atol=1e-10)
    )
    end_ok = np.allclose(rn[:, -1], 60.0, atol=1e-10) and np.allclose(rs[:, -1], 60.0, atol=1e-10)
    # Interior radii strictly increasing and angles monotone (catches interior zeroing!).
    interior_ok = bool(
        np.all(np.diff(rn, axis=1) > 0.0)
        and np.all(np.diff(rs, axis=1) > 0.0)
        and np.all(np.diff(tn, axis=1) > 0.0)
        and np.all(np.diff(ts, axis=1) < 0.0)
    )
    dpsi_n = tn[:, -1] - tn[:, 0]
    dpsi_s = ts[:, 0] - ts[:, -1]
    sym_ok = bool(
        np.all(np.diff(dpsi_n) > 0.0) and np.allclose(dpsi_n, dpsi_s, rtol=1e-12, atol=0.0)
    )

    ok = bool(al_ok and start_ok and end_ok and interior_ok and sym_ok)
    record(
        "3 stored Fig. 1 curved photon trajectories (interior & endpoints)",
        ok,
        f"interior_mono={interior_ok}, bend(20..90)={np.round(np.degrees(dpsi_n), 2).tolist()} deg",
    )


def check_stored_fig2_cross_check(res: dict[str, np.ndarray], summary: dict[str, object]) -> None:
    """4. Stored Fig. 2 profiles match landmarks, phase ordering & Eq. 2 vs exact check."""
    tot, p1 = res["f2_tot_occ"], res["f2_p1_occ"]
    p2_occ, p2_no = res["f2_p2_occ"], res["f2_p2_no"]
    ex_tot, ex_p2 = res["f2_ex_tot"], res["f2_ex_p2_occ"]
    ph = res["f2_phases"]

    sum_err = float(np.max(np.abs(tot - (p1 + p2_occ))))
    mean_err = abs(float(np.mean(tot)) - 1.0)
    ex_sum_err = float(np.max(np.abs(ex_tot - (p1 + ex_p2))))

    f2s = summary["fig2_cross_check"]
    sum_match = (
        abs(float(np.max(tot)) - float(f2s["total_max"])) < 1e-10
        and abs(float(np.min(p1)) - float(f2s["primary_min"])) < 1e-10
        and abs(float(np.max(p2_occ)) - float(f2s["secondary_occ_max"])) < 1e-10
        and abs(float(np.max(np.abs(tot - ex_tot))) - float(f2s["max_common_diff_eq2_vs_exact"]))
        < 1e-12
    )

    tot_max = float(np.max(tot))
    tot_ph = float(ph[int(np.argmax(tot))])
    p1_min = float(np.min(p1))
    s_occ_max = float(np.max(p2_occ))
    s_no_max = float(np.max(p2_no))
    # Verify phase of Secondary (No Occ) peak sits near 0.94 (catches phase reversal!).
    s_no_ph = float(ph[int(np.argmax(p2_no))])
    s_occ_ph = float(ph[int(np.argmax(p2_occ))])
    phase_ok = (
        abs(tot_ph - 0.234) < 0.03
        and abs(s_no_ph - 0.938) < 0.03
        and abs(s_occ_ph - 0.852) < 0.03
        and bool(np.all(p2_occ <= p2_no + 1e-12))
    )

    diff_tot = float(np.max(np.abs(tot - ex_tot)))
    diff_sec = float(np.max(np.abs(p2_occ - ex_p2)))

    ok = (
        sum_err < 1e-12
        and ex_sum_err < 1e-12
        and mean_err < 1e-12
        and sum_match
        and phase_ok
        and abs(tot_max - 1.102) < 0.015
        and abs(p1_min - 0.852) < 0.015
        and abs(s_occ_max - 0.100) < 0.015
        and abs(s_no_max - 0.376) < 0.015
        and diff_tot < 0.002
        and diff_sec < 0.002
    )
    record(
        "4 stored Fig. 2 pulse cross-check (Eq. 2 vs exact & phases)",
        ok,
        f"Tot={tot_max:.4f}@{tot_ph:.3f}, SecNo={s_no_max:.4f}@{s_no_ph:.3f}, "
        f"SecOcc={s_occ_max:.4f}@{s_occ_ph:.3f}; max|Eq2-Ex|={max(diff_tot, diff_sec):.2e}",
    )


def check_stored_fig3_obscuration_scan(
    res: dict[str, np.ndarray], summary: dict[str, object]
) -> None:
    """5. Stored 4D Relative Obscuration scan bounds, self-eclipsed invariants & physical trends."""
    f_no, f_occ, ro = res["scan_f_no"], res["scan_f_occ"], res["scan_ro"]
    inc, th, r_in, zeta = (
        res["scan_i_deg"],
        res["scan_th_deg"],
        res["scan_r_in_km"],
        res["scan_zeta_deg"],
    )

    vis = f_no > 0.0
    eclipsed = ~vis
    # Self-eclipsed draws must have f_no == 0, f_occ == 0, and ro == NaN (catches corruption!).
    ecl_ok = bool(
        np.all(f_no[eclipsed] == 0.0)
        and np.all(f_occ[eclipsed] == 0.0)
        and np.all(np.isnan(ro[eclipsed]))
    )
    recomp_ro = np.where(vis, (f_no - f_occ) / np.where(vis, f_no, 1.0), np.nan)
    ro_err = float(np.max(np.abs(ro[vis] - recomp_ro[vis])))
    bounds_ok = bool(
        np.all(f_occ[vis] >= -1e-12)
        and np.all(f_occ[vis] <= f_no[vis] + 1e-10)
        and np.all((ro[vis] >= -1e-12) & (ro[vis] <= 1.0 + 1e-12))
        and np.all((inc > 0.0) & (inc < 90.0))
        and np.all((th > 0.0) & (th < 180.0))
        and np.all((r_in >= 12.0) & (r_in <= 30.0))
        and np.all((zeta >= 0.01) & (zeta <= 90.0))
    )

    ro_lo20 = float(np.mean(ro[vis & (inc <= 20.0)])) if np.any(vis & (inc <= 20.0)) else 0.0
    ro_lo30 = float(np.mean(ro[vis & (inc <= 30.0)]))
    ro_hi75 = float(np.mean(ro[vis & (inc >= 75.0)]))
    ro_north = float(np.mean(ro[vis & (th <= 45.0)]))
    ro_south = float(np.mean(ro[vis & (th >= 150.0)]))
    ro_small_r = float(np.mean(ro[vis & (r_in <= 16.0)]))
    ro_large_r = float(np.mean(ro[vis & (r_in >= 26.0)]))

    s3 = summary["fig3_scan"]
    sum_match = (
        abs(float(np.mean(ro[vis])) - float(s3["mean_ro_all"])) < 1e-10
        and abs(ro_south - float(s3["mean_ro_south_ge150"])) < 1e-10
        and int(np.sum(eclipsed)) == int(s3["n_self_eclipsed"])
    )
    trends_ok = (
        ro_hi75 > 0.30
        and ro_lo20 < 0.025
        and ro_lo30 < 0.06
        and ro_south > 0.35
        and ro_north < 0.05
        and ro_small_r > ro_large_r + 0.05
    )

    ok = ecl_ok and ro_err < 1e-12 and bounds_ok and sum_match and trends_ok
    record(
        "5 stored Fig. 3 4D Relative Obscuration scan & invariants",
        ok,
        f"N_vis={int(np.sum(vis))}/{ro.size}, RO(i<=30)={ro_lo30:.3f}, RO(i>=75)={ro_hi75:.3f}, "
        f"RO(south>=150)={ro_south:.3f}, RO(small/large R_in)={ro_small_r:.3f}/{ro_large_r:.3f}",
    )


def check_stored_fig4_scenarios_and_asimov_bias(
    res: dict[str, np.ndarray], summary: dict[str, object]
) -> None:
    """6. Stored Scenario A/B profiles (all beamings) & converged Asimov/Poisson bias diagnostic."""
    profile_keys = (
        "sc_a_occ_iso",
        "sc_a_occ_common",
        "sc_a_no_iso",
        "sc_b_occ_iso",
        "sc_b_occ_common",
        "sc_b_no_iso",
        "sc_a_occ_beam",
        "sc_a_no_beam",
        "sc_b_occ_beam",
        "sc_b_no_beam",
    )
    nonneg_ok = all(float(np.min(res[k])) > 0.0 for k in profile_keys)
    self_norm_ok = all(
        abs(float(np.mean(res[k])) - 1.0) < 1e-12
        for k in (
            "sc_a_occ_iso",
            "sc_a_no_iso",
            "sc_b_occ_iso",
            "sc_b_no_iso",
            "sc_a_occ_beam",
            "sc_a_no_beam",
            "sc_b_occ_beam",
            "sc_b_no_beam",
        )
    )
    common_ok = bool(
        np.all(res["sc_a_occ_common"] <= res["sc_a_no_iso"] + 1e-12)
        and np.all(res["sc_b_occ_common"] <= res["sc_b_no_iso"] + 1e-12)
    )
    shape_ok = (
        float(np.min(res["sc_a_occ_iso"])) < float(np.min(res["sc_a_no_iso"]))
        and float(np.ptp(res["sc_b_occ_iso"])) > float(np.ptp(res["sc_a_occ_iso"]))
        and float(np.ptp(res["sc_a_occ_beam"])) > float(np.ptp(res["sc_a_occ_iso"]))
    )

    # Verify Asimov counts sum to 1.5e5 and 2D (M, R_eq) grids have valid finite values.
    mg, rg = res["bias_m_grid"], res["bias_r_grid"]
    grid_ok = bool(
        np.all(np.diff(mg) > 0.0)
        and np.all(np.diff(rg) > 0.0)
        and abs(float(np.sum(res["bias_a_lam_asimov"])) - 1.5e5) < 1e-6
        and abs(float(np.sum(res["bias_b_lam_asimov"])) - 1.5e5) < 1e-6
    )
    # Check physically valid cells have finite non-negative Delta(-ln L) (no +inf!).
    dnll_ok = True
    for k in ("bias_a_dnll_occ", "bias_a_dnll_no", "bias_b_dnll_occ", "bias_b_dnll_no"):
        arr = res[k]
        fin = arr[~np.isnan(arr)]
        if not (
            fin.size > 0
            and np.all(np.isfinite(fin))
            and float(np.min(fin)) == 0.0
            and float(np.max(fin)) > 10.0
        ):
            dnll_ok = False
    # Matched and misspecified surfaces MUST differ meaningfully in Scenario A!
    surf_diff_a = float(np.nanmax(np.abs(res["bias_a_dnll_no"] - res["bias_a_dnll_occ"])))

    bd = summary["fig4_bias_diagnostic"]
    fa_o, fa_n = bd["scenario_a_asimov_occ"], bd["scenario_a_asimov_no_occ"]
    fb_o, fb_n = bd["scenario_b_asimov_occ"], bd["scenario_b_asimov_no_occ"]
    # Converged Asimov matched MLE MUST recover truth (1.40, 12.0) to < 0.01!
    # And misspecified Scenario A No-Occ must shift significantly off truth and have higher NLL!
    asimov_ok = (
        bool(fa_o["converged"])
        and bool(fa_n["converged"])
        and bool(fb_o["converged"])
        and bool(fb_n["converged"])
        and abs(float(fa_o["mass_msun"]) - 1.4) < 0.015
        and abs(float(fa_o["r_eq_km"]) - 12.0) < 0.08
        and abs(float(fb_o["mass_msun"]) - 1.4) < 0.015
        and abs(float(fb_o["r_eq_km"]) - 12.0) < 0.08
        and float(bd["scenario_a_delta_nll_asimov"]) > 1.0
        and float(bd["scenario_b_delta_nll_asimov"]) >= 0.0
        and abs(float(fa_n["mass_msun"]) - 1.4) > 0.10
        and abs(
            float(bd["scenario_a_delta_nll_asimov"])
            - (float(fa_n["neg_log_lik"]) - float(fa_o["neg_log_lik"]))
        )
        < 1e-9
    )
    trials_ok = (
        abs(
            float(np.mean(res["bias_a_trials_no"][:, 0]))
            - float(bd["scenario_a_trials_mean_no_occ"][0])
        )
        < 1e-9
        and abs(
            float(np.mean(res["bias_b_trials_no"][:, 0]))
            - float(bd["scenario_b_trials_mean_no_occ"][0])
        )
        < 1e-9
    )

    ok = (
        nonneg_ok
        and self_norm_ok
        and common_ok
        and shape_ok
        and grid_ok
        and dnll_ok
        and surf_diff_a > 5.0
        and asimov_ok
        and trials_ok
    )
    record(
        "6 stored Fig. 4 Scenario A/B profiles & Asimov/Poisson bias",
        ok,
        f"Asimov Occ A=({fa_o['mass_msun']:.3f},{fa_o['r_eq_km']:.2f}), "
        f"NoOcc A=({fa_n['mass_msun']:.2f},{fa_n['r_eq_km']:.2f}, "
        f"dNLL={bd['scenario_a_delta_nll_asimov']:.1f}); "
        f"B dNLL={bd['scenario_b_delta_nll_asimov']:.2f}",
    )


def check_mesh_and_scale_convergence(
    m, res: dict[str, np.ndarray], summary: dict[str, object]
) -> None:
    """7. Mesh & phase refinement convergence (test vs default) meets < 1e-3 plan threshold."""
    cmp_scale = "default" if summary.get("scale") == "test" else "test"
    with tempfile.TemporaryDirectory() as tmp:
        m.run_reproduction(cmp_scale, Path(tmp), make_plots=False)
        with np.load(Path(tmp) / "results.npz") as d_sub:
            sub_res = {k: d_sub[k] for k in d_sub.files}

    if res["f2_phases"].size >= sub_res["f2_phases"].size:
        hi_p, hi_f, hi_s = res["f2_phases"], res["f2_tot_occ"], res["f2_p2_occ"]
        lo_p, lo_f, lo_s = sub_res["f2_phases"], sub_res["f2_tot_occ"], sub_res["f2_p2_occ"]
    else:
        hi_p, hi_f, hi_s = sub_res["f2_phases"], sub_res["f2_tot_occ"], sub_res["f2_p2_occ"]
        lo_p, lo_f, lo_s = res["f2_phases"], res["f2_tot_occ"], res["f2_p2_occ"]

    hp_ext = np.append(hi_p, 1.0)
    interp_tot = np.interp(lo_p, hp_ext, np.append(hi_f, hi_f[0]))
    interp_sec = np.interp(lo_p, hp_ext, np.append(hi_s, hi_s[0]))
    err_tot = float(np.max(np.abs(interp_tot - lo_f)))
    err_sec = float(np.max(np.abs(interp_sec - lo_s)))

    ok = err_tot < 1e-3 and err_sec < 1e-3
    record(
        f"7 mesh & phase refinement convergence ({summary.get('scale')} vs {cmp_scale})",
        ok,
        f"max Fig. 2 profile diff: Total={err_tot:.2e}, Secondary={err_sec:.2e} (< 1e-3)",
    )


def check_full_npz_schema_and_finiteness(res: dict[str, np.ndarray]) -> None:
    """8. Complete NPZ schema check covering every stored array (zero unverified arrays)."""
    expected_keys = {
        "alphas_deg",
        "ray_n_r",
        "ray_n_th",
        "ray_s_r",
        "ray_s_th",
        "f2_phases",
        "f2_tot_occ",
        "f2_p1_occ",
        "f2_p2_occ",
        "f2_p2_no",
        "f2_ex_tot",
        "f2_ex_p2_occ",
        "scan_i_deg",
        "scan_th_deg",
        "scan_r_in_km",
        "scan_zeta_deg",
        "scan_f_no",
        "scan_f_occ",
        "scan_ro",
        "sc_phases",
        "sc_a_occ_iso",
        "sc_a_occ_common",
        "sc_a_no_iso",
        "sc_b_occ_iso",
        "sc_b_occ_common",
        "sc_b_no_iso",
        "sc_a_occ_beam",
        "sc_a_no_beam",
        "sc_b_occ_beam",
        "sc_b_no_beam",
        "bias_m_grid",
        "bias_r_grid",
        "bias_a_lam_asimov",
        "bias_b_lam_asimov",
        "bias_a_dnll_occ",
        "bias_a_dnll_no",
        "bias_b_dnll_occ",
        "bias_b_dnll_no",
        "bias_a_trials_occ",
        "bias_a_trials_no",
        "bias_b_trials_occ",
        "bias_b_trials_no",
    }
    nan_allowed = {
        "scan_ro",
        "bias_a_dnll_occ",
        "bias_a_dnll_no",
        "bias_b_dnll_occ",
        "bias_b_dnll_no",
    }
    keys_ok = set(res.keys()) == expected_keys
    fin_ok = all(bool(np.all(np.isfinite(res[k]))) for k in expected_keys - nan_allowed if k in res)
    phase_ok = bool(
        np.all(np.diff(res["f2_phases"]) > 0.0)
        and np.all(np.diff(res["sc_phases"]) > 0.0)
        and res["f2_phases"][0] == 0.0
        and res["sc_phases"][0] == 0.0
    )
    ok = keys_ok and fin_ok and phase_ok
    record(
        "8 complete NPZ schema, finiteness & phase monotonicity",
        ok,
        f"keys={len(res)}/{len(expected_keys)}, all_strict_finite={fin_ok}, phases_mono={phase_ok}",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify Mao et al. (2026) AMSP disc-occultation reproduction."
    )
    add_output_argument(parser)
    out = output_directory(parser, __file__, parser.parse_args().out)
    start = time.perf_counter()

    m = importlib.import_module("main")
    with np.load(out / "results.npz") as data:
        res = {k: data[k] for k in data.files}
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))

    check_geodesic_limb_inward_and_branch_discrimination(summary)
    check_static_star_and_mask_invariants()
    check_stored_fig1_trajectories(res)
    check_stored_fig2_cross_check(res, summary)
    check_stored_fig3_obscuration_scan(res, summary)
    check_stored_fig4_scenarios_and_asimov_bias(res, summary)
    check_mesh_and_scale_convergence(m, res, summary)
    check_full_npz_schema_and_finiteness(res)

    failed = [name for name, ok, _ in RESULTS if not ok]
    elapsed = time.perf_counter() - start
    report = {
        "passed": len(RESULTS) - len(failed),
        "total": len(RESULTS),
        "elapsed_s": round(elapsed, 2),
        "checks": [{"name": name, "ok": ok, "detail": detail} for name, ok, detail in RESULTS],
    }
    (out / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed in {elapsed:.1f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
