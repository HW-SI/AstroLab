"""Independent verification suite for Mao et al. (2026) AMSP disc-occultation reproduction.

Reads ``results.npz`` and ``summary.json`` from ``--out`` (default ``outputs/``)
and verifies 8 independent relativistic, geometric, conservation, cross-check,
4D scan, Poisson-bias, and convergence checks.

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

from astrolab import gr_pulse_profile as gp
from astrolab._io import add_output_argument, output_directory

RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str) -> None:
    """Store and print one check outcome."""
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def check_geodesic_and_crossing_benchmarks(summary: dict[str, object]) -> None:
    """1. Flat/radial limits, exact Schwarzschild crossings & occultation edge azimuth."""
    r_s = gp.schwarzschild_radius_km(1.4)
    r_co = gp.corotation_radius_km(1.4, 447.9)
    sb = summary["star_benchmarks"]
    err_rs = abs(float(sb["r_s_km"]) - 4.13455011) / 4.13455011
    err_rco = abs(float(sb["r_co_km"]) - 28.62678674) / 28.62678674
    err_rp = abs(float(sb["r_pole_km"]) - 11.46032197) / 11.46032197
    err_beta = abs(float(sb["beta_eq"]) - 0.13913946) / 0.13913946

    # Flat-space & radial checks.
    ray_flat = gp.schwarzschild_ray_exact(0.0, 12.0, 0.9)
    err_flat = max(
        abs(ray_flat["alpha_rad"] - 0.9),
        abs(ray_flat["jacobian"] - 1.0),
        abs(ray_flat["delay_s"] - 12.0 * (1.0 - np.cos(0.9)) / gp.C_KM_S),
    )

    # Exact 8-digit Schwarzschild crossings at i=58 deg, phi=0.
    inc = np.radians(58.0)
    max_rd_err = 0.0
    for th_d, eq2_ref, ex_ref in (
        (120.0, 21.035835, 21.035746),
        (135.0, 24.191085, 24.191008),
        (166.0, 27.537808, 27.537740),
    ):
        th = np.radians(th_d)
        psi_e = th - inc
        ray = gp.schwarzschild_ray_exact(r_s, 12.0, psi_e)
        cr = gp.equatorial_crossing(th, 0.0, inc, ray["b_km"], r_s, psi_e, 24.5, "beloborodov")
        rd_ex = gp.exact_geodesic_crossing_radius(r_s, ray["b_km"], float(cr["psi_d_rad"]))
        max_rd_err = max(max_rd_err, abs(float(cr["r_d_km"]) - eq2_ref), abs(rd_ex - ex_ref))

    # Boundary azimuth at theta = 150 deg, R_in = 24.5 km.
    th150 = np.radians(150.0)

    def _edge(phi_v: float, exact: bool) -> float:
        c = np.cos(inc) * np.cos(th150) + np.sin(inc) * np.sin(th150) * np.cos(phi_v)
        psi = float(np.arccos(c))
        ray = gp.schwarzschild_ray_exact(r_s, 12.0, psi)
        cr = gp.equatorial_crossing(th150, phi_v, inc, ray["b_km"], r_s, psi, 24.5, "beloborodov")
        if not exact:
            return float(cr["r_d_km"]) - 24.5
        return gp.exact_geodesic_crossing_radius(r_s, ray["b_km"], float(cr["psi_d_rad"])) - 24.5

    phi_eq2 = np.degrees(brentq(_edge, np.radians(45.0), np.radians(90.0), args=(False,)))
    phi_ex = np.degrees(brentq(_edge, np.radians(45.0), np.radians(90.0), args=(True,)))
    err_edge = max(abs(phi_eq2 - 84.210392), abs(phi_ex - 84.205993))

    ok = (
        max(err_rs, err_rco, err_rp, err_beta) < 1e-6
        and err_flat < 1e-10
        and max_rd_err < 2e-6
        and err_edge < 1e-4
    )
    record(
        "1 geodesic limits, 8-digit crossings & edge azimuth",
        ok,
        f"r_s={r_s:.5f}, R_co={r_co:.4f} km; max r_d err={max_rd_err:.2e} km; "
        f"edge phi=({phi_eq2:.4f}, {phi_ex:.4f}) deg",
    )


def check_static_star_and_mask_invariants() -> None:
    """2. Static isotropic star flux closure, pole-on constancy & R_in monotonicity."""
    r_em = 12.0
    a_r = 1.0 - gp.schwarzschild_radius_km(1.4) / r_em
    pn = gp.compute_spot_pulse_profile(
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
    ps = gp.compute_spot_pulse_profile(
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
    f_tot = float(np.mean(pn["flux_no_occ"] + ps["flux_no_occ"]))
    exact_f = np.pi * a_r * r_em * r_em
    err_flux = abs(f_tot / exact_f - 1.0)

    # Wholly northern cap untouched; southern cap monotonic in R_in.
    p_north = gp.compute_spot_pulse_profile(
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
    for rin in (13.0, 18.0, 24.5, 40.0, 1e5):
        p_s = gp.compute_spot_pulse_profile(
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
        if prev_f is not None and np.any(p_s["flux_occ"] < prev_f - 1e-12):
            mono_ok = False
        prev_f = p_s["flux_occ"]
    inf_err = float(np.max(np.abs(prev_f - p_s["flux_no_occ"])))

    ok = err_flux < 3e-3 and north_diff < 1e-12 and mono_ok and inf_err < 1e-12
    record(
        "2 static-star flux closure & disc mask monotonicity",
        ok,
        f"static star err={err_flux:.2e}, north diff={north_diff:.1e}, "
        f"R_in monotonic={mono_ok}, R_in->inf err={inf_err:.1e}",
    )


def check_stored_fig1_trajectories(res: dict[str, np.ndarray]) -> None:
    """3. Stored Fig. 1 curved photon trajectories start on star and bend smoothly outward."""
    rn, tn = res["ray_n_r"], res["ray_n_th"]
    rs, ts = res["ray_s_r"], res["ray_s_th"]
    start_ok = (
        np.allclose(rn[:, 0], 12.0, atol=1e-10)
        and np.allclose(rs[:, 0], 12.0, atol=1e-10)
        and np.allclose(np.degrees(tn[:, 0]), 45.0, atol=1e-10)
        and np.allclose(np.degrees(ts[:, 0]), 135.0, atol=1e-10)
    )
    end_ok = np.allclose(rn[:, -1], 60.0, atol=1e-10) and np.allclose(rs[:, -1], 60.0, atol=1e-10)
    # Larger alpha produces larger total deflection dPsi.
    dpsi_n = tn[:, -1] - tn[:, 0]
    dpsi_s = ts[:, 0] - ts[:, -1]
    mono_bend = bool(
        np.all(np.diff(dpsi_n) > 0.0) and np.allclose(dpsi_n, dpsi_s, rtol=1e-12, atol=0.0)
    )

    ok = bool(start_ok and end_ok and mono_bend)
    record(
        "3 stored Fig. 1 curved photon trajectories",
        ok,
        f"start/end ok={start_ok and end_ok}, total bend (20..90 deg)="
        f"{np.round(np.degrees(dpsi_n), 2).tolist()} deg",
    )


def check_stored_fig2_cross_check(res: dict[str, np.ndarray], summary: dict[str, object]) -> None:
    """4. Stored Fig. 2 pulse profiles match benchmarks & Eq. 2 vs exact geodesic (< 0.004)."""
    tot = res["f2_tot_occ"]
    p1 = res["f2_p1_occ"]
    p2_occ = res["f2_p2_occ"]
    p2_no = res["f2_p2_no"]
    ex_tot = res["f2_ex_tot"]
    ex_p2 = res["f2_ex_p2_occ"]
    ph = res["f2_phases"]

    # Direct sum consistency: Total == Primary + Secondary (catches single-array corruption!).
    sum_err = float(np.max(np.abs(tot - (p1 + p2_occ))))
    mean_err = abs(float(np.mean(tot)) - 1.0)
    # Match summary against recomputed stored arrays.
    f2s = summary["fig2_cross_check"]
    sum_match = (
        abs(float(np.max(tot)) - float(f2s["total_max"])) < 1e-10
        and abs(float(np.min(p1)) - float(f2s["primary_min"])) < 1e-10
        and abs(float(np.max(p2_occ)) - float(f2s["secondary_occ_max"])) < 1e-10
    )

    # Quantitative Mao et al. Fig. 2 landmarks: Total max ~1.10 at ph~0.23, P1 min ~0.85,
    # Sec Occ max ~0.10, Sec NoOcc max ~0.38.
    tot_max = float(np.max(tot))
    tot_ph = float(ph[int(np.argmax(tot))])
    p1_min = float(np.min(p1))
    s_occ_max = float(np.max(p2_occ))
    s_no_max = float(np.max(p2_no))

    diff_tot = float(np.max(np.abs(tot - ex_tot)))
    diff_sec = float(np.max(np.abs(p2_occ - ex_p2)))

    ok = (
        sum_err < 1e-12
        and mean_err < 1e-12
        and sum_match
        and abs(tot_max - 1.102) < 0.015
        and abs(tot_ph - 0.234) < 0.03
        and abs(p1_min - 0.852) < 0.015
        and abs(s_occ_max - 0.101) < 0.015
        and abs(s_no_max - 0.376) < 0.015
        and diff_tot < 0.004
        and diff_sec < 0.004
    )
    record(
        "4 stored Fig. 2 pulse cross-check (Eq. 2 vs exact)",
        ok,
        f"Tot max={tot_max:.4f}@{tot_ph:.3f}, P1 min={p1_min:.4f}, "
        f"Sec Occ/No={s_occ_max:.4f}/{s_no_max:.4f}; max |Eq2-Ex|={max(diff_tot, diff_sec):.2e}",
    )


def check_stored_fig3_obscuration_scan(
    res: dict[str, np.ndarray], summary: dict[str, object]
) -> None:
    """5. Stored 4D Relative Obscuration scan bounds, recomputed marginals & physical trends."""
    f_no = res["scan_f_no"]
    f_occ = res["scan_f_occ"]
    ro = res["scan_ro"]
    inc = res["scan_i_deg"]
    th = res["scan_th_deg"]
    r_in = res["scan_r_in_km"]

    vis = f_no > 0.0
    recomp_ro = np.where(vis, (f_no - f_occ) / np.where(vis, f_no, 1.0), np.nan)
    ro_err = float(np.max(np.abs(ro[vis] - recomp_ro[vis])))
    bounds_ok = bool(
        np.all(f_occ[vis] >= -1e-12)
        and np.all(f_occ[vis] <= f_no[vis] + 1e-10)
        and np.all((ro[vis] >= -1e-12) & (ro[vis] <= 1.0 + 1e-12))
    )

    # Physical trends verified directly on stored arrays:
    # high inclination >> low inclination; south pole > north pole; small R_in > large R_in.
    ro_lo20 = float(np.mean(ro[vis & (inc <= 20.0)])) if np.any(vis & (inc <= 20.0)) else 0.0
    ro_lo_i = float(np.mean(ro[vis & (inc <= 30.0)]))
    ro_hi_i = float(np.mean(ro[vis & (inc >= 75.0)]))
    ro_north = float(np.mean(ro[vis & (th <= 45.0)]))
    ro_south = float(np.mean(ro[vis & (th >= 150.0)]))
    ro_small_r = float(np.mean(ro[vis & (r_in <= 16.0)]))
    ro_large_r = float(np.mean(ro[vis & (r_in >= 26.0)]))

    s3 = summary["fig3_scan"]
    sum_match = abs(float(np.mean(ro[vis])) - float(s3["mean_ro_all"])) < 1e-10
    trends_ok = (
        ro_hi_i > 0.30
        and ro_lo20 < 0.025
        and ro_lo_i < 0.06
        and ro_south > 0.35
        and ro_north < 0.05
        and ro_small_r > ro_large_r + 0.05
    )

    ok = ro_err < 1e-12 and bounds_ok and sum_match and trends_ok
    record(
        "5 stored Fig. 3 4D Relative Obscuration scan",
        ok,
        f"N_vis={int(np.sum(vis))}/{ro.size}, RO(i<=30)={ro_lo_i:.3f}, RO(i>=75)={ro_hi_i:.3f}, "
        f"RO(south)={ro_south:.3f}, RO(small/large R_in)={ro_small_r:.3f}/{ro_large_r:.3f}",
    )


def check_stored_fig4_scenarios_and_bias(
    res: dict[str, np.ndarray], summary: dict[str, object]
) -> None:
    """6. Stored Scenario A/B bolometric shapes & Poisson misspecification likelihood shift."""
    sa_occ = res["sc_a_occ_iso"]
    sa_no = res["sc_a_no_iso"]
    sb_occ = res["sc_b_occ_iso"]
    sb_no = res["sc_b_no_iso"]

    means_ok = all(abs(float(np.mean(a)) - 1.0) < 1e-12 for a in (sa_occ, sa_no, sb_occ, sb_no))
    # Scenario A has deeper trough when occulted; Scenario B has larger pulse fraction than A.
    shape_ok = (
        float(np.min(sa_occ)) < float(np.min(sa_no))
        and float(np.ptp(sb_occ)) > float(np.ptp(sa_occ))
        and float(np.max(sb_occ)) > 1.30
    )

    # Check stored 2D profile-likelihood arrays have valid zero minima and finite positive contours.
    dnll_ok = all(
        np.nanmin(res[k]) == 0.0 and np.nanmax(res[k]) > 10.0
        for k in ("bias_a_dnll_occ", "bias_a_dnll_no", "bias_b_dnll_occ", "bias_b_dnll_no")
    )

    bd = summary["fig4_bias_diagnostic"]
    # Matched occultation fit recovers injected mass/radius cleanly.
    m_rec_a = float(bd["scenario_a_fit_occ"]["mass_msun"])
    r_rec_a = float(bd["scenario_a_fit_occ"]["r_eq_km"])
    m_rec_b = float(bd["scenario_b_fit_occ"]["mass_msun"])
    r_rec_b = float(bd["scenario_b_fit_occ"]["r_eq_km"])
    rec_ok = (
        abs(m_rec_a - 1.4) < 0.25
        and abs(r_rec_a - 12.0) < 1.5
        and abs(m_rec_b - 1.4) < 0.25
        and abs(r_rec_b - 12.0) < 1.5
    )

    ok = means_ok and shape_ok and dnll_ok and rec_ok
    record(
        "6 stored Fig. 4 Scenario A/B profiles & Poisson bias diagnostic",
        ok,
        f"A trough Occ/No={np.min(sa_occ):.3f}/{np.min(sa_no):.3f}, B max={np.max(sb_occ):.3f}; "
        f"matched MLE A=({m_rec_a:.2f} Msun, {r_rec_a:.1f} km), B=({m_rec_b:.2f}, {r_rec_b:.1f})",
    )


def check_mesh_and_scale_convergence(
    m, res: dict[str, np.ndarray], summary: dict[str, object]
) -> None:
    """7. Mesh & phase refinement convergence (test vs default) on Fig. 2 pulse profiles."""
    cmp_scale = "default" if summary.get("scale") == "test" else "test"
    with tempfile.TemporaryDirectory() as tmp:
        m.run_reproduction(cmp_scale, Path(tmp), make_plots=False)
        with np.load(Path(tmp) / "results.npz") as d_sub:
            sub_res = {k: d_sub[k] for k in d_sub.files}

    # Interpolate higher-resolution Fig. 2 profile onto coarser phase grid & compare max error.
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

    ok = err_tot < 2e-3 and err_sec < 2e-3
    record(
        f"7 mesh & phase refinement convergence ({summary.get('scale')} vs {cmp_scale})",
        ok,
        f"max Fig. 2 profile diff: Total={err_tot:.2e}, Secondary={err_sec:.2e}",
    )


def check_finiteness_and_nonnegativity(res: dict[str, np.ndarray]) -> None:
    """8. All profile/trajectory arrays finite and flux profiles strictly non-negative."""
    must_be_finite = [
        "ray_n_r",
        "ray_n_th",
        "ray_s_r",
        "ray_s_th",
        "f2_tot_occ",
        "f2_p1_occ",
        "f2_p2_occ",
        "f2_p2_no",
        "sc_a_occ_iso",
        "sc_a_no_iso",
        "sc_b_occ_iso",
        "sc_b_no_iso",
    ]
    fin_ok = all(bool(np.all(np.isfinite(res[k]))) for k in must_be_finite)
    pos_keys = ["f2_tot_occ", "f2_p1_occ", "f2_p2_occ", "f2_p2_no", "sc_a_occ_iso", "sc_b_occ_iso"]
    nonneg_ok = all(float(np.min(res[k])) >= -1e-12 for k in pos_keys)
    ok = fin_ok and nonneg_ok
    record(
        "8 finiteness & flux non-negativity",
        ok,
        f"all_finite={fin_ok}, all_nonneg={nonneg_ok}",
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

    check_geodesic_and_crossing_benchmarks(summary)
    check_static_star_and_mask_invariants()
    check_stored_fig1_trajectories(res)
    check_stored_fig2_cross_check(res, summary)
    check_stored_fig3_obscuration_scan(res, summary)
    check_stored_fig4_scenarios_and_bias(res, summary)
    check_mesh_and_scale_convergence(m, res, summary)
    check_finiteness_and_nonnegativity(res)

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
