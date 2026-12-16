"""Independent quantitative verification for Giommi et al. (2020) reproduction.

Runs 10 checks spanning sample/area closure, spherical coordinate & RA-wrap invariants,
exact DP probability normalization, Path A 3HSP/3FHL/4LAC cross-matching, Path B
multiplicity profile likelihoods (Fig. 4 + literal Table 5 + LBL one-sided UL),
correlated nested-scale trial calibration, redshift KS, exposure scaling, and strict
JSON/NPZ hygiene.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord

from astrolab.catalog_association import icrs_to_galactic_deg, scramble_galactic_longitude
from astrolab.error_region_association import ShiftedEllipse, points_in_ellipses
from astrolab.multiplicity_likelihood import fixed_signal_logpmf

HERE = pathlib.Path(__file__).resolve().parent


def _all_compositions(total: int, bins: int) -> list[tuple[int, ...]]:
    if bins == 1:
        return [(total,)]
    out: list[tuple[int, ...]] = []
    for k in range(total + 1):
        for rest in _all_compositions(total - k, bins - 1):
            out.append((k, *rest))
    return out


def _no_nonfinite_json(val: str) -> None:
    raise ValueError(f"Non-standard JSON constant encountered: {val}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Giommi et al. (2020) reproduction outputs")
    parser.add_argument("--out", type=pathlib.Path, default=HERE / "outputs")
    args = parser.parse_args()
    out_dir = args.out.resolve()

    t0 = time.perf_counter()
    raw_json = (out_dir / "summary.json").read_text(encoding="utf-8")
    strict_ok = True
    try:
        summary = json.loads(raw_json, parse_constant=_no_nonfinite_json)
    except ValueError:
        strict_ok = False
        summary = json.loads(raw_json)
    data = np.load(out_dir / "results.npz")

    checks: list[dict[str, object]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}: {detail}")

    # 1. Track sample counts, 15/4/5 exclusion split, 190619A/190819A audits, & Table 6 areas
    sa = summary["sample_audit"]
    bg = summary["areas_and_backgrounds"]
    ok1 = (
        sa["n_tracks_included"] == 70
        and sa["n_tracks_excluded"] == 24
        and sa["n_excluded_low_b"] == 15
        and sa["n_excluded_large_area"] == 4
        and sa["n_excluded_other"] == 5
        and abs(sa["excl_190619a_area_deg2"] - 21.7124) < 0.01
        and sa["n_hes_fixed_radius"] == 5
        and sa["worst_gal_lat_typo_track"] == "IceCube-190819A"
        and abs(sa["worst_gal_lat_diff_deg"] - 29.94) < 0.1
        and abs(bg["1.0"]["area_coord_deg2"] - 297.518328) < 1e-3
        and abs(bg["1.0"]["area_tang_deg2"] - 277.635683) < 1e-3
        and abs(bg["1.0"]["expected_coord_103_2573"] - 11.9) < 0.05
        and abs(bg["1.1"]["expected_coord_103_2573"] - 14.4) < 0.05
        and abs(bg["1.3"]["expected_coord_103_2573"] - 20.1) < 0.05
        and abs(bg["1.5"]["expected_coord_103_2573"] - 26.8) < 0.05
    )
    record(
        "1 sample counts, 15/4/5 exclusions & Table 6 areas",
        ok1,
        f"70 incl / 24 excl (15 low-b, 4 area>9pi, 5 other; "
        f"190619A={sa['excl_190619a_area_deg2']:.2f}), "
        f"coord={bg['1.0']['area_coord_deg2']:.2f} / tang={bg['1.0']['area_tang_deg2']:.2f} deg^2, "
        f"exp=[{bg['1.0']['expected_coord_103_2573']:.2f}, "
        f"{bg['1.1']['expected_coord_103_2573']:.2f}, "
        f"{bg['1.3']['expected_coord_103_2573']:.2f}, "
        f"{bg['1.5']['expected_coord_103_2573']:.2f}]",
    )

    # 2. Spherical ICRS->Galactic accuracy vs Astropy & RA 0/360 wraparound containment
    ra_t, dec_t = data["ra_70"], data["dec_70"]
    l_ours, b_ours = icrs_to_galactic_deg(ra_t, dec_t)
    sc_ref = SkyCoord(ra_t * u.deg, dec_t * u.deg, frame="icrs").galactic
    max_gal_err = max(
        float(np.max(np.abs(((l_ours - sc_ref.l.deg + 180.0) % 360.0) - 180.0))),
        float(np.max(np.abs(b_ours - sc_ref.b.deg))),
    )
    ra_s, dec_s = scramble_galactic_longitude(ra_t, dec_t, n_trials=5, rng=np.random.default_rng(1))
    _, b_s = icrs_to_galactic_deg(ra_s, dec_s)
    max_b_drift = float(np.max(np.abs(b_s - b_ours[None, :])))
    seam_ell = ShiftedEllipse.from_asymmetric_bounds(359.7, 5.0, 0.8, 0.4, 0.5, 0.5)
    seam_in = bool(points_in_ellipses([0.2], [5.0], [seam_ell])[0, 0])
    ok2 = max_gal_err < 1e-11 and max_b_drift < 1e-11 and seam_in
    record(
        "2 ICRS-Galactic vs Astropy & RA-seam invariants",
        ok2,
        f"max_astropy_err={max_gal_err:.2e} deg, "
        f"max_b_drift={max_b_drift:.2e} deg, seam_in={seam_in}",
    )

    # 3. Exact DP Poisson-multinomial probability normalization on heterogeneous M=5 test
    mu5 = np.array([0.15, 0.30, 0.45, 0.65, 0.90])
    comps = _all_compositions(5, 5)
    norm_errs = [
        abs(sum(math.exp(fixed_signal_logpmf(h, mu5, n)) for h in comps) - 1.0)
        for n in (0, 1, 2, 3)
    ]
    max_norm_err = max(norm_errs)
    ok3 = max_norm_err < 1e-13
    record(
        "3 exact DP Poisson-multinomial normalization",
        ok3,
        f"max |sum P_N(theta) - 1| across N=0..3 (M=5) = {max_norm_err:.2e}",
    )

    # 4. Path A catalog cross-match, Table 4 closure, geometric expectation & synchronized min-p
    pa = summary["path_a_catalog_crossmatch"]
    cl = pa["3hsp_closure"]
    pt_hsp = pa["post_trial_by_catalog"]["3hsp"]
    n_scr = summary["config"]["n_scr"]
    se_3hsp = pa["3hsp_all"]["null_std"] / math.sqrt(n_scr)
    geom_diff_se = abs(
        pa["3hsp_all"]["expected_mean"] - pa["3hsp_all"]["expected_geometric"]
    ) / max(se_3hsp, 1e-9)
    ok4 = (
        pa["3hsp_all"]["observed_pairs"] == 29
        and pa["3hsp_gamma"]["observed_pairs"] == 12
        and cl["matched_nogamma"] == 17
        and cl["table4_overlap"] == 17
        and pa["4lac_all"]["observed_pairs"] == 26
        and pa["3fhl_all"]["observed_pairs"] == 13
        and abs(pa["3hsp_all"]["expected_geometric"] - 17.26) < 0.10
        and geom_diff_se < 3.5
        and pt_hsp["empirical_post_trial_p_plus1"] >= pt_hsp["min_p_observed_plus1"] - 1e-12
        and pt_hsp["empirical_post_trial_p_plus1"] <= pt_hsp["bonferroni_p_plus1"] + 0.01
    )
    record(
        "4 Path A cross-match, geometric exp & sync min-p",
        ok4,
        f"3HSP=29 (12+17, T4={cl['table4_overlap']}/17, exp={pa['3hsp_all']['expected_mean']:.2f} "
        f"vs geom={pa['3hsp_all']['expected_geometric']:.2f}, {geom_diff_se:.1f}SE, "
        f"sync_p={pt_hsp['empirical_post_trial_p_plus1']:.4g}), 4LAC=26, 3FHL=13",
    )

    # 5. Path B Table 5 literal counts (47 IBL/HBL, 24 LBL, 1 M87; ring counts)
    t5 = summary["path_b_multiplicity_likelihood"]["table5_literal_profiles"]
    h_counts = [t5["ibl_hbl"][k]["total_sources"] for k in ("1.0", "1.1", "1.3", "1.5")]
    l_counts = [t5["lbl"][k]["total_sources"] for k in ("1.0", "1.1", "1.3", "1.5")]
    ok5 = (
        sa["n_vou_total"] == 72
        and sa["n_vou_ibl_hbl"] == 47
        and sa["n_vou_lbl"] == 24
        and sa["n_vou_m87"] == 1
        and h_counts == [19, 23, 33, 47]
        and l_counts == [9, 15, 17, 24]
    )
    record(
        "5 Path B Table 5 ring counts & class totals",
        ok5,
        f"72 total (47 IBL/HBL, 24 LBL, 1 M87); IBL/HBL={h_counts}, LBL={l_counts}",
    )

    # 6. Exact profile likelihood benchmarks (Fig. 4 HBL, Table 5 literal HBL, Fig. 5 LBL UL)
    pb = summary["path_b_multiplicity_likelihood"]
    fh = pb["fig4_ibl_hbl_1p3_coord"]
    fht = pb["fig4_ibl_hbl_1p3_tangent"]
    fl = pb["fig4_lbl_1p3_coord"]
    t5_13 = t5["ibl_hbl"]["1.3"]
    t5_15 = t5["ibl_hbl"]["1.5"]
    ok6 = (
        fh["best_n"] == 15
        and abs(fh["ts_vs_null"] - 12.874317) < 1e-4
        and abs(fht["ts_vs_null"] - 14.801050) < 1e-4
        and t5_13["best_n"] == 13
        and abs(t5_13["ts_vs_null"] - 9.105410) < 1e-4
        and t5_15["best_n"] == 16
        and abs(t5_15["ts_vs_null"] - 12.125371) < 1e-4
        and fl["best_n"] == 0
        and abs(fl["ts_vs_null"]) < 1e-12
        and abs(fl["ul_90_one_sided"] - 3.395251) < 1e-3
        and abs(fl["ul_90_two_sided"] - 4.621407) < 1e-3
    )
    record(
        "6 exact DP profile likelihood & LBL upper limit",
        ok6,
        f"Fig4 HBL N={fh['best_n']} TS={fh['ts_vs_null']:.2f} (paper 12.51), "
        f"tang TS={fht['ts_vs_null']:.2f}, "
        f"T5_1.3 N={t5_13['best_n']} TS={t5_13['ts_vs_null']:.2f}, "
        f"T5_1.5 N={t5_15['best_n']}, "
        f"LBL UL90(1s)={fl['ul_90_one_sided']:.2f} (paper 3.48) vs 2s={fl['ul_90_two_sided']:.2f}",
    )

    # 7. Exact analytical vs MC multiplicity moments at s = 1.3 (Fig. 4)
    m0 = pb["moments_1p3_h0"]
    m1 = pb["moments_1p3_h1_15"]
    err_m0 = float(np.max(np.abs(np.array(m0["mean_exact"]) - np.array(m0["mean_mc"]))))
    err_m1 = float(np.max(np.abs(np.array(m1["mean_exact"]) - np.array(m1["mean_mc"]))))
    ok7 = (
        abs(m0["mean_exact"][1] - 11.9035) < 0.01
        and abs(sum(m0["mean_exact"]) - 70.0) < 1e-12
        and err_m0 < 0.25
        and err_m1 < 0.25
        and pb["pull_fig4_hbl"][1] > 2.0
        and abs(pb["pull_fig4_lbl"][1]) < 1.0
    )
    record(
        "7 multiplicity moments & Fig. 4 pulls",
        ok7,
        f"E_H0[n1]={m0['mean_exact'][1]:.2f} (paper 11.8), "
        f"max|exact-MC|={max(err_m0, err_m1):.3f}, "
        f"n1_pull HBL={pb['pull_fig4_hbl'][1]:+.2f}s / LBL={pb['pull_fig4_lbl'][1]:+.2f}s",
    )

    # 8. Correlated nested-scale trial calibration (recomputed directly from NPZ max_ts_null)
    tc = summary["nested_scan_trial_calibration"]
    max_ts_arr = data["max_ts_null"]
    recomp_exc = int(np.count_nonzero(max_ts_arr >= fh["ts_vs_null"] - 1e-12))
    recomp_p_plus1 = (recomp_exc + 1) / (max_ts_arr.size + 1)
    tf6 = tc["threshold_trial_factors"]["ts_6"]["trial_factor"]
    ci95 = tc["post_trial_p_ci95"]
    ok8 = (
        recomp_exc == tc["post_trial_exceedances"]
        and abs(recomp_p_plus1 - tc["post_trial_p_plus1"]) < 1e-12
        and ci95[0] <= tc["post_trial_p"] <= ci95[1]
        and 1.2 <= tf6 <= 3.8
        and 0.0 < tc["post_trial_p_plus1"] < 0.01
    )
    record(
        "8 nested-scale correlated trial calibration",
        ok8,
        f"exc={recomp_exc}/{max_ts_arr.size}, f_eff(TS=6)={tf6:.2f} (paper 1.64), "
        f"p_post(+1)={tc['post_trial_p_plus1']:.4g}, "
        f"CI95=[{ci95[0]:.2e}, {ci95[1]:.2e}]",
    )

    # 9. Redshift distribution (Fig. 6) & exposure significance scaling (Sec. 5)
    zi = summary["redshift_comparison"]
    ex = summary["exposure_scaling"]
    ok9 = (
        zi["n_with_z"] == 39
        and zi["n_missing_z"] == 8
        and abs(zi["median_z_all"] - 0.32) < 0.01
        and zi["ks_p_all"] > 0.2
        and ex["median_sigma"][-1] > ex["median_sigma"][0]
        and 0.30 <= ex["fit_exponent"] <= 0.75
        and 1.4 <= ex["exposure_for_5sigma"] <= 3.0
    )
    record(
        "9 redshift KS & Sec. 5 exposure scaling",
        ok9,
        f"z: 39/47 med={zi['median_z_all']:.2f} (paper 0.32), KS p={zi['ks_p_all']:.2f}; "
        f"exposure alpha={ex['fit_exponent']:.2f} (paper 0.55), "
        f"T_5sig={ex['exposure_for_5sigma']:.2f}x",
    )

    # 10. Strict JSON, NPZ finiteness (allow +inf ONLY on infeasible N > M - n_0 tails), < 2 MiB
    feasible_limits = {
        "dts_fig4_hbl": 70 - 43,
        "dts_fig4_hbl_tang": 70 - 43,
        "dts_t5_hbl_1p3": 70 - 45,
        "dts_fig4_lbl": 70 - 56,
    }
    bad_arrays = []
    for k in data.files:
        arr = data[k]
        if np.any(np.isnan(arr)):
            bad_arrays.append(f"{k}:NaN")
        elif k in feasible_limits:
            n_lim = feasible_limits[k]
            if not np.all(np.isfinite(arr[: n_lim + 1])):
                bad_arrays.append(f"{k}:nonfinite_feasible")
            if not np.all(np.isposinf(arr[n_lim + 1 :])):
                bad_arrays.append(f"{k}:bad_infeasible_tail")
        elif not np.all(np.isfinite(arr)):
            bad_arrays.append(f"{k}:Inf")
    max_mib = max(p.stat().st_size for p in out_dir.iterdir() if p.is_file()) / (1024.0 * 1024.0)
    ok10 = strict_ok and not bad_arrays and max_mib < 2.0
    record(
        "10 strict JSON, NPZ finiteness & output sizes",
        ok10,
        f"strict_json={strict_ok}, bad_arrays={bad_arrays}, max_file={max_mib:.3f} MiB",
    )

    elapsed = time.perf_counter() - t0
    passed = sum(1 for c in checks if c["ok"])
    report = {
        "passed": passed,
        "total": len(checks),
        "elapsed_s": round(elapsed, 2),
        "checks": checks,
    }
    (out_dir / "verification.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"\nVerification: {passed}/{len(checks)} passed in {elapsed:.1f} s")
    if passed != len(checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
