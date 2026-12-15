"""Independent verification suite for Olivera-Nieto et al. (2026) (arXiv:2607.06360).

Runs 10 checks covering catalog integrity, analytic statistical limits, spherical geometry,
published benchmark reproduction, ON-region pair counts, WStat methodology sensitivity,
jet-cone & Gaia BH checks, small-sample power curve, and output finiteness.

Usage:
    python reproductions/2026_xrb_jets_extreme_acceleration/verify.py [--out outputs/]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from scipy.stats import kendalltau

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from astrolab.catalog_association import (  # noqa: E402
    angular_separation_deg,
    position_angle_deg,
    wstat_profile_ts,
)
from astrolab.censored_stats import akritas_siebert_tau  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent


def run_checks(out_dir: pathlib.Path) -> dict:
    """Execute all 10 independent verification checks and return canonical report."""
    t0 = time.perf_counter()
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    npz = np.load(out_dir / "results.npz", allow_pickle=False)
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    # 1. Catalog counts & L_5GHz = 4 pi D^2 nu F_nu formula check (catching Sec. 3 footnote typo)
    cc = summary["catalog_counts"]
    ok1 = (
        cc["total_bhxrb"] == 100
        and cc["radio_detected"] == 68
        and cc["radio_undetected"] == 32
        and cc["in_plane_nondet"] == 70
        and cc["in_plane_radio_detected"] == 49
        and cc["in_plane_radio_undetected"] == 21
        and cc["hgps_unassoc_components"] == 60
        and cc["lhaaso_unassoc_sources"] == 24
        and cc["radio_formula_max_rel_diff"] < 1e-10
    )
    add(
        "1 catalog counts & L_5GHz formula",
        ok1,
        f"BHXRB={cc['total_bhxrb']} (68/32 rad), plane={cc['in_plane_nondet']} (49/21), "
        f"1HGPS={cc['hgps_unassoc_components']}, 1LHAASO={cc['lhaaso_unassoc_sources']}, "
        f"max |L_cat/(4pi D^2 F5)-1|={cc['radio_formula_max_rel_diff']:.2e}",
    )

    # 2. Akritas-Siebert tau_K analytic limits vs scipy.stats.kendalltau
    rng = np.random.default_rng(123)
    x_u, y_u = rng.normal(size=(2, 25))
    tau_ours, _, _, n_inf = akritas_siebert_tau(x_u, y_u)
    tau_sp = float(kendalltau(x_u, y_u).statistic)
    err_sp = abs(tau_ours - tau_sp)
    tau_log, _, _, _ = akritas_siebert_tau(np.exp(x_u), np.exp(y_u))
    err_mono = abs(tau_ours - tau_log)
    tau_tie, _, _, n_tie = akritas_siebert_tau([1, 2, 3], [5, 4, 3], [0, 0, 0], [-1, -1, -1])
    ok2 = err_sp < 1e-14 and err_mono < 1e-14 and n_inf == 300 and np.isnan(tau_tie) and n_tie == 0
    add(
        "2 Akritas-Siebert analytic limits",
        ok2,
        f"vs scipy err={err_sp:.2e}, log-invariance={err_mono:.2e}, all-UL pairs={n_tie}",
    )

    # 3. Exact Poisson WStat analytic limits & Li-Ma (1983) Eq. (17) identity
    a0 = 0.15
    ts_zero_on, sig_zero_on = wstat_profile_ts(0.0, 40.0, a0)
    ts_zero_off, sig_zero_off = wstat_profile_ts(6.0, 0.0, a0)
    ts_eq, _ = wstat_profile_ts(15.0, 100.0, a0)
    err_on0 = abs(float(ts_zero_on) - 2.0 * 40.0 * np.log(1.0 + a0))
    err_off0 = abs(float(ts_zero_off) - 2.0 * 6.0 * np.log((1.0 + a0) / a0))
    n1, n2, aa = (
        np.array([13.0, 5.0, 2.0]),
        np.array([1000.0, 200.0, 80.0]),
        np.array([0.007, 0.02, 0.05]),
    )
    ts_v, _ = wstat_profile_ts(n1, n2, aa)
    lima_ts = 2.0 * (
        n1 * np.log((1.0 + aa) * n1 / (aa * (n1 + n2))) + n2 * np.log((1.0 + aa) * n2 / (n1 + n2))
    )
    err_lima = float(np.max(np.abs(ts_v - lima_ts)))
    ok3 = (
        err_on0 < 1e-13
        and err_off0 < 1e-13
        and float(ts_eq) < 1e-13
        and err_lima < 1e-12
        and float(sig_zero_on) < 0 < float(sig_zero_off)
    )
    add(
        "3 WStat exact limits & Li-Ma identity",
        ok3,
        f"n_on=0 err={err_on0:.2e}, n_off=0 err={err_off0:.2e}, "
        f"zero-excess={float(ts_eq):.2e}, Li-Ma err={err_lima:.2e}",
    )

    # 4. Spherical angular separation & position angle vs astropy.coordinates.SkyCoord
    lon1 = rng.uniform(0, 360, 40)
    lat1 = rng.uniform(-80, 80, 40)
    lon2 = rng.uniform(0, 360, 40)
    lat2 = rng.uniform(-80, 80, 40)
    c1 = SkyCoord(lon1 * u.deg, lat1 * u.deg)
    c2 = SkyCoord(lon2 * u.deg, lat2 * u.deg)
    sep_err = float(
        np.max(np.abs(angular_separation_deg(lon1, lat1, lon2, lat2) - c1.separation(c2).deg))
    )
    pa_diff = (
        position_angle_deg(lon1, lat1, lon2, lat2) - c1.position_angle(c2).deg + 180.0
    ) % 360.0 - 180.0
    pa_err = float(np.max(np.abs(pa_diff)))
    ok4 = sep_err < 1e-10 and pa_err < 1e-10
    add(
        "4 spherical geometry vs Astropy",
        ok4,
        f"max sep err={sep_err:.2e} deg, max PA err={pa_err:.2e} deg",
    )

    # 5. All 9 variables' censored Kendall tau_K & Cyg X-3 sensitivity (honest bounds)
    cb = summary["correlations_100tev"]
    ce = summary["correlations_100tev_cyg_x3_excluded"]
    cf = summary["correlations_100tev_cyg_x3_flare_ll"]
    expected_n = {
        "Mbh": 13,
        "Porb": 13,
        "incl": 13,
        "DutyCycle": 8,
        "Ldt_mean": 7,
        "Ldt_max": 7,
        "LpeakSDS_max": 6,
        "LpeakHCS_max": 7,
        "L_radio": 13,
    }
    n_ok = all(cb[k]["n"] == n_exp for k, n_exp in expected_n.items())
    ok5 = (
        n_ok
        and abs(cb["LpeakHCS_max"]["tau_mean"] - 0.81) < 0.08
        and abs(cb["L_radio"]["tau_mean"] - 0.64) < 0.08
        and abs(cb["Porb"]["tau_mean"] - 0.65) < 0.08
        and cf["Porb"]["tau_mean"] < cb["Porb"]["tau_mean"]
        and abs(cb["Mbh"]["tau_mean"] - 0.34) < 0.15
        and abs(cb["incl"]["tau_mean"] - 0.33) < 0.15
        and abs(cb["DutyCycle"]["tau_mean"]) < 0.35
        and abs(cb["Ldt_mean"]["tau_mean"] - 0.05) < 0.15
        and abs(cb["Ldt_max"]["tau_mean"] - 0.05) < 0.15
        and abs(cb["LpeakSDS_max"]["tau_mean"] + 0.10) < 0.25
        and all(cb[k]["sigma_plus1"] < 3.0 for k in expected_n)
        and abs(ce["LpeakHCS_max"]["tau_mean"] - cb["LpeakHCS_max"]["tau_mean"]) < 0.05
    )
    add(
        "5 all-9 censored tau_K & Cyg X-3 modes",
        ok5,
        f"HCS={cb['LpeakHCS_max']['tau_mean']:+.3f}(0.81), "
        f"Lrad={cb['L_radio']['tau_mean']:+.3f}(0.64), "
        f"Porb={cb['Porb']['tau_mean']:+.3f}(0.65)->excl {ce['Porb']['tau_mean']:+.3f}, "
        f"flare {cf['Porb']['tau_mean']:+.3f}(0.49); "
        f"Duty={cb['DutyCycle']['tau_mean']:+.3f}(0.03), "
        f"SDS={cb['LpeakSDS_max']['tau_mean']:+.3f}(-0.10)",
    )

    # 6. Exact named close pairs & Fig. 5 ON bin counts (1HGPS 13 pairs, 1LHAASO 3 pairs)
    nh = summary["named_close_pairs"]["1hgps"]
    n4u = summary["named_close_pairs"]["1lhaaso_4u1957"]
    on_mask = npz["sep_bin_centers"] < 1.0
    hgps_on_nz = [int(x) for x in npz["hgps_obs"][on_mask] if x > 0]
    lh_on_nz = [int(x) for x in npz["lh_obs"][on_mask] if x > 0]
    ok6 = (
        abs(nh["MAXI J1631-479"]["sep_deg"] - 0.12) < 0.015
        and abs(nh["4U 1630-472"]["sep_deg"] - 0.212) < 0.015
        and abs(nh["GRO J1655-40"]["sep_deg"] - 0.25) < 0.015
        and abs(nh["MAXI J1848-015"]["sep_deg"] - 0.41) < 0.015
        and abs(nh["EXO 1846-031"]["sep_deg"] - 1.15) < 0.02
        and abs(n4u["sep_deg"] - 0.221) < 0.02
        and hgps_on_nz == [1, 2, 1, 3, 3, 1, 2]
        and sum(lh_on_nz) == 3
    )
    add(
        "6 named close pairs & Fig. 5 ON bins",
        ok6,
        f"MAXI1631={nh['MAXI J1631-479']['sep_deg']:.3f}, "
        f"4U1630={nh['4U 1630-472']['sep_deg']:.3f}, "
        f"GRO1655={nh['GRO J1655-40']['sep_deg']:.3f}, "
        f"4U1957={n4u['sep_deg']:.3f} deg; 1HGPS={hgps_on_nz}, 1LHAASO={lh_on_nz}",
    )

    # 7. Spatial association WStat, empirical source-level null & KDE bandwidth audit
    sa = summary["spatial_association"]
    bw = sa["bw_audit"]
    emp = sa["empirical_null"]
    ok7 = (
        sa["1hgps"]["sigma_sum_1dof"] > 3.0
        and sa["radio_detected"]["sigma_sum_1dof"] > 3.5
        and sa["radio_detected_ab"]["sigma_pooled"] > 2.5
        and sa["radio_undetected"]["sigma_pooled"] < 1.5
        and sa["radio_undetected_ab"]["n_obs_on"] == 0
        and emp["1hgps"]["null_var_n_on"] > emp["1hgps"]["null_mean_n_on"]
        and emp["radio_detected_ab"]["sigma_one_sided_plus1"]
        < sa["radio_detected_ab"]["sigma_pooled"]
        and bw["0.7"]["1hgps"]["sigma_sum_1dof"] > 3.0
        and bw["1.4"]["1hgps"]["sigma_sum_1dof"] > 3.0
    )
    add(
        "7 spatial WStat, empirical null & BW audit",
        ok7,
        f"1HGPS sum={sa['1hgps']['sigma_sum_1dof']:.2f}s / "
        f"emp={emp['1hgps']['sigma_one_sided_plus1']:.2f}s, "
        f"rdet_AB pool={sa['radio_detected_ab']['sigma_pooled']:+.2f}s / "
        f"emp={emp['radio_detected_ab']['sigma_one_sided_plus1']:.2f}s "
        f"(var/mean={emp['1hgps']['null_var_n_on']/emp['1hgps']['null_mean_n_on']:.2f}), "
        f"rundet_AB ON={sa['radio_undetected_ab']['n_obs_on']}",
    )

    # 8. Jet-direction cone coincidences (Sec. 5.3) & Gaia dormant BHs (Sec. 5.4)
    jc = summary["jet_cone"]
    gb = summary["gaia_dormant_bhs"]
    ok8 = (
        jc["n_pa_sources"] == 14
        and jc["1hgps_in_cone"] == 2
        and jc["1hgps_in_2deg"] == 11
        and abs(jc["1hgps_expected_in_cone"] - 1.8) < 0.4
        and jc["1lhaaso_in_cone"] == 0
        and gb["Gaia BH1"]["min_sep_1lhaaso_deg"] > 10.0
        and gb["Gaia BH2"]["min_sep_1hgps_deg"] > 3.0
        and gb["Gaia BH3"]["min_sep_1hgps_deg"] > 3.5
        and gb["Gaia BH3"]["min_sep_1lhaaso_deg"] > 2.5
    )
    add(
        "8 jet-cone alignment & Gaia dormant BHs",
        ok8,
        f"PA N={jc['n_pa_sources']}: 1HGPS {jc['1hgps_in_cone']}/{jc['1hgps_in_2deg']} "
        f"(exp {jc['1hgps_expected_in_cone']:.2f}), 1LHAASO {jc['1lhaaso_in_cone']}; "
        f"Gaia BH1={gb['Gaia BH1']['min_sep_1lhaaso_deg']:.1f}, "
        f"BH2={gb['Gaia BH2']['min_sep_1hgps_deg']:.1f}, "
        f"BH3={gb['Gaia BH3']['min_sep_1hgps_deg']:.1f}/"
        f"{gb['Gaia BH3']['min_sep_1lhaaso_deg']:.1f} deg",
    )

    # 9. Illustrative significance vs N curve (Sec. 6: asymptotic normal vs 4000-perm ceiling)
    pw = summary["power_curve"]
    ns = pw["n"]
    s_norm = pw["sigma_normal"]
    i5, i9, i15 = ns.index(5), ns.index(9), ns.index(15)
    ok9 = (
        1.7 <= s_norm[i5] <= 2.5
        and 2.7 <= s_norm[i9] <= 3.6
        and 4.3 <= s_norm[i15] <= 5.5
        and s_norm[i5] < s_norm[i9] < s_norm[i15]
    )
    add(
        "9 illustrative significance curve (Sec. 6)",
        ok9,
        f"N=5: {s_norm[i5]:.2f}s (paper ~2s), N=9: {s_norm[i9]:.2f}s (paper ~3s), "
        f"N=15: {s_norm[i15]:.2f}s (paper ~5s; 4000-perm ceiling=3.66s)",
    )

    # 10. Strict JSON finiteness (no Infinity/NaN), whitelisted NPZ finiteness, & size < 2 MiB
    raw_json_txt = (out_dir / "summary.json").read_text(encoding="utf-8")
    strict_json_ok = True
    try:
        json.loads(
            raw_json_txt,
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-finite JSON {c}")),
        )
    except ValueError:
        strict_json_ok = False
    allow_missing_keys = {"lg100_sens", "radio_l5_en", "radio_l5_ep"}
    finite_ok = True
    for key in npz.files:
        arr = npz[key]
        if np.issubdtype(arr.dtype, np.floating) and key not in allow_missing_keys:
            if not np.all(np.isfinite(arr)):
                finite_ok = False
    max_mb = max(p.stat().st_size for p in out_dir.glob("*") if p.is_file()) / (1024 * 1024)
    ok10 = strict_json_ok and finite_ok and max_mb < 2.0 and float(np.min(npz["hgps_exp"])) >= 0.0
    add(
        "10 strict JSON, array finiteness & size",
        ok10,
        f"strict_json={strict_json_ok}, arrays_finite={finite_ok}, max_file={max_mb:.3f} MiB",
    )

    elapsed_s = round(time.perf_counter() - t0, 2)
    passed = sum(1 for c in checks if c["ok"])
    report = {
        "passed": passed,
        "total": len(checks),
        "elapsed_s": elapsed_s,
        "checks": checks,
    }
    (out_dir / "verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Olivera-Nieto et al. (2026) reproduction.")
    parser.add_argument("--out", type=pathlib.Path, default=HERE / "outputs")
    args = parser.parse_args()
    report = run_checks(args.out)
    for c in report["checks"]:
        tag = "PASS" if c["ok"] else "FAIL"
        print(f"[{tag}] {c['name']}: {c['detail']}")
    print(f"\nVerification: {report['passed']}/{report['total']} passed in {report['elapsed_s']} s")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
