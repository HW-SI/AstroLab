"""Independent L4 verification suite for Sanchez Zaballa et al. (2026), arXiv:2612.39446v1.

Executes 10 independent physical, statistical, numerical-convergence, and cold-isolation
checks against `outputs/` (or `--out DIR`) and `reference/paper_benchmarks.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from astrolab._io import add_output_argument, output_directory
from astrolab.coronal_reconnection import (
    M_P_ERG,
    band_luminosity_ratio,
    broken_powerlaw_injection,
)
from astrolab.detector_response import (
    ICECUBE_10YR_LIVETIME_S,
    energy_dispersion_matrix,
    expected_event_counts,
    icecube_northern_effective_area_cm2,
)
from astrolab.photomeson import (
    M_MU_ERG,
    M_PI_ERG,
    TAU_MU_S,
    TAU_PI_S,
    coronal_all_flavor_neutrino_rate,
    critical_meson_synchrotron_energy,
    photomeson_efficiency,
)
from astrolab.recovery_statistics import (
    cls_exclusion,
    hdr_contour_levels,
    hdr_point_significance,
    ordered_binomial_test,
    poisson_binomial_distribution,
    reflected_kde_2d,
    unconditional_recovery_probability,
)


def run_verification(out_dir: Path) -> list[tuple[str, bool, str]]:
    repro_dir = Path(__file__).resolve().parent
    bench = json.loads((repro_dir / "reference" / "paper_benchmarks.json").read_text())
    cat = dict(np.load(out_dir / "catalog_calorimetry.npz", allow_pickle=False))
    spec = dict(np.load(out_dir / "coronal_spectra.npz", allow_pickle=False))
    kde = dict(np.load(out_dir / "kde_hdr_samples.npz", allow_pickle=False))
    summary = json.loads((out_dir / "summary.json").read_text())

    results: list[tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        results.append((name, bool(ok), detail))

    # V01: Catalog arithmetic, C_X exactness, declination cut & 4 sub-threshold sources
    in_82 = cat["in_82"].astype(bool)
    edd_diff = np.max(
        np.abs(cat["log10_l_2_10"] - cat["log10_m_bh"] - cat["log10_lambda_2_10"] - 38.10)
    )
    c_x = band_luminosity_ratio((0.1, 100.0), (2.0, 10.0), 2.0)
    dec_ok = bool(np.all((cat["dec_deg"][in_82] > -5.0) & (cat["dec_deg"][in_82] < 81.0)))
    sub_names = {entry["source"] for entry in summary["sub_threshold_sources"]}
    expected_sub = {"SDSSJ103315.71+525217.8", "2MASXJ11140245+2023140", "Z121-75", "NGC6552"}
    v01_ok = (
        int(np.count_nonzero(in_82)) == 82
        and edd_diff < 0.015
        and abs(c_x - math.log(1000.0) / math.log(5.0)) < 1e-12
        and dec_ok
        and sub_names == expected_sub
    )
    record(
        "V01_catalog_and_flux_audit",
        v01_ok,
        f"82 sample, max |Edd diff|={edd_diff:.4f}, C_X={c_x:.6f}, sub={len(sub_names)}/82",
    )

    # V02: Calorimetry audit vs paper benchmarks
    cal = summary["calorimetry"]
    cb = bench["calorimetry_summary"]
    names = cat["names"]
    lsm = cat["log10_sigma_min"]
    s_1068 = float(lsm[names == "NGC1068"][0])
    s_leda = float(lsm[names == "LEDA15023"][0])
    s_mrk = float(lsm[names == "Mrk1498"][0])
    v02_ok = (
        cal["n_never_calorimetric"] == cb["n_never_calorimetric"]
        and cal["n_below_sigma_4p5"] == cb["n_below_sigma_4p5"]
        and abs(cal["median_log10_sigma_min"] - cb["median_log10_sigma_min"]) < 0.03
        and cal["cal_fraction_1e3"] == 0.0
        and abs(cal["cal_fraction_1e5"] - cb["cal_fraction_1e5"]) < 0.01
        and abs(cal["cal_fraction_1e6"] - cb["cal_fraction_1e6"]) < 0.015
        and abs(s_1068 - 4.915) < 0.015
        and abs(s_leda - 3.675) < 0.015
        and abs(s_mrk - 4.065) < 0.015
    )
    record(
        "V02_calorimetry_audit",
        v02_ok,
        f"never={cal['n_never_calorimetric']}, <4.5={cal['n_below_sigma_4p5']}, "
        f"med={cal['median_log10_sigma_min']:.3f}, "
        f"f(1e5/1e6)={cal['cal_fraction_1e5']:.3f}/{cal['cal_fraction_1e6']:.3f}",
    )

    # V03: Proton injection normalization, L_nu <= (3/8) L_p & meson cooling scaling
    l_p_test = 2.0e42
    e_br = 1e4 * M_P_ERG
    e_max = 1e8 * M_P_ERG
    e_nu = np.geomspace(0.05 * M_P_ERG, e_max / 20.0, 1500)
    q_p = broken_powerlaw_injection(20.0 * e_nu, l_p_test, e_br, 3.0, e_max)
    l_p_num = float(np.trapezoid((20.0 * e_nu) * q_p, 20.0 * e_nu))
    r_unc = coronal_all_flavor_neutrino_rate(
        e_nu,
        q_p,
        photomeson_efficiency(np.ones_like(e_nu), 1e3, mode="karavola_analytic"),
        meson_cooling=False,
    )
    l_nu_unc = float(np.trapezoid(e_nu * r_unc, e_nu))
    # Verify all 84 sources x 4 sigma_p strictly satisfy L_nu <= (3/8) L_p
    l_p_84 = 0.2 * cat["l_x_broad"]
    max_cal_ratio = float(np.max(spec["l_nu_all"] / (0.375 * l_p_84[:, None])))
    # Meson critical synchrotron energy B^-1 scaling and pi/mu ratio
    e_pi1 = float(critical_meson_synchrotron_energy(1e4, M_PI_ERG, TAU_PI_S))
    e_pi2 = float(critical_meson_synchrotron_energy(2e4, M_PI_ERG, TAU_PI_S))
    e_mu1 = float(critical_meson_synchrotron_energy(1e4, M_MU_ERG, TAU_MU_S))
    v03_ok = (
        abs(l_p_num / l_p_test - 1.0) < 3e-3
        and abs(l_nu_unc / (0.375 * l_p_test) - 1.0) < 3e-3
        and max_cal_ratio <= 1.0 + 1e-6
        and abs(e_pi2 / e_pi1 - 0.5) < 1e-12
        and abs(e_pi1 / e_mu1 - 18.42) < 0.25
    )
    record(
        "V03_photomeson_limits_and_energy_conservation",
        v03_ok,
        f"L_p err={abs(l_p_num / l_p_test - 1):.2e}, "
        f"max L_nu/(3/8 L_p)={max_cal_ratio:.4f}, E_pi/E_mu={e_pi1 / e_mu1:.2f}",
    )

    # V04: Detector response positivity, Earth absorption, smearing conservation & linearity
    e_grid = np.geomspace(0.1, 1e4, 200)
    a_hor = icecube_northern_effective_area_cm2(e_grid, 0.0)
    a_pol = icecube_northern_effective_area_cm2(e_grid, 80.0)
    smear = energy_dispersion_matrix(e_grid, np.geomspace(0.1, 1e5, 31))
    col_err = float(np.max(np.abs(np.sum(smear, axis=0) - 1.0)))
    phi_t = 1e-11 * e_grid ** (-2.5)
    mu1 = expected_event_counts(e_grid, phi_t, 20.0, ICECUBE_10YR_LIVETIME_S)
    mu2 = expected_event_counts(e_grid, 2.0 * phi_t, 20.0, ICECUBE_10YR_LIVETIME_S)
    att_1pev = float(
        icecube_northern_effective_area_cm2(1000.0, 80.0)
        / icecube_northern_effective_area_cm2(1000.0, 0.0)
    )
    v04_ok = (
        bool(np.all(a_hor > 0.0) and np.all(a_pol > 0.0))
        and att_1pev < 0.05
        and col_err < 1e-12
        and abs(mu2 / mu1 - 2.0) < 1e-12
    )
    record(
        "V04_detector_folding_and_flux_conservation",
        v04_ok,
        f"Earth atten(1PeV,80deg)={att_1pev:.4f}, " f"smear err={col_err:.2e}, lin={mu2 / mu1:.6f}",
    )

    # V05: Exact binomial scan anchored on NGC 4151 & post-removal null check
    unb_sample = [r for r in bench["unblinding_table"] if r["in_sample"]]
    p_top5 = [r["p_local"] for r in unb_sample]
    bres_all = ordered_binomial_test(p_top5, n_total=82)
    bres_no4151 = ordered_binomial_test(p_top5[1:], n_total=81)
    v05_ok = (
        bres_all["k_star"] == 1
        and abs(float(bres_all["p_binom_min"]) - 5.9031e-3) < 1e-6
        and abs(float(bres_all["p_binom_min"]) - bench["binomial_test"]["p_binom_min_reported"])
        < 1e-4
        and float(bres_no4151["p_binom_min"]) > 0.05
    )
    record(
        "V05_binomial_test_and_calibration",
        v05_ok,
        f"5-source subset Eq.(7): k*={bres_all['k_star']}, "
        f"p_min={bres_all['p_binom_min']:.6f} (paper 0.0059), "
        f"4-source w/o NGC4151={bres_no4151['p_binom_min']:.4f}",
    )

    # V06: Poisson-binomial exactness & counting_20.pdf vector benchmark + Table 2 erratum check
    vec = bench["counting_20_pdf_vector_pmfs"]
    vec_bkg_cdf = float(vec["background"]["visible_cdf_le_5"])
    vec_s3_cdf = float(vec["sigma_1e3"]["visible_cdf_le_5"])
    vec_s4_cdf = float(vec["sigma_1e4"]["visible_cdf_le_5"])
    # Check exact Poisson-binomial vs direct numpy polynomial convolution on a 12-source test vector
    p_small = np.linspace(0.03, 0.35, 12)
    _, pmf_pb, cdf_pb = poisson_binomial_distribution(p_small)
    poly = np.array([1.0])
    for pv in p_small:
        poly = np.convolve(poly, [1.0 - pv, pv])
    pb_err = float(np.max(np.abs(pmf_pb - poly)))
    cls_check = cls_exclusion(0.188, 0.621)
    erratum_gap = abs(
        (1.0 - vec_bkg_cdf) - bench["counting_table"]["background_p_ge_6_commented_erratum"]
    )
    v06_ok = (
        pb_err < 1e-13
        and abs(vec_bkg_cdf - 0.621464) < 1e-4
        and abs(vec_s3_cdf - 0.188351) < 1e-4
        and abs(vec_s4_cdf - 0.083981) < 1e-4
        and abs(cls_check - 0.303) < 1e-3
        and erratum_gap > 0.09  # Confirms commented P(N>=6)=0.478 vs exact 0.3785 discrepancy
    )
    record(
        "V06_poisson_binomial_and_cls_exactness",
        v06_ok,
        f"PB conv err={pb_err:.2e}, "
        f"vec CDF={vec_bkg_cdf:.4f}/{vec_s3_cdf:.4f}/{vec_s4_cdf:.4f}, "
        f"erratum gap={erratum_gap:.4f}",
    )

    # V07: Unconditional Eq. 9 limits, MC vs analytic mixture & forward exclusion trend
    pu_zero = float(unconditional_recovery_probability(0.8, 0.05, 0.0))
    pu_inf = float(unconditional_recovery_probability(0.8, 0.05, 100.0))
    ll_diff = float(summary["mixture_forward"]["ll_mc_vs_analytic_diff"])
    cls_c = summary["counting_forward"]["cls_cond"]
    cls_u = summary["counting_forward"]["cls_uncond"]
    cond_excl_6 = cls_c[3] < 0.05
    uncond_excl_6 = cls_u[3] < 0.05
    v07_ok = (
        abs(pu_zero - 0.05) < 1e-12
        and abs(pu_inf - 0.8) < 1e-12
        and ll_diff < 0.05
        and cond_excl_6
        and cls_c[0] > 0.10
        and cls_u[3] < cls_u[0]
    )
    record(
        "V07_unconditional_and_mixture_likelihood",
        v07_ok,
        f"|dlnL|={ll_diff:.5f}, cond CL_s(1e5/1e6)={cls_c[2]:.3f}/{cls_c[3]:.2e} "
        f"(excl6={cond_excl_6}), uncond={cls_u[2]:.3f}/{cls_u[3]:.3f} (excl6={uncond_excl_6})",
    )

    # V08: Reflected 2D KDE normalization, Gaussian HDR & NGC 1068 steep-model ranking
    xg, yg = kde["x_grid"], kde["y_grid"]
    d_1068_s6 = kde["ngc1068_s6_density"]
    d_1068_steep = kde["ngc1068_steep_density"]
    integ_s6 = float(np.trapezoid(np.trapezoid(d_1068_s6, yg, axis=1), xg, axis=0))
    integ_steep = float(np.trapezoid(np.trapezoid(d_1068_steep, yg, axis=1), xg, axis=0))
    unb_1068 = [r for r in bench["unblinding_table"] if r["source"] == "NGC1068"][0]
    _, sig_s6 = hdr_point_significance(d_1068_s6, xg, yg, unb_1068["ns_hat"], unb_1068["gamma_hat"])
    _, sig_steep = hdr_point_significance(
        d_1068_steep, xg, yg, unb_1068["ns_hat"], unb_1068["gamma_hat"]
    )
    # Synthetic bivariate normal HDR coverage check
    rng_v = np.random.default_rng(101)
    sx, sy = rng_v.normal(50.0, 5.0, 2000), rng_v.normal(2.5, 0.2, 2000)
    k_syn = reflected_kde_2d(sx, sy, ((0.0, 100.0), (1.0, 4.0)), grid_shape=(90, 90))
    lvl68 = hdr_contour_levels(
        k_syn["density"], k_syn["x_grid"], k_syn["y_grid"], masses=(0.6827,)
    )[0]
    kde_diag = summary.get("kde_diagnostics", {})
    n_rec_steep = int(kde_diag.get("ngc1068_steep", {}).get("n_recovered", 0))
    n_eff_steep = float(kde_diag.get("ngc1068_steep", {}).get("n_eff_weighted", 0.0))
    v08_ok = (
        abs(integ_s6 - 1.0) < 1e-2
        and abs(integ_steep - 1.0) < 1e-2
        and abs(float(k_syn["integral"]) - 1.0) < 1e-2
        and lvl68 > 0.0
        and n_rec_steep >= 10
        and n_eff_steep > 5.0
        and sig_steep < sig_s6
    )
    record(
        "V08_reflected_kde_and_hdr",
        v08_ok,
        f"KDE int={integ_s6:.4f}/{integ_steep:.4f}, steep n_rec={n_rec_steep} "
        f"(n_eff={n_eff_steep:.1f}), HDR sigma: steep={sig_steep:.2f} < fid(1e6)={sig_s6:.2f}",
    )

    # V09: Energy-grid & low-sigma_p bolometric lower-bound convergence on NGC 1068
    sys.path.insert(0, str(repro_dir))
    from main import compute_source_neutrino_spectrum  # noqa: E402

    idx_1068 = int(np.flatnonzero(names == "NGC1068")[0])
    e160 = np.geomspace(0.08, 2e4, 160)
    e320 = np.geomspace(0.08, 2e4, 320)
    eps140 = np.geomspace(0.1 * 1.602176634e-9, 100.0 * 1.602176634e-9, 140)
    eps280 = np.geomspace(0.1 * 1.602176634e-9, 100.0 * 1.602176634e-9, 280)
    phi1, _, l1, _ = compute_source_neutrino_spectrum(
        e160,
        10.0 ** float(cat["log10_m_bh"][idx_1068]),
        10.0 ** float(cat["log10_l_2_10"][idx_1068]),
        float(cat["z"][idx_1068]),
        float(cat["d_l_cm"][idx_1068]),
        1e5,
        eps_x_erg=eps140,
    )
    phi2, _, l2, _ = compute_source_neutrino_spectrum(
        e320,
        10.0 ** float(cat["log10_m_bh"][idx_1068]),
        10.0 ** float(cat["log10_l_2_10"][idx_1068]),
        float(cat["z"][idx_1068]),
        float(cat["d_l_cm"][idx_1068]),
        1e5,
        eps_x_erg=eps280,
    )
    # Low-sigma_p (1e3) bolometric check: 160 vs 320 grid (already extends to 1 GeV internally)
    _, _, l_low1, _ = compute_source_neutrino_spectrum(
        e160,
        10.0 ** float(cat["log10_m_bh"][idx_1068]),
        10.0 ** float(cat["log10_l_2_10"][idx_1068]),
        float(cat["z"][idx_1068]),
        float(cat["d_l_cm"][idx_1068]),
        1e3,
        eps_x_erg=eps140,
    )
    _, _, l_low2, _ = compute_source_neutrino_spectrum(
        e320,
        10.0 ** float(cat["log10_m_bh"][idx_1068]),
        10.0 ** float(cat["log10_l_2_10"][idx_1068]),
        float(cat["z"][idx_1068]),
        float(cat["d_l_cm"][idx_1068]),
        1e3,
        eps_x_erg=eps280,
    )
    mu_c1 = expected_event_counts(e160, phi1, float(cat["dec_deg"][idx_1068]))
    mu_c2 = expected_event_counts(e320, phi2, float(cat["dec_deg"][idx_1068]))
    rel_l = abs(l2 - l1) / l2
    rel_mu = abs(mu_c2 - mu_c1) / mu_c2
    rel_low = abs(l_low2 - l_low1) / l_low2
    v09_ok = rel_l < 0.01 and rel_mu < 0.01 and rel_low < 0.01
    record(
        "V09_grid_convergence",
        v09_ok,
        f"160->320: s5 dL={rel_l:.3%}, dmu={rel_mu:.3%}; s3 bol dL={rel_low:.3%}",
    )

    # V10: Output schema, finiteness, < 2 MiB & isolated cold-run check (no benchmarks)
    expected_files = [
        "catalog_calorimetry.npz",
        "coronal_spectra.npz",
        "population_inference.npz",
        "kde_hdr_samples.npz",
        "summary.json",
    ]
    all_exist = all((out_dir / f).is_file() for f in expected_files)
    max_mib = max((out_dir / f).stat().st_size for f in expected_files) / (1024 * 1024)
    all_finite = True
    for npz_name in expected_files[:-1]:
        d = np.load(out_dir / npz_name, allow_pickle=False)
        for k in d.files:
            arr = d[k]
            if np.issubdtype(arr.dtype, np.floating) and k != "log10_sigma_min":
                if not np.all(np.isfinite(arr)):
                    all_finite = False

    # Run main.py --scale test in a clean temp workdir containing ONLY bass_sample.json
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "reference").mkdir()
        shutil.copy2(repro_dir / "main.py", tmp_path / "main.py")
        shutil.copy2(
            repro_dir / "reference" / "bass_sample.json",
            tmp_path / "reference" / "bass_sample.json",
        )
        out_iso = tmp_path / "iso_out"
        proc = subprocess.run(
            [sys.executable, str(tmp_path / "main.py"), "--scale", "test", "--out", str(out_iso)],
            capture_output=True,
            text=True,
            check=False,
        )
        iso_ok = proc.returncode == 0 and (out_iso / "summary.json").is_file()

    v10_ok = all_exist and max_mib < 2.0 and all_finite and iso_ok
    record(
        "V10_output_schema_and_cold_isolation",
        v10_ok,
        f"all_exist={all_exist}, max_size={max_mib:.3f} MiB, "
        f"finite={all_finite}, isolated_cold_test={iso_ok}",
    )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify arXiv:2612.39446 reproduction.")
    add_output_argument(parser)
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out, scale="default")
    t0 = time.perf_counter()
    results = run_verification(out_dir)
    elapsed_s = round(time.perf_counter() - t0, 3)
    n_pass = sum(1 for _, ok, _ in results if ok)
    checks_payload = []
    for name, ok, detail in results:
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}: {detail}")
        cid, _, cname = name.partition("_")
        checks_payload.append({"id": cid, "name": cname or name, "ok": ok, "detail": detail})
    report = {
        "ok": n_pass == len(results),
        "passed": n_pass,
        "total": len(results),
        "elapsed_s": elapsed_s,
        "checks": checks_payload,
    }
    (out_dir / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nVerification summary: {n_pass}/{len(results)} checks passed ({elapsed_s:.2f} s).")
    if n_pass != len(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
