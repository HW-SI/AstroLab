"""Independent verification suite for the H.E.S.S. (2024) SS 433 reproduction.

Reads ``results.npz`` and ``summary.json`` from ``--out`` (default ``outputs/``)
and checks all 8 independent physical, analytic, conservation, and convergence
benchmarks specified in plan.md Section 5. Writes ``verification.json``.

Run:
    ./.conda/bin/python reproductions/2024_ss433_jet_electron_transport/verify.py [--out DIR]
"""

from __future__ import annotations

import argparse
import importlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.integrate import quad, trapezoid

from astrolab import leptonic_radiation as lr
from astrolab import transport_1d as t1d
from astrolab._io import add_output_argument, output_directory

RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str) -> None:
    """Record and print one verification check outcome."""
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def check_pure_advection_cooling() -> None:
    """1. Pure advection + quadratic cooling with spatially varying v(z) vs exact analytic."""
    z_edges = np.linspace(-10.0, 90.0, 201) * lr.PC_TO_CM
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
    v0 = 0.08 * lr.C_CGS
    l_scale = 30.0 * lr.PC_TO_CM
    v_faces = v0 / (1.0 + np.maximum(z_edges / l_scale, 0.0))
    v_centers = v0 / (1.0 + np.maximum(z_centers / l_scale, 0.0))

    # Loss-free check: v_{j+1/2} * N_j == q_0 downstream.
    e_edges_nl = np.geomspace(1.0, 100.0, 21) * lr.TEV_TO_ERG
    de_nl = np.diff(e_edges_nl)
    j_inj = int(np.argmin(np.abs(z_centers)))
    q_rate = 1e30 / de_nl
    src_nl = np.zeros((de_nl.size, z_centers.size))
    src_nl[:, j_inj] = q_rate * de_nl
    res_nl = t1d.solve_advection_diffusion_cooling_1d(
        z_edges,
        e_edges_nl,
        v_faces,
        np.zeros(de_nl.size),
        np.zeros_like(e_edges_nl),
        src_nl,
        8000.0 * lr.YR_TO_S,
        400,
    )
    mask = (z_centers > 5.0 * lr.PC_TO_CM) & (z_centers < 40.0 * lr.PC_TO_CM)
    vn_err = float(
        np.max(np.abs(v_faces[1:][mask] * res_nl["density"][10, mask] / q_rate[10] - 1.0))
    )

    # Cooling check: N(E, z) = q(E_i) / [v(z) * (1 - a E tau(z))^2].
    e_edges = np.geomspace(0.5, 500.0, 101) * lr.TEV_TO_ERG
    e_centers = np.sqrt(e_edges[:-1] * e_edges[1:])
    de = np.diff(e_edges)
    b_edges = lr.synchrotron_loss_rate(e_edges, 20.0e-6)
    a_syn = float(b_edges[-1] / (e_edges[-1] ** 2))
    q_spec = lr.cutoff_power_law_injection(
        e_centers, 2.0, 400.0 * lr.TEV_TO_ERG, 1e36, 0.5 * lr.TEV_TO_ERG
    )
    src = np.zeros((e_centers.size, z_centers.size))
    src[:, j_inj] = q_spec * de
    res_c = t1d.solve_advection_diffusion_cooling_1d(
        z_edges,
        e_edges,
        v_faces,
        np.zeros(e_centers.size),
        b_edges,
        src,
        5000.0 * lr.YR_TO_S,
        500,
    )
    j_probe = int(np.argmin(np.abs(z_centers - 15.0 * lr.PC_TO_CM)))
    zp, z0 = float(z_centers[j_probe]), float(z_centers[j_inj])
    tau_z = ((zp - z0) + 0.5 * (zp**2 - z0**2) / l_scale) / v0
    i_e = int(np.argmin(np.abs(e_centers - 10.0 * lr.TEV_TO_ERG)))
    e_val = float(e_centers[i_e])
    fac = 1.0 - a_syn * e_val * tau_z
    q_init = float(
        lr.cutoff_power_law_injection(
            e_val / fac, 2.0, 400.0 * lr.TEV_TO_ERG, 1e36, 0.5 * lr.TEV_TO_ERG
        )
    )
    n_exact = q_init / (float(v_centers[j_probe]) * fac * fac)
    n_num = float(res_c["density"][i_e, j_probe])
    cool_err = abs(n_num / n_exact - 1.0)
    ok = vn_err < 1e-3 and cool_err < 4e-2
    record(
        "1 pure advection + cooling analytic",
        ok,
        f"loss-free max |vN/q - 1|={vn_err:.2e}; "
        f"cooled N/N_exact={n_num/n_exact:.4f} (err {cool_err:.2%})",
    )


def check_pure_diffusion_cooling() -> None:
    """2. Pure diffusion variance 2 D t (loss-free) and lambda^2(E, E_i)/2 (with cooling)."""
    z_edges = np.linspace(-100.0, 100.0, 201) * lr.PC_TO_CM
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
    e_edges = np.geomspace(1.0, 200.0, 61) * lr.TEV_TO_ERG
    e_centers = np.sqrt(e_edges[:-1] * e_edges[1:])
    d100 = 2.3e28
    delta = 1.0 / 3.0
    d_arr = d100 * ((e_centers / (100.0 * lr.TEV_TO_ERG)) ** delta)
    j0 = int(np.argmin(np.abs(z_centers)))

    init_m = np.zeros((e_centers.size, z_centers.size))
    init_m[:, j0] = 1.0
    t_free = 500.0 * lr.YR_TO_S
    res_free = t1d.solve_advection_diffusion_cooling_1d(
        z_edges,
        e_edges,
        np.zeros(z_edges.size),
        d_arr,
        np.zeros_like(e_edges),
        np.zeros_like(init_m),
        t_free,
        200,
        initial_cell_number=init_m,
    )
    w_free = res_free["cell_number"][30]
    var_free = float(np.sum(w_free * (z_centers - z_centers[j0]) ** 2) / np.sum(w_free))
    err_free = abs(var_free / (2.0 * d_arr[30] * t_free) - 1.0)

    b_edges = lr.synchrotron_loss_rate(e_edges, 20.0e-6)
    a_syn = float(b_edges[-1] / (e_edges[-1] ** 2))
    i_src = int(np.argmin(np.abs(e_centers - 150.0 * lr.TEV_TO_ERG)))
    init_imp = np.zeros_like(init_m)
    init_imp[i_src, j0] = 1.0
    t_cool = 1000.0 * lr.YR_TO_S
    res_dc = t1d.solve_advection_diffusion_cooling_1d(
        z_edges,
        e_edges,
        np.zeros(z_edges.size),
        d_arr,
        b_edges,
        np.zeros_like(init_imp),
        t_cool,
        250,
        initial_cell_number=init_imp,
    )
    e_i = float(e_centers[i_src])
    e_f = e_i / (1.0 + a_syn * e_i * t_cool)
    lambda2 = (
        4.0
        * d100
        / (a_syn * ((100.0 * lr.TEV_TO_ERG) ** delta))
        * ((e_f ** (delta - 1.0)) - (e_i ** (delta - 1.0)))
        / (1.0 - delta)
    )
    spatial_dist = np.sum(res_dc["cell_number"], axis=0)
    var_dc = float(np.sum(spatial_dist * (z_centers - z_centers[j0]) ** 2) / np.sum(spatial_dist))
    err_dc = abs(var_dc / (0.5 * lambda2) - 1.0)
    ok = err_free < 1.5e-2 and err_dc < 4e-2
    record(
        "2 pure diffusion + cooling variance",
        ok,
        f"loss-free var err={err_free:.2%}; "
        f"cooled var/(lambda^2/2)={var_dc/(0.5*lambda2):.4f} (err {err_dc:.2%})",
    )


def check_one_zone_and_break(res: dict[str, np.ndarray]) -> None:
    """3. Finite-age one-zone integral vs spatially integrated PDE & 3.13 TeV break."""
    e_tev = res["e_centers_tev"]
    n_1z = res["n1z_east_erg_inv"]
    n_pde = res["npde_east_erg_inv"]
    # Compare away from the sharp cooling corner & outer escape losses.
    band_lo = (e_tev > 0.02) & (e_tev < 1.5)
    band_hi = (e_tev > 10.0) & (e_tev < 300.0)
    err_lo = float(np.max(np.abs(n_pde[band_lo] / n_1z[band_lo] - 1.0)))
    err_hi = float(np.max(np.abs(n_pde[band_hi] / n_1z[band_hi] - 1.0)))

    # Synchrotron-only break energy at 20 uG, 10 kyr.
    e_ref = 100.0 * lr.TEV_TO_ERG
    a_20 = float(lr.synchrotron_loss_rate(e_ref, 20.0e-6) / (e_ref**2))
    e_break_tev = (1.0 / (a_20 * 1e4 * lr.YR_TO_S)) / lr.TEV_TO_ERG

    # Pure power-law steepening by Delta Gamma = 1.0 above E_b.
    e_grid = np.geomspace(10.0 * lr.MEV_TO_ERG, 1e4 * lr.TEV_TO_ERG, 800)
    q_pl = lr.cutoff_power_law_injection(
        e_grid, 2.0, 1e6 * lr.TEV_TO_ERG, 1e36, 10.0 * lr.MEV_TO_ERG
    )
    n_pl = lr.finite_age_one_zone_spectrum(
        e_grid, q_pl, lr.synchrotron_loss_rate(e_grid, 20.0e-6), 1e4 * lr.YR_TO_S
    )
    i_hi = int(np.argmin(np.abs(e_grid - 100.0 * lr.TEV_TO_ERG)))
    slope_hi = float(
        np.log(n_pl[i_hi + 5] / n_pl[i_hi - 5]) / np.log(e_grid[i_hi + 5] / e_grid[i_hi - 5])
    )
    ok = (
        err_lo < 2e-2
        and err_hi < 6e-2
        and abs(e_break_tev - 3.13) < 0.03
        and abs(slope_hi + 3.0) < 0.05
    )
    record(
        "3 finite-age 1-zone & cooling break",
        ok,
        f"PDE/1z max err lo={err_lo:.2%}, hi={err_hi:.2%}; "
        f"E_b(20uG,10kyr)={e_break_tev:.3f} TeV; cooled slope={slope_hi:.3f}",
    )


def check_radiative_closure() -> None:
    """4. Synchrotron & KN IC radiative closure, Thomson limit, and kinematic cutoff."""
    # Exact synchrotron G_iso integral.
    g_int, _ = quad(lambda x: float(lr.synchrotron_isotropic_g(x)), 0.0, 600.0, epsrel=1e-8)
    g_exact = 16.0 * np.pi / (27.0 * np.sqrt(3.0))
    err_g = abs(g_int / g_exact - 1.0)

    # Synchrotron power closure & 313 yr benchmark.
    e_syn = np.array([10.0, 100.0]) * lr.TEV_TO_ERG
    k_syn = np.geomspace(1e-12, 1e2, 2400) * lr.GEV_TO_ERG
    r_syn = lr.synchrotron_kernel_isotropic(k_syn, e_syn, 20.0e-6)
    p_syn = trapezoid(k_syn[:, None] * r_syn, k_syn, axis=0)
    b_syn = lr.synchrotron_loss_rate(e_syn, 20.0e-6)
    err_syn = float(np.max(np.abs(p_syn / b_syn - 1.0)))
    t_syn_100 = float((e_syn[1] / b_syn[1]) / lr.YR_TO_S)

    # Thomson limit on CMB.
    eps_cmb = np.geomspace(1e-6, 1e-1, 300) * lr.EV_TO_ERG
    n_cmb = lr.blackbody_photon_density(eps_cmb, 2.725)
    u_cmb = lr.A_RAD_CGS * (2.725**4)
    e_th = np.array([1.0 * lr.GEV_TO_ERG])
    b_ic_th = float(lr.ic_loss_rate(e_th, eps_cmb, n_cmb)[0])
    b_eq = float(lr.synchrotron_loss_rate(e_th, np.sqrt(8.0 * np.pi * u_cmb))[0])
    err_th = abs(b_ic_th / b_eq - 1.0)

    # Deep KN closure: ic_loss_rate vs direct photon moment on 3300 K optical field.
    # Cluster k near E = 100 TeV to resolve the sharp deep-KN recoil peak at k ~ E * xi/(1+xi).
    eps_opt = np.geomspace(0.05, 15.0, 260) * lr.EV_TO_ERG
    u_opt = 1.15 * lr.EV_TO_ERG
    n_opt = lr.blackbody_photon_density(eps_opt, 3300.0, energy_density_erg_cm3=u_opt)
    e_100 = np.array([100.0 * lr.TEV_TO_ERG])
    b_kn = float(lr.ic_loss_rate(e_100, eps_opt, n_opt)[0])
    k_kn_tev = np.concatenate(
        [np.geomspace(1e-4, 95.0, 500), 100.0 - np.geomspace(5.0, 1e-5, 500)[::-1]]
    )
    k_kn = np.unique(k_kn_tev) * lr.TEV_TO_ERG
    r_kn = lr.ic_photon_kernel(k_kn, e_100, eps_opt, n_opt)[:, 0]
    p_kn = float(trapezoid(k_kn * r_kn, k_kn))
    err_kn = abs(p_kn / b_kn - 1.0)
    b_th_ref = (4.0 / 3.0) * lr.SIGMA_T_CM2 * lr.C_CGS * u_opt * ((e_100[0] / lr.M_E_ERG) ** 2)
    kn_supp = b_kn / b_th_ref

    ok = (
        err_g < 1e-6
        and err_syn < 1e-3
        and abs(t_syn_100 - 313.0) < 2.0
        and err_th < 1e-3
        and err_kn < 5e-3
        and kn_supp < 0.05
    )
    record(
        "4 synchrotron & KN IC radiative closure",
        ok,
        f"G_iso err={err_g:.1e}, syn closure={err_syn:.1e}, t_syn(100TeV,20uG)={t_syn_100:.1f} yr, "
        f"Thomson b_IC/b_syn={b_ic_th/b_eq:.5f}, KN closure={err_kn:.2e} (supp={kn_supp:.3e})",
    )


def check_ledgers(summary: dict[str, object]) -> None:
    """5. Strict particle-number & energy ledger conservation across all stored PDE runs."""
    ledgers = summary["ledgers"]
    max_n_err = 0.0
    max_e_disc = 0.0
    max_e_cont = 0.0
    for mode_dict in ledgers.values():
        for side_ledger in mode_dict.values():
            max_n_err = max(max_n_err, float(side_ledger["relative_number_error"]))
            max_e_disc = max(max_e_disc, float(side_ledger["relative_energy_discrete_error"]))
            max_e_cont = max(max_e_cont, float(side_ledger["relative_energy_continuous_error"]))
    ok = max_n_err < 1e-10 and max_e_disc < 1e-10 and max_e_cont < 2e-2
    record(
        "5 PDE particle & energy conservation",
        ok,
        f"max number err={max_n_err:.2e}, discrete E err={max_e_disc:.2e}, "
        f"continuous E err={max_e_cont:.2%}",
    )


def check_psf_projection() -> None:
    """6. PSF unit-impulse flux conservation & Gaussian variance addition."""
    x_edges = np.linspace(-2.0, 2.0, 401)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    dx = x_edges[1] - x_edges[0]
    imp = np.zeros_like(x_centers)
    imp[200] = 1.0 / dx
    bin_edges = np.linspace(-2.0, 2.0, 41)
    flux_imp = float(np.sum(t1d.convolve_profile_gaussian_bins(x_edges, imp, bin_edges, 0.06)))
    err_flux = abs(flux_imp - 1.0)

    mu0, s0, s_psf = -0.35, 0.07, 0.05
    g = np.exp(-0.5 * ((x_centers - mu0) / s0) ** 2) / (np.sqrt(2.0 * np.pi) * s0)
    fine_bins = np.linspace(-2.0, 2.0, 801)
    fine_c = 0.5 * (fine_bins[:-1] + fine_bins[1:])
    conv = t1d.convolve_profile_gaussian_bins(x_edges, g, fine_bins, s_psf) / np.diff(fine_bins)
    mom = t1d.profile_spatial_moments(fine_c, conv, outward_sign=-1.0)
    err_mean = abs(float(mom["centroid"]) - mu0)
    err_std = abs(float(mom["std"]) / np.hypot(s0, s_psf) - 1.0)
    ok = err_flux < 1e-10 and err_mean < 1e-4 and err_std < 1e-3
    record(
        "6 PSF flux conservation & variance addition",
        ok,
        f"impulse flux err={err_flux:.2e}, mean err={err_mean:.2e}, std rel err={err_std:.2e}",
    )


def check_convergence(m, res: dict[str, np.ndarray], summary: dict[str, object]) -> None:
    """7. Grid & time-step convergence between test and default/stored run."""
    cmp_scale = "default" if summary.get("scale") == "test" else "test"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        sub_summary = m.run_reproduction(cmp_scale, tmp_path, make_plots=False)
        with np.load(tmp_path / "results.npz") as d_cmp:
            res_cmp = {k: d_cmp[k] for k in d_cmp.files}

    peak_diffs = []
    centroid_diffs = []
    for bname, _, _ in m.BANDS_TEV:
        p_def = float(np.max(res[f"prof_decelerating_{bname}"]))
        p_cmp = float(np.max(res_cmp[f"prof_decelerating_{bname}"]))
        peak_diffs.append(abs(p_cmp / p_def - 1.0))
        for side in ("east", "west"):
            c_def = float(summary["moments_deg"]["decelerating"][side][bname]["centroid"])
            c_cmp = float(sub_summary["moments_deg"]["decelerating"][side][bname]["centroid"])
            centroid_diffs.append(abs(c_cmp - c_def))

    max_peak = max(peak_diffs)
    max_cen = max(centroid_diffs)
    ok = max_peak < 4e-2 and max_cen < 1.5e-2
    record(
        f"7 grid & step convergence ({summary.get('scale')} vs {cmp_scale})",
        ok,
        f"max band peak diff={max_peak:.2%}, max centroid shift={max_cen:.4f} deg",
    )


def check_physical_benchmarks(m, summary: dict[str, object]) -> None:
    """8. Injection luminosity, inward energy shift, SED/radio consistency & L1495 ratio."""
    # Exact injection power normalization check.
    e_hi = np.geomspace(m.E_MIN_ERG, 1e4 * lr.TEV_TO_ERG, 2000)
    q_hi = lr.cutoff_power_law_injection(
        e_hi, m.GAMMA_E, m.E_CUT_NOMINAL_TEV * lr.TEV_TO_ERG, m.L_E_ERG_S, m.E_MIN_ERG
    )
    p_err = abs(float(trapezoid(e_hi * q_hi, e_hi)) / m.L_E_ERG_S - 1.0)

    # Energy-dependent inward shift under advection vs base-centered pure diffusion.
    mom = summary["moments_deg"]
    e_lo = abs(float(mom["decelerating"]["east"]["low"]["centroid"]))
    e_hi_c = abs(float(mom["decelerating"]["east"]["high"]["centroid"]))
    w_lo = abs(float(mom["decelerating"]["west"]["low"]["centroid"]))
    w_hi_c = abs(float(mom["decelerating"]["west"]["high"]["centroid"]))
    shift_e_pc = (e_lo - e_hi_c) * m.DEG_TO_PC
    shift_w_pc = (w_lo - w_hi_c) * m.DEG_TO_PC

    # Pure diffusion remains centered near the injection base (within 0.025 deg).
    diff_e_off = abs(
        abs(float(mom["pure_diffusion"]["east"]["high"]["centroid"])) - m.BASE_OFFSET_DEG["east"]
    )
    diff_w_off = abs(
        abs(float(mom["pure_diffusion"]["west"]["high"]["centroid"])) - m.BASE_OFFSET_DEG["west"]
    )

    # TeV IC SED order-unity consistency with Table S2 & radio upper limits satisfied.
    sed_b = summary["sed_benchmarks_tev_cm2_s"]
    e_s2_1tev = m.TABLE_S2["east"]["phi0"]
    w_s2_1tev = m.TABLE_S2["west"]["phi0"]
    ratio_e = sed_b["east_ic_1tev"] / e_s2_1tev
    ratio_w = sed_b["west_ic_1tev"] / w_s2_1tev
    radio_ok = (
        sed_b["east_11cm_syn"] < m.EFFELSBERG_11CM_UL_TEV_CM2_S["east"]
        and sed_b["west_11cm_syn"] < m.EFFELSBERG_11CM_UL_TEV_CM2_S["west"]
    )

    # L1495 scale-separation ratio at 100 TeV, 20 uG.
    r100 = float(summary["scale_separation_at_100tev_20uG"]["decel_syn_only"])

    ok = (
        p_err < 1e-3
        and shift_e_pc > 5.0
        and shift_w_pc > 3.0
        and diff_e_off < 0.025
        and diff_w_off < 0.025
        and 0.5 < ratio_e < 2.0
        and 0.5 < ratio_w < 2.0
        and radio_ok
        and 0.65 < r100 < 0.85
    )
    record(
        "8 physical benchmarks & L1495 diagnostic",
        ok,
        f"L_e err={p_err:.2e}; inward shift E={shift_e_pc:.1f} pc, W={shift_w_pc:.1f} pc; "
        f"1 TeV IC/S2 E={ratio_e:.2f}, W={ratio_w:.2f}; radio UL ok={radio_ok}; "
        f"2D/(t_syn v0^2)@100TeV={r100:.3f}",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify H.E.S.S. (2024) SS 433 reproduction.")
    add_output_argument(parser)
    out = output_directory(parser, __file__, parser.parse_args().out)
    start = time.perf_counter()

    m = importlib.import_module("main")
    with np.load(out / "results.npz") as data:
        res = {k: data[k] for k in data.files}
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))

    check_pure_advection_cooling()
    check_pure_diffusion_cooling()
    check_one_zone_and_break(res)
    check_radiative_closure()
    check_ledgers(summary)
    check_psf_projection()
    check_convergence(m, res, summary)
    check_physical_benchmarks(m, summary)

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
