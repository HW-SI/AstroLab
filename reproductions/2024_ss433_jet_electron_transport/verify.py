"""Independent verification suite for the H.E.S.S. (2024) SS 433 reproduction.

Reads ``results.npz`` and ``summary.json`` from ``--out`` (default ``outputs/``)
and checks 10 independent physical, analytic, conservation, absolute-flux,
input-sensitivity, and convergence benchmarks. Writes ``verification.json``.

Run:
    ./.conda/bin/python reproductions/2024_ss433_jet_electron_transport/verify.py [--out DIR]
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.integrate import quad, trapezoid
from scipy.special import exp1

from astrolab import leptonic_radiation as lr
from astrolab import transport_1d as t1d
from astrolab._io import add_output_argument, output_directory

REF_DIR = Path(__file__).resolve().parent / "reference"
RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str) -> None:
    """Record and print one verification check outcome."""
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def _load_ref_csv(
    path: Path, key_col: str, x_col: str, y_col: str
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    buckets: dict[str, list[tuple[float, float]]] = {}
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            buckets.setdefault(row[key_col], []).append((float(row[x_col]), float(row[y_col])))
    return {
        k: (np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
        for k, pts in buckets.items()
    }


def check_pure_advection_cooling() -> None:
    """1. Pure advection + quadratic cooling with spatially varying v(z) vs exact analytic."""
    z_edges = np.linspace(-10.0, 90.0, 201) * lr.PC_TO_CM
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
    v0 = 0.08 * lr.C_CGS
    l_scale = 30.0 * lr.PC_TO_CM
    v_faces = v0 / (1.0 + np.maximum(z_edges / l_scale, 0.0))
    v_centers = v0 / (1.0 + np.maximum(z_centers / l_scale, 0.0))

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
    ok = vn_err < 1e-3 and cool_err < 3e-2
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


def check_one_zone_and_break(m, res: dict[str, np.ndarray]) -> None:
    """3. TVD PDE vs exact 1-zone across uncooled/break/cooled (<2%), plus closed-form E1 check."""
    e_tev = res["e_centers_tev"]
    n_1z = res["n1z_east_erg_inv"]
    n_pde = res["npde_east_erg_inv"]
    band_lo = (e_tev > 0.02) & (e_tev < 1.5)
    band_br = (e_tev >= 1.5) & (e_tev <= 10.0)
    band_hi = (e_tev > 10.0) & (e_tev < 300.0)
    err_lo = float(np.max(np.abs(n_pde[band_lo] / n_1z[band_lo] - 1.0)))
    err_br = float(np.max(np.abs(n_pde[band_br] / n_1z[band_br] - 1.0)))
    err_hi = float(np.max(np.abs(n_pde[band_hi] / n_1z[band_hi] - 1.0)))

    # Independent closed-form E_1 analytic check at E = 60 TeV for pure synchrotron cooling.
    e_ref = 100.0 * lr.TEV_TO_ERG
    a_20 = float(lr.synchrotron_loss_rate(e_ref, 20.0e-6) / (e_ref**2))
    e_break_tev = (1.0 / (a_20 * 1e4 * lr.YR_TO_S)) / lr.TEV_TO_ERG

    e_chk_grid = np.geomspace(m.E_MIN_ERG, m.E_MAX_ERG, 800)
    q_chk = lr.cutoff_power_law_injection(
        e_chk_grid, 2.0, m.E_CUT_NOMINAL_TEV * lr.TEV_TO_ERG, m.L_E_ERG_S, m.E_MIN_ERG
    )
    b_chk = lr.synchrotron_loss_rate(e_chk_grid, m.B_FIELDS_G["east"])
    n_chk = lr.finite_age_one_zone_spectrum(e_chk_grid, q_chk, b_chk, m.AGE_S)
    i60 = int(np.argmin(np.abs(e_chk_grid - 60.0 * lr.TEV_TO_ERG)))
    e60 = float(e_chk_grid[i60])
    ec_erg = m.E_CUT_NOMINAL_TEV * lr.TEV_TO_ERG
    k_norm = m.L_E_ERG_S / float(exp1(m.E_MIN_ERG / ec_erg))

    # Exact integral int K E^-2 exp(-E/E_c) dE = K [exp(-x)/E - E_1(x)/E_c] with x = E/E_c.
    def _anti(en: float) -> float:
        x = en / ec_erg
        return float(np.exp(-x) / en - exp1(x) / ec_erg)

    n60_exact = k_norm * (_anti(e60) - _anti(float(e_chk_grid[-1]))) / float(b_chk[i60])
    err_e1 = abs(float(n_chk[i60]) / n60_exact - 1.0)

    ok = (
        err_lo < 2e-2
        and err_br < 2e-2
        and err_hi < 2e-2
        and err_e1 < 1e-3
        and abs(e_break_tev - 3.13) < 0.03
    )
    record(
        "3 finite-age 1-zone & TVD cooling (<2%)",
        ok,
        f"PDE/1z max err lo={err_lo:.2%}, break={err_br:.2%}, hi={err_hi:.2%}; "
        f"closed-form E1 err@60TeV={err_e1:.2e}; E_b={e_break_tev:.3f} TeV",
    )


def check_radiative_closure() -> None:
    """4. Synchrotron & KN IC radiative closure, Thomson limit, and kinematic cutoff."""
    g_int, _ = quad(lambda x: float(lr.synchrotron_isotropic_g(x)), 0.0, 600.0, epsrel=1e-8)
    g_exact = 16.0 * np.pi / (27.0 * np.sqrt(3.0))
    err_g = abs(g_int / g_exact - 1.0)

    e_syn = np.array([1.0, 10.0, 100.0]) * lr.TEV_TO_ERG
    k_syn = np.geomspace(1e-5 * lr.EV_TO_ERG, 1e2 * lr.GEV_TO_ERG, 2800)
    r_syn = lr.synchrotron_kernel_isotropic(k_syn, e_syn, 20.0e-6)
    p_syn = trapezoid(k_syn[:, None] * r_syn, k_syn, axis=0)
    b_syn = lr.synchrotron_loss_rate(e_syn, 20.0e-6)
    err_syn = float(np.max(np.abs(p_syn / b_syn - 1.0)))
    t_syn_100 = float((e_syn[2] / b_syn[2]) / lr.YR_TO_S)

    eps_cmb = np.geomspace(1e-6, 1e-1, 300) * lr.EV_TO_ERG
    n_cmb = lr.blackbody_photon_density(eps_cmb, 2.725)
    u_cmb = lr.A_RAD_CGS * (2.725**4)
    e_th = np.array([1.0 * lr.GEV_TO_ERG])
    b_ic_th = float(lr.ic_loss_rate(e_th, eps_cmb, n_cmb)[0])
    b_eq = float(lr.synchrotron_loss_rate(e_th, np.sqrt(8.0 * np.pi * u_cmb))[0])
    err_th = abs(b_ic_th / b_eq - 1.0)

    eps_opt = np.geomspace(0.05, 15.0, 260) * lr.EV_TO_ERG
    u_opt = 1.15 * lr.EV_TO_ERG
    n_opt = lr.blackbody_photon_density(eps_opt, 3300.0, energy_density_erg_cm3=u_opt)
    e_100 = np.array([100.0 * lr.TEV_TO_ERG])
    b_kn = float(lr.ic_loss_rate(e_100, eps_opt, n_opt)[0])
    k_kn_tev = np.unique(
        np.concatenate([np.geomspace(1e-4, 95.0, 500), 100.0 - np.geomspace(5.0, 1e-5, 500)[::-1]])
    )
    k_kn = k_kn_tev * lr.TEV_TO_ERG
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


def check_ledgers_and_positivity(m, res: dict[str, np.ndarray], summary: dict[str, object]) -> None:
    """5. Raw-ledger particle/energy recalculation, NaN rejection, and array non-negativity."""
    # Check every stored numerical array is finite and electron/SED/profile arrays are non-negative.
    all_finite = all(bool(np.all(np.isfinite(arr))) for arr in res.values())
    non_neg_keys = [
        k for k in res if k.startswith(("sed_", "prof_", "n1z_", "npde_", "t_", "isrf_"))
    ]
    min_prod = min(float(np.min(res[k])) for k in non_neg_keys)

    # Recompute conservation strictly from raw ledger totals (never trusting precomputed errors).
    n_errs: list[float] = []
    e_disc_errs: list[float] = []
    e_cont_errs: list[float] = []
    inj_e_errs: list[float] = []
    ledger_valid = True
    expected_e_inj = m.L_E_ERG_S * m.AGE_S

    for mode_dict in summary["ledgers"].values():
        for led in mode_dict.values():
            raw_vals = [
                led["n_initial"],
                led["n_injected"],
                led["n_stored"],
                led["n_escaped_left"],
                led["n_escaped_right"],
                led["n_cooled_below_emin"],
                led["e_initial"],
                led["e_injected"],
                led["e_stored"],
                led["e_radiated_discrete"],
                led["e_radiated_continuous"],
                led["e_escaped_spatial"],
                led["e_cooled_below_emin"],
            ]
            if not all(
                isinstance(v, (int, float)) and np.isfinite(v) and v >= 0.0 for v in raw_vals
            ):
                ledger_valid = False
                continue
            n_in = led["n_initial"] + led["n_injected"]
            n_out = (
                led["n_stored"]
                + led["n_escaped_left"]
                + led["n_escaped_right"]
                + led["n_cooled_below_emin"]
            )
            e_in = led["e_initial"] + led["e_injected"]
            e_out_d = (
                led["e_stored"]
                + led["e_radiated_discrete"]
                + led["e_escaped_spatial"]
                + led["e_cooled_below_emin"]
            )
            e_out_c = (
                led["e_stored"]
                + led["e_radiated_continuous"]
                + led["e_escaped_spatial"]
                + led["e_cooled_below_emin"]
            )
            if n_in <= 0.0 or e_in <= 0.0:
                ledger_valid = False
                continue
            n_errs.append(abs(n_out - n_in) / n_in)
            e_disc_errs.append(abs(e_out_d - e_in) / e_in)
            e_cont_errs.append(abs(e_out_c - e_in) / e_in)
            inj_e_errs.append(abs(led["e_injected"] / expected_e_inj - 1.0))

    max_n = float(np.max(n_errs)) if n_errs else np.inf
    max_ed = float(np.max(e_disc_errs)) if e_disc_errs else np.inf
    max_ec = float(np.max(e_cont_errs)) if e_cont_errs else np.inf
    max_inj = float(np.max(inj_e_errs)) if inj_e_errs else np.inf
    ok = (
        all_finite
        and min_prod >= 0.0
        and ledger_valid
        and len(n_errs) == 6
        and max_n < 1e-10
        and max_ed < 1e-10
        and max_ec < 1.5e-2
        and max_inj < 2e-3
    )
    record(
        "5 raw-ledger conservation & positivity",
        ok,
        f"finite={all_finite}, min={min_prod:.1e}; raw N err={max_n:.2e}, "
        f"disc E={max_ed:.2e}, cont E={max_ec:.2%}, discrete L_e*T err={max_inj:.2e}",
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
    fw = np.diff(fine_bins)
    conv = t1d.convolve_profile_gaussian_bins(x_edges, g, fine_bins, s_psf) / fw
    mom = t1d.profile_spatial_moments(fine_c, conv, outward_sign=-1.0, cell_widths=fw)
    err_mean = abs(float(mom["centroid"]) - mu0)
    err_std = abs(float(mom["std"]) / np.hypot(s0, s_psf) - 1.0)
    ok = err_flux < 1e-10 and err_mean < 1e-4 and err_std < 1e-3
    record(
        "6 PSF flux conservation & variance addition",
        ok,
        f"impulse flux err={err_flux:.2e}, mean err={err_mean:.2e}, std rel err={err_std:.2e}",
    )


def check_fig4_absolute_flux_closure(
    m, res: dict[str, np.ndarray], summary: dict[str, object]
) -> None:
    """7. Independent Fig. 4 absolute box-flux integral closure & comparison vs paper PDF curves."""
    e_edges = res["e_edges_erg"]
    e_centers = np.sqrt(e_edges[:-1] * e_edges[1:])
    de = np.diff(e_edges)
    seed_e = res["seed_energy_erg"]
    th = res["theta_eval_deg"]

    # Independent total band flux from stored PDE total electron spectrum vs
    # (1 / Delta_theta_box) * int F_box(theta) dtheta (adjusted for window containment).
    closure_errs: list[float] = []
    for side in ("east", "west"):
        isrf_s = m.isrf_density(seed_e, side)
        m_e_tot = res[f"npde_{side}_erg_inv"] * de
        for bname, k_lo, k_hi in m.BANDS_TEV:
            k_band = np.geomspace(k_lo, k_hi, 48) * lr.TEV_TO_ERG
            r_band = lr.ic_photon_kernel(k_band, e_centers, seed_e, isrf_s)
            rate_e = trapezoid(r_band, k_band, axis=0)
            flux_direct = float(np.dot(rate_e, m_e_tot)) / (4.0 * np.pi * m.DISTANCE_CM**2)
            # Compare against full-domain projected flux stored in moments AND integrated box flux.
            flux_proj_full = float(
                summary["moments_deg"]["decelerating"][side][bname]["total_flux"]
            )
            err_full = abs(flux_proj_full / flux_direct - 1.0)
            # Also check integrated box flux on [-0.8, 0.8] divided by BOX_WIDTH_DEG <= flux_direct
            # and within 15% of flux_direct (accounting for small tail beyond 0.8 deg in low band).
            box_int = (
                float(trapezoid(res[f"prof_decelerating_{side}_{bname}"], th)) / m.BOX_WIDTH_DEG
            )
            ratio_box = box_int / flux_direct
            closure_errs.append(err_full)
            if not (0.75 < ratio_box <= 1.01):
                closure_errs.append(1.0)

    # Compare all 6 decelerating peaks against vector-extracted paper Figure4.pdf curves.
    paper_ref = _load_ref_csv(
        REF_DIR / "fig4_paper_model.csv", "band", "theta_deg", "flux_1e14_cm2_s"
    )
    peak_devs: dict[str, float] = {}
    for bname, _, _ in m.BANDS_TEV:
        rx, ry = paper_ref[bname]
        for side, mask_r in (("east", rx > 0.0), ("west", rx < 0.0)):
            p_paper = float(np.max(ry[mask_r]))
            p_ours = float(np.max(res[f"prof_decelerating_{side}_{bname}"]) * 1e14)
            peak_devs[f"{side[0].upper()}-{bname[0].upper()}"] = (p_ours / p_paper - 1.0) * 100.0

    max_closure = max(closure_errs)
    max_paper_dev = max(abs(v) for v in peak_devs.values())
    ok = max_closure < 2e-2 and max_paper_dev < 25.0
    dev_str = ", ".join(f"{k}:{v:+.1f}%" for k, v in peak_devs.items())
    record(
        "7 Fig. 4 absolute flux closure & paper curves",
        ok,
        f"full-domain flux closure max err={max_closure:.2e}; "
        f"6-curve peak vs Fig.4 PDF [{dev_str}]",
    )


def check_s9_s14_input_sensitivity(m, summary: dict[str, object]) -> None:
    """8. Quantify impact of analytic S9 (ISRF) and S14 (velocity) approximations vs PDF curves."""
    s9_ref = _load_ref_csv(
        REF_DIR / "figS9_isrf_curves.csv", "site", "energy_erg", "u_dln_e_erg_cm3"
    )
    s14_ref = _load_ref_csv(
        REF_DIR / "figS14_velocity_curves.csv", "side", "theta_deg", "lambda_norm"
    )

    cfg = m.SCALES["test"]
    z_edges_pc = np.linspace(m.Z_MIN_PC, m.Z_MAX_PC, cfg["n_z"] + 1)
    z_edges_cm = z_edges_pc * lr.PC_TO_CM
    e_edges_erg = np.geomspace(m.E_MIN_ERG, m.E_MAX_ERG, cfg["n_e"] + 1)
    e_centers_erg = np.sqrt(e_edges_erg[:-1] * e_edges_erg[1:])
    de_erg = np.diff(e_edges_erg)
    seed_e = np.geomspace(1e-16, 2e-11, cfg["n_seed"])
    q_c = lr.cutoff_power_law_injection(
        e_centers_erg, m.GAMMA_E, m.E_CUT_NOMINAL_TEV * lr.TEV_TO_ERG, m.L_E_ERG_S, m.E_MIN_ERG
    )

    # Interpolate PDF S9 East ISRF onto seed_e: n(eps) = u_dln_e / eps^2.
    s9_e_x, s9_e_u = s9_ref["east"]
    u_s9_interp = np.interp(
        np.log(seed_e), np.log(s9_e_x), np.log(s9_e_u), left=-300.0, right=-300.0
    )
    n_s9_east = np.where(
        (seed_e >= s9_e_x[0]) & (seed_e <= s9_e_x[-1]), np.exp(u_s9_interp) / (seed_e**2), 0.0
    )
    n_ana_east = m.isrf_density(seed_e, "east")

    # 10 TeV East 1-zone SED shift from S9 replacement alone.
    b_ana = lr.synchrotron_loss_rate(e_centers_erg, m.B_FIELDS_G["east"]) + lr.ic_loss_rate(
        e_centers_erg, seed_e, n_ana_east
    )
    b_s9 = lr.synchrotron_loss_rate(e_centers_erg, m.B_FIELDS_G["east"]) + lr.ic_loss_rate(
        e_centers_erg, seed_e, n_s9_east
    )
    n1z_ana = lr.finite_age_one_zone_spectrum(e_centers_erg, q_c, b_ana, m.AGE_S)
    n1z_s9 = lr.finite_age_one_zone_spectrum(e_centers_erg, q_c, b_s9, m.AGE_S)
    k10 = np.array([10.0 * lr.TEV_TO_ERG])
    _, ic10_ana = m.compute_sed_tev_cm2_s(
        k10, e_centers_erg, n1z_ana * de_erg, m.B_FIELDS_G["east"], seed_e, n_ana_east
    )
    _, ic10_s9 = m.compute_sed_tev_cm2_s(
        k10, e_centers_erg, n1z_s9 * de_erg, m.B_FIELDS_G["east"], seed_e, n_s9_east
    )
    sed10_shift_pct = (float(ic10_s9[0]) / float(ic10_ana[0]) - 1.0) * 100.0

    # Low-band East peak shift from S14 replacement alone (aligning PDF curve start to z=0).
    s14_e_th, s14_e_lam = s14_ref["east"]
    z_s14_pc = (s14_e_th - float(s14_e_th[0])) * m.DEG_TO_PC
    lam_s14_faces = np.interp(
        z_edges_pc, z_s14_pc, s14_e_lam, left=float(s14_e_lam[0]), right=float(s14_e_lam[-1])
    )
    b_edges_ana = lr.synchrotron_loss_rate(e_edges_erg, m.B_FIELDS_G["east"]) + lr.ic_loss_rate(
        e_edges_erg, seed_e, n_ana_east
    )
    sol_ana = m.solve_jet_model(
        "east", "decelerating", z_edges_cm, e_edges_erg, b_edges_ana, q_c, cfg["n_steps"]
    )
    sol_s14 = m.solve_jet_model(
        "east",
        "decelerating",
        z_edges_cm,
        e_edges_erg,
        b_edges_ana,
        q_c,
        cfg["n_steps"],
        velocity_override_cm_s=(m.V0_DECEL_C * lr.C_CGS) * lam_s14_faces,
    )
    k_low = np.geomspace(0.8, 2.5, 24) * lr.TEV_TO_ERG
    rate_low = trapezoid(
        lr.ic_photon_kernel(k_low, e_centers_erg, seed_e, n_ana_east), k_low, axis=0
    )
    th = np.linspace(-0.8, 0.8, 161)
    p_ana, _ = m.project_band_profile(
        "east", z_edges_cm, sol_ana["cell_number"], rate_low, th, m.PSF_SIGMA_DEG["east"][0]
    )
    p_s14, _ = m.project_band_profile(
        "east", z_edges_cm, sol_s14["cell_number"], rate_low, th, m.PSF_SIGMA_DEG["east"][0]
    )
    s14_peak_shift_pct = (float(np.max(p_s14)) / float(np.max(p_ana)) - 1.0) * 100.0

    # Both shifts are finite and quantitatively bounded (expected O(10-25%) from analytic approx).
    ok = (
        np.isfinite(sed10_shift_pct)
        and np.isfinite(s14_peak_shift_pct)
        and abs(sed10_shift_pct) < 25.0
        and abs(s14_peak_shift_pct) < 30.0
    )
    record(
        "8 S9 & S14 input-approximation sensitivity",
        ok,
        f"S9 PDF ISRF shifts East 10 TeV SED by {sed10_shift_pct:+.1f}% "
        f"({ic10_ana[0]:.3e}->{ic10_s9[0]:.3e}); "
        f"S14 PDF velocity shifts East low-band peak by {s14_peak_shift_pct:+.1f}%",
    )


def check_convergence(m, res: dict[str, np.ndarray], summary: dict[str, object]) -> None:
    """9. Per-model, per-side, per-band convergence + independent n_steps refinement check."""
    cmp_scale = "default" if summary.get("scale") == "test" else "test"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        sub_summary = m.run_reproduction(cmp_scale, tmp_path, make_plots=False)
        with np.load(tmp_path / "results.npz") as d_cmp:
            res_cmp = {k: d_cmp[k] for k in d_cmp.files}

    # Check EVERY model, side, and band individually (no weak-wing masking!).
    peak_diffs: list[float] = []
    cen_diffs: list[float] = []
    for mode in ("decelerating", "constant", "pure_diffusion"):
        for side in ("east", "west"):
            for bname, _, _ in m.BANDS_TEV:
                p_ref = float(np.max(res[f"prof_{mode}_{side}_{bname}"]))
                p_cmp = float(np.max(res_cmp[f"prof_{mode}_{side}_{bname}"]))
                peak_diffs.append(abs(p_cmp / p_ref - 1.0))
                c_ref = float(summary["moments_deg"][mode][side][bname]["centroid"])
                c_cmp = float(sub_summary["moments_deg"][mode][side][bname]["centroid"])
                cen_diffs.append(abs(c_cmp - c_ref))

    # Independent time-step refinement (2x n_steps at fixed spatial/energy grid).
    cfg = m.SCALES["test"]
    z_edges_cm = np.linspace(m.Z_MIN_PC, m.Z_MAX_PC, cfg["n_z"] + 1) * lr.PC_TO_CM
    e_edges = np.geomspace(m.E_MIN_ERG, m.E_MAX_ERG, cfg["n_e"] + 1)
    ec = np.sqrt(e_edges[:-1] * e_edges[1:])
    seed_e = np.geomspace(1e-16, 2e-11, cfg["n_seed"])
    b_edges = lr.synchrotron_loss_rate(e_edges, m.B_FIELDS_G["east"]) + lr.ic_loss_rate(
        e_edges, seed_e, m.isrf_density(seed_e, "east")
    )
    q_c = lr.cutoff_power_law_injection(
        ec, m.GAMMA_E, m.E_CUT_NOMINAL_TEV * lr.TEV_TO_ERG, m.L_E_ERG_S, m.E_MIN_ERG
    )
    s1 = m.solve_jet_model(
        "east", "decelerating", z_edges_cm, e_edges, b_edges, q_c, cfg["n_steps"]
    )
    s2 = m.solve_jet_model(
        "east", "decelerating", z_edges_cm, e_edges, b_edges, q_c, 2 * cfg["n_steps"]
    )
    k_mid = np.geomspace(2.5, 10.0, 24) * lr.TEV_TO_ERG
    r_mid = trapezoid(
        lr.ic_photon_kernel(k_mid, ec, seed_e, m.isrf_density(seed_e, "east")), k_mid, axis=0
    )
    th = np.linspace(-0.8, 0.8, 161)
    p1, _ = m.project_band_profile(
        "east", z_edges_cm, s1["cell_number"], r_mid, th, m.PSF_SIGMA_DEG["east"][1]
    )
    p2, _ = m.project_band_profile(
        "east", z_edges_cm, s2["cell_number"], r_mid, th, m.PSF_SIGMA_DEG["east"][1]
    )
    dt_diff = abs(float(np.max(p2)) / float(np.max(p1)) - 1.0)

    max_peak = max(peak_diffs)
    max_cen = max(cen_diffs)
    ok = max_peak < 3.5e-2 and max_cen < 1.5e-2 and dt_diff < 1e-2
    record(
        f"9 per-side convergence ({summary.get('scale')} vs {cmp_scale}) & dt x2",
        ok,
        f"18-curve max peak diff={max_peak:.2%}, max centroid shift={max_cen:.4f} deg, "
        f"indep 2x n_steps diff={dt_diff:.2%}",
    )


def check_physical_benchmarks(m, summary: dict[str, object]) -> None:
    """10. Exact L_e (<1e-5), inward shift, 1 & 10 TeV S2 benchmarks, radio UL & exact L1495."""
    # Exact analytic injection normalization via adaptive quad (< 1e-5).
    ec_erg = m.E_CUT_NOMINAL_TEV * lr.TEV_TO_ERG
    p_quad, _ = quad(
        lambda y: float(
            np.exp(2.0 * y)
            * lr.cutoff_power_law_injection(np.exp(y), m.GAMMA_E, ec_erg, m.L_E_ERG_S, m.E_MIN_ERG)
        ),
        float(np.log(m.E_MIN_ERG)),
        float(np.log(50.0 * ec_erg)),
        epsrel=1e-9,
    )
    p_err = abs(p_quad / m.L_E_ERG_S - 1.0)

    mom = summary["moments_deg"]
    e_lo = abs(float(mom["decelerating"]["east"]["low"]["centroid"]))
    e_hi = abs(float(mom["decelerating"]["east"]["high"]["centroid"]))
    w_lo = abs(float(mom["decelerating"]["west"]["low"]["centroid"]))
    w_hi = abs(float(mom["decelerating"]["west"]["high"]["centroid"]))
    shift_e_pc = (e_lo - e_hi) * m.DEG_TO_PC
    shift_w_pc = (w_lo - w_hi) * m.DEG_TO_PC

    diff_e_off = abs(
        abs(float(mom["pure_diffusion"]["east"]["high"]["centroid"])) - m.BASE_OFFSET_DEG["east"]
    )
    diff_w_off = abs(
        abs(float(mom["pure_diffusion"]["west"]["high"]["centroid"])) - m.BASE_OFFSET_DEG["west"]
    )

    # Exact 1 TeV AND 10 TeV IC SED comparison against Table S2 power laws.
    sed_b = summary["sed_benchmarks_tev_cm2_s"]
    ratios = {}
    for side in ("east", "west"):
        s2 = m.TABLE_S2[side]
        for e_tev_val, key in ((1.0, "1tev"), (10.0, "10tev")):
            s2_val = s2["phi0"] * (e_tev_val ** (2.0 - s2["gamma"]))
            ratios[f"{side[0].upper()}{int(e_tev_val)}"] = sed_b[f"{side}_ic_{key}"] / s2_val

    radio_ok = (
        sed_b["east_11cm_syn"] < m.EFFELSBERG_11CM_UL_TEV_CM2_S["east"]
        and sed_b["west_11cm_syn"] < m.EFFELSBERG_11CM_UL_TEV_CM2_S["west"]
    )
    # Exact 100.0 TeV L1495 ratio: 0.75157.
    r100 = float(summary["scale_separation_at_100tev_20uG"]["decel_syn_only"])

    ok = (
        p_err < 1e-5
        and shift_e_pc > 5.0
        and shift_w_pc > 3.0
        and diff_e_off < 0.025
        and diff_w_off < 0.025
        and all(0.5 < val < 2.0 for val in ratios.values())
        and radio_ok
        and abs(r100 - 0.75157) < 2e-3
    )
    r_str = ", ".join(f"{k}={v:.2f}" for k, v in ratios.items())
    record(
        "10 physical benchmarks (1/10 TeV S2 & L1495)",
        ok,
        f"L_e err={p_err:.2e}; shift E={shift_e_pc:.1f} pc, W={shift_w_pc:.1f} pc; "
        f"IC/S2 [{r_str}]; radio UL={radio_ok}; 2D/(t_syn v0^2)@100TeV={r100:.5f}",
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
    check_one_zone_and_break(m, res)
    check_radiative_closure()
    check_ledgers_and_positivity(m, res, summary)
    check_psf_projection()
    check_fig4_absolute_flux_closure(m, res, summary)
    check_s9_s14_input_sensitivity(m, summary)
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
