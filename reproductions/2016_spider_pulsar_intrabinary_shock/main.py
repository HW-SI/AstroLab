"""Independent reproduction of Romani & Sanchez (2016) + Roberts et al. (2014).

Intra-Binary Shock (IBS) Geometry, Relativistic MHD Jumps, Synchrotron X-Ray
Skymaps, Real Spider-Pulsar X-Ray Light Curves, 3D Roche-Lobe Companion Heating,
Optical Asymmetry, Evaporation Mass-Loss Budget, and Shock-Flux Scalings.

Inputs (observational X-ray data only; benchmark model curve is NOT read here)
------------------------------------------------------------------------------
- ``reference/j1959_xmm_xray.csv``: 15-bin XMM-Newton X-ray light curve of BW PSR J1959+2048.
- ``reference/j2129_xmm_xray.csv``: 79-bin XMM-Newton X-ray light curve of RB PSR J2129-0429.
- ``reference/j2215_chandra_xray.csv``: 17-bin Chandra ACIS X-ray light curve of RB PSR J2215+5135.

Outputs
-------
- ``outputs/summary.json``: Structured quantitative diagnostics, fit metrics, and physical budgets.
- ``outputs/results.npz``: Compact (< 1 MiB) arrays consumed by ``figures.py`` and ``verify.py``.

Command
-------
    .conda/bin/python reproductions/2016_spider_pulsar_intrabinary_shock/main.py --scale default
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import nnls

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from astrolab._io import add_output_argument, output_directory  # noqa: E402
from astrolab.intrabinary_shock import (  # noqa: E402
    C_CGS,
    bogovalov_tangential_gamma,
    crw96_asymptotic_angle,
    crw96_shock_curve,
    crw96_stagnation_radius,
    equatorial_wind_factor,
    ibs_surface_mesh,
    ibs_synchrotron_skymap,
    ibs_xray_light_curve,
    komissarov_lyutikov_jump,
    post_shock_magnetic_field_g,
    roberts_shock_flux_proxy,
    synchrotron_cooling_exact_cgs,
    synchrotron_cooling_scales,
)
from astrolab.irradiated_companion import (  # noqa: E402
    binary_mass_function_msun,
    companion_dipole_channeling_field_g,
    companion_evaporation_budget,
    direct_heating_temperature_map,
    eggleton_roche_radius,
    ibs_heating_temperature_map,
    measure_optical_max_phase_shift,
    roche_l1_distance_from_companion,
    roche_lobe_surface_mesh,
    synthesize_companion_light_curves,
)

HERE = Path(__file__).resolve().parent
REF_DIR = HERE / "reference"

SCALES: dict[str, dict[str, int]] = {
    "test": {
        "n_theta_ibs": 28,
        "n_phi_ibs": 36,
        "n_phase": 96,
        "n_inc": 37,
        "n_theta_comp": 18,
        "n_phi_comp": 30,
        "n_vrel_scan": 9,
    },
    "default": {
        "n_theta_ibs": 44,
        "n_phi_ibs": 60,
        "n_phase": 160,
        "n_inc": 61,
        "n_theta_comp": 26,
        "n_phi_comp": 44,
        "n_vrel_scan": 13,
    },
    "paper": {
        "n_theta_ibs": 64,
        "n_phi_ibs": 84,
        "n_phase": 240,
        "n_inc": 91,
        "n_theta_comp": 32,
        "n_phi_comp": 56,
        "n_vrel_scan": 17,
    },
}

# Verified PSR J2215+5135 timing & binary parameters (Romani & Sanchez 2016 Sec. 4-5, Table 1)
J2215_PB_S = 4.14015 * 3600.0
J2215_X_LT_S = 0.468141433
J2215_EDOT_ERG_S = 7.4e34
J2215_PSPIN_S = 2.61e-3
J2215_Q_RS16 = 5.94  # Reproduces RS16 Sec. 5 v_orb=411 km/s, v_W=115 km/s, a=9.74e10 cm
J2215_MC_MSUN = 0.23
J2215_DIST_KPC = 3.0


def _load_xray_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load observational X-ray phase, rate, and symmetric finite positive uncertainty."""
    phases: list[float] = []
    rates: list[float] = []
    errs: list[float] = []
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            phases.append(float(row["phase"]))
            if "rate_cnts_ks" in row:
                rates.append(float(row["rate_cnts_ks"]))
                # Use unclipped lower Poisson error (brightest upper bar hits plot frame)
                errs.append(float(row["err_lo"]))
            else:
                rates.append(float(row["rate"]))
                errs.append(float(row["err"]))
    ph = np.asarray(phases, dtype=float)
    rt = np.asarray(rates, dtype=float)
    er = np.asarray(errs, dtype=float)
    if not (
        ph.size > 0
        and np.all(np.isfinite(ph))
        and np.all(np.isfinite(rt))
        and np.all(np.isfinite(er))
        and np.all(er > 0.0)
    ):
        raise ValueError(f"Invalid data in {path}")
    return ph, rt, er


def _find_two_peaks_periodic(phases: np.ndarray, flux: np.ndarray) -> tuple[float, float, float]:
    """Locate primary peak, secondary peak (separated by >= 0.12 in phase), and ratio."""
    ph = np.asarray(phases, dtype=float) % 1.0
    fl = np.asarray(flux, dtype=float)
    if fl.size == 0 or float(np.ptp(fl)) <= 1.0e-12:
        raise ValueError("Light curve is flat; orbital peaks are undefined.")
    n = fl.size
    is_local = np.zeros(n, dtype=bool)
    for k in range(n):
        if fl[k] >= fl[(k - 1) % n] and fl[k] > fl[(k + 1) % n]:
            is_local[k] = True
    cand = np.where(is_local)[0]
    if cand.size == 0:
        idx1 = int(np.argmax(fl))
        return float(ph[idx1]), float(ph[idx1]), 1.0
    order = cand[np.argsort(fl[cand])[::-1]]
    idx1 = int(order[0])
    p1 = float(ph[idx1])
    f1 = float(fl[idx1])
    p2 = p1
    f2 = 0.0
    for idx in order[1:]:
        dp = abs(((float(ph[idx]) - p1 + 0.5) % 1.0) - 0.5)
        if dp >= 0.12:
            p2 = float(ph[idx])
            f2 = float(fl[idx])
            break
    return p1, p2, (f2 / f1 if f1 > 0.0 else 0.0)


def _solve_l_heat_for_tday(
    comp_mesh: Any,
    t_night_k: float,
    target_t_day_k: float,
    a_cm: float,
    *,
    ibs_mesh: Any | None = None,
    reprocess_mode: str = "prompt_beamed",
    wind_power: int = 2,
) -> tuple[float, Any]:
    """Solve for ``L_H`` (erg/s) giving exact flux-weighted ``T_day = target_t_day_k``.

    Exploits the exact linearity ``T_eff^4(L_H) = T_base^4 + L_H * f_unit`` so the 3D
    visibility/heating kernel is evaluated once at a reference luminosity, inverted in
    closed form to machine precision, and confirmed with one final call at ``L_best``.
    """
    l_ref = 1.0e35
    if ibs_mesh is None:
        res_ref = direct_heating_temperature_map(
            comp_mesh, t_night_k, l_ref, a_cm, wind_power=wind_power
        )
    else:
        res_ref = ibs_heating_temperature_map(
            comp_mesh, ibs_mesh, t_night_k, l_ref, a_cm, reprocess_mode=reprocess_mode
        )
    t_base4 = res_ref.t_base_k**4
    f_unit = np.maximum(res_ref.t_eff_k**4 - t_base4, 0.0) / l_ref
    w_day = np.maximum(-comp_mesh.normals[..., 0], 0.0) * comp_mesh.area
    w_sum = float(np.sum(w_day))
    num = (target_t_day_k**4) * w_sum - float(np.sum(t_base4 * w_day))
    den = float(np.sum(f_unit * w_day))
    if num <= 0.0 or den <= 0.0:
        raise ValueError("Cannot solve for positive L_H at requested target_t_day_k.")
    l_best = num / den
    if ibs_mesh is None:
        res_best = direct_heating_temperature_map(
            comp_mesh, t_night_k, l_best, a_cm, wind_power=wind_power
        )
    else:
        res_best = ibs_heating_temperature_map(
            comp_mesh, ibs_mesh, t_night_k, l_best, a_cm, reprocess_mode=reprocess_mode
        )
    return l_best, res_best


def run_simulation(scale: str, out_dir: Path) -> None:
    t_start = time.perf_counter()
    cfg = SCALES[scale]
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_data: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # Section A: CRW96 Exact vs. RS16 Approximation, MHD Jump, & Cooling
    # ------------------------------------------------------------------
    beta_geom = np.array([0.05, 0.1, 0.3, 0.5, 1.0, 3.0, 10.0], dtype=float)
    n_curve = 140
    geom_summary: dict[str, Any] = {}
    crw_x_exact = np.zeros((beta_geom.size, n_curve), dtype=float)
    crw_y_exact = np.zeros((beta_geom.size, n_curve), dtype=float)
    crw_x_approx = np.zeros((beta_geom.size, n_curve), dtype=float)
    crw_y_approx = np.zeros((beta_geom.size, n_curve), dtype=float)

    for idx_b, b_val in enumerate(beta_geom):
        p_ex = crw96_shock_curve(float(b_val), n_theta=n_curve, max_theta_frac=0.92, method="exact")
        p_ap = crw96_shock_curve(
            float(b_val), n_theta=n_curve, max_theta_frac=0.92, method="rs16_approx"
        )
        xe = p_ex.radius_over_d * np.cos(p_ex.theta_rad)
        ye = p_ex.radius_over_d * np.sin(p_ex.theta_rad)
        crw_x_exact[idx_b] = xe
        crw_y_exact[idx_b] = ye
        if b_val <= 1.0:
            r_ap_interp = np.interp(p_ex.theta1_rad, p_ap.theta1_rad, p_ap.radius_over_d)
            th_ap_interp = np.interp(p_ex.theta1_rad, p_ap.theta1_rad, p_ap.theta_rad)
        else:
            r_ap_interp = np.interp(p_ex.theta_rad, p_ap.theta_rad, p_ap.radius_over_d)
            th_ap_interp = p_ex.theta_rad
        crw_x_approx[idx_b] = r_ap_interp * np.cos(th_ap_interp)
        crw_y_approx[idx_b] = r_ap_interp * np.sin(th_ap_interp)
        inner = p_ex.radius_over_d <= 2.0
        rel_err_inner = float(
            np.max(
                np.abs(r_ap_interp[inner] - p_ex.radius_over_d[inner]) / p_ex.radius_over_d[inner]
            )
        )
        rel_err_full = float(np.max(np.abs(r_ap_interp - p_ex.radius_over_d) / p_ex.radius_over_d))
        geom_summary[f"beta_{b_val:g}"] = {
            "beta": float(b_val),
            "r0_over_d": float(crw96_stagnation_radius(float(b_val))),
            "theta_inf_deg": float(np.rad2deg(crw96_asymptotic_angle(float(b_val)))),
            "approx_max_rel_err_inner": rel_err_inner,
            "approx_max_rel_err_full": rel_err_full,
        }

    npz_data["crw_beta_grid"] = beta_geom
    npz_data["crw_x_exact"] = crw_x_exact
    npz_data["crw_y_exact"] = crw_y_exact
    npz_data["crw_x_approx"] = crw_x_approx
    npz_data["crw_y_approx"] = crw_y_approx

    # 2D orbital-plane clockwise sweep-back spirals for beta=0.5 across v_Rel in [0.28, 1, 3, inf]
    vrel_slices = np.array([0.28, 1.0, 3.0, 1.0e6], dtype=float)
    n_sp = 80
    spiral_x = np.zeros((vrel_slices.size, 2 * n_sp), dtype=float)
    spiral_y = np.zeros((vrel_slices.size, 2 * n_sp), dtype=float)
    for iv, vr in enumerate(vrel_slices):
        vr_arg = np.inf if vr > 1.0e5 else float(vr)
        m_sp = ibs_surface_mesh(
            0.5,
            vr_arg,
            n_theta=n_sp,
            n_phi=8,
            lambda_shift=0.7,
            r_companion_over_a=0.22,
            max_r_over_a=1.6,
            max_theta_frac=0.92,
        )
        # phi=0 (+y leading wing) and phi=pi (-y trailing wing)
        pos_lead = m_sp.positions[:, 0, :]
        pos_trail = m_sp.positions[:, 4, :]
        x_cat = np.concatenate([pos_trail[::-1, 0], pos_lead[:, 0]])
        y_cat = np.concatenate([pos_trail[::-1, 1], pos_lead[:, 1]])
        s_raw = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x_cat), np.diff(y_cat)))])
        s_uni = np.linspace(0.0, s_raw[-1], 2 * n_sp)
        spiral_x[iv] = np.interp(s_uni, s_raw, x_cat)
        spiral_y[iv] = np.interp(s_uni, s_raw, y_cat)
    npz_data["spiral_vrel_values"] = vrel_slices
    npz_data["spiral_x"] = spiral_x
    npz_data["spiral_y"] = spiral_y

    # Komissarov & Lyutikov (2011) oblique MHD shock jump + L209 small-angle comparison
    sigma_grid = np.logspace(-2.0, 2.0, 121)
    chi_grid = np.array(
        [komissarov_lyutikov_jump(0.5, sigma=float(s)).chi for s in sigma_grid], dtype=float
    )
    delta1_grid = np.linspace(np.deg2rad(5.0), 0.5 * np.pi, 100)
    j_exact_s0 = komissarov_lyutikov_jump(delta1_grid, sigma=0.0, small_angle_delta2=False)
    j_exact_s1 = komissarov_lyutikov_jump(delta1_grid, sigma=1.0, small_angle_delta2=False)
    j_exact_s10 = komissarov_lyutikov_jump(delta1_grid, sigma=10.0, small_angle_delta2=False)
    j_small_s1 = komissarov_lyutikov_jump(delta1_grid, sigma=1.0, small_angle_delta2=True)
    npz_data["mhd_sigma_grid"] = sigma_grid
    npz_data["mhd_chi_grid"] = chi_grid
    npz_data["mhd_delta1_deg"] = np.rad2deg(delta1_grid)
    npz_data["mhd_delta2_exact_s1_deg"] = np.rad2deg(j_exact_s1.delta2_rad)
    npz_data["mhd_delta2_small_s1_deg"] = np.rad2deg(j_small_s1.delta2_rad)
    npz_data["mhd_gamma2_s0"] = j_exact_s0.gamma2
    npz_data["mhd_gamma2_s1"] = j_exact_s1.gamma2
    npz_data["mhd_gamma2_s10"] = j_exact_s10.gamma2

    # Equatorial wind unit-sphere normalization check (including RS16 L155 prefactor=3 audit)
    th_sph = np.linspace(0.0, np.pi, 2001)
    w_mean_0 = float(
        0.5 * np.trapezoid(equatorial_wind_factor(th_sph, power=0) * np.sin(th_sph), th_sph)
    )
    w_mean_2 = float(
        0.5 * np.trapezoid(equatorial_wind_factor(th_sph, power=2) * np.sin(th_sph), th_sph)
    )
    w_mean_4 = float(
        0.5 * np.trapezoid(equatorial_wind_factor(th_sph, power=4) * np.sin(th_sph), th_sph)
    )
    w_mean_2_rs16 = float(
        0.5
        * np.trapezoid(
            equatorial_wind_factor(th_sph, power=2, rs16_prefactor=True) * np.sin(th_sph), th_sph
        )
    )

    # Post-shock magnetic field & synchrotron cooling: exact CGS vs. RS16 printed Sec. 2 formula
    e_kev_grid = np.logspace(-0.5, 2.5, 100)
    b_ibs_fid = float(post_shock_magnetic_field_g(1.0e8, 3.0e-3, 1.0e11))
    b_ibs_j2215 = float(post_shock_magnetic_field_g(1.0e8, J2215_PSPIN_S, 9.74e10))
    gam_rs16_grid, tau_rs16_grid = synchrotron_cooling_scales(e_kev_grid, b_ibs_fid)
    gam_rs16_1kev, tau_rs16_1kev = synchrotron_cooling_scales(1.0, b_ibs_fid)
    gam_ex_iso_grid, tau_ex_iso_grid = synchrotron_cooling_exact_cgs(
        e_kev_grid, b_ibs_fid, pitch_angle_mode="isotropic"
    )
    _, tau_ex_perp_grid = synchrotron_cooling_exact_cgs(
        e_kev_grid, b_ibs_fid, pitch_angle_mode="perpendicular"
    )
    gam_ex_iso_1kev, tau_ex_iso_1kev = synchrotron_cooling_exact_cgs(
        1.0, b_ibs_fid, pitch_angle_mode="isotropic"
    )
    gam_ex_perp_1kev, tau_ex_perp_1kev = synchrotron_cooling_exact_cgs(
        1.0, b_ibs_fid, pitch_angle_mode="perpendicular"
    )
    _, tau_ex_iso_1kev_j2215 = synchrotron_cooling_exact_cgs(
        1.0, b_ibs_j2215, pitch_angle_mode="isotropic"
    )
    t_flow_c_s = 1.0e11 / C_CGS
    t_flow_c3_s = 1.0e11 / (C_CGS / 3.0)
    # Critical transition energies where tau_cool(E) == t_flow (since tau ~ E^(-1/2))
    e_crit_rs16_c_kev = float((float(tau_rs16_1kev) / t_flow_c_s) ** 2)
    e_crit_exact_iso_c_kev = float((float(tau_ex_iso_1kev) / t_flow_c_s) ** 2)
    e_crit_exact_iso_c3_kev = float((float(tau_ex_iso_1kev) / t_flow_c3_s) ** 2)
    e_crit_exact_perp_c3_kev = float((float(tau_ex_perp_1kev) / t_flow_c3_s) ** 2)
    npz_data["cool_energy_kev"] = e_kev_grid
    npz_data["cool_gamma_e_rs16"] = gam_rs16_grid
    npz_data["cool_tau_rs16_s"] = tau_rs16_grid
    npz_data["cool_gamma_e_exact"] = gam_ex_iso_grid
    npz_data["cool_tau_exact_iso_s"] = tau_ex_iso_grid
    npz_data["cool_tau_exact_perp_s"] = tau_ex_perp_grid

    mhd_and_cooling = {
        "chi_sigma_0": float(j_exact_s0.chi),
        "chi_sigma_1": float(j_exact_s1.chi),
        "chi_sigma_10": float(j_exact_s10.chi),
        "gamma2_nose_sigma_1": float(j_exact_s1.gamma2[-1]),
        "gamma2_30deg_sigma_1": float(komissarov_lyutikov_jump(np.deg2rad(30.0), sigma=1.0).gamma2),
        "delta2_60deg_exact_deg": float(
            np.rad2deg(komissarov_lyutikov_jump(np.deg2rad(60.0), sigma=1.0).delta2_rad)
        ),
        "delta2_60deg_rs16_small_angle_deg": float(
            np.rad2deg(
                komissarov_lyutikov_jump(
                    np.deg2rad(60.0), sigma=1.0, small_angle_delta2=True
                ).delta2_rad
            )
        ),
        "bogovalov_gamma_at_dr_eq_r0": float(bogovalov_tangential_gamma(1.0)),
        "wind_sphere_mean_n0": w_mean_0,
        "wind_sphere_mean_n2_exact": w_mean_2,
        "wind_sphere_mean_n4_exact": w_mean_4,
        "wind_sphere_mean_n2_rs16_l155": w_mean_2_rs16,
        "b_ibs_fiducial_g": b_ibs_fid,
        "b_ibs_j2215_g": b_ibs_j2215,
        "gamma_e_1kev_exact_iso": float(gam_ex_iso_1kev),
        "gamma_e_1kev_exact_perp": float(gam_ex_perp_1kev),
        "tau_cool_1kev_exact_iso_s": float(tau_ex_iso_1kev),
        "tau_cool_1kev_exact_perp_s": float(tau_ex_perp_1kev),
        "tau_cool_1kev_exact_iso_j2215_s": float(tau_ex_iso_1kev_j2215),
        "gamma_e_1kev_rs16_printed": float(gam_rs16_1kev),
        "tau_cool_1kev_rs16_printed_s": float(tau_rs16_1kev),
        "tau_ratio_exact_iso_to_rs16": float(tau_ex_iso_1kev / tau_rs16_1kev),
        "t_flow_c_fiducial_s": float(t_flow_c_s),
        "t_flow_c3_fiducial_s": float(t_flow_c3_s),
        "e_crit_fast_cooling_rs16_c_kev": e_crit_rs16_c_kev,
        "e_crit_fast_cooling_exact_iso_c_kev": e_crit_exact_iso_c_kev,
        "e_crit_fast_cooling_exact_iso_c3_kev": e_crit_exact_iso_c3_kev,
        "e_crit_fast_cooling_exact_perp_c3_kev": e_crit_exact_perp_c3_kev,
    }

    # ------------------------------------------------------------------
    # Section B: Fig. 2 Analogue — 5-Panel Skymaps & beta Transition
    # ------------------------------------------------------------------
    fig2_betas = np.array([0.1, 0.3, 1.0, 3.0, 10.0], dtype=float)
    phases_2d = np.linspace(0.0, 1.0, cfg["n_phase"], endpoint=False)
    inc_2d_deg = np.linspace(0.0, 180.0, cfg["n_inc"])
    inc_2d_rad = np.deg2rad(inc_2d_deg)
    cut_degs = np.array([90.0, 70.0, 50.0], dtype=float)

    skymaps = np.zeros((fig2_betas.size, cfg["n_inc"], cfg["n_phase"]), dtype=float)
    cuts_lc = np.zeros((fig2_betas.size, cut_degs.size, cfg["n_phase"]), dtype=float)
    cuts_lc_i90_noecl = np.zeros((fig2_betas.size, cfg["n_phase"]), dtype=float)
    doppler_cuts = np.zeros((2, cfg["n_phase"]), dtype=float)
    beta_transition_summary: dict[str, Any] = {}

    for ib, b_val in enumerate(fig2_betas):
        mesh_b = ibs_surface_mesh(
            float(b_val),
            v_rel=3.0,
            n_theta=cfg["n_theta_ibs"],
            n_phi=cfg["n_phi_ibs"],
            sigma=1.0,
            wind_power=2,
            lambda_shift=0.7,
            r_companion_over_a=0.18,
            max_r_over_a=1.25,
        )
        smap = ibs_synchrotron_skymap(
            mesh_b, phases_2d, inc_2d_rad, emission_mode="slow_cooling", beaming_model="gaussian"
        )
        smax = max(float(np.max(smap)), 1.0e-30)
        skymaps[ib] = smap / smax
        lc_90 = ibs_xray_light_curve(mesh_b, phases_2d, np.deg2rad(90.0))
        lc_90_noecl = ibs_xray_light_curve(
            mesh_b, phases_2d, np.deg2rad(90.0), include_eclipse=False
        )
        lc_70 = ibs_xray_light_curve(mesh_b, phases_2d, np.deg2rad(70.0))
        lc_50 = ibs_xray_light_curve(mesh_b, phases_2d, np.deg2rad(50.0))
        norm_90 = max(float(np.max(lc_90)), 1.0e-30)
        cuts_lc[ib, 0] = lc_90 / norm_90
        cuts_lc[ib, 1] = lc_70 / norm_90
        cuts_lc[ib, 2] = lc_50 / norm_90
        cuts_lc_i90_noecl[ib] = lc_90_noecl / norm_90
        p1_70, p2_70, rat_70 = _find_two_peaks_periodic(phases_2d, cuts_lc[ib, 1])
        p1_90, p2_90, rat_90 = _find_two_peaks_periodic(phases_2d, cuts_lc[ib, 0])
        c_phi0_flux = float(cuts_lc[ib, 1, 0])
        c_phi05_flux = float(cuts_lc[ib, 1, cfg["n_phase"] // 2])
        true_ecl_depth = float(1.0 - lc_90[0] / max(float(lc_90_noecl[0]), 1.0e-30))
        beta_transition_summary[f"beta_{b_val:g}"] = {
            "beta": float(b_val),
            "peak1_phase_i70": p1_70,
            "peak2_phase_i70": p2_70,
            "peak_ratio_i70": rat_70,
            "peak1_phase_i90": p1_90,
            "peak2_phase_i90": p2_90,
            "peak_ratio_i90": rat_90,
            "flux_phi0_i70": c_phi0_flux,
            "flux_phi05_i70": c_phi05_flux,
            "phase0_deficit_relative_to_peak_i90": float(1.0 - cuts_lc[ib, 0, 0]),
            "true_eclipse_depth_i90": true_ecl_depth,
            "n_past_tangent_masked": int(np.sum(mesh_b.past_tangent_masked)),
        }
        if ib == 0:
            dc = ibs_xray_light_curve(mesh_b, phases_2d, np.deg2rad(70.0), beaming_model="doppler")
            doppler_cuts[0] = dc / max(float(np.max(dc)), 1.0e-30)
        elif ib == 4:
            dc = ibs_xray_light_curve(mesh_b, phases_2d, np.deg2rad(70.0), beaming_model="doppler")
            doppler_cuts[1] = dc / max(float(np.max(dc)), 1.0e-30)

    npz_data["fig2_betas"] = fig2_betas
    npz_data["fig2_phases"] = phases_2d
    npz_data["fig2_inc_deg"] = inc_2d_deg
    npz_data["fig2_cut_degs"] = cut_degs
    npz_data["fig2_skymaps"] = skymaps
    npz_data["fig2_cuts_lc"] = cuts_lc
    npz_data["fig2_cuts_lc_i90_no_eclipse"] = cuts_lc_i90_noecl
    npz_data["fig2_doppler_cuts_b01_b10"] = doppler_cuts

    # ------------------------------------------------------------------
    # Section C: Real 3-Spider X-Ray Light Curve Modeling
    # ------------------------------------------------------------------
    comp_mesh_j2215_852 = roche_lobe_surface_mesh(
        J2215_Q_RS16, 0.852, n_theta=cfg["n_theta_comp"], n_phi=cfg["n_phi_comp"]
    )
    comp_mesh_j2215_905 = roche_lobe_surface_mesh(
        J2215_Q_RS16, 0.905, n_theta=cfg["n_theta_comp"], n_phi=cfg["n_phi_comp"]
    )

    ph_1959, rt_1959, er_1959 = _load_xray_csv(REF_DIR / "j1959_xmm_xray.csv")
    ph_2129, rt_2129, er_2129 = _load_xray_csv(REF_DIR / "j2129_xmm_xray.csv")
    ph_2215, rt_2215, er_2215 = _load_xray_csv(REF_DIR / "j2215_chandra_xray.csv")

    def fit_spider_xray(
        name: str,
        ph_obs: np.ndarray,
        rt_obs: np.ndarray,
        er_obs: np.ndarray,
        inc_deg: float,
        rc_over_a: float,
        beta_cand: list[float],
        vrel_cand: list[float],
        nominal_pair: tuple[float, float],
        *,
        r_nose_over_a: float | None = None,
        sweep_angle_mode: str = "rs16_printed",
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        best: dict[str, Any] | None = None
        best_dense = np.zeros_like(phases_2d)
        nom_dense = np.zeros_like(phases_2d)
        best_tpl = np.zeros_like(phases_2d)
        nom_tpl = np.zeros_like(phases_2d)
        nom_info: dict[str, Any] = {}
        pairs = list({(float(b), float(v)) for b in beta_cand for v in vrel_cand} | {nominal_pair})
        for b_c, v_c in sorted(pairs):
            m = ibs_surface_mesh(
                b_c,
                v_c,
                n_theta=cfg["n_theta_ibs"],
                n_phi=cfg["n_phi_ibs"],
                sigma=1.0,
                wind_power=2,
                lambda_shift=0.7,
                r_companion_over_a=rc_over_a,
                r_nose_over_a=r_nose_over_a,
                max_r_over_a=1.25,
                sweep_angle_mode=sweep_angle_mode,
            )
            lc_dense = ibs_xray_light_curve(m, phases_2d, np.deg2rad(inc_deg))
            t_norm_dense = lc_dense / max(float(np.max(lc_dense)), 1.0e-30)
            ph_ext = np.concatenate([phases_2d, [1.0]])
            t_ext = np.concatenate([t_norm_dense, [t_norm_dense[0]]])
            t_at_obs = np.interp(ph_obs % 1.0, ph_ext, t_ext)
            w = 1.0 / er_obs
            coeffs, _ = nnls(np.column_stack([w, w * t_at_obs]), w * rt_obs)
            c0, c1 = float(coeffs[0]), float(coeffs[1])
            y_pred = c0 + c1 * t_at_obs
            chi2_m = float(np.sum(((rt_obs - y_pred) / er_obs) ** 2))
            y_mean = float(np.sum(rt_obs * w * w) / np.sum(w * w))
            chi2_f = float(np.sum(((rt_obs - y_mean) / er_obs) ** 2))
            pred_dense = c0 + c1 * t_norm_dense
            pk_ph = float(phases_2d[int(np.argmax(lc_dense))])
            rec = {
                "beta": b_c,
                "v_rel": v_c,
                "inclination_deg": inc_deg,
                "r_companion_over_a": rc_over_a,
                "r_nose_over_a": rc_over_a if r_nose_over_a is None else r_nose_over_a,
                "sweep_angle_mode": sweep_angle_mode,
                "c0_baseline": c0,
                "c1_scale": c1,
                "chi2_ibs": chi2_m,
                "chi2_flat": chi2_f,
                "delta_chi2_vs_flat": chi2_f - chi2_m,
                "n_bins": int(ph_obs.size),
                "dof_ibs": int(ph_obs.size - 2),
                "reduced_chi2_ibs": chi2_m / max(int(ph_obs.size - 2), 1),
                "template_peak_phase": pk_ph,
                "n_past_tangent_masked": int(np.sum(m.past_tangent_masked)),
            }
            if (b_c, v_c) == nominal_pair:
                nom_info = rec
                nom_dense = pred_dense
                nom_tpl = t_norm_dense
            if best is None or chi2_m < best["chi2_ibs"]:
                best = rec
                best_dense = pred_dense
                best_tpl = t_norm_dense
        assert best is not None
        return (
            {"name": name, "nominal": nom_info, "grid_best": best},
            nom_dense,
            best_dense,
            nom_tpl,
            best_tpl,
        )

    j1959_res, j1959_nom, j1959_best, j1959_tpl_nom, j1959_tpl_best = fit_spider_xray(
        "PSR J1959+2048",
        ph_1959,
        rt_1959,
        er_1959,
        inc_deg=65.0,
        rc_over_a=0.12,
        beta_cand=[0.05, 0.1, 0.2, 0.3],
        vrel_cand=[1.5, 3.0, 6.0],
        nominal_pair=(0.1, 3.0),
    )
    j2129_res, j2129_nom, j2129_best, j2129_tpl_nom, j2129_tpl_best = fit_spider_xray(
        "PSR J2129-0429",
        ph_2129,
        rt_2129,
        er_2129,
        inc_deg=80.0,
        rc_over_a=0.24,
        beta_cand=[3.0, 5.0, 10.0],
        vrel_cand=[1.5, 3.0, 6.0],
        nominal_pair=(10.0, 3.0),
    )
    j2215_res, j2215_nom, j2215_best, j2215_tpl_nom, j2215_tpl_best = fit_spider_xray(
        "PSR J2215+5135",
        ph_2215,
        rt_2215,
        er_2215,
        inc_deg=89.0,
        rc_over_a=float(comp_mesh_j2215_852.r_equiv_over_a),
        r_nose_over_a=float(comp_mesh_j2215_852.r_nose_from_comp),
        beta_cand=[0.3, 0.5, 0.8],
        vrel_cand=[0.20, 0.28, 0.50, 1.0],
        nominal_pair=(0.5, 0.28),
    )
    # Kinematic-radians sweep sensitivity check across v_Rel in [0.28, 0.5, 1.0, 1.5, 2.0, 3.0]
    j2215_kin_res, j2215_kin_nom, j2215_kin_best, j2215_kin_tpl_nom, j2215_kin_tpl_best = (
        fit_spider_xray(
            "PSR J2215+5135 (kinematic sweep)",
            ph_2215,
            rt_2215,
            er_2215,
            inc_deg=89.0,
            rc_over_a=float(comp_mesh_j2215_852.r_equiv_over_a),
            r_nose_over_a=float(comp_mesh_j2215_852.r_nose_from_comp),
            beta_cand=[0.5],
            vrel_cand=[0.28, 0.50, 1.0, 1.5, 2.0, 3.0],
            nominal_pair=(0.5, 0.28),
            sweep_angle_mode="kinematic_radians",
        )
    )

    npz_data["j1959_obs_phase"] = ph_1959
    npz_data["j1959_obs_rate"] = rt_1959
    npz_data["j1959_obs_err"] = er_1959
    npz_data["j1959_mod_nominal"] = j1959_nom
    npz_data["j1959_mod_best"] = j1959_best
    npz_data["j1959_tpl_nominal"] = j1959_tpl_nom
    npz_data["j1959_tpl_best"] = j1959_tpl_best
    npz_data["j2129_obs_phase"] = ph_2129
    npz_data["j2129_obs_rate"] = rt_2129
    npz_data["j2129_obs_err"] = er_2129
    npz_data["j2129_mod_nominal"] = j2129_nom
    npz_data["j2129_mod_best"] = j2129_best
    npz_data["j2129_tpl_nominal"] = j2129_tpl_nom
    npz_data["j2129_tpl_best"] = j2129_tpl_best
    npz_data["j2215_obs_phase"] = ph_2215
    npz_data["j2215_obs_rate"] = rt_2215
    npz_data["j2215_obs_err"] = er_2215
    npz_data["j2215_mod_nominal"] = j2215_nom
    npz_data["j2215_mod_best"] = j2215_best
    npz_data["j2215_tpl_nominal"] = j2215_tpl_nom
    npz_data["j2215_tpl_best"] = j2215_tpl_best
    npz_data["j2215_kin_mod_nominal"] = j2215_kin_nom
    npz_data["j2215_kin_mod_best"] = j2215_kin_best
    npz_data["j2215_kin_tpl_nominal"] = j2215_kin_tpl_nom
    npz_data["j2215_kin_tpl_best"] = j2215_kin_tpl_best
    npz_data["j2215_ibs_shape_norm"] = j2215_tpl_nom

    # ------------------------------------------------------------------
    # Section D: 3D Roche-Lobe Companion Heating, Optical Asymmetry,
    #            Evaporation Budget, Magnetospheric Channeling & Roberts (2014)
    # ------------------------------------------------------------------
    f_mass_j2215 = binary_mass_function_msun(J2215_X_LT_S, J2215_PB_S)
    a_j2215_cm = C_CGS * J2215_X_LT_S * (1.0 + J2215_Q_RS16) / math.sin(math.radians(83.0))
    rl_egg_j2215 = float(eggleton_roche_radius(1.0 / J2215_Q_RS16))
    rl1_j2215 = roche_l1_distance_from_companion(J2215_Q_RS16)

    ibs_mesh_td = ibs_surface_mesh(
        0.5,
        0.283,
        n_theta=cfg["n_theta_ibs"],
        n_phi=cfg["n_phi_ibs"],
        sigma=1.0,
        wind_power=2,
        lambda_shift=0.7,
        r_companion_over_a=float(comp_mesh_j2215_905.r_equiv_over_a),
        r_nose_over_a=float(comp_mesh_j2215_905.r_nose_from_comp),
        max_r_over_a=1.25,
    )
    ibs_mesh_sin4 = ibs_surface_mesh(
        0.5,
        0.283,
        n_theta=cfg["n_theta_ibs"],
        n_phi=cfg["n_phi_ibs"],
        sigma=1.0,
        wind_power=4,
        lambda_shift=0.7,
        r_companion_over_a=float(comp_mesh_j2215_905.r_equiv_over_a),
        r_nose_over_a=float(comp_mesh_j2215_905.r_nose_from_comp),
        max_r_over_a=1.25,
    )
    ibs_mesh_kin = ibs_surface_mesh(
        0.5,
        0.283,
        n_theta=cfg["n_theta_ibs"],
        n_phi=cfg["n_phi_ibs"],
        sigma=1.0,
        wind_power=2,
        lambda_shift=0.7,
        r_companion_over_a=float(comp_mesh_j2215_905.r_equiv_over_a),
        r_nose_over_a=float(comp_mesh_j2215_905.r_nose_from_comp),
        max_r_over_a=1.25,
        sweep_angle_mode="kinematic_radians",
    )

    # Compare Direct (sin^2 & sin^4), Prompt IBS (with & without 1/Gamma_2), and Isotropic IBS
    l_dir_9000, h_dir_9000 = _solve_l_heat_for_tday(
        comp_mesh_j2215_905, 6416.0, 9000.0, a_j2215_cm, ibs_mesh=None, wind_power=2
    )
    l_dir_sin4_9000, h_dir_sin4_9000 = _solve_l_heat_for_tday(
        comp_mesh_j2215_905, 6416.0, 9000.0, a_j2215_cm, ibs_mesh=None, wind_power=4
    )
    l_ibs_9000, h_ibs_9000 = _solve_l_heat_for_tday(
        comp_mesh_j2215_905,
        6416.0,
        9000.0,
        a_j2215_cm,
        ibs_mesh=ibs_mesh_td,
        reprocess_mode="prompt_beamed",
    )
    l_ibs_rs16_9000, h_ibs_rs16_9000 = _solve_l_heat_for_tday(
        comp_mesh_j2215_905,
        6416.0,
        9000.0,
        a_j2215_cm,
        ibs_mesh=ibs_mesh_td,
        reprocess_mode="prompt_beamed_rs16",
    )
    l_iso_9000, h_iso_9000 = _solve_l_heat_for_tday(
        comp_mesh_j2215_905,
        6416.0,
        9000.0,
        a_j2215_cm,
        ibs_mesh=ibs_mesh_td,
        reprocess_mode="isotropic_ibs",
    )
    l_ibs_sin4_9000, h_ibs_sin4_9000 = _solve_l_heat_for_tday(
        comp_mesh_j2215_905,
        6416.0,
        9000.0,
        a_j2215_cm,
        ibs_mesh=ibs_mesh_sin4,
        reprocess_mode="prompt_beamed",
    )
    l_ibs_rs16_sin4_9000, h_ibs_rs16_sin4_9000 = _solve_l_heat_for_tday(
        comp_mesh_j2215_905,
        6416.0,
        9000.0,
        a_j2215_cm,
        ibs_mesh=ibs_mesh_sin4,
        reprocess_mode="prompt_beamed_rs16",
    )
    l_ibs_kin_9000, h_ibs_kin_9000 = _solve_l_heat_for_tday(
        comp_mesh_j2215_905,
        6416.0,
        9000.0,
        a_j2215_cm,
        ibs_mesh=ibs_mesh_kin,
        reprocess_mode="prompt_beamed",
    )

    # Synthesize B, V, R light curves for Direct vs. Prompt-Beamed IBS (plus RS16 & kinematic)
    lc_dir_bvr = synthesize_companion_light_curves(
        comp_mesh_j2215_905,
        h_dir_9000.t_eff_k,
        phases_2d,
        np.deg2rad(83.0),
        a_j2215_cm,
        J2215_DIST_KPC,
        a_v_mag=0.79,
    )
    lc_ibs_bvr = synthesize_companion_light_curves(
        comp_mesh_j2215_905,
        h_ibs_9000.t_eff_k,
        phases_2d,
        np.deg2rad(83.0),
        a_j2215_cm,
        J2215_DIST_KPC,
        a_v_mag=0.79,
    )
    lc_ibs_rs16_bvr = synthesize_companion_light_curves(
        comp_mesh_j2215_905,
        h_ibs_rs16_9000.t_eff_k,
        phases_2d,
        np.deg2rad(83.0),
        a_j2215_cm,
        J2215_DIST_KPC,
        a_v_mag=0.79,
    )
    lc_ibs_kin_bvr = synthesize_companion_light_curves(
        comp_mesh_j2215_905,
        h_ibs_kin_9000.t_eff_k,
        phases_2d,
        np.deg2rad(83.0),
        a_j2215_cm,
        J2215_DIST_KPC,
        a_v_mag=0.79,
    )

    lc_ibs_sin4_bvr = synthesize_companion_light_curves(
        comp_mesh_j2215_905,
        h_ibs_sin4_9000.t_eff_k,
        phases_2d,
        np.deg2rad(83.0),
        a_j2215_cm,
        J2215_DIST_KPC,
        a_v_mag=0.79,
    )
    lc_ibs_rs16_sin4_bvr = synthesize_companion_light_curves(
        comp_mesh_j2215_905,
        h_ibs_rs16_sin4_9000.t_eff_k,
        phases_2d,
        np.deg2rad(83.0),
        a_j2215_cm,
        J2215_DIST_KPC,
        a_v_mag=0.79,
    )

    dphi_dir = {
        b: measure_optical_max_phase_shift(phases_2d, lc_dir_bvr[b]) for b in ("B", "V", "R")
    }
    dphi_ibs = {
        b: measure_optical_max_phase_shift(phases_2d, lc_ibs_bvr[b]) for b in ("B", "V", "R")
    }
    dphi_ibs_rs16 = {
        b: measure_optical_max_phase_shift(phases_2d, lc_ibs_rs16_bvr[b]) for b in ("B", "V", "R")
    }
    dphi_ibs_sin4 = {
        b: measure_optical_max_phase_shift(phases_2d, lc_ibs_sin4_bvr[b]) for b in ("B", "V", "R")
    }
    dphi_ibs_rs16_sin4 = {
        b: measure_optical_max_phase_shift(phases_2d, lc_ibs_rs16_sin4_bvr[b])
        for b in ("B", "V", "R")
    }
    dphi_ibs_kin = {
        b: measure_optical_max_phase_shift(phases_2d, lc_ibs_kin_bvr[b]) for b in ("B", "V", "R")
    }

    # Trailing (-y) minus leading (+y) day-side temperature asymmetry (area-weighted & grid mean)
    dt_day_map = h_ibs_9000.t_eff_k - h_dir_9000.t_eff_k
    day_m = comp_mesh_j2215_905.positions[..., 0] < 1.0
    trail_m = day_m & (comp_mesh_j2215_905.positions[..., 1] < -1.0e-4)
    lead_m = day_m & (comp_mesh_j2215_905.positions[..., 1] > 1.0e-4)
    dt_trail_minus_lead_grid = float(np.mean(dt_day_map[trail_m]) - np.mean(dt_day_map[lead_m]))
    a_c = comp_mesh_j2215_905.area
    dt_trail_minus_lead_area = float(
        np.sum(dt_day_map[trail_m] * a_c[trail_m]) / np.sum(a_c[trail_m])
        - np.sum(dt_day_map[lead_m] * a_c[lead_m]) / np.sum(a_c[lead_m])
    )

    # Scan v_Rel from 0.20 to 5.0 at beta=0.5 to map optical phase shift & luminosity penalty
    vrel_scan = np.geomspace(0.20, 5.0, cfg["n_vrel_scan"])
    dphi_scan_b = np.zeros(vrel_scan.size, dtype=float)
    dphi_scan_v = np.zeros(vrel_scan.size, dtype=float)
    dphi_scan_r = np.zeros(vrel_scan.size, dtype=float)
    dphi_scan_v_rs16 = np.zeros(vrel_scan.size, dtype=float)
    l_penalty_scan = np.zeros(vrel_scan.size, dtype=float)
    l_penalty_rs16_scan = np.zeros(vrel_scan.size, dtype=float)
    for iv, vr in enumerate(vrel_scan):
        m_v = ibs_surface_mesh(
            0.5,
            float(vr),
            n_theta=max(cfg["n_theta_ibs"] - 8, 20),
            n_phi=max(cfg["n_phi_ibs"] - 12, 24),
            sigma=1.0,
            wind_power=2,
            lambda_shift=0.7,
            r_companion_over_a=float(comp_mesh_j2215_905.r_equiv_over_a),
            r_nose_over_a=float(comp_mesh_j2215_905.r_nose_from_comp),
            max_r_over_a=1.25,
        )
        l_v, h_v = _solve_l_heat_for_tday(
            comp_mesh_j2215_905,
            6416.0,
            9000.0,
            a_j2215_cm,
            ibs_mesh=m_v,
            reprocess_mode="prompt_beamed",
        )
        l_v_rs16, h_v_rs16 = _solve_l_heat_for_tday(
            comp_mesh_j2215_905,
            6416.0,
            9000.0,
            a_j2215_cm,
            ibs_mesh=m_v,
            reprocess_mode="prompt_beamed_rs16",
        )
        bvr_v = synthesize_companion_light_curves(
            comp_mesh_j2215_905,
            h_v.t_eff_k,
            phases_2d,
            np.deg2rad(83.0),
            a_j2215_cm,
            J2215_DIST_KPC,
            a_v_mag=0.79,
        )
        bvr_v_rs16 = synthesize_companion_light_curves(
            comp_mesh_j2215_905,
            h_v_rs16.t_eff_k,
            phases_2d,
            np.deg2rad(83.0),
            a_j2215_cm,
            J2215_DIST_KPC,
            a_v_mag=0.79,
            bands=("V",),
        )
        dphi_scan_b[iv] = measure_optical_max_phase_shift(phases_2d, bvr_v["B"])
        dphi_scan_v[iv] = measure_optical_max_phase_shift(phases_2d, bvr_v["V"])
        dphi_scan_r[iv] = measure_optical_max_phase_shift(phases_2d, bvr_v["R"])
        dphi_scan_v_rs16[iv] = measure_optical_max_phase_shift(phases_2d, bvr_v_rs16["V"])
        l_penalty_scan[iv] = l_v / l_dir_9000
        l_penalty_rs16_scan[iv] = l_v_rs16 / l_dir_9000

    # Evaporation mass-loss budgets:
    # (1) RS16 v_W-matching q=5.94 (both with Table 1 M_C=0.23 and timing-closed M_C=0.1783)
    # (2) Exact timing-closed q=6.8814 for M_C=0.23 Msun, i=89 deg (f_M = M_C sin^3 i / (1+q)^2)
    sin89_cubed = math.sin(math.radians(89.0)) ** 3
    q_timing_closed = math.sqrt(J2215_MC_MSUN * sin89_cubed / f_mass_j2215) - 1.0
    m_p_timing_closed = q_timing_closed * J2215_MC_MSUN
    m_c_implied_at_q594 = f_mass_j2215 * ((1.0 + J2215_Q_RS16) ** 2) / sin89_cubed
    m_p_implied_at_q594 = J2215_Q_RS16 * m_c_implied_at_q594

    evap_q594_mc023 = companion_evaporation_budget(
        beta=0.5,
        v_rel=0.28,
        edot_erg_s=J2215_EDOT_ERG_S,
        x_lt_s=J2215_X_LT_S,
        period_s=J2215_PB_S,
        inclination_rad=np.deg2rad(89.0),
        q_mass_ratio=J2215_Q_RS16,
        m_companion_msun=J2215_MC_MSUN,
    )
    evap_q594_closed = companion_evaporation_budget(
        beta=0.5,
        v_rel=0.28,
        edot_erg_s=J2215_EDOT_ERG_S,
        x_lt_s=J2215_X_LT_S,
        period_s=J2215_PB_S,
        inclination_rad=np.deg2rad(89.0),
        q_mass_ratio=J2215_Q_RS16,
        m_companion_msun=m_c_implied_at_q594,
    )
    evap_timing_closed = companion_evaporation_budget(
        beta=0.5,
        v_rel=0.28,
        edot_erg_s=J2215_EDOT_ERG_S,
        x_lt_s=J2215_X_LT_S,
        period_s=J2215_PB_S,
        inclination_rad=np.deg2rad(89.0),
        q_mass_ratio=q_timing_closed,
        m_companion_msun=J2215_MC_MSUN,
    )

    # Companion dipole magnetospheric channeling threshold B_C(r_0 / r_C)
    r0_rc_grid = np.linspace(1.0, 5.0, 81)
    bc_grid_g = companion_dipole_channeling_field_g(J2215_EDOT_ERG_S, a_j2215_cm, r0_rc_grid)
    bc_r0_eq_rc = float(companion_dipole_channeling_field_g(J2215_EDOT_ERG_S, a_j2215_cm, 1.0))

    # Roberts et al. (2014) geometric shock-flux scaling across 6 canonical spider pulsars.
    # Sources: Edot, distance, and companion/pulsar masses from Roberts (2013/2014) &
    # spider discovery/timing papers (Fruchter et al. 1990; Breton et al. 2013; Archibald
    # et al. 2009; Gentile et al. 2014; Roberts et al. 2015; Kaplan et al. 2013).
    roberts_sample = [
        ("PSR B1957+20", "BW", 1.6e35, 2.5, 0.022 / 1.8, "Fruchter+90; van Kerkwijk+11"),
        ("PSR J0023+0923", "BW", 1.6e34, 0.7, 0.017 / 1.4, "Breton+13; Roberts+14"),
        ("PSR J1023+0038", "RB", 4.3e34, 1.37, 0.24 / 1.71, "Archibald+09; Deller+12"),
        ("PSR J2215+5135", "RB", 7.4e34, 3.0, 1.0 / J2215_Q_RS16, "Gentile+14; RS16"),
        ("PSR J2129-0429", "RB", 3.9e34, 1.8, 0.44 / 1.74, "Bellm+16; Roberts+15"),
        ("PSR J1816+4510", "RB", 5.2e34, 2.4, 0.19 / 1.4, "Kaplan+13; Roberts+14"),
    ]
    roberts_entries: list[dict[str, Any]] = []
    for s_name, s_cls, ed, dk, q_cp, s_src in roberts_sample:
        rl_s = float(eggleton_roche_radius(q_cp))
        sf = float(roberts_shock_flux_proxy(ed, dk, rl_s))
        roberts_entries.append(
            {
                "name": s_name,
                "spider_class": s_cls,
                "edot_erg_s": ed,
                "distance_kpc": dk,
                "q_comp_to_pulsar": q_cp,
                "r_lobe_over_a": rl_s,
                "wind_solid_angle_frac": 0.25 * rl_s * rl_s,
                "shock_flux_proxy_cgs": sf,
                "parameter_source": s_src,
            }
        )

    # Save companion maps & curves to NPZ
    npz_data["comp_pos_x"] = comp_mesh_j2215_905.positions[..., 0]
    npz_data["comp_pos_y"] = comp_mesh_j2215_905.positions[..., 1]
    npz_data["comp_pos_z"] = comp_mesh_j2215_905.positions[..., 2]
    npz_data["comp_t_dir_k"] = h_dir_9000.t_eff_k
    npz_data["comp_t_ibs_k"] = h_ibs_9000.t_eff_k
    npz_data["comp_lc_dir_B"] = lc_dir_bvr["B"]
    npz_data["comp_lc_dir_V"] = lc_dir_bvr["V"]
    npz_data["comp_lc_dir_R"] = lc_dir_bvr["R"]
    npz_data["comp_lc_ibs_B"] = lc_ibs_bvr["B"]
    npz_data["comp_lc_ibs_V"] = lc_ibs_bvr["V"]
    npz_data["comp_lc_ibs_R"] = lc_ibs_bvr["R"]
    for br_name, br_bvr in (
        ("rs16", lc_ibs_rs16_bvr),
        ("sin4", lc_ibs_sin4_bvr),
        ("rs16_sin4", lc_ibs_rs16_sin4_bvr),
        ("kin", lc_ibs_kin_bvr),
    ):
        for bk in ("B", "V", "R"):
            npz_data[f"comp_lc_ibs_{br_name}_{bk}"] = br_bvr[bk]
    npz_data["vrel_scan"] = vrel_scan
    npz_data["vrel_scan_dphi_B"] = dphi_scan_b
    npz_data["vrel_scan_dphi_V"] = dphi_scan_v
    npz_data["vrel_scan_dphi_R"] = dphi_scan_r
    npz_data["vrel_scan_dphi_V_rs16"] = dphi_scan_v_rs16
    npz_data["vrel_scan_l_penalty"] = l_penalty_scan
    npz_data["vrel_scan_l_penalty_rs16"] = l_penalty_rs16_scan
    npz_data["channeling_r0_over_rc"] = r0_rc_grid
    npz_data["channeling_bc_g"] = bc_grid_g

    summary: dict[str, Any] = {
        "scale": scale,
        "config": cfg,
        "runtime_s": float(time.perf_counter() - t_start),
        "crw96_geometry": geom_summary,
        "mhd_and_cooling": mhd_and_cooling,
        "beta_transition_vrel3": beta_transition_summary,
        "spider_xray_fits": {
            "j1959": j1959_res,
            "j2129": j2129_res,
            "j2215": j2215_res,
            "j2215_kinematic_sweep": j2215_kin_res,
        },
        "j2215_companion_heating": {
            "mass_function_msun": f_mass_j2215,
            "a_cm": a_j2215_cm,
            "r_l1_over_a": rl1_j2215,
            "r_lobe_eggleton_over_a": rl_egg_j2215,
            "r_equiv_f1_0852_over_a": float(comp_mesh_j2215_852.r_equiv_over_a),
            "r_nose_f1_0852_over_a": float(comp_mesh_j2215_852.r_nose_from_comp),
            "r_equiv_f1_0905_over_a": float(comp_mesh_j2215_905.r_equiv_over_a),
            "r_nose_f1_0905_over_a": float(comp_mesh_j2215_905.r_nose_from_comp),
            "t_day_target_k": 9000.0,
            "l_heat_direct_sin2_erg_s": l_dir_9000,
            "l_heat_direct_sin4_erg_s": l_dir_sin4_9000,
            "l_heat_ibs_prompt_sin2_erg_s": l_ibs_9000,
            "l_heat_ibs_prompt_rs16_sin2_erg_s": l_ibs_rs16_9000,
            "l_heat_ibs_isotropic_sin2_erg_s": l_iso_9000,
            "l_heat_ibs_prompt_sin4_erg_s": l_ibs_sin4_9000,
            "l_heat_ibs_prompt_rs16_sin4_erg_s": l_ibs_rs16_sin4_9000,
            "l_heat_ibs_kinematic_sin2_erg_s": l_ibs_kin_9000,
            "prompt_ibs_luminosity_penalty_sin2": l_ibs_9000 / l_dir_9000,
            "prompt_rs16_ibs_luminosity_penalty_sin2": l_ibs_rs16_9000 / l_dir_9000,
            "prompt_ibs_luminosity_penalty_sin4_same_wind": l_ibs_sin4_9000 / l_dir_sin4_9000,
            "prompt_ibs_luminosity_penalty_sin4_vs_sin2": l_ibs_sin4_9000 / l_dir_9000,
            "l_ibs_sin4_to_sin2_ratio": l_ibs_sin4_9000 / l_ibs_9000,
            "l_ibs_rs16_sin4_to_sin2_ratio": l_ibs_rs16_sin4_9000 / l_ibs_rs16_9000,
            "prompt_rs16_ibs_luminosity_penalty_sin4_same_wind": (
                l_ibs_rs16_sin4_9000 / l_dir_sin4_9000
            ),
            "isotropic_ibs_luminosity_penalty_sin2": l_iso_9000 / l_dir_9000,
            "kinematic_sweep_ibs_luminosity_penalty_sin2": l_ibs_kin_9000 / l_dir_9000,
            "eta_direct_sin2": l_dir_9000 / J2215_EDOT_ERG_S,
            "eta_direct_sin4": l_dir_sin4_9000 / J2215_EDOT_ERG_S,
            "eta_ibs_prompt_sin2": l_ibs_9000 / J2215_EDOT_ERG_S,
            "eta_ibs_prompt_rs16_sin2": l_ibs_rs16_9000 / J2215_EDOT_ERG_S,
            "eta_ibs_prompt_sin4": l_ibs_sin4_9000 / J2215_EDOT_ERG_S,
            "eta_ibs_prompt_rs16_sin4": l_ibs_rs16_sin4_9000 / J2215_EDOT_ERG_S,
            "direct_intercepted_frac": h_dir_9000.intercepted_fraction,
            "direct_sin4_intercepted_frac": h_dir_sin4_9000.intercepted_fraction,
            "ibs_prompt_intercepted_frac": h_ibs_9000.intercepted_fraction,
            "ibs_prompt_rs16_intercepted_frac": h_ibs_rs16_9000.intercepted_fraction,
            "ibs_isotropic_intercepted_frac": h_iso_9000.intercepted_fraction,
            "direct_t_max_k": h_dir_9000.t_max_k,
            "ibs_prompt_t_max_k": h_ibs_9000.t_max_k,
            "ibs_prompt_rs16_t_max_k": h_ibs_rs16_9000.t_max_k,
            "direct_v_min_mag": float(np.min(lc_dir_bvr["V"])),
            "direct_v_max_mag": float(np.max(lc_dir_bvr["V"])),
            "ibs_v_min_mag": float(np.min(lc_ibs_bvr["V"])),
            "ibs_v_max_mag": float(np.max(lc_ibs_bvr["V"])),
            "dphi_direct_bvr": dphi_dir,
            "dphi_ibs_bvr": dphi_ibs,
            "dphi_ibs_rs16_bvr": dphi_ibs_rs16,
            "dphi_ibs_sin4_bvr": dphi_ibs_sin4,
            "dphi_ibs_rs16_sin4_bvr": dphi_ibs_rs16_sin4,
            "dphi_ibs_kinematic_bvr": dphi_ibs_kin,
            "dt_trail_minus_lead_grid_mean_k": dt_trail_minus_lead_grid,
            "dt_trail_minus_lead_area_weighted_k": dt_trail_minus_lead_area,
            "dphi_vrel_min_B": float(dphi_scan_b[0]),
            "dphi_vrel_max_B": float(dphi_scan_b[-1]),
            "ibs_mesh_n_past_tangent_masked": int(np.sum(ibs_mesh_td.past_tangent_masked)),
            "ibs_kin_mesh_n_past_tangent_masked": int(np.sum(ibs_mesh_kin.past_tangent_masked)),
        },
        "j2215_evaporation_and_channeling": {
            "q_rs16_vw_match": J2215_Q_RS16,
            "v_pulsar_kms": evap_q594_mc023.v_pulsar_kms,
            "v_orb_relative_kms": evap_q594_mc023.v_orb_relative_kms,
            "v_wind_kms": evap_q594_mc023.v_wind_kms,
            "mdot_exact_msun_yr": evap_q594_mc023.mdot_exact_msun_yr,
            "mdot_v1_omitting_1pq_msun_yr": evap_q594_mc023.mdot_v1_omitting_1pq_msun_yr,
            "mdot_ratio_v1_to_exact": (
                evap_q594_mc023.mdot_v1_omitting_1pq_msun_yr / evap_q594_mc023.mdot_exact_msun_yr
            ),
            "tau_evap_q594_mc023_myr": evap_q594_mc023.tau_evap_myr,
            "m_c_implied_at_q594_msun": m_c_implied_at_q594,
            "m_p_implied_at_q594_msun": m_p_implied_at_q594,
            "tau_evap_q594_timing_closed_myr": evap_q594_closed.tau_evap_myr,
            "q_timing_closed_mc023": q_timing_closed,
            "m_p_timing_closed_mc023_msun": m_p_timing_closed,
            "v_orb_timing_closed_kms": evap_timing_closed.v_orb_relative_kms,
            "v_wind_timing_closed_kms": evap_timing_closed.v_wind_kms,
            "mdot_timing_closed_msun_yr": evap_timing_closed.mdot_exact_msun_yr,
            "tau_evap_timing_closed_myr": evap_timing_closed.tau_evap_myr,
            "bc_channeling_r0_eq_rc_g": bc_r0_eq_rc,
            "bc_channeling_r0_eq_2rc_g": float(
                companion_dipole_channeling_field_g(J2215_EDOT_ERG_S, a_j2215_cm, 2.0)
            ),
        },
        "roberts_2014_scaling": roberts_entries,
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(out_dir / "results.npz", **npz_data)
    print(
        f"[2016_spider_pulsar_intrabinary_shock] scale={scale} "
        f"done in {summary['runtime_s']:.2f} s "
        f"| J2215 X-ray peak={j2215_res['nominal']['template_peak_phase']:.3f} "
        f"| dphi_V(IBS)={dphi_ibs['V']:+.4f} "
        f"| L_IBS/L_dir={l_ibs_9000 / l_dir_9000:.2f}x "
        f"(RS16 1/G2={l_ibs_rs16_9000 / l_dir_9000:.2f}x, "
        f"eta={l_ibs_rs16_9000 / J2215_EDOT_ERG_S:.2f}) "
        f"| tau_evap={evap_timing_closed.tau_evap_myr:.1f} Myr (q={q_timing_closed:.2f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce Romani & Sanchez (2016) + Roberts et al. (2014) IBS models."
    )
    parser.add_argument(
        "--scale",
        choices=("test", "default", "paper"),
        default="default",
        help="Computational resolution preset.",
    )
    add_output_argument(parser)
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out, scale=args.scale)
    run_simulation(args.scale, out_dir)


if __name__ == "__main__":
    main()
