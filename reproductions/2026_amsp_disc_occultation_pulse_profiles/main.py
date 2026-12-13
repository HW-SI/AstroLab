"""Reproduction of Mao, Dorsman, Watts, Salmi, Poutanen & Li (2026), arXiv:2606.14493v1.

Models general-relativistic oblate Schwarzschild pulse profiles with thin equatorial
accretion-disc occultation, reproducing:
- Fig. 1: Curved Schwarzschild photon trajectories and disc-hole crossings.
- Fig. 2: Spherical-star pulse profile cross-check (Beloborodov Eq. 2 vs. exact geodesic mask).
- Fig. 3: 4D Monte Carlo Relative Obscuration (RO) survey over (i, theta, R_in, zeta).
- Fig. 4 & inference diagnostic: Scenario A/B oblate profiles and Poisson-likelihood
  misspecification bias when fitting occulted counts without disc blocking.

Run:
    ./.conda/bin/python reproductions/2026_amsp_disc_occultation_pulse_profiles/main.py \
        [--scale test|default|paper] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

from astrolab import gr_pulse_profile as gp
from astrolab._io import add_output_argument, output_directory

SCALES: dict[str, dict[str, int]] = {
    "test": {
        "n_rad": 28,
        "n_az": 32,
        "n_ph": 96,
        "n_scan": 512,
        "scan_rad": 5,
        "scan_az": 8,
        "scan_ph": 24,
        "n_bias_grid": 13,
    },
    "default": {
        "n_rad": 44,
        "n_az": 48,
        "n_ph": 128,
        "n_scan": 4096,
        "scan_rad": 6,
        "scan_az": 10,
        "scan_ph": 32,
        "n_bias_grid": 21,
    },
    "paper": {
        "n_rad": 56,
        "n_az": 64,
        "n_ph": 256,
        "n_scan": 20000,
        "scan_rad": 6,
        "scan_az": 10,
        "scan_ph": 32,
        "n_bias_grid": 25,
    },
}

# Baseline neutron star and disc parameters (arXiv:2606.14493v1, Table 2 & Section 3.1).
M_BASE_MSUN: float = 1.4
R_EQ_BASE_KM: float = 12.0
SPIN_HZ: float = 447.9
R_IN_BASE_KM: float = 24.5
ZETA_BASE_DEG: float = 33.0
BEAM_H_FIG2: float = -0.65
FIG2_INC_DEG: float = 58.0
FIG2_TH_P_DEG: float = 14.0
FIG2_PHASE_SHIFT: float = -0.45

SCEN_COS_I: float = 0.53
SCEN_A_COS_TH_P: float = 0.97
SCEN_B_COS_TH_P: float = 0.50
PARENT_SEED: int = 260614493


def _poisson_neg_log_lik(counts: np.ndarray, model: np.ndarray) -> float:
    """Exact Poisson negative log-likelihood up to additive constants."""
    lam = np.maximum(model, 1e-12)
    return float(-np.sum(counts * np.log(lam) - lam - gammaln(counts + 1.0)))


def _two_spot_bolometric(
    mass_msun: float,
    r_eq_km: float,
    inc_rad: float,
    theta_p_rad: float,
    theta_s_rad: float,
    zeta_p_rad: float,
    zeta_s_rad: float,
    r_in_km: float,
    n_ph: int,
    n_rad: int,
    n_az: int,
    oblate: bool = True,
    beam_h: float = 0.0,
    crossing_method: str = "beloborodov",
    phase_shift: float = 0.0,
    ray_table: gp.SchwarzschildRayTable | None = None,
    oblate_cache: gp.OblateRayCache | None = None,
) -> dict[str, np.ndarray]:
    """Sum antipodal primary + secondary bolometric profiles (paired unblocked & blocked)."""
    p1 = gp.compute_spot_pulse_profile(
        mass_msun,
        r_eq_km,
        SPIN_HZ,
        inc_rad,
        theta_p_rad,
        0.0,
        zeta_p_rad,
        r_in_km,
        n_phases=n_ph,
        n_radial=n_rad,
        n_azim=n_az,
        oblate=oblate,
        beam_h=beam_h,
        crossing_method=crossing_method,
        ray_table=ray_table,
        oblate_cache=oblate_cache,
        phase_shift=phase_shift,
    )
    p2 = gp.compute_spot_pulse_profile(
        mass_msun,
        r_eq_km,
        SPIN_HZ,
        inc_rad,
        theta_s_rad,
        np.pi,
        zeta_s_rad,
        r_in_km,
        n_phases=n_ph,
        n_radial=n_rad,
        n_azim=n_az,
        oblate=oblate,
        beam_h=beam_h,
        crossing_method=crossing_method,
        ray_table=ray_table,
        oblate_cache=oblate_cache,
        phase_shift=phase_shift,
    )
    return {
        "phases": p1["phases"],
        "p1_no": p1["flux_no_occ"],
        "p1_occ": p1["flux_occ"],
        "p2_no": p2["flux_no_occ"],
        "p2_occ": p2["flux_occ"],
        "tot_no": p1["flux_no_occ"] + p2["flux_no_occ"],
        "tot_occ": p1["flux_occ"] + p2["flux_occ"],
    }


def _run_misspecification_experiment(
    theta_p_rad: float,
    inc_rad: float,
    n_grid: int,
    rng: np.random.Generator,
    total_counts: float = 1.5e5,
) -> dict[str, object]:
    """Controlled Poisson misspecification diagnostic on synthetic occulted 32-bin profiles.

    Generates synthetic Poisson counts from an occulted oblate star (`M=1.4`, `R_eq=12`,
    `theta_s = pi - theta_p`, `zeta_s = 33 deg`, isotropic `h=0`, 32 phase bins, 1.5e5 counts).
    Compares 2D `(M, R_eq)` profile-likelihood contours and 4-parameter MLE `(M, R_eq, theta_s,
    zeta_s)` fits with and without disc blocking in the fitted model.
    """
    n_ph = 32
    n_r, n_a = 8, 10
    th_s_true = np.pi - theta_p_rad
    z_true = np.radians(ZETA_BASE_DEG)

    cache_true = gp.OblateRayCache(
        M_BASE_MSUN, R_EQ_BASE_KM, SPIN_HZ, oblate=True, n_r=10, n_psi=128
    )
    truth = _two_spot_bolometric(
        M_BASE_MSUN,
        R_EQ_BASE_KM,
        inc_rad,
        theta_p_rad,
        th_s_true,
        z_true,
        z_true,
        R_IN_BASE_KM,
        n_ph=n_ph,
        n_rad=n_r,
        n_az=n_a,
        oblate=True,
        beam_h=0.0,
        oblate_cache=cache_true,
    )
    scale_counts = total_counts / float(np.sum(truth["tot_occ"]))
    lam_true = truth["tot_occ"] * scale_counts
    counts = rng.poisson(lam_true).astype(np.float64)

    def _fit_model(use_occ: bool) -> dict[str, float]:
        # Optimize (M, R_eq, theta_s_deg, zeta_s_deg) with exact analytic Poisson norm at each step.
        def _obj(x: np.ndarray) -> float:
            m_v, r_v, ths_d, zs_d = float(x[0]), float(x[1]), float(x[2]), float(x[3])
            if not (1.05 <= m_v <= 2.35 and 9.5 <= r_v <= 15.8 and 95.0 <= ths_d <= 178.0):
                return 1e12
            if not (5.0 <= zs_d <= 65.0):
                return 1e12
            r_s = gp.schwarzschild_radius_km(m_v)
            if r_v <= 2.1 * r_s:
                return 1e12
            oc = gp.OblateRayCache(m_v, r_v, SPIN_HZ, oblate=True, n_r=8, n_psi=96)
            prof = _two_spot_bolometric(
                m_v,
                r_v,
                inc_rad,
                theta_p_rad,
                np.radians(ths_d),
                z_true,
                np.radians(zs_d),
                R_IN_BASE_KM,
                n_ph=n_ph,
                n_rad=n_r,
                n_az=n_a,
                oblate=True,
                beam_h=0.0,
                oblate_cache=oc,
            )
            f = prof["tot_occ"] if use_occ else prof["tot_no"]
            f_sum = float(np.sum(f))
            if f_sum <= 0.0:
                return 1e12
            lam = f * (float(np.sum(counts)) / f_sum)
            return _poisson_neg_log_lik(counts, lam)

        # Blind neutral starting point offset from truth.
        x0 = np.array([1.50, 12.6, np.degrees(th_s_true) - 6.0, 28.0])
        res = minimize(_obj, x0, method="Nelder-Mead", options={"maxiter": 120, "xatol": 1e-2})
        return {
            "mass_msun": float(res.x[0]),
            "r_eq_km": float(res.x[1]),
            "theta_s_deg": float(res.x[2]),
            "zeta_s_deg": float(res.x[3]),
            "neg_log_lik": float(res.fun),
        }

    fit_occ = _fit_model(use_occ=True)
    fit_no = _fit_model(use_occ=False)

    # 2D profile log-likelihood map over (M, R_eq) at fixed spot geometry for clean contours.
    m_grid = np.linspace(1.05, 1.85, n_grid)
    r_grid = np.linspace(9.8, 14.2, n_grid)
    nll_occ = np.full((n_grid, n_grid), np.nan)
    nll_no = np.full((n_grid, n_grid), np.nan)
    c_sum = float(np.sum(counts))
    for i, m_v in enumerate(m_grid):
        r_s = gp.schwarzschild_radius_km(float(m_v))
        for j, r_v in enumerate(r_grid):
            if float(r_v) <= 2.1 * r_s:
                continue
            oc = gp.OblateRayCache(float(m_v), float(r_v), SPIN_HZ, oblate=True, n_r=8, n_psi=96)
            prof = _two_spot_bolometric(
                float(m_v),
                float(r_v),
                inc_rad,
                theta_p_rad,
                th_s_true,
                z_true,
                z_true,
                R_IN_BASE_KM,
                n_ph=n_ph,
                n_rad=n_r,
                n_az=n_a,
                oblate=True,
                beam_h=0.0,
                oblate_cache=oc,
            )
            nll_occ[i, j] = _poisson_neg_log_lik(
                counts, prof["tot_occ"] * (c_sum / float(np.sum(prof["tot_occ"])))
            )
            nll_no[i, j] = _poisson_neg_log_lik(
                counts, prof["tot_no"] * (c_sum / float(np.sum(prof["tot_no"])))
            )

    return {
        "counts": counts,
        "lam_true": lam_true,
        "fit_occ": fit_occ,
        "fit_no": fit_no,
        "m_grid": m_grid,
        "r_grid": r_grid,
        "dnll_occ": nll_occ - np.nanmin(nll_occ),
        "dnll_no": nll_no - np.nanmin(nll_no),
        "delta_nll_misspec": float(fit_no["neg_log_lik"] - fit_occ["neg_log_lik"]),
    }


def run_reproduction(scale_name: str, out_dir: Path, make_plots: bool = True) -> dict[str, object]:
    """Execute the full Mao et al. (2026) AMSP disc-occultation reproduction."""
    t0 = time.perf_counter()
    cfg = SCALES[scale_name]
    child_seeds = np.random.SeedSequence(PARENT_SEED).spawn(3)

    r_s = gp.schwarzschild_radius_km(M_BASE_MSUN)
    r_co = gp.corotation_radius_km(M_BASE_MSUN, SPIN_HZ)
    surf_end = gp.oblate_surface(
        M_BASE_MSUN, R_EQ_BASE_KM, SPIN_HZ, np.array([0.0, 0.5 * np.pi]), oblate=True
    )

    # 1. Fig. 1: Curved Schwarzschild photon trajectories from theta=45 & 135 deg.
    alphas_deg = np.array([20.0, 40.0, 60.0, 90.0])
    n_tr = 160
    ray_n_r = np.zeros((4, n_tr))
    ray_n_th = np.zeros((4, n_tr))
    ray_s_r = np.zeros((4, n_tr))
    ray_s_th = np.zeros((4, n_tr))
    for idx, al_d in enumerate(alphas_deg):
        tn = gp.trace_schwarzschild_ray(
            r_s, R_EQ_BASE_KM, np.radians(45.0), np.radians(al_d), 60.0, n_tr, bend_sign=+1.0
        )
        ts = gp.trace_schwarzschild_ray(
            r_s, R_EQ_BASE_KM, np.radians(135.0), np.radians(al_d), 60.0, n_tr, bend_sign=-1.0
        )
        ray_n_r[idx], ray_n_th[idx] = tn["r_km"], tn["polar_rad"]
        ray_s_r[idx], ray_s_th[idx] = ts["r_km"], ts["polar_rad"]

    # 2. Fig. 2: Spherical-star cross-check (Beloborodov Eq. 2 vs exact geodesic mask).
    tbl_sph = gp.SchwarzschildRayTable(r_s, R_EQ_BASE_KM, R_EQ_BASE_KM, n_alpha=256)
    f2_eq2 = _two_spot_bolometric(
        M_BASE_MSUN,
        R_EQ_BASE_KM,
        np.radians(FIG2_INC_DEG),
        np.radians(FIG2_TH_P_DEG),
        np.radians(180.0 - FIG2_TH_P_DEG),
        np.radians(ZETA_BASE_DEG),
        np.radians(ZETA_BASE_DEG),
        R_IN_BASE_KM,
        n_ph=cfg["n_ph"],
        n_rad=cfg["n_rad"],
        n_az=cfg["n_az"],
        oblate=False,
        beam_h=BEAM_H_FIG2,
        crossing_method="beloborodov",
        phase_shift=FIG2_PHASE_SHIFT,
        ray_table=tbl_sph,
    )
    f2_ex = _two_spot_bolometric(
        M_BASE_MSUN,
        R_EQ_BASE_KM,
        np.radians(FIG2_INC_DEG),
        np.radians(FIG2_TH_P_DEG),
        np.radians(180.0 - FIG2_TH_P_DEG),
        np.radians(ZETA_BASE_DEG),
        np.radians(ZETA_BASE_DEG),
        R_IN_BASE_KM,
        n_ph=cfg["n_ph"],
        n_rad=cfg["n_rad"],
        n_az=cfg["n_az"],
        oblate=False,
        beam_h=BEAM_H_FIG2,
        crossing_method="exact",
        phase_shift=FIG2_PHASE_SHIFT,
        ray_table=tbl_sph,
    )
    norm_f2 = float(np.mean(f2_eq2["tot_occ"]))
    f2_tot_occ = f2_eq2["tot_occ"] / norm_f2
    f2_p1_occ = f2_eq2["p1_occ"] / norm_f2
    f2_p2_occ = f2_eq2["p2_occ"] / norm_f2
    f2_p2_no = f2_eq2["p2_no"] / norm_f2
    f2_ex_tot = f2_ex["tot_occ"] / norm_f2
    f2_ex_p2_occ = f2_ex["p2_occ"] / norm_f2

    # 3. Fig. 3: 4D Monte Carlo Relative Obscuration scan on oblate star.
    rng_scan = np.random.default_rng(child_seeds[0])
    n_scan = cfg["n_scan"]
    cache_obl = gp.OblateRayCache(
        M_BASE_MSUN, R_EQ_BASE_KM, SPIN_HZ, oblate=True, n_r=20, n_psi=224
    )
    scan_cos_i = rng_scan.uniform(1e-4, 1.0 - 1e-6, size=n_scan)
    scan_cos_th = rng_scan.uniform(-1.0 + 1e-6, 1.0 - 1e-6, size=n_scan)
    scan_r_in = rng_scan.uniform(12.0, 30.0, size=n_scan)
    scan_zeta_deg = rng_scan.uniform(0.5, 90.0, size=n_scan)
    scan_i_deg = np.degrees(np.arccos(scan_cos_i))
    scan_th_deg = np.degrees(np.arccos(scan_cos_th))
    scan_f_no = np.zeros(n_scan)
    scan_f_occ = np.zeros(n_scan)

    for k in range(n_scan):
        f_no_k, f_oc_k = gp.compute_spot_flux_totals(
            cache_obl,
            float(np.radians(scan_i_deg[k])),
            float(np.radians(scan_th_deg[k])),
            float(np.radians(scan_zeta_deg[k])),
            float(scan_r_in[k]),
            n_phases=cfg["scan_ph"],
            n_radial=cfg["scan_rad"],
            n_azim=cfg["scan_az"],
            beam_h=BEAM_H_FIG2,
        )
        scan_f_no[k] = f_no_k
        scan_f_occ[k] = f_oc_k

    valid_scan = scan_f_no > 0.0
    scan_ro = np.where(
        valid_scan, (scan_f_no - scan_f_occ) / np.where(valid_scan, scan_f_no, 1.0), np.nan
    )
    n_self_eclipsed = int(np.sum(~valid_scan))

    # 4. Fig. 4: Scenario A & B oblate pulse profiles (isotropic h=0 & forward-beamed h=+0.5).
    inc_sc = float(np.arccos(SCEN_COS_I))
    th_a = float(np.arccos(SCEN_A_COS_TH_P))
    th_b = float(np.arccos(SCEN_B_COS_TH_P))
    z_sc = np.radians(ZETA_BASE_DEG)

    sc_a_iso = _two_spot_bolometric(
        M_BASE_MSUN,
        R_EQ_BASE_KM,
        inc_sc,
        th_a,
        np.pi - th_a,
        z_sc,
        z_sc,
        R_IN_BASE_KM,
        n_ph=cfg["n_ph"],
        n_rad=cfg["n_rad"],
        n_az=cfg["n_az"],
        oblate=True,
        beam_h=0.0,
    )
    sc_b_iso = _two_spot_bolometric(
        M_BASE_MSUN,
        R_EQ_BASE_KM,
        inc_sc,
        th_b,
        np.pi - th_b,
        z_sc,
        z_sc,
        R_IN_BASE_KM,
        n_ph=cfg["n_ph"],
        n_rad=cfg["n_rad"],
        n_az=cfg["n_az"],
        oblate=True,
        beam_h=0.0,
    )
    sc_a_beam = _two_spot_bolometric(
        M_BASE_MSUN,
        R_EQ_BASE_KM,
        inc_sc,
        th_a,
        np.pi - th_a,
        z_sc,
        z_sc,
        R_IN_BASE_KM,
        n_ph=cfg["n_ph"],
        n_rad=cfg["n_rad"],
        n_az=cfg["n_az"],
        oblate=True,
        beam_h=0.5,
    )
    sc_b_beam = _two_spot_bolometric(
        M_BASE_MSUN,
        R_EQ_BASE_KM,
        inc_sc,
        th_b,
        np.pi - th_b,
        z_sc,
        z_sc,
        R_IN_BASE_KM,
        n_ph=cfg["n_ph"],
        n_rad=cfg["n_rad"],
        n_az=cfg["n_az"],
        oblate=True,
        beam_h=0.5,
    )

    # 5. Controlled Poisson misspecification & (M, R_eq) profile-likelihood bias diagnostic.
    bias_a = _run_misspecification_experiment(
        th_a, inc_sc, cfg["n_bias_grid"], np.random.default_rng(child_seeds[1])
    )
    bias_b = _run_misspecification_experiment(
        th_b, inc_sc, cfg["n_bias_grid"], np.random.default_rng(child_seeds[2])
    )

    elapsed_s = time.perf_counter() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "results.npz",
        alphas_deg=alphas_deg,
        ray_n_r=ray_n_r,
        ray_n_th=ray_n_th,
        ray_s_r=ray_s_r,
        ray_s_th=ray_s_th,
        f2_phases=f2_eq2["phases"],
        f2_tot_occ=f2_tot_occ,
        f2_p1_occ=f2_p1_occ,
        f2_p2_occ=f2_p2_occ,
        f2_p2_no=f2_p2_no,
        f2_ex_tot=f2_ex_tot,
        f2_ex_p2_occ=f2_ex_p2_occ,
        scan_i_deg=scan_i_deg,
        scan_th_deg=scan_th_deg,
        scan_r_in_km=scan_r_in,
        scan_zeta_deg=scan_zeta_deg,
        scan_f_no=scan_f_no,
        scan_f_occ=scan_f_occ,
        scan_ro=scan_ro,
        sc_phases=sc_a_iso["phases"],
        sc_a_occ_iso=sc_a_iso["tot_occ"] / float(np.mean(sc_a_iso["tot_occ"])),
        sc_a_no_iso=sc_a_iso["tot_no"] / float(np.mean(sc_a_iso["tot_no"])),
        sc_b_occ_iso=sc_b_iso["tot_occ"] / float(np.mean(sc_b_iso["tot_occ"])),
        sc_b_no_iso=sc_b_iso["tot_no"] / float(np.mean(sc_b_iso["tot_no"])),
        sc_a_occ_beam=sc_a_beam["tot_occ"] / float(np.mean(sc_a_beam["tot_occ"])),
        sc_a_no_beam=sc_a_beam["tot_no"] / float(np.mean(sc_a_beam["tot_no"])),
        sc_b_occ_beam=sc_b_beam["tot_occ"] / float(np.mean(sc_b_beam["tot_occ"])),
        sc_b_no_beam=sc_b_beam["tot_no"] / float(np.mean(sc_b_beam["tot_no"])),
        bias_m_grid=bias_a["m_grid"],
        bias_r_grid=bias_a["r_grid"],
        bias_a_dnll_occ=bias_a["dnll_occ"],
        bias_a_dnll_no=bias_a["dnll_no"],
        bias_b_dnll_occ=bias_b["dnll_occ"],
        bias_b_dnll_no=bias_b["dnll_no"],
    )

    ro_valid = scan_ro[valid_scan]
    hi_i = valid_scan & (scan_i_deg >= 75.0)
    lo_i = valid_scan & (scan_i_deg <= 30.0)
    south_p = valid_scan & (scan_th_deg >= 155.0)

    summary = {
        "scale": scale_name,
        "grid": cfg,
        "runtime_s": round(elapsed_s, 3),
        "seed": PARENT_SEED,
        "star_benchmarks": {
            "r_s_km": r_s,
            "r_co_km": r_co,
            "r_pole_km": float(surf_end["r_km"][0]),
            "beta_eq": float(surf_end["beta"][1]),
        },
        "fig2_cross_check": {
            "total_max": float(np.max(f2_tot_occ)),
            "total_max_phase": float(f2_eq2["phases"][int(np.argmax(f2_tot_occ))]),
            "total_min": float(np.min(f2_tot_occ)),
            "primary_min": float(np.min(f2_p1_occ)),
            "secondary_occ_max": float(np.max(f2_p2_occ)),
            "secondary_no_occ_max": float(np.max(f2_p2_no)),
            "max_abs_diff_eq2_vs_exact_tot": float(np.max(np.abs(f2_tot_occ - f2_ex_tot))),
            "max_abs_diff_eq2_vs_exact_sec": float(np.max(np.abs(f2_p2_occ - f2_ex_p2_occ))),
        },
        "fig3_scan": {
            "n_draws": n_scan,
            "n_self_eclipsed": n_self_eclipsed,
            "mean_ro_all": float(np.mean(ro_valid)),
            "mean_ro_low_inc": float(np.mean(scan_ro[lo_i])) if np.any(lo_i) else 0.0,
            "mean_ro_high_inc": float(np.mean(scan_ro[hi_i])) if np.any(hi_i) else 0.0,
            "mean_ro_south_pole": float(np.mean(scan_ro[south_p])) if np.any(south_p) else 0.0,
        },
        "fig4_bias_diagnostic": {
            "scenario_a_ro_bol": float(
                (np.mean(sc_a_iso["tot_no"]) - np.mean(sc_a_iso["tot_occ"]))
                / np.mean(sc_a_iso["tot_no"])
            ),
            "scenario_b_ro_bol": float(
                (np.mean(sc_b_iso["tot_no"]) - np.mean(sc_b_iso["tot_occ"]))
                / np.mean(sc_b_iso["tot_no"])
            ),
            "scenario_a_fit_occ": bias_a["fit_occ"],
            "scenario_a_fit_no_occ": bias_a["fit_no"],
            "scenario_a_delta_nll": bias_a["delta_nll_misspec"],
            "scenario_b_fit_occ": bias_b["fit_occ"],
            "scenario_b_fit_no_occ": bias_b["fit_no"],
            "scenario_b_delta_nll": bias_b["delta_nll_misspec"],
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if make_plots:
        import figures

        figures.generate_all_figures(out_dir)

    print(f"AMSP disc occultation ({scale_name}) completed in {elapsed_s:.2f} s -> {out_dir}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reproduce Mao et al. (2026) AMSP disc-occultation pulse profiles."
    )
    parser.add_argument("--scale", choices=tuple(SCALES), default="default")
    add_output_argument(parser)
    parser.add_argument("--no-plots", action="store_true", help="Skip figure rendering.")
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out, scale=args.scale)
    run_reproduction(args.scale, out_dir, make_plots=not args.no_plots)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
