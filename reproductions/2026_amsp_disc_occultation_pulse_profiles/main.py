"""Reproduction of Mao, Dorsman, Watts, Salmi, Poutanen & Li (2026), arXiv:2606.14493v1.

Models general-relativistic oblate Schwarzschild pulse profiles with thin equatorial
accretion-disc occultation, reproducing:
- Fig. 1: Curved Schwarzschild photon trajectories and disc-hole crossings.
- Fig. 2: Spherical-star pulse cross-check (Beloborodov Eq. 2 vs. exact geodesic mask).
- Fig. 3: 4D Monte Carlo Relative Obscuration (RO) survey over (i, theta, R_in, zeta).
- Fig. 4 & inference diagnostic: Scenario A/B oblate profiles (common & self-normalized)
  plus deterministic Asimov & repeated-Poisson fixed-geometry (M, R_eq) bias slices.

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
        "n_rad": 44,
        "n_az": 52,
        "n_ph": 128,
        "n_scan": 512,
        "scan_rad": 8,
        "scan_az": 12,
        "scan_ph": 36,
        "n_bias_grid": 17,
        "n_bias_trials": 8,
    },
    "default": {
        "n_rad": 72,
        "n_az": 84,
        "n_ph": 128,
        "n_scan": 4096,
        "scan_rad": 10,
        "scan_az": 14,
        "scan_ph": 48,
        "n_bias_grid": 25,
        "n_bias_trials": 16,
    },
    "paper": {
        "n_rad": 96,
        "n_az": 112,
        "n_ph": 256,
        "n_scan": 20000,
        "scan_rad": 10,
        "scan_az": 14,
        "scan_ph": 48,
        "n_bias_grid": 29,
        "n_bias_trials": 24,
    },
}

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
BIAS_TOTAL_COUNTS: float = 1.5e5
PARENT_SEED: int = 260614493


def _poisson_nll(counts: np.ndarray, model: np.ndarray) -> float:
    """Exact Poisson negative log-likelihood for finite positive expected counts."""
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


def _run_fixed_geom_bias_diagnostic(
    theta_p_rad: float,
    inc_rad: float,
    n_grid: int,
    n_trials: int,
    rng: np.random.Generator,
) -> dict[str, object]:
    """Fixed-geometry (M, R_eq) Asimov + repeated-Poisson misspecification slice diagnostic.

    Holds spot geometry fixed at the injected values and evaluates exact normalized 32-phase-bin
    templates (`16 x 20` cap mesh, `1.5e5` total counts) over a dense `(M, R_eq)` grid in
    `[0.85, 1.95] Msun x [9.5, 14.5] km` for both matched (With Occ) and misspecified (No Occ)
    models. Fits multi-start Nelder-Mead MLEs on Asimov data and `n_trials` Poisson draws.
    """
    n_ph, n_r, n_a = 32, 14, 18
    th_s_true = np.pi - theta_p_rad
    z_true = np.radians(ZETA_BASE_DEG)

    # Generate Asimov (noiseless) occulted expected count profile at truth.
    cache_t = gp.OblateRayCache(M_BASE_MSUN, R_EQ_BASE_KM, SPIN_HZ, oblate=True, n_r=12, n_psi=160)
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
        oblate_cache=cache_t,
    )
    lam_asimov = truth["tot_occ"] * (BIAS_TOTAL_COUNTS / float(np.sum(truth["tot_occ"])))

    # Precompute dense 2D template cube over (M, R_eq) — reused for Asimov slices AND all trials!
    m_grid = np.linspace(0.85, 1.95, n_grid)
    r_grid = np.linspace(9.5, 14.5, n_grid)
    tmpl_occ = np.full((n_grid, n_grid, n_ph), np.nan)
    tmpl_no = np.full((n_grid, n_grid, n_ph), np.nan)
    valid_mr = np.zeros((n_grid, n_grid), dtype=bool)

    for i, m_v in enumerate(m_grid):
        r_s = gp.schwarzschild_radius_km(float(m_v))
        for j, r_v in enumerate(r_grid):
            if float(r_v) <= 2.1 * r_s:
                continue
            oc = gp.OblateRayCache(float(m_v), float(r_v), SPIN_HZ, oblate=True, n_r=10, n_psi=128)
            pr = _two_spot_bolometric(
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
            tmpl_occ[i, j] = pr["tot_occ"] / float(np.sum(pr["tot_occ"]))
            tmpl_no[i, j] = pr["tot_no"] / float(np.sum(pr["tot_no"]))
            valid_mr[i, j] = True

    def _eval_nll_grid(counts: np.ndarray, tmpl: np.ndarray) -> np.ndarray:
        c_tot = float(np.sum(counts))
        out = np.full((n_grid, n_grid), np.nan)
        for i in range(n_grid):
            for j in range(n_grid):
                if valid_mr[i, j]:
                    out[i, j] = _poisson_nll(counts, tmpl[i, j] * c_tot)
        return out

    nll_as_occ = _eval_nll_grid(lam_asimov, tmpl_occ)
    nll_as_no = _eval_nll_grid(lam_asimov, tmpl_no)
    dnll_occ = nll_as_occ - np.nanmin(nll_as_occ)
    dnll_no = nll_as_no - np.nanmin(nll_as_no)

    # Converged multi-start 2D continuous MLE on Asimov data (blind grid starts).
    def _fit_2d_continuous(
        counts: np.ndarray, use_occ: bool, nll_init_grid: np.ndarray
    ) -> dict[str, object]:
        c_tot = float(np.sum(counts))
        # Start from grid minimum + two fixed neutral corner starts (never using truth!).
        i0, j0 = np.unravel_index(int(np.nanargmin(nll_init_grid)), nll_init_grid.shape)
        starts = [
            np.array([m_grid[i0], r_grid[j0]]),
            np.array([1.25, 11.2]),
            np.array([1.60, 12.8]),
        ]

        def _obj(x: np.ndarray) -> float:
            mv, rv = float(x[0]), float(x[1])
            if not (0.82 <= mv <= 1.98 and 9.2 <= rv <= 14.8):
                return 1e12
            if rv <= 2.1 * gp.schwarzschild_radius_km(mv):
                return 1e12
            oc = gp.OblateRayCache(mv, rv, SPIN_HZ, oblate=True, n_r=10, n_psi=128)
            pr = _two_spot_bolometric(
                mv,
                rv,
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
            f = pr["tot_occ"] if use_occ else pr["tot_no"]
            return _poisson_nll(counts, f * (c_tot / float(np.sum(f))))

        best = None
        for x0 in starts:
            sol = minimize(
                _obj,
                x0,
                method="Nelder-Mead",
                options={"maxiter": 250, "xatol": 2e-3, "fatol": 1e-4},
            )
            if best is None or float(sol.fun) < float(best.fun):
                best = sol
        return {
            "mass_msun": float(best.x[0]),
            "r_eq_km": float(best.x[1]),
            "neg_log_lik": float(best.fun),
            "converged": bool(best.success),
            "nit": int(best.nit),
        }

    asimov_occ = _fit_2d_continuous(lam_asimov, True, nll_as_occ)
    asimov_no = _fit_2d_continuous(lam_asimov, False, nll_as_no)

    # Repeated Poisson ensemble evaluated rapidly on the exact 2D template cube.
    tr_occ = np.zeros((n_trials, 2))
    tr_no = np.zeros((n_trials, 2))
    for k in range(n_trials):
        c_k = rng.poisson(lam_asimov).astype(np.float64)
        go = _eval_nll_grid(c_k, tmpl_occ)
        gn = _eval_nll_grid(c_k, tmpl_no)
        io, jo = np.unravel_index(int(np.nanargmin(go)), go.shape)
        in_, jn = np.unravel_index(int(np.nanargmin(gn)), gn.shape)
        tr_occ[k] = [m_grid[io], r_grid[jo]]
        tr_no[k] = [m_grid[in_], r_grid[jn]]

    return {
        "lam_asimov": lam_asimov,
        "m_grid": m_grid,
        "r_grid": r_grid,
        "dnll_occ": dnll_occ,
        "dnll_no": dnll_no,
        "asimov_occ": asimov_occ,
        "asimov_no": asimov_no,
        "delta_nll_asimov": float(asimov_no["neg_log_lik"] - asimov_occ["neg_log_lik"]),
        "trials_occ": tr_occ,
        "trials_no": tr_no,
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

    # 3. Fig. 3: 4D MC Relative Obscuration scan on oblate star (full zeta in (0, 90) deg).
    rng_scan = np.random.default_rng(child_seeds[0])
    n_scan = cfg["n_scan"]
    cache_obl = gp.OblateRayCache(
        M_BASE_MSUN, R_EQ_BASE_KM, SPIN_HZ, oblate=True, n_r=20, n_psi=224
    )
    scan_cos_i = rng_scan.uniform(1e-4, 1.0 - 1e-6, size=n_scan)
    scan_cos_th = rng_scan.uniform(-1.0 + 1e-6, 1.0 - 1e-6, size=n_scan)
    scan_r_in = rng_scan.uniform(12.0, 30.0, size=n_scan)
    scan_zeta_deg = rng_scan.uniform(0.01, 90.0, size=n_scan)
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

    # 4. Fig. 4: Scenario A & B oblate pulse profiles (self-normalized & common-normalized).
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
        oblate_cache=cache_obl,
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
        oblate_cache=cache_obl,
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
        oblate_cache=cache_obl,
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
        oblate_cache=cache_obl,
    )

    # 5. Fixed-geometry Asimov + repeated-Poisson (M, R_eq) misspecification diagnostic.
    bias_a = _run_fixed_geom_bias_diagnostic(
        th_a,
        inc_sc,
        cfg["n_bias_grid"],
        cfg["n_bias_trials"],
        np.random.default_rng(child_seeds[1]),
    )
    bias_b = _run_fixed_geom_bias_diagnostic(
        th_b,
        inc_sc,
        cfg["n_bias_grid"],
        cfg["n_bias_trials"],
        np.random.default_rng(child_seeds[2]),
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
        sc_a_occ_common=sc_a_iso["tot_occ"] / float(np.mean(sc_a_iso["tot_no"])),
        sc_a_no_iso=sc_a_iso["tot_no"] / float(np.mean(sc_a_iso["tot_no"])),
        sc_b_occ_iso=sc_b_iso["tot_occ"] / float(np.mean(sc_b_iso["tot_occ"])),
        sc_b_occ_common=sc_b_iso["tot_occ"] / float(np.mean(sc_b_iso["tot_no"])),
        sc_b_no_iso=sc_b_iso["tot_no"] / float(np.mean(sc_b_iso["tot_no"])),
        sc_a_occ_beam=sc_a_beam["tot_occ"] / float(np.mean(sc_a_beam["tot_occ"])),
        sc_a_no_beam=sc_a_beam["tot_no"] / float(np.mean(sc_a_beam["tot_no"])),
        sc_b_occ_beam=sc_b_beam["tot_occ"] / float(np.mean(sc_b_beam["tot_occ"])),
        sc_b_no_beam=sc_b_beam["tot_no"] / float(np.mean(sc_b_beam["tot_no"])),
        bias_m_grid=bias_a["m_grid"],
        bias_r_grid=bias_a["r_grid"],
        bias_a_lam_asimov=bias_a["lam_asimov"],
        bias_b_lam_asimov=bias_b["lam_asimov"],
        bias_a_dnll_occ=bias_a["dnll_occ"],
        bias_a_dnll_no=bias_a["dnll_no"],
        bias_b_dnll_occ=bias_b["dnll_occ"],
        bias_b_dnll_no=bias_b["dnll_no"],
        bias_a_trials_occ=bias_a["trials_occ"],
        bias_a_trials_no=bias_a["trials_no"],
        bias_b_trials_occ=bias_b["trials_occ"],
        bias_b_trials_no=bias_b["trials_no"],
    )

    ro_valid = scan_ro[valid_scan]
    hi_i = valid_scan & (scan_i_deg >= 75.0)
    lo_i = valid_scan & (scan_i_deg <= 30.0)
    south_p = valid_scan & (scan_th_deg >= 150.0)
    sec_pos = f2_ex_p2_occ > 1e-3
    rel_sec = float(
        np.max(np.abs((f2_p2_occ[sec_pos] - f2_ex_p2_occ[sec_pos]) / f2_ex_p2_occ[sec_pos]))
    )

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
            "max_common_diff_eq2_vs_exact": float(np.max(np.abs(f2_tot_occ - f2_ex_tot))),
            "max_rel_diff_tot_eq2_vs_exact": float(
                np.max(np.abs((f2_tot_occ - f2_ex_tot) / f2_ex_tot))
            ),
            "max_rel_diff_sec_above_1e3": rel_sec,
        },
        "fig3_scan": {
            "n_draws": n_scan,
            "n_self_eclipsed": int(np.sum(~valid_scan)),
            "mean_ro_all": float(np.mean(ro_valid)),
            "se_ro_all": float(np.std(ro_valid) / np.sqrt(ro_valid.size)),
            "mean_ro_low_inc_le30": float(np.mean(scan_ro[lo_i])) if np.any(lo_i) else 0.0,
            "mean_ro_high_inc_ge75": float(np.mean(scan_ro[hi_i])) if np.any(hi_i) else 0.0,
            "mean_ro_south_ge150": float(np.mean(scan_ro[south_p])) if np.any(south_p) else 0.0,
        },
        "fig4_bias_diagnostic": {
            "total_counts_asimov": BIAS_TOTAL_COUNTS,
            "scenario_a_ro_bol": float(
                (np.mean(sc_a_iso["tot_no"]) - np.mean(sc_a_iso["tot_occ"]))
                / np.mean(sc_a_iso["tot_no"])
            ),
            "scenario_b_ro_bol": float(
                (np.mean(sc_b_iso["tot_no"]) - np.mean(sc_b_iso["tot_occ"]))
                / np.mean(sc_b_iso["tot_no"])
            ),
            "scenario_a_asimov_occ": bias_a["asimov_occ"],
            "scenario_a_asimov_no_occ": bias_a["asimov_no"],
            "scenario_a_delta_nll_asimov": bias_a["delta_nll_asimov"],
            "scenario_b_asimov_occ": bias_b["asimov_occ"],
            "scenario_b_asimov_no_occ": bias_b["asimov_no"],
            "scenario_b_delta_nll_asimov": bias_b["delta_nll_asimov"],
            "scenario_a_trials_mean_no_occ": [
                float(x) for x in np.mean(bias_a["trials_no"], axis=0)
            ],
            "scenario_b_trials_mean_no_occ": [
                float(x) for x in np.mean(bias_b["trials_no"], axis=0)
            ],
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
