"""Reproduction of H.E.S.S. Collaboration (2024), Science 383, 402 (arXiv:2401.16019).

Models relativistic electron acceleration, radiative cooling (isotropic synchrotron +
Blumenthal-Gould Klein-Nishina inverse Compton), and finite-age 1D advection-diffusion-
cooling transport in the eastern and western outer jets of SS 433.

Run:
    ./.conda/bin/python reproductions/2024_ss433_jet_electron_transport/main.py \
        [--scale test|default|paper] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from astrolab import leptonic_radiation as lr
from astrolab import transport_1d as t1d
from astrolab._io import add_output_argument, output_directory

SCALES: dict[str, dict[str, int]] = {
    "test": {"n_z": 160, "n_e": 180, "n_steps": 240, "n_seed": 140, "n_k_sed": 150, "n_k_band": 24},
    "default": {
        "n_z": 400,
        "n_e": 220,
        "n_steps": 800,
        "n_seed": 200,
        "n_k_sed": 220,
        "n_k_band": 36,
    },
    "paper": {
        "n_z": 800,
        "n_e": 280,
        "n_steps": 2000,
        "n_seed": 300,
        "n_k_sed": 280,
        "n_k_band": 48,
    },
}

# Paper physical constants & Table S5 parameters (arXiv:2401.16019).
DISTANCE_PC: float = 5500.0
DISTANCE_CM: float = DISTANCE_PC * lr.PC_TO_CM
DEG_TO_PC: float = DISTANCE_PC * np.pi / 180.0
L_JET_ERG_S: float = 1.0e39
ALPHA_E: float = 1.287e-3
L_E_ERG_S: float = ALPHA_E * L_JET_ERG_S
GAMMA_E: float = 2.0
E_MIN_ERG: float = 10.0 * lr.MEV_TO_ERG
E_MAX_ERG: float = 6.0e3 * lr.TEV_TO_ERG
E_CUT_NOMINAL_TEV: float = 630.957
E_CUT_LOWER_TEV: float = 200.0
AGE_YR: float = 1.0e4
AGE_S: float = AGE_YR * lr.YR_TO_S

B_FIELDS_G: dict[str, float] = {"east": 19.5e-6, "west": 21.1e-6}
BASE_OFFSET_DEG: dict[str, float] = {"east": 0.2750, "west": 0.2461}
BASE_OFFSET_PC: dict[str, float] = {k: v * DEG_TO_PC for k, v in BASE_OFFSET_DEG.items()}

V0_DECEL_C: float = 0.083
D100_DECEL_CGS: float = 2.3e28
V0_CONST_C: float = 0.061
D100_CONST_CGS: float = 4.7e27
DIFFUSION_DELTA: float = 1.0 / 3.0
U_SHOCK_C: float = 0.26
Z_MIN_PC: float = -40.0
Z_MAX_PC: float = 160.0

BANDS_TEV: list[tuple[str, float, float]] = [
    ("low", 0.8, 2.5),
    ("mid", 2.5, 10.0),
    ("high", 10.0, 100.0),
]
PSF_SIGMA_DEG: dict[str, tuple[float, float, float]] = {
    "east": (0.05051, 0.04927, 0.064235),
    "west": (0.05064, 0.04881, 0.067575),
}
BOX_WIDTH_DEG: float = 0.14

# Self-contained 4-component Galactic ISRF approximation to Fig. S9A/B.
ISRF_CENTRAL_COMPONENTS: list[tuple[float, float | None]] = [
    (2.725, None),
    (34.0, 0.65 * lr.EV_TO_ERG),
    (350.0, 0.12 * lr.EV_TO_ERG),
    (3300.0, 1.15 * lr.EV_TO_ERG),
]
ISRF_GAL_SCALE: dict[str, float] = {"central": 1.0, "east": 0.94, "west": 1.06}

# Smooth analytic approximation to Fig. S14 deceleration profiles Lambda(z >= 0).
S14_PARAMS: dict[str, tuple[float, float, float]] = {
    "east": (0.115, 17.5, 2.6),
    "west": (0.045, 12.2, 2.5),
}

TABLE_S2: dict[str, dict[str, float]] = {
    "east": {"phi0": 2.30e-13, "phi0_err": 0.66e-13, "gamma": 2.19, "gamma_err": 0.17},
    "west": {"phi0": 2.83e-13, "phi0_err": 0.80e-13, "gamma": 2.40, "gamma_err": 0.20},
}
TABLE_S4_DEG: dict[str, list[tuple[float, float]]] = {
    "east": [(0.428, 0.046), (0.575, 0.021), (0.424, 0.037)],
    "west": [(0.510, 0.032), (0.433, 0.037), (0.323, 0.011)],
}
EFFELSBERG_11CM_UL_TEV_CM2_S: dict[str, float] = {"east": 7.084e-14, "west": 1.367e-13}
KNOTS_DEG: dict[str, float] = {"w2": -0.535, "w1": -0.300, "e1": 0.455, "e2": 0.635}


def isrf_density(seed_energy_erg: np.ndarray, site: str) -> np.ndarray:
    """Evaluate the 4-component Galactic ISRF approximation at central/east/west site."""
    scale = ISRF_GAL_SCALE[site]
    comps = [ISRF_CENTRAL_COMPONENTS[0]] + [
        (t_k, u_erg * scale if u_erg is not None else None)
        for t_k, u_erg in ISRF_CENTRAL_COMPONENTS[1:]
    ]
    return lr.composite_thermal_field(seed_energy_erg, comps)


def deceleration_profile(z_pc: np.ndarray, side: str) -> np.ndarray:
    """Smooth analytic approximation to Fig. S14 deceleration shape Lambda(z)."""
    floor, z0_pc, power = S14_PARAMS[side]
    z_pos = np.maximum(np.asarray(z_pc, dtype=np.float64), 0.0)
    return floor + (1.0 - floor) / (1.0 + (z_pos / z0_pc) ** power)


def dsa_acceleration_time_s(
    electron_energy_erg: np.ndarray, b_gauss: float, eta: float, u1_c: float = U_SHOCK_C
) -> np.ndarray:
    """Eq. S1 diffusive shock acceleration timescale t_acc = 8 D_Bohm / (eta u_1^2)."""
    r_g = electron_energy_erg / (lr.E_CHARGE_ESU * b_gauss)
    d_bohm = r_g * lr.C_CGS / 3.0
    u1 = u1_c * lr.C_CGS
    return 8.0 * d_bohm / (eta * u1 * u1)


def deposit_point_source(z_centers_cm: np.ndarray, q_per_cell_s: np.ndarray) -> np.ndarray:
    """Deposit a point source at z = 0 onto bracketing cells preserving 0th and 1st moments."""
    src = np.zeros((q_per_cell_s.size, z_centers_cm.size), dtype=np.float64)
    j_hi = int(np.searchsorted(z_centers_cm, 0.0))
    if j_hi == 0 or j_hi >= z_centers_cm.size:
        raise ValueError("z_centers_cm must bracket z = 0.0")
    j_lo = j_hi - 1
    w_hi = float((0.0 - z_centers_cm[j_lo]) / (z_centers_cm[j_hi] - z_centers_cm[j_lo]))
    src[:, j_lo] = (1.0 - w_hi) * q_per_cell_s
    src[:, j_hi] = w_hi * q_per_cell_s
    return src


def solve_jet_model(
    side: str,
    mode: str,
    z_edges_cm: np.ndarray,
    e_edges_erg: np.ndarray,
    b_edges_erg_s: np.ndarray,
    q_centers_erg_s: np.ndarray,
    n_steps: int,
    velocity_override_cm_s: np.ndarray | None = None,
) -> dict[str, object]:
    """Run one 1D finite-age jet transport model (`decelerating`, `constant`, `pure_diffusion`)."""
    e_centers = np.sqrt(e_edges_erg[:-1] * e_edges_erg[1:])
    z_centers_cm = 0.5 * (z_edges_cm[:-1] + z_edges_cm[1:])
    de = np.diff(e_edges_erg)

    if velocity_override_cm_s is not None:
        v_faces = velocity_override_cm_s
        d100 = D100_DECEL_CGS
    elif mode == "decelerating":
        v_faces = (V0_DECEL_C * lr.C_CGS) * deceleration_profile(z_edges_cm / lr.PC_TO_CM, side)
        d100 = D100_DECEL_CGS
    elif mode == "constant":
        v_faces = np.full(z_edges_cm.size, V0_CONST_C * lr.C_CGS)
        d100 = D100_CONST_CGS
    elif mode == "pure_diffusion":
        v_faces = np.zeros(z_edges_cm.size)
        d100 = D100_DECEL_CGS
    else:
        raise ValueError(f"unknown jet transport mode: {mode!r}")

    diff_e = d100 * ((e_centers / (100.0 * lr.TEV_TO_ERG)) ** DIFFUSION_DELTA)
    src = deposit_point_source(z_centers_cm, q_centers_erg_s * de)
    return t1d.solve_advection_diffusion_cooling_1d(
        z_edges_cm=z_edges_cm,
        energy_edges_erg=e_edges_erg,
        velocity_faces_cm_s=v_faces,
        diffusion_cm2_s=diff_e,
        loss_rate_edges_erg_s=b_edges_erg_s,
        source_rate_per_cell=src,
        total_time_s=AGE_S,
        n_steps=n_steps,
    )


def project_band_profile(
    side: str,
    z_edges_cm: np.ndarray,
    cell_number: np.ndarray,
    band_kernel_rate: np.ndarray,
    theta_eval_deg: np.ndarray,
    sigma_psf_deg: float,
) -> tuple[np.ndarray, dict[str, float | int | None]]:
    """Project spatial electron counts to PSF-convolved box fluxes and finite-volume moments."""
    cell_flux = (band_kernel_rate @ cell_number) / (4.0 * np.pi * DISTANCE_CM**2)
    z_edges_deg = z_edges_cm / (DEG_TO_PC * lr.PC_TO_CM)
    offset = BASE_OFFSET_DEG[side]
    if side == "east":
        theta_edges = offset + z_edges_deg
        raw_density = cell_flux / np.diff(theta_edges)
        outward_sign = 1.0
    else:
        theta_edges = -(offset + z_edges_deg)[::-1]
        raw_density = cell_flux[::-1] / np.diff(theta_edges)
        outward_sign = -1.0

    # Smooth 0.14 deg box-integrated curve matching Fig. 4.
    half_box = 0.5 * BOX_WIDTH_DEG
    box_flux = np.array(
        [
            t1d.convolve_profile_gaussian_bins(
                theta_edges, raw_density, np.array([th - half_box, th + half_box]), sigma_psf_deg
            )[0]
            for th in theta_eval_deg
        ],
        dtype=np.float64,
    )

    # Full-support finite-volume grid [-2.5, 2.5] deg + [0, 1] deg observational window moments.
    full_edges = np.linspace(-2.5, 2.5, 1001)
    full_centers = 0.5 * (full_edges[:-1] + full_edges[1:])
    full_w = np.diff(full_edges)
    full_density = (
        t1d.convolve_profile_gaussian_bins(theta_edges, raw_density, full_edges, sigma_psf_deg)
        / full_w
    )
    mom_full = t1d.profile_spatial_moments(
        full_centers, full_density, outward_sign=outward_sign, cell_widths=full_w
    )
    win = (
        (full_centers >= 0.0) & (full_centers <= 1.0)
        if side == "east"
        else (full_centers <= 0.0) & (full_centers >= -1.0)
    )
    mom_win = t1d.profile_spatial_moments(
        full_centers[win], full_density[win], outward_sign=outward_sign, cell_widths=full_w[win]
    )
    mom_full["centroid_1deg"] = mom_win["centroid"]
    mom_full["contained_fraction_1deg"] = float(mom_win["total_flux"] / mom_full["total_flux"])
    return box_flux, mom_full


def compute_sed_tev_cm2_s(
    k_erg: np.ndarray,
    e_centers_erg: np.ndarray,
    electron_number_per_cell: np.ndarray,
    b_gauss: float,
    seed_energy_erg: np.ndarray,
    seed_density_cgs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute synchrotron and IC SED `k^2 dPhi/dk` in `TeV cm^-2 s^-1`."""
    r_syn = lr.synchrotron_kernel_isotropic(k_erg, e_centers_erg, b_gauss)
    r_ic = lr.ic_photon_kernel(k_erg, e_centers_erg, seed_energy_erg, seed_density_cgs)
    pref = (k_erg * k_erg) / (4.0 * np.pi * DISTANCE_CM**2 * lr.TEV_TO_ERG)
    return pref * (r_syn @ electron_number_per_cell), pref * (r_ic @ electron_number_per_cell)


def run_reproduction(scale_name: str, out_dir: Path, make_plots: bool = True) -> dict[str, object]:
    """Execute the full SS 433 leptonic transport & radiation calculation."""
    t_start = time.perf_counter()
    cfg = SCALES[scale_name]

    z_edges_cm = np.linspace(Z_MIN_PC, Z_MAX_PC, cfg["n_z"] + 1) * lr.PC_TO_CM
    e_edges_erg = np.geomspace(E_MIN_ERG, E_MAX_ERG, cfg["n_e"] + 1)
    e_centers_erg = np.sqrt(e_edges_erg[:-1] * e_edges_erg[1:])
    de_erg = np.diff(e_edges_erg)

    seed_energy_erg = np.geomspace(1e-16, 2e-11, cfg["n_seed"])
    isrf_map = {s: isrf_density(seed_energy_erg, s) for s in ("central", "east", "west")}

    b_tot_edges = {
        s: lr.synchrotron_loss_rate(e_edges_erg, B_FIELDS_G[s])
        + lr.ic_loss_rate(e_edges_erg, seed_energy_erg, isrf_map[s])
        for s in ("east", "west")
    }
    b_tot_c = {s: np.sqrt(b_tot_edges[s][:-1] * b_tot_edges[s][1:]) for s in ("east", "west")}

    # Fig. S13 timescales (East jet, B = 19.5 uG).
    e_s13_erg = np.geomspace(1e-4 * lr.TEV_TO_ERG, 6e3 * lr.TEV_TO_ERG, 200)
    b_syn_s13 = lr.synchrotron_loss_rate(e_s13_erg, B_FIELDS_G["east"])
    b_ic_s13 = lr.ic_loss_rate(e_s13_erg, seed_energy_erg, isrf_map["east"])
    u_rad = {
        s: float(trapezoid(seed_energy_erg * isrf_map[s], seed_energy_erg))
        for s in ("central", "east", "west")
    }
    b_ic_th = (
        (4.0 / 3.0) * lr.SIGMA_T_CM2 * lr.C_CGS * u_rad["east"] * ((e_s13_erg / lr.M_E_ERG) ** 2)
    )
    t_s13 = {
        "t_syn_yr": (e_s13_erg / b_syn_s13) / lr.YR_TO_S,
        "t_ic_yr": (e_s13_erg / b_ic_s13) / lr.YR_TO_S,
        "t_ic_thomson_yr": (e_s13_erg / b_ic_th) / lr.YR_TO_S,
        "t_cool_yr": (e_s13_erg / (b_syn_s13 + b_ic_s13)) / lr.YR_TO_S,
        "t_acc_eta_001_yr": dsa_acceleration_time_s(e_s13_erg, B_FIELDS_G["east"], 0.01)
        / lr.YR_TO_S,
        "t_acc_eta_01_yr": dsa_acceleration_time_s(e_s13_erg, B_FIELDS_G["east"], 0.1) / lr.YR_TO_S,
        "t_acc_eta_1_yr": dsa_acceleration_time_s(e_s13_erg, B_FIELDS_G["east"], 1.0) / lr.YR_TO_S,
    }

    # Finite-age one-zone SEDs (Fig. S10 + S11 age sweep + E_cut = 200 TeV).
    q_centers = lr.cutoff_power_law_injection(
        e_centers_erg, GAMMA_E, E_CUT_NOMINAL_TEV * lr.TEV_TO_ERG, L_E_ERG_S, E_MIN_ERG
    )
    n1z = {
        s: lr.finite_age_one_zone_spectrum(e_centers_erg, q_centers, b_tot_c[s], AGE_S)
        for s in ("east", "west")
    }
    k_sed_tev = np.geomspace(1e-18, 1e3, cfg["n_k_sed"])
    k_sed_erg = k_sed_tev * lr.TEV_TO_ERG
    sed_arrays: dict[str, np.ndarray] = {}
    for s in ("east", "west"):
        syn, ic = compute_sed_tev_cm2_s(
            k_sed_erg, e_centers_erg, n1z[s] * de_erg, B_FIELDS_G[s], seed_energy_erg, isrf_map[s]
        )
        sed_arrays[f"sed_1z_{s}_syn"], sed_arrays[f"sed_1z_{s}_ic"] = syn, ic

    age_sweep_kyr = np.array([1.0, 3.0, 10.0, 30.0, 100.0])
    r_ic_e_sed = lr.ic_photon_kernel(k_sed_erg, e_centers_erg, seed_energy_erg, isrf_map["east"])
    pref_sed = (k_sed_erg * k_sed_erg) / (4.0 * np.pi * DISTANCE_CM**2 * lr.TEV_TO_ERG)
    sed_age_ic = np.array(
        [
            pref_sed
            * (
                r_ic_e_sed
                @ (
                    lr.finite_age_one_zone_spectrum(
                        e_centers_erg, q_centers, b_tot_c["east"], age_kyr * 1e3 * lr.YR_TO_S
                    )
                    * de_erg
                )
            )
            for age_kyr in age_sweep_kyr
        ]
    )

    q_cut200 = lr.cutoff_power_law_injection(
        e_centers_erg, GAMMA_E, E_CUT_LOWER_TEV * lr.TEV_TO_ERG, L_E_ERG_S, E_MIN_ERG
    )
    n1z_200 = lr.finite_age_one_zone_spectrum(e_centers_erg, q_cut200, b_tot_c["east"], AGE_S)
    sed_arrays["sed_cut200_east_syn"], sed_arrays["sed_cut200_east_ic"] = compute_sed_tev_cm2_s(
        k_sed_erg,
        e_centers_erg,
        n1z_200 * de_erg,
        B_FIELDS_G["east"],
        seed_energy_erg,
        isrf_map["east"],
    )

    # Precompute band-integrated IC photon emission rates per electron.
    band_rates: dict[str, dict[str, np.ndarray]] = {"east": {}, "west": {}}
    for side in ("east", "west"):
        for bname, k_lo, k_hi in BANDS_TEV:
            k_band = np.geomspace(k_lo, k_hi, cfg["n_k_band"]) * lr.TEV_TO_ERG
            r_band = lr.ic_photon_kernel(k_band, e_centers_erg, seed_energy_erg, isrf_map[side])
            band_rates[side][bname] = trapezoid(r_band, k_band, axis=0)

    # Solve 1D finite-age PDE for all three dynamical modes on both jets.
    theta_eval_deg = np.linspace(-0.8, 0.8, 161)
    profiles: dict[str, np.ndarray] = {}
    moments_summary: dict[str, dict[str, dict[str, dict[str, float | int | None]]]] = {}
    ledgers: dict[str, dict[str, dict[str, float]]] = {}
    pde_total_e: dict[str, np.ndarray] = {}

    for mode in ("decelerating", "constant", "pure_diffusion"):
        moments_summary[mode] = {"east": {}, "west": {}}
        ledgers[mode] = {}
        for side in ("east", "west"):
            sol = solve_jet_model(
                side, mode, z_edges_cm, e_edges_erg, b_tot_edges[side], q_centers, cfg["n_steps"]
            )
            ledgers[mode][side] = sol["ledger"]
            cell_num = sol["cell_number"]
            if mode == "decelerating":
                pde_total_e[side] = np.sum(cell_num, axis=1)

            for b_idx, (bname, _, _) in enumerate(BANDS_TEV):
                box_flux, mom = project_band_profile(
                    side,
                    z_edges_cm,
                    cell_num,
                    band_rates[side][bname],
                    theta_eval_deg,
                    PSF_SIGMA_DEG[side][b_idx],
                )
                profiles[f"prof_{mode}_{side}_{bname}"] = box_flux
                tot_key = f"prof_{mode}_{bname}"
                profiles[tot_key] = profiles.get(tot_key, np.zeros_like(theta_eval_deg)) + box_flux
                moments_summary[mode][side][bname] = mom

    for s in ("east", "west"):
        syn, ic = compute_sed_tev_cm2_s(
            k_sed_erg, e_centers_erg, pde_total_e[s], B_FIELDS_G[s], seed_energy_erg, isrf_map[s]
        )
        sed_arrays[f"sed_pde_{s}_syn"], sed_arrays[f"sed_pde_{s}_ic"] = syn, ic

    # Exact-energy SED benchmarks (2.7 GHz = 11 cm, 1.0 TeV, 10.0 TeV) independent of n_k_sed.
    k_exact_erg = np.array(
        [lr.H_PLANCK_ERG_S * (lr.C_CGS / 11.0), 1.0 * lr.TEV_TO_ERG, 10.0 * lr.TEV_TO_ERG]
    )
    exact_sed = {}
    for s in ("east", "west"):
        syn_x, ic_x = compute_sed_tev_cm2_s(
            k_exact_erg, e_centers_erg, n1z[s] * de_erg, B_FIELDS_G[s], seed_energy_erg, isrf_map[s]
        )
        exact_sed[f"{s}_11cm_syn"] = float(syn_x[0])
        exact_sed[f"{s}_ic_1tev"] = float(ic_x[1])
        exact_sed[f"{s}_ic_10tev"] = float(ic_x[2])

    # Scale-separation curve and exact 100.0 TeV benchmark (L1495 check).
    e_diag_tev = np.geomspace(1.0, 400.0, 120)
    e_diag_erg = e_diag_tev * lr.TEV_TO_ERG
    b_syn_20 = lr.synchrotron_loss_rate(e_diag_erg, 20.0e-6)
    b_ic_c = lr.ic_loss_rate(e_diag_erg, seed_energy_erg, isrf_map["central"])
    t_syn_20, t_tot_20 = e_diag_erg / b_syn_20, e_diag_erg / (b_syn_20 + b_ic_c)
    d_decel = D100_DECEL_CGS * ((e_diag_tev / 100.0) ** DIFFUSION_DELTA)
    d_const = D100_CONST_CGS * ((e_diag_tev / 100.0) ** DIFFUSION_DELTA)

    e100_erg = np.array([100.0 * lr.TEV_TO_ERG])
    b_syn_100 = float(lr.synchrotron_loss_rate(e100_erg, 20.0e-6)[0])
    b_ic_100 = float(lr.ic_loss_rate(e100_erg, seed_energy_erg, isrf_map["central"])[0])
    t_syn_100, t_tot_100 = float(e100_erg[0] / b_syn_100), float(
        e100_erg[0] / (b_syn_100 + b_ic_100)
    )

    s14_theta_e = np.linspace(BASE_OFFSET_DEG["east"], 0.76, 120)
    s14_theta_w = np.linspace(BASE_OFFSET_DEG["west"], 0.66, 120)
    elapsed_s = time.perf_counter() - t_start

    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "e_centers_tev": e_centers_erg / lr.TEV_TO_ERG,
        "e_edges_erg": e_edges_erg,
        "e_s13_tev": e_s13_erg / lr.TEV_TO_ERG,
        "seed_energy_erg": seed_energy_erg,
        "isrf_central_erg_cm3": (seed_energy_erg**2) * isrf_map["central"],
        "isrf_east_erg_cm3": (seed_energy_erg**2) * isrf_map["east"],
        "isrf_west_erg_cm3": (seed_energy_erg**2) * isrf_map["west"],
        "k_sed_tev": k_sed_tev,
        "age_sweep_kyr": age_sweep_kyr,
        "sed_age_ic": sed_age_ic,
        "n1z_east_erg_inv": n1z["east"],
        "n1z_west_erg_inv": n1z["west"],
        "npde_east_erg_inv": pde_total_e["east"] / de_erg,
        "npde_west_erg_inv": pde_total_e["west"] / de_erg,
        "theta_eval_deg": theta_eval_deg,
        "s14_theta_e": s14_theta_e,
        "s14_theta_w": s14_theta_w,
        "s14_lam_e": deceleration_profile(
            (s14_theta_e - BASE_OFFSET_DEG["east"]) * DEG_TO_PC, "east"
        ),
        "s14_lam_w": deceleration_profile(
            (s14_theta_w - BASE_OFFSET_DEG["west"]) * DEG_TO_PC, "west"
        ),
        "e_diag_tev": e_diag_tev,
        "scale_sep_decel_syn": 2.0 * d_decel / (t_syn_20 * (V0_DECEL_C * lr.C_CGS) ** 2),
        "scale_sep_decel_tot": 2.0 * d_decel / (t_tot_20 * (V0_DECEL_C * lr.C_CGS) ** 2),
        "scale_sep_const_tot": 2.0 * d_const / (t_tot_20 * (V0_CONST_C * lr.C_CGS) ** 2),
    }
    arrays.update(t_s13)
    arrays.update(sed_arrays)
    arrays.update(profiles)
    np.savez_compressed(out_dir / "results.npz", **arrays)

    summary = {
        "scale": scale_name,
        "grid": cfg,
        "runtime_s": round(elapsed_s, 3),
        "u_rad_ev_cm3": {s: round(u_rad[s] / lr.EV_TO_ERG, 4) for s in ("central", "east", "west")},
        "sed_benchmarks_tev_cm2_s": exact_sed,
        "scale_separation_at_100tev_20uG": {
            "decel_syn_only": 2.0 * D100_DECEL_CGS / (t_syn_100 * (V0_DECEL_C * lr.C_CGS) ** 2),
            "decel_syn_plus_ic": 2.0 * D100_DECEL_CGS / (t_tot_100 * (V0_DECEL_C * lr.C_CGS) ** 2),
            "const_syn_plus_ic": 2.0 * D100_CONST_CGS / (t_tot_100 * (V0_CONST_C * lr.C_CGS) ** 2),
        },
        "moments_deg": moments_summary,
        "ledgers": ledgers,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if make_plots:
        import figures

        figures.generate_all_figures(out_dir)

    print(f"SS 433 ({scale_name}) completed in {elapsed_s:.2f} s -> {out_dir}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce H.E.S.S. (2024) SS 433 jet transport.")
    parser.add_argument("--scale", choices=tuple(SCALES), default="default")
    add_output_argument(parser)
    parser.add_argument("--no-plots", action="store_true", help="Skip figure rendering.")
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out, scale=args.scale)
    run_reproduction(args.scale, out_dir, make_plots=not args.no_plots)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
