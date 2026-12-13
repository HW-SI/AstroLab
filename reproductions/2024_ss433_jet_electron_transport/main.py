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

# Scale settings: identical PDE and radiation code path across all scales.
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
ALPHA_E: float = 1.287e-3  # Table S5 shared electron efficiency
L_E_ERG_S: float = ALPHA_E * L_JET_ERG_S
GAMMA_E: float = 2.0  # Fixed fresh electron index (Table S5)
E_MIN_ERG: float = 10.0 * lr.MEV_TO_ERG
E_MAX_ERG: float = 6.0e3 * lr.TEV_TO_ERG
E_CUT_NOMINAL_TEV: float = 630.957  # Companion forward choice (Table S5 lower limit > 200 TeV)
E_CUT_LOWER_TEV: float = 200.0
AGE_YR: float = 1.0e4
AGE_S: float = AGE_YR * lr.YR_TO_S

B_EAST_G: float = 19.5e-6  # Table S5: 19.5 +/- 2.7 uG
B_WEST_G: float = 21.1e-6  # Table S5: 21.1 +/- 1.8 uG

# Injection base offsets from central binary (39.694, -2.245) deg.
BASE_OFFSET_DEG: dict[str, float] = {"east": 0.2750, "west": 0.2461}
BASE_OFFSET_PC: dict[str, float] = {k: v * DEG_TO_PC for k, v in BASE_OFFSET_DEG.items()}

# Dynamical fit parameters (Section 3.2 of survey / L251-254, L1480-1507).
V0_DECEL_C: float = 0.083
D100_DECEL_CGS: float = 2.3e28
V0_CONST_C: float = 0.061
D100_CONST_CGS: float = 4.7e27
DIFFUSION_DELTA: float = 1.0 / 3.0
U_SHOCK_C: float = 0.26  # Precessing launch speed u_1

# Spatial transport window [z_min, z_max] in pc relative to each jet base.
Z_MIN_PC: float = -40.0
Z_MAX_PC: float = 160.0

# Gamma-ray profile bands (TeV), Gaussian PSF sigmas (deg), and 0.14 deg extraction bin width.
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

# Analytic 4-component Galactic ISRF approximating Fig. S9A (central SS 433).
# Non-CMB components scale by 0.94 (east) and 1.06 (west) matching Fig. S9B.
ISRF_CENTRAL_COMPONENTS: list[tuple[float, float | None]] = [
    (2.725, None),  # Exact CMB Planck field (U ~ 0.260 eV/cm^3)
    (34.0, 0.65 * lr.EV_TO_ERG),  # Cold Galactic FIR dust
    (350.0, 0.12 * lr.EV_TO_ERG),  # Warm MIR / PAH dust
    (3300.0, 1.15 * lr.EV_TO_ERG),  # Galactic NIR / optical starlight
]
ISRF_GAL_SCALE: dict[str, float] = {"central": 1.0, "east": 0.94, "west": 1.06}

# Smooth analytic approximation to Fig. S14 deceleration profiles Lambda(z >= 0).
# Lambda(z) = floor + (1 - floor) / (1 + (z / z0)^p), clamped to 1 for z < 0.
S14_PARAMS: dict[str, tuple[float, float, float]] = {
    "east": (0.115, 17.5, 2.6),
    "west": (0.045, 12.2, 2.5),
}

# Published Table S2 (H.E.S.S. power laws), Table S4 (centroids), Effelsberg limits, knot offsets.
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


def solve_jet_model(
    side: str,
    mode: str,
    b_gauss: float,
    z_edges_cm: np.ndarray,
    e_edges_erg: np.ndarray,
    b_edges_erg_s: np.ndarray,
    q_centers_erg_s: np.ndarray,
    n_steps: int,
) -> dict[str, object]:
    """Run one 1D finite-age jet transport model (`decelerating`, `constant`, `pure_diffusion`)."""
    e_centers = np.sqrt(e_edges_erg[:-1] * e_edges_erg[1:])
    z_centers_cm = 0.5 * (z_edges_cm[:-1] + z_edges_cm[1:])
    de = np.diff(e_edges_erg)

    if mode == "decelerating":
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
    src = np.zeros((e_centers.size, z_centers_cm.size), dtype=np.float64)
    # Inject at the cell containing z = 0 (jet reappearance base).
    j_inj = int(np.argmin(np.abs(z_centers_cm)))
    src[:, j_inj] = q_centers_erg_s * de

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
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int | None]]:
    """Project spatial electron counts to PSF-convolved box fluxes and continuous density.

    Returns `(box_flux_cm2_s, density_per_deg, moments_deg)` on `theta_eval_deg`.
    """
    # Photon flux emitted by each spatial cell in cm^-2 s^-1.
    cell_flux = (band_kernel_rate @ cell_number) / (4.0 * np.pi * DISTANCE_CM**2)
    z_edges_deg = z_edges_cm / (DEG_TO_PC * lr.PC_TO_CM)
    offset = BASE_OFFSET_DEG[side]
    if side == "east":
        theta_edges = offset + z_edges_deg
        dtheta = np.diff(theta_edges)
        raw_density = cell_flux / dtheta
        outward_sign = 1.0
    else:
        # Reverse order so theta_edges is strictly increasing on the negative western axis.
        theta_edges = -(offset + z_edges_deg)[::-1]
        dtheta = np.diff(theta_edges)
        raw_density = cell_flux[::-1] / dtheta
        outward_sign = -1.0

    # Smooth box-integrated curve matching Fig. 4's 0.14 deg extraction window.
    box_flux = np.empty_like(theta_eval_deg, dtype=np.float64)
    half_box = 0.5 * BOX_WIDTH_DEG
    for i, th in enumerate(theta_eval_deg):
        box_flux[i] = t1d.convolve_profile_gaussian_bins(
            theta_edges, raw_density, np.array([th - half_box, th + half_box]), sigma_psf_deg
        )[0]

    # Fine-bin PSF-convolved angular density for accurate spatial moments.
    fine_edges = np.linspace(-1.0, 1.0, 401)
    fine_centers = 0.5 * (fine_edges[:-1] + fine_edges[1:])
    fine_flux = t1d.convolve_profile_gaussian_bins(
        theta_edges, raw_density, fine_edges, sigma_psf_deg
    )
    fine_density = fine_flux / np.diff(fine_edges)
    # Restrict moment integration to the active side of the binary.
    side_mask = fine_centers >= 0.0 if side == "east" else fine_centers <= 0.0
    moments = t1d.profile_spatial_moments(
        fine_centers[side_mask], fine_density[side_mask], outward_sign=outward_sign
    )
    return box_flux, fine_density, moments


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
    # dPhi/dk = (1 / (4 pi d^2)) sum_i M_i R(k, E_i); k^2 dPhi/dk in erg cm^-2 s^-1 -> / TEV_TO_ERG.
    pref = (k_erg * k_erg) / (4.0 * np.pi * DISTANCE_CM**2 * lr.TEV_TO_ERG)
    sed_syn = pref * (r_syn @ electron_number_per_cell)
    sed_ic = pref * (r_ic @ electron_number_per_cell)
    return sed_syn, sed_ic


def run_reproduction(scale_name: str, out_dir: Path, make_plots: bool = True) -> dict[str, object]:
    """Execute the full SS 433 leptonic transport & radiation calculation."""
    t_start = time.perf_counter()
    cfg = SCALES[scale_name]

    # 1. Grids (strict Gaussian cgs).
    z_edges_pc = np.linspace(Z_MIN_PC, Z_MAX_PC, cfg["n_z"] + 1)
    z_edges_cm = z_edges_pc * lr.PC_TO_CM
    e_edges_erg = np.geomspace(E_MIN_ERG, E_MAX_ERG, cfg["n_e"] + 1)
    e_centers_erg = np.sqrt(e_edges_erg[:-1] * e_edges_erg[1:])
    de_erg = np.diff(e_edges_erg)

    seed_energy_erg = np.geomspace(1e-16, 2e-11, cfg["n_seed"])
    isrf_central = isrf_density(seed_energy_erg, "central")
    isrf_east = isrf_density(seed_energy_erg, "east")
    isrf_west = isrf_density(seed_energy_erg, "west")

    # 2. Cooling rates and Fig. S13 timescales (Eastern jet, B = 19.5 uG).
    b_fields = {"east": B_EAST_G, "west": B_WEST_G}
    isrf_map = {"east": isrf_east, "west": isrf_west}
    b_tot_edges = {
        s: lr.synchrotron_loss_rate(e_edges_erg, b_fields[s])
        + lr.ic_loss_rate(e_edges_erg, seed_energy_erg, isrf_map[s])
        for s in ("east", "west")
    }
    b_tot_c = {s: np.sqrt(b_tot_edges[s][:-1] * b_tot_edges[s][1:]) for s in ("east", "west")}

    # High-res electron grid for Fig. S13 timescales and one-zone SEDs.
    e_s13_erg = np.geomspace(1e-4 * lr.TEV_TO_ERG, 6e3 * lr.TEV_TO_ERG, 200)
    b_syn_s13 = lr.synchrotron_loss_rate(e_s13_erg, B_EAST_G)
    b_ic_s13 = lr.ic_loss_rate(e_s13_erg, seed_energy_erg, isrf_east)
    u_rad_east = float(trapezoid(seed_energy_erg * isrf_east, seed_energy_erg))
    b_ic_thomson_s13 = (
        (4.0 / 3.0) * lr.SIGMA_T_CM2 * lr.C_CGS * u_rad_east * ((e_s13_erg / lr.M_E_ERG) ** 2)
    )
    t_s13 = {
        "t_syn_yr": (e_s13_erg / b_syn_s13) / lr.YR_TO_S,
        "t_ic_yr": (e_s13_erg / b_ic_s13) / lr.YR_TO_S,
        "t_ic_thomson_yr": (e_s13_erg / b_ic_thomson_s13) / lr.YR_TO_S,
        "t_cool_yr": (e_s13_erg / (b_syn_s13 + b_ic_s13)) / lr.YR_TO_S,
        "t_acc_eta_001_yr": dsa_acceleration_time_s(e_s13_erg, B_EAST_G, 0.01) / lr.YR_TO_S,
        "t_acc_eta_01_yr": dsa_acceleration_time_s(e_s13_erg, B_EAST_G, 0.1) / lr.YR_TO_S,
        "t_acc_eta_1_yr": dsa_acceleration_time_s(e_s13_erg, B_EAST_G, 1.0) / lr.YR_TO_S,
    }

    # 3. Injection spectrum & finite-age one-zone SEDs (Fig. S10 + S11 age sweep).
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
            k_sed_erg, e_centers_erg, n1z[s] * de_erg, b_fields[s], seed_energy_erg, isrf_map[s]
        )
        sed_arrays[f"sed_1z_{s}_syn"], sed_arrays[f"sed_1z_{s}_ic"] = syn, ic

    # Fig. S11 duration sensitivity on eastern jet (1, 3, 10, 30, 100 kyr).
    age_sweep_kyr = np.array([1.0, 3.0, 10.0, 30.0, 100.0])
    r_ic_east_sed = lr.ic_photon_kernel(k_sed_erg, e_centers_erg, seed_energy_erg, isrf_east)
    pref_sed = (k_sed_erg * k_sed_erg) / (4.0 * np.pi * DISTANCE_CM**2 * lr.TEV_TO_ERG)
    sed_age_ic = np.zeros((age_sweep_kyr.size, k_sed_tev.size), dtype=np.float64)
    for idx_a, age_kyr in enumerate(age_sweep_kyr):
        n_a = lr.finite_age_one_zone_spectrum(
            e_centers_erg, q_centers, b_tot_c["east"], age_kyr * 1e3 * lr.YR_TO_S
        )
        sed_age_ic[idx_a] = pref_sed * (r_ic_east_sed @ (n_a * de_erg))

    # Cutoff lower-limit sensitivity (E_cut = 200 TeV vs 631 TeV).
    q_cut200 = lr.cutoff_power_law_injection(
        e_centers_erg, GAMMA_E, E_CUT_LOWER_TEV * lr.TEV_TO_ERG, L_E_ERG_S, E_MIN_ERG
    )
    n1z_cut200 = lr.finite_age_one_zone_spectrum(e_centers_erg, q_cut200, b_tot_c["east"], AGE_S)
    sed_arrays["sed_cut200_east_syn"], sed_arrays["sed_cut200_east_ic"] = compute_sed_tev_cm2_s(
        k_sed_erg, e_centers_erg, n1z_cut200 * de_erg, B_EAST_G, seed_energy_erg, isrf_east
    )

    # 4. Precompute band-integrated IC photon emission rates per electron for East and West.
    band_rates: dict[str, dict[str, np.ndarray]] = {"east": {}, "west": {}}
    for side in ("east", "west"):
        for bname, k_lo_tev, k_hi_tev in BANDS_TEV:
            k_band_erg = np.geomspace(k_lo_tev, k_hi_tev, cfg["n_k_band"]) * lr.TEV_TO_ERG
            r_band = lr.ic_photon_kernel(k_band_erg, e_centers_erg, seed_energy_erg, isrf_map[side])
            band_rates[side][bname] = trapezoid(r_band, k_band_erg, axis=0)

    # 5. Solve 1D finite-age PDE for all three dynamical models on both East and West jets.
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
                side,
                mode,
                b_fields[side],
                z_edges_cm,
                e_edges_erg,
                b_tot_edges[side],
                q_centers,
                cfg["n_steps"],
            )
            ledgers[mode][side] = sol["ledger"]
            cell_num = sol["cell_number"]
            if mode == "decelerating":
                pde_total_e[side] = np.sum(cell_num, axis=1)

            for b_idx, (bname, _, _) in enumerate(BANDS_TEV):
                box_flux, _, mom = project_band_profile(
                    side,
                    z_edges_cm,
                    cell_num,
                    band_rates[side][bname],
                    theta_eval_deg,
                    PSF_SIGMA_DEG[side][b_idx],
                )
                key = f"prof_{mode}_{bname}"
                profiles[key] = profiles.get(key, np.zeros_like(theta_eval_deg)) + box_flux
                moments_summary[mode][side][bname] = mom

    for s in ("east", "west"):
        syn, ic = compute_sed_tev_cm2_s(
            k_sed_erg, e_centers_erg, pde_total_e[s], b_fields[s], seed_energy_erg, isrf_map[s]
        )
        sed_arrays[f"sed_pde_{s}_syn"], sed_arrays[f"sed_pde_{s}_ic"] = syn, ic

    # 6. Scale-separation diagnostic: R(E) = 2 D(E) / (t_cool(E) v_0^2) (tests L1495 claim).
    e_diag_tev = np.geomspace(1.0, 400.0, 120)
    e_diag_erg = e_diag_tev * lr.TEV_TO_ERG
    d_diag_decel = D100_DECEL_CGS * ((e_diag_tev / 100.0) ** DIFFUSION_DELTA)
    d_diag_const = D100_CONST_CGS * ((e_diag_tev / 100.0) ** DIFFUSION_DELTA)
    b_syn_20 = lr.synchrotron_loss_rate(e_diag_erg, 20.0e-6)
    b_ic_c = lr.ic_loss_rate(e_diag_erg, seed_energy_erg, isrf_central)
    t_syn_20 = e_diag_erg / b_syn_20
    t_tot_20 = e_diag_erg / (b_syn_20 + b_ic_c)
    scale_sep_decel_syn = 2.0 * d_diag_decel / (t_syn_20 * (V0_DECEL_C * lr.C_CGS) ** 2)
    scale_sep_decel_tot = 2.0 * d_diag_decel / (t_tot_20 * (V0_DECEL_C * lr.C_CGS) ** 2)
    scale_sep_const_tot = 2.0 * d_diag_const / (t_tot_20 * (V0_CONST_C * lr.C_CGS) ** 2)

    # S14 analytic profiles for plotting.
    s14_theta_e = np.linspace(BASE_OFFSET_DEG["east"], 0.76, 120)
    s14_theta_w = np.linspace(BASE_OFFSET_DEG["west"], 0.66, 120)
    s14_lam_e = deceleration_profile((s14_theta_e - BASE_OFFSET_DEG["east"]) * DEG_TO_PC, "east")
    s14_lam_w = deceleration_profile((s14_theta_w - BASE_OFFSET_DEG["west"]) * DEG_TO_PC, "west")

    elapsed_s = time.perf_counter() - t_start

    # Compact numerical arrays saved for figures.py and verify.py.
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "e_centers_tev": e_centers_erg / lr.TEV_TO_ERG,
        "e_s13_tev": e_s13_erg / lr.TEV_TO_ERG,
        "seed_energy_erg": seed_energy_erg,
        "isrf_central_erg_cm3": (seed_energy_erg**2) * isrf_central,
        "isrf_east_erg_cm3": (seed_energy_erg**2) * isrf_east,
        "isrf_west_erg_cm3": (seed_energy_erg**2) * isrf_west,
        "k_sed_tev": k_sed_tev,
        "age_sweep_kyr": age_sweep_kyr,
        "sed_age_ic": sed_age_ic,
        "n1z_east_erg_inv": n1z["east"],
        "npde_east_erg_inv": pde_total_e["east"] / de_erg,
        "theta_eval_deg": theta_eval_deg,
        "s14_theta_e": s14_theta_e,
        "s14_theta_w": s14_theta_w,
        "s14_lam_e": s14_lam_e,
        "s14_lam_w": s14_lam_w,
        "e_diag_tev": e_diag_tev,
        "scale_sep_decel_syn": scale_sep_decel_syn,
        "scale_sep_decel_tot": scale_sep_decel_tot,
        "scale_sep_const_tot": scale_sep_const_tot,
    }
    arrays.update(t_s13)
    arrays.update(sed_arrays)
    arrays.update(profiles)
    np.savez_compressed(out_dir / "results.npz", **arrays)

    # Diagnostic summary numbers.
    idx_100 = int(np.argmin(np.abs(e_diag_tev - 100.0)))
    idx_1tev = int(np.argmin(np.abs(k_sed_tev - 1.0)))
    idx_10tev = int(np.argmin(np.abs(k_sed_tev - 10.0)))
    idx_11cm = int(np.argmin(np.abs(k_sed_tev - 1.13e-17)))  # 2.7 GHz (11 cm)
    summary = {
        "scale": scale_name,
        "grid": cfg,
        "runtime_s": round(elapsed_s, 3),
        "u_rad_ev_cm3": {
            "central": round(
                float(trapezoid(seed_energy_erg * isrf_central, seed_energy_erg)) / lr.EV_TO_ERG, 4
            ),
            "east": round(u_rad_east / lr.EV_TO_ERG, 4),
            "west": round(
                float(trapezoid(seed_energy_erg * isrf_west, seed_energy_erg)) / lr.EV_TO_ERG, 4
            ),
        },
        "sed_benchmarks_tev_cm2_s": {
            "east_ic_1tev": float(sed_arrays["sed_1z_east_ic"][idx_1tev]),
            "east_ic_10tev": float(sed_arrays["sed_1z_east_ic"][idx_10tev]),
            "west_ic_1tev": float(sed_arrays["sed_1z_west_ic"][idx_1tev]),
            "west_ic_10tev": float(sed_arrays["sed_1z_west_ic"][idx_10tev]),
            "east_11cm_syn": float(sed_arrays["sed_1z_east_syn"][idx_11cm]),
            "west_11cm_syn": float(sed_arrays["sed_1z_west_syn"][idx_11cm]),
        },
        "scale_separation_at_100tev_20uG": {
            "decel_syn_only": float(scale_sep_decel_syn[idx_100]),
            "decel_syn_plus_ic": float(scale_sep_decel_tot[idx_100]),
            "const_syn_plus_ic": float(scale_sep_const_tot[idx_100]),
        },
        "moments_deg": moments_summary,
        "ledgers": ledgers,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if make_plots:
        import figures  # sibling figures.py

        figures.generate_all_figures(out_dir)

    print(f"SS 433 ({scale_name}) completed in {elapsed_s:.2f} s -> {out_dir}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce H.E.S.S. (2024) SS 433 jet transport.")
    parser.add_argument("--scale", choices=tuple(SCALES), default="default")
    add_output_argument(parser)
    parser.add_argument("--no-plots", action="store_true", help="Skip figure rendering.")
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out)
    run_reproduction(args.scale, out_dir, make_plots=not args.no_plots)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
