"""Cold-run reproduction & audit of Kantzas & Calore (2024), A&A 690, A87.

Independently reproduces and audits the Galactic quiescent black hole X-ray
binary (qBHXB) multi-messenger population study:

1. Exact analytic and finite-boundary 3D spatial normalizations for all four
   Appendix B models (Lorimer disc, GC Gaussian, spherical bulge, Cao-style
   boxy bulge K_0(r_s)), preserving `printed`, `quoted`, and `normalized`
   branches.
2. A0620-00 jet energetics audit (Table 1 vs Table 2) and an explicitly
   documented physics-motivated semi-analytic BHJet / MLJet photon + neutrino
   SED surrogate (with 0.5x/1x/2x parameter sensitivity ledger) built using
   `astrolab.jet_thermodynamics`, `astrolab.hadronic_pp`, and
   `astrolab.hadronic_radiation` under a unified kinetic-energy proton
   convention (`T_p >= 1 GeV`).
3. Three-component Galactic population synthesis (disc, boxy bulge, GC) with
   paired viewing-angle priors (`uniform` theta in [1, 90] deg vs physical
   `isotropic` cos(theta) ~ U(0, 1)), exact two-sided relativistic jet boosting
   (`astrolab.relativistic_spectra`), and chunked ROI accumulation across 13
   Galactic windows (12 survey ROIs + full sky; GC spatial population is sampled
   separately and excluded from prompt diffuse totals as in Sec. 4.2).
4. Multi-realization paired detectability statistics for INTEGRAL/SPI and CTAO
   (reported transparently for both Gamma=1.8 and Gamma=3.0) with analytically
   bounded conservative distance pre-filtering, plus independent Galactic
   thin-disc cosmic-ray proton transport via `astrolab.cr_transport`.

This script is strictly cold-run: it never reads `outputs/` or `reference/`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy import integrate

from astrolab import cr_transport, hadronic_pp
from astrolab import galactic_population as gp
from astrolab import hadronic_radiation as hr
from astrolab import jet_synchrotron as js
from astrolab import jet_thermodynamics as jt
from astrolab import relativistic_spectra as rs
from astrolab import survey_selection as ss
from astrolab._io import add_output_argument, output_directory

# Physical constants (CGS & high-energy units)
H_PLANCK_ERG_S = 6.62607015e-27
EV_TO_ERG = 1.602176634e-12
GEV_TO_ERG = 1.602176634e-3
TEV_TO_ERG = 1.602176634
KPC_TO_CM = 3.085677581491367e21
MP_GEV = 0.93827208816

# A0620-00 reference system parameters (Cantrell et al. 2010; Sec. 3)
A0620_MASS_MSUN = 6.61
A0620_DIST_KPC = 1.06
A0620_INCL_DEG = 51.0
A0620_INCL_RAD = math.radians(A0620_INCL_DEG)

# Galactic spatial parameters (Sec. 4.1 & Appendix B)
R_SUN_KPC = 8.3
LORIMER_B = 1.9
LORIMER_C = 5.0
LORIMER_H_KPC = 0.18
GC_MU_KPC = 0.002
GC_SIGMA_KPC = 0.020
SPH_BULGE_RB_KPC = 0.5
BOXY_AXES_KPC = (0.69, 0.29, 0.27)
N_GC_STD = 1_000
N_BULGE_STD = 10_000
N_DISC_LOWER_STD = 12_000
N_DISC_UPPER_STD = 120_000
MAX_BH_MASS_MSUN = 48.0

# Published Table 1 & Table 2 parameters for A0620-00
JET_MODELS = {
    "bhjet": {
        "p_jet_ledd": 2.86e-5,
        "r0_rg": 6.3,
        "z_diss_rg": 73.0,
        "kt_e_kev": 1800.0,
        "p_index": 2.070,
        "eta_e": 1.0,
        "gamma_bulk": 1.8,
        "p_p_erg_s": 3.10e35,
        "p_e_erg_s": 1.70e34,
        "e_p_max_tev": 17.0,
        "e_e_max_tev": 20.0,
    },
    "mljet": {
        "p_jet_ledd": 7.0e-6,
        "r0_rg": 11.0,
        "z_diss_rg": 4.0,
        "kt_e_kev": 2600.0,
        "p_index": 2.20,
        "eta_e": 190.0,
        "gamma_bulk": 3.0,
        "p_p_erg_s": 4.0e33,
        "p_e_erg_s": 1.10e34,
        "e_p_max_tev": 30.0,
        "e_e_max_tev": 13.0,
    },
}

# Fixed physical frequency grid across all scales (only resolution changes)
NU_MIN_HZ = 1.0e7
NU_MAX_HZ = 1.0e29

SCALES = {
    "test": {
        "n_nu": 160,
        "n_realizations": 10,
        "pop_fraction": 0.1,
        "n_quad_boxy": 96,
        "n_k_cr": 120,
        "n_p_cr": 100,
    },
    "default": {
        "n_nu": 240,
        "n_realizations": 50,
        "pop_fraction": 1.0,
        "n_quad_boxy": 160,
        "n_k_cr": 180,
        "n_p_cr": 140,
    },
    "paper": {
        "n_nu": 320,
        "n_realizations": 250,
        "pop_fraction": 1.0,
        "n_quad_boxy": 256,
        "n_k_cr": 220,
        "n_p_cr": 180,
    },
}


def compute_normalization_audit(n_quad_boxy: int) -> dict[str, float]:
    """Audit Appendix B spatial normalizations across printed, quoted, and exact branches."""
    v_lor_exact_inf = gp.lorimer_disk_volume(
        r_scale_kpc=R_SUN_KPC,
        height_kpc=LORIMER_H_KPC,
        radial_index=LORIMER_B,
        radial_decay=LORIMER_C,
        two_sided_z=True,
    )
    v_lor_printed_b4 = gp.lorimer_disk_volume(
        r_scale_kpc=R_SUN_KPC,
        height_kpc=LORIMER_H_KPC,
        radial_index=LORIMER_B,
        radial_decay=LORIMER_C,
        two_sided_z=False,
    )
    v_lor_r12_z4 = gp.lorimer_disk_volume(
        r_scale_kpc=R_SUN_KPC,
        height_kpc=LORIMER_H_KPC,
        radial_index=LORIMER_B,
        radial_decay=LORIMER_C,
        r_max_kpc=12.0,
        z_max_kpc=4.0,
        two_sided_z=True,
    )
    v_lor_r20_z2 = gp.lorimer_disk_volume(
        r_scale_kpc=R_SUN_KPC,
        height_kpc=LORIMER_H_KPC,
        radial_index=LORIMER_B,
        radial_decay=LORIMER_C,
        r_max_kpc=20.0,
        z_max_kpc=2.0,
        two_sided_z=True,
    )

    # Literal printed Eq. (B.5) denominator
    v_gc_printed = (
        math.sqrt(2.0 * math.pi)
        * LORIMER_H_KPC
        * (
            2.0 * GC_SIGMA_KPC * math.exp(-(GC_MU_KPC**2) / (4.0 * GC_SIGMA_KPC**2))
            + math.sqrt(math.pi) * GC_MU_KPC * (math.erf(GC_MU_KPC / (2.0 * GC_SIGMA_KPC)) + 1.0)
        )
    )
    v_gc_norm_onesided = gp.gc_gaussian_volume_cylindrical(
        mean_kpc=GC_MU_KPC,
        sigma_kpc=GC_SIGMA_KPC,
        height_kpc=LORIMER_H_KPC,
        normalized_radial=True,
        two_sided_z=False,
    )
    v_gc_norm_twosided = gp.gc_gaussian_volume_cylindrical(
        mean_kpc=GC_MU_KPC,
        sigma_kpc=GC_SIGMA_KPC,
        height_kpc=LORIMER_H_KPC,
        normalized_radial=True,
        two_sided_z=True,
    )
    v_gc_unnorm_twosided = gp.gc_gaussian_volume_cylindrical(
        mean_kpc=GC_MU_KPC,
        sigma_kpc=GC_SIGMA_KPC,
        height_kpc=LORIMER_H_KPC,
        normalized_radial=False,
        two_sided_z=True,
    )

    v_sph_exact = gp.spherical_gaussian_volume(scale_kpc=SPH_BULGE_RB_KPC)
    v_sph_printed = 8.0 * math.pi * (math.sqrt(2.0) * SPH_BULGE_RB_KPC) ** 3

    v_bb_exact = gp.boxy_k0_volume_exact(BOXY_AXES_KPC)
    v_bb_r12_z2_coarse = gp.boxy_k0_volume_cylindrical(
        BOXY_AXES_KPC, r_max_kpc=12.0, z_max_kpc=2.0, n_quad=max(48, n_quad_boxy // 2)
    )
    v_bb_r12_z2 = gp.boxy_k0_volume_cylindrical(
        BOXY_AXES_KPC, r_max_kpc=12.0, z_max_kpc=2.0, n_quad=n_quad_boxy
    )
    v_bb_r12_z4 = gp.boxy_k0_volume_cylindrical(
        BOXY_AXES_KPC, r_max_kpc=12.0, z_max_kpc=4.0, n_quad=n_quad_boxy
    )
    v_bb_r20_z2 = gp.boxy_k0_volume_cylindrical(
        BOXY_AXES_KPC, r_max_kpc=20.0, z_max_kpc=2.0, n_quad=n_quad_boxy
    )

    return {
        "v_lor_exact_inf": v_lor_exact_inf,
        "v_lor_printed_b4": v_lor_printed_b4,
        "v_lor_r12_z4": v_lor_r12_z4,
        "v_lor_r20_z2": v_lor_r20_z2,
        "n0_lor_exact_inf": N_DISC_UPPER_STD / v_lor_exact_inf,
        "n0_lor_printed_b4": N_DISC_UPPER_STD / v_lor_printed_b4,
        "n0_lor_r12_z4": N_DISC_UPPER_STD / v_lor_r12_z4,
        "n0_lor_r20_z2": N_DISC_UPPER_STD / v_lor_r20_z2,
        "n0_gc_printed": N_GC_STD / v_gc_printed,
        "n0_gc_norm_onesided": N_GC_STD / v_gc_norm_onesided,
        "n0_gc_norm_twosided": N_GC_STD / v_gc_norm_twosided,
        "n0_gc_unnorm_twosided": N_GC_STD / v_gc_unnorm_twosided,
        "n0_gc_quoted": 98040.0,
        "v_sph_exact": v_sph_exact,
        "v_sph_printed": v_sph_printed,
        "n0_sph_exact": N_BULGE_STD / v_sph_exact,
        "n0_sph_printed": N_BULGE_STD / v_sph_printed,
        "v_bb_exact": v_bb_exact,
        "v_bb_r12_z2_coarse": v_bb_r12_z2_coarse,
        "v_bb_r12_z2": v_bb_r12_z2,
        "v_bb_r12_z4": v_bb_r12_z4,
        "v_bb_r20_z2": v_bb_r20_z2,
        "n0_bb_exact": N_BULGE_STD / v_bb_exact,
        "n0_bb_r12_z2": N_BULGE_STD / v_bb_r12_z2,
        "n0_bb_r12_z4": N_BULGE_STD / v_bb_r12_z4,
        "n0_bb_quoted": 7420.0,
    }


def build_a0620_sed_surrogate(
    nu_hz: np.ndarray,
    model_key: str,
    *,
    rad_eff_scale: float = 1.0,
) -> dict[str, np.ndarray | float]:
    """Build a physics-motivated semi-analytic A0620-00 jet SED surrogate.

    Because the paper's proprietary hadronic `BHJet`/`MLJet` multi-zone solver
    is unpublished, this surrogate combines Table 1 & Table 2 physical scales
    with explicitly parameterized radiative efficiencies:
    - Jet-base Maxwell-Juttner thermal synchrotron (`r_0`, `T_e`, `P_jet`),
    - Three-regime Blandford-Konigl + cooling-break + synchrotron-burnoff
      non-thermal synchrotron (`z > z_diss`, `p`, `E_e_max`, without artificial
      clamping of the cooling break),
    - Pair-scaled inverse Compton (`eta_e`),
    - Optically thin hadronic `pp -> pi^0 -> 2 gamma` computed via
      `astrolab.hadronic_pp` + `astrolab.hadronic_radiation` using a unified
      kinetic-energy proton normalization (`T_p in [1 GeV, E_p_max]`) and
      pair-enthalpy cold-target density `n_p`, passing the volume-integrated
      proton spectrum `dN_p / dT_p` (valid by linearity of optically thin pp
      emissivity), and
    - Approximate all-flavour charged-pion neutrino scaling
      `E_nu^2 Phi_nu(E_nu) ~= (3/2) * E_gamma^2 Phi_gamma(2 E_nu)`.
    """
    cfg = JET_MODELS[model_key]
    rg_cm = float(jt.gravitational_radius_cm(A0620_MASS_MSUN))
    ledd = float(jt.eddington_luminosity_erg_s(A0620_MASS_MSUN))
    p_jet = cfg["p_jet_ledd"] * ledd
    theta_e = cfg["kt_e_kev"] / jt.ME_C2_KEV
    gamma_th = float(jt.maxwell_juttner_mean_lorentz(theta_e))
    gam = cfg["gamma_bulk"]
    beta = float(js.beta_from_gamma(gam))
    delta_ref = float(js.doppler_factor(beta, A0620_INCL_RAD, receding=False))
    d_cm = A0620_DIST_KPC * KPC_TO_CM
    area_4pid2 = 4.0 * math.pi * (d_cm**2)

    r0_cm = cfg["r0_rg"] * rg_cm
    z_diss_cm = cfg["z_diss_rg"] * rg_cm
    # Conical jet opening angle ~ 0.1 rad above the base nozzle
    r_diss_cm = (cfg["r0_rg"] + 0.1 * cfg["z_diss_rg"]) * rg_cm
    dz_cm = max(z_diss_cm, r0_cm)

    # Magnetic field from Poynting-flux equipartition (beta_plasma = 0.02)
    u_b_base = p_jet / (math.pi * (r0_cm**2) * (gam**2) * beta * jt.C_CGS * 1.02)
    b_base_g = math.sqrt(8.0 * math.pi * u_b_base)
    b_diss_g = b_base_g * (r0_cm / r_diss_cm)

    # 1. Thermal jet-base synchrotron peaking near nu_c(B_base, gamma_th)
    nu_cyc_base = jt.E_CHARGE_ESU * b_base_g / (2.0 * math.pi * jt.M_E_CGS * jt.C_CGS)
    nu_th_peak = delta_ref * 1.5 * nu_cyc_base * (gamma_th**2)
    l_th_peak = rad_eff_scale * 3.0e-3 * p_jet * (theta_e / 3.5)
    x_th = nu_hz / nu_th_peak
    s_syn_base = (
        (l_th_peak / area_4pid2)
        * (x_th**3)
        / (1.0 + x_th**2.5)
        * np.exp(-np.minimum(x_th**0.85, 200.0))
    )

    # 2. Three-regime Blandford-Konigl + cooling-break + burnoff non-thermal synchrotron
    alpha_fs = 1.0 / 137.035999084
    nu_burn_limit = delta_ref * (9.0 / (4.0 * alpha_fs)) * (jt.ME_C2_ERG / H_PLANCK_ERG_S)
    # Explicit quiescent acceleration efficiency f_acc = 0.04 (~5 MeV burnoff)
    nu_e_cut = 0.04 * nu_burn_limit * (cfg["e_e_max_tev"] / 20.0) ** 0.3
    nu_cyc_diss = jt.E_CHARGE_ESU * b_diss_g / (2.0 * math.pi * jt.M_E_CGS * jt.C_CGS)
    t_adv = dz_cm / (beta * jt.C_CGS)
    # Unclamped physical cooling break at the extended synchrotron zone (r = 10 r_diss)
    b_eff_x = 0.1 * b_diss_g
    t_adv_x = 10.0 * t_adv
    gamma_cool = (6.0 * math.pi * jt.M_E_CGS * jt.C_CGS) / (jt.SIGMA_T_CGS * (b_eff_x**2) * t_adv_x)
    nu_cool = delta_ref * 1.5 * (0.1 * nu_cyc_diss) * (gamma_cool**2)
    nu_ssa_diss = delta_ref * 2.0e13 * (r0_cm / r_diss_cm) * (b_diss_g / 1.0e5) ** 0.5

    p_idx = cfg["p_index"]
    slope_uncooled = 0.5 * (3.0 - p_idx)
    slope_cooled = 0.5 * (2.0 - p_idx)
    # Quiescent radiative inefficiency factor (explicit surrogate parameter)
    l_syn_cool = rad_eff_scale * 4.0e-4 * p_jet * (cfg["p_e_erg_s"] / 1.7e34) ** 0.25

    x_ssa = nu_hz / nu_ssa_diss
    x_cool = nu_hz / nu_cool
    ratio_ssa_cool = nu_ssa_diss / nu_cool
    shape_uncooled = np.power(x_ssa, 1.05) / np.power(
        1.0 + np.power(x_ssa, 2.0), 0.5 * (1.05 - slope_uncooled)
    )
    norm_at_cool = np.power(1.0 / ratio_ssa_cool, 1.05) / np.power(
        1.0 + np.power(1.0 / ratio_ssa_cool, 2.0), 0.5 * (1.05 - slope_uncooled)
    )
    # Normalize the combined uncooled * cooling_break envelope to 1 at nu = nu_cool
    cooling_break = np.power(
        0.5 * (1.0 + np.power(x_cool, 2.0)), -0.5 * (slope_uncooled - slope_cooled)
    )
    nu_min_jet = 5.0e7
    low_cut = np.power(nu_hz / nu_min_jet, 2.5) / (1.0 + np.power(nu_hz / nu_min_jet, 2.5))
    hi_cut = np.exp(-np.minimum(np.sqrt(nu_hz / nu_e_cut), 200.0))
    s_syn_jet = (
        (l_syn_cool / area_4pid2)
        * (shape_uncooled / norm_at_cool)
        * cooling_break
        * low_cut
        * hi_cut
    )

    # 3. Inverse-Compton (thermal base SSC + pair-enhanced extended IC)
    nu_ic_base_pk = 4.0 * (gamma_th**2) * nu_th_peak
    y_comp_base = 0.04 * (cfg["eta_e"] ** 0.15)
    x_ic_b = nu_hz / nu_ic_base_pk
    s_ic_base = (
        y_comp_base
        * (l_th_peak / area_4pid2)
        * (x_ic_b**1.4)
        / (1.0 + x_ic_b**1.8)
        * np.exp(-np.minimum(x_ic_b**0.9, 200.0))
    )

    compton_ratio = 2.0e-6 * cfg["eta_e"]
    nu_ic_kn = delta_ref * (cfg["e_e_max_tev"] * TEV_TO_ERG) / H_PLANCK_ERG_S * 0.03
    x_ic_j = nu_hz / max(nu_ic_base_pk, 1e16)
    s_ic_jet = (
        compton_ratio
        * (l_syn_cool / area_4pid2)
        * (x_ic_j**0.4)
        / (1.0 + x_ic_j**0.45)
        * np.exp(-np.minimum(nu_hz / nu_ic_kn, 200.0))
    )

    # 4. Optically thin hadronic pp -> pi^0 -> 2 gamma (unified kinetic-energy T_p >= 1 GeV)
    # Cold target proton density from relativistic jet enthalpy-mass flux conservation:
    # energy per proton = m_p c^2 * (1 + 2 * eta_e * gamma_th * (m_e / m_p)).
    pair_enthalpy_load = 1.0 + 2.0 * cfg["eta_e"] * gamma_th * (jt.M_E_CGS / jt.M_P_CGS)
    n_p_target = p_jet / (
        math.pi * (r_diss_cm**2) * (gam**2) * beta * jt.C_CGS * jt.MP_C2_ERG * pair_enthalpy_load
    )
    e_p_tot_erg = cfg["p_p_erg_s"] * t_adv
    tp_min_gev = 1.0
    ep_max_gev = cfg["e_p_max_tev"] * 1.0e3
    tp_grid = np.geomspace(tp_min_gev, ep_max_gev, 1600)
    raw_p = np.power(tp_grid + MP_GEV, -p_idx) * np.exp(-tp_grid / ep_max_gev)
    # Kinetic-energy normalization (consistent with Galactic CR injection) + total-energy audit
    e_kin_int_erg = float(np.trapezoid(tp_grid * raw_p, tp_grid)) * GEV_TO_ERG
    e_tot_int_erg = float(np.trapezoid((tp_grid + MP_GEV) * raw_p, tp_grid)) * GEV_TO_ERG
    norm_np = e_p_tot_erg / e_kin_int_erg

    e_gamma_gev = (H_PLANCK_ERG_S * nu_hz) / GEV_TO_ERG
    pp_mask = (e_gamma_gev >= 0.05) & (e_gamma_gev <= 0.95 * ep_max_gev)
    s_pp_gamma = np.zeros_like(nu_hz)
    if np.any(pp_mask):
        eg_eval = e_gamma_gev[pp_mask]
        # Pass volume-integrated proton spectrum dN_p/dT_p (linear in optically thin emissivity)
        q_gamma = hr.gamma_emissivity_from_density(
            eg_eval,
            lambda tp: np.where(
                tp >= tp_min_gev,
                norm_np * np.power(tp + MP_GEV, -p_idx) * np.exp(-tp / ep_max_gev),
                0.0,
            ),
            hydrogen_density_cm3=n_p_target,
            dsigma_fn=lambda tp, eg: hadronic_pp.pp_gamma_differential_cross_section(
                tp, eg, model="geant4", allow_extrapolation=True
            ),
            tp_min_gev=tp_min_gev,
            tp_max_gev=ep_max_gev,
            n_per_segment=32,
        )
        s_pp_gamma[pp_mask] = (eg_eval**2) * q_gamma * GEV_TO_ERG / area_4pid2

    # 5. Approximate all-flavour charged-pion neutrino scaling:
    #    E_nu^2 Phi_nu(E_nu) ~= (3/2) * E_gamma^2 Phi_gamma(2 E_nu)
    s_pp_nu = np.zeros_like(nu_hz)
    pos_pp = s_pp_gamma > 1e-40
    if np.count_nonzero(pos_pp) >= 2:
        s_pp_nu = rs.transform_log_sed(
            nu_hz[pos_pp],
            s_pp_gamma[pos_pp],
            nu_hz,
            frequency_ratio=0.5,
            amplitude_ratio=1.5,
            bounds="zero",
        )

    s_jet_total = np.maximum(s_syn_base + s_syn_jet + s_ic_base + s_ic_jet + s_pp_gamma, 1e-40)
    return {
        "rg_cm": rg_cm,
        "ledd_erg_s": ledd,
        "p_jet_erg_s": p_jet,
        "theta_e": theta_e,
        "b_base_g": b_base_g,
        "b_diss_g": b_diss_g,
        "nu_cool_hz": nu_cool,
        "pair_enthalpy_load": pair_enthalpy_load,
        "n_p_target_cm3": n_p_target,
        "kin_to_tot_p_norm_ratio": e_tot_int_erg / e_kin_int_erg,
        "p_tot_over_pjet": (cfg["p_p_erg_s"] + cfg["p_e_erg_s"]) / p_jet,
        "syn_base": s_syn_base,
        "syn_jet": s_syn_jet,
        "ic_base": s_ic_base,
        "ic_jet": s_ic_jet,
        "pp_gamma": s_pp_gamma,
        "pp_nu": s_pp_nu,
        "jet_total": s_jet_total,
    }


def sample_bh_masses(size: int, population: str, rng: np.random.Generator) -> np.ndarray:
    """Draw BH masses from an Olejak-inspired empirical bimodal Galactic PDF."""
    if population == "bulge":
        comp = rng.choice(3, size=size, p=[0.48, 0.42, 0.10])
        m = np.where(
            comp == 0,
            rng.normal(10.5, 2.0, size=size),
            np.where(comp == 1, rng.normal(15.5, 2.6, size=size), rng.normal(24.0, 5.0, size=size)),
        )
    else:
        comp = rng.choice(3, size=size, p=[0.45, 0.42, 0.13])
        m = np.where(
            comp == 0,
            rng.normal(12.2, 1.8, size=size),
            np.where(comp == 1, rng.normal(17.8, 2.3, size=size), rng.normal(25.5, 5.5, size=size)),
        )
    return np.clip(m, 5.0, MAX_BH_MASS_MSUN)


def published_spi_sensitivity(nu_hz: np.ndarray) -> np.ndarray:
    """Piecewise log-linear INTEGRAL/SPI 5-sigma sensitivity (Roques et al. 2003, 45 keV–8 MeV)."""
    # Published SPI continuum sensitivity anchor nodes (keV, erg s^-1 cm^-2)
    e_nodes_kev = np.array([45.0, 100.0, 200.0, 400.0, 800.0, 1500.0, 3000.0, 8000.0])
    s_nodes_cgs = np.array([2.9e-11, 4.9e-11, 1.15e-10, 2.8e-10, 9.0e-10, 2.1e-9, 4.2e-9, 8.4e-9])
    e_kev = (H_PLANCK_ERG_S * nu_hz) / (1.0e3 * EV_TO_ERG)
    return np.power(10.0, np.interp(np.log10(e_kev), np.log10(e_nodes_kev), np.log10(s_nodes_cgs)))


def published_ctao_sensitivity(nu_hz: np.ndarray) -> np.ndarray:
    """Piecewise log-linear CTAO South 50h sensitivity (Eckner et al. 2023, 0.1–100 TeV)."""
    e_nodes_tev = np.array([0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 10.0, 30.0, 100.0])
    s_nodes_cgs = np.array(
        [7.5e-13, 3.0e-13, 1.1e-13, 6.5e-14, 4.2e-14, 3.6e-14, 4.1e-14, 6.8e-14, 1.35e-13]
    )
    e_tev = (H_PLANCK_ERG_S * nu_hz) / TEV_TO_ERG
    return np.power(10.0, np.interp(np.log10(e_tev), np.log10(e_nodes_tev), np.log10(s_nodes_cgs)))


def analytic_hawc_diffuse_flux(nu_hz: np.ndarray, region: str) -> np.ndarray:
    """Exact published HAWC diffuse flux (Nayerhoda et al. 2021 / Alfaro et al. 2024; Sec. 4.2)."""
    e_tev = (H_PLANCK_ERG_S * nu_hz) / TEV_TO_ERG
    if region == "inner":
        amp, alpha = 8.89e-12, 2.612
        omega_sr = ss.rectangular_solid_angle_sr((43.0, 73.0), (0.0, 2.0), abs_lat=True)
    elif region == "outer":
        amp, alpha = 5.45e-12, 2.604
        omega_sr = ss.rectangular_solid_angle_sr((43.0, 73.0), (0.0, 4.0), abs_lat=True)
    else:
        raise ValueError(f"Unknown HAWC region {region!r}.")
    dphi_de_domega = amp * np.power(e_tev / 7.0, -alpha)
    intensity_erg = (e_tev**2) * dphi_de_domega * TEV_TO_ERG
    return ss.intensity_to_flux(intensity_erg, omega_sr)


def icecube_galactic_neutrino_template(e_nu_tev: np.ndarray, template: str) -> np.ndarray:
    """Sky-integrated all-flavour Galactic diffuse neutrino templates (IceCube 2023).

    IceCube Collaboration (2023, Science 380, 1338, Table 1) reports the pi^0
    template best fit as `21.8^{+5.3}_{-4.9} x 10^-12 TeV cm^-2 s^-1` per flavour
    at 100 TeV (`gamma = 2.7`), corresponding to `3 x 21.8e-12 x TEV_TO_ERG =
    1.0478e-10 erg s^-1 cm^-2` all-flavour under 1:1:1 flavour equipartition.
    The KRA_gamma^5 and KRA_gamma^50 envelopes apply the same 3x all-flavour
    conversion to the Fig. 5 / Fig. 10 per-flavour power-law envelopes.
    """
    pi0_all_100tev = 3.0 * 21.8e-12 * TEV_TO_ERG
    if template == "pi0":
        return pi0_all_100tev * np.power(e_nu_tev / 100.0, -0.70)
    if template == "kra5":
        return (3.0 * 2.60e-11) * np.power(e_nu_tev / 100.0, -0.49)
    if template == "kra50":
        return (3.0 * 2.50e-11) * np.power(e_nu_tev / 100.0, -0.40)
    raise ValueError(f"Unknown IceCube template {template!r}.")


def build_roi_masks(lon_deg: np.ndarray, lat_deg: np.ndarray) -> dict[str, np.ndarray]:
    """Build all 12 multi-wavelength survey ROI masks plus full_sky (13 masks total)."""
    return {
        "nustar": ss.rectangular_sky_mask(
            lon_deg,
            lat_deg,
            lon_bounds_deg=(1.0, 3.0),
            lat_bounds_deg=(1.0, 3.0),
            abs_lon=True,
            abs_lat=True,
        ),
        "integral": ss.rectangular_sky_mask(
            lon_deg,
            lat_deg,
            lon_bounds_deg=(0.0, 47.5),
            lat_bounds_deg=(0.0, 47.5),
            abs_lon=True,
            abs_lat=True,
        ),
        "fermi_centre": ss.rectangular_sky_mask(
            lon_deg,
            lat_deg,
            lon_bounds_deg=(0.0, 80.0),
            lat_bounds_deg=(0.0, 8.0),
            abs_lon=True,
            abs_lat=True,
        ),
        "fermi_intermediate": ss.rectangular_sky_mask(
            lon_deg,
            lat_deg,
            lon_bounds_deg=(0.0, 180.0),
            lat_bounds_deg=(10.0, 20.0),
            abs_lon=True,
            abs_lat=True,
        ),
        "fermi_ridge": ss.rectangular_sky_mask(
            lon_deg,
            lat_deg,
            lon_bounds_deg=(80.0, 180.0),
            lat_bounds_deg=(0.0, 8.0),
            abs_lon=True,
            abs_lat=True,
        ),
        "fermi_off_plane": ss.rectangular_sky_mask(
            lon_deg,
            lat_deg,
            lon_bounds_deg=(0.0, 180.0),
            lat_bounds_deg=(8.0, 90.0),
            abs_lon=True,
            abs_lat=True,
        ),
        "hess": ss.rectangular_sky_mask(
            lon_deg,
            lat_deg,
            lon_bounds_deg=(0.0, 1.0),
            lat_bounds_deg=(0.0, 5.0),
            abs_lon=True,
            abs_lat=True,
        ),
        "hawc_inner": ss.rectangular_sky_mask(
            lon_deg, lat_deg, lon_bounds_deg=(43.0, 73.0), lat_bounds_deg=(0.0, 2.0), abs_lat=True
        ),
        "hawc_outer": ss.rectangular_sky_mask(
            lon_deg, lat_deg, lon_bounds_deg=(43.0, 73.0), lat_bounds_deg=(0.0, 4.0), abs_lat=True
        ),
        "lhaaso_inner": ss.rectangular_sky_mask(
            lon_deg, lat_deg, lon_bounds_deg=(15.0, 125.0), lat_bounds_deg=(0.0, 5.0), abs_lat=True
        ),
        "lhaaso_outer": ss.rectangular_sky_mask(
            lon_deg, lat_deg, lon_bounds_deg=(125.0, 235.0), lat_bounds_deg=(0.0, 5.0), abs_lat=True
        ),
        "ctao": ss.rectangular_sky_mask(
            lon_deg,
            lat_deg,
            lon_bounds_deg=(0.0, 60.0),
            lat_bounds_deg=(0.0, 3.0),
            abs_lon=True,
            abs_lat=True,
        ),
        "full_sky": np.ones(lon_deg.shape, dtype=bool),
    }


def evaluate_population_spectra(
    nu_hz: np.ndarray,
    template_sed: np.ndarray,
    *,
    gamma_bulk: float,
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
    dist_kpc: np.ndarray,
    masses_msun: np.ndarray,
    theta_rad: np.ndarray,
    scale_weight: float = 1.0,
    geometry: str = "continuous",
) -> dict[str, np.ndarray]:
    """Accumulate cumulative ROI spectra for a sampled Galactic source catalogue."""
    masks = build_roi_masks(lon_deg, lat_deg)
    l_scale = masses_msun / A0620_MASS_MSUN
    f_scale = np.power(masses_msun / A0620_MASS_MSUN, -0.5)

    def _eval_chunk(idx: np.ndarray) -> np.ndarray:
        return rs.boost_two_sided_jet_sed(
            nu_hz,
            template_sed,
            nu_hz,
            gamma_bulk=gamma_bulk,
            viewing_angle_rad=theta_rad[idx],
            ref_viewing_angle_rad=A0620_INCL_RAD,
            distance_kpc=dist_kpc[idx],
            ref_distance_kpc=A0620_DIST_KPC,
            geometry=geometry,
            luminosity_scale=l_scale[idx],
            frequency_scale=f_scale[idx],
            include_counterjet=True,
            bounds="zero",
        )

    weights = None if scale_weight == 1.0 else np.full(dist_kpc.size, scale_weight, dtype=float)
    return ss.accumulate_region_spectra(
        _eval_chunk, dist_kpc.size, masks, chunk_size=4096, weights=weights
    )


def _conservative_detect_distance_kpc(
    peak_template_flux: float,
    min_sensitivity_flux: float,
    *,
    gamma_max: float,
) -> float:
    """Analytic conservative distance ceiling (2x safety margin) for detectability pre-filtering."""
    beta = float(js.beta_from_gamma(gamma_max))
    d_max_ratio = float(js.doppler_factor(beta, 0.0, receding=False)) / float(
        js.doppler_factor(beta, A0620_INCL_RAD, receding=False)
    )
    max_flux_at_ref_d = (
        peak_template_flux * (MAX_BH_MASS_MSUN / A0620_MASS_MSUN) * (d_max_ratio**3) * 2.0
    )
    d_bound = A0620_DIST_KPC * math.sqrt(max(max_flux_at_ref_d / min_sensitivity_flux, 1.0))
    return float(2.0 * d_bound)


def run_paired_detectability_trials(
    nu_hz: np.ndarray,
    bhjet_sed: np.ndarray,
    *,
    n_realizations: int,
    pop_fraction: float,
    seed: int,
) -> dict[str, np.ndarray | float]:
    """Run paired Monte Carlo trials comparing uniform-theta vs isotropic-cos(theta) priors.

    Evaluates full photon SEDs against published SPI and CTAO South sensitivity
    curves for both Gamma=1.8 (baseline) and Gamma=3.0 (terminal bulk Lorentz
    factor) using exact per-component weights `N_target / N_sampled` and an
    analytically derived conservative distance pre-filter.
    """
    n_disc = max(1200, int(round(N_DISC_UPPER_STD * pop_fraction)))
    n_bulge = max(200, int(round(N_BULGE_STD * pop_fraction)))
    w_disc = N_DISC_UPPER_STD / float(n_disc)
    w_bulge = N_BULGE_STD / float(n_bulge)

    nu_spi = np.geomspace(
        45.0e3 * EV_TO_ERG / H_PLANCK_ERG_S, 8.0e6 * EV_TO_ERG / H_PLANCK_ERG_S, 24
    )
    sens_spi = published_spi_sensitivity(nu_spi)
    nu_ctao = np.geomspace(
        0.1 * TEV_TO_ERG / H_PLANCK_ERG_S, 100.0 * TEV_TO_ERG / H_PLANCK_ERG_S, 24
    )
    sens_ctao = published_ctao_sensitivity(nu_ctao)

    gam_base = JET_MODELS["bhjet"]["gamma_bulk"]
    # Conservative analytic distance ceilings guaranteed to encompass all detectable sources
    spi_band = (nu_hz >= nu_spi[0] / 6.0) & (nu_hz <= nu_spi[-1] * 6.0)
    ctao_band = (nu_hz >= nu_ctao[0] / 8.0) & (nu_hz <= nu_ctao[-1] * 8.0)
    d_cut_spi = _conservative_detect_distance_kpc(
        float(np.max(bhjet_sed[spi_band])), float(np.min(sens_spi)), gamma_max=gam_base
    )
    d_cut_ctao = _conservative_detect_distance_kpc(
        float(np.max(bhjet_sed[ctao_band])), float(np.min(sens_ctao)), gamma_max=3.0
    )

    th1_rad = math.radians(1.0)
    th90_rad = 0.5 * math.pi

    ctao_counts_uni = np.zeros(n_realizations, dtype=float)
    ctao_counts_iso = np.zeros(n_realizations, dtype=float)
    ctao_third_uni = np.zeros(n_realizations, dtype=float)
    ctao_third_iso = np.zeros(n_realizations, dtype=float)
    ctao_g3_uni = np.zeros(n_realizations, dtype=float)
    ctao_g3_iso = np.zeros(n_realizations, dtype=float)
    spi_counts_uni = np.zeros(n_realizations, dtype=float)
    spi_counts_iso = np.zeros(n_realizations, dtype=float)

    ctao_det_dist_uni: list[np.ndarray] = []
    ctao_det_ang_uni: list[np.ndarray] = []
    ctao_det_dist_iso: list[np.ndarray] = []
    ctao_det_ang_iso: list[np.ndarray] = []

    plane_dist_kpc = np.empty(0, dtype=float)
    plane_theta_uni_deg = np.empty(0, dtype=float)
    plane_ratio_uni = np.empty(0, dtype=float)

    base_ss = np.random.SeedSequence(seed)
    child_seeds = base_ss.spawn(n_realizations)

    for r_idx, cseed in enumerate(child_seeds):
        rng = np.random.default_rng(cseed)
        xyz_d = gp.sample_lorimer_disk(
            n_disc,
            r_scale_kpc=R_SUN_KPC,
            height_kpc=LORIMER_H_KPC,
            radial_index=LORIMER_B,
            radial_decay=LORIMER_C,
            r_max_kpc=20.0,
            z_max_kpc=2.0,
            rng=rng,
        )
        xyz_b = gp.sample_boxy_k0(
            n_bulge, axes_kpc=BOXY_AXES_KPC, r_max_kpc=20.0, z_max_kpc=2.0, rng=rng
        )
        xyz = np.vstack((xyz_d, xyz_b))
        lon, lat, dist = gp.galactocentric_to_galactic(xyz, sun_radius_kpc=R_SUN_KPC)
        masses = np.concatenate(
            (sample_bh_masses(n_disc, "disc", rng), sample_bh_masses(n_bulge, "bulge", rng))
        )
        src_weights = np.concatenate((np.full(n_disc, w_disc), np.full(n_bulge, w_bulge)))

        # Common random numbers u in (0, 1) mapped to BOTH priors (paired design)
        u_ang = rng.uniform(0.0, 1.0, size=dist.size)
        th_uni = th1_rad + u_ang * (th90_rad - th1_rad)
        th_iso = np.arccos(1.0 - u_ang)

        m_ctao_roi = ss.rectangular_sky_mask(
            lon,
            lat,
            lon_bounds_deg=(0.0, 60.0),
            lat_bounds_deg=(0.0, 3.0),
            abs_lon=True,
            abs_lat=True,
        )
        idx_c = np.flatnonzero(m_ctao_roi & (dist <= d_cut_ctao))
        if idx_c.size > 0:
            l_sc = masses[idx_c] / A0620_MASS_MSUN
            f_sc = np.power(l_sc, -0.5)
            w_c = src_weights[idx_c]
            for tag, th_arr, c_arr, c3_arr, cg3_arr, d_list, a_list in [
                (
                    "uni",
                    th_uni,
                    ctao_counts_uni,
                    ctao_third_uni,
                    ctao_g3_uni,
                    ctao_det_dist_uni,
                    ctao_det_ang_uni,
                ),
                (
                    "iso",
                    th_iso,
                    ctao_counts_iso,
                    ctao_third_iso,
                    ctao_g3_iso,
                    ctao_det_dist_iso,
                    ctao_det_ang_iso,
                ),
            ]:
                sed_c = rs.boost_two_sided_jet_sed(
                    nu_hz,
                    bhjet_sed,
                    nu_ctao,
                    gamma_bulk=gam_base,
                    viewing_angle_rad=th_arr[idx_c],
                    ref_viewing_angle_rad=A0620_INCL_RAD,
                    distance_kpc=dist[idx_c],
                    ref_distance_kpc=A0620_DIST_KPC,
                    geometry="continuous",
                    luminosity_scale=l_sc,
                    frequency_scale=f_sc,
                    include_counterjet=True,
                    bounds="zero",
                )
                ratios = ss.sensitivity_crossing_ratio(nu_ctao, sed_c, nu_ctao, sens_ctao)
                c_arr[r_idx] = float(np.sum(w_c[ratios >= 1.0]))
                c3_arr[r_idx] = float(np.sum(w_c[ratios >= (1.0 / 3.0)]))

                sed_g3 = rs.boost_two_sided_jet_sed(
                    nu_hz,
                    bhjet_sed,
                    nu_ctao,
                    gamma_bulk=3.0,
                    viewing_angle_rad=th_arr[idx_c],
                    ref_viewing_angle_rad=A0620_INCL_RAD,
                    distance_kpc=dist[idx_c],
                    ref_distance_kpc=A0620_DIST_KPC,
                    geometry="continuous",
                    luminosity_scale=l_sc,
                    frequency_scale=f_sc,
                    include_counterjet=True,
                    bounds="zero",
                )
                ratios_g3 = ss.sensitivity_crossing_ratio(nu_ctao, sed_g3, nu_ctao, sens_ctao)
                det_g3 = ratios_g3 >= 1.0
                cg3_arr[r_idx] = float(np.sum(w_c[det_g3]))
                if np.any(det_g3):
                    d_list.append(dist[idx_c][det_g3])
                    a_list.append(np.degrees(th_arr[idx_c][det_g3]))
                if r_idx == 0 and tag == "uni":
                    keep = ratios_g3 >= 0.05
                    plane_dist_kpc = dist[idx_c][keep]
                    plane_theta_uni_deg = np.degrees(th_uni[idx_c][keep])
                    plane_ratio_uni = ratios_g3[keep]

        m_spi_roi = ss.rectangular_sky_mask(
            lon,
            lat,
            lon_bounds_deg=(0.0, 47.5),
            lat_bounds_deg=(0.0, 47.5),
            abs_lon=True,
            abs_lat=True,
        )
        idx_s = np.flatnonzero(m_spi_roi & (dist <= d_cut_spi))
        if idx_s.size > 0:
            l_sc = masses[idx_s] / A0620_MASS_MSUN
            f_sc = np.power(l_sc, -0.5)
            w_s = src_weights[idx_s]
            for th_arr, c_arr in [(th_uni, spi_counts_uni), (th_iso, spi_counts_iso)]:
                sed_s = rs.boost_two_sided_jet_sed(
                    nu_hz,
                    bhjet_sed,
                    nu_spi,
                    gamma_bulk=gam_base,
                    viewing_angle_rad=th_arr[idx_s],
                    ref_viewing_angle_rad=A0620_INCL_RAD,
                    distance_kpc=dist[idx_s],
                    ref_distance_kpc=A0620_DIST_KPC,
                    geometry="continuous",
                    luminosity_scale=l_sc,
                    frequency_scale=f_sc,
                    include_counterjet=True,
                    bounds="zero",
                )
                ratios_s = ss.sensitivity_crossing_ratio(nu_spi, sed_s, nu_spi, sens_spi)
                c_arr[r_idx] = float(np.sum(w_s[ratios_s >= 1.0]))

    pooled_d_uni = (
        np.concatenate(ctao_det_dist_uni) if ctao_det_dist_uni else np.empty(0, dtype=float)
    )
    pooled_a_uni = (
        np.concatenate(ctao_det_ang_uni) if ctao_det_ang_uni else np.empty(0, dtype=float)
    )
    pooled_d_iso = (
        np.concatenate(ctao_det_dist_iso) if ctao_det_dist_iso else np.empty(0, dtype=float)
    )
    pooled_a_iso = (
        np.concatenate(ctao_det_ang_iso) if ctao_det_ang_iso else np.empty(0, dtype=float)
    )

    return {
        "nu_spi_hz": nu_spi,
        "sens_spi_cgs": sens_spi,
        "nu_ctao_hz": nu_ctao,
        "sens_ctao_cgs": sens_ctao,
        "d_cut_spi_kpc": d_cut_spi,
        "d_cut_ctao_kpc": d_cut_ctao,
        "ctao_counts_uni": ctao_counts_uni,
        "ctao_counts_iso": ctao_counts_iso,
        "ctao_third_uni": ctao_third_uni,
        "ctao_third_iso": ctao_third_iso,
        "ctao_g3_uni": ctao_g3_uni,
        "ctao_g3_iso": ctao_g3_iso,
        "spi_counts_uni": spi_counts_uni,
        "spi_counts_iso": spi_counts_iso,
        "ctao_g3_det_dist_uni": pooled_d_uni,
        "ctao_g3_det_ang_uni": pooled_a_uni,
        "ctao_g3_det_dist_iso": pooled_d_iso,
        "ctao_g3_det_ang_iso": pooled_a_iso,
        "ctao_mean_dist_uni_kpc": float(np.mean(pooled_d_uni)) if pooled_d_uni.size > 0 else 0.0,
        "ctao_mean_ang_uni_deg": float(np.mean(pooled_a_uni)) if pooled_a_uni.size > 0 else 0.0,
        "ctao_mean_dist_iso_kpc": float(np.mean(pooled_d_iso)) if pooled_d_iso.size > 0 else 0.0,
        "ctao_mean_ang_iso_deg": float(np.mean(pooled_a_iso)) if pooled_a_iso.size > 0 else 0.0,
        "plane_dist_kpc": plane_dist_kpc,
        "plane_theta_uni_deg": plane_theta_uni_deg,
        "plane_ratio_uni": plane_ratio_uni,
    }


def compute_independent_cr_benchmark(n_k: int, n_p: int) -> dict[str, np.ndarray | float]:
    """Independent Galactic thin-disc CR proton transport benchmark & Eq. (B.12) audit.

    Defines single-source injection in kinetic energy `dN/dT ~ E_tot^-p exp(-T/E_max)`
    for `T >= 1 GeV`, converts to momentum space via `q(p) = (dN/dT) * (dT/dp) =
    beta * (dN/dT)`, normalizes `int T * q(p) dp = f_esc * P_p`, solves steady-state
    axisymmetric thin-disc diffusion via `astrolab.cr_transport.solve_thin_disk_density`,
    and verifies true solver linearity by re-solving at `f_esc = 1e-4`.
    """
    r_grid = np.linspace(0.0, 20.0, 200)
    v_d = gp.lorimer_disk_volume(
        r_scale_kpc=R_SUN_KPC,
        height_kpc=LORIMER_H_KPC,
        radial_index=LORIMER_B,
        radial_decay=LORIMER_C,
        r_max_kpc=20.0,
        z_max_kpc=2.0,
        two_sided_z=True,
    )
    z_int = 2.0 * LORIMER_H_KPC * (1.0 - math.exp(-2.0 / LORIMER_H_KPC))
    sigma_r_kpc2 = (
        (N_DISC_UPPER_STD / v_d)
        * gp.lorimer_disk_density(
            r_grid,
            0.0,
            r_scale_kpc=R_SUN_KPC,
            height_kpc=LORIMER_H_KPC,
            radial_index=LORIMER_B,
            radial_decay=LORIMER_C,
        )
        * z_int
    )

    p_grid = np.geomspace(1.0, 2.0e5, n_p)
    e_tot = np.hypot(p_grid, MP_GEV)
    t_kin = e_tot - MP_GEV
    beta_p = p_grid / e_tot
    k_grid = np.concatenate(([0.0], np.geomspace(1.0e-3, 15.0, n_k)))

    # Standard Kolmogorov diffusion: D(p) = 4e28 * beta * (p / 3 GV)^0.33 cm^2/s, H = 4 kpc
    h_halo_kpc = 4.0
    d_cgs = 4.0e28 * beta_p * np.power(p_grid / 3.0, 0.33)
    # Reference observed local proton power-law benchmark (cm^-2 s^-1 sr^-1 GeV^-1)
    j_obs = 1.8 * np.power(e_tot, -2.7)

    e_min_b, e_max_b = 1.0, 36_000.0
    int_number_b12, _ = integrate.quad(lambda e: e ** (-2.0), e_min_b, e_max_b)
    int_energy_exact, _ = integrate.quad(lambda e: e ** (-1.0), e_min_b, e_max_b)
    eq_b12_energy_factor = int_energy_exact / int_number_b12

    configs = {
        "bhjet": (3.10e35, 17_000.0, 2.070),
        "mljet": (4.0e33, 30_000.0, 2.20),
        "appb": (8.9e34, 36_000.0, 2.00),
    }

    out: dict[str, np.ndarray | float] = {
        "cr_p_gev_c": p_grid,
        "cr_t_gev": t_kin,
        "cr_j_obs": j_obs,
        "cr_eq_b12_energy_factor_gev": eq_b12_energy_factor,
    }

    h_halo_cm = h_halo_kpc * KPC_TO_CM
    # Local 1D slab limit (k -> 0): n_slab(R_sun, p) = Sigma(R_sun) * q(p) / (2 D / H)
    sigma_sun_cm2 = float(np.interp(R_SUN_KPC, r_grid, sigma_r_kpc2)) / (KPC_TO_CM**2)

    for tag, (p_p_erg, e_max_gev, p_idx) in configs.items():
        # Include exact Jacobian dT/dp = beta converting dN/dT -> dN/dp
        raw_q = beta_p * np.power(e_tot, -p_idx) * np.exp(-t_kin / e_max_gev)
        inj_mask = t_kin >= 1.0
        raw_q_masked = np.where(inj_mask, raw_q, 0.0)
        power_norm_erg = float(np.trapezoid(t_kin * raw_q_masked, p_grid)) * GEV_TO_ERG
        q_p = (p_p_erg / power_norm_erg) * raw_q_masked

        n_sol = cr_transport.solve_thin_disk_density(
            r_grid_kpc=r_grid,
            nu_kpc2=sigma_r_kpc2,
            k_grid_kpc_inv=k_grid,
            r_obs_kpc=R_SUN_KPC,
            p_grid_gev_c=p_grid,
            q_p=q_p,
            diffusion_cgs=d_cgs,
            halo_height_kpc=h_halo_kpc,
            disk_loss_rate_cgs=np.zeros_like(p_grid),
            zeta_cgs=0.0,
            reaccel_index=4.5,
        )
        j_thin = (jt.C_CGS / (4.0 * math.pi)) * n_sol
        j_lb = (jt.C_CGS / (4.0 * math.pi)) * (sigma_sun_cm2 * q_p * h_halo_cm / (2.0 * d_cgs))

        out[f"cr_q_p_{tag}"] = q_p
        out[f"cr_j_thin_{tag}"] = j_thin
        out[f"cr_j_lb_{tag}"] = j_lb
        out[f"cr_p_target_{tag}"] = p_p_erg
        out[f"cr_frac_100gev_{tag}"] = float(np.interp(100.0, t_kin, j_thin / j_obs))
        out[f"cr_frac_1tev_{tag}"] = float(np.interp(1000.0, t_kin, j_thin / j_obs))

        if tag == "bhjet":
            # Independent solver run at f_esc = 1e-4 to verify genuine transport linearity
            n_sol_f4 = cr_transport.solve_thin_disk_density(
                r_grid_kpc=r_grid,
                nu_kpc2=sigma_r_kpc2,
                k_grid_kpc_inv=k_grid,
                r_obs_kpc=R_SUN_KPC,
                p_grid_gev_c=p_grid,
                q_p=1.0e-4 * q_p,
                diffusion_cgs=d_cgs,
                halo_height_kpc=h_halo_kpc,
                disk_loss_rate_cgs=np.zeros_like(p_grid),
                zeta_cgs=0.0,
                reaccel_index=4.5,
            )
            out["cr_j_thin_bhjet_fesc1e4"] = (jt.C_CGS / (4.0 * math.pi)) * n_sol_f4

    f_esc_grid = np.geomspace(1e-11, 1.0, 25)
    out["cr_f_esc_grid"] = f_esc_grid
    out["cr_frac_1tev_bhjet_vs_fesc"] = f_esc_grid * float(out["cr_frac_1tev_bhjet"])
    out["cr_frac_1tev_mljet_vs_fesc"] = f_esc_grid * float(out["cr_frac_1tev_mljet"])
    out["cr_frac_1tev_appb_vs_fesc"] = f_esc_grid * float(out["cr_frac_1tev_appb"])
    return out


def run_reproduction(scale: str, out_dir: Path) -> dict[str, float]:
    """Execute the cold-run reproduction and write results.npz and summary.json."""
    t0 = time.perf_counter()
    cfg = SCALES[scale]
    nu_hz = np.geomspace(NU_MIN_HZ, NU_MAX_HZ, cfg["n_nu"])

    # 1. Appendix B normalization audit
    norm_audit = compute_normalization_audit(cfg["n_quad_boxy"])

    # 2. A0620-00 semi-analytic jet SED surrogates (BHJet & MLJet) + 0.5x/2x sensitivity audit
    bh_sed = build_a0620_sed_surrogate(nu_hz, "bhjet")
    ml_sed = build_a0620_sed_surrogate(nu_hz, "mljet")
    bh_sed_half = build_a0620_sed_surrogate(nu_hz, "bhjet", rad_eff_scale=0.5)
    bh_sed_double = build_a0620_sed_surrogate(nu_hz, "bhjet", rad_eff_scale=2.0)

    # 3. Single canonical Galactic population realization (paired uniform vs isotropic priors)
    rng_pop = np.random.default_rng(20240611)
    n_disc_u = max(1200, int(round(N_DISC_UPPER_STD * cfg["pop_fraction"])))
    n_disc_l = max(120, int(round(N_DISC_LOWER_STD * cfg["pop_fraction"])))
    n_bulge = max(200, int(round(N_BULGE_STD * cfg["pop_fraction"])))
    n_gc = max(100, int(round(N_GC_STD * cfg["pop_fraction"])))
    w_disc_u = N_DISC_UPPER_STD / float(n_disc_u)
    w_disc_l = N_DISC_LOWER_STD / float(n_disc_l)
    w_bulge = N_BULGE_STD / float(n_bulge)

    xyz_disc = gp.sample_lorimer_disk(
        n_disc_u,
        r_scale_kpc=R_SUN_KPC,
        height_kpc=LORIMER_H_KPC,
        radial_index=LORIMER_B,
        radial_decay=LORIMER_C,
        r_max_kpc=20.0,
        z_max_kpc=2.0,
        rng=rng_pop,
    )
    xyz_bulge = gp.sample_boxy_k0(
        n_bulge, axes_kpc=BOXY_AXES_KPC, r_max_kpc=20.0, z_max_kpc=2.0, rng=rng_pop
    )
    xyz_gc = gp.sample_gc_gaussian_cylindrical(
        n_gc,
        mean_kpc=GC_MU_KPC,
        sigma_kpc=GC_SIGMA_KPC,
        height_kpc=LORIMER_H_KPC,
        z_max_kpc=2.0,
        rng=rng_pop,
    )

    lon_d, lat_d, dist_d = gp.galactocentric_to_galactic(xyz_disc, sun_radius_kpc=R_SUN_KPC)
    lon_b, lat_b, dist_b = gp.galactocentric_to_galactic(xyz_bulge, sun_radius_kpc=R_SUN_KPC)
    _, _, dist_c = gp.galactocentric_to_galactic(xyz_gc, sun_radius_kpc=R_SUN_KPC)

    m_disc = sample_bh_masses(n_disc_u, "disc", rng_pop)
    m_bulge = sample_bh_masses(n_bulge, "bulge", rng_pop)

    u_d = rng_pop.uniform(0.0, 1.0, size=n_disc_u)
    u_b = rng_pop.uniform(0.0, 1.0, size=n_bulge)
    th1 = math.radians(1.0)
    th90 = 0.5 * math.pi
    th_d_uni = th1 + u_d * (th90 - th1)
    th_d_iso = np.arccos(1.0 - u_d)
    th_b_uni = th1 + u_b * (th90 - th1)
    th_b_iso = np.arccos(1.0 - u_b)

    bh_gam = JET_MODELS["bhjet"]["gamma_bulk"]
    ml_gam = JET_MODELS["mljet"]["gamma_bulk"]

    bh_disc_u_uni = evaluate_population_spectra(
        nu_hz,
        bh_sed["jet_total"],
        gamma_bulk=bh_gam,
        lon_deg=lon_d,
        lat_deg=lat_d,
        dist_kpc=dist_d,
        masses_msun=m_disc,
        theta_rad=th_d_uni,
        scale_weight=w_disc_u,
    )
    bh_disc_l_uni = evaluate_population_spectra(
        nu_hz,
        bh_sed["jet_total"],
        gamma_bulk=bh_gam,
        lon_deg=lon_d[:n_disc_l],
        lat_deg=lat_d[:n_disc_l],
        dist_kpc=dist_d[:n_disc_l],
        masses_msun=m_disc[:n_disc_l],
        theta_rad=th_d_uni[:n_disc_l],
        scale_weight=w_disc_l,
    )
    bh_bulge_uni = evaluate_population_spectra(
        nu_hz,
        bh_sed["jet_total"],
        gamma_bulk=bh_gam,
        lon_deg=lon_b,
        lat_deg=lat_b,
        dist_kpc=dist_b,
        masses_msun=m_bulge,
        theta_rad=th_b_uni,
        scale_weight=w_bulge,
    )
    bh_disc_u_iso = evaluate_population_spectra(
        nu_hz,
        bh_sed["jet_total"],
        gamma_bulk=bh_gam,
        lon_deg=lon_d,
        lat_deg=lat_d,
        dist_kpc=dist_d,
        masses_msun=m_disc,
        theta_rad=th_d_iso,
        scale_weight=w_disc_u,
    )
    bh_bulge_iso = evaluate_population_spectra(
        nu_hz,
        bh_sed["jet_total"],
        gamma_bulk=bh_gam,
        lon_deg=lon_b,
        lat_deg=lat_b,
        dist_kpc=dist_b,
        masses_msun=m_bulge,
        theta_rad=th_b_iso,
        scale_weight=w_bulge,
    )

    ml_disc_u_uni = evaluate_population_spectra(
        nu_hz,
        ml_sed["jet_total"],
        gamma_bulk=ml_gam,
        lon_deg=lon_d,
        lat_deg=lat_d,
        dist_kpc=dist_d,
        masses_msun=m_disc,
        theta_rad=th_d_uni,
        scale_weight=w_disc_u,
    )
    ml_disc_l_uni = evaluate_population_spectra(
        nu_hz,
        ml_sed["jet_total"],
        gamma_bulk=ml_gam,
        lon_deg=lon_d[:n_disc_l],
        lat_deg=lat_d[:n_disc_l],
        dist_kpc=dist_d[:n_disc_l],
        masses_msun=m_disc[:n_disc_l],
        theta_rad=th_d_uni[:n_disc_l],
        scale_weight=w_disc_l,
    )
    ml_bulge_uni = evaluate_population_spectra(
        nu_hz,
        ml_sed["jet_total"],
        gamma_bulk=ml_gam,
        lon_deg=lon_b,
        lat_deg=lat_b,
        dist_kpc=dist_b,
        masses_msun=m_bulge,
        theta_rad=th_b_uni,
        scale_weight=w_bulge,
    )

    # Full-sky Galactic neutrino flux from BHJet pp -> pi^+- -> nu (0.5–150 TeV)
    e_nu_tev = np.geomspace(0.5, 150.0, 80)
    nu_equiv_hz = e_nu_tev * TEV_TO_ERG / H_PLANCK_ERG_S
    pos_nu = bh_sed["pp_nu"] > 1e-40
    nu_pp_in = nu_hz[pos_nu]
    sed_nu_in = bh_sed["pp_nu"][pos_nu]

    def _accum_neutrino(
        dist_arr: np.ndarray, m_arr: np.ndarray, th_arr: np.ndarray, w_comp: float
    ) -> np.ndarray:
        l_sc = m_arr / A0620_MASS_MSUN
        f_sc = np.power(l_sc, -0.5)
        total = np.zeros_like(e_nu_tev)
        for start in range(0, dist_arr.size, 4096):
            sl = slice(start, start + 4096)
            s_c = rs.boost_two_sided_jet_sed(
                nu_pp_in,
                sed_nu_in,
                nu_equiv_hz,
                gamma_bulk=bh_gam,
                viewing_angle_rad=th_arr[sl],
                ref_viewing_angle_rad=A0620_INCL_RAD,
                distance_kpc=dist_arr[sl],
                ref_distance_kpc=A0620_DIST_KPC,
                geometry="continuous",
                luminosity_scale=l_sc[sl],
                frequency_scale=f_sc[sl],
                include_counterjet=True,
                bounds="zero",
            )
            total += np.sum(s_c, axis=0) * w_comp
        return total

    nu_disc_u = _accum_neutrino(dist_d, m_disc, th_d_uni, w_disc_u)
    nu_disc_l = _accum_neutrino(dist_d[:n_disc_l], m_disc[:n_disc_l], th_d_uni[:n_disc_l], w_disc_l)
    nu_bulge_uni = _accum_neutrino(dist_b, m_bulge, th_b_uni, w_bulge)
    nu_disc_u_iso = _accum_neutrino(dist_d, m_disc, th_d_iso, w_disc_u)
    nu_bulge_iso = _accum_neutrino(dist_b, m_bulge, th_b_iso, w_bulge)

    # 4. Radio 1.28 GHz cumulative source counts logN-logS
    nu_radio = np.array([1.28e9])
    radio_f_d_uni = rs.boost_two_sided_jet_sed(
        nu_hz,
        bh_sed["jet_total"],
        nu_radio,
        gamma_bulk=bh_gam,
        viewing_angle_rad=th_d_uni,
        ref_viewing_angle_rad=A0620_INCL_RAD,
        distance_kpc=dist_d,
        ref_distance_kpc=A0620_DIST_KPC,
        geometry="continuous",
        luminosity_scale=m_disc / A0620_MASS_MSUN,
        frequency_scale=np.power(m_disc / A0620_MASS_MSUN, -0.5),
        include_counterjet=True,
        bounds="zero",
    )[:, 0]
    radio_f_d_iso = rs.boost_two_sided_jet_sed(
        nu_hz,
        bh_sed["jet_total"],
        nu_radio,
        gamma_bulk=bh_gam,
        viewing_angle_rad=th_d_iso,
        ref_viewing_angle_rad=A0620_INCL_RAD,
        distance_kpc=dist_d,
        ref_distance_kpc=A0620_DIST_KPC,
        geometry="continuous",
        luminosity_scale=m_disc / A0620_MASS_MSUN,
        frequency_scale=np.power(m_disc / A0620_MASS_MSUN, -0.5),
        include_counterjet=True,
        bounds="zero",
    )[:, 0]
    radio_thresh_cgs = np.geomspace(1e-21, 1e-17, 120)
    w_d_arr = np.full(n_disc_u, w_disc_u, dtype=float)
    w_dl_arr = np.full(n_disc_l, w_disc_l, dtype=float)
    radio_n_upper_uni = ss.cumulative_source_counts(
        radio_f_d_uni, radio_thresh_cgs, weights=w_d_arr
    )
    radio_n_lower_uni = ss.cumulative_source_counts(
        radio_f_d_uni[:n_disc_l], radio_thresh_cgs, weights=w_dl_arr
    )
    radio_n_upper_iso = ss.cumulative_source_counts(
        radio_f_d_iso, radio_thresh_cgs, weights=w_d_arr
    )

    f_10ujy = 10.0e-6 * 1.0e-23 * 1.28e9
    n_radio_10ujy_upper_uni = float(
        ss.cumulative_source_counts(radio_f_d_uni, np.array([f_10ujy]), weights=w_d_arr)[0]
    )
    n_radio_10ujy_lower_uni = float(
        ss.cumulative_source_counts(
            radio_f_d_uni[:n_disc_l], np.array([f_10ujy]), weights=w_dl_arr
        )[0]
    )
    n_radio_10ujy_upper_iso = float(
        ss.cumulative_source_counts(radio_f_d_iso, np.array([f_10ujy]), weights=w_d_arr)[0]
    )

    # 5. Orientation-prior analytic moments & paired detectability trials
    gam_grid = np.array([1.5, 2.0, 2.5, 3.0, 4.0])
    d3_uni = np.array(
        [
            rs.doppler_moment_analytic(g, 3.0, distribution="uniform", min_angle_rad=th1)
            for g in gam_grid
        ]
    )
    d3_iso = np.array(
        [rs.doppler_moment_analytic(g, 3.0, distribution="isotropic") for g in gam_grid]
    )
    d4_uni = np.array(
        [
            rs.doppler_moment_analytic(g, 4.0, distribution="uniform", min_angle_rad=th1)
            for g in gam_grid
        ]
    )
    d4_iso = np.array(
        [rs.doppler_moment_analytic(g, 4.0, distribution="isotropic") for g in gam_grid]
    )
    p_lt17_uni = rs.small_angle_probability(
        math.radians(17.0), distribution="uniform", min_angle_rad=th1
    )
    p_lt17_iso = rs.small_angle_probability(math.radians(17.0), distribution="isotropic")

    trials = run_paired_detectability_trials(
        nu_hz,
        bh_sed["jet_total"],
        n_realizations=cfg["n_realizations"],
        pop_fraction=cfg["pop_fraction"],
        seed=20240901,
    )

    # 6. Analytic HAWC diffuse & IceCube templates
    nu_hawc = np.geomspace(
        0.3 * TEV_TO_ERG / H_PLANCK_ERG_S, 20.0 * TEV_TO_ERG / H_PLANCK_ERG_S, 40
    )
    hawc_diff_inner = analytic_hawc_diffuse_flux(nu_hawc, "inner")
    hawc_diff_outer = analytic_hawc_diffuse_flux(nu_hawc, "outer")

    # 7. Independent Galactic CR thin-disc transport benchmark
    cr_bench = compute_independent_cr_benchmark(cfg["n_k_cr"], cfg["n_p_cr"])

    # Keep results.npz compact (<= 1.2 MiB, well under the 2 MiB repo file cap) by storing
    # up to 15,000 deterministic disc samples and 10,000 bulge samples in float64 while
    # retaining exact full-population counts and accumulated ROI spectra.
    n_store_d = min(n_disc_u, 15_000)
    n_store_b = min(n_bulge, 10_000)

    payload: dict[str, np.ndarray | float] = {
        "nu_hz": nu_hz,
        "e_nu_tev": e_nu_tev,
        "nu_hawc_hz": nu_hawc,
        "hawc_diff_inner": hawc_diff_inner,
        "hawc_diff_outer": hawc_diff_outer,
        "icecube_pi0": icecube_galactic_neutrino_template(e_nu_tev, "pi0"),
        "icecube_kra5": icecube_galactic_neutrino_template(e_nu_tev, "kra5"),
        "icecube_kra50": icecube_galactic_neutrino_template(e_nu_tev, "kra50"),
        "n_disc_sampled": float(n_disc_u),
        "n_bulge_sampled": float(n_bulge),
        "n_gc_sampled": float(n_gc),
        "disc_xyz_kpc": xyz_disc[:n_store_d],
        "disc_r_kpc": np.hypot(xyz_disc[:n_store_d, 0], xyz_disc[:n_store_d, 1]),
        "disc_z_kpc": xyz_disc[:n_store_d, 2],
        "disc_lon_deg": lon_d[:n_store_d],
        "disc_lat_deg": lat_d[:n_store_d],
        "disc_dist_kpc": dist_d[:n_store_d],
        "bulge_xyz_kpc": xyz_bulge[:n_store_b],
        "bulge_lon_deg": lon_b[:n_store_b],
        "bulge_lat_deg": lat_b[:n_store_b],
        "bulge_dist_kpc": dist_b[:n_store_b],
        "gc_dist_kpc": dist_c,
        "orient_gamma_grid": gam_grid,
        "orient_d3_uni": d3_uni,
        "orient_d3_iso": d3_iso,
        "orient_d4_uni": d4_uni,
        "orient_d4_iso": d4_iso,
        "orient_p_lt17_uni": p_lt17_uni,
        "orient_p_lt17_iso": p_lt17_iso,
        "radio_thresh_cgs": radio_thresh_cgs,
        "radio_n_upper_uni": radio_n_upper_uni,
        "radio_n_lower_uni": radio_n_lower_uni,
        "radio_n_upper_iso": radio_n_upper_iso,
        "n_radio_10ujy_upper_uni": n_radio_10ujy_upper_uni,
        "n_radio_10ujy_lower_uni": n_radio_10ujy_lower_uni,
        "n_radio_10ujy_upper_iso": n_radio_10ujy_upper_iso,
        "nu_disc_upper": nu_disc_u,
        "nu_disc_lower": nu_disc_l,
        "nu_bulge": nu_bulge_uni,
        "nu_disc_upper_iso": nu_disc_u_iso,
        "nu_bulge_iso": nu_bulge_iso,
        "nu_total_upper": nu_disc_u + nu_bulge_uni,
        "nu_total_lower": nu_disc_l + nu_bulge_uni,
        "nu_total_upper_iso": nu_disc_u_iso + nu_bulge_iso,
        "surrogate_sens_bhjet_half": bh_sed_half["jet_total"],
        "surrogate_sens_bhjet_double": bh_sed_double["jet_total"],
    }

    for k, v in norm_audit.items():
        payload[f"norm_{k}"] = v
    for k, v in bh_sed.items():
        payload[f"a0620_bhjet_{k}"] = v
    for k, v in ml_sed.items():
        payload[f"a0620_mljet_{k}"] = v
    for roi in bh_disc_u_uni:
        payload[f"roi_bhjet_disc_u_uni_{roi}"] = bh_disc_u_uni[roi]
        payload[f"roi_bhjet_disc_l_uni_{roi}"] = bh_disc_l_uni[roi]
        payload[f"roi_bhjet_bulge_uni_{roi}"] = bh_bulge_uni[roi]
        payload[f"roi_bhjet_total_u_uni_{roi}"] = bh_disc_u_uni[roi] + bh_bulge_uni[roi]
        payload[f"roi_bhjet_total_l_uni_{roi}"] = bh_disc_l_uni[roi] + bh_bulge_uni[roi]
        payload[f"roi_bhjet_total_u_iso_{roi}"] = bh_disc_u_iso[roi] + bh_bulge_iso[roi]
        payload[f"roi_mljet_disc_u_uni_{roi}"] = ml_disc_u_uni[roi]
        payload[f"roi_mljet_disc_l_uni_{roi}"] = ml_disc_l_uni[roi]
        payload[f"roi_mljet_bulge_uni_{roi}"] = ml_bulge_uni[roi]
        payload[f"roi_mljet_total_u_uni_{roi}"] = ml_disc_u_uni[roi] + ml_bulge_uni[roi]
        payload[f"roi_mljet_total_l_uni_{roi}"] = ml_disc_l_uni[roi] + ml_bulge_uni[roi]
    for k, v in trials.items():
        payload[f"trial_{k}"] = v
    for k, v in cr_bench.items():
        payload[k] = v

    npz_path = out_dir / "results.npz"
    np.savez_compressed(npz_path, **payload)

    n_r = float(cfg["n_realizations"])
    elapsed = time.perf_counter() - t0
    summary = {
        "scale": scale,
        "elapsed_s": round(elapsed, 3),
        "n_realizations": cfg["n_realizations"],
        "pop_fraction": cfg["pop_fraction"],
        "norm_lor_ratio_printed_to_exact": norm_audit["n0_lor_printed_b4"]
        / norm_audit["n0_lor_exact_inf"],
        "norm_gc_onesided_vs_quoted": norm_audit["n0_gc_norm_onesided"]
        / norm_audit["n0_gc_quoted"],
        "norm_sph_ratio_exact_to_printed": norm_audit["n0_sph_exact"]
        / norm_audit["n0_sph_printed"],
        "norm_bb_quoted_vs_exact": norm_audit["n0_bb_quoted"] / norm_audit["n0_bb_exact"],
        "a0620_bhjet_ptot_over_pjet": float(bh_sed["p_tot_over_pjet"]),
        "a0620_mljet_ptot_over_pjet": float(ml_sed["p_tot_over_pjet"]),
        "orient_p_lt17_ratio": p_lt17_uni / p_lt17_iso,
        "ctao_g18_uni_mean": float(np.mean(trials["ctao_counts_uni"])),
        "ctao_g18_iso_mean": float(np.mean(trials["ctao_counts_iso"])),
        "ctao_g3_uni_mean": float(np.mean(trials["ctao_g3_uni"])),
        "ctao_g3_uni_se": float(np.std(trials["ctao_g3_uni"], ddof=1) / math.sqrt(n_r)),
        "ctao_g3_iso_mean": float(np.mean(trials["ctao_g3_iso"])),
        "ctao_g3_iso_se": float(np.std(trials["ctao_g3_iso"], ddof=1) / math.sqrt(n_r)),
        "ctao_g3_mean_dist_uni_kpc": float(trials["ctao_mean_dist_uni_kpc"]),
        "ctao_g3_mean_ang_uni_deg": float(trials["ctao_mean_ang_uni_deg"]),
        "spi_det_uni_mean": float(np.mean(trials["spi_counts_uni"])),
        "spi_det_uni_se": float(np.std(trials["spi_counts_uni"], ddof=1) / math.sqrt(n_r)),
        "spi_det_iso_mean": float(np.mean(trials["spi_counts_iso"])),
        "spi_det_iso_se": float(np.std(trials["spi_counts_iso"], ddof=1) / math.sqrt(n_r)),
        "radio_10ujy_upper_uni": n_radio_10ujy_upper_uni,
        "radio_10ujy_lower_uni": n_radio_10ujy_lower_uni,
        "radio_10ujy_upper_iso": n_radio_10ujy_upper_iso,
        "cr_frac_1tev_bhjet_fesc1": float(cr_bench["cr_frac_1tev_bhjet"]),
        "cr_frac_1tev_mljet_fesc1": float(cr_bench["cr_frac_1tev_mljet"]),
        "cr_frac_1tev_appb_fesc1": float(cr_bench["cr_frac_1tev_appb"]),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scale",
        choices=("test", "default", "paper"),
        default="default",
        help="Computation scale (test / default / paper).",
    )
    add_output_argument(parser)
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out, scale=args.scale)
    summary = run_reproduction(args.scale, out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
