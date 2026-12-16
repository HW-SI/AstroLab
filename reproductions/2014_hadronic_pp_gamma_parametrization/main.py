"""Clean-room reproduction of Kafexhiu, Aharonian, Taylor & Vila (2014).

Phys. Rev. D 90(12), 123014 (arXiv:1406.7369v2):
"Parametrization of gamma-ray production cross-sections for pp interactions in a
broad proton energy range from the kinematic threshold to PeV energies."

All calculations are deterministic, independent evaluations of the published
parametrization (Eqs. 1-29 and Tables IV, V, VII, VIII) via the reusable modules
`astrolab.two_body_decay`, `astrolab.hadronic_pp`, `astrolab.nuclear_enhancement`,
`astrolab.hadronic_radiation`, and `astrolab.cr_kinematics`. This script never
reads digitized reference data in `reference/`.

Usage:
    ./.conda/bin/python reproductions/2014_hadronic_pp_gamma_parametrization/main.py \
        --scale default
"""

from __future__ import annotations

import argparse
import json
import pathlib
import resource
import sys
import time
from functools import partial

import numpy as np
from scipy.optimize import brentq, least_squares

from astrolab._io import add_output_argument, output_directory
from astrolab.cr_kinematics import (
    M_PROTON_GEV,
    beta_from_momentum,
    momentum_per_nucleon_from_kinetic,
)
from astrolab.hadronic_pp import (
    M_PI0_GEV,
    PP_BREAKPOINTS_GEV,
    PP_MODEL_NAMES,
    inclusive_neutral_pion_cross_section,
    neutral_pion_multiplicity,
    pp_exclusive_two_pion_fit,
    pp_gamma_differential_cross_section,
    pp_gamma_energy_bounds,
    pp_gamma_peak,
    pp_gamma_shape,
    pp_inelastic_cross_section,
    pp_pion_max_energy,
    pp_pion_threshold,
    pp_single_pi0_cross_section,
    pp_two_pi0_cross_section,
)
from astrolab.hadronic_radiation import (
    gamma_emissivity_delta_approx,
    gamma_emissivity_from_momentum_intensity,
    min_proton_kinetic_energy_for_gamma,
    secondary_spectrum_moments,
)
from astrolab.nuclear_enhancement import (
    high_energy_nuclear_growth,
    nuclear_enhancement_coefficients,
    nuclear_enhancement_direct_sum,
    nuclear_enhancement_factor,
)

HERE = pathlib.Path(__file__).resolve().parent

# Gaisser (2002) cosmic-ray & Meyer (1985) local Galactic ISM abundances (draft.tex L657)
CR_A = np.array([1.0, 4.0, 14.0, 25.0, 56.0], dtype=np.float64)
CR_Y = np.array([1.0, 5.51e-2, 3.25e-3, 1.61e-3, 3.68e-4], dtype=np.float64)
ISM_A = np.array([1.0, 4.0, 12.0, 14.0, 16.0, 20.0, 24.0, 28.0, 32.0, 56.0], dtype=np.float64)
ISM_Y = np.array(
    [1.0, 9.59e-2, 4.65e-4, 8.3e-5, 8.3e-4, 1.2e-4, 3.87e-5, 3.69e-5, 1.59e-5, 3.25e-5],
    dtype=np.float64,
)

# Table VIII cutoff parameters (a, b) for beta' = a * beta / (beta + b)
TABLE_VIII_AB: dict[str, dict[float, tuple[float, float]]] = {
    "geant4": {
        1.5: (1.0, 1.0),
        1.75: (1.1, 1.1),
        2.0: (1.3, 1.1),
        2.25: (1.4, 1.2),
        2.5: (1.5, 1.1),
    },
    "pythia8": {
        1.5: (1.1, 1.2),
        1.75: (1.2, 1.3),
        2.0: (1.4, 1.4),
        2.25: (1.5, 1.5),
        2.5: (1.7, 1.7),
    },
    "sibyll": {
        1.5: (1.2, 1.2),
        1.75: (1.3, 1.3),
        2.0: (1.5, 1.4),
        2.25: (1.6, 1.4),
        2.5: (1.7, 1.5),
    },
    "qgsjet": {
        1.5: (1.1, 1.1),
        1.75: (1.2, 1.2),
        2.0: (1.3, 1.3),
        2.25: (1.4, 1.3),
        2.5: (1.5, 1.4),
    },
}

SCALE_CONFIGS = {
    "test": {
        "n_tp_grid": 160,
        "n_eg_single": 120,
        "n_eg_sed": 48,
        "n_seg_quad": 32,
        "n_quad_moments": 64,
        "alphas": (1.5, 2.0, 2.5),
        "betas": (0.5, 1.0, 2.0),
        "n_eg_thresh": 64,
        "n_eg_cut": 48,
        "n_seg_fit": 20,
    },
    "default": {
        "n_tp_grid": 640,
        "n_eg_single": 320,
        "n_eg_sed": 160,
        "n_seg_quad": 64,
        "n_quad_moments": 128,
        "alphas": (1.5, 1.75, 2.0, 2.25, 2.5),
        "betas": (0.5, 1.0, 2.0),
        "n_eg_thresh": 160,
        "n_eg_cut": 120,
        "n_seg_fit": 32,
    },
    "paper": {
        "n_tp_grid": 1600,
        "n_eg_single": 640,
        "n_eg_sed": 320,
        "n_seg_quad": 128,
        "n_quad_moments": 192,
        "alphas": (1.5, 1.75, 2.0, 2.25, 2.5),
        "betas": (0.5, 0.75, 1.0, 1.5, 2.0),
        "n_eg_thresh": 240,
        "n_eg_cut": 180,
        "n_seg_fit": 48,
    },
}


def _rss_mib() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024.0 * 1024.0) if sys.platform == "darwin" else raw / 1024.0


def _cutoff_power_law_p(
    p_gev_c: np.ndarray, alpha_p: float, p_max_gev_c: float, beta_p: float
) -> np.ndarray:
    """Eq. (26) proton momentum intensity shape p^-alpha * exp[-(p / p_max)^beta]."""
    ratio = p_gev_c / p_max_gev_c
    exponent = -alpha_p * np.log(p_gev_c) - (ratio**beta_p)
    return np.exp(np.clip(exponent, -700.0, 700.0))


def _fit_threshold_eq27(eg: np.ndarray, phi: np.ndarray, alpha_p: float) -> dict[str, float]:
    """Fit Eq. (27): Phi_gamma(E) = B * E^eta * (1 + 2 E / m_pi)^(-delta) on threshold window."""
    e2_phi = (eg * eg) * phi
    ref_1gev = float(np.exp(np.interp(np.log(1.0), np.log(eg), np.log(e2_phi))))
    mask = (eg <= 1.0) & (e2_phi >= 1.0e-3 * ref_1gev) & (phi > 0.0)
    x = eg[mask]
    y_log = np.log(phi[mask])
    u = np.log1p(2.0 * x / M_PI0_GEV)
    lx = np.log(x)

    def resid(p: np.ndarray) -> np.ndarray:
        return (p[0] + p[1] * lx - p[2] * u) - y_log

    eta0 = 0.1 + 0.9 * alpha_p
    res = least_squares(resid, x0=np.array([y_log[0], eta0, 2.0 * eta0]), method="lm")
    pred = np.exp(res.x[0] + res.x[1] * lx - res.x[2] * u)
    max_rel = float(np.max(np.abs(pred / phi[mask] - 1.0)))
    return {
        "eta_fit": float(res.x[1]),
        "delta_fit": float(res.x[2]),
        "eta_paper_approx": float(0.1 + 0.9 * alpha_p),
        "delta_over_eta": float(res.x[2] / res.x[1]),
        "max_rel_err": max_rel,
    }


def _fit_cutoff_eq28_dynamic(
    j_cut_fn,
    ds_fn,
    *,
    alpha_p: float,
    p_max: float,
    tp_hi_gev: float,
    n_eg_cut: int,
    n_seg_fit: int,
) -> dict[str, object]:
    """Dynamically locate the 1e-3 * E^2 Phi(10 GeV) cutoff window and fit Eq. (28)."""
    e_kin_cap = 0.85 * float(pp_gamma_energy_bounds(tp_hi_gev)[1])
    phi_10 = float(
        gamma_emissivity_from_momentum_intensity(
            10.0,
            j_cut_fn,
            hydrogen_density_cm3=1.0,
            dsigma_fn=ds_fn,
            tp_max_gev=tp_hi_gev,
            n_per_segment=n_seg_fit,
            prefactor_override=1.0,
        )
    )
    ref_10 = 100.0 * phi_10

    # Coarse logarithmic scan from 10 GeV to e_kin_cap to find where E^2 Phi falls to 1e-3 * ref_10
    probe_eg = np.geomspace(10.0, min(e_kin_cap, 4.0e5), 36)
    probe_phi = gamma_emissivity_from_momentum_intensity(
        probe_eg,
        j_cut_fn,
        hydrogen_density_cm3=1.0,
        dsigma_fn=ds_fn,
        tp_max_gev=tp_hi_gev,
        n_per_segment=max(16, n_seg_fit // 2),
        prefactor_override=1.0,
    )
    probe_ratio = (probe_eg * probe_eg * probe_phi) / ref_10
    below = np.where(probe_ratio <= 1.0e-3)[0]
    if below.size > 0 and below[0] > 0:
        idx = int(below[0])
        # Log-linear interpolate exact crossing between probe_eg[idx-1] and probe_eg[idx]
        r0, r1 = max(probe_ratio[idx - 1], 1.0e-30), max(probe_ratio[idx], 1.0e-30)
        frac = (np.log(1.0e-3) - np.log(r0)) / (np.log(r1) - np.log(r0))
        e_hi = float(
            np.exp(np.log(probe_eg[idx - 1]) + frac * np.log(probe_eg[idx] / probe_eg[idx - 1]))
        )
        incomplete_window = False
        end_ratio = 1.0e-3
    else:
        e_hi = float(probe_eg[-1])
        incomplete_window = True
        end_ratio = float(probe_ratio[-1])

    eg = np.geomspace(10.0, e_hi, n_eg_cut)
    phi = gamma_emissivity_from_momentum_intensity(
        eg,
        j_cut_fn,
        hydrogen_density_cm3=1.0,
        dsigma_fn=ds_fn,
        tp_max_gev=tp_hi_gev,
        n_per_segment=n_seg_fit,
        prefactor_override=1.0,
    )
    e2_phi = (eg * eg) * phi
    mask = (e2_phi >= 1.0e-3 * ref_10) & (phi > 0.0)
    x = eg[mask]
    y_log = np.log(phi[mask])
    lx = np.log(x)

    def resid(p: np.ndarray) -> np.ndarray:
        log_a, alpha_g, log_ecut, beta_g = p
        return (log_a - alpha_g * lx - np.exp(beta_g * (lx - log_ecut))) - y_log

    p0 = np.array([y_log[0] + alpha_p * lx[0], alpha_p - 0.05, np.log(0.1 * p_max), 0.6])
    bounds = ([-100.0, 0.5, np.log(5.0), 0.1], [100.0, 4.5, np.log(50.0 * p_max), 3.0])
    res = least_squares(resid, x0=p0, bounds=bounds, max_nfev=4000)
    log_a, alpha_g, log_ecut, beta_g = res.x
    pred = np.exp(log_a - alpha_g * lx - np.exp(beta_g * (lx - log_ecut)))
    max_rel = float(np.max(np.abs(pred / phi[mask] - 1.0)))
    return {
        "alpha_gamma": float(alpha_g),
        "e_cut_gev": float(np.exp(log_ecut)),
        "beta_gamma": float(beta_g),
        "max_rel_err": max_rel,
        "window_upper_gev": float(e_hi),
        "incomplete_window": bool(incomplete_window),
        "end_ratio_to_10gev": float(end_ratio),
    }


def run_reproduction(scale: str, out_dir: pathlib.Path) -> None:
    """Execute the full Kafexhiu et al. (2014) reproduction at the requested scale."""
    t0 = time.perf_counter()
    cfg = SCALE_CONFIGS[scale]
    t_th = pp_pion_threshold()

    # ------------------------------------------------------------------
    # 1. Cross-sections, multiplicities & near-threshold root audit
    # ------------------------------------------------------------------
    tp_grid = np.geomspace(t_th * (1.0 + 1.0e-5), 1.0e6, cfg["n_tp_grid"])
    tp_low = np.geomspace(t_th * (1.0 + 1.0e-5), 2.0, max(120, cfg["n_tp_grid"] // 2))

    sig_inel_grid = pp_inelastic_cross_section(tp_grid)
    sig_1pi_low = pp_single_pi0_cross_section(tp_low)
    sig_2pi_low = pp_two_pi0_cross_section(tp_low)
    sig_inel_low = pp_inelastic_cross_section(tp_low)
    sig_excl_pp2pi0 = pp_exclusive_two_pion_fit(tp_low, "pp2pi0")
    sig_excl_xpippi0 = pp_exclusive_two_pion_fit(tp_low, "x_pip_pi0")

    tp_crossing = float(
        brentq(
            lambda t: float(pp_single_pi0_cross_section(t) - pp_inelastic_cross_section(t)),
            t_th + 1.0e-5,
            0.35,
            xtol=1.0e-14,
        )
    )

    mult_grid: dict[str, np.ndarray] = {}
    sig_pi_grid: dict[str, np.ndarray] = {}
    amax_grid: dict[str, np.ndarray] = {}
    for m in PP_MODEL_NAMES:
        ext = m == "geant4"
        mult_grid[m] = neutral_pion_multiplicity(tp_grid, model=m, allow_extrapolation=ext)
        sig_pi_grid[m] = inclusive_neutral_pion_cross_section(
            tp_grid, model=m, allow_extrapolation=ext
        )
        amax_grid[m] = pp_gamma_peak(tp_grid, model=m, allow_extrapolation=ext)
    # Also compute Geant4 native peak on T_p >= 1 GeV for Fig. 1(d) comparison
    amax_g4_native = pp_gamma_peak(
        tp_grid, model="geant4", native_branch=True, allow_extrapolation=True
    )

    # Exact regression anchor table (keep low-energy channel fits strictly within T_p <= 2 GeV)
    anchor_tps = [0.28, 0.30, 0.40, 0.60, 1.0, 1.25, 2.0, 5.0, 10.0, 100.0, 1.0e3, 1.0e5, 1.0e6]
    xs_anchors: dict[str, dict[str, float]] = {}
    for t_val in anchor_tps:
        t_key = f"{t_val:g}"
        entry: dict[str, float] = {
            "sigma_inel_mb": float(pp_inelastic_cross_section(t_val)),
            "sigma_pi_geant4_mb": float(
                inclusive_neutral_pion_cross_section(
                    t_val, model="geant4", allow_extrapolation=True
                )
            ),
            "amax_geant4_mb_per_gev": float(
                pp_gamma_peak(t_val, model="geant4", allow_extrapolation=True)
            ),
        }
        if t_val <= 2.0:
            entry["sigma_1pi_mb"] = float(pp_single_pi0_cross_section(t_val))
            entry["sigma_2pi_mb"] = float(pp_two_pi0_cross_section(t_val))
        xs_anchors[t_key] = entry

    high_tps = [100.0 + 1.0e-9, 1.0e3, 1.0e4, 1.0e5, 1.0e6]
    model_comparison_he: dict[str, dict[str, dict[str, float]]] = {}
    for m in PP_MODEL_NAMES:
        ext = m == "geant4"
        per_t: dict[str, dict[str, float]] = {}
        for t_val in high_tps:
            k = "100+" if t_val < 200.0 else f"{int(round(t_val))}"
            per_t[k] = {
                "mult": float(neutral_pion_multiplicity(t_val, model=m, allow_extrapolation=ext)),
                "sigma_pi_mb": float(
                    inclusive_neutral_pion_cross_section(t_val, model=m, allow_extrapolation=ext)
                ),
                "amax_mb_per_gev": float(pp_gamma_peak(t_val, model=m, allow_extrapolation=ext)),
                "dsigma_at_0p1tp_mb_per_gev": float(
                    pp_gamma_differential_cross_section(
                        t_val, 0.1 * t_val, model=m, allow_extrapolation=ext
                    )
                ),
            }
        model_comparison_he[m] = per_t

    # ------------------------------------------------------------------
    # 2. Differential spectra, PRD vs arXiv 1 GeV audit, symmetry & moments
    # ------------------------------------------------------------------
    eg_1gev = np.geomspace(0.006, 0.778, cfg["n_eg_single"])
    ds_1gev_prd = pp_gamma_differential_cross_section(
        1.0, eg_1gev, model="geant4", boundary_convention="prd"
    )
    ds_1gev_arxiv = pp_gamma_differential_cross_section(
        1.0, eg_1gev, model="geant4", boundary_convention="arxiv"
    )

    eg_1tev = np.geomspace(1.0e-2, 9.95e2, cfg["n_eg_single"])
    ds_1tev = {
        m: pp_gamma_differential_cross_section(1.0e3, eg_1tev, model=m) for m in PP_MODEL_NAMES
    }

    half_m = 0.5 * M_PI0_GEV
    z_sym = np.linspace(0.05, 8.5, 80)
    sym_max_err = {}
    for m in PP_MODEL_NAMES:
        dp = pp_gamma_differential_cross_section(1.0e3, half_m * np.exp(z_sym), model=m)
        dm = pp_gamma_differential_cross_section(1.0e3, half_m * np.exp(-z_sym), model=m)
        a_pk = float(pp_gamma_peak(1.0e3, model=m))
        sym_max_err[m] = float(np.max(np.abs(dp - dm)) / a_pk)

    moment_tps = np.array([0.28, 0.30, 0.40, 0.60, 1.0, 2.0, 5.0, 10.0, 100.0, 1.0e3, 1.0e5, 1.0e6])
    moments_ledger: dict[str, dict[str, list[float]]] = {}
    for m in PP_MODEL_NAMES:
        ext = m == "geant4"
        mom = secondary_spectrum_moments(
            moment_tps,
            partial(pp_gamma_differential_cross_section, model=m, allow_extrapolation=ext),
            partial(inclusive_neutral_pion_cross_section, model=m, allow_extrapolation=ext),
            pp_inelastic_cross_section,
            n_quad=cfg["n_quad_moments"],
        )
        moments_ledger[m] = {
            "m0_mb": [float(v) for v in mom.m0_mb],
            "m1_mb_gev": [float(v) for v in mom.m1_mb_gev],
            "r_number": [float(v) for v in mom.r_number],
            "k_gamma": [float(v) for v in mom.k_gamma],
        }

    # ------------------------------------------------------------------
    # 3. Complete piecewise boundary discontinuity fingerprint
    # ------------------------------------------------------------------
    boundary_specs = [
        ("0.56", 0.56, "geant4"),
        ("1.0", 1.0, "geant4"),
        ("2.0", 2.0, "geant4"),
        ("4.0", 4.0, "geant4"),
        ("5.0", 5.0, "geant4"),
        ("20.0", 20.0, "geant4"),
        ("50.0_pythia8", 50.0, "pythia8"),
        ("100.0_geant4", 100.0, "geant4"),
        ("100.0_sibyll", 100.0, "sibyll"),
        ("100.0_qgsjet", 100.0, "qgsjet"),
    ]
    boundary_audit: dict[str, dict[str, float]] = {}
    for label, tb, m in boundary_specs:
        t_lo = float(np.nextafter(tb, -np.inf))
        t_hi = float(np.nextafter(tb, np.inf))
        sp_lo = float(inclusive_neutral_pion_cross_section(t_lo, model=m))
        sp_hi = float(inclusive_neutral_pion_cross_section(t_hi, model=m))
        am_lo = float(pp_gamma_peak(t_lo, model=m))
        am_hi = float(pp_gamma_peak(t_hi, model=m))

        epi_b = float(pp_pion_max_energy(tb))
        y_half = 0.5 * (M_PI0_GEV + epi_b)
        eg_half = 0.5 * (y_half + np.sqrt(y_half * y_half - M_PI0_GEV * M_PI0_GEV))
        f_lo = float(pp_gamma_shape(t_lo, eg_half, model=m))
        f_hi = float(pp_gamma_shape(t_hi, eg_half, model=m))
        d02_lo = float(pp_gamma_differential_cross_section(t_lo, 0.2, model=m))
        d02_hi = float(pp_gamma_differential_cross_section(t_hi, 0.2, model=m))

        boundary_audit[label] = {
            "tp_gev": tb,
            "delta_sigma_pi_pct": 100.0 * (sp_hi / sp_lo - 1.0),
            "delta_amax_pct": 100.0 * (am_hi / am_lo - 1.0),
            "delta_f_x05_pct": 100.0 * (f_hi / f_lo - 1.0),
            "delta_dsigma_x05_pct": 100.0 * ((am_hi * f_hi) / (am_lo * f_lo) - 1.0),
            "delta_dsigma_0p2gev_pct": 100.0 * (d02_hi / d02_lo - 1.0),
        }

    # ------------------------------------------------------------------
    # 4. Nuclear enhancement factor (Sec. IV, Fig. 14)
    # ------------------------------------------------------------------
    nuc_coeffs = nuclear_enhancement_coefficients(CR_A, CR_Y, ISM_A, ISM_Y)
    tp_nuc = np.geomspace(1.0, 1.0e6, cfg["n_tp_grid"])
    eps_with_g = nuclear_enhancement_factor(
        tp_nuc, nuc_coeffs, pp_inelastic_cross_section, include_growth=True
    )
    eps_no_g = nuclear_enhancement_factor(
        tp_nuc, nuc_coeffs, pp_inelastic_cross_section, include_growth=False
    )
    eps_direct_check = nuclear_enhancement_direct_sum(
        np.array([1.0, 10.0, 100.0, 1.0e3, 1.0e5, 1.0e6]),
        CR_A,
        CR_Y,
        ISM_A,
        ISM_Y,
        pp_inelastic_cross_section,
        include_growth=True,
    )
    eps_split_check = nuclear_enhancement_factor(
        np.array([1.0, 10.0, 100.0, 1.0e3, 1.0e5, 1.0e6]),
        nuc_coeffs,
        pp_inelastic_cross_section,
        include_growth=True,
    )
    nuc_closure_max_rel = float(np.max(np.abs(eps_direct_check / eps_split_check - 1.0)))

    # Explicit raw evaluation below 1 GeV/n strictly to diagnose Glauber breakdown
    tp_nuc_low = np.array([0.28, 0.29, 0.30, 0.40, 0.60, 1.0, 10.0, 1.0e3, 1.0e6])
    eps_low_raw = nuclear_enhancement_factor(
        tp_nuc_low,
        nuc_coeffs,
        pp_inelastic_cross_section,
        include_growth=True,
        low_energy_policy="raw",
    )
    g_1e6 = float(high_energy_nuclear_growth(1.0e6, pp_inelastic_cross_section))

    # ------------------------------------------------------------------
    # 5. Astrophysical SED (Fig. 15: Geant4, alpha=2, beta=1, p_max=1e4 GeV)
    # ------------------------------------------------------------------
    # Include m_pi0 / 2 explicitly so cusp-shaped delta-approx peak is resolved exactly
    eg_sed = np.unique(np.sort(np.append(np.geomspace(1.0e-2, 1.6e4, cfg["n_eg_sed"]), half_m)))
    ds_g4 = partial(pp_gamma_differential_cross_section, model="geant4")
    j_fig15 = partial(_cutoff_power_law_p, alpha_p=2.0, p_max_gev_c=1.0e4, beta_p=1.0)

    def _j_fig15_t(tp: np.ndarray) -> np.ndarray:
        p = momentum_per_nucleon_from_kinetic(tp)
        return j_fig15(p) / beta_from_momentum(p)

    phi_fig15 = gamma_emissivity_from_momentum_intensity(
        eg_sed,
        j_fig15,
        hydrogen_density_cm3=1.0,
        dsigma_fn=ds_g4,
        tp_max_gev=1.0e5,
        n_per_segment=cfg["n_seg_quad"],
        prefactor_override=1.0,
    )
    phi_fig15_no_jac = gamma_emissivity_from_momentum_intensity(
        eg_sed,
        j_fig15,
        hydrogen_density_cm3=1.0,
        dsigma_fn=ds_g4,
        tp_max_gev=1.0e5,
        n_per_segment=cfg["n_seg_quad"],
        prefactor_override=1.0,
        include_jacobian=False,
    )
    enh_clamped_1gev = partial(
        nuclear_enhancement_factor,
        coefficients=nuc_coeffs,
        pp_inelastic_fn=pp_inelastic_cross_section,
        include_growth=True,
        min_valid_energy_gev=1.0,
        low_energy_policy="clamp",
    )
    phi_fig15_nuc = gamma_emissivity_from_momentum_intensity(
        eg_sed,
        j_fig15,
        hydrogen_density_cm3=1.0,
        dsigma_fn=ds_g4,
        tp_max_gev=1.0e5,
        n_per_segment=cfg["n_seg_quad"],
        enhancement_fn=enh_clamped_1gev,
        prefactor_override=1.0,
    )
    # Singularity-free hyperbolic delta-approximation integration (K_pi T_p = m_pi cosh u)
    phi_fig15_delta = gamma_emissivity_delta_approx(
        eg_sed,
        _j_fig15_t,
        hydrogen_density_cm3=1.0,
        tp_max_gev=1.0e5,
        n_quad=128,
        prefactor_override=1.0,
    )
    phi_fig15_delta_64 = gamma_emissivity_delta_approx(
        eg_sed,
        _j_fig15_t,
        hydrogen_density_cm3=1.0,
        tp_max_gev=1.0e5,
        n_quad=64,
        prefactor_override=1.0,
    )
    pos_del = phi_fig15_delta > 0.0
    delta_conv_64_128 = float(
        np.max(np.abs(phi_fig15_delta_64[pos_del] / phi_fig15_delta[pos_del] - 1.0))
    )

    # Exact peak evaluation at m_pi0 / 2 (no grid interpolation)
    phi_pk_full = float(
        gamma_emissivity_from_momentum_intensity(
            half_m,
            j_fig15,
            hydrogen_density_cm3=1.0,
            dsigma_fn=ds_g4,
            tp_max_gev=1.0e5,
            n_per_segment=64,
            prefactor_override=1.0,
        )
    )
    phi_pk_nojac = float(
        gamma_emissivity_from_momentum_intensity(
            half_m,
            j_fig15,
            hydrogen_density_cm3=1.0,
            dsigma_fn=ds_g4,
            tp_max_gev=1.0e5,
            n_per_segment=64,
            prefactor_override=1.0,
            include_jacobian=False,
        )
    )
    phi_pk_nuc = float(
        gamma_emissivity_from_momentum_intensity(
            half_m,
            j_fig15,
            hydrogen_density_cm3=1.0,
            dsigma_fn=ds_g4,
            tp_max_gev=1.0e5,
            n_per_segment=64,
            enhancement_fn=enh_clamped_1gev,
            prefactor_override=1.0,
        )
    )
    phi_pk_delta = float(
        gamma_emissivity_delta_approx(
            half_m,
            _j_fig15_t,
            hydrogen_density_cm3=1.0,
            tp_max_gev=1.0e5,
            n_quad=128,
            prefactor_override=1.0,
        )
    )

    # 11 Fig. 15 benchmark energies: grid convergence (32/64/128) & direct p-quadrature invariance
    fig15_bench_eg = np.array(
        [0.01, 0.02, half_m, 0.1, 0.2, 0.5, 1.0, 10.0, 100.0, 1000.0, 10000.0]
    )
    phi_32 = gamma_emissivity_from_momentum_intensity(
        fig15_bench_eg,
        j_fig15,
        hydrogen_density_cm3=1.0,
        dsigma_fn=ds_g4,
        tp_max_gev=1.0e5,
        n_per_segment=32,
        prefactor_override=1.0,
    )
    phi_64 = gamma_emissivity_from_momentum_intensity(
        fig15_bench_eg,
        j_fig15,
        hydrogen_density_cm3=1.0,
        dsigma_fn=ds_g4,
        tp_max_gev=1.0e5,
        n_per_segment=64,
        prefactor_override=1.0,
    )
    phi_128 = gamma_emissivity_from_momentum_intensity(
        fig15_bench_eg,
        j_fig15,
        hydrogen_density_cm3=1.0,
        dsigma_fn=ds_g4,
        tp_max_gev=1.0e5,
        n_per_segment=128,
        prefactor_override=1.0,
    )
    conv_32_64 = float(np.max(np.abs(phi_32 / phi_64 - 1.0)))
    conv_64_128 = float(np.max(np.abs(phi_64 / phi_128 - 1.0)))

    p_max_1e5 = float(momentum_per_nucleon_from_kinetic(1.0e5))
    t_mins_b = min_proton_kinetic_energy_for_gamma(fig15_bench_eg)
    p_mins_b = momentum_per_nucleon_from_kinetic(t_mins_b)
    p_breaks = [float(momentum_per_nucleon_from_kinetic(b)) for b in PP_BREAKPOINTS_GEV]
    gl_x, gl_w = np.polynomial.legendre.leggauss(64)
    phi_direct_p = np.zeros_like(fig15_bench_eg)
    for idx_e, (e_val, p0) in enumerate(zip(fig15_bench_eg, p_mins_b)):
        edges = [float(p0), *[b for b in p_breaks if p0 < b < p_max_1e5], p_max_1e5]
        acc = 0.0
        for a, b in zip(edges[:-1], edges[1:]):
            la, lb = np.log(a), np.log(b)
            p_n = np.exp(0.5 * (la + lb) + 0.5 * (lb - la) * gl_x)
            dp_w = p_n * 0.5 * (lb - la) * gl_w
            t_n = p_n * p_n / (np.sqrt(p_n * p_n + M_PROTON_GEV**2) + M_PROTON_GEV)
            acc += float(np.dot(j_fig15(p_n) * ds_g4(t_n, np.full_like(t_n, e_val)), dp_w))
        phi_direct_p[idx_e] = acc
    p_vs_t_max_rel = float(np.max(np.abs(phi_direct_p / phi_64 - 1.0)))

    fig15_thresh_fit = _fit_threshold_eq27(eg_sed, phi_fig15, alpha_p=2.0)

    # ------------------------------------------------------------------
    # 6. Spectral scaling (all 4 models) & dynamic-window Table VIII sweep
    # ------------------------------------------------------------------
    eg_thresh_sweep = np.geomspace(5.0e-3, 1.5, cfg["n_eg_thresh"])
    threshold_scaling_by_model: dict[str, dict[str, dict[str, float]]] = {}
    for m in PP_MODEL_NAMES:
        ds_m = partial(pp_gamma_differential_cross_section, model=m)
        per_a: dict[str, dict[str, float]] = {}
        for alpha_p in cfg["alphas"]:
            j_pl = partial(_cutoff_power_law_p, alpha_p=alpha_p, p_max_gev_c=1.0e5, beta_p=1.0)
            phi_th = gamma_emissivity_from_momentum_intensity(
                eg_thresh_sweep,
                j_pl,
                hydrogen_density_cm3=1.0,
                dsigma_fn=ds_m,
                tp_max_gev=1.0e5,
                n_per_segment=cfg["n_seg_fit"],
                prefactor_override=1.0,
            )
            per_a[f"{alpha_p:g}"] = _fit_threshold_eq27(eg_thresh_sweep, phi_th, alpha_p)
        threshold_scaling_by_model[m] = per_a

    # Un-cutoff decadal slope hardening check
    slope_eg = np.array([10.0, 100.0, 1000.0])
    decadal_slopes: dict[str, dict[str, float]] = {}
    ds_p8 = partial(pp_gamma_differential_cross_section, model="pythia8")
    for alpha_p in (1.5, 2.0, 2.5):

        def _j_pure(p: np.ndarray, a: float = alpha_p) -> np.ndarray:
            return p ** (-a)

        ph_g4 = gamma_emissivity_from_momentum_intensity(
            slope_eg,
            _j_pure,
            hydrogen_density_cm3=1.0,
            dsigma_fn=ds_g4,
            tp_max_gev=1.0e5,
            n_per_segment=48,
            prefactor_override=1.0,
        )
        ph_p8 = gamma_emissivity_from_momentum_intensity(
            slope_eg,
            _j_pure,
            hydrogen_density_cm3=1.0,
            dsigma_fn=ds_p8,
            tp_max_gev=1.0e6,
            n_per_segment=48,
            prefactor_override=1.0,
        )
        decadal_slopes[f"{alpha_p:g}"] = {
            "g4_gamma_10_100": float(-np.log(ph_g4[1] / ph_g4[0]) / np.log(10.0)),
            "g4_gamma_100_1000": float(-np.log(ph_g4[2] / ph_g4[1]) / np.log(10.0)),
            "p8_gamma_10_100": float(-np.log(ph_p8[1] / ph_p8[0]) / np.log(10.0)),
            "p8_gamma_100_1000": float(-np.log(ph_p8[2] / ph_p8[1]) / np.log(10.0)),
        }

    # Dynamic-window Table VIII cutoff sweep across all 4 models
    p_max_sweep = 1.0e4
    cutoff_sweep: dict[str, dict[str, dict[str, dict[str, object]]]] = {}
    for m in PP_MODEL_NAMES:
        ext = m == "geant4"
        ds_m = partial(pp_gamma_differential_cross_section, model=m, allow_extrapolation=ext)
        m_dict: dict[str, dict[str, dict[str, object]]] = {}
        for alpha_p in cfg["alphas"]:
            a_tab, b_tab = TABLE_VIII_AB[m][alpha_p]
            a_dict: dict[str, dict[str, object]] = {}
            for beta_p in cfg["betas"]:
                # Keep Geant4 within native 1e5 GeV for beta >= 1; extrapolate only for beta < 1
                tp_hi_m = 1.0e5 if (m == "geant4" and beta_p >= 1.0) else 1.0e6
                j_cut = partial(
                    _cutoff_power_law_p, alpha_p=alpha_p, p_max_gev_c=p_max_sweep, beta_p=beta_p
                )
                fit_res = _fit_cutoff_eq28_dynamic(
                    j_cut,
                    ds_m,
                    alpha_p=alpha_p,
                    p_max=p_max_sweep,
                    tp_hi_gev=tp_hi_m,
                    n_eg_cut=cfg["n_eg_cut"],
                    n_seg_fit=cfg["n_seg_fit"],
                )
                fit_res["beta_table_viii"] = float(a_tab * beta_p / (beta_p + b_tab))
                fit_res["tp_max_used_gev"] = float(tp_hi_m)
                a_dict[f"{beta_p:g}"] = fit_res
            m_dict[f"{alpha_p:g}"] = a_dict
        cutoff_sweep[m] = m_dict

    # Save compact NPZ (< 2 MiB) & strict JSON summary
    npz_payload: dict[str, np.ndarray] = {
        "tp_grid": tp_grid,
        "tp_low": tp_low,
        "sig_inel_grid": sig_inel_grid,
        "sig_inel_low": sig_inel_low,
        "sig_1pi_low": sig_1pi_low,
        "sig_2pi_low": sig_2pi_low,
        "sig_excl_pp2pi0": sig_excl_pp2pi0,
        "sig_excl_xpippi0": sig_excl_xpippi0,
        "amax_g4_native": amax_g4_native,
        "eg_1gev": eg_1gev,
        "ds_1gev_prd": ds_1gev_prd,
        "ds_1gev_arxiv": ds_1gev_arxiv,
        "eg_1tev": eg_1tev,
        "moment_tps": moment_tps,
        "tp_nuc": tp_nuc,
        "eps_with_g": eps_with_g,
        "eps_no_g": eps_no_g,
        "tp_nuc_low": tp_nuc_low,
        "eps_low_raw": eps_low_raw,
        "eg_sed": eg_sed,
        "phi_fig15": phi_fig15,
        "phi_fig15_no_jac": phi_fig15_no_jac,
        "phi_fig15_nuc": phi_fig15_nuc,
        "phi_fig15_delta": phi_fig15_delta,
        "fig15_bench_eg": fig15_bench_eg,
        "fig15_bench_e2phi": (fig15_bench_eg**2) * phi_64,
    }
    for m in PP_MODEL_NAMES:
        npz_payload[f"mult_{m}"] = mult_grid[m]
        npz_payload[f"sig_pi_{m}"] = sig_pi_grid[m]
        npz_payload[f"amax_{m}"] = amax_grid[m]
        npz_payload[f"ds_1tev_{m}"] = ds_1tev[m]
        npz_payload[f"r_num_{m}"] = np.array(moments_ledger[m]["r_number"], dtype=np.float64)
        npz_payload[f"k_gam_{m}"] = np.array(moments_ledger[m]["k_gamma"], dtype=np.float64)

    np.savez_compressed(out_dir / "results.npz", **npz_payload)

    elapsed = time.perf_counter() - t0
    rss = _rss_mib()
    e_min_th, e_max_th = pp_gamma_energy_bounds(t_th)
    summary = {
        "scale": scale,
        "elapsed_s": round(elapsed, 3),
        "peak_rss_mib": round(rss, 1),
        "constants": {
            "m_proton_gev": M_PROTON_GEV,
            "m_pi0_gev": M_PI0_GEV,
            "tp_threshold_gev": t_th,
            "epi_max_threshold_gev": float(pp_pion_max_energy(t_th)),
            "egamma_min_threshold_gev": float(e_min_th),
            "egamma_max_threshold_gev": float(e_max_th),
            "near_threshold_sigma1pi_gt_inel_crossing_gev": tp_crossing,
        },
        "table_viii_ab": {
            m: {f"{a:g}": [ab[0], ab[1]] for a, ab in d.items()} for m, d in TABLE_VIII_AB.items()
        },
        "cross_section_anchors": xs_anchors,
        "high_energy_model_comparison": model_comparison_he,
        "prd_vs_arxiv_1gev": {
            "egamma_0p2_prd_mb_per_gev": float(
                pp_gamma_differential_cross_section(
                    1.0, 0.2, model="geant4", boundary_convention="prd"
                )
            ),
            "egamma_0p2_arxiv_mb_per_gev": float(
                pp_gamma_differential_cross_section(
                    1.0, 0.2, model="geant4", boundary_convention="arxiv"
                )
            ),
            "egamma_0p01_prd_mb_per_gev": float(
                pp_gamma_differential_cross_section(
                    1.0, 0.01, model="geant4", boundary_convention="prd"
                )
            ),
            "egamma_0p01_arxiv_mb_per_gev": float(
                pp_gamma_differential_cross_section(
                    1.0, 0.01, model="geant4", boundary_convention="arxiv"
                )
            ),
        },
        "log_symmetry_max_rel_err_1tev": sym_max_err,
        "moments_ledger": {
            "tp_gev": [float(v) for v in moment_tps],
            "models": moments_ledger,
        },
        "boundary_discontinuities": boundary_audit,
        "nuclear_enhancement": {
            "eps_c": nuc_coeffs.eps_c,
            "eps_1": nuc_coeffs.eps_1,
            "eps_2": nuc_coeffs.eps_2,
            "sigma_r_pp_mb": nuc_coeffs.sigma_r_pp_mb,
            "eps_10gev_sihver": float(
                nuclear_enhancement_factor(10.0, nuc_coeffs, pp_inelastic_cross_section)
            ),
            "eps_1e6gev_sihver_with_G": float(
                nuclear_enhancement_factor(
                    1.0e6, nuc_coeffs, pp_inelastic_cross_section, include_growth=True
                )
            ),
            "eps_1e6gev_sihver_no_G": float(
                nuclear_enhancement_factor(
                    1.0e6, nuc_coeffs, pp_inelastic_cross_section, include_growth=False
                )
            ),
            "G_1e6gev": g_1e6,
            "direct_vs_split_max_rel_err": nuc_closure_max_rel,
            "low_energy_divergence_ledger": {
                f"{t:g}": float(v) for t, v in zip(tp_nuc_low, eps_low_raw)
            },
        },
        "fig15_sed_audit": {
            "benchmark_egamma_gev": [float(v) for v in fig15_bench_eg],
            "benchmark_e2phi_64": [float(v) for v in (fig15_bench_eg**2) * phi_64],
            "grid_conv_32_vs_64_max_rel": conv_32_64,
            "grid_conv_64_vs_128_max_rel": conv_64_128,
            "delta_conv_64_vs_128_max_rel": delta_conv_64_128,
            "p_vs_t_quadrature_max_rel": p_vs_t_max_rel,
            "jacobian_omission_peak_rel_diff": float(phi_pk_nojac / phi_pk_full - 1.0),
            "delta_over_full_at_peak": float(phi_pk_delta / phi_pk_full),
            "enhanced_over_full_at_peak_clamped1gev": float(phi_pk_nuc / phi_pk_full),
            "threshold_fit": fig15_thresh_fit,
            "cutoff_fit": cutoff_sweep["geant4"]["2"]["1"],
        },
        "threshold_scaling": threshold_scaling_by_model["geant4"],
        "threshold_scaling_by_model": threshold_scaling_by_model,
        "decadal_slopes": decadal_slopes,
        "table_viii_cutoff_sweep": cutoff_sweep,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    print(f"Completed scale={scale} in {elapsed:.2f}s (RSS {rss:.1f} MiB)")
    print(f"  T_th={t_th:.8f} GeV, sigma_1pi=sigma_inel crossing={tp_crossing:.6f} GeV")
    print(
        f"  Nuclear enhancement (Sihver): eps_c={nuc_coeffs.eps_c:.4f}, "
        f"eps_1={nuc_coeffs.eps_1:.4f}, eps_2={nuc_coeffs.eps_2:.4f}, "
        f"eps(10 GeV)={summary['nuclear_enhancement']['eps_10gev_sihver']:.4f}"
    )
    delta_pk = summary["fig15_sed_audit"]["delta_over_full_at_peak"]
    print(
        f"  Fig. 15 SED: conv(64->128)={conv_64_128:.2e}, delta_conv={delta_conv_64_128:.2e}, "
        f"p-vs-T={p_vs_t_max_rel:.2e}, delta/full@peak={delta_pk:.5f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Kafexhiu et al. (2014) PRD 90, 123014")
    parser.add_argument("--scale", choices=("test", "default", "paper"), default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out, scale=args.scale)
    run_reproduction(args.scale, out_dir)


if __name__ == "__main__":
    main()
