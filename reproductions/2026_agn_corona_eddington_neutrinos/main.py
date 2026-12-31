"""Reproduction of Wei, Al-Fadhel & Murase (2026), arXiv:2612.49088v1.

Constructs the joint AGN population density tilde_rho_AGN(log10 L_X, log10 lambda_Edd; z)
from published primary upstream inputs (Wright+2018 Table A3 SMF, Zou+2024 Zenodo
CC-BY-4.0 sARDF maps, Zou+2025 Box-Cox extension, Duras+2020/Hopkins+2007 hybrid k_X,
RV15 + Delta M(L_X) mass relation, Ueda+2014 LDDE XLF, and 8-EDF curvature-penalized
cubic B-spline smoothing), couples it to an independent Chang-Cooper magnetized
turbulent AGN corona solver for Models A', C', and D', and evaluates cosmological
diffuse thermal CXB + all-flavor ENB spectra and energy-dependent effective AGN
contributors.

Scope boundary: Primary nonthermal electron/positron injection and full AMES
electromagnetic pair cascades (1-100 MeV EGB) are explicitly out of scope.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import RegularGridInterpolator

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from astrolab._io import add_output_argument, output_directory  # noqa: E402
from astrolab.agn_population import (  # noqa: E402
    L_EDD_PER_MSUN_ERG_S,
    bolometric_correction_hybrid,
    construct_joint_agn_population,
    effective_eddington_ratio_fit_wei26,
    effective_eddington_ratio_mayers18,
    effective_eddington_ratio_mode,
    effective_eddington_ratio_shen20,
    marginalize_erdf_xlf,
    smooth_1d_penalized_bspline,
)
from astrolab.cosmological_backgrounds import (  # noqa: E402
    effective_population_contributors,
    integrate_diffuse_background,
)
from astrolab.turbulent_corona import (  # noqa: E402
    build_turbulent_corona_state,
    compute_turbulent_corona_spectrum,
    coronal_radius_powerlaw,
    coronal_radius_step,
    thermal_xray_sed_grid,
)

REPRO_DIR = Path(__file__).resolve().parent
ZOU24_REFERENCE = REPRO_DIR / "reference" / "zou2024_params.npz"

# Table 1 representative models of Wei et al. (2026)
REPRESENTATIVE_MODELS: dict[str, dict[str, Any]] = {
    "A_prime": {
        "label": "Model A'",
        "radius_mode": "powerlaw",
        "q": 5.0 / 3.0,
        "eta_tur": 18.0,
        "f_inj_1tev": 4.0e-5,
        "alpha": 0.1,
        "beta": 1.0,
    },
    "C_prime": {
        "label": "Model C'",
        "radius_mode": "step",
        "q": 2.0,
        "eta_tur": 2.0,
        "f_inj_1tev": 6.5e-5,
        "alpha": 0.1,
        "beta": 0.3,
    },
    "D_prime": {
        "label": "Model D'",
        "radius_mode": "step",
        "q": 1.9,
        "eta_tur": 3.6,
        "f_inj_1tev": 3.3e-5,
        "alpha": 0.1,
        "beta": 0.5,
    },
}

SCALES: dict[str, dict[str, int]] = {
    "test": {
        "n_x_pop": 37,
        "n_u_pop": 65,
        "n_z_pop": 15,
        "n_m_tab": 25,
        "n_x_cor": 9,
        "n_u_cor": 13,
        "n_p_grid": 73,
        "n_gamma_grid": 96,
        "n_pg_quad": 40,
        "n_e_nu": 32,
        "n_e_cxb": 24,
    },
    "default": {
        "n_x_pop": 91,
        "n_u_pop": 151,
        "n_z_pop": 31,
        "n_m_tab": 41,
        "n_x_cor": 17,
        "n_u_cor": 25,
        "n_p_grid": 109,
        "n_gamma_grid": 120,
        "n_pg_quad": 56,
        "n_e_nu": 64,
        "n_e_cxb": 44,
    },
    "paper": {
        "n_x_pop": 161,
        "n_u_pop": 241,
        "n_z_pop": 61,
        "n_m_tab": 51,
        "n_x_cor": 25,
        "n_u_cor": 37,
        "n_p_grid": 181,
        "n_gamma_grid": 160,
        "n_pg_quad": 80,
        "n_e_nu": 100,
        "n_e_cxb": 64,
    },
}


def _build_z_grid(n_z: int) -> np.ndarray:
    """Build redshift grid on [0, 4] guaranteeing exact anchor points {0, 0.05, 0.3, 2, 3.5, 4}."""
    base = np.linspace(0.0, 4.0, n_z)
    anchors = np.array([0.0, 0.05, 0.3, 2.0, 3.5, 4.0], dtype=np.float64)
    merged = np.unique(np.round(np.concatenate([base, anchors]), 8))
    return merged


def _build_x_grid(n_x: int) -> np.ndarray:
    """Build log10(L_X) grid on [41.0, 46.5] including exact 42..46 and 1e45 branch point."""
    base = np.linspace(41.0, 46.5, n_x)
    anchors = np.array([41.0, 42.0, 43.0, np.log10(4.0e43), 44.0, 45.0, 46.0, 46.5])
    return np.unique(np.round(np.concatenate([base, anchors]), 8))


def _radius_for_model(lam_edd: float, mode: str) -> float:
    if mode == "powerlaw":
        return float(coronal_radius_powerlaw(lam_edd))
    if mode == "step":
        return float(coronal_radius_step(lam_edd))
    raise ValueError(f"Unknown radius mode: {mode}")


def _precompute_model_seds(
    model_cfg: dict[str, Any],
    x_cor: np.ndarray,
    u_cor: np.ndarray,
    x_pop: np.ndarray,
    u_pop: np.ndarray,
    *,
    n_p_grid: int,
    n_gamma_grid: int,
    n_pg_quad: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Precompute coronal neutrino SEDs and interpolate to (x_pop, u_pop), plus L_X < L_B mask."""
    lx_cor = np.power(10.0, x_cor)
    kx_cor = bolometric_correction_hybrid(lx_cor)
    lam_cor = np.power(10.0, u_cor)

    nu_table = np.zeros((x_cor.size, u_cor.size, n_p_grid), dtype=np.float64)
    eps_nu_grid = None
    n_lb_ok = 0
    n_total = x_cor.size * u_cor.size
    max_p_hat = 0.0

    for ix, lx in enumerate(lx_cor):
        kx = float(kx_cor[ix])
        for iu, lam in enumerate(lam_cor):
            r_cal = _radius_for_model(float(lam), model_cfg["radius_mode"])
            spec = compute_turbulent_corona_spectrum(
                float(lx),
                float(lam),
                k_x=kx,
                r_cal=r_cal,
                q=float(model_cfg["q"]),
                eta_tur=float(model_cfg["eta_tur"]),
                f_inj_1tev=float(model_cfg["f_inj_1tev"]),
                alpha=float(model_cfg["alpha"]),
                beta=float(model_cfg["beta"]),
                n_p_grid=n_p_grid,
                n_gamma_grid=n_gamma_grid,
                n_pg_quad=n_pg_quad,
            )
            if eps_nu_grid is None:
                eps_nu_grid = spec.eps_nu_gev
            nu_table[ix, iu] = spec.nu_sed_erg_s
            if spec.state.l_x_erg_s < spec.state.l_b_erg_s:
                n_lb_ok += 1
            max_p_hat = max(max_p_hat, spec.p_cr_over_p_th)

    assert eps_nu_grid is not None

    xx, uu = np.meshgrid(
        np.clip(x_pop, x_cor[0], x_cor[-1]),
        np.clip(u_pop, u_cor[0], u_cor[-1]),
        indexing="ij",
    )
    pts = np.column_stack([xx.ravel(), uu.ravel()])

    log_nu_interp = RegularGridInterpolator(
        (x_cor, u_cor), np.log(np.maximum(nu_table, 1.0e-300)), bounds_error=False, fill_value=None
    )
    nu_pop = np.exp(log_nu_interp(pts)).reshape(x_pop.size, u_pop.size, n_p_grid)
    nu_pop = np.where(nu_pop > 1.0e-250, nu_pop, 0.0)

    # Exact L_X < L_B validity mask directly on the full (x_pop, u_pop) grid
    lx_pop = np.power(10.0, x_pop)
    kx_pop = bolometric_correction_hybrid(lx_pop)
    lam_pop = np.power(10.0, u_pop)
    lb_ok_mask = np.zeros((x_pop.size, u_pop.size), dtype=bool)
    for ix, (lx, kx) in enumerate(zip(lx_pop, kx_pop)):
        for iu, lam in enumerate(lam_pop):
            r_cal = _radius_for_model(float(lam), model_cfg["radius_mode"])
            st = build_turbulent_corona_state(
                float(lx),
                float(lam),
                k_x=float(kx),
                r_cal=r_cal,
                alpha=float(model_cfg["alpha"]),
                beta=float(model_cfg["beta"]),
            )
            lb_ok_mask[ix, iu] = st.l_x_erg_s < st.l_b_erg_s

    diag = {
        "fraction_lx_lt_lb_table": float(n_lb_ok / max(n_total, 1)),
        "max_p_cr_over_p_th": float(max_p_hat),
    }
    return eps_nu_grid, nu_pop, lb_ok_mask, diag


def _smooth_positive_curve(x_log: np.ndarray, y: np.ndarray, log_y: bool = True) -> np.ndarray:
    """Apply light 6-EDF spline smoothing for Fig. 8 display while preserving raw modes."""
    valid = np.isfinite(y) & ((y > 0.0) if log_y else True)
    out = y.copy()
    if int(np.sum(valid)) >= 6:
        vals = np.log10(y[valid]) if log_y else y[valid]
        sm = smooth_1d_penalized_bspline(x_log[valid], vals, target_edf=6.0)
        out[valid] = np.power(10.0, sm) if log_y else sm
    return out


def run(scale: str = "default", out_dir: Path | None = None) -> dict[str, Any]:
    """Execute the full population + turbulent corona + diffuse background pipeline."""
    t0 = time.perf_counter()
    cfg = SCALES[scale]
    out = out_dir if out_dir is not None else (REPRO_DIR / "outputs")
    out.mkdir(parents=True, exist_ok=True)

    zou_data = np.load(ZOU24_REFERENCE)
    zou24_maps = {k: zou_data[k] for k in zou_data.files}

    # 1. Construct 3D joint AGN population density (smoothed & unsmoothed)
    x_pop = _build_x_grid(cfg["n_x_pop"])
    u_pop = np.linspace(-4.0, 2.0, cfg["n_u_pop"])
    z_pop = _build_z_grid(cfg["n_z_pop"])

    pop = construct_joint_agn_population(
        x_pop,
        u_pop,
        z_pop,
        zou24_maps,
        smooth=True,
        target_edf=8.0,
        n_m_tab=cfg["n_m_tab"],
    )
    erdf, xlf_rec = marginalize_erdf_xlf(pop)
    lam_eff_2d = effective_eddington_ratio_mode(pop)

    # Local (z=0) and 0 <= z <= 4 envelope on [1e42, 1e46]
    lx_pop = np.power(10.0, x_pop)
    lam_eff_z0 = lam_eff_2d[0]
    lam_eff_z_min = np.min(lam_eff_2d, axis=0)
    lam_eff_z_max = np.max(lam_eff_2d, axis=0)
    lam_fit_wei26 = effective_eddington_ratio_fit_wei26(lx_pop)
    lam_fit_mayers = effective_eddington_ratio_mayers18(lx_pop)
    lam_fit_shen = effective_eddington_ratio_shen20(lx_pop)

    # Anchor indices for z = 0.3, 2.0, 3.5
    z_anchors = [0.3, 2.0, 3.5]
    iz_anchors = [int(np.argmin(np.abs(z_pop - za))) for za in z_anchors]

    np.savez_compressed(
        out / "population_results.npz",
        log_lx_grid=x_pop,
        log_lambda_grid=u_pop,
        z_grid=z_pop,
        rho_joint=pop.rho_joint.astype(np.float32),
        xlf_input=pop.xlf_input,
        xlf_reconstructed=xlf_rec,
        erdf=erdf,
        lam_eff_2d=lam_eff_2d,
        lam_eff_z0=lam_eff_z0,
        lam_eff_z_min=lam_eff_z_min,
        lam_eff_z_max=lam_eff_z_max,
        lam_fit_wei26=lam_fit_wei26,
        lam_fit_mayers=lam_fit_mayers,
        lam_fit_shen=lam_fit_shen,
        iz_anchors=np.array(iz_anchors, dtype=np.int64),
    )

    # 2. Precompute turbulent-corona spectra and integrate diffuse ENB + thermal CXB
    x_cor = np.linspace(42.0, 46.0, cfg["n_x_cor"])
    # Include both 0.1 (optical/UV transition) and 0.4 (step radius transition) brackets
    u_cor = np.unique(
        np.concatenate(
            [
                np.linspace(np.log10(3.0e-3), np.log10(30.0), cfg["n_u_cor"]),
                np.array([np.log10(0.095), np.log10(0.105), np.log10(0.39), np.log10(0.41)]),
            ]
        )
    )
    e_nu_obs = np.geomspace(1.0e2, 3.0e7, cfg["n_e_nu"])
    e_cxb_obs = np.geomspace(1.0e-6, 1.0e-2, cfg["n_e_cxb"])  # 1 keV to 10 MeV
    log_e_nu = np.log10(e_nu_obs)

    fid_lx_lim = (42.0, 46.0)
    fid_lam_lim = (float(np.log10(3.0e-3)), float(np.log10(10.0)))
    hi_lam_lim = (float(np.log10(3.0e-3)), float(np.log10(30.0)))
    lo_cut_lim = (float(np.log10(1.0e-2)), float(np.log10(10.0)))

    diffuse_arrays: dict[str, np.ndarray] = {
        "e_nu_obs_gev": e_nu_obs,
        "e_cxb_obs_gev": e_cxb_obs,
        "log_lx_grid": x_pop,
        "log_lambda_grid": u_pop,
        "z_grid": z_pop,
    }
    model_summaries: dict[str, Any] = {}

    # Exact unclipped thermal CXB evaluated over FULL (x_pop, u_pop) support
    eps_cxb_src = np.geomspace(1.0e-7, 1.0e-1, cfg["n_gamma_grid"])
    cxb_pop_full = thermal_xray_sed_grid(x_pop, u_pop, eps_cxb_src)
    res_cxb_full = integrate_diffuse_background(
        e_cxb_obs,
        z_pop,
        x_pop,
        u_pop,
        pop.rho_joint,
        eps_cxb_src,
        cxb_pop_full,
        f_ct=1.5,
        log_lx_limits=fid_lx_lim,
        log_lambda_limits=None,
    )
    diffuse_arrays["thermal_cxb_e2phi"] = res_cxb_full.e2_phi_gev_cm2_s_sr

    # NGC 1068 benchmark parameters (Wei+2026 Sec. 2.3 & 3.1)
    lx_1068 = 4.0e43
    kx_1068 = float(bolometric_correction_hybrid(lx_1068))
    lam_1068 = (kx_1068 * lx_1068) / (L_EDD_PER_MSUN_ERG_S * 1.0e7)

    for key, mcfg in REPRESENTATIVE_MODELS.items():
        eps_nu_g, nu_pop, lb_ok_mask, diag = _precompute_model_seds(
            mcfg,
            x_cor,
            u_cor,
            x_pop,
            u_pop,
            n_p_grid=cfg["n_p_grid"],
            n_gamma_grid=cfg["n_gamma_grid"],
            n_pg_quad=cfg["n_pg_quad"],
        )

        # Fiducial ENB: 3e-3 <= lambda_Edd <= 10, 42 <= log10 L_X <= 46, f_CT = 1.5
        res_nu = integrate_diffuse_background(
            e_nu_obs,
            z_pop,
            x_pop,
            u_pop,
            pop.rho_joint,
            eps_nu_g,
            nu_pop,
            f_ct=1.5,
            log_lx_limits=fid_lx_lim,
            log_lambda_limits=fid_lam_lim,
        )
        # Strictly L_X < L_B filtered ENB audit (quantifies flux contribution of L_X >= L_B cells)
        nu_pop_lb_only = np.where(lb_ok_mask[:, :, None], nu_pop, 0.0)
        res_nu_lb_only = integrate_diffuse_background(
            e_nu_obs,
            z_pop,
            x_pop,
            u_pop,
            pop.rho_joint,
            eps_nu_g,
            nu_pop_lb_only,
            f_ct=1.5,
            log_lx_limits=fid_lx_lim,
            log_lambda_limits=fid_lam_lim,
        )
        # Boundary sensitivity scans (Wei+2026 Sec. 4.1)
        res_nu_hi = integrate_diffuse_background(
            e_nu_obs,
            z_pop,
            x_pop,
            u_pop,
            pop.rho_joint,
            eps_nu_g,
            nu_pop,
            f_ct=1.5,
            log_lx_limits=fid_lx_lim,
            log_lambda_limits=hi_lam_lim,
        )
        res_nu_locut = integrate_diffuse_background(
            e_nu_obs,
            z_pop,
            x_pop,
            u_pop,
            pop.rho_joint,
            eps_nu_g,
            nu_pop,
            f_ct=1.5,
            log_lx_limits=fid_lx_lim,
            log_lambda_limits=lo_cut_lim,
        )

        eff_raw = effective_population_contributors(res_nu, z_grid=z_pop, subgrid=True)
        eff_smooth = {
            "lambda_eff": _smooth_positive_curve(log_e_nu, eff_raw["lambda_eff"], log_y=True),
            "lx_eff": _smooth_positive_curve(log_e_nu, eff_raw["lx_eff"], log_y=True),
            "z_eff": _smooth_positive_curve(log_e_nu, eff_raw["z_eff"], log_y=False),
        }

        diffuse_arrays[f"{key}_e2phi_nu"] = res_nu.e2_phi_gev_cm2_s_sr
        diffuse_arrays[f"{key}_e2phi_nu_lb_only"] = res_nu_lb_only.e2_phi_gev_cm2_s_sr
        diffuse_arrays[f"{key}_e2phi_nu_hi30"] = res_nu_hi.e2_phi_gev_cm2_s_sr
        diffuse_arrays[f"{key}_e2phi_nu_lo1e2"] = res_nu_locut.e2_phi_gev_cm2_s_sr
        diffuse_arrays[f"{key}_e2phi_cxb"] = res_cxb_full.e2_phi_gev_cm2_s_sr
        diffuse_arrays[f"{key}_log_lambda_active"] = res_nu.log_lambda_active
        diffuse_arrays[f"{key}_log_lx_active"] = res_nu.log_lx_active
        diffuse_arrays[f"{key}_d_e2phi_dlog_lambda_active"] = res_nu.d_e2phi_dlog_lambda_active
        diffuse_arrays[f"{key}_d_e2phi_dlog_lx_active"] = res_nu.d_e2phi_dlog_lx_active
        diffuse_arrays[f"{key}_d_e2phi_dlog_lambda"] = res_nu.d_e2phi_dlog_lambda
        diffuse_arrays[f"{key}_d_e2phi_dlog_lx"] = res_nu.d_e2phi_dlog_lx
        diffuse_arrays[f"{key}_d_e2phi_dlog_z"] = res_nu.d_e2phi_dlog_z
        diffuse_arrays[f"{key}_d_e2phi_dz"] = res_nu.d_e2phi_dz
        for prop in ("lambda_eff", "lx_eff", "z_eff"):
            diffuse_arrays[f"{key}_{prop}_raw"] = eff_raw[prop]
            diffuse_arrays[f"{key}_{prop}_smooth"] = eff_smooth[prop]

        # Single-source NGC 1068 evaluation
        r_1068 = _radius_for_model(lam_1068, mcfg["radius_mode"])
        spec_1068 = compute_turbulent_corona_spectrum(
            lx_1068,
            lam_1068,
            k_x=kx_1068,
            r_cal=r_1068,
            q=float(mcfg["q"]),
            eta_tur=float(mcfg["eta_tur"]),
            f_inj_1tev=float(mcfg["f_inj_1tev"]),
            alpha=float(mcfg["alpha"]),
            beta=float(mcfg["beta"]),
            n_p_grid=cfg["n_p_grid"],
            n_gamma_grid=cfg["n_gamma_grid"],
            n_pg_quad=cfg["n_pg_quad"],
        )

        # Interpolate summary anchors at 10 TeV, 100 TeV, 1 PeV
        def _at_e(arr: np.ndarray, e_gev: float, log_interp: bool = True) -> float:
            if log_interp:
                return float(
                    np.exp(
                        np.interp(
                            np.log(e_gev), np.log(e_nu_obs), np.log(np.maximum(arr, 1.0e-300))
                        )
                    )
                )
            return float(np.interp(np.log(e_gev), np.log(e_nu_obs), arr))

        f10 = _at_e(res_nu.e2_phi_gev_cm2_s_sr, 1.0e4)
        f100 = _at_e(res_nu.e2_phi_gev_cm2_s_sr, 1.0e5)
        f1p = _at_e(res_nu.e2_phi_gev_cm2_s_sr, 1.0e6)
        lb10 = _at_e(res_nu_lb_only.e2_phi_gev_cm2_s_sr, 1.0e4)
        lb100 = _at_e(res_nu_lb_only.e2_phi_gev_cm2_s_sr, 1.0e5)
        lb1p = _at_e(res_nu_lb_only.e2_phi_gev_cm2_s_sr, 1.0e6)

        # Active ENB support cell violation count
        in_x = (x_pop >= fid_lx_lim[0] - 1e-12) & (x_pop <= fid_lx_lim[1] + 1e-12)
        in_u = (u_pop >= fid_lam_lim[0] - 1e-12) & (u_pop <= fid_lam_lim[1] + 1e-12)
        has_pop = np.any(pop.rho_joint > 0.0, axis=0)
        enb_active = np.outer(in_x, in_u) & has_pop
        n_enb_cells = int(np.sum(enb_active))
        n_lb_viol = int(np.sum(enb_active & (~lb_ok_mask)))

        diag["n_enb_supported_cells"] = n_enb_cells
        diag["n_enb_lx_ge_lb_cells"] = n_lb_viol
        diag["flux_frac_from_lx_ge_lb_10TeV"] = float(max(0.0, 1.0 - lb10 / max(f10, 1e-300)))
        diag["flux_frac_from_lx_ge_lb_100TeV"] = float(max(0.0, 1.0 - lb100 / max(f100, 1e-300)))
        diag["flux_frac_from_lx_ge_lb_1PeV"] = float(max(0.0, 1.0 - lb1p / max(f1p, 1e-300)))

        model_summaries[key] = {
            "label": mcfg["label"],
            "e2phi_nu_10TeV": f10,
            "e2phi_nu_100TeV": f100,
            "e2phi_nu_1PeV": f1p,
            "e2phi_nu_lb_only_10TeV": lb10,
            "e2phi_nu_lb_only_100TeV": lb100,
            "e2phi_nu_lb_only_1PeV": lb1p,
            "eff_10TeV": {
                "lambda_eff": _at_e(eff_raw["lambda_eff"], 1.0e4),
                "lx_eff": _at_e(eff_raw["lx_eff"], 1.0e4),
                "z_eff": _at_e(eff_raw["z_eff"], 1.0e4, log_interp=False),
            },
            "eff_100TeV": {
                "lambda_eff": _at_e(eff_raw["lambda_eff"], 1.0e5),
                "lx_eff": _at_e(eff_raw["lx_eff"], 1.0e5),
                "z_eff": _at_e(eff_raw["z_eff"], 1.0e5, log_interp=False),
            },
            "eff_1PeV": {
                "lambda_eff": _at_e(eff_raw["lambda_eff"], 1.0e6),
                "lx_eff": _at_e(eff_raw["lx_eff"], 1.0e6),
                "z_eff": _at_e(eff_raw["z_eff"], 1.0e6, log_interp=False),
            },
            "ngc1068": {
                "r_cal": r_1068,
                "b_gauss": spec_1068.state.b_gauss,
                "tau_t": spec_1068.state.tau_t,
                "p_cr_over_p_th": spec_1068.p_cr_over_p_th,
                "xi_cr_x": spec_1068.xi_cr_x,
                "eps_nu_peak_gev": spec_1068.eps_nu_peak_gev,
                "l_nu_1_100_tev_erg_s": spec_1068.l_nu_1_100_tev_erg_s,
            },
            "diagnostics": diag,
        }

    np.savez_compressed(out / "diffuse_results.npz", **diffuse_arrays)

    elapsed_s = time.perf_counter() - t0
    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mib = rss_raw / (1024.0 * 1024.0) if sys.platform == "darwin" else rss_raw / 1024.0

    # Controlled PeV sensitivity ablation on a dominant low-lambda PeV source (C', 2e42, 0.01)
    lx_abl, lam_abl = 2.0e42, 0.01
    kx_abl = float(bolometric_correction_hybrid(lx_abl))
    base_abl = compute_turbulent_corona_spectrum(
        lx_abl,
        lam_abl,
        k_x=kx_abl,
        r_cal=30.0,
        q=2.0,
        eta_tur=2.0,
        f_inj_1tev=6.5e-5,
        beta=0.3,
        n_p_grid=109,
    )
    fine_abl = compute_turbulent_corona_spectrum(
        lx_abl,
        lam_abl,
        k_x=kx_abl,
        r_cal=30.0,
        q=2.0,
        eta_tur=2.0,
        f_inj_1tev=6.5e-5,
        beta=0.3,
        n_p_grid=217,
    )
    lowuv_abl = compute_turbulent_corona_spectrum(
        lx_abl,
        lam_abl,
        k_x=kx_abl,
        r_cal=30.0,
        q=2.0,
        eta_tur=2.0,
        f_inj_1tev=6.5e-5,
        beta=0.3,
        n_p_grid=109,
        f_disk_gt_2ev=0.15,
    )
    # Broad log-normal secondary kernel (sigma_ln = 0.5) conserving integrated neutrino luminosity
    y_nu = np.log(base_abl.eps_nu_gev)
    dy_nu = float(y_nu[1] - y_nu[0])
    sig_k = 0.5
    kernel = np.exp(-0.5 * ((y_nu[:, None] - y_nu[None, :]) / sig_k) ** 2)
    kernel /= np.sum(kernel, axis=0, keepdims=True) * dy_nu
    broad_sed = (kernel @ base_abl.nu_sed_erg_s) * dy_nu

    def _s_at(eps_g: np.ndarray, sed: np.ndarray, e_gev: float) -> float:
        return float(
            np.exp(np.interp(np.log(e_gev), np.log(eps_g), np.log(np.maximum(sed, 1e-300))))
        )

    pev_ablation = {
        "source": {"model": "C_prime", "lx_erg_s": lx_abl, "lambda_edd": lam_abl, "r_cal": 30.0},
        "s_100TeV_base_np109": _s_at(base_abl.eps_nu_gev, base_abl.nu_sed_erg_s, 1.0e5),
        "s_1PeV_base_np109": _s_at(base_abl.eps_nu_gev, base_abl.nu_sed_erg_s, 1.0e6),
        "s_1PeV_fine_np217": _s_at(fine_abl.eps_nu_gev, fine_abl.nu_sed_erg_s, 1.0e6),
        "s_1PeV_low_uv_f0p15": _s_at(lowuv_abl.eps_nu_gev, lowuv_abl.nu_sed_erg_s, 1.0e6),
        "s_1PeV_broad_kernel_sig0p5": _s_at(base_abl.eps_nu_gev, broad_sed, 1.0e6),
    }

    summary: dict[str, Any] = {
        "scale": scale,
        "grid_shapes": {
            "population_z_x_u": [int(z_pop.size), int(x_pop.size), int(u_pop.size)],
            "corona_x_u": [int(x_cor.size), int(u_cor.size)],
            "n_p_grid": int(cfg["n_p_grid"]),
        },
        "runtime_seconds": round(elapsed_s, 3),
        "peak_rss_mib": round(peak_rss_mib, 2),
        "ngc1068_hybrid": {
            "lx_erg_s": lx_1068,
            "k_x": kx_1068,
            "l_bol_erg_s": kx_1068 * lx_1068,
            "lambda_edd": lam_1068,
        },
        "models": model_summaries,
        "pev_ablation": pev_ablation,
        "scope_boundary": (
            "Independent L4 population + cosmological background + Chang-Cooper turbulent "
            "proton-neutrino & thermal CXB solver; AMES primary nonthermal electron injection "
            "and electromagnetic pair cascades (1-100 MeV EGB) are explicitly out of scope."
        ),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce Wei, Al-Fadhel & Murase (2026) AGN corona population & neutrinos."
    )
    parser.add_argument("--scale", choices=tuple(SCALES), default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    summary = run(scale=args.scale, out_dir=out)

    # Render figures cleanly via local figures.py
    import importlib.util

    fig_spec = importlib.util.spec_from_file_location("wei26_figures", REPRO_DIR / "figures.py")
    assert fig_spec is not None and fig_spec.loader is not None
    fig_mod = importlib.util.module_from_spec(fig_spec)
    fig_spec.loader.exec_module(fig_mod)
    fig_mod.render_all(out)

    print(
        f"[{args.scale}] Completed in {summary['runtime_seconds']:.2f}s "
        f"(peak RSS {summary['peak_rss_mib']:.1f} MiB) -> {out}"
    )


if __name__ == "__main__":
    main()
