"""Reproduction of Sanchez Zaballa et al. (2026), arXiv:2612.39446v1.

Neutrinos from magnetized Seyfert coronae: Probing magnetic reconnection with IceCube.

Inputs (cold-run declared scientific input ONLY)
------------------------------------------------
- `reference/bass_sample.json`: 84 BASS DR2 Seyfert galaxies (82 northern-sky sample +
  NGC 1068 reference + dual-AGN companion MCG+04-48-002), parsed from Table A.1.
  Never reads `reference/paper_benchmarks.json` or `outputs/`.

Outputs written to `--out` (default: `outputs/` for `--scale default`)
----------------------------------------------------------------------
- `catalog_calorimetry.npz`: 84-source $d_L$, $F_{\\nu_\\mu}^{\\max}$, $\\lambda_{X,\\mathrm{Edd}}$,
  $\\log_{10}\\sigma_{p,\\min}$, and calorimetric masks across $\\sigma_p \\in [10^3, 10^6]$.
- `coronal_spectra.npz`: Self-consistent reconnection $p\\gamma$ + $\\pi^\\pm/\\mu^\\pm$-cooled
  neutrino spectra and expected 10-yr IceCube event counts $\\mu_{i,\\sigma}$ for all 84
  sources and NGC 1068 parameter variations (bright corona, steep $s_p=3.3, 4.0$).
- `population_inference.npz`: Forward recovery rates, Jeffreys Beta samples, exact
  Poisson-binomial PMFs/CDFs, $\\mathrm{CL_s}$ exclusions, threshold sensitivity, and
  marginalized Bernoulli mixture profile log-likelihoods & upper limits on $f_\\sigma$.
- `kde_hdr_samples.npz`: Unbinned recovery clouds $(\\hat{n}_s, \\hat{\\gamma}, \\mathrm{TS})$
  and TS-weighted boundary-reflected 2D KDE surfaces for NGC 1068 (fiducial + variations)
  and NGC 4151.
- `summary.json`: Scalar metrics, audit flags, and runtime metadata.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from astropy.cosmology import FlatLambdaCDM

from astrolab._io import add_output_argument, output_directory
from astrolab.coronal_reconnection import (
    M_P_ERG,
    band_luminosity_ratio,
    broken_powerlaw_injection,
    critical_eddington_ratio,
    eddington_luminosity,
    gravitational_radius_cm,
    karavola_optical_depth,
    log10_minimum_calorimetric_sigma,
    maximum_muon_neutrino_flux,
    powerlaw_photon_density,
    reconnection_magnetic_field,
)
from astrolab.detector_response import (
    ICECUBE_10YR_LIVETIME_S,
    build_likelihood_templates,
    expected_event_counts,
    folded_energy_counts,
    simulate_binned_likelihood_recovery,
    simulate_point_source_recovery,
)
from astrolab.leptonic_radiation import C_CGS, KEV_TO_ERG
from astrolab.photomeson import (
    TEV_TO_ERG,
    bethe_heitler_loss_rate,
    coronal_all_flavor_neutrino_rate,
    particle_synchrotron_timescale,
    photomeson_efficiency,
    photomeson_loss_rate,
    source_rate_to_earth_flux,
)
from astrolab.recovery_statistics import (
    analytic_mixture_log_likelihood,
    cls_exclusion,
    fit_mixture_mle_and_profile,
    jeffreys_beta_posterior_mean,
    marginalized_mixture_log_likelihood_chunked,
    poisson_binomial_distribution,
    reflected_kde_2d,
    unconditional_recovery_probability,
)

SCALES: dict[str, dict[str, int]] = {
    "test": {
        "n_e_nu": 90,
        "n_eps_x": 80,
        "m_low": 40,
        "m_high": 25,
        "m_bkg": 40,
        "n_mc_mix": 1_500,
        "mix_grid": 15,
        "n_kde_trials": 50,
        "kde_grid": 60,
    },
    "default": {
        "n_e_nu": 160,
        "n_eps_x": 140,
        "m_low": 250,
        "m_high": 100,
        "m_bkg": 250,
        "n_mc_mix": 20_000,
        "mix_grid": 21,
        "n_kde_trials": 200,
        "kde_grid": 90,
    },
    "paper": {
        "n_e_nu": 320,
        "n_eps_x": 200,
        "m_low": 1000,
        "m_high": 100,
        "m_bkg": 1000,
        "n_mc_mix": 100_000,
        "mix_grid": 41,
        "n_kde_trials": 500,
        "kde_grid": 120,
    },
}

SIGMA_P_GRID = np.array([1e3, 1e4, 1e5, 1e6], dtype=float)
FIDUCIAL_R_TILDE = 3.0
FIDUCIAL_ETA_X = 0.5
FIDUCIAL_BETA_REC = 0.1
FIDUCIAL_ETA_RATIO = 0.2  # eta_p / eta_X (Karavola+2026 & arXiv:2612.39446)
FIDUCIAL_S_P = 3.0
GAMMA_P_MAX = 1.0e8
FLUX_THRESHOLD_CGS = 1.2e-12
TS_THRESHOLDS = {"p01": 6.635, "p05": 3.841, "p10": 2.706}
KDE_BOUNDS = ((0.0, 100.0), (1.0, 4.0))


def compute_source_neutrino_spectrum(
    e_obs_tev: np.ndarray,
    m_bh_msun: float,
    l_2_10: float,
    z: float,
    d_l_cm: float,
    sigma_p: float,
    *,
    eps_x_erg: np.ndarray,
    s_p: float = FIDUCIAL_S_P,
    eta_ratio: float = FIDUCIAL_ETA_RATIO,
    r_tilde: float = FIDUCIAL_R_TILDE,
    s_x: float = 2.0,
    meson_cooling: bool = True,
    eff_mode: str = "competing",
) -> tuple[np.ndarray, float, float, float]:
    """Compute Earth-frame muon-neutrino flux Phi(E_obs) [TeV^-1 cm^-2 s^-1].

    Returns (phi_numu_tev, b_gauss, l_nu_bol_erg_s, l_p_erg_s).
    """
    c_x = band_luminosity_ratio((0.1, 100.0), (2.0, 10.0), photon_index=s_x)
    l_x = l_2_10 * c_x
    l_p = eta_ratio * l_x
    r_cm = float(r_tilde * gravitational_radius_cm(m_bh_msun))
    b_gauss = float(
        reconnection_magnetic_field(l_x, r_cm, eta_x=FIDUCIAL_ETA_X, beta_rec=FIDUCIAL_BETA_REC)
    )

    e_src_erg = e_obs_tev * (1.0 + z) * TEV_TO_ERG
    e_p_erg = 20.0 * e_src_erg
    e_br_erg = sigma_p * M_P_ERG
    e_max_erg = GAMMA_P_MAX * M_P_ERG

    q_p = broken_powerlaw_injection(
        e_p_erg, l_p=l_p, e_break_erg=e_br_erg, s_p=s_p, e_max_erg=e_max_erg
    )
    n_x = powerlaw_photon_density(eps_x_erg, l_x, r_cm, photon_index=s_x, density_factor=1.0)
    r_pg = photomeson_loss_rate(e_p_erg, eps_x_erg, n_x, n_bar=120)
    t_esc = r_cm / C_CGS
    if eff_mode == "competing":
        r_bh = bethe_heitler_loss_rate(e_p_erg, eps_x_erg, n_x)
        r_syn_p = 1.0 / particle_synchrotron_timescale(e_p_erg, b_gauss, M_P_ERG)
        f_pg = photomeson_efficiency(
            r_pg, t_esc, rate_bh=r_bh, rate_syn_p=r_syn_p, mode="competing"
        )
    else:
        f_pg = photomeson_efficiency(r_pg, t_esc, mode="karavola_analytic")

    rate_src = coronal_all_flavor_neutrino_rate(
        e_src_erg, q_p, f_pg, b_gauss=b_gauss, meson_cooling=meson_cooling
    )
    # Dedicated source-frame bolometric grid down to 1 GeV (1e-3 TeV) for low-sigma_p accuracy
    e_bol_erg = (
        np.geomspace(1.0e-3, float(np.max(e_obs_tev)) * (1.0 + z), e_obs_tev.size) * TEV_TO_ERG
    )
    ep_bol = 20.0 * e_bol_erg
    q_bol = broken_powerlaw_injection(
        ep_bol, l_p=l_p, e_break_erg=e_br_erg, s_p=s_p, e_max_erg=e_max_erg
    )
    r_pg_bol = photomeson_loss_rate(ep_bol, eps_x_erg, n_x, n_bar=120)
    if eff_mode == "competing":
        r_bh_bol = bethe_heitler_loss_rate(ep_bol, eps_x_erg, n_x)
        r_syn_bol = 1.0 / particle_synchrotron_timescale(ep_bol, b_gauss, M_P_ERG)
        f_pg_bol = photomeson_efficiency(
            r_pg_bol, t_esc, rate_bh=r_bh_bol, rate_syn_p=r_syn_bol, mode="competing"
        )
    else:
        f_pg_bol = photomeson_efficiency(r_pg_bol, t_esc, mode="karavola_analytic")
    rate_bol = coronal_all_flavor_neutrino_rate(
        e_bol_erg, q_bol, f_pg_bol, b_gauss=b_gauss, meson_cooling=meson_cooling
    )
    l_nu_bol = float(np.trapezoid(e_bol_erg * rate_bol, e_bol_erg))
    phi_erg = source_rate_to_earth_flux(
        e_obs_tev * TEV_TO_ERG,
        e_src_erg,
        rate_src,
        d_l_cm=d_l_cm,
        redshift=z,
        flavor_fraction=1.0 / 3.0,
    )
    return phi_erg * TEV_TO_ERG, b_gauss, l_nu_bol, l_p


def run_reproduction(scale: str, out_dir: Path) -> dict[str, Any]:
    """Execute the full cold-run reproduction pipeline and save structured outputs."""
    t0 = time.perf_counter()
    cfg = SCALES[scale]
    rng = np.random.default_rng(20261231)

    repro_dir = Path(__file__).resolve().parent
    sample_data = json.loads((repro_dir / "reference" / "bass_sample.json").read_text())
    sources = sample_data["sources"]
    n_all = len(sources)

    cosmo = FlatLambdaCDM(H0=69.32, Om0=0.29)
    c_x = band_luminosity_ratio((0.1, 100.0), (2.0, 10.0), photon_index=2.0)

    # 1. Catalog, luminosity distance, F_numu_max & calorimetry audit across all 84 entries
    names = np.array([s["source"] for s in sources])
    ra_deg = np.array([s["ra_deg"] for s in sources], dtype=float)
    dec_deg = np.array([s["dec_deg"] for s in sources], dtype=float)
    z_arr = np.array([s["z"] for s in sources], dtype=float)
    log_m = np.array([s["log10_m_bh_msun"] for s in sources], dtype=float)
    log_l210 = np.array([s["log10_l_2_10_erg_s"] for s in sources], dtype=float)
    log_lam210 = np.array([s["log10_lambda_edd_2_10"] for s in sources], dtype=float)
    in_82 = np.array([s["in_82_sample"] for s in sources], dtype=bool)
    recovered_obs = np.array([s["recovered_in_unblinding"] for s in sources], dtype=bool)

    d_l_cm = np.asarray(cosmo.luminosity_distance(z_arr).to_value("cm"), dtype=float)
    l_2_10 = 10.0**log_l210
    l_x_broad = l_2_10 * c_x
    m_bh = 10.0**log_m
    l_edd = eddington_luminosity(m_bh)
    lambda_x_edd = l_x_broad / l_edd
    f_numu_max = maximum_muon_neutrino_flux(l_x_broad, d_l_cm, eta_ratio=FIDUCIAL_ETA_RATIO)
    log_sigma_min = log10_minimum_calorimetric_sigma(lambda_x_edd)
    lam_crit_grid = critical_eddington_ratio(SIGMA_P_GRID)
    calorimetric_mask = lambda_x_edd[:, None] >= lam_crit_grid[None, :]

    # Flag sub-threshold sample entries from strict recomputation
    sample_idx = np.flatnonzero(in_82)
    sub_thresh_mask = in_82 & (f_numu_max <= FLUX_THRESHOLD_CGS)
    sub_thresh_sources = [
        {"source": str(names[i]), "f_numu_max_cgs": float(f_numu_max[i])}
        for i in np.flatnonzero(sub_thresh_mask)
    ]

    np.savez(
        out_dir / "catalog_calorimetry.npz",
        names=names,
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        z=z_arr,
        log10_m_bh=log_m,
        log10_l_2_10=log_l210,
        log10_lambda_2_10=log_lam210,
        in_82=in_82,
        recovered_obs=recovered_obs,
        d_l_cm=d_l_cm,
        l_x_broad=l_x_broad,
        lambda_x_edd=lambda_x_edd,
        f_numu_max=f_numu_max,
        log10_sigma_min=log_sigma_min,
        sigma_p_grid=SIGMA_P_GRID,
        lambda_crit_grid=lam_crit_grid,
        calorimetric_mask=calorimetric_mask,
    )

    # 2. Self-consistent reconnection p-gamma + meson-cooled spectra for all 84 sources x 4 sigma_p
    e_obs_tev = np.geomspace(0.08, 2.0e4, cfg["n_e_nu"])
    eps_x_erg = np.geomspace(0.1 * KEV_TO_ERG, 100.0 * KEV_TO_ERG, cfg["n_eps_x"])
    e_rec_edges = np.geomspace(0.1, 1.0e5, 31)

    phi_all = np.zeros((n_all, SIGMA_P_GRID.size, e_obs_tev.size), dtype=float)
    b_all = np.zeros(n_all, dtype=float)
    l_nu_all = np.zeros((n_all, SIGMA_P_GRID.size), dtype=float)
    mu_events = np.zeros((n_all, SIGMA_P_GRID.size), dtype=float)
    folded_bins = np.zeros((n_all, SIGMA_P_GRID.size, e_rec_edges.size - 1), dtype=float)

    for i in range(n_all):
        for j, sp in enumerate(SIGMA_P_GRID):
            phi, b_g, l_nu, _ = compute_source_neutrino_spectrum(
                e_obs_tev,
                float(m_bh[i]),
                float(l_2_10[i]),
                float(z_arr[i]),
                float(d_l_cm[i]),
                float(sp),
                eps_x_erg=eps_x_erg,
                meson_cooling=True,
                eff_mode="competing",
            )
            phi_all[i, j] = phi
            b_all[i] = b_g
            l_nu_all[i, j] = l_nu
            mu_events[i, j] = expected_event_counts(e_obs_tev, phi, float(dec_deg[i]))
            folded_bins[i, j] = folded_energy_counts(
                e_obs_tev, phi, float(dec_deg[i]), e_rec_edges, ICECUBE_10YR_LIVETIME_S
            )

    # Also compute uncooled contrast & NGC 1068 variations (Sect. 4.4 of paper)
    idx_1068 = int(np.flatnonzero(names == "NGC1068")[0])
    idx_4151 = int(np.flatnonzero(names == "NGC4151")[0])

    phi_1068_uncooled = np.zeros((SIGMA_P_GRID.size, e_obs_tev.size), dtype=float)
    for j, sp in enumerate(SIGMA_P_GRID):
        phi_1068_uncooled[j], _, _, _ = compute_source_neutrino_spectrum(
            e_obs_tev,
            float(m_bh[idx_1068]),
            float(l_2_10[idx_1068]),
            float(z_arr[idx_1068]),
            float(d_l_cm[idx_1068]),
            float(sp),
            eps_x_erg=eps_x_erg,
            meson_cooling=False,
            eff_mode="competing",
        )

    var_specs = [
        ("L1e44_sp3_sig3p5", 1.0e44, 10.0**3.5, 3.0, 0.2),
        ("L2e44_sp3_sig3p2", 2.0e44, 10.0**3.2, 3.0, 0.2),
        ("L7e43_sp3p3_sig4", 7.0e43, 1.0e4, 3.3, 0.2),
        ("L7e43_sp4p0_etap0p3_sig4", 7.0e43, 1.0e4, 4.0, 0.3 / FIDUCIAL_ETA_X),
    ]
    var_names = np.array([v[0] for v in var_specs])
    phi_1068_vars = np.zeros((len(var_specs), e_obs_tev.size), dtype=float)
    mu_1068_vars = np.zeros(len(var_specs), dtype=float)
    folded_1068_vars = np.zeros((len(var_specs), e_rec_edges.size - 1), dtype=float)
    for vi, (_, l210_v, sp_v, slope_v, eta_v) in enumerate(var_specs):
        phi_v, _, _, _ = compute_source_neutrino_spectrum(
            e_obs_tev,
            float(m_bh[idx_1068]),
            l210_v,
            float(z_arr[idx_1068]),
            float(d_l_cm[idx_1068]),
            sp_v,
            eps_x_erg=eps_x_erg,
            s_p=slope_v,
            eta_ratio=eta_v,
            meson_cooling=True,
            eff_mode="competing",
        )
        phi_1068_vars[vi] = phi_v
        mu_1068_vars[vi] = expected_event_counts(e_obs_tev, phi_v, float(dec_deg[idx_1068]))
        folded_1068_vars[vi] = folded_energy_counts(
            e_obs_tev, phi_v, float(dec_deg[idx_1068]), e_rec_edges, ICECUBE_10YR_LIVETIME_S
        )

    np.savez(
        out_dir / "coronal_spectra.npz",
        e_obs_tev=e_obs_tev,
        e_rec_edges_tev=e_rec_edges,
        sigma_p_grid=SIGMA_P_GRID,
        b_gauss_all=b_all,
        l_nu_all=l_nu_all,
        mu_events_all=mu_events,
        phi_ngc1068=phi_all[idx_1068],
        phi_ngc1068_uncooled=phi_1068_uncooled,
        phi_ngc4151=phi_all[idx_4151],
        var_names=var_names,
        phi_ngc1068_vars=phi_1068_vars,
        mu_ngc1068_vars=mu_1068_vars,
        tau_karavola_ngc1068_1e4=float(
            karavola_optical_depth(
                1e4 * M_P_ERG,
                float(l_x_broad[idx_1068]),
                float(FIDUCIAL_R_TILDE * gravitational_radius_cm(m_bh[idx_1068])),
            )
        ),
    )

    # 3. Forward population recovery simulation across all 82 sample sources (binned exact LLR)
    # Cache templates in 7 declination bands to keep runtime < 10 s while resolving Earth absorption
    dec_band_centers = np.linspace(-2.0, 78.0, 7)
    band_templates = [build_likelihood_templates(float(d), e_rec_edges) for d in dec_band_centers]

    def _band_tpl(dec_val: float) -> dict[str, np.ndarray]:
        return band_templates[int(np.argmin(np.abs(dec_band_centers - dec_val)))]

    m_trials_sig = np.array([cfg["m_low"], cfg["m_low"], cfg["m_high"], cfg["m_high"]], dtype=int)
    m_bkg = int(cfg["m_bkg"])
    k_det_cond = np.zeros((sample_idx.size, SIGMA_P_GRID.size), dtype=int)
    k_det_bkg = np.zeros(sample_idx.size, dtype=int)
    # Also track threshold sensitivity at p=0.01 (TS>=6.635) and p=0.10 (TS>=2.706)
    k_det_cond_p01 = np.zeros_like(k_det_cond)
    k_det_cond_p10 = np.zeros_like(k_det_cond)
    k_det_bkg_p01 = np.zeros_like(k_det_bkg)
    k_det_bkg_p10 = np.zeros_like(k_det_bkg)

    zero_bins = np.zeros(e_rec_edges.size - 1, dtype=float)
    for si, src_i in enumerate(sample_idx):
        tpl = _band_tpl(float(dec_deg[src_i]))
        sim_b = simulate_binned_likelihood_recovery(
            float(dec_deg[src_i]),
            zero_bins,
            e_rec_edges,
            n_trials=m_bkg,
            rng=rng,
            conditioned_at_least_one=False,
            ts_threshold=TS_THRESHOLDS["p05"],
            templates=tpl,
        )
        k_det_bkg[si] = int(np.count_nonzero(sim_b["ts"] >= TS_THRESHOLDS["p05"]))
        k_det_bkg_p01[si] = int(np.count_nonzero(sim_b["ts"] >= TS_THRESHOLDS["p01"]))
        k_det_bkg_p10[si] = int(np.count_nonzero(sim_b["ts"] >= TS_THRESHOLDS["p10"]))

        for j in range(SIGMA_P_GRID.size):
            sim_s = simulate_binned_likelihood_recovery(
                float(dec_deg[src_i]),
                folded_bins[src_i, j],
                e_rec_edges,
                n_trials=int(m_trials_sig[j]),
                rng=rng,
                conditioned_at_least_one=True,
                ts_threshold=TS_THRESHOLDS["p05"],
                templates=tpl,
            )
            k_det_cond[si, j] = int(np.count_nonzero(sim_s["ts"] >= TS_THRESHOLDS["p05"]))
            k_det_cond_p01[si, j] = int(np.count_nonzero(sim_s["ts"] >= TS_THRESHOLDS["p01"]))
            k_det_cond_p10[si, j] = int(np.count_nonzero(sim_s["ts"] >= TS_THRESHOLDS["p10"]))

    # Jeffreys Beta posterior means & MC samples -> Poisson-binomial counting & CL_s
    p_cond_mean = jeffreys_beta_posterior_mean(k_det_cond, m_trials_sig[None, :])
    p_bkg_mean = jeffreys_beta_posterior_mean(k_det_bkg, m_bkg)
    mu_sample = mu_events[sample_idx]
    p_uncond_mean = unconditional_recovery_probability(p_cond_mean, p_bkg_mean[:, None], mu_sample)

    n_grid_count = np.arange(0, 61, dtype=int)
    _, pmf_bkg, cdf_bkg = poisson_binomial_distribution(p_bkg_mean, n_max=60)
    pmf_cond = np.zeros((SIGMA_P_GRID.size, n_grid_count.size), dtype=float)
    cdf_cond = np.zeros((SIGMA_P_GRID.size, n_grid_count.size), dtype=float)
    pmf_uncond = np.zeros((SIGMA_P_GRID.size, n_grid_count.size), dtype=float)
    cdf_uncond = np.zeros((SIGMA_P_GRID.size, n_grid_count.size), dtype=float)
    cls_cond = np.zeros(SIGMA_P_GRID.size, dtype=float)
    cls_uncond = np.zeros(SIGMA_P_GRID.size, dtype=float)

    obs_d = int(np.count_nonzero(recovered_obs[sample_idx]))
    p_bkg_le_d = float(cdf_bkg[obs_d])
    for j in range(SIGMA_P_GRID.size):
        _, pmf_cond[j], cdf_cond[j] = poisson_binomial_distribution(p_cond_mean[:, j], n_max=60)
        _, pmf_uncond[j], cdf_uncond[j] = poisson_binomial_distribution(
            p_uncond_mean[:, j], n_max=60
        )
        cls_cond[j] = cls_exclusion(float(cdf_cond[j, obs_d]), p_bkg_le_d)
        cls_uncond[j] = cls_exclusion(float(cdf_uncond[j, obs_d]), p_bkg_le_d)

    # Threshold sensitivity CL_s (p01 and p10)
    cls_sensitivity: dict[str, list[float]] = {}
    for label, kb, ks in (
        ("p01", k_det_bkg_p01, k_det_cond_p01),
        ("p10", k_det_bkg_p10, k_det_cond_p10),
    ):
        pb_m = jeffreys_beta_posterior_mean(kb, m_bkg)
        pc_m = jeffreys_beta_posterior_mean(ks, m_trials_sig[None, :])
        pu_m = unconditional_recovery_probability(pc_m, pb_m[:, None], mu_sample)
        _, _, cb = poisson_binomial_distribution(pb_m, n_max=obs_d)
        cls_list = []
        for j in range(SIGMA_P_GRID.size):
            _, _, cu = poisson_binomial_distribution(pu_m[:, j], n_max=obs_d)
            cls_list.append(cls_exclusion(float(cu[obs_d]), float(cb[obs_d])))
        cls_sensitivity[label] = cls_list

    # Exact analytic marginalized Bernoulli mixture MLE & profile ULs (for independent sources)
    # cross-checked against memory-bounded chunked MC logsumexp (<= 10,000 draws per chunk).
    det_mask_82 = recovered_obs[sample_idx].astype(int)
    mix_cond = fit_mixture_mle_and_profile(det_mask_82, p_cond_mean, grid_points=cfg["mix_grid"])
    mix_uncond = fit_mixture_mle_and_profile(
        det_mask_82, p_uncond_mean, grid_points=cfg["mix_grid"]
    )

    ll_ana_cond = analytic_mixture_log_likelihood(mix_cond["best_f"], det_mask_82, p_cond_mean)
    ll_mc_cond = marginalized_mixture_log_likelihood_chunked(
        mix_cond["best_f"],
        det_mask_82,
        k_det_cond,
        m_trials_sig[None, :],
        cfg["n_mc_mix"],
        rng,
        chunk_size=10_000,
    )

    np.savez(
        out_dir / "population_inference.npz",
        sigma_p_grid=SIGMA_P_GRID,
        n_count_grid=n_grid_count,
        obs_d=obs_d,
        k_det_cond=k_det_cond,
        k_det_bkg=k_det_bkg,
        m_trials_sig=m_trials_sig,
        m_bkg=m_bkg,
        p_cond_mean=p_cond_mean,
        p_bkg_mean=p_bkg_mean,
        p_uncond_mean=p_uncond_mean,
        pmf_bkg=pmf_bkg,
        cdf_bkg=cdf_bkg,
        pmf_cond=pmf_cond,
        cdf_cond=cdf_cond,
        pmf_uncond=pmf_uncond,
        cdf_uncond=cdf_uncond,
        cls_cond=cls_cond,
        cls_uncond=cls_uncond,
        f_grid=mix_cond["f_grid"],
        best_f_cond=mix_cond["best_f"],
        best_f_uncond=mix_uncond["best_f"],
        profile_ll_cond=mix_cond["profile_log_l"],
        profile_ll_uncond=mix_uncond["profile_log_l"],
        ul_1sigma_cond=mix_cond["ul_1sigma"],
        ul_2sigma_cond=mix_cond["ul_2sigma"],
        ul_1sigma_uncond=mix_uncond["ul_1sigma"],
        ul_2sigma_uncond=mix_uncond["ul_2sigma"],
        max_ll_cond=mix_cond["max_log_l"],
        max_ll_uncond=mix_uncond["max_log_l"],
        ll_analytic_check_cond=ll_ana_cond,
        ll_mc_check_cond=ll_mc_cond,
    )

    # 4. Event-level unbinned likelihood clouds + TS-weighted boundary-reflected 2D KDE for
    #    NGC 1068 (4 fiducial + steep-proton variation) and NGC 4151 (4 fiducial).
    #    Keep the recovery condition strictly fixed (TS >= TS_THRESHOLDS["p05"]), running
    #    additional batches up to max_batches to accumulate recovered trials without silently
    #    altering the conditional distribution.
    tpl_1068 = build_likelihood_templates(float(dec_deg[idx_1068]), e_rec_edges)
    tpl_4151 = build_likelihood_templates(float(dec_deg[idx_4151]), e_rec_edges)
    n_kde = int(cfg["n_kde_trials"])
    kshape = (cfg["kde_grid"], cfg["kde_grid"])
    min_rec_target = 10 if scale == "test" else 25
    max_kde_batches = 2 if scale == "test" else 4

    def _run_fixed_condition_kde(
        dec_v: float, bins_v: np.ndarray, tpl_v: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], int, float, bool]:
        ns_parts, g_parts, ts_parts = [], [], []
        n_rec = 0
        for _ in range(max_kde_batches):
            sim = simulate_point_source_recovery(
                dec_v, bins_v, e_rec_edges, n_trials=n_kde, rng=rng, templates=tpl_v
            )
            ns_parts.append(sim["ns_hat"])
            g_parts.append(sim["gamma_hat"])
            ts_parts.append(sim["ts"])
            n_rec = int(sum(np.count_nonzero(t >= TS_THRESHOLDS["p05"]) for t in ts_parts))
            if n_rec >= min_rec_target:
                break
        ns_all = np.concatenate(ns_parts)
        g_all = np.concatenate(g_parts)
        ts_all = np.concatenate(ts_parts)
        mask = ts_all >= TS_THRESHOLDS["p05"]
        n_rec = int(np.count_nonzero(mask))
        low_stats = n_rec < min_rec_target
        # Strict fixed-condition subset (only guard against < 3 points to avoid singular KDE)
        if n_rec >= 3:
            w = ts_all[mask]
            kde = reflected_kde_2d(
                ns_all[mask], g_all[mask], KDE_BOUNDS, weights=w, grid_shape=kshape
            )
            n_eff = float((np.sum(w) ** 2) / np.sum(w**2))
        else:
            top_idx = np.argsort(ts_all)[-max(3, n_rec) :]
            w = np.maximum(ts_all[top_idx], 0.1)
            kde = reflected_kde_2d(
                ns_all[top_idx], g_all[top_idx], KDE_BOUNDS, weights=w, grid_shape=kshape
            )
            n_eff = float((np.sum(w) ** 2) / np.sum(w**2))
            low_stats = True
        return ns_all, g_all, ts_all, kde, n_rec, n_eff, low_stats

    kde_payload: dict[str, Any] = {}
    kde_diagnostics: dict[str, dict[str, Any]] = {}
    for tag, dec_v, tpl_v, bins_list in (
        (
            "ngc1068",
            float(dec_deg[idx_1068]),
            tpl_1068,
            [folded_bins[idx_1068, j] for j in range(4)],
        ),
        (
            "ngc4151",
            float(dec_deg[idx_4151]),
            tpl_4151,
            [folded_bins[idx_4151, j] for j in range(4)],
        ),
    ):
        for j, sp in enumerate(SIGMA_P_GRID):
            ns_a, g_a, ts_a, kde, n_rec, n_eff, low_st = _run_fixed_condition_kde(
                dec_v, bins_list[j], tpl_v
            )
            key = f"{tag}_s{int(round(math.log10(sp)))}"
            kde_payload[f"{key}_ns"] = ns_a
            kde_payload[f"{key}_gamma"] = g_a
            kde_payload[f"{key}_ts"] = ts_a
            kde_payload[f"{key}_density"] = kde["density"]
            kde_payload[f"{key}_marg_ns"] = kde["marginal_x"]
            kde_payload[f"{key}_marg_gamma"] = kde["marginal_y"]
            kde_payload["x_grid"] = kde["x_grid"]
            kde_payload["y_grid"] = kde["y_grid"]
            kde_diagnostics[key] = {
                "n_trials_total": int(ts_a.size),
                "n_recovered": n_rec,
                "n_eff_weighted": round(n_eff, 2),
                "low_stats_warning": low_st,
            }

    # NGC 1068 best variation (s_p = 4.0, eta_p = 0.3, L_2-10 = 7e43, sigma_p = 1e4)
    ns_v, g_v, ts_v, kde_var, n_rec_v, n_eff_v, low_st_v = _run_fixed_condition_kde(
        float(dec_deg[idx_1068]), folded_1068_vars[3], tpl_1068
    )
    kde_payload["ngc1068_steep_ns"] = ns_v
    kde_payload["ngc1068_steep_gamma"] = g_v
    kde_payload["ngc1068_steep_ts"] = ts_v
    kde_payload["ngc1068_steep_density"] = kde_var["density"]
    kde_payload["ngc1068_steep_marg_ns"] = kde_var["marginal_x"]
    kde_payload["ngc1068_steep_marg_gamma"] = kde_var["marginal_y"]
    kde_diagnostics["ngc1068_steep"] = {
        "n_trials_total": int(ts_v.size),
        "n_recovered": n_rec_v,
        "n_eff_weighted": round(n_eff_v, 2),
        "low_stats_warning": low_st_v,
    }

    np.savez(out_dir / "kde_hdr_samples.npz", **kde_payload)

    # Summary JSON (with real measured peak RSS in MiB)
    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mib = rss_raw / (1024.0 * 1024.0) if sys.platform == "darwin" else rss_raw / 1024.0
    valid_sigma_min = log_sigma_min[in_82 & np.isfinite(log_sigma_min)]
    runtime_s = time.perf_counter() - t0
    summary = {
        "scale": scale,
        "runtime_s": round(runtime_s, 3),
        "peak_rss_mib": round(peak_rss_mib, 1),
        "kde_diagnostics": kde_diagnostics,
        "n_sample_82": int(sample_idx.size),
        "n_above_flux_threshold": int(np.count_nonzero(in_82 & (f_numu_max > FLUX_THRESHOLD_CGS))),
        "sub_threshold_sources": sub_thresh_sources,
        "broadband_factor_cx": c_x,
        "calorimetry": {
            "n_never_calorimetric": int(np.count_nonzero(in_82 & np.isinf(log_sigma_min))),
            "n_below_sigma_4p5": int(np.count_nonzero(in_82 & (log_sigma_min < 4.5))),
            "median_log10_sigma_min": float(np.median(valid_sigma_min)),
            "cal_fraction_1e3": float(np.mean(calorimetric_mask[sample_idx, 0])),
            "cal_fraction_1e4": float(np.mean(calorimetric_mask[sample_idx, 1])),
            "cal_fraction_1e5": float(np.mean(calorimetric_mask[sample_idx, 2])),
            "cal_fraction_1e6": float(np.mean(calorimetric_mask[sample_idx, 3])),
        },
        "ngc1068_b_gauss": float(b_all[idx_1068]),
        "ngc4151_b_gauss": float(b_all[idx_4151]),
        "ngc1068_mu_fiducial": [float(x) for x in mu_events[idx_1068]],
        "ngc1068_mu_variations": {
            str(var_names[i]): float(mu_1068_vars[i]) for i in range(len(var_specs))
        },
        "ngc4151_mu_fiducial": [float(x) for x in mu_events[idx_4151]],
        "counting_forward": {
            "obs_d": obs_d,
            "p_bkg_le_d": p_bkg_le_d,
            "expected_mean_bkg": float(np.sum(p_bkg_mean)),
            "expected_mean_cond": [float(np.sum(p_cond_mean[:, j])) for j in range(4)],
            "expected_mean_uncond": [float(np.sum(p_uncond_mean[:, j])) for j in range(4)],
            "cls_cond": [float(x) for x in cls_cond],
            "cls_uncond": [float(x) for x in cls_uncond],
            "cls_uncond_sensitivity": cls_sensitivity,
        },
        "mixture_forward": {
            "best_f_cond": [float(x) for x in mix_cond["best_f"]],
            "best_f_uncond": [float(x) for x in mix_uncond["best_f"]],
            "ul_1sigma_cond": [float(x) for x in mix_cond["ul_1sigma"]],
            "ul_2sigma_cond": [float(x) for x in mix_cond["ul_2sigma"]],
            "ul_1sigma_uncond": [float(x) for x in mix_uncond["ul_1sigma"]],
            "ul_2sigma_uncond": [float(x) for x in mix_uncond["ul_2sigma"]],
            "ll_mc_vs_analytic_diff": float(abs(ll_mc_cond - ll_ana_cond)),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce Sanchez Zaballa et al. (2026) coronal reconnection neutrino study."
    )
    parser.add_argument("--scale", choices=tuple(SCALES), default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out, scale=args.scale)
    summary = run_reproduction(args.scale, out_dir)
    print(
        "[2026_seyfert_corona_reconnection_neutrinos] "
        f"scale={args.scale} done in {summary['runtime_s']:.2f} s"
    )


if __name__ == "__main__":
    main()
