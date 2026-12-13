"""Reproduction of Nimmo, Pleunis et al. (2025), Nature 637, 48 (arXiv:2406.11053v1).

Models two-screen scintillation lensing geometry, finite-source decoherence
constraints on FRB 20221022A's lateral emission region size, frequency-dependent
bandwidth/modulation scaling, and seeded synthetic masked-ACF estimator recovery.

Run:
    ./.conda/bin/python reproductions/2025_frb_two_screen_scintillation/main.py \
        [--scale test|default|paper] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from astrolab import scintillation as sc
from astrolab._io import add_output_argument, output_directory

SCALES: dict[str, dict[str, int]] = {
    "test": {"n_grid": 256, "n_chan_sub": 24576, "n_trials": 8, "n_mc_decoh": 600},
    "default": {"n_grid": 1024, "n_chan_sub": 49152, "n_trials": 24, "n_mc_decoh": 2500},
    "paper": {"n_grid": 4096, "n_chan_sub": 65536, "n_trials": 64, "n_mc_decoh": 5000},
}

# FRB 20221022A cached preprint v1 baseline parameters (arXiv:2406.11053v1).
D_SOURCE_MPC: float = 65.189
Z_HOST: float = 0.0149
NU_REF_MHZ: float = 600.0
DF_CHIME_HZ: float = 390625.0 / 512.0  # 762.939453125 Hz fine CHIME channel width

B1_V1_KHZ: float = 6.0
B1_V1_ERR_KHZ: float = 1.0
B2_V1_KHZ: float = 124.0
B2_V1_ERR_KHZ: float = 8.0
M1_V1: float = 1.2
M2_V1: float = 0.78
M2_V1_ERR: float = 0.07
ALPHA1_V1: float = 3.9
ALPHA2_V1: float = 3.1

# Published Nature journal parameter update (comparison baseline).
B2_JOURNAL_KHZ: float = 128.0
B2_JOURNAL_ERR_KHZ: float = 6.0
M2_JOURNAL: float = 0.78
M2_JOURNAL_ERR: float = 0.08

G_NE2001_KPC: float = 0.64  # Galactic screen distance estimate (NE2001 peak C_n^2)
H_HOST_DIAM_KPC: float = 11.0  # Apparent optical diameter of MCG+14-02-011
DELTA_T_BURST_S: float = 2.0e-3  # Burst duration ~2 ms (Eq. 1)

# Shock-maser (Margalit et al. 2020) and magnetospheric pulsar reference scales.
R_SHOCK_RADII_KM: tuple[float, float] = (1.0e7, 1.0e8)  # v1 L170
R_EM_SHOCK_KM: tuple[float, float] = tuple(
    float(np.sqrt(2.0 * sc.C_SI * DELTA_T_BURST_S * r * sc.KM_TO_M) / sc.KM_TO_M)
    for r in R_SHOCK_RADII_KM
)  # ~1.095e5 - 3.463e5 km
PULSAR_23P5S_KM: float = 2400.0 * float(np.sqrt(23.5))  # ~11634 km (Tan et al. 2018 scaling)
CRAB_BAND_KM: tuple[float, float] = (2000.0, 2400.0)
VELA_SIZE_KM: float = 800.0

# Eight subband center frequencies (MHz) and approximate masked fractions from Fig. 2.
SUBBAND_FREQS_MHZ: np.ndarray = np.array([411.2, 431.2, 450.2, 471.1, 502.5, 548.1, 617.2, 730.8])
SUBBAND_MASK_FRAC: np.ndarray = np.array([0.055, 0.025, 0.020, 0.055, 0.43, 0.42, 0.49, 0.415])
PARENT_SEED: int = 240611053


def emission_size_km(
    h_kpc: np.ndarray, bw2_khz: float, m2: float, nu_mhz: float = NU_REF_MHZ
) -> np.ndarray:
    """Compute lateral emission size R (km) via thin-screen Eqs. (20)-(23)."""
    res = sc.screen_resolution_scale(
        h_kpc * sc.KPC_TO_M, nu_mhz * sc.MHZ_TO_HZ, bw2_khz * sc.KHZ_TO_HZ
    )
    return sc.invert_source_size_from_modulation(m2, res["coherence_scale_m"], ndim=2) / sc.KM_TO_M


def _fit_single_lorentzian(
    lags_hz: np.ndarray, acf: np.ndarray, init_hwhm_hz: float
) -> tuple[float, float]:
    """Bounded least-squares fit of Lorentzian + finite-band baseline offset to positive-lag ACF."""
    valid = np.isfinite(acf)
    u = lags_hz[valid]
    y = acf[valid]
    p0 = np.array([max(init_hwhm_hz, 5e3), 0.80, 0.0])

    def _resid(p: np.ndarray) -> np.ndarray:
        return sc.lorentzian_mixture(u, [p[0]], [p[1]], offset=p[2]) - y

    sol = least_squares(
        _resid,
        p0,
        bounds=([1.0e3, 0.05, -0.3], [1.5e6, 2.0, 0.3]),
        max_nfev=300,
    )
    return float(sol.x[0]), float(sol.x[1])


def _fit_two_lorentzians(
    lags_hz: np.ndarray,
    acf: np.ndarray,
    init_g1: float,
    init_g2: float,
    include_ripple: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Ordered 2- or 3-Lorentzian fit to positive-lag ACF."""
    valid = np.isfinite(acf)
    u = lags_hz[valid]
    y = acf[valid]
    if include_ripple:
        p0 = np.array([init_g1, init_g2, 2.5e7, 1.25, 0.78, 0.55])
        lo = [1.0e3, 1.5e4, 2.0e6, 0.1, 0.1, 0.0]
        hi = [2.0e4, 4.0e5, 8.0e7, 2.5, 2.0, 1.5]
        n_comp = 3
    else:
        p0 = np.array([init_g1, init_g2, 1.25, 0.78, 0.0])
        lo = [1.0e3, 1.5e4, 0.1, 0.1, -0.3]
        hi = [3.0e4, 5.0e5, 2.5, 2.0, 0.3]
        n_comp = 2

    def _resid(p: np.ndarray) -> np.ndarray:
        if include_ripple:
            return sc.lorentzian_mixture(u, p[:3], p[3:6], offset=0.0) - y
        return sc.lorentzian_mixture(u, p[:2], p[2:4], offset=float(p[4])) - y

    sol = least_squares(_resid, p0, bounds=(lo, hi), max_nfev=400)
    gammas = sol.x[:n_comp]
    mods = sol.x[n_comp : 2 * n_comp]
    order = np.argsort(gammas)
    offset = 0.0 if include_ripple else float(sol.x[4])
    return gammas[order], mods[order], offset


def _build_rfi_mask(n_channels: int, mask_fraction: float, rng: np.random.Generator) -> np.ndarray:
    """Create contiguous RFI gap mask matching target masked channel fraction."""
    mask = np.ones(n_channels, dtype=bool)
    n_target = int(round(mask_fraction * n_channels))
    if n_target <= 0:
        return mask
    # Place 4 realistic contiguous RFI blocks rather than iid single-channel dropouts.
    n_blocks = 4
    blk_len = max(1, n_target // n_blocks)
    starts = np.linspace(int(0.08 * n_channels), int(0.82 * n_channels), n_blocks).astype(int)
    for st in starts:
        jitter = int(rng.integers(-blk_len // 4, blk_len // 4 + 1)) if blk_len >= 4 else 0
        lo = max(0, min(n_channels - blk_len, st + jitter))
        mask[lo : lo + blk_len] = False
    return mask


def simulate_patch_weights_gaussian(
    r_over_chi: float, n_patches: int, rng: np.random.Generator, ndim: int
) -> np.ndarray:
    """Estimate finite-source modulation m directly by Monte Carlo pair-coherence averaging."""
    pts = rng.normal(0.0, r_over_chi, size=(n_patches, ndim))
    # Pairwise exp(-|r_i - r_j|^2 / chi^2) averaged over independent draws of (r, r').
    pts2 = rng.normal(0.0, r_over_chi, size=(n_patches, ndim))
    sq_dist = np.sum((pts - pts2) ** 2, axis=1)
    return np.exp(-sq_dist)


def run_reproduction(scale_name: str, out_dir: Path, make_plots: bool = True) -> dict[str, object]:
    """Execute the full FRB 20221022A two-screen scintillation reproduction."""
    t0 = time.perf_counter()
    cfg = SCALES[scale_name]
    ss_master = np.random.SeedSequence(PARENT_SEED)
    child_seeds = ss_master.spawn(4)

    # 1. Exact two-screen geometry & Fig. 3 (R vs h) envelopes.
    h_grid_kpc = np.geomspace(5.0e-6, 500.0, cfg["n_grid"])
    geom_v1 = sc.two_screen_geometry(
        D_SOURCE_MPC * sc.MPC_TO_M,
        G_NE2001_KPC * sc.KPC_TO_M,
        H_HOST_DIAM_KPC * sc.KPC_TO_M,
        NU_REF_MHZ * sc.MHZ_TO_HZ,
        B1_V1_KHZ * sc.KHZ_TO_HZ,
        B2_V1_KHZ * sc.KHZ_TO_HZ,
    )
    p_v1_kpc2 = float(geom_v1["product_ceiling_m2"]) / (sc.KPC_TO_M**2)
    h_max_coh_v1_kpc = p_v1_kpc2 / G_NE2001_KPC

    geom_j = sc.two_screen_geometry(
        D_SOURCE_MPC * sc.MPC_TO_M,
        G_NE2001_KPC * sc.KPC_TO_M,
        H_HOST_DIAM_KPC * sc.KPC_TO_M,
        NU_REF_MHZ * sc.MHZ_TO_HZ,
        B1_V1_KHZ * sc.KHZ_TO_HZ,
        B2_JOURNAL_KHZ * sc.KHZ_TO_HZ,
    )
    p_journal_kpc2 = float(geom_j["product_ceiling_m2"]) / (sc.KPC_TO_M**2)

    r_v1_central_km = emission_size_km(h_grid_kpc, B2_V1_KHZ, M2_V1)
    # Exact Fig. 3 nonlinear 3-sigma extremes: (B2 -/+ 3*sigB, m2 +/- 3*sigm).
    r_v1_lo3_km = emission_size_km(
        h_grid_kpc, B2_V1_KHZ - 3.0 * B2_V1_ERR_KHZ, M2_V1 + 3.0 * M2_V1_ERR
    )
    r_v1_hi3_km = emission_size_km(
        h_grid_kpc, B2_V1_KHZ + 3.0 * B2_V1_ERR_KHZ, M2_V1 - 3.0 * M2_V1_ERR
    )
    # Linearized 1-sigma fractional error at fixed h.
    rel_err_1sig = float(
        np.hypot(
            0.5 * B2_V1_ERR_KHZ / B2_V1_KHZ,
            M2_V1_ERR / (M2_V1 * (1.0 - M2_V1 * M2_V1)),
        )
    )
    r_journal_central_km = emission_size_km(h_grid_kpc, B2_JOURNAL_KHZ, M2_JOURNAL)

    # 2. ED Fig. 4: R vs Galactic screen distance g in [0.01, 5] kpc.
    g_grid_kpc = np.geomspace(1.0e-2, 5.0, cfg["n_grid"])
    h_from_g_kpc = p_v1_kpc2 / g_grid_kpc
    r_ed4_unclipped_km = emission_size_km(h_from_g_kpc, B2_V1_KHZ, M2_V1)
    r_ed4_clipped_km = emission_size_km(np.minimum(h_from_g_kpc, H_HOST_DIAM_KPC), B2_V1_KHZ, M2_V1)
    g_break_kpc = p_v1_kpc2 / H_HOST_DIAM_KPC

    # 3. Frequency-dependent analytic curves (Eqs. 22, 24, 25-27) across 400-800 MHz.
    nu_grid_mhz = np.linspace(400.0, 800.0, 200)
    nu_ratio = nu_grid_mhz / NU_REF_MHZ
    b1_nu_khz = B1_V1_KHZ * (nu_ratio**ALPHA1_V1)
    b2_nu_khz = B2_V1_KHZ * (nu_ratio**ALPHA2_V1)
    # Source-resolving m_2(nu) anchored to m_2 = 0.78 at 600 MHz:
    # chi_2(nu) proportional to sqrt(B2(nu)) / nu.
    r_anchor_m = (
        float(emission_size_km(np.array([H_HOST_DIAM_KPC]), B2_V1_KHZ, M2_V1)[0]) * sc.KM_TO_M
    )
    chi2_nu = sc.screen_resolution_scale(
        H_HOST_DIAM_KPC * sc.KPC_TO_M, nu_grid_mhz * sc.MHZ_TO_HZ, b2_nu_khz * sc.KHZ_TO_HZ
    )["coherence_scale_m"]
    m2_source_model = sc.finite_source_modulation(r_anchor_m, chi2_nu, ndim=2)

    # Two-screen resolving m_2(nu) (Eq. 24) anchored to m_2 = 0.78 at 600 MHz via effective gh/s^2.
    # At 600 MHz: 1/m^2 - 1 = (nu/s)^2 * 8gh/(B1 B2) -> solve effective constant c_two_screen.
    c_two_screen = (M2_V1 ** (-2) - 1.0) * (B1_V1_KHZ * B2_V1_KHZ) / (NU_REF_MHZ**2)
    m2_screen_model = (1.0 + c_two_screen * (nu_grid_mhz**2) / (b1_nu_khz * b2_nu_khz)) ** (-0.5)

    # Intrinsic nu^4 vs partially resolved bandwidth scaling (Eqs. 25-27).
    b0_nu4_khz = B2_V1_KHZ * M2_V1 * (nu_ratio**4)
    sig_src_ref = float(np.sqrt(M2_V1 ** (-2) - 1.0) / 2.0)
    b_res_src_khz = sc.resolved_scintillation_bandwidth(
        b0_nu4_khz, sig_src_ref * (nu_ratio ** (-1.0))
    )
    b_res_scr_khz = sc.resolved_scintillation_bandwidth(
        b0_nu4_khz, sig_src_ref * (nu_ratio ** (-3.0))
    )

    # 4. Synthetic full-band two-screen + broadband-ripple masked ACF (Fig. 1 mechanics).
    rng_fb = np.random.default_rng(child_seeds[0])
    n_fb = 2 * cfg["n_chan_sub"]
    # Broad screen with m2 = 0.78 realized via 2 unequal patches (w1, w2 with w1^2+w2^2 = 0.78^2).
    # Solve w1^2 + (1-w1)^2 = m2^2 => 2 w1^2 - 2 w1 + (1 - m2^2) = 0.
    disc = max(2.0 * M2_V1 * M2_V1 - 1.0, 0.0)
    w_broad = np.array([0.5 * (1.0 + np.sqrt(disc)), 0.5 * (1.0 - np.sqrt(disc))])
    g_narrow = sc.simulate_scintillated_spectrum(
        n_fb, DF_CHIME_HZ, 3.18 * sc.KHZ_TO_HZ, rng_fb, n_patches=1
    )
    g_broad = sc.simulate_scintillated_spectrum(
        n_fb, DF_CHIME_HZ, 60.3 * sc.KHZ_TO_HZ, rng_fb, n_patches=2, patch_weights=w_broad
    )
    # Add deterministic 27.3 MHz instrumental ripple + realistic 15% RFI mask.
    f_fb_hz = np.arange(n_fb, dtype=np.float64) * DF_CHIME_HZ
    ripple = 1.0 + 0.30 * np.cos(2.0 * np.pi * f_fb_hz / 27.3e6)
    spec_fb = g_narrow * g_broad * ripple
    mask_fb = _build_rfi_mask(n_fb, 0.15, rng_fb)
    max_lag_fb = min(n_fb // 4, int(round(0.55e6 / DF_CHIME_HZ)))
    acf_fb = sc.masked_spectral_acf(spec_fb, DF_CHIME_HZ, mask=mask_fb, max_lag_bins=max_lag_fb)
    fb_gammas, fb_mods, _ = _fit_two_lorentzians(
        acf_fb["lags_hz"], acf_fb["acf"], 3.5e3, 6.0e4, include_ripple=True
    )
    fb_fit = sc.lorentzian_mixture(acf_fb["lags_hz"], fb_gammas, fb_mods)

    # 5. Seeded synthetic 8-subband masked vs unmasked ensemble (cf. Fig. 2 & Journal ED Fig. 3).
    # True underlying single-screen broad component: B2(nu) = 124 kHz * (nu / 600 MHz)^4, m2 = 0.78.
    rng_ens = np.random.default_rng(child_seeds[1])
    n_sub = cfg["n_chan_sub"]
    n_tr = cfg["n_trials"]
    use_sub = SUBBAND_FREQS_MHZ[:7]  # Exclude highest subband (390 kHz scallop artefact in v1)
    use_mfrac = SUBBAND_MASK_FRAC[:7]
    b_true_sub_khz = B2_V1_KHZ * ((use_sub / NU_REF_MHZ) ** 4)
    max_lag_sub = min(n_sub // 4, int(round(1.2e6 / DF_CHIME_HZ)))

    rec_bw_masked = np.zeros((n_tr, use_sub.size))
    rec_bw_unmasked = np.zeros((n_tr, use_sub.size))
    rec_m_masked = np.zeros((n_tr, use_sub.size))
    ens_alpha_masked = np.zeros(n_tr)
    ens_alpha_unmasked = np.zeros(n_tr)
    ens_b600_masked = np.zeros(n_tr)
    ens_b600_unmasked = np.zeros(n_tr)

    ln_f_ratio = np.log(use_sub / NU_REF_MHZ)
    for t_idx in range(n_tr):
        for s_idx, (bw_khz, mfrac) in enumerate(zip(b_true_sub_khz, use_mfrac)):
            spec_s = sc.simulate_scintillated_spectrum(
                n_sub,
                DF_CHIME_HZ,
                bw_khz * sc.KHZ_TO_HZ,
                rng_ens,
                n_patches=2,
                patch_weights=w_broad,
            )
            msk = _build_rfi_mask(n_sub, float(mfrac), rng_ens)
            a_m = sc.masked_spectral_acf(spec_s, DF_CHIME_HZ, mask=msk, max_lag_bins=max_lag_sub)
            a_u = sc.masked_spectral_acf(spec_s, DF_CHIME_HZ, mask=None, max_lag_bins=max_lag_sub)
            gm, mm = _fit_single_lorentzian(a_m["lags_hz"], a_m["acf"], bw_khz * sc.KHZ_TO_HZ)
            gu, _ = _fit_single_lorentzian(a_u["lags_hz"], a_u["acf"], bw_khz * sc.KHZ_TO_HZ)
            rec_bw_masked[t_idx, s_idx] = gm / sc.KHZ_TO_HZ
            rec_bw_unmasked[t_idx, s_idx] = gu / sc.KHZ_TO_HZ
            rec_m_masked[t_idx, s_idx] = mm

        slope_m, inter_m = np.polyfit(ln_f_ratio, np.log(rec_bw_masked[t_idx]), 1)
        slope_u, inter_u = np.polyfit(ln_f_ratio, np.log(rec_bw_unmasked[t_idx]), 1)
        ens_alpha_masked[t_idx] = float(slope_m)
        ens_alpha_unmasked[t_idx] = float(slope_u)
        ens_b600_masked[t_idx] = float(np.exp(inter_m))
        ens_b600_unmasked[t_idx] = float(np.exp(inter_u))

    # 6. Diagnostics: 2D/1D Gaussian MC decoherence, Case (b)/(c) m_min & channel attenuation.
    rng_mc = np.random.default_rng(child_seeds[2])
    r_chi_grid = np.geomspace(0.05, 5.0, 20)
    m_2d_exact = sc.finite_source_modulation(r_chi_grid, 1.0, ndim=2)
    m_1d_exact = sc.finite_source_modulation(r_chi_grid, 1.0, ndim=1)
    m_2d_mc = np.array(
        [
            float(
                np.sqrt(np.mean(simulate_patch_weights_gaussian(rc, cfg["n_mc_decoh"], rng_mc, 2)))
            )
            for rc in r_chi_grid
        ]
    )
    m_1d_mc = np.array(
        [
            float(
                np.sqrt(np.mean(simulate_patch_weights_gaussian(rc, cfg["n_mc_decoh"], rng_mc, 1)))
            )
            for rc in r_chi_grid
        ]
    )

    m_min_grid = np.linspace(0.90, 0.999, 100)
    # Required host distance h_shock (Mpc) for R >= 1.095e5 km at unresolved modulation m_min.
    chi_1mpc_b2 = float(
        sc.screen_resolution_scale(
            sc.MPC_TO_M, NU_REF_MHZ * sc.MHZ_TO_HZ, B2_V1_KHZ * sc.KHZ_TO_HZ
        )["coherence_scale_m"]
    )
    chi_1mpc_b1 = float(
        sc.screen_resolution_scale(
            sc.MPC_TO_M, NU_REF_MHZ * sc.MHZ_TO_HZ, B1_V1_KHZ * sc.KHZ_TO_HZ
        )["coherence_scale_m"]
    )
    r_shock_lo_m = R_EM_SHOCK_KM[0] * sc.KM_TO_M
    h_shock_caseb_mpc = (2.0 * r_shock_lo_m / chi_1mpc_b2) ** 2 / (m_min_grid ** (-2) - 1.0)
    h_shock_casec_mpc = (2.0 * r_shock_lo_m / chi_1mpc_b1) ** 2 / (m_min_grid ** (-2) - 1.0)

    q_ch_grid = np.geomspace(1e-2, 20.0, 120)
    att_ch = sc.channel_averaging_attenuation(q_ch_grid, 1.0)

    elapsed_s = time.perf_counter() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "results.npz",
        h_grid_kpc=h_grid_kpc,
        r_v1_central_km=r_v1_central_km,
        r_v1_lo3_km=r_v1_lo3_km,
        r_v1_hi3_km=r_v1_hi3_km,
        r_journal_central_km=r_journal_central_km,
        g_grid_kpc=g_grid_kpc,
        r_ed4_unclipped_km=r_ed4_unclipped_km,
        r_ed4_clipped_km=r_ed4_clipped_km,
        nu_grid_mhz=nu_grid_mhz,
        b1_nu_khz=b1_nu_khz,
        b2_nu_khz=b2_nu_khz,
        b0_nu4_khz=b0_nu4_khz,
        b_res_src_khz=b_res_src_khz,
        b_res_scr_khz=b_res_scr_khz,
        m2_source_model=m2_source_model,
        m2_screen_model=m2_screen_model,
        fb_lags_khz=acf_fb["lags_hz"] / sc.KHZ_TO_HZ,
        fb_acf=acf_fb["acf"],
        fb_fit=fb_fit,
        fb_gammas_khz=fb_gammas / sc.KHZ_TO_HZ,
        fb_mods=fb_mods,
        subband_freqs_mhz=use_sub,
        b_true_sub_khz=b_true_sub_khz,
        rec_bw_masked_khz=rec_bw_masked,
        rec_bw_unmasked_khz=rec_bw_unmasked,
        rec_m_masked=rec_m_masked,
        ens_alpha_masked=ens_alpha_masked,
        ens_alpha_unmasked=ens_alpha_unmasked,
        ens_b600_masked=ens_b600_masked,
        ens_b600_unmasked=ens_b600_unmasked,
        r_chi_grid=r_chi_grid,
        m_2d_exact=m_2d_exact,
        m_1d_exact=m_1d_exact,
        m_2d_mc=m_2d_mc,
        m_1d_mc=m_1d_mc,
        m_min_grid=m_min_grid,
        h_shock_caseb_mpc=h_shock_caseb_mpc,
        h_shock_casec_mpc=h_shock_casec_mpc,
        q_ch_grid=q_ch_grid,
        att_ch=att_ch,
    )

    r_11_v1 = float(emission_size_km(np.array([H_HOST_DIAM_KPC]), B2_V1_KHZ, M2_V1)[0])
    r_11_journal = float(
        emission_size_km(np.array([H_HOST_DIAM_KPC]), B2_JOURNAL_KHZ, M2_JOURNAL)[0]
    )
    r_coh_v1 = float(emission_size_km(np.array([h_max_coh_v1_kpc]), B2_V1_KHZ, M2_V1)[0])
    h_shock_v1_kpc = float(
        (R_EM_SHOCK_KM[0] / emission_size_km(np.array([1.0]), B2_V1_KHZ, M2_V1)[0]) ** 2
    )

    summary = {
        "scale": scale_name,
        "grid": cfg,
        "runtime_s": round(elapsed_s, 3),
        "seed": PARENT_SEED,
        "benchmarks": {
            "p_v1_kpc2": p_v1_kpc2,
            "p_journal_kpc2": p_journal_kpc2,
            "h_max_coh_v1_kpc": h_max_coh_v1_kpc,
            "g_break_v1_kpc": g_break_kpc,
            "r_at_11kpc_v1_km": r_11_v1,
            "r_at_11kpc_journal_km": r_11_journal,
            "r_at_coh_v1_km": r_coh_v1,
            "rel_err_1sig_v1": rel_err_1sig,
            "h_shock_lower_v1_kpc": h_shock_v1_kpc,
            "r_em_shock_km": list(R_EM_SHOCK_KM),
            "r_em_direct_from_30000km_km": float(
                (30000.0e3) ** 2 / (2.0 * sc.C_SI * DELTA_T_BURST_S) / 1e3
            ),
        },
        "synthetic_fullband_fit": {
            "gammas_khz": [float(x) for x in fb_gammas / sc.KHZ_TO_HZ],
            "modulations": [float(x) for x in fb_mods],
        },
        "synthetic_ensemble": {
            "median_b600_masked_khz": float(np.median(ens_b600_masked)),
            "median_b600_unmasked_khz": float(np.median(ens_b600_unmasked)),
            "median_alpha_masked": float(np.median(ens_alpha_masked)),
            "median_alpha_unmasked": float(np.median(ens_alpha_unmasked)),
            "median_m_masked": float(np.median(rec_m_masked)),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if make_plots:
        import figures

        figures.generate_all_figures(out_dir)

    print(f"FRB 20221022A ({scale_name}) completed in {elapsed_s:.2f} s -> {out_dir}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reproduce Nimmo, Pleunis et al. (2025) FRB scintillation."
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
