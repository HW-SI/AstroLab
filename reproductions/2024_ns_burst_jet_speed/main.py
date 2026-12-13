"""Cold reproduction of Russell, Degenaar et al. (2024), Nature 627, 763.

Reproduces three core pillars from published equations and CC BY 4.0 tables
without relying on external unlicensed data files:
1. Cold 10-burst synthetic 4U 1728-34 stack + Alexander (2013) ZDCF & Eq. (13)
   peak-likelihood lag recovery, ICCF cross-check, off-burst null control, and
   multi-trial Monte Carlo recovery / lag-closure audit.
2. Multi-band lag vs. Delta(nu^-1) fit and Bayesian compact-jet speed posterior
   on the published ED Table 4 stacked lags, contrasting first-principles
   Rybicki & Lightman (1979) one-zone equipartition C1 variants (including
   comoving Doppler correction and broad p-prior) against the prose z_base
   sensitivity control, cross-checked by deterministic quadrature.
3. Physical degeneracies (inclination, two-sided flux ratio, Maccarone 2022
   counter-jet cancellation), systematic sensitivity (prior Jacobian, opacity
   index q, launch offset tau_0), flare energetics, and NS vs. BH jet context.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.special import erf

from astrolab._io import add_output_argument, output_directory
from astrolab.jet_timing import (
    C_CGS,
    beta_from_gamma,
    doppler_factor,
    equipartition_jet_base,
    flare_brightness_and_equipartition,
    iccf_centroid,
    jet_frequency_lag,
    two_sided_flux_ratio,
    zdcf,
    zdcf_peak_likelihood,
)

# Published CC BY 4.0 ED Table 4 stacked lags (4U 1728-34, Russell et al. 2024 v1)
# Order: (X-ray 5 keV -> 9 GHz), (X-ray 5 keV -> 5.5 GHz), (9 GHz -> 5.5 GHz)
NU_X_HZ = 1.209e18  # 5 keV in Hz (ED Table 4 prints 1.2e18 GHz unit typo)
NU_9_HZ = 9.0e9
NU_55_HZ = 5.5e9
ED_TABLE4_DXI_GHZ_INV = np.array([1.0 / 9.0, 1.0 / 5.5, 1.0 / 5.5 - 1.0 / 9.0], dtype=float)
ED_TABLE4_LAG_MIN = np.array([2.5, 3.5, 1.0], dtype=float)
ED_TABLE4_ERR_LO_MIN = np.array([1.1, 0.7, 0.9], dtype=float)
ED_TABLE4_ERR_HI_MIN = np.array([0.7, 1.2, 1.0], dtype=float)

# Prior parameters from Russell et al. (2024) Methods L502
THETA_MIN_DEG = 25.0
THETA_MAX_DEG = 53.0
NU_B_MEAN_HZ = 6.0e13
NU_B_STD_HZ = 5.0e13
S_B_MEAN_MJY = 4.0
S_B_STD_MJY = 2.0
DIST_MEAN_KPC = 5.2
DIST_STD_KPC = 0.5
ALPHA_THIN_MEAN = -0.8
ALPHA_THIN_STD = 0.7

SCALE_CONFIG = {
    "test": {"n_mc": 16, "n_draws": 30_000, "n_grid_g": 80, "n_grid_z": 60},
    "default": {"n_mc": 48, "n_draws": 120_000, "n_grid_g": 120, "n_grid_z": 80},
    "paper": {"n_mc": 120, "n_draws": 400_000, "n_grid_g": 160, "n_grid_z": 100},
}


def _fred_flare(t: np.ndarray, t_peak: float, tau_rise: float, tau_decay: float) -> np.ndarray:
    """Smooth asymmetric Norris-like FRED pulse peaking at exactly t = t_peak with amplitude 1."""
    # Use piecewise skewed Gaussian for exact peak at t_peak and smooth continuous derivative
    sigma = np.where(t <= t_peak, tau_rise, tau_decay)
    return np.exp(-0.5 * ((t - t_peak) / sigma) ** 2)


def _simulate_ten_burst_stack(
    rng: np.random.Generator,
    *,
    true_lags_min: tuple[float, float] = (2.5, 3.5),
    null_control: bool = False,
) -> dict[str, np.ndarray]:
    """Generate 10 synthetic 4U 1728-34 bursts (1-min cadence) and exposure-weighted stack."""
    t_grid = np.arange(-15.0, 46.0, 1.0, dtype=float)
    n_bursts = 10
    n_t = len(t_grid)
    x_mat = np.full((n_bursts, n_t), np.nan, dtype=float)
    r9_mat = np.full((n_bursts, n_t), np.nan, dtype=float)
    r55_mat = np.full((n_bursts, n_t), np.nan, dtype=float)

    lag_9, lag_55 = true_lags_min
    # Base persistent levels matching 4U 1728-34 (880 uJy at 9 GHz, 788 uJy at 5.5 GHz)
    base_x, base_9, base_55 = 3.0, 0.880, 0.788
    noise_x, noise_9, noise_55 = 1.6, 0.085, 0.080

    for b in range(n_bursts):
        # 2 bursts truncated early after +10 min (mimicking B3 and B11 in Russell et al.)
        valid = t_grid <= 10.0 if b in (2, 8) else np.ones(n_t, dtype=bool)
        if null_control:
            x_sig = np.zeros(n_t, dtype=float)
            f9_sig = np.zeros(n_t, dtype=float)
            f55_sig = np.zeros(n_t, dtype=float)
        else:
            amp_x = 72.0 * rng.lognormal(0.0, 0.20)
            amp_r = 0.42 * rng.lognormal(0.0, 0.22)
            jitter = rng.uniform(-0.30, 0.30)  # sub-bin onset jitter
            # X-ray burst: sharp onset at 0 + jitter with short cooling tail
            x_sig = amp_x * _fred_flare(t_grid, jitter, 0.40, 0.75)
            # Radio flares: delayed synchrotron-broadened jet response
            f9_sig = amp_r * _fred_flare(t_grid, lag_9 + jitter, 1.4, 4.2)
            f55_sig = (0.92 * amp_r) * _fred_flare(t_grid, lag_55 + jitter, 1.6, 4.8)

        x_mat[b, valid] = base_x + x_sig[valid] + rng.normal(0.0, noise_x, int(np.sum(valid)))
        r9_mat[b, valid] = base_9 + f9_sig[valid] + rng.normal(0.0, noise_9, int(np.sum(valid)))
        r55_mat[b, valid] = base_55 + f55_sig[valid] + rng.normal(0.0, noise_55, int(np.sum(valid)))

    # Compute exact noiseless continuum ICCF lags for the pulse templates to separate
    # finite-pulse skewness shift from statistical ZDCF estimator error.
    t_fine = np.linspace(-15.0, 45.0, 601)
    x_tpl = _fred_flare(t_fine, 0.0, 0.40, 0.75)
    f9_tpl = _fred_flare(t_fine, 2.5, 1.4, 4.2)
    f55_tpl = _fred_flare(t_fine, 3.5, 1.6, 4.8)
    lag_fine = np.linspace(-10.0, 10.0, 401)
    noiseless_lags = np.array(
        [
            iccf_centroid(t_fine, x_tpl, t_fine, f9_tpl, lag_fine).peak_lag,
            iccf_centroid(t_fine, x_tpl, t_fine, f55_tpl, lag_fine).peak_lag,
            iccf_centroid(t_fine, f9_tpl, t_fine, f55_tpl, lag_fine).peak_lag,
        ],
        dtype=float,
    )

    counts = np.sum(np.isfinite(r9_mat), axis=0).astype(int)
    return {
        "t_min": t_grid,
        "x_stack": np.nanmean(x_mat, axis=0),
        "x_err": np.nanstd(x_mat, axis=0, ddof=1) / np.sqrt(counts),
        "r9_stack": np.nanmean(r9_mat, axis=0),
        "r9_err": np.nanstd(r9_mat, axis=0, ddof=1) / np.sqrt(counts),
        "r55_stack": np.nanmean(r55_mat, axis=0),
        "r55_err": np.nanstd(r55_mat, axis=0, ddof=1) / np.sqrt(counts),
        "n_contributors": counts,
        "noiseless_ccf_lags": noiseless_lags,
    }


def _run_zdcf_trio(stack: dict[str, np.ndarray]) -> dict[str, object]:
    """Run Alexander ZDCF, Eq. (13) peak likelihood, and ICCF on all 3 band pairs."""
    t = stack["t_min"]
    iccf_grid = np.linspace(-10.0, 10.0, 201)
    pairs = {
        "x9": (stack["x_stack"], stack["r9_stack"]),
        "x55": (stack["x_stack"], stack["r55_stack"]),
        "r955": (stack["r9_stack"], stack["r55_stack"]),
    }
    out: dict[str, object] = {}
    for key, (y1, y2) in pairs.items():
        z = zdcf(t, y1, t, y2, min_pairs=11, eps_lag=0.25, lag_range=(-15.0, 15.0))
        pk = zdcf_peak_likelihood(z, lag_window=(-10.0, 10.0), grid_size=201)
        ic = iccf_centroid(t, y1, t, y2, iccf_grid, threshold=0.8)
        out[key] = (z, pk, ic)
    return out


def _sample_truncated_normal(
    rng: np.random.Generator, mean: float, std: float, lo: float, hi: float, n: int
) -> np.ndarray:
    """Exact inverse-CDF sampling from a truncated Gaussian on [lo, hi]."""
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    cdf_lo = 0.5 * (1.0 + erf((lo - mean) / (std * np.sqrt(2.0))))
    cdf_hi = 0.5 * (1.0 + erf((hi - mean) / (std * np.sqrt(2.0))))
    u = rng.uniform(cdf_lo, cdf_hi, n)
    # Use scipy.special.ndtri for exact inverse normal CDF
    from scipy.special import ndtri

    return mean + std * ndtri(np.clip(u, 1e-15, 1.0 - 1e-15)) * (inv_sqrt2 * np.sqrt(2.0))


def _split_normal_loglike(y_mod: np.ndarray) -> np.ndarray:
    """Split-normal log-likelihood for ED Table 4 asymmetric lag uncertainties."""
    resid = y_mod - ED_TABLE4_LAG_MIN[None, :]
    sig = np.where(resid >= 0.0, ED_TABLE4_ERR_HI_MIN[None, :], ED_TABLE4_ERR_LO_MIN[None, :])
    return -0.5 * np.sum((resid / sig) ** 2, axis=-1)


def _weighted_quantiles(x: np.ndarray, weights: np.ndarray) -> tuple[float, float, float]:
    """Return weighted (15th, 50th, 85th) percentiles matching Russell et al. convention."""
    order = np.argsort(x)
    cw = np.cumsum(weights[order])
    cw /= cw[-1]
    q15, q50, q85 = np.interp([0.15, 0.50, 0.85], cw, x[order])
    return float(q15), float(q50), float(q85)


def _summarize_weighted(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    q15, q50, q85 = _weighted_quantiles(x, w)
    return np.array([q50, q50 - q15, q85 - q50], dtype=float)


def _slope_likelihood_controls() -> dict[str, np.ndarray]:
    """Evaluate slope-only likelihood before imposing any Z scale prior."""
    s_grid = np.linspace(1.0, 42.0, 821)
    y_mod = s_grid[:, None] * ED_TABLE4_DXI_GHZ_INV[None, :]

    # 1) 3-pair split-normal likelihood (independent asymmetric errors)
    ll_split = _split_normal_loglike(y_mod)
    p_split = np.exp(ll_split - np.max(ll_split))
    p_split /= np.trapezoid(p_split, s_grid)

    # 2) Symmetric Gaussian control (mean of upper/lower sigma)
    sig_sym = 0.5 * (ED_TABLE4_ERR_LO_MIN + ED_TABLE4_ERR_HI_MIN)
    ll_sym = -0.5 * np.sum(((y_mod - ED_TABLE4_LAG_MIN[None, :]) / sig_sym[None, :]) ** 2, axis=1)
    p_sym = np.exp(ll_sym - np.max(ll_sym))
    p_sym /= np.trapezoid(p_sym, s_grid)

    # 3) Rank-2 correlated control on the two independent contrasts (X->9, X->5.5)
    #    with shared X-ray light-curve correlation rho = 0.5
    rho = 0.5
    s1, s2 = sig_sym[0], sig_sym[1]
    cov = np.array([[s1 * s1, rho * s1 * s2], [rho * s1 * s2, s2 * s2]], dtype=float)
    cov_inv = np.linalg.inv(cov)
    d2 = y_mod[:, :2] - ED_TABLE4_LAG_MIN[None, :2]
    ll_rank2 = -0.5 * np.einsum("ij,jk,ik->i", d2, cov_inv, d2)
    p_rank2 = np.exp(ll_rank2 - np.max(ll_rank2))
    p_rank2 /= np.trapezoid(p_rank2, s_grid)

    # Unweighted linear diagnostic from Survey Section 7.1
    s_unweighted = float(
        np.dot(ED_TABLE4_DXI_GHZ_INV, ED_TABLE4_LAG_MIN)
        / np.dot(ED_TABLE4_DXI_GHZ_INV, ED_TABLE4_DXI_GHZ_INV)
    )
    return {
        "slope_grid": s_grid,
        "slope_pdf_split": p_split,
        "slope_pdf_sym": p_sym,
        "slope_pdf_rank2": p_rank2,
        "slope_unweighted": np.array(s_unweighted, dtype=float),
    }


def _run_bayesian_inversions(
    rng: np.random.Generator, n_draws: int, n_grid_g: int, n_grid_z: int
) -> dict[str, np.ndarray]:
    """Run importance-sampled Bayesian speed inversions and deterministic 2D grid check."""
    cos_min = np.cos(np.deg2rad(THETA_MAX_DEG))
    cos_max = np.cos(np.deg2rad(THETA_MIN_DEG))
    cos_th = rng.uniform(cos_min, cos_max, n_draws)
    theta_rad = np.arccos(cos_th)

    s_b = _sample_truncated_normal(rng, S_B_MEAN_MJY, S_B_STD_MJY, 0.05, 40.0, n_draws)
    dist = _sample_truncated_normal(rng, DIST_MEAN_KPC, DIST_STD_KPC, 0.5, 15.0, n_draws)
    nu_b = _sample_truncated_normal(rng, NU_B_MEAN_HZ, NU_B_STD_HZ, 1.0e11, 5.0e14, n_draws)
    alpha_thin = _sample_truncated_normal(
        rng, ALPHA_THIN_MEAN, ALPHA_THIN_STD, -2.0, -0.525, n_draws
    )
    p_broad = 1.0 - 2.0 * alpha_thin  # p in (2.05, 5.0)
    p_fid = np.full(n_draws, 2.6, dtype=float)

    # Prior on Gamma: uniform on [1.0005, 3.0], sampled via Gamma = g_min + (g_max - g_min)*u^2
    # with exact importance weight w_prior = 2*u to concentrate resolution near Gamma ~ 1.0-1.5.
    u_g = rng.uniform(0.0, 1.0, n_draws)
    gamma_flat = 1.0005 + (3.0 - 1.0005) * (u_g * u_g)
    w_prior_g = 2.0 * u_g
    beta_from_g = beta_from_gamma(gamma_flat)
    # Alternative flat-in-beta prior on [0.02, 0.94] for Jacobian sensitivity check
    beta_flat = rng.uniform(0.02, 0.94, n_draws)
    w_prior_b = np.ones(n_draws, dtype=float)

    # 1) First-principles Rybicki & Lightman C1 at p = 2.6 (zero tuning)
    z_rl_p26 = equipartition_jet_base(s_b, dist, p_fid).z_norm_cm_hz
    # 2) Self-consistent comoving Doppler-corrected one-zone kinetic equipartition
    delta_app = doppler_factor(beta_from_g, theta_rad, receding=False)
    z_rl_doppler = equipartition_jet_base(
        s_b, dist, p_fid, kinetic_energy=True, doppler=delta_app, doppler_flux_exp=3.0
    ).z_norm_cm_hz
    # 3) Full broad p = 1 - 2*alpha_thin marginalization
    z_rl_broad = equipartition_jet_base(s_b, dist, p_broad).z_norm_cm_hz
    # 4) Survey Section 7.1 decisive check: prose z_base = 1.3e8 cm at nu_b = 6e13 Hz -> Z = 7.8e21
    a_26 = (2.6 + 6.0) / (2.0 * 2.6 + 13.0)
    z_prose = 7.8e21 * (s_b / 4.0) ** a_26 * (dist / 5.2) ** (2.0 * a_26)

    def _eval_model(
        z_arr: np.ndarray,
        beta_arr: np.ndarray,
        w_prior: np.ndarray,
        *,
        q: float = 1.0,
        launch_offset_min: float = 0.0,
        rank2_cov: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        if q == 1.0:
            slope = (z_arr / (60.0 * 1.0e9 * C_CGS)) * (1.0 / beta_arr - cos_th)
            y_mod = slope[:, None] * ED_TABLE4_DXI_GHZ_INV[None, :]
        else:
            t_x9 = (
                jet_frequency_lag(
                    NU_X_HZ,
                    NU_9_HZ,
                    z_arr,
                    beta_arr,
                    theta_rad,
                    q=q,
                    nu_ref_hz=NU_B_MEAN_HZ,
                    anchor_first_at_zero=True,
                )
                / 60.0
            )
            t_x55 = (
                jet_frequency_lag(
                    NU_X_HZ,
                    NU_55_HZ,
                    z_arr,
                    beta_arr,
                    theta_rad,
                    q=q,
                    nu_ref_hz=NU_B_MEAN_HZ,
                    anchor_first_at_zero=True,
                )
                / 60.0
            )
            t_955 = (
                jet_frequency_lag(
                    NU_9_HZ, NU_55_HZ, z_arr, beta_arr, theta_rad, q=q, nu_ref_hz=NU_B_MEAN_HZ
                )
                / 60.0
            )
            y_mod = np.column_stack([t_x9, t_x55, t_955])
        if launch_offset_min != 0.0:
            y_mod = y_mod.copy()
            y_mod[:, 0] += launch_offset_min
            y_mod[:, 1] += launch_offset_min
        if rank2_cov:
            sig_sym = 0.5 * (ED_TABLE4_ERR_LO_MIN + ED_TABLE4_ERR_HI_MIN)
            s1, s2 = sig_sym[0], sig_sym[1]
            cov = np.array([[s1 * s1, 0.5 * s1 * s2], [0.5 * s1 * s2, s2 * s2]], dtype=float)
            cov_inv = np.linalg.inv(cov)
            d2 = y_mod[:, :2] - ED_TABLE4_LAG_MIN[None, :2]
            ll = -0.5 * np.einsum("ij,jk,ik->i", d2, cov_inv, d2)
        else:
            ll = _split_normal_loglike(y_mod)
        w = w_prior * np.exp(ll - np.max(ll))
        w /= np.sum(w)
        ess = float(1.0 / np.sum(w * w))
        return w, y_mod, ess

    w_p26, y_p26, ess_p26 = _eval_model(z_rl_p26, beta_from_g, w_prior_g)
    w_dop, y_dop, ess_dop = _eval_model(z_rl_doppler, beta_from_g, w_prior_g)
    w_brd, _, ess_brd = _eval_model(z_rl_broad, beta_from_g, w_prior_g)
    w_prs, _, ess_prs = _eval_model(z_prose, beta_from_g, w_prior_g)
    w_rk2, _, ess_rk2 = _eval_model(z_rl_p26, beta_from_g, w_prior_g, rank2_cov=True)

    # Sensitivity sweeps (prior Jacobian, opacity index q, launch offset tau_0)
    w_flatb, _, ess_flatb = _eval_model(z_rl_p26, beta_flat, w_prior_b)
    w_q095, _, _ = _eval_model(z_rl_p26, beta_from_g, w_prior_g, q=0.95)
    w_q105, _, _ = _eval_model(z_rl_p26, beta_from_g, w_prior_g, q=1.05)
    w_t05, _, _ = _eval_model(z_rl_p26, beta_from_g, w_prior_g, launch_offset_min=0.5)
    w_t10, _, _ = _eval_model(z_rl_p26, beta_from_g, w_prior_g, launch_offset_min=1.0)

    # Independent deterministic 2D grid marginalization for rl_p26 over (Gamma, S, D, cos_th)
    # Factor out Z(S, D) distribution on n_grid_z nodes via exact 2D (S, D) quadrature!
    g_grid = np.linspace(1.002, 2.2, n_grid_g)
    b_grid = beta_from_gamma(g_grid)
    s_nodes = np.linspace(0.2, 11.5, n_grid_z)
    d_nodes = np.linspace(3.5, 7.0, max(25, n_grid_z // 2))
    c_nodes = np.linspace(cos_min, cos_max, 17)
    ds = s_nodes[1] - s_nodes[0]
    dd = d_nodes[1] - d_nodes[0]
    p_s = np.exp(-0.5 * ((s_nodes - S_B_MEAN_MJY) / S_B_STD_MJY) ** 2)
    p_s /= np.sum(p_s) * ds
    p_d = np.exp(-0.5 * ((d_nodes - DIST_MEAN_KPC) / DIST_STD_KPC) ** 2)
    p_d /= np.sum(p_d) * dd
    z_sd = equipartition_jet_base(s_nodes[:, None], d_nodes[None, :], 2.6).z_norm_cm_hz
    w_sd = (p_s[:, None] * p_d[None, :]) * ds * dd
    z_flat_q = z_sd.ravel()
    w_flat_q = w_sd.ravel()
    # Evaluate exact marginalized likelihood L(Gamma) over (S, D, cos_th)
    post_g_det = np.zeros(n_grid_g, dtype=float)
    for gi, bi in enumerate(b_grid):
        # shape (n_sd, n_c)
        sl = (z_flat_q[:, None] / (60.0 * 1.0e9 * C_CGS)) * (1.0 / bi - c_nodes[None, :])
        ym = sl[:, :, None] * ED_TABLE4_DXI_GHZ_INV[None, None, :]
        resid = ym - ED_TABLE4_LAG_MIN[None, None, :]
        sig = np.where(
            resid >= 0.0, ED_TABLE4_ERR_HI_MIN[None, None, :], ED_TABLE4_ERR_LO_MIN[None, None, :]
        )
        ll = -0.5 * np.sum((resid / sig) ** 2, axis=-1)
        post_g_det[gi] = float(np.sum(w_flat_q[:, None] * np.exp(ll)) / len(c_nodes))
    post_g_det /= np.trapezoid(post_g_det, g_grid)
    cdf_g_det = np.concatenate(
        ([0.0], np.cumsum(0.5 * (post_g_det[:-1] + post_g_det[1:]) * np.diff(g_grid)))
    )
    cdf_g_det /= cdf_g_det[-1]
    g_det_q = np.interp([0.15, 0.50, 0.85], cdf_g_det, g_grid)
    b_det_q = beta_from_gamma(g_det_q)

    # Smooth 1D posterior histograms for plotting Fig. 2
    beta_edges = np.linspace(0.05, 0.90, 51)
    beta_centers = 0.5 * (beta_edges[:-1] + beta_edges[1:])
    hist_p26, _ = np.histogram(beta_from_g, bins=beta_edges, weights=w_p26, density=True)
    hist_dop, _ = np.histogram(beta_from_g, bins=beta_edges, weights=w_dop, density=True)
    hist_brd, _ = np.histogram(beta_from_g, bins=beta_edges, weights=w_brd, density=True)
    hist_prs, _ = np.histogram(beta_from_g, bins=beta_edges, weights=w_prs, density=True)

    # Predictive lag envelopes along dxi in [0, 0.20] GHz^-1 for rl_p26 and rl_doppler
    dxi_curve = np.linspace(0.0, 0.20, 81)
    slope_p26 = (z_rl_p26 / (60.0 * 1.0e9 * C_CGS)) * (1.0 / beta_from_g - cos_th)
    slope_dop = (z_rl_doppler / (60.0 * 1.0e9 * C_CGS)) * (1.0 / beta_from_g - cos_th)
    s_p26_q = np.interp(
        [0.025, 0.15, 0.50, 0.85, 0.975],
        np.cumsum(w_p26[np.argsort(slope_p26)]),
        np.sort(slope_p26),
    )
    s_dop_q = np.interp(
        [0.025, 0.15, 0.50, 0.85, 0.975],
        np.cumsum(w_dop[np.argsort(slope_dop)]),
        np.sort(slope_dop),
    )

    return {
        "beta_hist_centers": beta_centers,
        "beta_pdf_rl_p26": hist_p26,
        "beta_pdf_rl_doppler": hist_dop,
        "beta_pdf_rl_broad_p": hist_brd,
        "beta_pdf_prose_zbase": hist_prs,
        "det_gamma_grid": g_grid,
        "det_gamma_pdf_rl_p26": post_g_det,
        "det_gamma_summary_rl_p26": np.array(
            [g_det_q[1], g_det_q[1] - g_det_q[0], g_det_q[2] - g_det_q[1]], dtype=float
        ),
        "det_beta_summary_rl_p26": np.array(
            [b_det_q[1], b_det_q[1] - b_det_q[0], b_det_q[2] - b_det_q[1]], dtype=float
        ),
        "summary_beta_rl_p26": _summarize_weighted(beta_from_g, w_p26),
        "summary_gamma_rl_p26": _summarize_weighted(gamma_flat, w_p26),
        "summary_beta_rl_doppler": _summarize_weighted(beta_from_g, w_dop),
        "summary_gamma_rl_doppler": _summarize_weighted(gamma_flat, w_dop),
        "summary_beta_rl_broad_p": _summarize_weighted(beta_from_g, w_brd),
        "summary_gamma_rl_broad_p": _summarize_weighted(gamma_flat, w_brd),
        "summary_beta_prose_zbase": _summarize_weighted(beta_from_g, w_prs),
        "summary_gamma_prose_zbase": _summarize_weighted(gamma_flat, w_prs),
        "summary_S_rl_p26": _summarize_weighted(s_b, w_p26),
        "summary_D_rl_p26": _summarize_weighted(dist, w_p26),
        "summary_nub_rl_p26": _summarize_weighted(nu_b / 1.0e13, w_p26),
        "summary_Z_rl_p26": _summarize_weighted(z_rl_p26 / 1.0e22, w_p26),
        "summary_Z_rl_doppler": _summarize_weighted(z_rl_doppler / 1.0e22, w_dop),
        "summary_beta_rank2": _summarize_weighted(beta_from_g, w_rk2),
        "summary_gamma_rank2": _summarize_weighted(gamma_flat, w_rk2),
        "ess_models": np.array(
            [ess_p26, ess_dop, ess_brd, ess_prs, ess_flatb, ess_rk2], dtype=float
        ),
        "dxi_curve": dxi_curve,
        "slope_quantiles_rl_p26": s_p26_q,
        "slope_quantiles_rl_doppler": s_dop_q,
        # Sensitivity summaries [median, err_lo, err_hi] in beta
        "sens_beta_flat_beta": _summarize_weighted(beta_flat, w_flatb),
        "sens_beta_q095": _summarize_weighted(beta_from_g, w_q095),
        "sens_beta_q105": _summarize_weighted(beta_from_g, w_q105),
        "sens_beta_tau0_05": _summarize_weighted(beta_from_g, w_t05),
        "sens_beta_tau0_10": _summarize_weighted(beta_from_g, w_t10),
    }


def _compute_degeneracy_and_energetics() -> dict[str, np.ndarray]:
    """Compute (beta, theta) degeneracy, flux ratios, counter-jet test, and flare energetics."""
    theta_deg = np.linspace(5.0, 85.0, 81)
    beta_grid = np.linspace(0.05, 0.90, 86)
    th_rad = np.deg2rad(theta_deg)
    flux_ratio_map = two_sided_flux_ratio(beta_grid[:, None], th_rad[None, :], alpha=0.0)

    # Exact beta(theta) along fixed slope s = 18.5 min GHz for Z_rl (1.893e22) and Z_prose (7.8e21)
    s_obs = 18.5  # min GHz
    z_rl = float(equipartition_jet_base(4.0, 5.2, 2.6).z_norm_cm_hz)
    z_pr = 7.8e21
    inv_b_rl = (s_obs * 60.0 * 1.0e9 * C_CGS / z_rl) + np.cos(th_rad)
    inv_b_pr = (s_obs * 60.0 * 1.0e9 * C_CGS / z_pr) + np.cos(th_rad)
    beta_vs_theta_rl = 1.0 / inv_b_rl
    beta_vs_theta_prose = 1.0 / inv_b_pr

    # Maccarone (2022) symmetric counter-jet arrival-time cancellation across theta_deg at beta=0.38
    d_app = doppler_factor(0.38, th_rad, receding=False)
    d_rec = doppler_factor(0.38, th_rad, receding=True)
    t_app = jet_frequency_lag(NU_9_HZ, NU_55_HZ, d_app * z_rl, 0.38, th_rad, receding=False)
    t_rec = jet_frequency_lag(NU_9_HZ, NU_55_HZ, d_rec * z_rl, 0.38, th_rad, receding=True)
    counterjet_max_rel_diff = float(np.max(np.abs(t_app - t_rec) / np.abs(t_app)))

    # Flare brightness temperature and Fender (2006) energetics across rise times 60-240 s
    rise_times_s = np.array([60.0, 90.0, 120.0, 180.0, 240.0], dtype=float)
    fe = flare_brightness_and_equipartition(0.4, 5.5, 5.2, rise_times_s, eta_pe=2.0)

    return {
        "deg_theta_deg": theta_deg,
        "deg_beta_grid": beta_grid,
        "deg_flux_ratio_map": flux_ratio_map,
        "deg_beta_curve_rl": beta_vs_theta_rl,
        "deg_beta_curve_prose": beta_vs_theta_prose,
        "counterjet_max_rel_diff": np.array(counterjet_max_rel_diff, dtype=float),
        "flare_rise_times_s": rise_times_s,
        "flare_tb_k": fe.brightness_temp_k,
        "flare_rmin_cm": fe.r_min_ic_cm,
        "flare_emin_erg": fe.e_min_erg,
        "flare_pmin_erg_s": fe.p_min_erg_s,
        "flare_beq_g": fe.b_eq_g,
    }


def run_reproduction(out_dir: Path, scale: str = "default", seed: int = 20240318) -> Path:
    """Execute full cold reproduction and persist results.npz."""
    if scale not in SCALE_CONFIG:
        raise ValueError(f"Unknown scale {scale!r}; expected one of {tuple(SCALE_CONFIG)}.")
    cfg = SCALE_CONFIG[scale]
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # 1. Synthetic 10-burst stack + ZDCF/ICCF + null control + MC recovery benchmark
    stack = _simulate_ten_burst_stack(rng, true_lags_min=(2.5, 3.5), null_control=False)
    trio = _run_zdcf_trio(stack)
    null_stack = _simulate_ten_burst_stack(rng, true_lags_min=(2.5, 3.5), null_control=True)
    null_trio = _run_zdcf_trio(null_stack)

    n_mc = int(cfg["n_mc"])
    mc_peaks = np.empty((n_mc, 3), dtype=float)
    mc_covered = np.empty((n_mc, 3), dtype=bool)
    mc_iccf = np.empty((n_mc, 3), dtype=float)
    truth_vec = np.array([2.5, 3.5, 1.0], dtype=float)
    for m in range(n_mc):
        st_m = _simulate_ten_burst_stack(rng, true_lags_min=(2.5, 3.5), null_control=False)
        tr_m = _run_zdcf_trio(st_m)
        for j, k in enumerate(("x9", "x55", "r955")):
            _, pk_m, ic_m = tr_m[k]
            mc_peaks[m, j] = pk_m.peak_lag
            mc_covered[m, j] = (pk_m.peak_lag - pk_m.err_minus <= truth_vec[j]) and (
                truth_vec[j] <= pk_m.peak_lag + pk_m.err_plus
            )
            mc_iccf[m, j] = ic_m.centroid_lag

    # 2. Slope-only controls & Bayesian speed posterior
    slope_ctrl = _slope_likelihood_controls()
    bayes = _run_bayesian_inversions(rng, cfg["n_draws"], cfg["n_grid_g"], cfg["n_grid_z"])

    # 3. Physical degeneracies, counter-jet test & flare energetics
    degen = _compute_degeneracy_and_energetics()

    bundle: dict[str, np.ndarray] = {
        "ed4_dxi_ghz_inv": ED_TABLE4_DXI_GHZ_INV,
        "ed4_lag_min": ED_TABLE4_LAG_MIN,
        "ed4_err_lo_min": ED_TABLE4_ERR_LO_MIN,
        "ed4_err_hi_min": ED_TABLE4_ERR_HI_MIN,
        "syn_t_min": stack["t_min"],
        "syn_x_stack": stack["x_stack"],
        "syn_x_err": stack["x_err"],
        "syn_r9_stack": stack["r9_stack"],
        "syn_r9_err": stack["r9_err"],
        "syn_r55_stack": stack["r55_stack"],
        "syn_r55_err": stack["r55_err"],
        "syn_n_contributors": stack["n_contributors"],
        "syn_injected_peak_lags": truth_vec,
        "syn_noiseless_ccf_lags": stack["noiseless_ccf_lags"],
        "mc_zdcf_peaks": mc_peaks,
        "mc_zdcf_covered": mc_covered.astype(np.int8),
        "mc_iccf_centroids": mc_iccf,
        "mc_closure_residual": mc_peaks[:, 1] - mc_peaks[:, 0] - mc_peaks[:, 2],
        "runtime_seconds": np.array(time.perf_counter() - t0, dtype=float),
    }
    for k in ("x9", "x55", "r955"):
        z, pk, ic = trio[k]
        z_null, _, _ = null_trio[k]
        bundle[f"zdcf_{k}_lags"] = z.lags
        bundle[f"zdcf_{k}_r"] = z.r
        bundle[f"zdcf_{k}_r_lo"] = z.r_err_minus
        bundle[f"zdcf_{k}_r_hi"] = z.r_err_plus
        bundle[f"zdcf_{k}_n"] = z.n_pairs
        bundle[f"zdcf_{k}_peak"] = np.array([pk.peak_lag, pk.err_minus, pk.err_plus], dtype=float)
        bundle[f"iccf_{k}_lags"] = ic.lags
        bundle[f"iccf_{k}_r"] = ic.r
        bundle[f"iccf_{k}_summary"] = np.array(
            [ic.peak_lag, ic.centroid_lag, ic.peak_r], dtype=float
        )
        bundle[f"null_{k}_lags"] = z_null.lags
        bundle[f"null_{k}_r"] = z_null.r

    bundle.update(slope_ctrl)
    bundle.update(bayes)
    bundle.update(degen)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.npz"
    np.savez_compressed(out_path, **bundle)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Russell et al. (2024) jet-speed reproduction."
    )
    parser.add_argument("--scale", choices=("test", "default", "paper"), default="default")
    parser.add_argument("--seed", type=int, default=20240318)
    add_output_argument(parser)
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out, scale=args.scale)
    out_path = run_reproduction(out_dir=out_dir, scale=args.scale, seed=args.seed)
    data = np.load(out_path)
    b_rl = data["summary_beta_rl_p26"]
    b_dop = data["summary_beta_rl_doppler"]
    b_prs = data["summary_beta_prose_zbase"]
    print(
        f"[{args.scale}] Saved {out_path} in {float(data['runtime_seconds']):.2f}s | "
        f"beta(R&L p=2.6)={b_rl[0]:.3f}+{b_rl[2]:.3f}-{b_rl[1]:.3f} | "
        f"beta(Doppler)={b_dop[0]:.3f}+{b_dop[2]:.3f}-{b_dop[1]:.3f} | "
        f"beta(prose Z=7.8e21)={b_prs[0]:.3f}+{b_prs[2]:.3f}-{b_prs[1]:.3f}"
    )


if __name__ == "__main__":
    main()
