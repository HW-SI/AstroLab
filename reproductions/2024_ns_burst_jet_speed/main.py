"""Cold reproduction of Russell, Degenaar et al. (2024), Nature 627, 763.

Reproduces three core pillars from published equations and CC BY 4.0 tables
without relying on external unlicensed data files:
1. Cold 10-burst synthetic 4U 1728-34 stack (explicit 1-min exposure integration
   of a 10 s X-ray burst + synchrotron-broadened radio flares) + exact Alexander
   (2013) ZDCF & Eq. (13) peak-likelihood lag recovery, ICCF cross-check, white
   and AR(1) red-noise null distributions, and Monte Carlo coverage/covariance.
2. Multi-band lag vs. Delta(nu^-1) fit, 4 scale-free slope likelihood controls,
   and Bayesian compact-jet speed posteriors contrasting separated Rybicki &
   Lightman (1979) equipartition C1 variants (static total/kinetic, Doppler k=2
   and k=3, broad truncated p, kappa_geom, prose-scaled vs. fixed-Z, Gamma_max),
   verified by unified 4D deterministic quadrature on both static and Doppler.
3. Inclination/flux-ratio degeneracies, Maccarone (2022) counter-jet test,
   Fender (2006) flare energetics, and verified NS vs. BH jet speed benchmarks.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.special import erf, ndtri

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

# Explicit support bounds shared by importance MC and deterministic 4D quadrature
GAMMA_MIN = 1.0005
GAMMA_MAX = 3.0
S_MIN_MJY = 0.05
S_MAX_MJY = 20.0
DIST_MIN_KPC = 2.5
DIST_MAX_KPC = 8.0
NU_B_MIN_HZ = 1.0e11
NU_B_MAX_HZ = 5.0e14
ALPHA_THIN_MIN = -2.0
ALPHA_THIN_MAX = -0.525  # corresponds to p in [2.05, 5.0]

SCALES: dict[str, dict[str, int]] = {
    "test": {"n_mc": 16, "n_null": 64, "n_draws": 30_000, "n_grid_g": 80, "n_grid_s": 56},
    "default": {"n_mc": 48, "n_null": 128, "n_draws": 120_000, "n_grid_g": 120, "n_grid_s": 76},
    "paper": {"n_mc": 120, "n_null": 256, "n_draws": 400_000, "n_grid_g": 160, "n_grid_s": 96},
}


def _skew_pulse(t: np.ndarray, t_peak: float, tau_rise: float, tau_decay: float) -> np.ndarray:
    """Smooth asymmetric Gaussian pulse peaking at t = t_peak with unit amplitude."""
    sigma = np.where(t <= t_peak, tau_rise, tau_decay)
    return np.exp(-0.5 * ((t - t_peak) / sigma) ** 2)


def _xray_burst_10s(t: np.ndarray, t_onset: float) -> np.ndarray:
    """10-second thermonuclear X-ray burst profile starting at t = t_onset (min)."""
    dt = t - t_onset
    # Fast ~2 s rise (0.033 min), 10 s e-folding cooling tail (0.167 min)
    pos = np.maximum(dt, 0.0)
    raw = (1.0 - np.exp(-pos / 0.033)) * np.exp(-pos / 0.167)
    peak = float(
        np.max(
            (1.0 - np.exp(-np.linspace(0, 1, 200) / 0.033))
            * np.exp(-np.linspace(0, 1, 200) / 0.167)
        )
    )
    return np.where(dt > 0.0, raw / peak, 0.0)


def _bin_average_1min(t_centers: np.ndarray, func_vals_fn, *, n_sub: int = 12) -> np.ndarray:
    """Average a continuous light-curve model over 1-min exposure bins [t_c-0.5, t_c+0.5]."""
    sub = (np.arange(n_sub, dtype=float) + 0.5) / n_sub - 0.5  # in (-0.5, 0.5) min
    t_sub = t_centers[:, None] + sub[None, :]
    return np.mean(func_vals_fn(t_sub), axis=1)


def _ar1_noise(rng: np.random.Generator, n: int, sigma: float, phi: float) -> np.ndarray:
    """Stationary zero-mean AR(1) red noise with marginal standard deviation sigma."""
    eps = rng.normal(0.0, sigma * np.sqrt(1.0 - phi * phi), n)
    out = np.empty(n, dtype=float)
    out[0] = rng.normal(0.0, sigma)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + eps[i]
    return out


def _compute_noiseless_ccf_lags(true_lags_min: tuple[float, float]) -> np.ndarray:
    """Compute exact noiseless continuum ICCF peak lags for the pulse templates."""
    lag_9, lag_55 = float(true_lags_min[0]), float(true_lags_min[1])
    t_fine = np.arange(-15.0, 45.01, 0.02, dtype=float)
    x_tpl = _xray_burst_10s(t_fine, 0.0)
    f9_tpl = _skew_pulse(t_fine, lag_9, 1.0, 2.6)
    f55_tpl = _skew_pulse(t_fine, lag_55, 1.1, 3.0)
    lag_fine = np.arange(-10.0, 10.01, 0.02, dtype=float)
    return np.array(
        [
            iccf_centroid(t_fine, x_tpl, t_fine, f9_tpl, lag_fine).peak_lag,
            iccf_centroid(t_fine, x_tpl, t_fine, f55_tpl, lag_fine).peak_lag,
            iccf_centroid(t_fine, f9_tpl, t_fine, f55_tpl, lag_fine).peak_lag,
        ],
        dtype=float,
    )


def _simulate_ten_burst_stack(
    rng: np.random.Generator,
    *,
    true_lags_min: tuple[float, float] = (2.5, 3.5),
    null_control: bool = False,
    red_noise_phi: float = 0.0,
    compute_noiseless: bool = True,
) -> dict[str, np.ndarray]:
    """Generate 10 synthetic 4U 1728-34 bursts with 1-min exposure integration."""
    t_grid = np.arange(-15.0, 46.0, 1.0, dtype=float)
    n_bursts = 10
    n_t = len(t_grid)
    x_mat = np.full((n_bursts, n_t), np.nan, dtype=float)
    r9_mat = np.full((n_bursts, n_t), np.nan, dtype=float)
    r55_mat = np.full((n_bursts, n_t), np.nan, dtype=float)

    lag_9, lag_55 = float(true_lags_min[0]), float(true_lags_min[1])
    base_x, base_9, base_55 = 3.0, 0.880, 0.788
    noise_x, noise_9, noise_55 = 1.4, 0.075, 0.075

    for b in range(n_bursts):
        # 2 bursts truncated early after +10 min (mimicking B3 and B11 in Russell et al.)
        valid = t_grid <= 10.0 if b in (2, 8) else np.ones(n_t, dtype=bool)
        n_v = int(np.sum(valid))
        if null_control:
            x_sig = np.zeros(n_t, dtype=float)
            f9_sig = np.zeros(n_t, dtype=float)
            f55_sig = np.zeros(n_t, dtype=float)
        else:
            amp_x = 260.0 * rng.lognormal(0.0, 0.20)
            amp_r = 0.44 * rng.lognormal(0.0, 0.20)
            # Independent per-band amplitude scatter avoids artificially high r_955
            amp_9 = amp_r * rng.lognormal(0.0, 0.14)
            amp_55 = 0.92 * amp_r * rng.lognormal(0.0, 0.14)
            onset_jit = rng.uniform(-0.20, 0.20)
            x_sig = _bin_average_1min(t_grid, lambda tt: amp_x * _xray_burst_10s(tt, onset_jit))
            f9_sig = _bin_average_1min(
                t_grid, lambda tt: amp_9 * _skew_pulse(tt, lag_9 + onset_jit, 1.0, 2.6)
            )
            f55_sig = _bin_average_1min(
                t_grid, lambda tt: amp_55 * _skew_pulse(tt, lag_55 + onset_jit, 1.1, 3.0)
            )

        if red_noise_phi > 0.0:
            nx = _ar1_noise(rng, n_v, noise_x, red_noise_phi)
            n9 = _ar1_noise(rng, n_v, noise_9, red_noise_phi)
            n55 = _ar1_noise(rng, n_v, noise_55, red_noise_phi)
        else:
            nx = rng.normal(0.0, noise_x, n_v)
            n9 = rng.normal(0.0, noise_9, n_v)
            n55 = rng.normal(0.0, noise_55, n_v)

        x_mat[b, valid] = base_x + x_sig[valid] + nx
        r9_mat[b, valid] = base_9 + f9_sig[valid] + n9
        r55_mat[b, valid] = base_55 + f55_sig[valid] + n55

    counts = np.sum(np.isfinite(r9_mat), axis=0).astype(int)
    out: dict[str, np.ndarray] = {
        "t_min": t_grid,
        "x_stack": np.nanmean(x_mat, axis=0),
        "x_err": np.nanstd(x_mat, axis=0, ddof=1) / np.sqrt(counts),
        "r9_stack": np.nanmean(r9_mat, axis=0),
        "r9_err": np.nanstd(r9_mat, axis=0, ddof=1) / np.sqrt(counts),
        "r55_stack": np.nanmean(r55_mat, axis=0),
        "r55_err": np.nanstd(r55_mat, axis=0, ddof=1) / np.sqrt(counts),
        "n_contributors": counts,
    }
    if compute_noiseless:
        out["noiseless_ccf_lags"] = _compute_noiseless_ccf_lags(true_lags_min)
    return out


def _run_zdcf_trio(stack: dict[str, np.ndarray], *, grid_size: int = 401) -> dict[str, object]:
    """Run Alexander ZDCF, exact Eq. (13) peak likelihood, and ICCF on all 3 band pairs."""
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
        pk = zdcf_peak_likelihood(z, lag_window=(-10.0, 10.0), grid_size=grid_size)
        ic = iccf_centroid(t, y1, t, y2, iccf_grid, threshold=0.8)
        out[key] = (z, pk, ic)
    return out


def _sample_truncated_normal(
    rng: np.random.Generator, mean: float, std: float, lo: float, hi: float, n: int
) -> tuple[np.ndarray, float]:
    """Exact inverse-CDF truncated Gaussian sampling on [lo, hi], returning (draws, rejected)."""
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    cdf_lo = 0.5 * (1.0 + erf((lo - mean) * inv_sqrt2 / std))
    cdf_hi = 0.5 * (1.0 + erf((hi - mean) * inv_sqrt2 / std))
    kept = float(cdf_hi - cdf_lo)
    u = rng.uniform(cdf_lo, cdf_hi, n)
    draws = mean + std * ndtri(np.clip(u, 1e-15, 1.0 - 1e-15))
    return draws, 1.0 - kept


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
    """Evaluate 4 separated scale-free slope likelihood controls before imposing Z prior."""
    s_grid = np.linspace(1.0, 42.0, 821)
    y_mod = s_grid[:, None] * ED_TABLE4_DXI_GHZ_INV[None, :]

    # 1) 3-pair split-normal
    ll_split = _split_normal_loglike(y_mod)
    p_split = np.exp(ll_split - np.max(ll_split))
    p_split /= np.trapezoid(p_split, s_grid)

    # 2) 3-pair symmetric Gaussian
    sig_sym = 0.5 * (ED_TABLE4_ERR_LO_MIN + ED_TABLE4_ERR_HI_MIN)
    ll_sym3 = -0.5 * np.sum(((y_mod - ED_TABLE4_LAG_MIN[None, :]) / sig_sym[None, :]) ** 2, axis=1)
    p_sym3 = np.exp(ll_sym3 - np.max(ll_sym3))
    p_sym3 /= np.trapezoid(p_sym3, s_grid)

    # 3) 2-pair (X->9, X->5.5) independent symmetric Gaussian (isolates pair-count change)
    ll_sym2_ind = -0.5 * np.sum(
        ((y_mod[:, :2] - ED_TABLE4_LAG_MIN[None, :2]) / sig_sym[None, :2]) ** 2, axis=1
    )
    p_sym2_ind = np.exp(ll_sym2_ind - np.max(ll_sym2_ind))
    p_sym2_ind /= np.trapezoid(p_sym2_ind, s_grid)

    # 4) 2-pair correlated symmetric Gaussian (rho = 0.5, isolates correlation)
    s1, s2 = sig_sym[0], sig_sym[1]
    cov = np.array([[s1 * s1, 0.5 * s1 * s2], [0.5 * s1 * s2, s2 * s2]], dtype=float)
    cov_inv = np.linalg.inv(cov)
    d2 = y_mod[:, :2] - ED_TABLE4_LAG_MIN[None, :2]
    ll_sym2_corr = -0.5 * np.einsum("ij,jk,ik->i", d2, cov_inv, d2)
    p_sym2_corr = np.exp(ll_sym2_corr - np.max(ll_sym2_corr))
    p_sym2_corr /= np.trapezoid(p_sym2_corr, s_grid)

    s_unweighted = float(
        np.dot(ED_TABLE4_DXI_GHZ_INV, ED_TABLE4_LAG_MIN)
        / np.dot(ED_TABLE4_DXI_GHZ_INV, ED_TABLE4_DXI_GHZ_INV)
    )
    return {
        "slope_grid": s_grid,
        "slope_pdf_split": p_split,
        "slope_pdf_sym3": p_sym3,
        "slope_pdf_sym2_indep": p_sym2_ind,
        "slope_pdf_sym2_corr": p_sym2_corr,
        "slope_unweighted": np.array(s_unweighted, dtype=float),
    }


def _deterministic_4d_marginal(
    n_grid_g: int,
    n_grid_s: int,
    *,
    doppler_flux_exp: float | None = None,
    kinetic_energy: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unified 4D deterministic quadrature over (Gamma, S, D, cos_theta) on exact MC support."""
    cos_min = np.cos(np.deg2rad(THETA_MAX_DEG))
    cos_max = np.cos(np.deg2rad(THETA_MIN_DEG))
    g_grid = np.linspace(GAMMA_MIN, GAMMA_MAX, n_grid_g)
    b_grid = beta_from_gamma(g_grid)

    # Gauss-Legendre quadrature nodes on exact truncated MC support
    sn_u, sw_u = np.polynomial.legendre.leggauss(n_grid_s)
    s_nodes = 0.5 * (S_MAX_MJY - S_MIN_MJY) * sn_u + 0.5 * (S_MAX_MJY + S_MIN_MJY)
    s_w = 0.5 * (S_MAX_MJY - S_MIN_MJY) * sw_u
    p_s = np.exp(-0.5 * ((s_nodes - S_B_MEAN_MJY) / S_B_STD_MJY) ** 2)
    w_s = (p_s * s_w) / np.sum(p_s * s_w)

    dn_u, dw_u = np.polynomial.legendre.leggauss(max(28, n_grid_s // 2))
    d_nodes = 0.5 * (DIST_MAX_KPC - DIST_MIN_KPC) * dn_u + 0.5 * (DIST_MAX_KPC + DIST_MIN_KPC)
    d_w = 0.5 * (DIST_MAX_KPC - DIST_MIN_KPC) * dw_u
    p_d = np.exp(-0.5 * ((d_nodes - DIST_MEAN_KPC) / DIST_STD_KPC) ** 2)
    w_d = (p_d * d_w) / np.sum(p_d * d_w)

    cn_u, cw_u = np.polynomial.legendre.leggauss(25)
    c_nodes = 0.5 * (cos_max - cos_min) * cn_u + 0.5 * (cos_max + cos_min)
    w_c = 0.5 * cw_u  # normalized uniform weights summing to 1
    th_nodes = np.arccos(c_nodes)

    z_sd = equipartition_jet_base(
        s_nodes[:, None], d_nodes[None, :], 2.6, kinetic_energy=kinetic_energy
    ).z_norm_cm_hz.ravel()
    w_sd = (w_s[:, None] * w_d[None, :]).ravel()
    a_26 = (2.6 + 6.0) / (2.0 * 2.6 + 13.0)

    post_g = np.zeros(n_grid_g, dtype=float)
    for gi, bi in enumerate(b_grid):
        if doppler_flux_exp is None:
            z_eff = z_sd[:, None]  # (n_sd, 1)
        else:
            delta_c = doppler_factor(bi, th_nodes, receding=False)
            # Z_obs(delta) = Z_static * delta^(1 - k * a_p)
            z_eff = z_sd[:, None] * (delta_c[None, :] ** (1.0 - doppler_flux_exp * a_26))
        sl = (z_eff / (60.0 * 1.0e9 * C_CGS)) * (1.0 / bi - c_nodes[None, :])
        ym = sl[:, :, None] * ED_TABLE4_DXI_GHZ_INV[None, None, :]
        resid = ym - ED_TABLE4_LAG_MIN[None, None, :]
        sig = np.where(
            resid >= 0.0, ED_TABLE4_ERR_HI_MIN[None, None, :], ED_TABLE4_ERR_LO_MIN[None, None, :]
        )
        ll = -0.5 * np.sum((resid / sig) ** 2, axis=-1)
        post_g[gi] = float(np.sum((w_sd[:, None] * w_c[None, :]) * np.exp(ll)))

    post_g /= np.trapezoid(post_g, g_grid)
    cdf_g = np.concatenate(([0.0], np.cumsum(0.5 * (post_g[:-1] + post_g[1:]) * np.diff(g_grid))))
    cdf_g /= cdf_g[-1]
    gq = np.interp([0.15, 0.50, 0.85], cdf_g, g_grid)
    bq = beta_from_gamma(gq)
    g_sum = np.array([gq[1], gq[1] - gq[0], gq[2] - gq[1]], dtype=float)
    b_sum = np.array([bq[1], bq[1] - bq[0], bq[2] - bq[1]], dtype=float)
    return g_grid, post_g, g_sum, b_sum


def _run_bayesian_inversions(
    rng: np.random.Generator, n_draws: int, n_grid_g: int, n_grid_s: int
) -> dict[str, np.ndarray]:
    """Run importance-sampled Bayesian speed inversions and unified 4D deterministic checks."""
    cos_min = np.cos(np.deg2rad(THETA_MAX_DEG))
    cos_max = np.cos(np.deg2rad(THETA_MIN_DEG))
    cos_th = rng.uniform(cos_min, cos_max, n_draws)
    theta_rad = np.arccos(cos_th)

    s_b, _ = _sample_truncated_normal(rng, S_B_MEAN_MJY, S_B_STD_MJY, S_MIN_MJY, S_MAX_MJY, n_draws)
    dist, _ = _sample_truncated_normal(
        rng, DIST_MEAN_KPC, DIST_STD_KPC, DIST_MIN_KPC, DIST_MAX_KPC, n_draws
    )
    nu_b, _ = _sample_truncated_normal(
        rng, NU_B_MEAN_HZ, NU_B_STD_HZ, NU_B_MIN_HZ, NU_B_MAX_HZ, n_draws
    )
    alpha_thin, broad_p_rej = _sample_truncated_normal(
        rng, ALPHA_THIN_MEAN, ALPHA_THIN_STD, ALPHA_THIN_MIN, ALPHA_THIN_MAX, n_draws
    )
    p_broad = 1.0 - 2.0 * alpha_thin
    p_fid = np.full(n_draws, 2.6, dtype=float)

    # Prior on Gamma: uniform on [GAMMA_MIN, GAMMA_MAX], sampled via u^2 proposal (weight = 2u)
    u_g = rng.uniform(0.0, 1.0, n_draws)
    gamma_flat = GAMMA_MIN + (GAMMA_MAX - GAMMA_MIN) * (u_g * u_g)
    w_prior_g = 2.0 * u_g
    beta_from_g = beta_from_gamma(gamma_flat)

    # Extended Gamma_max = 5.0 sample for upper-bound sensitivity check (M2)
    u_g5 = rng.uniform(0.0, 1.0, n_draws)
    gamma_flat5 = GAMMA_MIN + (5.0 - GAMMA_MIN) * (u_g5 * u_g5)
    w_prior_g5 = 2.0 * u_g5
    beta_from_g5 = beta_from_gamma(gamma_flat5)

    # Flat-in-beta prior on [0.02, 0.94] for Jacobian sensitivity check
    beta_flat = rng.uniform(0.02, 0.94, n_draws)
    w_prior_b = np.ones(n_draws, dtype=float)

    # Separated C1 models (H1 + M2 + L2)
    z_rl_p26 = equipartition_jet_base(s_b, dist, p_fid, kinetic_energy=False).z_norm_cm_hz
    z_rl_stat_kin = equipartition_jet_base(s_b, dist, p_fid, kinetic_energy=True).z_norm_cm_hz
    delta_app = doppler_factor(beta_from_g, theta_rad, receding=False)
    z_rl_dop_k2 = equipartition_jet_base(
        s_b, dist, p_fid, kinetic_energy=True, doppler=delta_app, doppler_flux_exp=2.0
    ).z_norm_cm_hz
    z_rl_dop_k3 = equipartition_jet_base(
        s_b, dist, p_fid, kinetic_energy=True, doppler=delta_app, doppler_flux_exp=3.0
    ).z_norm_cm_hz
    z_rl_kappa2 = equipartition_jet_base(
        s_b,
        dist,
        p_fid,
        kinetic_energy=True,
        doppler=delta_app,
        doppler_flux_exp=3.0,
        radius_to_axial_factor=2.0,
    ).z_norm_cm_hz
    z_rl_broad = equipartition_jet_base(s_b, dist, p_broad, kinetic_energy=False).z_norm_cm_hz
    a_26 = (2.6 + 6.0) / (2.0 * 2.6 + 13.0)
    z_prose_scaled = 7.8e21 * (s_b / 4.0) ** a_26 * (dist / 5.2) ** (2.0 * a_26)
    z_prose_fixed = np.full(n_draws, 7.8e21, dtype=float)

    def _eval_model(
        z_arr: np.ndarray,
        beta_arr: np.ndarray,
        w_prior: np.ndarray,
        *,
        q: float = 1.0,
        launch_offset_min: float = 0.0,
        like_mode: str = "split3",
    ) -> tuple[np.ndarray, float]:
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

        if like_mode == "split3":
            ll = _split_normal_loglike(y_mod)
        elif like_mode == "sym2_corr":
            sig_sym = 0.5 * (ED_TABLE4_ERR_LO_MIN + ED_TABLE4_ERR_HI_MIN)
            s1, s2 = sig_sym[0], sig_sym[1]
            cov = np.array([[s1 * s1, 0.5 * s1 * s2], [0.5 * s1 * s2, s2 * s2]], dtype=float)
            cov_inv = np.linalg.inv(cov)
            d2 = y_mod[:, :2] - ED_TABLE4_LAG_MIN[None, :2]
            ll = -0.5 * np.einsum("ij,jk,ik->i", d2, cov_inv, d2)
        else:
            raise ValueError(f"Unknown like_mode {like_mode!r}")

        w = w_prior * np.exp(ll - np.max(ll))
        w /= np.sum(w)
        ess = float(1.0 / np.sum(w * w))
        return w, ess

    w_p26, ess_p26 = _eval_model(z_rl_p26, beta_from_g, w_prior_g)
    w_skin, _ = _eval_model(z_rl_stat_kin, beta_from_g, w_prior_g)
    w_dk2, _ = _eval_model(z_rl_dop_k2, beta_from_g, w_prior_g)
    w_dk3, ess_dk3 = _eval_model(z_rl_dop_k3, beta_from_g, w_prior_g)
    w_kap2, _ = _eval_model(z_rl_kappa2, beta_from_g, w_prior_g)
    w_brd, ess_brd = _eval_model(z_rl_broad, beta_from_g, w_prior_g)
    w_prs_sc, ess_prs = _eval_model(z_prose_scaled, beta_from_g, w_prior_g)
    w_prs_fx, _ = _eval_model(z_prose_fixed, beta_from_g, w_prior_g)
    w_rk2, ess_rk2 = _eval_model(z_rl_p26, beta_from_g, w_prior_g, like_mode="sym2_corr")

    w_flatb, ess_flatb = _eval_model(z_rl_p26, beta_flat, w_prior_b)
    w_q095, _ = _eval_model(z_rl_p26, beta_from_g, w_prior_g, q=0.95)
    w_q105, _ = _eval_model(z_rl_p26, beta_from_g, w_prior_g, q=1.05)
    w_t05, _ = _eval_model(z_rl_p26, beta_from_g, w_prior_g, launch_offset_min=0.5)
    w_t10, _ = _eval_model(z_rl_p26, beta_from_g, w_prior_g, launch_offset_min=1.0)
    w_g5_st, _ = _eval_model(z_rl_p26, beta_from_g5, w_prior_g5)
    w_g5_rk2, _ = _eval_model(z_rl_p26, beta_from_g5, w_prior_g5, like_mode="sym2_corr")

    # Unified 4D deterministic quadrature for BOTH static p=2.6 AND Doppler k=3 kinetic (M3)
    g_grid, det_pdf_p26, det_g_p26, det_b_p26 = _deterministic_4d_marginal(
        n_grid_g, n_grid_s, doppler_flux_exp=None, kinetic_energy=False
    )
    _, det_pdf_dk3, det_g_dk3, det_b_dk3 = _deterministic_4d_marginal(
        n_grid_g, n_grid_s, doppler_flux_exp=3.0, kinetic_energy=True
    )

    # 1D beta histograms on [0.05, 0.90] + explicit omitted tail mass (L4)
    beta_edges = np.linspace(0.05, 0.90, 51)
    beta_centers = 0.5 * (beta_edges[:-1] + beta_edges[1:])
    db = float(beta_edges[1] - beta_edges[0])

    def _hist_and_tail(b_arr: np.ndarray, w_arr: np.ndarray) -> tuple[np.ndarray, float]:
        in_box = (b_arr >= beta_edges[0]) & (b_arr <= beta_edges[-1])
        tail = float(1.0 - np.sum(w_arr[in_box]))
        counts_w, _ = np.histogram(b_arr, bins=beta_edges, weights=w_arr)
        pdf = counts_w / db  # true probability density (integrates to 1 - tail)
        return pdf, tail

    hist_p26, tail_p26 = _hist_and_tail(beta_from_g, w_p26)
    hist_dk3, tail_dk3 = _hist_and_tail(beta_from_g, w_dk3)
    hist_brd, tail_brd = _hist_and_tail(beta_from_g, w_brd)
    hist_prs, tail_prs = _hist_and_tail(beta_from_g, w_prs_sc)

    # Credible slope quantiles: [2.5, 15, 50, 85, 97.5] (70% & 95% credible bands)
    dxi_curve = np.linspace(0.0, 0.20, 81)
    slope_p26 = (z_rl_p26 / (60.0 * 1.0e9 * C_CGS)) * (1.0 / beta_from_g - cos_th)
    slope_dk3 = (z_rl_dop_k3 / (60.0 * 1.0e9 * C_CGS)) * (1.0 / beta_from_g - cos_th)

    def _five_q(arr: np.ndarray, w: np.ndarray) -> np.ndarray:
        idx = np.argsort(arr)
        cw = np.cumsum(w[idx])
        cw /= cw[-1]
        return np.interp([0.025, 0.15, 0.50, 0.85, 0.975], cw, arr[idx])

    s_p26_q = _five_q(slope_p26, w_p26)
    s_dk3_q = _five_q(slope_dk3, w_dk3)

    # Tail probabilities P(Gamma > 2.2) across [static, dop_k3, rank2, tau10]
    tail_g_22 = np.array(
        [
            float(np.sum(w_p26[gamma_flat > 2.2])),
            float(np.sum(w_dk3[gamma_flat > 2.2])),
            float(np.sum(w_rk2[gamma_flat > 2.2])),
            float(np.sum(w_t10[gamma_flat > 2.2])),
        ],
        dtype=float,
    )

    return {
        "beta_hist_centers": beta_centers,
        "beta_pdf_rl_p26": hist_p26,
        "beta_pdf_rl_doppler": hist_dk3,
        "beta_pdf_rl_broad_p": hist_brd,
        "beta_pdf_prose_zbase": hist_prs,
        "beta_hist_tail_mass": np.array([tail_p26, tail_dk3, tail_brd, tail_prs], dtype=float),
        "broad_p_rejected_mass": np.array(broad_p_rej, dtype=float),
        "tail_prob_gamma_gt_2p2": tail_g_22,
        "det_gamma_grid": g_grid,
        "det_gamma_pdf_rl_p26": det_pdf_p26,
        "det_gamma_summary_rl_p26": det_g_p26,
        "det_beta_summary_rl_p26": det_b_p26,
        "det_gamma_pdf_rl_dop_k3": det_pdf_dk3,
        "det_gamma_summary_rl_dop_k3": det_g_dk3,
        "det_beta_summary_rl_dop_k3": det_b_dk3,
        "summary_beta_rl_p26": _summarize_weighted(beta_from_g, w_p26),
        "summary_gamma_rl_p26": _summarize_weighted(gamma_flat, w_p26),
        "summary_beta_rl_static_kin": _summarize_weighted(beta_from_g, w_skin),
        "summary_beta_rl_dop_k2": _summarize_weighted(beta_from_g, w_dk2),
        "summary_beta_rl_doppler": _summarize_weighted(beta_from_g, w_dk3),
        "summary_gamma_rl_doppler": _summarize_weighted(gamma_flat, w_dk3),
        "summary_beta_rl_broad_p": _summarize_weighted(beta_from_g, w_brd),
        "summary_gamma_rl_broad_p": _summarize_weighted(gamma_flat, w_brd),
        "summary_beta_prose_zbase": _summarize_weighted(beta_from_g, w_prs_sc),
        "summary_gamma_prose_zbase": _summarize_weighted(gamma_flat, w_prs_sc),
        "summary_beta_prose_fixed": _summarize_weighted(beta_from_g, w_prs_fx),
        "summary_beta_rank2": _summarize_weighted(beta_from_g, w_rk2),
        "summary_gamma_rank2": _summarize_weighted(gamma_flat, w_rk2),
        "summary_S_rl_p26": _summarize_weighted(s_b, w_p26),
        "summary_D_rl_p26": _summarize_weighted(dist, w_p26),
        "summary_nub_rl_p26": _summarize_weighted(nu_b / 1.0e13, w_p26),
        "summary_Z_rl_p26": _summarize_weighted(z_rl_p26 / 1.0e22, w_p26),
        "summary_Z_rl_doppler": _summarize_weighted(z_rl_dop_k3 / 1.0e22, w_dk3),
        "ess_models": np.array(
            [ess_p26, ess_dk3, ess_brd, ess_prs, ess_flatb, ess_rk2], dtype=float
        ),
        "dxi_curve": dxi_curve,
        "slope_quantiles_rl_p26": s_p26_q,
        "slope_quantiles_rl_doppler": s_dk3_q,
        "sens_beta_flat_beta": _summarize_weighted(beta_flat, w_flatb),
        "sens_beta_kappa2": _summarize_weighted(beta_from_g, w_kap2),
        "sens_beta_q095": _summarize_weighted(beta_from_g, w_q095),
        "sens_beta_q105": _summarize_weighted(beta_from_g, w_q105),
        "sens_beta_tau0_05": _summarize_weighted(beta_from_g, w_t05),
        "sens_beta_tau0_10": _summarize_weighted(beta_from_g, w_t10),
        "sens_beta_gmax5_static": _summarize_weighted(beta_from_g5, w_g5_st),
        "sens_beta_gmax5_rank2": _summarize_weighted(beta_from_g5, w_g5_rk2),
    }


def _compute_degeneracy_energetics_and_literature(s_ctrl_min_ghz: float) -> dict[str, np.ndarray]:
    """Compute (beta, theta) degeneracy, counter-jet test, energetics, and verified literature."""
    theta_deg = np.linspace(5.0, 85.0, 81)
    beta_grid = np.linspace(0.05, 0.90, 86)
    th_rad = np.deg2rad(theta_deg)
    flux_ratio_map = two_sided_flux_ratio(beta_grid[:, None], th_rad[None, :], alpha=0.0)

    z_rl = float(equipartition_jet_base(4.0, 5.2, 2.6).z_norm_cm_hz)
    z_pr = 7.8e21
    inv_b_rl = (s_ctrl_min_ghz * 60.0 * 1.0e9 * C_CGS / z_rl) + np.cos(th_rad)
    inv_b_pr = (s_ctrl_min_ghz * 60.0 * 1.0e9 * C_CGS / z_pr) + np.cos(th_rad)

    d_app = doppler_factor(0.38, th_rad, receding=False)
    d_rec = doppler_factor(0.38, th_rad, receding=True)
    t_app = jet_frequency_lag(NU_9_HZ, NU_55_HZ, d_app * z_rl, 0.38, th_rad, receding=False)
    t_rec = jet_frequency_lag(NU_9_HZ, NU_55_HZ, d_rec * z_rl, 0.38, th_rad, receding=True)
    counterjet_max_rel_diff = float(np.max(np.abs(t_app - t_rec) / np.abs(t_app)))

    rise_times_s = np.array([60.0, 90.0, 120.0, 180.0, 240.0], dtype=float)
    fe = flare_brightness_and_equipartition(0.4, 5.5, 5.2, rise_times_s, eta_pe=2.0)

    # Verified literature jet/ejecta/signal speeds (H4 fix; traceable to primary tables)
    # 0: 4U 1728-34 (NS compact jet, Russell+24): 0.38 +0.11 -0.08
    # 1: Cyg X-1 (BH compact jet, Tetarenko+19, arXiv:1901.03751): 0.92 +0.03 -0.06
    # 2: MAXI J1820+070 (BH compact jet, Tetarenko+21, arXiv:2103.09318): Gamma=6.81 +1.06 -1.15
    # 3: GX 339-4 (BH compact jet, Casella+10, arXiv:1002.1233): Gamma > 2 -> beta > 0.8660
    # 4: V404 Cyg (BH discrete ejecta #6, Tetarenko+17 Table 2): 0.606 +/- 0.010
    # 5: Sco X-1 (NS radio lobes, Fomalont+01): 0.45 +/- 0.03
    # 6: Cir X-1 (NS energy-transfer signal, Fender+04): beta_app > 15 -> beta_signal > 0.997785
    maxi_gamma = np.array([5.66, 6.81, 7.87], dtype=float)
    maxi_beta = beta_from_gamma(maxi_gamma)
    gx_beta_min = float(beta_from_gamma(2.0))
    cir_beta_app_min = 15.0
    cir_beta_min = float(cir_beta_app_min / np.sqrt(1.0 + cir_beta_app_min**2))

    lit_beta_mid = np.array(
        [0.38, 0.92, maxi_beta[1], gx_beta_min, 0.606, 0.45, cir_beta_min], dtype=float
    )
    lit_beta_lo = np.array(
        [0.08, 0.06, maxi_beta[1] - maxi_beta[0], 0.0, 0.010, 0.03, 0.0], dtype=float
    )
    lit_beta_hi = np.array(
        [
            0.11,
            0.03,
            maxi_beta[2] - maxi_beta[1],
            1.0 - gx_beta_min,
            0.010,
            0.03,
            1.0 - cir_beta_min,
        ],
        dtype=float,
    )
    lit_is_lower_limit = np.array([0, 0, 0, 1, 0, 0, 1], dtype=np.int8)
    # Classes: 0=NS compact jet, 1=BH compact jet, 2=Discrete ejecta/lobe, 3=Signal speed
    lit_class_id = np.array([0, 1, 1, 1, 2, 2, 3], dtype=np.int8)

    return {
        "deg_slope_ctrl_min_ghz": np.array(s_ctrl_min_ghz, dtype=float),
        "deg_theta_deg": theta_deg,
        "deg_beta_grid": beta_grid,
        "deg_flux_ratio_map": flux_ratio_map,
        "deg_beta_curve_rl": 1.0 / inv_b_rl,
        "deg_beta_curve_prose": 1.0 / inv_b_pr,
        "counterjet_max_rel_diff": np.array(counterjet_max_rel_diff, dtype=float),
        "flare_rise_times_s": rise_times_s,
        "flare_tb_k": fe.brightness_temp_k,
        "flare_rmin_cm": fe.r_min_ic_cm,
        "flare_emin_erg": fe.e_min_erg,
        "flare_pmin_erg_s": fe.p_min_erg_s,
        "flare_beq_g": fe.b_eq_g,
        "lit_maxi_gamma": maxi_gamma,
        "lit_beta_mid": lit_beta_mid,
        "lit_beta_lo": lit_beta_lo,
        "lit_beta_hi": lit_beta_hi,
        "lit_is_lower_limit": lit_is_lower_limit,
        "lit_class_id": lit_class_id,
    }


def run_reproduction(out_dir: Path, scale: str = "default", seed: int = 20240318) -> Path:
    """Execute full cold reproduction using independent SeedSequence streams."""
    if scale not in SCALES:
        raise ValueError(f"Unknown scale {scale!r}; expected one of {tuple(SCALES)}.")
    cfg = SCALES[scale]
    t0 = time.perf_counter()
    ss = np.random.SeedSequence(seed)
    s_stack, s_mc, s_null_w, s_null_r, s_bayes = ss.spawn(5)
    rng_stack = np.random.default_rng(s_stack)
    rng_mc = np.random.default_rng(s_mc)
    rng_null_w = np.random.default_rng(s_null_w)
    rng_null_r = np.random.default_rng(s_null_r)
    rng_bayes = np.random.default_rng(s_bayes)

    # 1. Synthetic 10-burst stack + exact Eq. (13) ZDCF/ICCF + null distributions + MC ensemble
    stack = _simulate_ten_burst_stack(
        rng_stack, true_lags_min=(2.5, 3.5), null_control=False, compute_noiseless=True
    )
    trio = _run_zdcf_trio(stack, grid_size=601)
    null_stack = _simulate_ten_burst_stack(
        rng_null_w, true_lags_min=(2.5, 3.5), null_control=True, compute_noiseless=False
    )
    null_trio = _run_zdcf_trio(null_stack, grid_size=201)

    # Empirical null distributions (white Gaussian + AR(1) red noise phi=0.5) for max |r| (M5)
    n_null = int(cfg["n_null"])
    null_w_max = np.empty((n_null, 3), dtype=float)
    null_r_max = np.empty((n_null, 3), dtype=float)
    for ni in range(n_null):
        st_w = _simulate_ten_burst_stack(
            rng_null_w, null_control=True, red_noise_phi=0.0, compute_noiseless=False
        )
        st_r = _simulate_ten_burst_stack(
            rng_null_r, null_control=True, red_noise_phi=0.5, compute_noiseless=False
        )
        for j, (ka, kb) in enumerate(
            (("x_stack", "r9_stack"), ("x_stack", "r55_stack"), ("r9_stack", "r55_stack"))
        ):
            zw = zdcf(
                st_w["t_min"],
                st_w[ka],
                st_w["t_min"],
                st_w[kb],
                min_pairs=11,
                eps_lag=0.25,
                lag_range=(-15.0, 15.0),
            )
            zr = zdcf(
                st_r["t_min"],
                st_r[ka],
                st_r["t_min"],
                st_r[kb],
                min_pairs=11,
                eps_lag=0.25,
                lag_range=(-15.0, 15.0),
            )
            null_w_max[ni, j] = float(np.nanmax(np.abs(zw.r)))
            null_r_max[ni, j] = float(np.nanmax(np.abs(zr.r)))

    n_mc = int(cfg["n_mc"])
    mc_peaks = np.empty((n_mc, 3), dtype=float)
    mc_err_lo = np.empty((n_mc, 3), dtype=float)
    mc_err_hi = np.empty((n_mc, 3), dtype=float)
    mc_cov_inj = np.empty((n_mc, 3), dtype=np.int8)
    mc_cov_nl = np.empty((n_mc, 3), dtype=np.int8)
    mc_iccf = np.empty((n_mc, 3), dtype=float)
    truth_inj = np.array([2.5, 3.5, 1.0], dtype=float)
    truth_nl = stack["noiseless_ccf_lags"]
    for m in range(n_mc):
        st_m = _simulate_ten_burst_stack(
            rng_mc, true_lags_min=(2.5, 3.5), null_control=False, compute_noiseless=False
        )
        tr_m = _run_zdcf_trio(st_m, grid_size=301)
        for j, k in enumerate(("x9", "x55", "r955")):
            _, pk_m, ic_m = tr_m[k]
            mc_peaks[m, j] = pk_m.peak_lag
            mc_err_lo[m, j] = pk_m.err_minus
            mc_err_hi[m, j] = pk_m.err_plus
            lo_b = pk_m.peak_lag - pk_m.err_minus
            hi_b = pk_m.peak_lag + pk_m.err_plus
            mc_cov_inj[m, j] = int(lo_b <= truth_inj[j] <= hi_b)
            mc_cov_nl[m, j] = int(lo_b <= truth_nl[j] <= hi_b)
            mc_iccf[m, j] = ic_m.centroid_lag

    mc_closure = mc_peaks[:, 1] - mc_peaks[:, 0] - mc_peaks[:, 2]
    mc_closure_rms = float(np.sqrt(np.mean(mc_closure**2)))
    mc_cov_mat = np.cov(mc_peaks, rowvar=False)

    # 2. Slope-only controls & Bayesian speed posteriors
    slope_ctrl = _slope_likelihood_controls()
    bayes = _run_bayesian_inversions(rng_bayes, cfg["n_draws"], cfg["n_grid_g"], cfg["n_grid_s"])

    # 3. Physical degeneracies (exact stored Doppler median slope), energetics & literature
    s_ctrl = float(bayes["slope_quantiles_rl_doppler"][2])
    degen = _compute_degeneracy_energetics_and_literature(s_ctrl)

    bundle: dict[str, np.ndarray] = {
        "seed": np.array(seed, dtype=np.int64),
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
        "syn_injected_peak_lags": truth_inj,
        "syn_noiseless_ccf_lags": truth_nl,
        "null_white_max_r_q95": np.quantile(null_w_max, 0.95, axis=0),
        "null_white_max_r_q99": np.quantile(null_w_max, 0.99, axis=0),
        "null_red_max_r_q95": np.quantile(null_r_max, 0.95, axis=0),
        "null_red_max_r_q99": np.quantile(null_r_max, 0.99, axis=0),
        "mc_zdcf_peaks": mc_peaks,
        "mc_zdcf_err_lo": mc_err_lo,
        "mc_zdcf_err_hi": mc_err_hi,
        "mc_zdcf_covered_inj": mc_cov_inj,
        "mc_zdcf_covered_nl": mc_cov_nl,
        "mc_iccf_centroids": mc_iccf,
        "mc_closure_residual": mc_closure,
        "mc_closure_rms": np.array(mc_closure_rms, dtype=float),
        "mc_zdcf_cov": mc_cov_mat,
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
        bundle[f"zdcf_{k}_peak"] = np.array(
            [pk.peak_lag, pk.err_minus, pk.err_plus, pk.enclosed_probability], dtype=float
        )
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
    b_dk3 = data["summary_beta_rl_doppler"]
    b_dk2 = data["summary_beta_rl_dop_k2"]
    b_prs = data["summary_beta_prose_zbase"]
    print(
        f"[{args.scale}] Saved {out_path} in {float(data['runtime_seconds']):.2f}s | "
        f"beta(static)={b_rl[0]:.3f} | beta(Dop k=2)={b_dk2[0]:.3f} | "
        f"beta(Dop k=3)={b_dk3[0]:.3f} | beta(prose)={b_prs[0]:.3f}"
    )


if __name__ == "__main__":
    main()
