"""Population recovery statistics, Poisson-binomial CL_s, mixture likelihoods & reflected KDE.

Implements exact population-counting and parameter-comparison inference primitives used in
multi-messenger source-population searches (e.g. Sanchez Zaballa et al. 2026, arXiv:2612.39446,
Eqs. 7-12 and Sect. 4.4):

- Ordered-rank binomial test for collective catalog excesses + uniform-null trial calibration.
- Jeffreys-prior Beta(k + 1/2, M - k + 1/2) finite-MC uncertainty propagation.
- Unconditional zero-event probability weighting: p_uncond = e^-mu p_bkg + (1 - e^-mu) p_cond.
- Exact Poisson-binomial detection-count PMF/CDF (via `scipy.stats.poisson_binom`) and
  modified frequentist CL_s = P(N <= D | H_1) / P(N <= D | H_0).
- Log-space (`logsumexp`) Monte Carlo marginalized Bernoulli mixture log-likelihood on the
  simplex sum(f_sigma) = 1, analytic independent-Beta cross-check, and profile upper limits.
- TS-weighted 2D boundary-reflected kernel density estimation (Jones 1993, 9-tile mirror
  reflection on [x_min, x_max] x [y_min, y_max]) and exact Highest-Density Region (HDR)
  contour thresholds & two-sided Gaussian significances.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from scipy.special import erfinv, logsumexp
from scipy.stats import beta as beta_dist
from scipy.stats import binom, gaussian_kde, norm, poisson_binom

FloatArray = NDArray[np.float64]


def ordered_binomial_test(
    p_values: ArrayLike, n_total: int | None = None
) -> dict[str, FloatArray | int | float]:
    """Compute ordered-rank binomial probabilities p_binom(k) = P(X >= k | N, p_(k)) (Eq. 7).

    Parameters
    ----------
    p_values : array-like
        Local pre-trial p-values (may be a partial top-k subset if `n_total` is provided).
    n_total : int, optional
        Total catalog size N (defaults to len(p_values)).
    """
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or p.size == 0 or np.any((p < 0.0) | (p > 1.0)) or not np.all(np.isfinite(p)):
        raise ValueError("p_values must be a non-empty 1D array in [0, 1].")
    n = int(p.size if n_total is None else n_total)
    if n < p.size:
        raise ValueError("n_total must be >= len(p_values).")

    p_sorted = np.sort(p)
    ranks = np.arange(1, p_sorted.size + 1, dtype=int)
    p_binom = binom.sf(ranks - 1, n, p_sorted)
    idx_min = int(np.argmin(p_binom))
    return {
        "p_sorted": p_sorted,
        "ranks": ranks,
        "p_binom": p_binom,
        "k_star": int(ranks[idx_min]),
        "p_binom_min": float(p_binom[idx_min]),
    }


def calibrate_binomial_post_trial(
    p_binom_min: float, n_sources: int, n_mc: int = 5000, seed: int = 0
) -> tuple[float, float]:
    """Calibrate post-trial p-value and one-sided Gaussian sigma against uniform null trials."""
    if not 0.0 <= p_binom_min <= 1.0 or n_sources < 1 or n_mc < 1:
        raise ValueError("Invalid inputs for binomial post-trial calibration.")
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, n_sources + 1, dtype=int)
    # Process in memory-safe chunks
    n_le = 0
    chunk = min(n_mc, 2000)
    done = 0
    while done < n_mc:
        m = min(chunk, n_mc - done)
        u = np.sort(rng.uniform(0.0, 1.0, size=(m, n_sources)), axis=1)
        pb = binom.sf(ranks[None, :] - 1, n_sources, u)
        mins = np.min(pb, axis=1)
        n_le += int(np.count_nonzero(mins <= p_binom_min))
        done += m
    p_post = n_le / n_mc
    sigma_one_sided = (
        float(norm.isf(p_post)) if 0.0 < p_post < 1.0 else (np.inf if p_post == 0 else 0.0)
    )
    return float(p_post), sigma_one_sided


def jeffreys_beta_posterior_mean(k_detected: ArrayLike, n_trials: ArrayLike) -> FloatArray:
    """Analytical posterior mean (k + 0.5) / (M + 1) of Jeffreys Beta(k + 1/2, M - k + 1/2)."""
    k = np.asarray(k_detected, dtype=float)
    m = np.asarray(n_trials, dtype=float)
    if np.any(m <= 0) or np.any(k < 0) or np.any(k > m):
        raise ValueError("Require 0 <= k_detected <= n_trials and n_trials > 0.")
    return (k + 0.5) / (m + 1.0)


def jeffreys_beta_samples(
    k_detected: ArrayLike, n_trials: ArrayLike, n_mc: int, rng: np.random.Generator
) -> FloatArray:
    """Draw `n_mc` Monte Carlo samples from Beta(k + 1/2, M - k + 1/2) (Eq. 8).

    Returns array of shape `(n_mc, *np.shape(k_detected))`.
    """
    k = np.asarray(k_detected, dtype=float)
    m = np.asarray(n_trials, dtype=float)
    if np.any(m <= 0) or np.any(k < 0) or np.any(k > m) or n_mc < 1:
        raise ValueError("Invalid arguments for Jeffreys Beta sampling.")
    a = k + 0.5
    b = m - k + 0.5
    return beta_dist.rvs(a, b, size=(n_mc, *a.shape), random_state=rng)


def unconditional_recovery_probability(
    p_cond: ArrayLike, p_bkg: ArrayLike, mu_signal: ArrayLike
) -> FloatArray:
    """Correct >=1-event conditioned probability to unconditional Poisson expectation (Eq. 9).

    p_uncond = exp(-mu) * p_bkg + (1 - exp(-mu)) * p_cond.
    """
    pc = np.asarray(p_cond, dtype=float)
    pb = np.asarray(p_bkg, dtype=float)
    mu = np.asarray(mu_signal, dtype=float)
    if np.any(mu < 0.0):
        raise ValueError("mu_signal must be non-negative.")
    p0 = np.exp(-mu)
    return p0 * pb + (-np.expm1(-mu)) * pc


def poisson_binomial_distribution(
    probs: ArrayLike, n_max: int | None = None
) -> tuple[NDArray[np.intp], FloatArray, FloatArray]:
    """Exact Poisson-binomial PMF and CDF via `scipy.stats.poisson_binom`.

    Returns `(k_grid, pmf, cdf)` for k = 0, ..., n_max.
    """
    p = np.asarray(probs, dtype=float)
    if p.ndim != 1 or p.size == 0 or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("probs must be a 1D array of probabilities in [0, 1].")
    dist = poisson_binom(p)
    top = int(p.size if n_max is None else min(n_max, p.size))
    k_grid = np.arange(0, top + 1, dtype=int)
    pmf = np.asarray(dist.pmf(k_grid), dtype=float)
    cdf = np.asarray(dist.cdf(k_grid), dtype=float)
    return k_grid, pmf, cdf


def cls_exclusion(p_le_obs_model: float, p_le_obs_bkg: float) -> float:
    """Modified frequentist CL_s = P(N <= D | H_1) / P(N <= D | H_0) (Read 2002)."""
    if p_le_obs_bkg <= 0.0:
        raise ValueError("p_le_obs_bkg must be strictly positive.")
    return float(p_le_obs_model / p_le_obs_bkg)


def marginalized_mixture_log_likelihood(
    weights_f: ArrayLike,
    detected_mask: ArrayLike,
    p_samples_mc: FloatArray,
) -> float:
    """Monte Carlo marginalized Bernoulli mixture log-likelihood (Eqs. 10-12).

    Parameters
    ----------
    weights_f : array-like, shape (n_models,)
        Non-negative mixture fractions summing to 1.
    detected_mask : array-like of bool/int, shape (n_sources,)
        Observed detection indicator D_i in {0, 1}.
    p_samples_mc : ndarray, shape (n_mc, n_sources, n_models)
        Independent Beta draws p_{i,sigma}^{(r)}.
    """
    f = np.asarray(weights_f, dtype=float)
    d = np.asarray(detected_mask, dtype=float)
    if (
        p_samples_mc.ndim != 3
        or f.shape != (p_samples_mc.shape[2],)
        or d.shape != (p_samples_mc.shape[1],)
    ):
        raise ValueError("Shape mismatch in marginalized_mixture_log_likelihood.")
    # q_r[r, i] = sum_sigma f_sigma * p_{i,sigma}^r
    q = np.tensordot(p_samples_mc, f, axes=([2], [0]))  # shape (n_mc, n_sources)
    q = np.clip(q, 1e-15, 1.0 - 1e-15)
    log_l_r = np.sum(d[None, :] * np.log(q) + (1.0 - d[None, :]) * np.log1p(-q), axis=1)
    return float(logsumexp(log_l_r) - math.log(log_l_r.size))


def analytic_mixture_log_likelihood(
    weights_f: ArrayLike,
    detected_mask: ArrayLike,
    p_mean: FloatArray,
) -> float:
    """Exact analytic marginalized Bernoulli mixture log-likelihood for independent sources.

    When per-source p_{i,sigma} are mutually independent across sources i = 1..N, the
    expectation factorizes into prod_i E[q_i]^{D_i} (1 - E[q_i])^{1-D_i}.
    """
    f = np.asarray(weights_f, dtype=float)
    d = np.asarray(detected_mask, dtype=float)
    q_bar = np.clip(p_mean @ f, 1e-15, 1.0 - 1e-15)
    return float(np.sum(d * np.log(q_bar) + (1.0 - d) * np.log1p(-q_bar)))


def marginalized_mixture_log_likelihood_chunked(
    weights_f: ArrayLike,
    detected_mask: ArrayLike,
    k_detected: ArrayLike,
    n_trials: ArrayLike,
    n_mc: int,
    rng: np.random.Generator,
    *,
    k_bkg: ArrayLike | None = None,
    n_trials_bkg: int | None = None,
    mu_signal: ArrayLike | None = None,
    chunk_size: int = 10_000,
) -> float:
    """Memory-bounded chunked Monte Carlo marginalized Bernoulli mixture log-likelihood.

    Streams Jeffreys Beta draws in chunks of `chunk_size` (typically < 30 MiB even for
    N_MC = 100,000 across 82 sources x 4 models) and aggregates exact log-mean-exp via
    `scipy.special.logsumexp`. Supports optional Eq. (9) unconditional correction when
    `k_bkg`, `n_trials_bkg`, and `mu_signal` are supplied.
    """
    f = np.asarray(weights_f, dtype=float)
    d = np.asarray(detected_mask, dtype=float)
    k = np.asarray(k_detected, dtype=float)
    m = np.asarray(n_trials, dtype=float)
    if n_mc < 1 or chunk_size < 1:
        raise ValueError("n_mc and chunk_size must be >= 1.")

    uncond = k_bkg is not None and n_trials_bkg is not None and mu_signal is not None
    if uncond:
        kb = np.asarray(k_bkg, dtype=float)
        mb = float(n_trials_bkg)
        mu = np.asarray(mu_signal, dtype=float)
    chunk_lse = []
    done = 0
    while done < n_mc:
        bs = min(chunk_size, n_mc - done)
        p_sig = jeffreys_beta_samples(k, m, bs, rng)
        if uncond:
            p_b = jeffreys_beta_samples(kb, mb, bs, rng)
            p_eff = unconditional_recovery_probability(p_sig, p_b[:, :, None], mu[None, :, :])
        else:
            p_eff = p_sig
        q = np.clip(np.tensordot(p_eff, f, axes=([2], [0])), 1e-15, 1.0 - 1e-15)
        log_l_r = np.sum(d[None, :] * np.log(q) + (1.0 - d[None, :]) * np.log1p(-q), axis=1)
        chunk_lse.append(float(logsumexp(log_l_r)))
        done += bs
    return float(logsumexp(chunk_lse) - math.log(n_mc))


def fit_mixture_mle_and_profile(
    detected_mask: ArrayLike,
    p_mean_or_samples: FloatArray,
    grid_points: int = 21,
) -> dict[str, FloatArray | float]:
    """Find exact simplex MLE for f_sigma and profile log-likelihood curves for each component.

    For mutually independent per-source recovery probabilities, the marginalized Bernoulli
    likelihood factorizes identically onto the posterior means `p_mean` (shape
    `(n_sources, n_models)`). Accepts either `p_mean` (2D) directly or MC samples (3D, taking
    the sample mean for exact optimization). Computes profile likelihood curves and Wilks
    1-sigma (Delta 2 ln L = 1) / 2-sigma (Delta 2 ln L = 4) upper limits (note: on the
    simplex boundary, Wilks' chi^2_1 is an approximate threshold matching arXiv:2612.39446).
    """
    arr = np.asarray(p_mean_or_samples, dtype=float)
    if arr.ndim == 3:
        p_mean = np.mean(arr, axis=0)
    elif arr.ndim == 2:
        p_mean = arr
    else:
        raise ValueError("p_mean_or_samples must be 2D (n_sources, n_models) or 3D MC samples.")

    n_models = p_mean.shape[1]
    d = np.asarray(detected_mask, dtype=float)

    def _softmax_simplex(u: FloatArray) -> FloatArray:
        z = np.concatenate([[0.0], u])
        z = z - np.max(z)
        ex = np.exp(z)
        return ex / np.sum(ex)

    # Global MLE over vertices + interior on the exact analytic marginalized log-likelihood
    best_ll = -np.inf
    best_f = np.eye(n_models)[0]
    for corner in range(n_models):
        f_try = np.zeros(n_models)
        f_try[corner] = 1.0
        ll_try = analytic_mixture_log_likelihood(f_try, d, p_mean)
        if ll_try > best_ll:
            best_ll = ll_try
            best_f = f_try.copy()

    res_a = minimize(
        lambda u: -analytic_mixture_log_likelihood(_softmax_simplex(u), d, p_mean),
        x0=np.zeros(n_models - 1),
        method="BFGS",
    )
    f_int = _softmax_simplex(res_a.x)
    ll_int = analytic_mixture_log_likelihood(f_int, d, p_mean)
    if ll_int > best_ll:
        best_ll = ll_int
        best_f = f_int

    f_grid = np.linspace(0.0, 1.0, grid_points)
    profile_ll = np.full((n_models, grid_points), -np.inf, dtype=float)
    ul_1sigma = np.ones(n_models, dtype=float)
    ul_2sigma = np.ones(n_models, dtype=float)

    for m in range(n_models):
        others = [j for j in range(n_models) if j != m]
        for gi, fm in enumerate(f_grid):
            rem = 1.0 - float(fm)
            if rem <= 1e-12:
                f_vec = np.zeros(n_models)
                f_vec[m] = 1.0
                profile_ll[m, gi] = analytic_mixture_log_likelihood(f_vec, d, p_mean)
                continue
            best_val = -np.inf
            for j in others:
                f_vec = np.zeros(n_models)
                f_vec[m] = float(fm)
                f_vec[j] = rem
                val = analytic_mixture_log_likelihood(f_vec, d, p_mean)
                if val > best_val:
                    best_val = val
            if len(others) >= 2:

                def _sub_f(u_sub: FloatArray) -> FloatArray:
                    w_sub = _softmax_simplex(u_sub) * rem
                    fv = np.zeros(n_models)
                    fv[m] = float(fm)
                    for idx_o, o in enumerate(others):
                        fv[o] = w_sub[idx_o]
                    return fv

                r_sub = minimize(
                    lambda u: -analytic_mixture_log_likelihood(_sub_f(u), d, p_mean),
                    x0=np.zeros(len(others) - 1),
                    method="BFGS",
                )
                val_int = analytic_mixture_log_likelihood(_sub_f(r_sub.x), d, p_mean)
                if val_int > best_val:
                    best_val = val_int
            profile_ll[m, gi] = best_val

        delta_2ll = np.maximum(0.0, 2.0 * (best_ll - profile_ll[m]))
        for thresh, out_arr in ((1.0, ul_1sigma), (4.0, ul_2sigma)):
            above = np.where((f_grid >= best_f[m] - 1e-12) & (delta_2ll >= thresh))[0]
            if above.size > 0:
                idx = int(above[0])
                if idx == 0:
                    out_arr[m] = float(f_grid[0])
                else:
                    y0, y1 = delta_2ll[idx - 1], delta_2ll[idx]
                    frac = (thresh - y0) / (y1 - y0) if y1 > y0 else 0.0
                    out_arr[m] = float(f_grid[idx - 1] + frac * (f_grid[idx] - f_grid[idx - 1]))
            else:
                out_arr[m] = 1.0

    return {
        "best_f": best_f,
        "max_log_l": float(best_ll),
        "f_grid": f_grid,
        "profile_log_l": profile_ll,
        "ul_1sigma": ul_1sigma,
        "ul_2sigma": ul_2sigma,
    }


def reflected_kde_2d(
    x: ArrayLike,
    y: ArrayLike,
    bounds: tuple[tuple[float, float], tuple[float, float]],
    weights: ArrayLike | None = None,
    grid_shape: tuple[int, int] = (100, 100),
    bw_method: str | float | None = "scott",
) -> dict[str, FloatArray | float]:
    """TS-weighted 2D boundary-reflected KDE on [x_lo, x_hi] x [y_lo, y_hi] (Jones 1993).

    Reflects every sample across all 4 box edges and 4 corners (9-tile mirror padding) in
    normalized unit-box coordinates before fitting `scipy.stats.gaussian_kde`, then evaluates
    on the interior grid and renormalizes so int_box p(x, y) dx dy == 1.
    """
    xv = np.asarray(x, dtype=float)
    yv = np.asarray(y, dtype=float)
    if xv.ndim != 1 or yv.shape != xv.shape or xv.size < 3:
        raise ValueError("x and y must be 1D arrays of equal length >= 3.")
    (x_lo, x_hi), (y_lo, y_hi) = bounds
    if not (x_lo < x_hi and y_lo < y_hi):
        raise ValueError("Invalid bounds.")

    w = np.ones_like(xv) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != xv.shape or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
        raise ValueError("weights must be non-negative with positive sum.")

    # Map to [0, 1]^2 and fit bandwidth strictly on the unreflected interior samples so
    # mirror copies never inflate Scott/Silverman covariance.
    u = np.clip((xv - x_lo) / (x_hi - x_lo), 0.0, 1.0)
    v = np.clip((yv - y_lo) / (y_hi - y_lo), 0.0, 1.0)

    pts_orig = np.vstack([u, v])
    if np.std(u) < 1e-6:
        pts_orig[0] += np.linspace(-1e-3, 1e-3, pts_orig.shape[1])
    if np.std(v) < 1e-6:
        pts_orig[1] += np.linspace(-1e-3, 1e-3, pts_orig.shape[1])

    kde_orig = gaussian_kde(pts_orig, bw_method=bw_method, weights=w)
    nx, ny = grid_shape
    x_grid = np.linspace(x_lo, x_hi, nx)
    y_grid = np.linspace(y_lo, y_hi, ny)
    u_grid = (x_grid - x_lo) / (x_hi - x_lo)
    v_grid = (y_grid - y_lo) / (y_hi - y_lo)
    ug, vg = np.meshgrid(u_grid, v_grid, indexing="ij")

    # Sum 9-tile mirror evaluations (zero-flux Neumann walls at u, v in {0, 1})
    dens = np.zeros((nx, ny), dtype=float)
    for u_eval in (ug, -ug, 2.0 - ug):
        for v_eval in (vg, -vg, 2.0 - vg):
            dens += kde_orig(np.vstack([u_eval.ravel(), v_eval.ravel()])).reshape(nx, ny)
    dens = np.maximum(dens, 0.0)

    # Normalize integral over physical [x_lo, x_hi] x [y_lo, y_hi] to unity via 2D trapezoid
    integral = float(np.trapezoid(np.trapezoid(dens, y_grid, axis=1), x_grid, axis=0))
    if integral > 0.0:
        dens /= integral

    marg_x = np.trapezoid(dens, y_grid, axis=1)
    marg_y = np.trapezoid(dens, x_grid, axis=0)
    return {
        "x_grid": x_grid,
        "y_grid": y_grid,
        "density": dens,
        "marginal_x": marg_x,
        "marginal_y": marg_y,
        "integral": float(np.trapezoid(marg_x, x_grid)),
    }


def hdr_contour_levels(
    density: FloatArray,
    x_grid: FloatArray,
    y_grid: FloatArray,
    masses: tuple[float, ...] = (0.68268949, 0.95449974),
) -> list[float]:
    """Compute density thresholds enclosing each requested Highest-Density Region mass."""
    dx = np.gradient(x_grid)
    dy = np.gradient(y_grid)
    cell_mass = density * dx[:, None] * dy[None, :]
    total = float(np.sum(cell_mass))
    if total <= 0.0:
        return [0.0 for _ in masses]
    flat_d = density.ravel()
    flat_m = (cell_mass / total).ravel()
    order = np.argsort(flat_d)[::-1]
    cum_m = np.cumsum(flat_m[order])
    levels = []
    for target in masses:
        idx = int(np.searchsorted(cum_m, target))
        idx = min(idx, flat_d.size - 1)
        levels.append(float(flat_d[order[idx]]))
    return levels


def hdr_point_significance(
    density: FloatArray,
    x_grid: FloatArray,
    y_grid: FloatArray,
    x_obs: float,
    y_obs: float,
) -> tuple[float, float]:
    """Enclosed HDR probability mass at (x_obs, y_obs) and two-sided Gaussian sigma.

    Returns (enclosed_mass, sigma_two_sided), where sigma = sqrt(2) * erfinv(enclosed_mass).
    """
    # Bilinear interpolation of density at (x_obs, y_obs)
    if not (x_grid[0] <= x_obs <= x_grid[-1] and y_grid[0] <= y_obs <= y_grid[-1]):
        return 1.0, np.inf
    ix = int(np.clip(np.searchsorted(x_grid, x_obs) - 1, 0, x_grid.size - 2))
    iy = int(np.clip(np.searchsorted(y_grid, y_obs) - 1, 0, y_grid.size - 2))
    tx = (x_obs - x_grid[ix]) / (x_grid[ix + 1] - x_grid[ix])
    ty = (y_obs - y_grid[iy]) / (y_grid[iy + 1] - y_grid[iy])
    d_obs = (
        (1.0 - tx) * (1.0 - ty) * density[ix, iy]
        + tx * (1.0 - ty) * density[ix + 1, iy]
        + (1.0 - tx) * ty * density[ix, iy + 1]
        + tx * ty * density[ix + 1, iy + 1]
    )

    dx = np.gradient(x_grid)
    dy = np.gradient(y_grid)
    cell_mass = density * dx[:, None] * dy[None, :]
    total = float(np.sum(cell_mass))
    if total <= 0.0:
        return 1.0, np.inf
    enclosed = float(np.sum(cell_mass[density >= d_obs]) / total)
    enclosed = float(np.clip(enclosed, 0.0, 1.0 - 1e-15))
    sigma = float(math.sqrt(2.0) * erfinv(enclosed))
    return enclosed, sigma
