"""Exact multiplicity-histogram profile likelihood and nested-scan trial calibration.

Coordinate-free statistical inference engine for testing whether an ensemble of `M`
localized sky regions contains an excess of `N` signal counterparts drawn uniquely
without replacement across regions on top of heterogeneous Poisson backgrounds `mu_i`:

- Multiplicity histogram construction `theta = (n_0, n_1, ..., n_{>=K})`.
- Exact dynamic-programming Poisson-multinomial generating function for `ln P_N(theta)`
  with log-space rescaling (avoiding intermediate floating-point underflow).
- Profile likelihood ratio `TS = 2 [ln L(N_hat) - ln L(0)]`, confidence intervals, and
  explicit one-sided vs. two-sided upper limits.
- Analytical and Monte Carlo multiplicity expectations and per-bin Gaussian pulls.
- Correlated nested-scale scan trial-factor calibration via shared Poisson annulus
  increments with memoized exact DP evaluation.
- Sample-size / exposure significance scaling `Sigma(T) ~ T^alpha`.

Conventions
-----------
All background expectations `mu` are dimensionless expected source counts per region
(`mu_i >= 0`). Under the signal hypothesis `H1(N)`, `N` distinct regions are selected
uniformly without replacement from `M` regions and each receives `+1` signal counterpart,
so region counts are `K_i = B_i + S_i` with `B_i ~ Poisson(mu_i)`, `S_i in {0, 1}`, and
`sum_i S_i = N`.

Failure boundaries
------------------
The exact DP scales with the product `prod_{k=1}^K (n_k + 1) * (N_max + 1)` and is
extremely fast (`< 5 ms`) for typical sparse astronomical multiplicity histograms
(`M ~ 10-200`, `K = 4`). For very dense catalogs where every bin `n_1..n_K` is large
simultaneously, Monte Carlo or Gaussian-multinomial approximations should be used.
One-sided profile upper limits at 90%, 95%, and 99% C.L. use `z^2 = 1.6424, 2.7055,
5.4119` (half-chi-square boundary distribution), distinct from two-sided `chi^2_1`
quantiles (`2.7055` at 90% C.L.).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import gammaln, ndtri
from scipy.stats import beta, poisson

__all__ = [
    "ProfileLikelihoodResult",
    "multiplicity_histogram",
    "fixed_signal_logpmf_grid",
    "fixed_signal_logpmf",
    "profile_multiplicity_likelihood",
    "expected_multiplicity_moments",
    "simulate_nested_scan_trial_factor",
    "exposure_significance_scaling",
]

# One-sided profile-likelihood thresholds z_CL^2 (Cowan et al. 2011 / half-chi^2_1)
_Q90_ONE_SIDED = float(ndtri(0.90) ** 2)  # 1.642374415...
_Q95_ONE_SIDED = float(ndtri(0.95) ** 2)  # 2.705543454...
_Q99_ONE_SIDED = float(ndtri(0.99) ** 2)  # 5.411894431...
_Q90_TWO_SIDED = float(ndtri(0.95) ** 2)  # 2.705543454...


def _require_nonneg_int_array(values: ArrayLike, name: str) -> np.ndarray:
    """Validate that `values` contains only finite non-negative exact integers."""
    arr = np.asarray(values)
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)) or np.any(arr != np.floor(arr)):
            raise ValueError(f"{name} must contain exact integer values")
    elif not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must contain integer values")
    int_arr = arr.astype(int).ravel()
    if np.any(int_arr < 0):
        raise ValueError(f"{name} must be non-negative")
    return int_arr


def multiplicity_histogram(counts_per_region: ArrayLike, *, max_bin: int = 4) -> np.ndarray:
    """Build truncated multiplicity histogram `(n_0, n_1, ..., n_{>=max_bin})`.

    Args:
        counts_per_region: Non-negative integer counts per region, 1D array of length `M`.
        max_bin: Aggregation threshold (`>= 1`); counts `>= max_bin` are summed into bin `max_bin`.

    Returns:
        1D integer array of length `max_bin + 1` summing to `M`.
    """
    if max_bin < 1:
        raise ValueError("max_bin must be >= 1")
    counts = _require_nonneg_int_array(counts_per_region, "counts_per_region")
    clipped = np.minimum(counts, max_bin)
    return np.bincount(clipped, minlength=max_bin + 1).astype(int)


def _validate_mu_and_hist(obs_hist: ArrayLike, mu: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    hist = _require_nonneg_int_array(obs_hist, "obs_hist")
    mu_arr = np.asarray(mu, dtype=float).ravel()
    if hist.size < 2:
        raise ValueError("obs_hist must have length >= 2")
    if mu_arr.size == 0 or not np.all(np.isfinite(mu_arr)) or np.any(mu_arr < 0.0):
        raise ValueError("mu must be a non-empty array of finite non-negative expectations")
    if int(hist.sum()) != int(mu_arr.size):
        raise ValueError(f"sum(obs_hist)={int(hist.sum())} must equal len(mu)={int(mu_arr.size)}")
    return hist, mu_arr


def _per_region_bin_probs(mu: np.ndarray, max_bin: int) -> tuple[np.ndarray, np.ndarray]:
    """Return `(q0, q1)` of shape `(M, max_bin + 1)` for `h = 0` and `h = 1` signal."""
    m = mu.size
    k_vals = np.arange(max_bin, dtype=int)
    q0 = np.empty((m, max_bin + 1), dtype=float)
    q0[:, :max_bin] = poisson.pmf(k_vals[None, :], mu[:, None])
    # Exact survival function prevents catastrophic cancellation at tiny mu.
    q0[:, max_bin] = poisson.sf(max_bin - 1, mu)

    q1 = np.zeros((m, max_bin + 1), dtype=float)
    # Adding 1 deterministic signal source shifts k -> min(k + 1, max_bin).
    q1[:, 1:max_bin] = q0[:, : max_bin - 1]
    q1[:, max_bin] = poisson.sf(max_bin - 2, mu) if max_bin >= 2 else 1.0
    return q0, q1


def _log_binom(n: int, k: np.ndarray) -> np.ndarray:
    """Exact log binomial coefficient `ln C(n, k)` for integer array `k` in `[0, n]`."""
    return gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)


def fixed_signal_logpmf_grid(
    obs_hist: ArrayLike,
    mu: ArrayLike,
    *,
    max_signal: int = 40,
) -> np.ndarray:
    """Compute exact `ln P_N(obs_hist)` simultaneously for `N = 0 .. min(max_signal, M)`.

    Evaluates the exact Poisson-multinomial generating function:
        `P_N(theta) = [z^N prod_{k=1}^K x_k^{n_k}] prod_{i=1}^M sum_{k=0}^K (q_{ik}^{(0)}
        + z q_{ik}^{(1)}) x_k / C(M, N)`
    via vectorized dynamic programming with per-step log-space rescaling so probabilities
    never underflow.

    Args:
        obs_hist: Multiplicity histogram `(n_0, n_1, ..., n_{>=K})` summing to `M`.
        mu: Heterogeneous per-region Poisson background expectations of length `M`.
        max_signal: Maximum signal count `N` to evaluate (`>= 0`).

    Returns:
        1D array of shape `(n_max + 1,)` containing exact `ln P_N(obs_hist)` (`-inf` for
        infeasible `N > M - n_0` or zero-probability states).
    """
    hist, mu_arr = _validate_mu_and_hist(obs_hist, mu)
    if max_signal < 0:
        raise ValueError("max_signal must be >= 0")

    m = int(mu_arr.size)
    max_bin = int(hist.size - 1)
    n_max = min(int(max_signal), m)
    # Any region receiving a signal has count >= 1, so N cannot exceed M - n_0.
    n_feasible = min(n_max, m - int(hist[0]))

    q0, q1 = _per_region_bin_probs(mu_arr, max_bin)
    target_counts = [int(hist[k]) for k in range(1, max_bin + 1)]
    dp_shape = tuple(c + 1 for c in target_counts) + (n_feasible + 1,)

    dp = np.zeros(dp_shape, dtype=float)
    dp[(0,) * max_bin + (0,)] = 1.0
    log_scale = 0.0

    # Active-prefix DP: at step i, counts in any axis cannot exceed i + 1.
    for i in range(m):
        p0 = q0[i]
        p1 = q1[i]
        # Bounding box of currently populated states before step i: 0..min(i, dim-1)
        cur_end = [min(i + 1, d) for d in dp_shape]
        nxt_end = [min(i + 2, d) for d in dp_shape]
        cur_sl = tuple(slice(0, e) for e in cur_end)
        nxt_sl = tuple(slice(0, e) for e in nxt_end)

        cur_view = dp[cur_sl]
        nxt_view = np.zeros(tuple(nxt_end), dtype=float)
        # k = 0 term (only h = 0 contributes because q1[i, 0] == 0).
        nxt_view[cur_sl] = cur_view * p0[0]

        for axis in range(max_bin):
            k = axis + 1
            if target_counts[axis] == 0:
                continue
            src_len = min(cur_end[axis], dp_shape[axis] - 1)
            if src_len <= 0:
                continue
            if p0[k] > 0.0:
                s_sl = list(cur_sl)
                d_sl = list(cur_sl)
                s_sl[axis] = slice(0, src_len)
                d_sl[axis] = slice(1, src_len + 1)
                nxt_view[tuple(d_sl)] += dp[tuple(s_sl)] * p0[k]
            if n_feasible > 0 and p1[k] > 0.0:
                z_len = min(cur_end[-1], dp_shape[-1] - 1)
                if z_len > 0:
                    s_sl = list(cur_sl)
                    d_sl = list(cur_sl)
                    s_sl[axis] = slice(0, src_len)
                    d_sl[axis] = slice(1, src_len + 1)
                    s_sl[-1] = slice(0, z_len)
                    d_sl[-1] = slice(1, z_len + 1)
                    nxt_view[tuple(d_sl)] += dp[tuple(s_sl)] * p1[k]

        max_val = float(nxt_view.max())
        if max_val <= 0.0:
            return np.full(n_max + 1, -np.inf, dtype=float)
        dp[nxt_sl] = nxt_view / max_val
        log_scale += float(np.log(max_val))

    final_slice = tuple(target_counts) + (slice(None),)
    coeff = dp[final_slice]
    out = np.full(n_max + 1, -np.inf, dtype=float)
    n_idx = np.arange(n_feasible + 1, dtype=int)
    pos = coeff > 0.0
    if np.any(pos):
        out[: n_feasible + 1][pos] = np.log(coeff[pos]) + log_scale - _log_binom(m, n_idx[pos])
    return out


def fixed_signal_logpmf(obs_hist: ArrayLike, mu: ArrayLike, n_signal: int) -> float:
    """Return exact `ln P_N(obs_hist)` for a single signal count `n_signal`."""
    n = int(n_signal)
    if n < 0:
        raise ValueError("n_signal must be >= 0")
    grid = fixed_signal_logpmf_grid(obs_hist, mu, max_signal=n)
    return float(grid[n]) if n < grid.size else float("-inf")


def _interp_threshold_right(
    n_grid: np.ndarray, delta_ts: np.ndarray, best_idx: int, q: float, n_physical_max: int
) -> float:
    """Linearly interpolate the right crossing where `delta_ts` rises above `q`.

    Returns `n_grid[j]` at a physical feasibility boundary (`N = M - n_0`), and returns
    `nan` if the scan ended at an artificial `max_signal < n_physical_max` before reaching `q`.
    """
    for j in range(best_idx, n_grid.size - 1):
        y0, y1 = float(delta_ts[j]), float(delta_ts[j + 1])
        if not np.isfinite(y1):
            return float(n_grid[j])
        if y0 <= q <= y1:
            if y1 == y0:
                return float(n_grid[j + 1])
            return float(n_grid[j] + (q - y0) / (y1 - y0) * (n_grid[j + 1] - n_grid[j]))
    if int(n_grid[-1]) >= n_physical_max:
        return float(n_grid[-1])
    return float("nan")


def _interp_threshold_left(
    n_grid: np.ndarray, delta_ts: np.ndarray, best_idx: int, q: float
) -> float:
    """Linearly interpolate the left crossing where `delta_ts` rises above `q`."""
    if best_idx == 0:
        return 0.0
    for j in range(best_idx, 0, -1):
        y_hi, y_lo = float(delta_ts[j]), float(delta_ts[j - 1])
        if y_hi <= q <= y_lo:
            if not np.isfinite(y_lo) or y_lo == y_hi:
                return float(n_grid[j - 1])
            return float(n_grid[j] - (q - y_hi) / (y_lo - y_hi) * (n_grid[j] - n_grid[j - 1]))
    return 0.0


@dataclass(frozen=True)
class ProfileLikelihoodResult:
    """Exact profile likelihood ratio result across signal counts `N = 0 .. N_max`.

    Attributes:
        n_grid: Integer signal counts `0, 1, ..., N_max`.
        log_likelihood: Exact `ln P_N(obs_hist)` at each `N`.
        delta_ts: Profile `-2 * (ln L(N) - ln L(best_n))` (>= 0).
        ts_vs_null: Discovery test statistic `2 * (ln L(best_n) - ln L(0))` (>= 0).
        best_n: Maximum-likelihood signal source count.
        ci_68: Piecewise-linear 68% C.L. interval (`delta_ts = 1`).
        ci_95: Piecewise-linear 95% C.L. interval (`delta_ts = 4`).
        ul_90_one_sided: One-sided 90% C.L. upper limit (`delta_ts = 1.6424`).
        ul_95_one_sided: One-sided 95% C.L. upper limit (`delta_ts = 2.7055`).
        ul_99_one_sided: One-sided 99% C.L. upper limit (`delta_ts = 5.4119`).
        ul_90_two_sided: Two-sided 90% C.L. upper limit (`delta_ts = 2.7055`).
    """

    n_grid: np.ndarray
    log_likelihood: np.ndarray
    delta_ts: np.ndarray
    ts_vs_null: float
    best_n: int
    ci_68: tuple[float, float]
    ci_95: tuple[float, float]
    ul_90_one_sided: float
    ul_95_one_sided: float
    ul_99_one_sided: float
    ul_90_two_sided: float


def profile_multiplicity_likelihood(
    obs_hist: ArrayLike,
    mu: ArrayLike,
    *,
    max_signal: int = 40,
) -> ProfileLikelihoodResult:
    """Evaluate exact profile likelihood, discovery TS, confidence intervals, and upper limits."""
    hist, mu_arr = _validate_mu_and_hist(obs_hist, mu)
    n_phys_max = int(mu_arr.size) - int(hist[0])
    ll = fixed_signal_logpmf_grid(hist, mu_arr, max_signal=max_signal)
    n_grid = np.arange(ll.size, dtype=int)
    if not np.any(np.isfinite(ll)):
        raise ValueError("observed multiplicity histogram has zero probability for all N")
    best_idx = int(np.argmax(ll))
    ll_best = float(ll[best_idx])
    ll_null = float(ll[0])
    ts_vs_null = (
        float(max(0.0, 2.0 * (ll_best - ll_null))) if np.isfinite(ll_null) else float("inf")
    )
    delta_ts = np.where(np.isfinite(ll), np.maximum(0.0, 2.0 * (ll_best - ll)), np.inf)

    ci_68 = (
        _interp_threshold_left(n_grid, delta_ts, best_idx, 1.0),
        _interp_threshold_right(n_grid, delta_ts, best_idx, 1.0, n_phys_max),
    )
    ci_95 = (
        _interp_threshold_left(n_grid, delta_ts, best_idx, 4.0),
        _interp_threshold_right(n_grid, delta_ts, best_idx, 4.0, n_phys_max),
    )
    return ProfileLikelihoodResult(
        n_grid=n_grid,
        log_likelihood=ll,
        delta_ts=delta_ts,
        ts_vs_null=ts_vs_null,
        best_n=best_idx,
        ci_68=ci_68,
        ci_95=ci_95,
        ul_90_one_sided=_interp_threshold_right(
            n_grid, delta_ts, best_idx, _Q90_ONE_SIDED, n_phys_max
        ),
        ul_95_one_sided=_interp_threshold_right(
            n_grid, delta_ts, best_idx, _Q95_ONE_SIDED, n_phys_max
        ),
        ul_99_one_sided=_interp_threshold_right(
            n_grid, delta_ts, best_idx, _Q99_ONE_SIDED, n_phys_max
        ),
        ul_90_two_sided=_interp_threshold_right(
            n_grid, delta_ts, best_idx, _Q90_TWO_SIDED, n_phys_max
        ),
    )


def _simulate_counts_matrix(
    mu: np.ndarray,
    n_signal: int,
    n_trials: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw `(n_trials, M)` integer counts under `B_i ~ Poisson(mu_i)` plus `N` unique signals."""
    m = mu.size
    counts = rng.poisson(mu[None, :], size=(n_trials, m))
    if n_signal > 0:
        # Vectorized without-replacement sampling of n_signal indices per trial via argpartition.
        keys = rng.random((n_trials, m))
        chosen = np.argpartition(keys, n_signal - 1, axis=1)[:, :n_signal]
        row_idx = np.arange(n_trials)[:, None]
        counts[row_idx, chosen] += 1
    return counts


def expected_multiplicity_moments(
    mu: ArrayLike,
    *,
    n_signal: int = 0,
    max_bin: int = 4,
    n_trials: int = 20_000,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Compute exact analytical expectation and MC variance/quantiles of multiplicity bins.

    Under uniform without-replacement injection of `n_signal` sources across `M` regions,
    each region has exact marginal signal probability `p_sig = n_signal / M`, so
    `E[n_k] = sum_i [(1 - p_sig) q_{ik}^{(0)} + p_sig q_{ik}^{(1)}]`.

    Args:
        mu: Per-region Poisson background expectations of length `M`.
        n_signal: Number of uniquely injected signal counterparts (`0 <= n_signal <= M`).
        max_bin: Aggregation bin (`>= 1`).
        n_trials: Monte Carlo trials for standard deviation and quantiles.
        rng: Optional NumPy random generator.

    Returns:
        Dictionary with `mean_exact`, `mean_mc`, `std_mc`, `q16_mc`, `q84_mc` of shape
        `(max_bin + 1,)`.
    """
    mu_arr = np.asarray(mu, dtype=float).ravel()
    if mu_arr.size == 0 or not np.all(np.isfinite(mu_arr)) or np.any(mu_arr < 0.0):
        raise ValueError("mu must be finite and non-negative")
    m = mu_arr.size
    if not (0 <= n_signal <= m):
        raise ValueError("n_signal must lie in [0, len(mu)]")
    if max_bin < 1 or n_trials < 1:
        raise ValueError("max_bin and n_trials must be >= 1")

    q0, q1 = _per_region_bin_probs(mu_arr, max_bin)
    p_sig = n_signal / m
    mean_exact = ((1.0 - p_sig) * q0 + p_sig * q1).sum(axis=0)

    gen = np.random.default_rng() if rng is None else rng
    counts = np.minimum(_simulate_counts_matrix(mu_arr, n_signal, n_trials, gen), max_bin)
    hists = np.empty((n_trials, max_bin + 1), dtype=float)
    for k in range(max_bin + 1):
        hists[:, k] = np.count_nonzero(counts == k, axis=1)

    return {
        "mean_exact": mean_exact,
        "mean_mc": hists.mean(axis=0),
        "std_mc": hists.std(axis=0, ddof=0),
        "q16_mc": np.percentile(hists, 16.0, axis=0),
        "q84_mc": np.percentile(hists, 84.0, axis=0),
    }


def simulate_nested_scan_trial_factor(
    mu_base: ArrayLike,
    scales: Sequence[float],
    obs_best_ts: float,
    *,
    max_signal: int = 40,
    max_bin: int = 4,
    n_trials: int = 5_000,
    reference_thresholds: Sequence[float] = (6.0, 9.0),
    rng: np.random.Generator | None = None,
) -> dict[str, object]:
    """Calibrate correlated multi-scale look-elsewhere trial factor via nested annuli.

    Generates shared-background realizations across strictly increasing linear scale
    factors `s_1 < s_2 < ... < s_L` by drawing independent Poisson increments in each
    concentric annulus `Delta mu_i^{(m)} = mu_base_i * (s_m^2 - s_{m-1}^2)` (with `s_0 = 0`)
    and cumulatively summing them. Memoizes exact DP `ts_vs_null` by `(scale_idx, hist)`
    for exact zero-approximation calibration.

    Args:
        mu_base: Per-region expected background counts at `scale = 1.0`.
        scales: Strictly increasing positive scale factors (e.g. `[1.0, 1.1, 1.3, 1.5]`).
        obs_best_ts: Observed maximum discovery `TS` across the scanned scales.
        max_signal: Maximum signal count in profile maximization.
        max_bin: Multiplicity truncation threshold.
        n_trials: Number of correlated background-only sky trials.
        rng: Optional NumPy random generator.

    Returns:
        Dictionary containing `scales`, `local_p_values`, `local_p_plus1`,
        `post_trial_p`, `post_trial_p_plus1`, `post_trial_sigma`, `post_trial_sigma_plus1`,
        `trial_factor_raw`, `trial_factor_plus1`, `n_unique_hists_evaluated`, and
        `max_ts_null` (1D float array of length `n_trials`).
    """
    mu0 = np.asarray(mu_base, dtype=float).ravel()
    if mu0.size == 0 or not np.all(np.isfinite(mu0)) or np.any(mu0 < 0.0):
        raise ValueError("mu_base must be finite and non-negative")
    sc = [float(x) for x in scales]
    if not sc or any(not np.isfinite(x) or x <= 0.0 for x in sc):
        raise ValueError("scales must be positive finite numbers")
    if any(sc[i] >= sc[i + 1] for i in range(len(sc) - 1)):
        raise ValueError("scales must be strictly increasing")
    if not np.isfinite(obs_best_ts) or obs_best_ts < 0.0:
        raise ValueError("obs_best_ts must be finite and non-negative")
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")

    gen = np.random.default_rng() if rng is None else rng
    n_scales = len(sc)
    m = mu0.size
    cum_counts = np.zeros((n_trials, m), dtype=int)
    ts_matrix = np.zeros((n_trials, n_scales), dtype=float)
    prev_s2 = 0.0
    total_unique = 0

    for s_idx, s in enumerate(sc):
        s2 = s * s
        delta_mu = mu0 * (s2 - prev_s2)
        prev_s2 = s2
        cum_counts += gen.poisson(delta_mu[None, :], size=(n_trials, m))
        clipped = np.minimum(cum_counts, max_bin)
        hists = np.empty((n_trials, max_bin + 1), dtype=int)
        for k in range(max_bin + 1):
            hists[:, k] = np.count_nonzero(clipped == k, axis=1)

        mu_s = mu0 * s2
        cache: dict[tuple[int, ...], float] = {}
        for t in range(n_trials):
            key = tuple(int(v) for v in hists[t])
            ts_val = cache.get(key)
            if ts_val is None:
                ll = fixed_signal_logpmf_grid(hists[t], mu_s, max_signal=max_signal)
                ll_best = float(np.max(ll))
                ll_null = float(ll[0])
                if np.isfinite(ll_null):
                    ts_val = float(max(0.0, 2.0 * (ll_best - ll_null)))
                elif np.isfinite(ll_best):
                    ts_val = float("inf")
                else:
                    ts_val = 0.0
                cache[key] = ts_val
            ts_matrix[t, s_idx] = ts_val
        total_unique += len(cache)

    max_ts_null = ts_matrix.max(axis=1)
    tol = 1e-12
    local_exc = [
        int(np.count_nonzero(ts_matrix[:, j] >= obs_best_ts - tol)) for j in range(n_scales)
    ]
    local_p = [k / n_trials for k in local_exc]
    local_p_plus1 = [(k + 1) / (n_trials + 1) for k in local_exc]
    n_post = int(np.count_nonzero(max_ts_null >= obs_best_ts - tol))
    post_p = n_post / n_trials
    post_p_plus1 = (n_post + 1) / (n_trials + 1)
    ci_lo = float(beta.ppf(0.025, n_post, n_trials - n_post + 1)) if n_post > 0 else 0.0
    ci_hi = float(beta.ppf(0.975, n_post + 1, n_trials - n_post)) if n_post < n_trials else 1.0

    mean_local_p = float(np.mean(local_p))
    mean_local_p_plus1 = float(np.mean(local_p_plus1))
    tf_raw = post_p / mean_local_p if mean_local_p > 0.0 else float("nan")
    tf_plus1 = post_p_plus1 / mean_local_p_plus1

    sig_raw = (
        float(-ndtri(post_p)) if 0.0 < post_p < 1.0 else (float("inf") if post_p == 0.0 else 0.0)
    )
    sig_plus1 = float(-ndtri(post_p_plus1)) if 0.0 < post_p_plus1 < 1.0 else 0.0

    thresh_tfs: dict[str, dict[str, float]] = {}
    for thr in reference_thresholds:
        t_val = float(thr)
        lp_t = [float(np.mean(ts_matrix[:, j] >= t_val - tol)) for j in range(n_scales)]
        pp_t = float(np.mean(max_ts_null >= t_val - tol))
        mlp_t = float(np.mean(lp_t))
        thresh_tfs[f"ts_{t_val:g}"] = {
            "mean_local_p": mlp_t,
            "post_trial_p": pp_t,
            "trial_factor": float(pp_t / mlp_t) if mlp_t > 0.0 else float("nan"),
        }

    return {
        "scales": sc,
        "local_exceedances": local_exc,
        "local_p_values": local_p,
        "local_p_plus1": local_p_plus1,
        "post_trial_exceedances": n_post,
        "post_trial_p": float(post_p),
        "post_trial_p_ci95": [ci_lo, ci_hi],
        "post_trial_p_plus1": float(post_p_plus1),
        "post_trial_sigma": sig_raw,
        "post_trial_sigma_plus1": sig_plus1,
        "trial_factor_raw": float(tf_raw),
        "trial_factor_plus1": float(tf_plus1),
        "threshold_trial_factors": thresh_tfs,
        "n_unique_hists_evaluated": int(total_unique),
        "max_ts_null": max_ts_null,
    }


def exposure_significance_scaling(
    mu_base: ArrayLike,
    signal_fraction: float,
    exposure_multipliers: Sequence[float],
    *,
    max_bin: int = 4,
    n_trials: int = 300,
    rng: np.random.Generator | None = None,
) -> dict[str, object]:
    """Estimate significance growth `Sigma(T) = A * T^alpha` under replicated exposure `T`.

    For each multiplier `T`, builds a scaled sample of `M_T = round(T * M)` regions by
    tiling `mu_base` (and taking the leading prefix for fractional `T`), injects
    `N_sig = round(signal_fraction * M_T)` unique signal counterparts, and evaluates the
    median exact Wilks significance `sqrt(TS)` across `n_trials` realizations.

    Args:
        mu_base: Reference per-region background expectations of length `M`.
        signal_fraction: Fraction of regions with a true signal counterpart in `(0, 1)`.
        exposure_multipliers: Positive exposure factors `T` (at least 2 values for power-law fit).
        max_bin: Multiplicity truncation bin.
        n_trials: Monte Carlo trials per exposure multiplier.
        rng: Optional NumPy random generator.

    Returns:
        Dictionary with `exposure_multipliers`, `n_regions`, `n_signal`,
        `median_sigma`, `q16_sigma`, `q84_sigma`, `fit_amplitude`, `fit_exponent`,
        and `exposure_for_5sigma`.
    """
    mu0 = np.asarray(mu_base, dtype=float).ravel()
    if mu0.size == 0 or not np.all(np.isfinite(mu0)) or np.any(mu0 < 0.0):
        raise ValueError("mu_base must be finite and non-negative")
    if not (0.0 < signal_fraction < 1.0):
        raise ValueError("signal_fraction must lie strictly in (0, 1)")
    exps = np.asarray(exposure_multipliers, dtype=float).ravel()
    if exps.size < 2 or not np.all(np.isfinite(exps)) or np.any(exps <= 0.0):
        raise ValueError("exposure_multipliers must contain at least 2 positive finite values")
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")

    gen = np.random.default_rng() if rng is None else rng
    m0 = mu0.size
    n_regs: list[int] = []
    n_sigs: list[int] = []
    med_sig: list[float] = []
    q16_sig: list[float] = []
    q84_sig: list[float] = []

    for mult in exps:
        m_t = max(2, int(round(float(mult) * m0)))
        full_reps, rem = divmod(m_t, m0)
        n_sig = max(1, min(m_t - 1, int(round(signal_fraction * m_t))))
        max_sig_scan = min(m_t, max(30, int(round(1.75 * n_sig)) + 8))

        # Full copies + uniform without-replacement remainder eliminates ordering prefix bias.
        if rem == 0:
            mu_draw_sets = [(np.tile(mu0, full_reps), n_trials)]
        else:
            n_perms = min(5, n_trials)
            base_n, extra = divmod(n_trials, n_perms)
            mu_draw_sets = []
            for p_idx in range(n_perms):
                rem_idx = gen.choice(m0, size=rem, replace=False)
                mu_p = (
                    np.concatenate([np.tile(mu0, full_reps), mu0[rem_idx]])
                    if full_reps > 0
                    else mu0[rem_idx]
                )
                mu_draw_sets.append((mu_p, base_n + (1 if p_idx < extra else 0)))

        sigmas_parts: list[np.ndarray] = []
        for mu_t, n_sub in mu_draw_sets:
            counts = np.minimum(_simulate_counts_matrix(mu_t, n_sig, n_sub, gen), max_bin)
            hists = np.empty((n_sub, max_bin + 1), dtype=int)
            for k in range(max_bin + 1):
                hists[:, k] = np.count_nonzero(counts == k, axis=1)
            cache: dict[tuple[int, ...], float] = {}
            s_part = np.empty(n_sub, dtype=float)
            for t in range(n_sub):
                key = tuple(int(v) for v in hists[t])
                sv = cache.get(key)
                if sv is None:
                    ll = fixed_signal_logpmf_grid(hists[t], mu_t, max_signal=max_sig_scan)
                    ts_val = float(max(0.0, 2.0 * (float(np.max(ll)) - float(ll[0]))))
                    sv = float(np.sqrt(ts_val))
                    cache[key] = sv
                s_part[t] = sv
            sigmas_parts.append(s_part)
        sigmas = np.concatenate(sigmas_parts)

        n_regs.append(m_t)
        n_sigs.append(n_sig)
        med_sig.append(float(np.median(sigmas)))
        q16_sig.append(float(np.percentile(sigmas, 16.0)))
        q84_sig.append(float(np.percentile(sigmas, 84.0)))

    med_arr = np.asarray(med_sig, dtype=float)
    valid = med_arr > 0.0
    if int(valid.sum()) >= 2:
        slope, intercept = np.polyfit(np.log(exps[valid]), np.log(med_arr[valid]), 1)
        amp = float(np.exp(intercept))
        alpha = float(slope)
        t_5sig = float((5.0 / amp) ** (1.0 / alpha)) if alpha > 0.0 and amp > 0.0 else float("nan")
    else:
        amp, alpha, t_5sig = float("nan"), float("nan"), float("nan")

    return {
        "exposure_multipliers": exps.tolist(),
        "n_regions": n_regs,
        "n_signal": n_sigs,
        "median_sigma": med_sig,
        "q16_sigma": q16_sig,
        "q84_sigma": q84_sig,
        "fit_amplitude": amp,
        "fit_exponent": alpha,
        "exposure_for_5sigma": t_5sig,
    }
