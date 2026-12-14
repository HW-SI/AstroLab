"""Unevenly sampled cross-correlation lag estimators and stochastic-inference helpers.

General-purpose time-series and statistics primitives for multi-band flare timing:

- Alexander (2013) uninterpolated z-transformed discrete correlation function
  (ZDCF) with outward-from-median binning, intact central tie-block handling,
  per-bin duplicate-index exclusion, constant-segment guards, finite-sample
  Fisher-z moments (Eqs. 5-8), and exact Eq. (13) peak likelihood integrating
  over latent population Fisher-z ``u``.
- Standard two-way linear-interpolation CCF (ICCF) peak and centroid
  (Peterson et al. 1998).
- Stationary AR(1) red-noise generator for null distributions.
- Split-normal (asymmetric-error) Gaussian log-likelihood, weighted quantiles,
  and exact inverse-CDF truncated-normal sampling for importance-sampled priors.

Relativistic jet kinematics and synchrotron equipartition scaling live in
`astrolab.jet_synchrotron`.

Conventions
-----------
Times and lags share whatever unit the caller supplies (no unit conversion is
performed). Positive lag means the second series ``y2`` lags behind ``y1``
(i.e. pairs are formed as ``t2 - t1``). Correlations are Pearson ``r`` in
``[-1, 1]``; constant or near-constant segments (``ptp <= 1e-13 * max(1, |y|)``)
yield ``NaN`` instead of spurious values.

Failure boundaries
------------------
ZDCF bins need at least ``min_pairs >= 4`` independent pairs (Alexander
recommends 11); the Fisher-z expansion requires integer ``n >= 4``. Eq. (13)
needs at least two finite bins inside ``lag_window``. ICCF requires strictly
increasing timestamps and returns ``has_positive_peak=False`` when no positive
correlation exists.

References
----------
- Peterson et al. (1998), PASP 110, 660
- Alexander (2013), arXiv:1302.1508
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import erf, log_ndtr, ndtri
from scipy.stats import truncnorm

__all__ = [
    "ZDCFResult",
    "PeakLagResult",
    "ICCFResult",
    "zdcf_fisher_moments",
    "zdcf",
    "zdcf_peak_likelihood",
    "iccf_centroid",
    "ar1_red_noise",
    "split_normal_loglike",
    "weighted_quantiles",
    "sample_truncated_normal",
]


@dataclass(frozen=True)
class ZDCFResult:
    """Output of Alexander (2013) uninterpolated ZDCF."""

    lags: np.ndarray
    lag_err_minus: np.ndarray
    lag_err_plus: np.ndarray
    r: np.ndarray
    r_err_minus: np.ndarray
    r_err_plus: np.ndarray
    n_pairs: np.ndarray
    n_rejected: np.ndarray
    bin_edges: np.ndarray  # shape (n_bins, 2) -> [min_lag, max_lag]


@dataclass(frozen=True)
class PeakLagResult:
    """Output of Alexander (2013) Eq. (13) ZDCF peak-likelihood analysis."""

    peak_lag: float
    err_minus: float
    err_plus: float
    ml_index: int
    lags: np.ndarray
    likelihood: np.ndarray
    enclosed_probability: float
    edge_truncated: bool
    multimodal: bool


@dataclass(frozen=True)
class ICCFResult:
    """Output of two-way linear-interpolation CCF (Peterson et al. 1998)."""

    lags: np.ndarray
    r: np.ndarray
    peak_lag: float
    peak_r: float
    centroid_lag: float
    has_positive_peak: bool


def _as_finite_float_array(value: object, name: str) -> tuple[np.ndarray, bool]:
    arr = np.asarray(value, dtype=float)
    is_scalar = arr.ndim == 0
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr, is_scalar


def _pearson_safe(a: np.ndarray, b: np.ndarray) -> float:
    """Numerically guarded Pearson r that rejects constant/near-constant inputs."""
    n = len(a)
    if n < 3:
        return np.nan
    ptp_a = float(np.ptp(a))
    ptp_b = float(np.ptp(b))
    scale_a = max(1.0, float(np.max(np.abs(a))))
    scale_b = max(1.0, float(np.max(np.abs(b))))
    if ptp_a <= 1.0e-13 * scale_a or ptp_b <= 1.0e-13 * scale_b:
        return np.nan
    da = a - np.mean(a)
    db = b - np.mean(b)
    sa2 = float(np.dot(da, da))
    sb2 = float(np.dot(db, db))
    if sa2 <= 0.0 or sb2 <= 0.0:
        return np.nan
    return float(np.clip(np.dot(da, db) / np.sqrt(sa2 * sb2), -1.0, 1.0))


def zdcf_fisher_moments(
    r: float | np.ndarray,
    n: int | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Alexander (2013) Eqs. 5-8 finite-sample Fisher-z moments and r errors.

    Returns ``(z_bar, s_z, dr_minus, dr_plus)`` for correlation ``r`` in ``[-1, 1]``
    evaluated on finite integer ``n >= 4`` independent pairs (``m = n - 1``).
    Exact ``|r| == 1`` yields ``z_bar = +/-inf``, finite ``s_z``, and ``dr = 0``.
    """
    r_arr = np.asarray(r, dtype=float)
    n_arr = np.asarray(n, dtype=float)
    if not np.all(np.isfinite(n_arr)) or np.any(n_arr < 4.0) or np.any(n_arr != np.floor(n_arr)):
        raise ValueError("n must be a finite integer >= 4 for Alexander (2013) Fisher-z expansion.")
    finite_r = np.isfinite(r_arr)
    if np.any(np.abs(r_arr[finite_r]) > 1.0 + 1.0e-12):
        raise ValueError("Correlation r must lie in [-1, 1].")

    r_clipped = np.clip(r_arr, -1.0, 1.0)
    is_unit = finite_r & (np.abs(r_clipped) >= 1.0 - 1.0e-15)
    r_interior = np.where(is_unit, 0.0, r_clipped)

    m = n_arr - 1.0
    r2 = r_clipped * r_clipped
    r4 = r2 * r2
    s_z2 = (1.0 / m) * (1.0 + (4.0 - r2) / (2.0 * m) + (22.0 - 6.0 * r2 - 3.0 * r4) / (6.0 * m * m))
    s_z = np.sqrt(s_z2)

    zeta = np.arctanh(r_interior)
    z_bar_int = zeta + (r_interior / (2.0 * m)) * (
        1.0
        + (5.0 + r_interior**2) / (4.0 * m)
        + (11.0 + 2.0 * r_interior**2 + 3.0 * r_interior**4) / (8.0 * m * m)
    )
    z_bar = np.where(is_unit, np.where(r_clipped >= 0.0, np.inf, -np.inf), z_bar_int)

    dr_minus_int = np.abs(np.tanh(z_bar_int - s_z) - r_interior)
    dr_plus_int = np.abs(np.tanh(z_bar_int + s_z) - r_interior)
    dr_minus = np.where(is_unit, 0.0, dr_minus_int)
    dr_plus = np.where(is_unit, 0.0, dr_plus_int)

    # Preserve NaN entries explicitly for degenerate constant bins
    z_bar = np.where(finite_r, z_bar, np.nan)
    s_z = np.where(finite_r, s_z, np.nan)
    dr_minus = np.where(finite_r, dr_minus, np.nan)
    dr_plus = np.where(finite_r, dr_plus, np.nan)
    return z_bar, s_z, dr_minus, dr_plus


def _collect_bins_outward(
    taus: np.ndarray,
    idx1: np.ndarray,
    idx2: np.ndarray,
    indices: np.ndarray,
    *,
    min_pairs: int,
    eps_lag: float,
    exclude_duplicate_indices: bool,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, int]]:
    """Walk sorted pair indices outward from the median to form ZDCF bins."""
    bins: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
    n_total = len(indices)
    pos = 0
    while pos < n_total:
        used1: set[int] = set()
        used2: set[int] = set()
        cur_t: list[float] = []
        cur_i: list[int] = []
        cur_j: list[int] = []
        rejected = 0
        while pos < n_total:
            k = int(indices[pos])
            t_val = float(taus[k])
            i_val = int(idx1[k])
            j_val = int(idx2[k])
            if len(cur_t) >= min_pairs and abs(t_val - cur_t[-1]) > eps_lag:
                break
            pos += 1
            if exclude_duplicate_indices and (i_val in used1 or j_val in used2):
                rejected += 1
                continue
            used1.add(i_val)
            used2.add(j_val)
            cur_t.append(t_val)
            cur_i.append(i_val)
            cur_j.append(j_val)
        if len(cur_t) >= min_pairs:
            bins.append(
                (
                    np.asarray(cur_t, dtype=float),
                    np.asarray(cur_i, dtype=np.intp),
                    np.asarray(cur_j, dtype=np.intp),
                    rejected,
                )
            )
    return bins


def zdcf(
    t1: np.ndarray,
    y1: np.ndarray,
    t2: np.ndarray,
    y2: np.ndarray,
    *,
    min_pairs: int = 11,
    eps_lag: float = 0.0,
    lag_range: tuple[float, float] | None = None,
    exclude_duplicate_indices: bool = True,
) -> ZDCFResult:
    """Compute Alexander (2013) uninterpolated ZDCF for positive lag = t2 - t1.

    Bins candidate pairs outward from the median lag in both directions,
    keeping any central tie block intact, enforcing at least ``min_pairs``
    independent pairs per bin (rejecting duplicate ``t1`` or ``t2`` indices
    within a bin when ``exclude_duplicate_indices=True``), and evaluating
    local sample Pearson correlations with Alexander Eqs. (5-8) Fisher-z errors.
    """
    t1_a, _ = _as_finite_float_array(t1, "t1")
    y1_a, _ = _as_finite_float_array(y1, "y1")
    t2_a, _ = _as_finite_float_array(t2, "t2")
    y2_a, _ = _as_finite_float_array(y2, "y2")
    if t1_a.ndim != 1 or y1_a.ndim != 1 or t2_a.ndim != 1 or y2_a.ndim != 1:
        raise ValueError("t1, y1, t2, y2 must all be 1D arrays.")
    if len(t1_a) != len(y1_a) or len(t2_a) != len(y2_a):
        raise ValueError("Time and value arrays must have matching lengths.")
    if not isinstance(min_pairs, (int, np.integer)) or min_pairs < 4:
        raise ValueError("min_pairs must be an integer >= 4.")
    if len(t1_a) < min_pairs or len(t2_a) < min_pairs:
        raise ValueError("Each light curve must contain at least min_pairs points.")
    if not np.isfinite(eps_lag) or eps_lag < 0.0:
        raise ValueError("eps_lag must be finite and non-negative.")

    n1, n2 = len(t1_a), len(t2_a)
    tau_mat = t2_a[None, :] - t1_a[:, None]
    i_grid, j_grid = np.broadcast_arrays(
        np.arange(n1, dtype=np.intp)[:, None],
        np.arange(n2, dtype=np.intp)[None, :],
    )
    taus = tau_mat.ravel()
    idx1 = i_grid.ravel()
    idx2 = j_grid.ravel()

    if lag_range is not None:
        lo, hi = float(lag_range[0]), float(lag_range[1])
        if not (np.isfinite(lo) and np.isfinite(hi)) or lo >= hi:
            raise ValueError("lag_range must be a finite (low, high) pair with low < high.")
        mask = (taus >= lo) & (taus <= hi)
        taus = taus[mask]
        idx1 = idx1[mask]
        idx2 = idx2[mask]

    if len(taus) < min_pairs:
        raise ValueError("Too few pairs within lag_range to form any ZDCF bin.")

    # Guard against IEEE-754 tie fragmentation (e.g. t = np.arange(40)*0.1 with eps_lag=0)
    time_scale = max(1.0, float(np.max(np.abs(t1_a))), float(np.max(np.abs(t2_a))))
    eff_eps = max(float(eps_lag), 1.0e-12 * time_scale)

    order = np.lexsort((idx2, idx1, taus))
    taus = taus[order]
    idx1 = idx1[order]
    idx2 = idx2[order]

    mid = len(taus) // 2
    tau_mid = float(taus[mid])
    start_right = int(np.searchsorted(taus, tau_mid - eff_eps, side="left"))
    right_indices = np.arange(start_right, len(taus), dtype=np.intp)
    left_indices = np.arange(start_right - 1, -1, -1, dtype=np.intp)

    right_bins = _collect_bins_outward(
        taus,
        idx1,
        idx2,
        right_indices,
        min_pairs=min_pairs,
        eps_lag=eff_eps,
        exclude_duplicate_indices=exclude_duplicate_indices,
    )
    left_bins = _collect_bins_outward(
        taus,
        idx1,
        idx2,
        left_indices,
        min_pairs=min_pairs,
        eps_lag=eff_eps,
        exclude_duplicate_indices=exclude_duplicate_indices,
    )
    all_bins = list(reversed(left_bins)) + right_bins
    if not all_bins:
        raise ValueError("Could not form any bin with at least min_pairs independent pairs.")

    n_bins = len(all_bins)
    lags = np.empty(n_bins, dtype=float)
    lag_err_m = np.empty(n_bins, dtype=float)
    lag_err_p = np.empty(n_bins, dtype=float)
    r_vals = np.empty(n_bins, dtype=float)
    n_pairs_arr = np.empty(n_bins, dtype=int)
    n_rej_arr = np.empty(n_bins, dtype=int)
    edges = np.empty((n_bins, 2), dtype=float)

    for b_idx, (bt, bi, bj, rej) in enumerate(all_bins):
        n_k = len(bt)
        mean_t = float(np.mean(bt))
        q16, q84 = np.quantile(bt, [0.1586552539, 0.8413447461])
        lags[b_idx] = mean_t
        lag_err_m[b_idx] = max(0.0, mean_t - float(q16))
        lag_err_p[b_idx] = max(0.0, float(q84) - mean_t)
        edges[b_idx, 0] = float(np.min(bt))
        edges[b_idx, 1] = float(np.max(bt))
        n_pairs_arr[b_idx] = n_k
        n_rej_arr[b_idx] = rej
        r_vals[b_idx] = _pearson_safe(y1_a[bi], y2_a[bj])

    _, _, dr_m, dr_p = zdcf_fisher_moments(r_vals, n_pairs_arr)
    return ZDCFResult(
        lags=lags,
        lag_err_minus=lag_err_m,
        lag_err_plus=lag_err_p,
        r=r_vals,
        r_err_minus=dr_m,
        r_err_plus=dr_p,
        n_pairs=n_pairs_arr,
        n_rejected=n_rej_arr,
        bin_edges=edges,
    )


def zdcf_peak_likelihood(
    result: ZDCFResult,
    *,
    lag_window: tuple[float, float] | None = None,
    grid_size: int = 801,
    u_limit: float = 6.0,
) -> PeakLagResult:
    """Evaluate exact Alexander (2013) Eq. (13) peak likelihood and fiducial bounds.

    Fixes each bin's observed ``z_i = atanh(r_i)`` and integrates over the
    latent population Fisher-z coordinate ``u``:

    ``g_i(u) = N(z_i | z_bar(tanh u, n_i), s_z(tanh u, n_i)^2)``
    ``L_i = int g_i(u) prod_{j != i} [int_{-inf}^u g_j(v) dv] du``

    Integrates ``0.3413447`` probability mass on each side of the ML lag on
    the piecewise-uniform lag density (bounded below by the ML bin half-width),
    and reports ``enclosed_probability``, ``edge_truncated``, and ``multimodal``.
    """
    if grid_size < 101 or grid_size % 2 == 0:
        raise ValueError("grid_size must be an odd integer >= 101.")
    if not np.isfinite(u_limit) or u_limit <= 1.0:
        raise ValueError("u_limit must be finite and > 1.")

    valid = np.isfinite(result.r) & np.isfinite(result.lags)
    if lag_window is not None:
        lo, hi = float(lag_window[0]), float(lag_window[1])
        if not (np.isfinite(lo) and np.isfinite(hi)) or lo >= hi:
            raise ValueError("lag_window must be a finite (low, high) pair with low < high.")
        valid &= (result.lags >= lo) & (result.lags <= hi)

    idx = np.flatnonzero(valid)
    if len(idx) < 2:
        raise ValueError("Need at least 2 valid ZDCF bins inside lag_window for peak likelihood.")

    lags = result.lags[idx]
    r_sub = np.clip(result.r[idx], -1.0 + 1.0e-12, 1.0 - 1.0e-12)
    z_obs = np.arctanh(r_sub)
    n_sub = result.n_pairs[idx]
    edges_sub = result.bin_edges[idx]

    # Expand u_limit if any observed |z_obs| approaches it
    u_max = max(float(u_limit), float(np.max(np.abs(z_obs))) + 3.0)
    u_grid = np.linspace(-u_max, u_max, grid_size)
    du = float(u_grid[1] - u_grid[0])
    rho_u = np.tanh(u_grid)  # (G,)

    # Evaluate z_bar(tanh u, n_i) and s_z(tanh u, n_i) on (n_b, G)
    n_b = len(idx)
    z_bar_mat, s_z_mat, _, _ = zdcf_fisher_moments(rho_u[None, :], n_sub[:, None])
    log_g = (
        -0.5 * ((z_obs[:, None] - z_bar_mat) / s_z_mat) ** 2
        - np.log(s_z_mat)
        - 0.5 * np.log(2.0 * np.pi)
    )
    # Stabilize per-bin density normalization over the u-grid
    row_max = np.max(log_g, axis=1, keepdims=True)
    g_unnorm = np.exp(log_g - row_max)
    g_area = np.trapezoid(g_unnorm, dx=du, axis=1)[:, None]
    if np.any(g_area <= 0.0) or not np.all(np.isfinite(g_area)):
        raise ValueError("Degenerate bin likelihood density in zdcf_peak_likelihood.")
    g_norm = g_unnorm / g_area

    # Cumulative distribution G_j(u) = int_{-u_max}^u g_j(v) dv via trapezoid rule
    trap_step = 0.5 * (g_norm[:, :-1] + g_norm[:, 1:]) * du
    cdf_g = np.concatenate((np.zeros((n_b, 1), dtype=float), np.cumsum(trap_step, axis=1)), axis=1)
    cdf_g = np.clip(cdf_g, 0.0, 1.0)
    # Floor tiny positive value inside log to avoid -inf where CDF is strictly 0
    with np.errstate(divide="ignore"):
        log_cdf = np.where(cdf_g > 0.0, np.log(cdf_g), -1.0e300)

    like = np.empty(n_b, dtype=float)
    for i in range(n_b):
        # Product over j != i of G_j(u) in log space
        sum_log_other = np.sum(log_cdf, axis=0) - log_cdf[i, :]
        # Zero out grid points where any other bin's CDF is strictly 0
        valid_u = sum_log_other > -1.0e200
        if not np.any(valid_u):
            like[i] = 0.0
            continue
        integrand = np.zeros(grid_size, dtype=float)
        integrand[valid_u] = g_norm[i, valid_u] * np.exp(sum_log_other[valid_u])
        like[i] = float(np.trapezoid(integrand, dx=du))

    l_sum = float(np.sum(like))
    if l_sum <= 0.0 or not np.isfinite(l_sum):
        raise ValueError("Peak likelihood integration collapsed to zero.")
    like_prob = like / l_sum

    ml_idx = int(np.argmax(like_prob))
    peak_lag = float(lags[ml_idx])

    # Detect multimodality (any secondary local maximum > 20% of global maximum)
    local_max_indices = [
        k
        for k in range(n_b)
        if (k == 0 or like_prob[k] >= like_prob[k - 1])
        and (k == n_b - 1 or like_prob[k] >= like_prob[k + 1])
        and like_prob[k] > 0.20 * like_prob[ml_idx]
    ]
    multimodal = len(local_max_indices) > 1

    # Piecewise-uniform lag cell boundaries around each bin center
    cell_edges = np.empty(n_b + 1, dtype=float)
    cell_edges[1:-1] = 0.5 * (lags[:-1] + lags[1:])
    left_half = max(
        0.5 * (edges_sub[0, 1] - edges_sub[0, 0]),
        0.5 * (lags[1] - lags[0]),
    )
    right_half = max(
        0.5 * (edges_sub[-1, 1] - edges_sub[-1, 0]),
        0.5 * (lags[-1] - lags[-2]),
    )
    cell_edges[0] = lags[0] - left_half
    cell_edges[-1] = lags[-1] + right_half

    cdf_edges = np.concatenate(([0.0], np.cumsum(like_prob)))
    cdf_edges[-1] = 1.0
    w_ml = cell_edges[ml_idx + 1] - cell_edges[ml_idx]
    frac_ml = float(np.clip((peak_lag - cell_edges[ml_idx]) / w_ml, 0.0, 1.0))
    cdf_peak = float(cdf_edges[ml_idx] + frac_ml * like_prob[ml_idx])

    target_one_side = 0.3413447461
    c_lo_raw = cdf_peak - target_one_side
    c_hi_raw = cdf_peak + target_one_side
    edge_truncated = bool(c_lo_raw < 0.0 or c_hi_raw > 1.0)
    c_lo = max(0.0, c_lo_raw)
    c_hi = min(1.0, c_hi_raw)
    lag_lo = float(np.interp(c_lo, cdf_edges, cell_edges))
    lag_hi = float(np.interp(c_hi, cdf_edges, cell_edges))

    # Minimum resolution floor of the ML bin width (Alexander 2013 Sec. 4.2)
    min_half_minus = max(0.0, peak_lag - float(edges_sub[ml_idx, 0]))
    min_half_plus = max(0.0, float(edges_sub[ml_idx, 1]) - peak_lag)
    err_minus = max(peak_lag - lag_lo, min_half_minus)
    err_plus = max(lag_hi - peak_lag, min_half_plus)

    # Actual enclosed probability of [peak_lag - err_minus, peak_lag + err_plus]
    cdf_at_lo = float(np.interp(peak_lag - err_minus, cell_edges, cdf_edges))
    cdf_at_hi = float(np.interp(peak_lag + err_plus, cell_edges, cdf_edges))
    enclosed_prob = float(np.clip(cdf_at_hi - cdf_at_lo, 0.0, 1.0))

    return PeakLagResult(
        peak_lag=peak_lag,
        err_minus=float(err_minus),
        err_plus=float(err_plus),
        ml_index=ml_idx,
        lags=lags,
        likelihood=like_prob,
        enclosed_probability=enclosed_prob,
        edge_truncated=edge_truncated,
        multimodal=multimodal,
    )


def iccf_centroid(
    t1: np.ndarray,
    y1: np.ndarray,
    t2: np.ndarray,
    y2: np.ndarray,
    lags: np.ndarray,
    *,
    threshold: float = 0.8,
) -> ICCFResult:
    """Two-way linear-interpolation CCF (Peterson et al. 1998) peak and centroid.

    Positive lag means ``y2`` lags behind ``y1`` (evaluating ``y2(t1 + lag)``
    and ``y1(t2 - lag)`` on their respective overlap domains and averaging).
    When no strictly positive correlation exists, ``has_positive_peak=False``
    and ``centroid_lag=nan``.
    """
    t1_a, _ = _as_finite_float_array(t1, "t1")
    y1_a, _ = _as_finite_float_array(y1, "y1")
    t2_a, _ = _as_finite_float_array(t2, "t2")
    y2_a, _ = _as_finite_float_array(y2, "y2")
    lag_a, _ = _as_finite_float_array(lags, "lags")
    if t1_a.ndim != 1 or y1_a.ndim != 1 or t2_a.ndim != 1 or y2_a.ndim != 1 or lag_a.ndim != 1:
        raise ValueError("All inputs to iccf_centroid must be 1D arrays.")
    if len(t1_a) != len(y1_a) or len(t2_a) != len(y2_a):
        raise ValueError("Time and flux arrays must have matching lengths.")
    if len(t1_a) < 3 or len(t2_a) < 3:
        raise ValueError("Light curves must have at least 3 samples.")
    if len(lag_a) < 2 or np.any(np.diff(lag_a) <= 0.0):
        raise ValueError("lags must be strictly increasing with at least 2 points.")
    if not (0.0 < threshold < 1.0):
        raise ValueError("threshold must lie strictly in (0, 1).")

    o1 = np.argsort(t1_a)
    o2 = np.argsort(t2_a)
    t1_s, y1_s = t1_a[o1], y1_a[o1]
    t2_s, y2_s = t2_a[o2], y2_a[o2]
    if np.any(np.diff(t1_s) <= 0.0) or np.any(np.diff(t2_s) <= 0.0):
        raise ValueError("Light curve timestamps must be strictly increasing for ICCF.")

    r_out = np.full(len(lag_a), np.nan, dtype=float)
    for idx, tau in enumerate(lag_a):
        t1_shifted = t1_s + tau
        m1 = (t1_shifted >= t2_s[0]) & (t1_shifted <= t2_s[-1])
        r12 = (
            _pearson_safe(y1_s[m1], np.interp(t1_shifted[m1], t2_s, y2_s))
            if int(np.sum(m1)) >= 3
            else np.nan
        )

        t2_shifted = t2_s - tau
        m2 = (t2_shifted >= t1_s[0]) & (t2_shifted <= t1_s[-1])
        r21 = (
            _pearson_safe(np.interp(t2_shifted[m2], t1_s, y1_s), y2_s[m2])
            if int(np.sum(m2)) >= 3
            else np.nan
        )

        if np.isfinite(r12) and np.isfinite(r21):
            r_out[idx] = 0.5 * (r12 + r21)
        elif np.isfinite(r12):
            r_out[idx] = r12
        elif np.isfinite(r21):
            r_out[idx] = r21

    finite = np.isfinite(r_out)
    if not np.any(finite):
        return ICCFResult(
            lags=lag_a,
            r=r_out,
            peak_lag=np.nan,
            peak_r=np.nan,
            centroid_lag=np.nan,
            has_positive_peak=False,
        )

    peak_idx = int(np.nanargmax(r_out))
    peak_lag = float(lag_a[peak_idx])
    peak_r = float(r_out[peak_idx])
    if peak_r <= 0.0:
        return ICCFResult(
            lags=lag_a,
            r=r_out,
            peak_lag=peak_lag,
            peak_r=peak_r,
            centroid_lag=np.nan,
            has_positive_peak=False,
        )

    cut = threshold * peak_r
    lo_i = peak_idx
    while lo_i > 0 and np.isfinite(r_out[lo_i - 1]) and r_out[lo_i - 1] >= cut:
        lo_i -= 1
    hi_i = peak_idx
    while hi_i < len(lag_a) - 1 and np.isfinite(r_out[hi_i + 1]) and r_out[hi_i + 1] >= cut:
        hi_i += 1
    sl = slice(lo_i, hi_i + 1)
    weights = np.maximum(r_out[sl], 0.0)
    w_sum = float(np.sum(weights))
    centroid_lag = float(np.sum(lag_a[sl] * weights) / w_sum) if w_sum > 0.0 else peak_lag

    return ICCFResult(
        lags=lag_a,
        r=r_out,
        peak_lag=peak_lag,
        peak_r=peak_r,
        centroid_lag=centroid_lag,
        has_positive_peak=True,
    )


def ar1_red_noise(rng: np.random.Generator, n: int, sigma: float, phi: float) -> np.ndarray:
    """Stationary zero-mean AR(1) red noise with marginal standard deviation ``sigma``.

    Generates ``x_0 ~ N(0, sigma^2)`` and ``x_i = phi * x_{i-1} + e_i`` with
    innovations ``e_i ~ N(0, sigma^2 (1 - phi^2))`` so every sample has variance
    ``sigma^2`` and lag-k autocorrelation ``phi^k``. Requires ``|phi| < 1``.
    Random draws are consumed in a fixed order (all ``n`` innovations first,
    then ``x_0``), so results are reproducible for a given generator state.
    """
    eps = rng.normal(0.0, sigma * np.sqrt(1.0 - phi * phi), n)
    out = np.empty(n, dtype=float)
    out[0] = rng.normal(0.0, sigma)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + eps[i]
    return out


def split_normal_loglike(
    y_model: np.ndarray,
    y_obs: np.ndarray,
    err_lo: np.ndarray,
    err_hi: np.ndarray,
) -> np.ndarray:
    """Split-normal (asymmetric-error) Gaussian log-likelihood summed over the last axis.

    For each residual ``d = y_model - y_obs`` uses ``err_hi`` when ``d >= 0``
    (model above the measurement) and ``err_lo`` otherwise, returning
    ``-0.5 * sum((d / sigma)^2, axis=-1)`` without the normalization constant.
    ``y_obs``, ``err_lo``, and ``err_hi`` broadcast against ``y_model``.
    """
    resid = y_model - y_obs
    sig = np.where(resid >= 0.0, err_hi, err_lo)
    return -0.5 * np.sum((resid / sig) ** 2, axis=-1)


def weighted_quantiles(
    x: np.ndarray,
    weights: np.ndarray,
    quantiles: tuple[float, ...] = (0.15, 0.50, 0.85),
) -> tuple[float, ...]:
    """Weighted sample quantiles by linear interpolation of the cumulative weight.

    Sorts ``x``, normalizes the cumulative float64 weights to end at 1, and linearly
    interpolates the requested ``quantiles`` (default ``(0.15, 0.50, 0.85)``,
    the 70% central credible convention of Russell et al. 2024). Raises ``ValueError``
    for non-finite, negative, empty, or zero-sum weights.
    """
    xa, _ = _as_finite_float_array(x, "x")
    wa, _ = _as_finite_float_array(weights, "weights")
    if xa.ndim != 1 or wa.ndim != 1 or xa.size != wa.size or xa.size == 0:
        raise ValueError("x and weights must be non-empty 1D arrays of equal length")
    if np.any(wa < 0.0):
        raise ValueError("weights must be non-negative")
    w_sum = float(np.sum(wa))
    if w_sum <= 0.0:
        raise ValueError("sum of weights must be strictly positive")
    order = np.argsort(xa)
    cw = np.cumsum(wa[order], dtype=float)
    cw /= cw[-1]
    return tuple(float(v) for v in np.interp(quantiles, cw, xa[order]))


def sample_truncated_normal(
    rng: np.random.Generator, mean: float, std: float, lo: float, hi: float, n: int
) -> tuple[np.ndarray, float]:
    """Exact inverse-CDF truncated Gaussian sampling on ``[lo, hi]``.

    Uses fast direct ``erf``/``ndtri`` inversion on in-body intervals
    (``|a|, |b| <= 6``) and falls back to tail-stable ``scipy.stats.truncnorm``
    plus ``log_ndtr`` mass computation in extreme far tails so draws never
    leave ``[lo, hi]``. Returns ``(draws, rejected_mass)`` where
    ``rejected_mass = 1 - P(lo <= X <= hi)``.
    """
    if not (np.isfinite(mean) and np.isfinite(std) and np.isfinite(lo) and np.isfinite(hi)):
        raise ValueError("mean, std, lo, and hi must be finite")
    if std <= 0.0:
        raise ValueError(f"std must be strictly positive, got {std}")
    if not (lo < hi):
        raise ValueError(f"lo must be strictly less than hi, got [{lo}, {hi}]")
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    a = (lo - mean) / std
    b = (hi - mean) / std
    if abs(a) <= 6.0 and abs(b) <= 6.0:
        inv_sqrt2 = 1.0 / np.sqrt(2.0)
        cdf_lo = 0.5 * (1.0 + erf(a * inv_sqrt2))
        cdf_hi = 0.5 * (1.0 + erf(b * inv_sqrt2))
        kept = float(cdf_hi - cdf_lo)
        u = rng.uniform(cdf_lo, cdf_hi, n)
        draws = mean + std * ndtri(np.clip(u, 1e-15, 1.0 - 1e-15))
        return draws, 1.0 - kept
    # Tail-stable branch for extreme truncation (e.g., [9, 10] sigma where erf saturates).
    if a > 0.0:
        log_hi = float(log_ndtr(-a))
        log_lo = float(log_ndtr(-b))
    else:
        log_hi = float(log_ndtr(b))
        log_lo = float(log_ndtr(a))
    kept = float(np.exp(log_hi) * (-np.expm1(log_lo - log_hi)))
    draws = np.asarray(
        truncnorm.rvs(a, b, loc=mean, scale=std, size=n, random_state=rng), dtype=float
    )
    draws = np.clip(draws, lo, hi)
    return draws, 1.0 - kept
