"""Spherical sky geometry, synthetic null populations, and on/off catalog association tests.

General-purpose primitives for testing whether one sky catalog (e.g. a population of
binaries, pulsars or AGN) lies closer to another catalog (e.g. unassociated gamma-ray
sources) than expected by chance:

- Vincenty great-circle separations and East-of-North position angles.
- A Galactic-plane null population drawn from a 2D Gaussian KDE of the real sample,
  with exact rejection of the latitude band and Galactic-Centre exclusion cuts.
- The Poisson on/off profile-likelihood test statistic (WStat; Li & Ma 1983 Eq. 17)
  with all count boundaries handled analytically.
- Binned separation-distribution comparison against an OFF-normalized synthetic
  expectation with three explicit significance conventions.
- Two-sided jet-cone coincidence counting.

Conventions
-----------
All angles are in degrees. Longitude/latitude pairs may be (RA, Dec) or (l, b) as long
as both catalogs share the frame. Position angles are measured from North through East
in ``[0, 360)``. On/off notation follows gamma-ray astronomy: ``n_on`` counts in the
signal region, ``n_off`` counts in the background-only measurement and ``alpha`` the
on/off exposure ratio, so the null expectation in the ON region is ``alpha * n_off``.

Failure boundaries
------------------
The WStat significance ``sqrt(TS)`` is a 1-degree-of-freedom quantity; summing per-bin
``TS`` over ``k`` bins produces a statistic that is asymptotically chi-square with
``k`` degrees of freedom, which ``on_off_separation_analysis`` reports separately.
Asymptotic (Wilks) calibration is poor for ON counts of a few events. The KDE null
reproduces the sample's smoothed sky density only; it carries no physical population
model.

References
----------
- Vincenty (1975), Survey Review 23, 88
- Li & Ma (1983), ApJ 272, 317
- Cash (1979), ApJ 228, 939
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtri, xlogy
from scipy.stats import chi2, gaussian_kde

__all__ = [
    "OnOffAssociationResult",
    "EmpiricalNullResult",
    "angular_separation_deg",
    "position_angle_deg",
    "icrs_to_galactic_deg",
    "galactic_to_icrs_deg",
    "scramble_galactic_longitude",
    "empirical_tail_probability",
    "galactic_plane_kde_sample",
    "wstat_profile_ts",
    "on_off_separation_analysis",
    "source_level_empirical_null",
    "jet_cone_coincidence_counts",
]

# Exact double-precision ICRS -> Galactic orthogonal rotation matrix (IAU/Hipparcos J2000).
_ICRS_TO_GAL = np.array(
    [
        [-0.054875657712591681, -0.87343705195561627, -0.48383507361671552],
        [0.49410943719272749, -0.44482972122329517, 0.7469821839866676],
        [-0.86766613755965871, -0.19807633727300081, 0.45598381368730173],
    ],
    dtype=float,
)


def angular_separation_deg(
    lon1: ArrayLike, lat1: ArrayLike, lon2: ArrayLike, lat2: ArrayLike
) -> np.ndarray:
    """Great-circle separation by the Vincenty formula (stable from 0 to 180 degrees).

    Args:
        lon1: Longitude of the first point(s) [deg].
        lat1: Latitude of the first point(s) [deg].
        lon2: Longitude of the second point(s) [deg].
        lat2: Latitude of the second point(s) [deg].

    Returns:
        Separation [deg] with the broadcast shape of the inputs.
    """
    l1, b1, l2, b2 = (np.radians(np.asarray(a, dtype=float)) for a in (lon1, lat1, lon2, lat2))
    dlon = l2 - l1
    sin_b1, cos_b1 = np.sin(b1), np.cos(b1)
    sin_b2, cos_b2 = np.sin(b2), np.cos(b2)
    cos_dlon = np.cos(dlon)
    num1 = cos_b2 * np.sin(dlon)
    num2 = cos_b1 * sin_b2 - sin_b1 * cos_b2 * cos_dlon
    den = sin_b1 * sin_b2 + cos_b1 * cos_b2 * cos_dlon
    return np.degrees(np.arctan2(np.hypot(num1, num2), den))


def position_angle_deg(
    lon1: ArrayLike, lat1: ArrayLike, lon2: ArrayLike, lat2: ArrayLike
) -> np.ndarray:
    """Position angle of point 2 as seen from point 1, East of North, in ``[0, 360)``.

    Args:
        lon1: Longitude of the reference point(s) [deg].
        lat1: Latitude of the reference point(s) [deg].
        lon2: Longitude of the target point(s) [deg].
        lat2: Latitude of the target point(s) [deg].

    Returns:
        Position angle [deg] with the broadcast shape of the inputs. Undefined
        (returns 0) for coincident points.
    """
    l1, b1, l2, b2 = (np.radians(np.asarray(a, dtype=float)) for a in (lon1, lat1, lon2, lat2))
    dlon = l2 - l1
    y = np.sin(dlon) * np.cos(b2)
    x = np.cos(b1) * np.sin(b2) - np.sin(b1) * np.cos(b2) * np.cos(dlon)
    pa = np.degrees(np.arctan2(y, x)) % 360.0
    return np.where(pa >= 360.0, 0.0, pa)


def _wrap180(lon_deg: np.ndarray) -> np.ndarray:
    """Wrap longitudes to `[-180, 180)`."""
    return (np.asarray(lon_deg, dtype=float) + 180.0) % 360.0 - 180.0


def _sph_to_cart(lon_deg: np.ndarray, lat_deg: np.ndarray) -> np.ndarray:
    """Convert spherical coordinates `(lon_deg, lat_deg)` to unit 3-vectors `(..., 3)`."""
    lon = np.radians(lon_deg)
    lat = np.radians(lat_deg)
    cos_lat = np.cos(lat)
    return np.stack([cos_lat * np.cos(lon), cos_lat * np.sin(lon), np.sin(lat)], axis=-1)


def _cart_to_sph(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert unit 3-vectors `(..., 3)` to `(lon_deg in [0, 360), lat_deg in [-90, 90])`."""
    lon = np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0])) % 360.0
    lon = np.where(lon >= 360.0, 0.0, lon)
    lat = np.degrees(np.arcsin(np.clip(xyz[..., 2], -1.0, 1.0)))
    return lon, lat


def icrs_to_galactic_deg(ra_deg: ArrayLike, dec_deg: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Convert ICRS J2000 `(ra_deg, dec_deg)` to Galactic `(l_deg, b_deg)` in degrees.

    Uses the exact orthogonal ICRS-to-Galactic J2000 rotation matrix (agreement with
    Astropy's `ICRS` -> `Galactic` frame is better than `1e-11 deg`).

    Args:
        ra_deg: Right ascension [deg].
        dec_deg: Declination [deg].

    Returns:
        `(l_deg, b_deg)` arrays with `l_deg` in `[0, 360)` and `b_deg` in `[-90, 90]`.
    """
    ra, dec = np.broadcast_arrays(np.asarray(ra_deg, dtype=float), np.asarray(dec_deg, dtype=float))
    if not (np.all(np.isfinite(ra)) and np.all(np.isfinite(dec))):
        raise ValueError("ICRS coordinates must be finite")
    xyz_gal = _sph_to_cart(ra, dec) @ _ICRS_TO_GAL.T
    return _cart_to_sph(xyz_gal)


def galactic_to_icrs_deg(l_deg: ArrayLike, b_deg: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Convert Galactic `(l_deg, b_deg)` to ICRS J2000 `(ra_deg, dec_deg)` in degrees.

    Args:
        l_deg: Galactic longitude [deg].
        b_deg: Galactic latitude [deg].

    Returns:
        `(ra_deg, dec_deg)` arrays with `ra_deg` in `[0, 360)` and `dec_deg` in `[-90, 90]`.
    """
    l_arr, b_arr = np.broadcast_arrays(
        np.asarray(l_deg, dtype=float), np.asarray(b_deg, dtype=float)
    )
    if not (np.all(np.isfinite(l_arr)) and np.all(np.isfinite(b_arr))):
        raise ValueError("Galactic coordinates must be finite")
    xyz_icrs = _sph_to_cart(l_arr, b_arr) @ _ICRS_TO_GAL
    return _cart_to_sph(xyz_icrs)


def scramble_galactic_longitude(
    ra_deg: ArrayLike,
    dec_deg: ArrayLike,
    *,
    n_trials: int = 1,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Randomize Galactic longitude `l ~ U(0, 360)` while preserving exact latitude `b`.

    Preserves the extragalactic latitude selection function (such as Galactic-plane
    avoidance) while breaking longitudinal associations with fixed sky regions.

    Args:
        ra_deg: Source ICRS right ascensions [deg], 1D array of shape `(n_sources,)`.
        dec_deg: Source ICRS declinations [deg], 1D array of shape `(n_sources,)`.
        n_trials: Number of independent randomized sky realizations (`>= 1`).
        rng: Optional NumPy random generator.

    Returns:
        `(ra_scrambled, dec_scrambled)` arrays of shape `(n_trials, n_sources)` [deg].
    """
    ra = np.asarray(ra_deg, dtype=float).ravel()
    dec = np.asarray(dec_deg, dtype=float).ravel()
    if ra.size != dec.size or ra.size == 0:
        raise ValueError("ra_deg and dec_deg must be non-empty 1D arrays of equal length")
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    _, b_deg = icrs_to_galactic_deg(ra, dec)
    gen = np.random.default_rng() if rng is None else rng
    l_rand = gen.uniform(0.0, 360.0, size=(n_trials, ra.size))
    b_rep = np.broadcast_to(b_deg[None, :], (n_trials, ra.size))
    return galactic_to_icrs_deg(l_rand, b_rep)


def empirical_tail_probability(
    observed: float,
    null_samples: ArrayLike,
    *,
    tail: Literal["greater", "less", "two-sided"] = "greater",
    tol: float = 1e-12,
) -> dict[str, float]:
    """Compute raw and `+1`-smoothed empirical tail probabilities and Gaussian sigmas.

    Args:
        observed: Observed test statistic value (must be finite).
        null_samples: 1D array of finite null-distribution realizations.
        tail: Tail convention (`"greater"`, `"less"`, or `"two-sided"`).
        tol: Numerical tie tolerance applied to tail inequalities.

    Returns:
        Dictionary containing `p_value`, `p_value_plus1`, `sigma`, `sigma_plus1`,
        `null_mean`, `null_var`, and `n_trials`.
    """
    obs = float(observed)
    samples = np.asarray(null_samples, dtype=float).ravel()
    if not np.isfinite(obs):
        raise ValueError("observed statistic must be finite")
    if samples.size == 0 or not np.all(np.isfinite(samples)):
        raise ValueError("null_samples must be non-empty and finite")
    if tail not in {"greater", "less", "two-sided"}:
        raise ValueError("tail must be 'greater', 'less', or 'two-sided'")

    n = int(samples.size)
    if tail == "greater":
        k = int(np.count_nonzero(samples >= obs - tol))
    elif tail == "less":
        k = int(np.count_nonzero(samples <= obs + tol))
    else:
        k = int(np.count_nonzero(np.abs(samples) >= abs(obs) - tol))

    p_raw = k / n
    p_plus1 = (k + 1) / (n + 1)

    def _p_to_sigma(p: float) -> float:
        if tail == "two-sided":
            if p <= 0.0:
                return float("inf")
            if p >= 1.0:
                return 0.0
            return float(-ndtri(0.5 * p))
        if p <= 0.0:
            return float("inf")
        if p >= 1.0:
            return float("-inf")
        return float(-ndtri(p))

    return {
        "p_value": float(p_raw),
        "p_value_plus1": float(p_plus1),
        "sigma": _p_to_sigma(p_raw),
        "sigma_plus1": _p_to_sigma(p_plus1),
        "null_mean": float(np.mean(samples)),
        "null_var": float(np.var(samples)),
        "n_trials": float(n),
    }


def galactic_plane_kde_sample(
    l_deg: ArrayLike,
    b_deg: ArrayLike,
    n_samples: int,
    *,
    max_abs_b: float = 20.0,
    min_gc_sep_deg: float = 4.0,
    bw_method: str | float = "scott",
    bw_scale: float = 1.0,
    seed: int = 0,
    max_iters: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic Galactic-plane population from a 2D Gaussian KDE of a real sample.

    The KDE is built on ``(l, b)`` with ``l`` wrapped to ``[-180, 180)`` (so the
    Galactic Centre region is contiguous) using ``scipy.stats.gaussian_kde``. Draws are
    accepted only if ``-180 <= l < 180`` (no wrapping of KDE tails), ``|b| < max_abs_b``
    and the great-circle distance to ``(l, b) = (0, 0)`` exceeds ``min_gc_sep_deg``;
    rejected draws are replaced until ``n_samples`` are accepted. The accepted sample is
    therefore an exact draw from the KDE density restricted to the selection region.

    Args:
        l_deg: Galactic longitudes of the real sample [deg], any wrapping.
        b_deg: Galactic latitudes of the real sample [deg].
        n_samples: Number of accepted synthetic sources.
        max_abs_b: Latitude cut [deg] (strict ``|b| < max_abs_b``).
        min_gc_sep_deg: Galactic-Centre exclusion radius [deg] (strict ``>``).
        bw_method: Bandwidth rule passed to ``gaussian_kde`` (``"scott"``,
            ``"silverman"`` or a scalar factor).
        bw_scale: Multiplier applied to the resulting KDE factor (bandwidth audit).
        seed: Seed for ``numpy.random.default_rng``.

    Returns:
        ``(l, b)`` arrays of shape ``(n_samples,)`` with ``l`` in ``[0, 360)``.
    """
    data = np.vstack([_wrap180(l_deg), np.asarray(b_deg, dtype=float)])
    if data.shape[1] < 3 or not np.all(np.isfinite(data)):
        raise ValueError("need at least 3 finite (l, b) points")
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    if max_abs_b <= 0.0 or max_abs_b > 90.0:
        raise ValueError("max_abs_b must lie in (0, 90]")
    if min_gc_sep_deg < 0.0 or min_gc_sep_deg >= 180.0:
        raise ValueError("min_gc_sep_deg must lie in [0, 180)")
    if bw_scale <= 0.0:
        raise ValueError("bw_scale must be positive")
    kde = gaussian_kde(data, bw_method=bw_method)
    if bw_scale != 1.0:
        kde.set_bandwidth(kde.factor * bw_scale)
    rng = np.random.default_rng(seed)
    kept_l: list[np.ndarray] = []
    kept_b: list[np.ndarray] = []
    n_kept = 0
    for _ in range(max_iters):
        if n_kept >= n_samples:
            break
        l_s, b_s = kde.resample(max(2 * (n_samples - n_kept), 1024), seed=rng)
        ok = (l_s >= -180.0) & (l_s < 180.0) & (np.abs(b_s) < max_abs_b)
        ok &= angular_separation_deg(l_s, b_s, 0.0, 0.0) > min_gc_sep_deg
        kept_l.append(l_s[ok])
        kept_b.append(b_s[ok])
        n_kept += int(ok.sum())
    if n_kept < n_samples:
        raise ValueError("KDE rejection sampling did not reach n_samples within max_iters")
    l_out = np.concatenate(kept_l)[:n_samples]
    b_out = np.concatenate(kept_b)[:n_samples]
    return l_out % 360.0, b_out


def wstat_profile_ts(
    n_on: ArrayLike, n_off: ArrayLike, alpha: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    """Poisson on/off profile-likelihood test statistic with unknown background (WStat).

    ``TS = 2 [n_on ln((1 + a) n_on / (a (n_on + n_off)))
    + n_off ln((1 + a) n_off / (n_on + n_off))]`` with ``a = alpha``, i.e. the square of
    Li & Ma (1983) Eq. (17). This equals ``-2 ln`` of the likelihood ratio between the
    background-only fit and the free-signal fit (signal allowed to be negative), the
    ``ts`` attribute of the WStat counts statistic in common gamma-ray software.
    Boundaries follow from ``0 ln 0 = 0``: ``n_on = 0`` gives ``2 n_off ln(1 + a)``,
    ``n_off = 0`` gives ``2 n_on ln((1 + a) / a)``, ``n_on = n_off = 0`` gives 0.

    Args:
        n_on: Counts in the ON region (non-negative, need not be integer).
        n_off: Counts in the OFF measurement (non-negative).
        alpha: Positive ON/OFF exposure ratio; the null ON expectation is
            ``alpha * n_off``.

    Returns:
        `(ts, signed_sigma)` arrays with `signed_sigma = sign(n_on - alpha n_off) * sqrt(ts)`.
        Rounding-level negative `ts` (exact zero excess) is set to 0.
    """
    n1 = np.asarray(n_on, dtype=float)
    n2 = np.asarray(n_off, dtype=float)
    a = np.asarray(alpha, dtype=float)
    if not (np.all(np.isfinite(n1)) and np.all(np.isfinite(n2)) and np.all(np.isfinite(a))):
        raise ValueError("counts and alpha must be finite")
    if np.any(n1 < 0.0) or np.any(n2 < 0.0) or np.any(a <= 0.0):
        raise ValueError("counts must be non-negative and alpha positive")
    total = n1 + n2
    safe_total = np.where(total > 0.0, total, 1.0)
    arg_on = np.where(n1 > 0.0, (1.0 + a) * n1 / (a * safe_total), 1.0)
    arg_off = np.where(n2 > 0.0, (1.0 + a) * n2 / safe_total, 1.0)
    ts = np.maximum(2.0 * (xlogy(n1, arg_on) + xlogy(n2, arg_off)), 0.0)
    return ts, np.sign(n1 - a * n2) * np.sqrt(ts)


@dataclass(frozen=True)
class OnOffAssociationResult:
    """Binned separation-distribution comparison against an OFF-normalized expectation.

    Attributes:
        bin_edges: Separation bin edges [deg], shape ``(m + 1,)``.
        bin_centers: Arithmetic bin centres [deg], shape ``(m,)``.
        obs_counts: Observed pair counts per bin.
        sim_counts: Synthetic pair counts per bin.
        expected_counts: ``alpha * sim_counts``.
        bin_ts: Per-bin WStat ``TS``.
        bin_sigma: Per-bin signed ``sqrt(TS)``.
        on_bins: Boolean mask of bins whose centre lies in the ON window.
        off_bins: Boolean mask of bins whose centre lies in the OFF window.
        n_obs_off: Observed separations inside the OFF window (raw, unbinned).
        n_sim_off: Synthetic separations inside the OFF window (raw, unbinned).
        alpha: OFF normalization ``n_obs_off / n_sim_off``.
        ts_sum: Sum of ``bin_ts`` over ON bins with ``obs_counts > 0`` (figure convention).
        n_on_bins_nonzero: Number of bins entering ``ts_sum``.
        sigma_sum_1dof: ``sqrt(ts_sum)`` (treats the sum as 1 degree of freedom).
        ts_pos_sum: Sum of ``bin_ts`` over ON bins with a positive excess.
        p_chi2_k: Chi-square survival of ``ts_sum`` with ``k = n_on_bins_nonzero``.
        sigma_chi2_k: Two-sided Gaussian equivalent of ``p_chi2_k``.
        ts_sum_all_on: Sum of ``bin_ts`` over all ON bins (empty bins included).
        n_on_bins: Number of ON bins.
        p_chi2_all_on: Chi-square survival of ``ts_sum_all_on`` with ``n_on_bins`` d.o.f.
        sigma_chi2_all_on: Two-sided Gaussian equivalent of ``p_chi2_all_on``.
        n_obs_on: Observed separations inside the ON window (raw, unbinned).
        n_sim_on: Synthetic separations inside the ON window (raw, unbinned).
        expected_on: ``alpha * n_sim_on``.
        ts_pooled: Single-bin WStat ``TS`` of the pooled ON window (1 d.o.f.).
        sigma_pooled: Signed ``sqrt(ts_pooled)``.
    """

    bin_edges: np.ndarray
    bin_centers: np.ndarray
    obs_counts: np.ndarray
    sim_counts: np.ndarray
    expected_counts: np.ndarray
    bin_ts: np.ndarray
    bin_sigma: np.ndarray
    on_bins: np.ndarray
    off_bins: np.ndarray
    n_obs_off: int
    n_sim_off: int
    alpha: float
    ts_sum: float
    n_on_bins_nonzero: int
    sigma_sum_1dof: float
    ts_pos_sum: float
    p_chi2_k: float
    sigma_chi2_k: float
    ts_sum_all_on: float
    n_on_bins: int
    p_chi2_all_on: float
    sigma_chi2_all_on: float
    n_obs_on: int
    n_sim_on: int
    expected_on: float
    ts_pooled: float
    sigma_pooled: float


def _chi2_sigma(ts: float, dof: int) -> tuple[float, float]:
    """Chi-square survival probability and its two-sided Gaussian equivalent."""
    if dof <= 0:
        return 1.0, 0.0
    p = float(chi2.sf(ts, dof))
    return p, float(-ndtri(0.5 * p)) if p > 0.0 else float("inf")


def on_off_separation_analysis(
    obs_sep_deg: ArrayLike,
    sim_sep_deg: ArrayLike,
    bin_edges: ArrayLike,
    *,
    on_range: tuple[float, float] = (0.0, 1.0),
    off_range: tuple[float, float] = (4.0, 20.0),
) -> OnOffAssociationResult:
    """Compare observed and synthetic pair-separation distributions with WStat.

    The synthetic distribution is normalized to the observed one in the OFF window
    (``alpha = n_obs_off / n_sim_off`` from raw separations in
    ``off_range[0] <= s < off_range[1]``), and the ON window is tested three ways:

    1. Figure convention: per-bin WStat ``TS`` summed over ON bins that contain at
       least one observed pair (``ts_sum``), converted as ``sqrt(ts_sum)``.
    2. The same sum referred to a chi-square with ``k`` = number of summed bins.
    3. A single pooled ON bin (raw counts in ``on_range``) with 1 degree of freedom.

    A bin belongs to a window if its arithmetic centre lies in ``[lo, hi)``; ON/OFF
    totals for ``alpha`` and the pooled test use the raw separations, so they do not
    depend on whether the bin edges align with the window limits.

    Args:
        obs_sep_deg: Observed pair separations [deg], 1D.
        sim_sep_deg: Synthetic pair separations [deg], 1D (any number of pairs).
        bin_edges: Increasing separation bin edges [deg].
        on_range: ON window ``(lo, hi)`` [deg].
        off_range: OFF (normalization) window ``(lo, hi)`` [deg].

    Returns:
        ``OnOffAssociationResult``.

    Raises:
        ValueError: If the OFF window contains no observed or no synthetic pairs.
    """
    obs = np.asarray(obs_sep_deg, dtype=float).ravel()
    sim = np.asarray(sim_sep_deg, dtype=float).ravel()
    edges = np.asarray(bin_edges, dtype=float)
    if not (np.all(np.isfinite(obs)) and np.all(np.isfinite(sim)) and np.all(np.isfinite(edges))):
        raise ValueError("separations and bin_edges must be finite")
    if edges.ndim != 1 or edges.size < 2 or np.any(np.diff(edges) <= 0.0):
        raise ValueError("bin_edges must be strictly increasing with at least 2 entries")

    def in_window(s: np.ndarray, window: tuple[float, float]) -> np.ndarray:
        return (s >= window[0]) & (s < window[1])

    n_obs_off = int(np.count_nonzero(in_window(obs, off_range)))
    n_sim_off = int(np.count_nonzero(in_window(sim, off_range)))
    if n_obs_off == 0 or n_sim_off == 0:
        raise ValueError("OFF window must contain observed and synthetic pairs")
    alpha = n_obs_off / n_sim_off

    obs_counts = np.histogram(obs, bins=edges)[0].astype(float)
    sim_counts = np.histogram(sim, bins=edges)[0].astype(float)
    expected = alpha * sim_counts
    bin_ts, bin_sigma = wstat_profile_ts(obs_counts, sim_counts, alpha)
    centers = 0.5 * (edges[:-1] + edges[1:])
    on_bins = in_window(centers, on_range)
    off_bins = in_window(centers, off_range)

    nonzero = on_bins & (obs_counts > 0)
    ts_sum = float(bin_ts[nonzero].sum())
    k = int(nonzero.sum())
    p_k, sigma_k = _chi2_sigma(ts_sum, k)
    ts_pos_sum = float(bin_ts[on_bins & (obs_counts > expected)].sum())
    ts_all = float(bin_ts[on_bins].sum())
    n_on_bins = int(on_bins.sum())
    p_all, sigma_all = _chi2_sigma(ts_all, n_on_bins)

    n_obs_on = int(np.count_nonzero(in_window(obs, on_range)))
    n_sim_on = int(np.count_nonzero(in_window(sim, on_range)))
    ts_pool, sig_pool = wstat_profile_ts(n_obs_on, n_sim_on, alpha)
    return OnOffAssociationResult(
        bin_edges=edges,
        bin_centers=centers,
        obs_counts=obs_counts,
        sim_counts=sim_counts,
        expected_counts=expected,
        bin_ts=bin_ts,
        bin_sigma=bin_sigma,
        on_bins=on_bins,
        off_bins=off_bins,
        n_obs_off=n_obs_off,
        n_sim_off=n_sim_off,
        alpha=float(alpha),
        ts_sum=ts_sum,
        n_on_bins_nonzero=k,
        sigma_sum_1dof=float(np.sqrt(ts_sum)),
        ts_pos_sum=ts_pos_sum,
        p_chi2_k=p_k,
        sigma_chi2_k=sigma_k,
        ts_sum_all_on=ts_all,
        n_on_bins=n_on_bins,
        p_chi2_all_on=p_all,
        sigma_chi2_all_on=sigma_all,
        n_obs_on=n_obs_on,
        n_sim_on=n_sim_on,
        expected_on=float(alpha * n_sim_on),
        ts_pooled=float(ts_pool),
        sigma_pooled=float(sig_pool),
    )


@dataclass(frozen=True)
class EmpiricalNullResult:
    """Source-level Monte-Carlo empirical calibration for on/off spatial excess.

    Because one sky source can contribute multiple pairs against clustered targets and
    the OFF normalization ``alpha`` is estimated from the same sample, analytic Poisson
    WStat overstates significance. This dataclass reports empirical one-sided p-values
    obtained by resampling whole source catalogs of size ``n_sources`` from the null
    population and recomputing each trial's OFF-normalized pooled WStat.
    """

    n_trials: int
    n_sources: int
    obs_signed_sigma_pooled: float
    p_one_sided: float
    p_one_sided_plus1: float
    sigma_one_sided: float
    sigma_one_sided_plus1: float
    null_mean_n_on: float
    null_var_n_on: float


def source_level_empirical_null(
    pool_l_deg: ArrayLike,
    pool_b_deg: ArrayLike,
    tgt_l_deg: ArrayLike,
    tgt_b_deg: ArrayLike,
    n_sources: int,
    obs_signed_sigma_pooled: float,
    *,
    n_trials: int = 5000,
    on_range: tuple[float, float] = (0.0, 1.0),
    off_range: tuple[float, float] = (4.0, 20.0),
    seed: int = 0,
) -> EmpiricalNullResult:
    """Calibrate pooled on/off spatial excess by resampling whole null source catalogs.

    Precomputes per-source ON and OFF pair counts for a large null pool
    ``(pool_l_deg, pool_b_deg)`` against fixed targets ``(tgt_l_deg, tgt_b_deg)``, then
    draws ``n_trials`` independent synthetic catalogs of size ``n_sources`` and evaluates
    each trial's OFF-normalized pooled WStat signed significance against the full pool
    reference expectation. This accounts for multi-pair clustering per source and OFF
    normalization variance (conditional on the null pool distribution).

    Args:
        pool_l_deg: Null pool longitudes [deg], shape ``(n_pool,)``.
        pool_b_deg: Null pool latitudes [deg], shape ``(n_pool,)``.
        tgt_l_deg: Fixed target catalog longitudes [deg], shape ``(n_tgt,)``.
        tgt_b_deg: Fixed target catalog latitudes [deg], shape ``(n_tgt,)``.
        n_sources: Number of real sources per synthetic trial.
        obs_signed_sigma_pooled: Observed signed pooled WStat significance to calibrate.
        n_trials: Number of Monte-Carlo catalog trials.
        on_range: ON separation window ``(lo, hi)`` [deg].
        off_range: OFF normalization window ``(lo, hi)`` [deg].
        seed: RNG seed.

    Returns:
        ``EmpiricalNullResult`` with one-sided empirical p-values and Gaussian sigmas.
    """
    pl = np.asarray(pool_l_deg, dtype=float).ravel()
    pb = np.asarray(pool_b_deg, dtype=float).ravel()
    tl = np.asarray(tgt_l_deg, dtype=float).ravel()
    tb = np.asarray(tgt_b_deg, dtype=float).ravel()
    if pl.size < n_sources or n_sources < 1 or n_trials < 1:
        raise ValueError("invalid pool size, n_sources, or n_trials")

    n_pool = pl.size
    per_src_on = np.empty(n_pool, dtype=np.int32)
    per_src_off = np.empty(n_pool, dtype=np.int32)
    chunk = max(1, 2_000_000 // max(tl.size, 1))
    for k in range(0, n_pool, chunk):
        sl = slice(k, k + chunk)
        sep = angular_separation_deg(pl[sl, None], pb[sl, None], tl[None, :], tb[None, :])
        per_src_on[sl] = np.count_nonzero((sep >= on_range[0]) & (sep < on_range[1]), axis=1)
        per_src_off[sl] = np.count_nonzero((sep >= off_range[0]) & (sep < off_range[1]), axis=1)

    pool_on_total = float(per_src_on.sum())
    pool_off_total = float(per_src_off.sum())
    if pool_off_total <= 0.0:
        raise ValueError("null pool has zero OFF pairs")

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_pool, size=(n_trials, n_sources))
    trial_on = per_src_on[idx].sum(axis=1).astype(float)
    trial_off = per_src_off[idx].sum(axis=1).astype(float)
    valid = trial_off > 0.0
    if not np.any(valid):
        raise ValueError("no null trial had nonzero OFF pairs")
    alpha_t = trial_off[valid] / pool_off_total
    _, trial_sig = wstat_profile_ts(trial_on[valid], np.full(alpha_t.size, pool_on_total), alpha_t)
    n_valid = int(trial_sig.size)
    exceed = int(np.count_nonzero(trial_sig >= obs_signed_sigma_pooled - 1e-12))
    p_raw = exceed / n_valid
    p_plus1 = (exceed + 1) / (n_valid + 1)
    sig_raw = (
        float(-ndtri(p_raw))
        if 0.0 < p_raw < 1.0
        else (float("inf") if p_raw == 0.0 else float("-inf"))
    )
    sig_plus1 = float(-ndtri(p_plus1)) if 0.0 < p_plus1 < 1.0 else 0.0
    return EmpiricalNullResult(
        n_trials=n_valid,
        n_sources=int(n_sources),
        obs_signed_sigma_pooled=float(obs_signed_sigma_pooled),
        p_one_sided=float(p_raw),
        p_one_sided_plus1=float(p_plus1),
        sigma_one_sided=sig_raw,
        sigma_one_sided_plus1=sig_plus1,
        null_mean_n_on=float(np.mean(trial_on[valid])),
        null_var_n_on=float(np.var(trial_on[valid])),
    )


def jet_cone_coincidence_counts(
    src_ra_deg: ArrayLike,
    src_dec_deg: ArrayLike,
    jet_pa_deg: ArrayLike,
    target_ra_deg: ArrayLike,
    target_dec_deg: ArrayLike,
    *,
    max_sep_deg: float = 2.0,
    half_opening_deg: float = 15.0,
) -> tuple[int, int]:
    """Count source-target pairs inside a radius and inside a two-sided jet cone.

    A target is inside the cone of a source when the position angle from the source to
    the target differs from ``jet_pa_deg`` or from ``jet_pa_deg + 180`` by at most
    ``half_opening_deg`` (modulo 360), i.e. both jet and counter-jet directions count.

    Args:
        src_ra_deg: Source longitudes [deg], shape ``(n_src,)``.
        src_dec_deg: Source latitudes [deg], shape ``(n_src,)``.
        jet_pa_deg: Jet position angles East of North [deg], shape ``(n_src,)``.
        target_ra_deg: Target longitudes [deg], shape ``(n_tgt,)``.
        target_dec_deg: Target latitudes [deg], shape ``(n_tgt,)``.
        max_sep_deg: Strict separation limit [deg].
        half_opening_deg: Cone half-opening angle [deg] about each jet direction.

    Returns:
        ``(n_in_cone, n_in_radius)`` pair counts.
    """
    s_ra, s_dec, jet = (np.asarray(a, dtype=float) for a in (src_ra_deg, src_dec_deg, jet_pa_deg))
    t_ra = np.asarray(target_ra_deg, dtype=float)[None, :]
    t_dec = np.asarray(target_dec_deg, dtype=float)[None, :]
    chunk = max(1, 2_000_000 // max(t_ra.size, 1))
    n_cone = n_close = 0
    for k in range(0, s_ra.size, chunk):
        sl = slice(k, k + chunk)
        ra, dec = s_ra[sl, None], s_dec[sl, None]
        close = angular_separation_deg(ra, dec, t_ra, t_dec) < max_sep_deg
        pa = position_angle_deg(ra, dec, t_ra, t_dec)
        dpa = np.abs((pa - jet[sl, None] + 180.0) % 360.0 - 180.0)  # in [0, 180]
        in_cone = (dpa <= half_opening_deg) | (dpa >= 180.0 - half_opening_deg)
        n_cone += int(np.count_nonzero(close & in_cone))
        n_close += int(np.count_nonzero(close))
    return n_cone, n_close
