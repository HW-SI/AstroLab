"""Asymmetric sky error-region geometry, catalog containment, and scrambling tests.

General-purpose primitives for cross-matching point-source catalogs against localized
high-energy event uncertainty regions (such as neutrino tracks, gamma-ray bursts, or
gravitational-wave localizations) represented as shifted asymmetric ellipses or circles:

- Construction of shifted error ellipses from asymmetric RA/Dec uncertainty bounds.
- Explicit separation of coordinate-plane (`pi * a * b`) and spherical tangent-plane
  (`pi * a * cos(dec) * b`) solid-angle projections.
- Vectorized point-in-ellipse containment with exact `0 / 360 deg` RA wraparound.
- Pair-count and unique-source matching, plus first-containment scale classification.
- Batched Galactic-longitude scrambling null tests preserving exact Galactic latitude.

Conventions
-----------
All coordinates and semi-axes are in degrees (`ra_deg` in `[0, 360)`, `dec_deg` in
`[-90, 90]`). For quoted asymmetric coordinate uncertainties `ra +e_ra+ / -e_ra-` and
`dec +e_dec+ / -e_dec-`, the shifted ellipse center is `(ra + (e_ra+ - e_ra-)/2,
dec + (e_dec+ - e_dec-)/2)` with semi-axes `a = (e_ra+ + e_ra-)/2` and
`b = (e_dec+ + e_dec-)/2`.

Failure boundaries
------------------
The small-angle ellipse approximation is accurate for localization radii of a few
degrees away from the celestial poles (`|dec| < 85 deg`). Near the poles, coordinate-plane
`Delta RA` ellipses deform substantially relative to true tangent-plane ellipses and
spherical great-circle caps should be preferred.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from astrolab.catalog_association import (
    angular_separation_deg,
    empirical_tail_probability,
    scramble_galactic_longitude,
)

__all__ = [
    "ShiftedEllipse",
    "RegionMatchResult",
    "ellipse_area_deg2",
    "points_in_ellipses",
    "match_catalog_to_regions",
    "galactic_longitude_geometric_expectation",
    "galactic_longitude_scramble_test",
    "synchronized_galactic_longitude_scramble_test",
    "first_containment_scale",
]

ProjectionMode = Literal["coordinate_plane", "tangent_plane"]
CountMode = Literal["pairs", "unique"]


@dataclass(frozen=True)
class ShiftedEllipse:
    """Shifted sky error ellipse or circular uncertainty region in equatorial J2000.

    Attributes:
        ra_center_deg: Shifted ellipse center right ascension [deg] in `[0, 360)`.
        dec_center_deg: Shifted ellipse center declination [deg] in `[-90, 90]`.
        semi_ra_deg: Semi-axis along RA [deg] (coordinate degrees unless `is_circle=True`).
        semi_dec_deg: Semi-axis along Dec [deg].
        is_circle: Whether the region is an isotropic angular circle of radius `semi_dec_deg`.
        label: Optional human-readable region identifier.
    """

    ra_center_deg: float
    dec_center_deg: float
    semi_ra_deg: float
    semi_dec_deg: float
    is_circle: bool = False
    label: str = ""

    def __post_init__(self) -> None:
        vals = (self.ra_center_deg, self.dec_center_deg, self.semi_ra_deg, self.semi_dec_deg)
        if not all(np.isfinite(vals)):
            raise ValueError("ShiftedEllipse parameters must be finite")
        if self.semi_ra_deg <= 0.0 or self.semi_dec_deg <= 0.0:
            raise ValueError("ellipse semi-axes must be positive")
        if not (-90.0 <= self.dec_center_deg <= 90.0):
            raise ValueError("dec_center_deg must lie in [-90, 90]")
        if self.is_circle and not np.isclose(self.semi_ra_deg, self.semi_dec_deg, rtol=1e-12):
            raise ValueError("circular regions require semi_ra_deg == semi_dec_deg")
        object.__setattr__(self, "ra_center_deg", float(self.ra_center_deg % 360.0))

    @classmethod
    def from_asymmetric_bounds(
        cls,
        ra_deg: float,
        dec_deg: float,
        ra_err_plus: float,
        ra_err_minus: float,
        dec_err_plus: float,
        dec_err_minus: float,
        *,
        label: str = "",
    ) -> ShiftedEllipse:
        """Build a shifted ellipse from asymmetric positive/negative RA and Dec bounds.

        Args:
            ra_deg: Nominal right ascension [deg].
            dec_deg: Nominal declination [deg].
            ra_err_plus: Positive RA uncertainty magnitude (> 0) [deg].
            ra_err_minus: Negative RA uncertainty magnitude (> 0) [deg].
            dec_err_plus: Positive Dec uncertainty magnitude (> 0) [deg].
            dec_err_minus: Negative Dec uncertainty magnitude (> 0) [deg].
            label: Optional region identifier.

        Returns:
            `ShiftedEllipse` centered at the midpoint of the asymmetric box.
        """
        errs = (ra_err_plus, ra_err_minus, dec_err_plus, dec_err_minus)
        if not all(np.isfinite(errs)) or any(e <= 0.0 for e in errs):
            raise ValueError("asymmetric uncertainty magnitudes must be finite and positive")
        ra_c = (float(ra_deg) + 0.5 * (float(ra_err_plus) - float(ra_err_minus))) % 360.0
        dec_c = float(dec_deg) + 0.5 * (float(dec_err_plus) - float(dec_err_minus))
        semi_ra = 0.5 * (float(ra_err_plus) + float(ra_err_minus))
        semi_dec = 0.5 * (float(dec_err_plus) + float(dec_err_minus))
        return cls(
            ra_center_deg=ra_c,
            dec_center_deg=dec_c,
            semi_ra_deg=semi_ra,
            semi_dec_deg=semi_dec,
            is_circle=False,
            label=label,
        )

    @classmethod
    def from_circle(
        cls,
        ra_deg: float,
        dec_deg: float,
        radius_deg: float,
        *,
        label: str = "",
    ) -> ShiftedEllipse:
        """Build a circular angular uncertainty region of radius `radius_deg`."""
        r = float(radius_deg)
        return cls(
            ra_center_deg=float(ra_deg) % 360.0,
            dec_center_deg=float(dec_deg),
            semi_ra_deg=r,
            semi_dec_deg=r,
            is_circle=True,
            label=label,
        )


def _validate_scale_and_projection(scale: float, projection: str) -> float:
    s = float(scale)
    if not np.isfinite(s) or s <= 0.0:
        raise ValueError("scale must be finite and positive")
    if projection not in {"coordinate_plane", "tangent_plane"}:
        raise ValueError("projection must be 'coordinate_plane' or 'tangent_plane'")
    return s


def ellipse_area_deg2(
    regions: Sequence[ShiftedEllipse],
    *,
    scale: float = 1.0,
    projection: ProjectionMode = "coordinate_plane",
    ra_is_arc: bool = False,
) -> np.ndarray:
    """Compute per-region area [deg^2] under coordinate-plane or spherical tangent-plane rules.

    In `coordinate_plane` mode, each region has area `pi * (scale * a) * (scale * b)`.
    In `tangent_plane` mode, ellipses whose RA semi-axis is given in coordinate degrees
    (`ra_is_arc=False`) are projected onto the sky via `cos(dec_center)`, yielding
    `pi * (scale * a * cos(dec_c)) * (scale * b)`, while true angular circles
    (`is_circle=True`) and arc-degree ellipses (`ra_is_arc=True`) retain
    `pi * (scale * a) * (scale * b)`.

    Args:
        regions: Sequence of `ShiftedEllipse` objects.
        scale: Linear axis multiplier (`> 0`).
        projection: Area convention (`"coordinate_plane"` or `"tangent_plane"`).
        ra_is_arc: If True, `semi_ra_deg` is already expressed in sky arc degrees rather than
            coordinate Delta RA, so no `cos(dec_center)` shrinkage is applied.

    Returns:
        1D NumPy array of areas [deg^2] with shape `(len(regions),)`.
    """
    s = _validate_scale_and_projection(scale, projection)
    if len(regions) == 0:
        return np.empty(0, dtype=float)
    a = np.array([r.semi_ra_deg for r in regions], dtype=float)
    b = np.array([r.semi_dec_deg for r in regions], dtype=float)
    if projection == "coordinate_plane" or ra_is_arc:
        return np.pi * (s * a) * (s * b)
    dec_c = np.array([r.dec_center_deg for r in regions], dtype=float)
    is_circ = np.array([r.is_circle for r in regions], dtype=bool)
    cos_factor = np.where(is_circ, 1.0, np.cos(np.radians(dec_c)))
    return np.pi * (s * a * cos_factor) * (s * b)


def points_in_ellipses(
    ra_deg: ArrayLike,
    dec_deg: ArrayLike,
    regions: Sequence[ShiftedEllipse],
    *,
    scale: float = 1.0,
    projection: ProjectionMode = "coordinate_plane",
    ra_is_arc: bool = False,
) -> np.ndarray:
    """Evaluate point-in-region containment for a catalog against sky error regions.

    For non-circular ellipses with coordinate-degree RA semi-axes (`ra_is_arc=False`),
    containment tests `((Delta RA) / (s * a))^2 + ((Delta Dec) / (s * b))^2 <= 1` using
    exact wrapped `Delta RA in [-180, 180)`. For circular regions (`is_circle=True`),
    `tangent_plane` tests exact spherical great-circle separation `<= s * r`, whereas
    `coordinate_plane` tests the local tangent-projected circle `((Delta RA cos dec_c)/(s*r))^2
    + (Delta Dec/(s*r))^2 <= 1` (exact spherical cap at small radii). If `ra_is_arc=True`,
    `Delta RA` is multiplied by `cos(dec_center)` for all ellipses.

    Args:
        ra_deg: Source right ascensions [deg], 1D array of shape `(n_sources,)`.
        dec_deg: Source declinations [deg], 1D array of shape `(n_sources,)`.
        regions: Sequence of `n_regions` `ShiftedEllipse` objects.
        scale: Linear axis multiplier (`> 0`).
        projection: Projection convention (`"coordinate_plane"` or `"tangent_plane"`).
        ra_is_arc: If True, treat `semi_ra_deg` as true sky arc degrees rather than Delta RA.

    Returns:
        Boolean array of shape `(n_regions, n_sources)`.
    """
    s = _validate_scale_and_projection(scale, projection)
    ra = np.asarray(ra_deg, dtype=float).ravel()
    dec = np.asarray(dec_deg, dtype=float).ravel()
    if ra.size != dec.size:
        raise ValueError("ra_deg and dec_deg must have equal length")
    if not (np.all(np.isfinite(ra)) and np.all(np.isfinite(dec))):
        raise ValueError("source coordinates must be finite")
    if np.any((dec < -90.0) | (dec > 90.0)):
        raise ValueError("source declinations must lie in [-90, 90]")
    n_reg = len(regions)
    n_src = ra.size
    if n_reg == 0 or n_src == 0:
        return np.zeros((n_reg, n_src), dtype=bool)

    ra_c = np.array([r.ra_center_deg for r in regions], dtype=float)[:, None]
    dec_c = np.array([r.dec_center_deg for r in regions], dtype=float)[:, None]
    semi_a = np.array([r.semi_ra_deg for r in regions], dtype=float)[:, None] * s
    semi_b = np.array([r.semi_dec_deg for r in regions], dtype=float)[:, None] * s
    is_circ = np.array([r.is_circle for r in regions], dtype=bool)

    dra = ((ra[None, :] - ra_c + 180.0) % 360.0) - 180.0
    ddec = dec[None, :] - dec_c

    if ra_is_arc:
        dx = dra * np.cos(np.radians(dec_c))
    else:
        cos_c = np.cos(np.radians(dec_c))
        dx = np.where(is_circ[:, None], dra * cos_c, dra)

    inside = (dx / semi_a) ** 2 + (ddec / semi_b) ** 2 <= 1.0 + 1e-12

    if projection == "tangent_plane" and np.any(is_circ):
        circ_idx = np.nonzero(is_circ)[0]
        sep = angular_separation_deg(ra_c[circ_idx], dec_c[circ_idx], ra[None, :], dec[None, :])
        inside[circ_idx] = sep <= semi_b[circ_idx] + 1e-12

    return inside


@dataclass(frozen=True)
class RegionMatchResult:
    """Summary of catalog-to-error-region cross-matching.

    Attributes:
        n_pairs: Total `(region, source)` coincidence pairs.
        n_unique_sources: Number of distinct catalog sources falling inside >= 1 region.
        counts_per_region: Integer count of matched sources per region, shape `(n_regions,)`.
        matched_pairs: List of `(region_index, source_index)` tuples.
    """

    n_pairs: int
    n_unique_sources: int
    counts_per_region: np.ndarray
    matched_pairs: list[tuple[int, int]]


def match_catalog_to_regions(
    ra_deg: ArrayLike,
    dec_deg: ArrayLike,
    regions: Sequence[ShiftedEllipse],
    *,
    scale: float = 1.0,
    projection: ProjectionMode = "coordinate_plane",
    ra_is_arc: bool = False,
) -> RegionMatchResult:
    """Cross-match a sky catalog against a sequence of shifted error ellipses."""
    mask = points_in_ellipses(
        ra_deg, dec_deg, regions, scale=scale, projection=projection, ra_is_arc=ra_is_arc
    )
    reg_idx, src_idx = np.nonzero(mask)
    counts = np.count_nonzero(mask, axis=1).astype(int)
    n_unique = int(np.count_nonzero(np.any(mask, axis=0))) if mask.size > 0 else 0
    pairs = [(int(r), int(s)) for r, s in zip(reg_idx, src_idx, strict=True)]
    return RegionMatchResult(
        n_pairs=int(reg_idx.size),
        n_unique_sources=n_unique,
        counts_per_region=counts,
        matched_pairs=pairs,
    )


def _count_batch_hits(
    flat_ra: np.ndarray,
    flat_dec: np.ndarray,
    regions: Sequence[ShiftedEllipse],
    *,
    scale: float,
    projection: ProjectionMode,
    ra_is_arc: bool,
    count_mode: CountMode,
) -> np.ndarray:
    """Evaluate per-flattened-source hit counts (`int16` pairs or `bool` unique)."""
    ra_c = np.array([r.ra_center_deg for r in regions], dtype=float)
    dec_c = np.array([r.dec_center_deg for r in regions], dtype=float)
    semi_a = np.array([r.semi_ra_deg for r in regions], dtype=float) * scale
    semi_b = np.array([r.semi_dec_deg for r in regions], dtype=float) * scale
    is_circ = np.array([r.is_circle for r in regions], dtype=bool)
    cos_c = np.cos(np.radians(dec_c))

    acc = (
        np.zeros(flat_ra.size, dtype=np.int16)
        if count_mode == "pairs"
        else np.zeros(flat_ra.size, dtype=bool)
    )
    for idx in range(len(regions)):
        ddec = flat_dec - dec_c[idx]
        cand = np.abs(ddec) <= semi_b[idx] + 1e-9
        if not np.any(cand):
            continue
        c_idx = np.nonzero(cand)[0]
        dra = ((flat_ra[c_idx] - ra_c[idx] + 180.0) % 360.0) - 180.0
        if is_circ[idx] and projection == "tangent_plane":
            hit = (
                angular_separation_deg(ra_c[idx], dec_c[idx], flat_ra[c_idx], flat_dec[c_idx])
                <= semi_b[idx] + 1e-12
            )
        else:
            dx = dra * cos_c[idx] if (ra_is_arc or is_circ[idx]) else dra
            hit = (dx / semi_a[idx]) ** 2 + (ddec[c_idx] / semi_b[idx]) ** 2 <= 1.0 + 1e-12
        if np.any(hit):
            hit_idx = c_idx[hit]
            if count_mode == "pairs":
                acc[hit_idx] += 1
            else:
                acc[hit_idx] = True
    return acc


def galactic_longitude_geometric_expectation(
    ra_deg: ArrayLike,
    dec_deg: ArrayLike,
    regions: Sequence[ShiftedEllipse],
    *,
    scale: float = 1.0,
    projection: ProjectionMode = "coordinate_plane",
    ra_is_arc: bool = False,
    count_mode: CountMode = "pairs",
    n_lon: int = 720,
) -> float:
    """Deterministic expected count under uniform Galactic-longitude randomization.

    Integrates the region coverage fraction along each source's exact constant-latitude
    circle over `n_lon` uniformly spaced Galactic longitudes, providing a zero-Monte-Carlo
    variance benchmark for `galactic_longitude_scramble_test`.

    Args:
        ra_deg: Catalog right ascensions [deg].
        dec_deg: Catalog declinations [deg].
        regions: Fixed sequence of `ShiftedEllipse` regions.
        scale: Linear axis multiplier (`> 0`).
        projection: Projection convention.
        ra_is_arc: If True, treat `semi_ra_deg` as sky arc degrees.
        count_mode: `"pairs"` or `"unique"`.
        n_lon: Uniform quadrature nodes in `[0, 360)` (default 720 = 0.5 deg spacing).

    Returns:
        Deterministic expected count under uniform Galactic-longitude scrambling.
    """
    from astrolab.catalog_association import galactic_to_icrs_deg, icrs_to_galactic_deg

    if count_mode not in {"pairs", "unique"}:
        raise ValueError("count_mode must be 'pairs' or 'unique'")
    if n_lon < 16:
        raise ValueError("n_lon must be >= 16")
    s = _validate_scale_and_projection(scale, projection)
    ra = np.asarray(ra_deg, dtype=float).ravel()
    dec = np.asarray(dec_deg, dtype=float).ravel()
    if ra.size != dec.size or ra.size == 0:
        raise ValueError("ra_deg and dec_deg must be non-empty 1D arrays of equal length")
    if np.any((dec < -90.0) | (dec > 90.0)):
        raise ValueError("source declinations must lie in [-90, 90]")

    _, b_deg = icrs_to_galactic_deg(ra, dec)
    l_grid = (np.arange(n_lon, dtype=float) + 0.5) * (360.0 / n_lon)
    total = 0.0
    chunk = max(1, 200_000 // max(ra.size, 1))
    for start in range(0, n_lon, chunk):
        l_sub = l_grid[start : start + chunk]
        ll = np.broadcast_to(l_sub[:, None], (l_sub.size, ra.size))
        bb = np.broadcast_to(b_deg[None, :], (l_sub.size, ra.size))
        ra_q, dec_q = galactic_to_icrs_deg(ll, bb)
        hits = _count_batch_hits(
            ra_q.ravel(),
            dec_q.ravel(),
            regions,
            scale=s,
            projection=projection,
            ra_is_arc=ra_is_arc,
            count_mode=count_mode,
        )
        total += float(hits.sum())
    return total / n_lon


def synchronized_galactic_longitude_scramble_test(
    ra_deg: ArrayLike,
    dec_deg: ArrayLike,
    subset_masks: dict[str, ArrayLike],
    regions: Sequence[ShiftedEllipse],
    *,
    scale: float = 1.0,
    projection: ProjectionMode = "coordinate_plane",
    ra_is_arc: bool = False,
    count_mode: CountMode = "pairs",
    n_trials: int = 10_000,
    batch_size: int = 250,
    rng: np.random.Generator | None = None,
) -> dict[str, object]:
    """Synchronized Galactic-longitude scramble preserving subset correlations for min-p.

    Scrambles the parent catalog `(ra_deg, dec_deg)` ONCE per trial and evaluates every
    boolean mask in `subset_masks` on the identical randomized sky, returning both exact
    per-subset tail statistics and the correlated empirical min-p post-trial p-value.

    Args:
        ra_deg: Parent catalog right ascensions [deg].
        dec_deg: Parent catalog declinations [deg].
        subset_masks: Mapping of subset name to boolean mask of length `len(ra_deg)`.
        regions: Fixed sequence of `ShiftedEllipse` regions.
        scale: Linear axis multiplier (`> 0`).
        projection: Projection convention.
        ra_is_arc: If True, treat `semi_ra_deg` as sky arc degrees.
        count_mode: `"pairs"` or `"unique"`.
        n_trials: Number of synchronized Monte Carlo trials (`>= 1`).
        batch_size: Trials per vectorized batch.
        rng: Optional NumPy random generator.

    Returns:
        Dictionary with `subsets` (per-subset results including `null_counts`),
        `min_p_observed`, `post_trial_p`, `post_trial_p_plus1`, `post_trial_sigma`,
        `post_trial_sigma_plus1`, `bonferroni_p_plus1`, and `n_trials`.
    """
    if not subset_masks:
        raise ValueError("subset_masks must be a non-empty mapping")
    if count_mode not in {"pairs", "unique"}:
        raise ValueError("count_mode must be 'pairs' or 'unique'")
    if n_trials < 1 or batch_size < 1:
        raise ValueError("n_trials and batch_size must be >= 1")
    s = _validate_scale_and_projection(scale, projection)
    ra = np.asarray(ra_deg, dtype=float).ravel()
    dec = np.asarray(dec_deg, dtype=float).ravel()
    if ra.size != dec.size or ra.size == 0:
        raise ValueError("ra_deg and dec_deg must be non-empty 1D arrays of equal length")
    if np.any((dec < -90.0) | (dec > 90.0)):
        raise ValueError("source declinations must lie in [-90, 90]")

    masks: dict[str, np.ndarray] = {}
    for k, m in subset_masks.items():
        arr = np.asarray(m, dtype=bool).ravel()
        if arr.size != ra.size:
            raise ValueError(f"subset mask '{k}' length {arr.size} != {ra.size}")
        masks[k] = arr

    obs_hits = _count_batch_hits(
        ra, dec, regions, scale=s, projection=projection, ra_is_arc=ra_is_arc, count_mode=count_mode
    )
    obs_counts = {k: int(obs_hits[m].sum()) for k, m in masks.items()}
    null_counts = {k: np.empty(n_trials, dtype=int) for k in masks}

    gen = np.random.default_rng() if rng is None else rng
    for start in range(0, n_trials, batch_size):
        b_len = min(batch_size, n_trials - start)
        ra_scr, dec_scr = scramble_galactic_longitude(ra, dec, n_trials=b_len, rng=gen)
        hits = _count_batch_hits(
            ra_scr.ravel(),
            dec_scr.ravel(),
            regions,
            scale=s,
            projection=projection,
            ra_is_arc=ra_is_arc,
            count_mode=count_mode,
        ).reshape(b_len, ra.size)
        for k, m in masks.items():
            null_counts[k][start : start + b_len] = hits[:, m].sum(axis=1)

    subsets_out: dict[str, dict[str, object]] = {}
    # Compute exact empirical survival p_k(c) for every trial count c to build correlated min-p.
    trial_min_p = np.ones(n_trials, dtype=float)
    obs_min_p = 1.0
    obs_min_p_plus1 = 1.0
    for k, arr in null_counts.items():
        tail = empirical_tail_probability(float(obs_counts[k]), arr, tail="greater")
        subsets_out[k] = {
            "n_subset": int(masks[k].sum()),
            "observed": int(obs_counts[k]),
            "expected_mean": float(tail["null_mean"]),
            "null_std": float(np.sqrt(tail["null_var"])),
            "p_value": float(tail["p_value"]),
            "p_value_plus1": float(tail["p_value_plus1"]),
            "sigma": float(tail["sigma"]),
            "sigma_plus1": float(tail["sigma_plus1"]),
            "null_counts": arr,
        }
        obs_min_p = min(obs_min_p, float(tail["p_value"]))
        obs_min_p_plus1 = min(obs_min_p_plus1, float(tail["p_value_plus1"]))
        # Exact upper-tail p(c) = #{t: arr[t] >= c} / n_trials for all counts via bincount suffix.
        max_c = int(max(arr.max(), obs_counts[k]))
        hist = np.bincount(arr, minlength=max_c + 1)
        ge_counts = np.cumsum(hist[::-1])[::-1]
        trial_p_k = ge_counts[arr] / n_trials
        trial_min_p = np.minimum(trial_min_p, trial_p_k)

    # Empirical post-trial p = #{t: min_p_trial[t] <= obs_min_p} / n_trials (ties included).
    post_tail = empirical_tail_probability(obs_min_p, trial_min_p, tail="less")
    bonf_p_plus1 = min(1.0, len(masks) * obs_min_p_plus1)
    return {
        "subsets": subsets_out,
        "min_p_observed": float(obs_min_p),
        "min_p_observed_plus1": float(obs_min_p_plus1),
        "post_trial_p": float(post_tail["p_value"]),
        "post_trial_p_plus1": float(post_tail["p_value_plus1"]),
        "post_trial_sigma": float(post_tail["sigma"]),
        "post_trial_sigma_plus1": float(post_tail["sigma_plus1"]),
        "bonferroni_p_plus1": float(bonf_p_plus1),
        "n_trials": int(n_trials),
        "count_mode": count_mode,
    }


def galactic_longitude_scramble_test(
    ra_deg: ArrayLike,
    dec_deg: ArrayLike,
    regions: Sequence[ShiftedEllipse],
    *,
    scale: float = 1.0,
    projection: ProjectionMode = "coordinate_plane",
    ra_is_arc: bool = False,
    count_mode: CountMode = "pairs",
    n_trials: int = 10_000,
    batch_size: int = 250,
    rng: np.random.Generator | None = None,
) -> dict[str, object]:
    """Calibrate region-catalog coincidences by scrambling source Galactic longitudes.

    Holds all error regions fixed while independently randomizing each catalog source's
    Galactic longitude `l ~ U(0, 360)` at its exact Galactic latitude `b` across
    `n_trials` Monte Carlo realizations.

    Args:
        ra_deg: Catalog right ascensions [deg].
        dec_deg: Catalog declinations [deg].
        regions: Fixed sequence of `ShiftedEllipse` error regions.
        scale: Linear axis multiplier (`> 0`).
        projection: Projection convention (`"coordinate_plane"` or `"tangent_plane"`).
        ra_is_arc: If True, treat `semi_ra_deg` as sky arc degrees.
        count_mode: Count total region-source `"pairs"` or `"unique"` matched sources.
        n_trials: Number of randomized catalog realizations (`>= 1`).
        batch_size: Trials evaluated per vectorized batch (controls peak memory).
        rng: Optional NumPy random generator.

    Returns:
        Dictionary with `observed`, `expected_mean`, `null_std`, `p_value`,
        `p_value_plus1`, `sigma`, `sigma_plus1`, `n_trials`, `count_mode`,
        and `null_counts` (1D integer array of length `n_trials`).
    """
    if count_mode not in {"pairs", "unique"}:
        raise ValueError("count_mode must be 'pairs' or 'unique'")
    if n_trials < 1 or batch_size < 1:
        raise ValueError("n_trials and batch_size must be >= 1")
    s = _validate_scale_and_projection(scale, projection)
    ra = np.asarray(ra_deg, dtype=float).ravel()
    dec = np.asarray(dec_deg, dtype=float).ravel()
    obs_match = match_catalog_to_regions(
        ra, dec, regions, scale=s, projection=projection, ra_is_arc=ra_is_arc
    )
    observed = obs_match.n_pairs if count_mode == "pairs" else obs_match.n_unique_sources

    gen = np.random.default_rng() if rng is None else rng
    null_counts = np.empty(n_trials, dtype=int)

    ra_c = np.array([r.ra_center_deg for r in regions], dtype=float)
    dec_c = np.array([r.dec_center_deg for r in regions], dtype=float)
    semi_a = np.array([r.semi_ra_deg for r in regions], dtype=float) * s
    semi_b = np.array([r.semi_dec_deg for r in regions], dtype=float) * s
    is_circ = np.array([r.is_circle for r in regions], dtype=bool)
    cos_c = np.cos(np.radians(dec_c))

    # Pre-split into per-region vectorized checks over flattened batch sources.
    for start in range(0, n_trials, batch_size):
        b_len = min(batch_size, n_trials - start)
        ra_scr, dec_scr = scramble_galactic_longitude(ra, dec, n_trials=b_len, rng=gen)
        # Flatten batch (b_len, n_src) -> evaluate region by region to stay O(b_len * n_src) RAM
        flat_ra = ra_scr.ravel()
        flat_dec = dec_scr.ravel()
        if count_mode == "pairs":
            acc = np.zeros(flat_ra.size, dtype=np.int16)
        else:
            acc_bool = np.zeros(flat_ra.size, dtype=bool)

        for idx in range(len(regions)):
            ddec = flat_dec - dec_c[idx]
            # Fast declination bounding-box pre-filter eliminates >90% of sky sources.
            cand = np.abs(ddec) <= semi_b[idx] + 1e-9
            if not np.any(cand):
                continue
            c_idx = np.nonzero(cand)[0]
            dra = ((flat_ra[c_idx] - ra_c[idx] + 180.0) % 360.0) - 180.0
            if is_circ[idx] and projection == "tangent_plane":
                hit = (
                    angular_separation_deg(ra_c[idx], dec_c[idx], flat_ra[c_idx], flat_dec[c_idx])
                    <= semi_b[idx] + 1e-12
                )
            else:
                dx = dra * cos_c[idx] if (ra_is_arc or is_circ[idx]) else dra
                hit = (dx / semi_a[idx]) ** 2 + (ddec[c_idx] / semi_b[idx]) ** 2 <= 1.0 + 1e-12
            if np.any(hit):
                hit_idx = c_idx[hit]
                if count_mode == "pairs":
                    acc[hit_idx] += 1
                else:
                    acc_bool[hit_idx] = True

        if count_mode == "pairs":
            null_counts[start : start + b_len] = acc.reshape(b_len, ra.size).sum(axis=1)
        else:
            null_counts[start : start + b_len] = acc_bool.reshape(b_len, ra.size).sum(axis=1)

    tail = empirical_tail_probability(float(observed), null_counts, tail="greater")
    return {
        "observed": int(observed),
        "expected_mean": float(tail["null_mean"]),
        "null_std": float(np.sqrt(tail["null_var"])),
        "p_value": float(tail["p_value"]),
        "p_value_plus1": float(tail["p_value_plus1"]),
        "sigma": float(tail["sigma"]),
        "sigma_plus1": float(tail["sigma_plus1"]),
        "n_trials": int(n_trials),
        "count_mode": count_mode,
        "null_counts": null_counts,
    }


def first_containment_scale(
    ra_deg: float,
    dec_deg: float,
    region: ShiftedEllipse,
    scales: Sequence[float],
    *,
    projection: ProjectionMode = "coordinate_plane",
    ra_is_arc: bool = False,
) -> int:
    """Return the index of the smallest scale in `scales` containing `(ra_deg, dec_deg)`.

    Args:
        ra_deg: Source right ascension [deg].
        dec_deg: Source declination [deg].
        region: Target `ShiftedEllipse`.
        scales: Ascending sequence of positive scale factors.
        projection: Projection convention.
        ra_is_arc: If True, treat `semi_ra_deg` as sky arc degrees.

    Returns:
        Smallest index `i` where the source lies inside `scales[i]`, or `-1` if outside all.
    """
    sc = [float(x) for x in scales]
    if not sc or any(not np.isfinite(x) or x <= 0.0 for x in sc):
        raise ValueError("scales must be a non-empty sequence of positive finite numbers")
    if any(sc[i] >= sc[i + 1] for i in range(len(sc) - 1)):
        raise ValueError("scales must be strictly increasing")
    for idx, s in enumerate(sc):
        if bool(
            points_in_ellipses(
                [ra_deg], [dec_deg], [region], scale=s, projection=projection, ra_is_arc=ra_is_arc
            )[0, 0]
        ):
            return idx
    return -1
