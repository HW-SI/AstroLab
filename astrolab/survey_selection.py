"""Sky-region selection, solid angles, chunked ROI accumulation, and source counts.

Provides domain-general survey-selection primitives for Galactic and
extragalactic source population studies:

- Galactic longitude wrapping and rectangular ROI masking (supporting wrapped
  intervals, symmetric `|l|` / `|b|` bands, and annular boxes),
- Exact spherical solid angle `Delta Omega = Delta l * (sin(b_max) - sin(b_min))`,
- Explicit flux (`erg s^-1 cm^-2`) <-> intensity (`erg s^-1 cm^-2 sr^-1`)
  conversions,
- Memory-safe chunked spectral accumulation over multiple sky masks,
- Instrument sensitivity-crossing detectability statistics, and
- Exact monotone cumulative source counts `N(> S)`.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

__all__ = [
    "wrap_longitude_deg",
    "rectangular_sky_mask",
    "rectangular_solid_angle_sr",
    "flux_to_intensity",
    "intensity_to_flux",
    "accumulate_region_spectra",
    "sensitivity_crossing_ratio",
    "cumulative_source_counts",
]


def wrap_longitude_deg(lon_deg: np.ndarray | float, *, mode: str = "signed") -> np.ndarray:
    """Wrap Galactic longitudes into `[-180, 180)` or `[0, 360)` degrees.

    Args:
        lon_deg: Longitude value(s) in degrees.
        mode: `"signed"` for `[-180, 180)` or `"positive"` for `[0, 360)`.

    Returns:
        Wrapped longitude array in degrees.
    """
    arr = np.asarray(lon_deg, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("lon_deg must be finite.")
    if mode == "positive":
        return np.asarray(np.mod(arr, 360.0), dtype=float)
    if mode == "signed":
        w = np.mod(arr + 180.0, 360.0) - 180.0
        return np.asarray(w, dtype=float)
    raise ValueError(f"mode must be 'signed' or 'positive'; got {mode!r}.")


def _validate_bounds_pair(
    name: str, bounds: tuple[float, float], *, lo_min: float, hi_max: float
) -> tuple[float, float]:
    if len(bounds) != 2:
        raise ValueError(f"{name} must be a (low, high) pair; got {bounds!r}.")
    lo, hi = float(bounds[0]), float(bounds[1])
    if not (np.isfinite(lo) and np.isfinite(hi)):
        raise ValueError(f"{name} must be finite; got {bounds!r}.")
    if lo < lo_min - 1e-12 or hi > hi_max + 1e-12 or lo >= hi:
        raise ValueError(f"{name} must satisfy {lo_min} <= lo < hi <= {hi_max}; got {bounds!r}.")
    return lo, hi


def rectangular_sky_mask(
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
    *,
    lon_bounds_deg: tuple[float, float],
    lat_bounds_deg: tuple[float, float],
    abs_lon: bool = False,
    abs_lat: bool = False,
) -> np.ndarray:
    """Construct a boolean mask for a rectangular Galactic sky region.

    Supports signed longitudes `[-180, 180]`, positive longitudes `[0, 360]`
    (such as `[125, 235]`), symmetric longitude cuts (`abs_lon=True`, e.g.
    `80 <= |l| <= 180`), and symmetric latitude bands (`abs_lat=True`, e.g.
    `10 <= |b| <= 20`).

    Args:
        lon_deg: Source longitudes in degrees.
        lat_deg: Source latitudes in degrees within `[-90, 90]`.
        lon_bounds_deg: `(l_min, l_max)` in degrees.
        lat_bounds_deg: `(b_min, b_max)` in degrees.
        abs_lon: If `True`, tests `l_min <= |l_signed| <= l_max`.
        abs_lat: If `True`, tests `b_min <= |b| <= b_max`.

    Returns:
        Boolean mask array with the broadcast shape of `lon_deg` and `lat_deg`.
    """
    lon = np.asarray(lon_deg, dtype=float)
    lat = np.asarray(lat_deg, dtype=float)
    if not np.all(np.isfinite(lon)) or not np.all(np.isfinite(lat)):
        raise ValueError("lon_deg and lat_deg must be finite.")
    if np.any(np.abs(lat) > 90.0 + 1e-9):
        raise ValueError("lat_deg must lie within [-90, 90] degrees.")

    if abs_lon:
        l_lo, l_hi = _validate_bounds_pair(
            "lon_bounds_deg", lon_bounds_deg, lo_min=0.0, hi_max=180.0
        )
        l_abs = np.abs(wrap_longitude_deg(lon, mode="signed"))
        lon_mask = (l_abs >= l_lo) & (l_abs <= l_hi)
    else:
        lo_raw, hi_raw = float(lon_bounds_deg[0]), float(lon_bounds_deg[1])
        if not (np.isfinite(lo_raw) and np.isfinite(hi_raw)):
            raise ValueError(f"lon_bounds_deg must be finite; got {lon_bounds_deg!r}.")
        if lo_raw > hi_raw and 0.0 <= hi_raw < lo_raw <= 360.0:
            # Explicit wrapped zero-crossing interval in [0, 360), e.g. (350, 10)
            l_use = wrap_longitude_deg(lon, mode="positive")
            lon_mask = (l_use >= lo_raw) | (l_use <= hi_raw)
        elif lo_raw < 0.0:
            l_lo, l_hi = _validate_bounds_pair(
                "lon_bounds_deg", lon_bounds_deg, lo_min=-180.0, hi_max=180.0
            )
            l_use = wrap_longitude_deg(lon, mode="signed")
            # Treat -180 and +180 equivalently at the wrap boundary
            if l_hi >= 180.0 - 1e-12:
                lon_mask = (l_use >= l_lo) | (np.abs(l_use + 180.0) <= 1e-12)
            else:
                lon_mask = (l_use >= l_lo) & (l_use <= l_hi)
        else:
            l_lo, l_hi = _validate_bounds_pair(
                "lon_bounds_deg", lon_bounds_deg, lo_min=0.0, hi_max=360.0
            )
            l_use = wrap_longitude_deg(lon, mode="positive")
            if l_hi >= 360.0 - 1e-12:
                lon_mask = (l_use >= l_lo) | (np.abs(l_use) <= 1e-12)
            else:
                lon_mask = (l_use >= l_lo) & (l_use <= l_hi)

    if abs_lat:
        b_lo, b_hi = _validate_bounds_pair(
            "lat_bounds_deg", lat_bounds_deg, lo_min=0.0, hi_max=90.0
        )
        b_abs = np.abs(lat)
        lat_mask = (b_abs >= b_lo) & (b_abs <= b_hi)
    else:
        b_lo, b_hi = _validate_bounds_pair(
            "lat_bounds_deg", lat_bounds_deg, lo_min=-90.0, hi_max=90.0
        )
        lat_mask = (lat >= b_lo) & (lat <= b_hi)

    return np.asarray(lon_mask & lat_mask, dtype=bool)


def rectangular_solid_angle_sr(
    lon_bounds_deg: tuple[float, float],
    lat_bounds_deg: tuple[float, float],
    *,
    abs_lon: bool = False,
    abs_lat: bool = False,
) -> float:
    """Compute the exact spherical solid angle `Delta Omega` in steradians.

    Uses `Delta Omega = Delta l_rad * (sin(b_max) - sin(b_min))`, accounting
    for symmetric disjoint bands when `abs_lon=True` or `abs_lat=True`.

    Args:
        lon_bounds_deg: `(l_min, l_max)` in degrees.
        lat_bounds_deg: `(b_min, b_max)` in degrees.
        abs_lon: If `True`, `lon_bounds_deg` applies to `|l|` (both `l > 0` and
            `l < 0` hemispheres).
        abs_lat: If `True`, `lat_bounds_deg` applies to `|b|` (both North and
            South hemispheres).

    Returns:
        Exact solid angle in steradians (`sr`), strictly within `(0, 4 * pi]`.
    """
    if abs_lon:
        l_lo, l_hi = _validate_bounds_pair(
            "lon_bounds_deg", lon_bounds_deg, lo_min=0.0, hi_max=180.0
        )
        dl_rad = 2.0 * math.radians(l_hi - l_lo)
    else:
        lo_raw, hi_raw = float(lon_bounds_deg[0]), float(lon_bounds_deg[1])
        if not (np.isfinite(lo_raw) and np.isfinite(hi_raw)):
            raise ValueError(f"lon_bounds_deg must be finite; got {lon_bounds_deg!r}.")
        if lo_raw > hi_raw and 0.0 <= hi_raw < lo_raw <= 360.0:
            dl_rad = math.radians((360.0 - lo_raw) + hi_raw)
        else:
            lo_min = -180.0 if lo_raw < 0.0 else 0.0
            hi_max = 180.0 if lo_raw < 0.0 else 360.0
            l_lo, l_hi = _validate_bounds_pair(
                "lon_bounds_deg", lon_bounds_deg, lo_min=lo_min, hi_max=hi_max
            )
            dl_rad = math.radians(l_hi - l_lo)

    if abs_lat:
        b_lo, b_hi = _validate_bounds_pair(
            "lat_bounds_deg", lat_bounds_deg, lo_min=0.0, hi_max=90.0
        )
        dsinb = 2.0 * (math.sin(math.radians(b_hi)) - math.sin(math.radians(b_lo)))
    else:
        b_lo, b_hi = _validate_bounds_pair(
            "lat_bounds_deg", lat_bounds_deg, lo_min=-90.0, hi_max=90.0
        )
        dsinb = math.sin(math.radians(b_hi)) - math.sin(math.radians(b_lo))

    return float(dl_rad * dsinb)


def flux_to_intensity(flux: np.ndarray | float, solid_angle_sr: float) -> np.ndarray:
    """Convert region-integrated flux to mean surface intensity (`flux / sr`).

    Args:
        flux: Region-integrated flux (e.g. `erg s^-1 cm^-2`).
        solid_angle_sr: Positive region solid angle in `sr`.

    Returns:
        Mean diffuse intensity per steradian.
    """
    omega = float(solid_angle_sr)
    if not np.isfinite(omega) or omega <= 0.0 or omega > 4.0 * math.pi + 1e-9:
        raise ValueError(f"solid_angle_sr must be in (0, 4*pi]; got {solid_angle_sr!r}.")
    arr = np.asarray(flux, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("flux must be finite.")
    return np.asarray(arr / omega, dtype=float)


def intensity_to_flux(intensity: np.ndarray | float, solid_angle_sr: float) -> np.ndarray:
    """Convert mean surface intensity (`per sr`) to region-integrated flux.

    Args:
        intensity: Diffuse intensity per steradian.
        solid_angle_sr: Positive region solid angle in `sr`.

    Returns:
        Region-integrated flux.
    """
    omega = float(solid_angle_sr)
    if not np.isfinite(omega) or omega <= 0.0 or omega > 4.0 * math.pi + 1e-9:
        raise ValueError(f"solid_angle_sr must be in (0, 4*pi]; got {solid_angle_sr!r}.")
    arr = np.asarray(intensity, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("intensity must be finite.")
    return np.asarray(arr * omega, dtype=float)


def accumulate_region_spectra(
    source_evaluator: Callable[[np.ndarray], np.ndarray],
    n_sources: int,
    region_masks: dict[str, np.ndarray],
    *,
    chunk_size: int = 4096,
    weights: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Accumulate cumulative SEDs across multiple sky regions in bounded memory.

    Evaluates only sources that fall in at least one requested region, processing
    index slices of length `chunk_size` so large catalogues never materialize a
    full `(n_sources, n_energy)` matrix.

    Args:
        source_evaluator: Callable taking a 1D integer index array `idx` of shape
            `(B,)` and returning a 2D array of source spectra with shape `(B, K)`.
        n_sources: Total number of sources in the catalogue.
        region_masks: Mapping `region_name -> boolean mask` of shape `(n_sources,)`.
        chunk_size: Positive batch size for chunked evaluation.
        weights: Optional non-negative per-source weights of shape `(n_sources,)`.

    Returns:
        Dictionary mapping each `region_name` to its accumulated spectrum of
        shape `(K,)`.
    """
    if not isinstance(n_sources, (int, np.integer)) or int(n_sources) < 0:
        raise ValueError(f"n_sources must be a non-negative integer; got {n_sources!r}.")
    n = int(n_sources)
    if not isinstance(chunk_size, (int, np.integer)) or int(chunk_size) < 1:
        raise ValueError(f"chunk_size must be a positive integer; got {chunk_size!r}.")
    step = int(chunk_size)
    if not region_masks:
        raise ValueError("region_masks must contain at least one region.")

    masks_checked: dict[str, np.ndarray] = {}
    any_mask = np.zeros(n, dtype=bool)
    for name, mask in region_masks.items():
        raw_mask = np.asarray(mask)
        if raw_mask.dtype != np.bool_:
            raise ValueError(f"Mask {name!r} must have boolean dtype; got {raw_mask.dtype}.")
        if raw_mask.shape != (n,):
            raise ValueError(f"Mask {name!r} has shape {raw_mask.shape}, expected ({n},).")
        masks_checked[name] = raw_mask
        any_mask |= raw_mask

    if weights is not None:
        w_arr = np.asarray(weights, dtype=float)
        if w_arr.shape != (n,) or not np.all(np.isfinite(w_arr)) or np.any(w_arr < 0.0):
            raise ValueError(
                "weights must have shape (n_sources,) with non-negative finite values."
            )
    else:
        w_arr = None

    active_idx = np.flatnonzero(any_mask)
    if active_idx.size == 0:
        probe = np.asarray(source_evaluator(np.empty(0, dtype=int)), dtype=float)
        if probe.ndim != 2:
            raise ValueError("source_evaluator must return a 2D array of shape (B, K).")
        n_e = probe.shape[1]
        return {name: np.zeros(n_e, dtype=float) for name in masks_checked}

    totals: dict[str, np.ndarray] | None = None
    for start in range(0, active_idx.size, step):
        idx_chunk = active_idx[start : start + step]
        spec = np.asarray(source_evaluator(idx_chunk), dtype=float)
        if spec.ndim != 2 or spec.shape[0] != idx_chunk.size or not np.all(np.isfinite(spec)):
            raise ValueError("source_evaluator returned invalid or non-finite spectra.")
        if w_arr is not None:
            spec = spec * w_arr[idx_chunk, None]
        if totals is None:
            totals = {name: np.zeros(spec.shape[1], dtype=float) for name in masks_checked}
        for name, m_arr in masks_checked.items():
            local_mask = m_arr[idx_chunk]
            if np.any(local_mask):
                totals[name] += np.sum(spec[local_mask], axis=0)

    assert totals is not None
    return totals


def sensitivity_crossing_ratio(
    frequency_hz: np.ndarray,
    source_sed: np.ndarray,
    sens_frequency_hz: np.ndarray,
    sens_sed: np.ndarray,
    *,
    freq_bounds_hz: tuple[float, float] | None = None,
) -> np.ndarray:
    """Compute the peak flux-to-sensitivity ratio `D_i = max_nu(S_i / S_sens)`.

    Interpolates the positive sensitivity curve in log-log space onto the subset
    of `frequency_hz` overlapping `[sens_frequency_hz[0], sens_frequency_hz[-1]]`
    (further restricted by `freq_bounds_hz` if supplied). A source crosses the
    instrument sensitivity threshold if and only if `D_i >= 1.0`.

    Args:
        frequency_hz: Strictly increasing frequencies in `Hz` `(K,)`.
        source_sed: Non-negative source SEDs of shape `(K,)` or `(N, K)`.
        sens_frequency_hz: Strictly increasing sensitivity frequencies in `Hz` `(M,)`.
        sens_sed: Strictly positive instrument sensitivity curve `(M,)` in the
            same flux units as `source_sed`.
        freq_bounds_hz: Optional `(f_min, f_max)` evaluation sub-band in `Hz`.

    Returns:
        Peak sensitivity-crossing ratio `D` (scalar float for 1D `source_sed`,
        or 1D array of shape `(N,)` for 2D `source_sed`).
    """
    freq = np.asarray(frequency_hz, dtype=float)
    s_freq = np.asarray(sens_frequency_hz, dtype=float)
    s_val = np.asarray(sens_sed, dtype=float)
    sed = np.asarray(source_sed, dtype=float)

    if (
        freq.ndim != 1
        or freq.size < 1
        or np.any(freq <= 0.0)
        or not np.all(np.isfinite(freq))
        or (freq.size >= 2 and np.any(np.diff(freq) <= 0.0))
    ):
        raise ValueError("frequency_hz must be a strictly increasing 1D array of positive values.")
    if (
        s_freq.ndim != 1
        or s_freq.size < 2
        or np.any(s_freq <= 0.0)
        or not np.all(np.isfinite(s_freq))
        or np.any(np.diff(s_freq) <= 0.0)
    ):
        raise ValueError("sens_frequency_hz must be strictly increasing, positive, and finite.")
    if s_val.shape != s_freq.shape or np.any(s_val <= 0.0) or not np.all(np.isfinite(s_val)):
        raise ValueError("sens_sed must match sens_frequency_hz and be strictly positive.")
    if sed.ndim not in (1, 2) or sed.shape[-1] != freq.size:
        raise ValueError("source_sed must have shape (K,) or (N, K) matching frequency_hz.")
    if not np.all(np.isfinite(sed)) or np.any(sed < 0.0):
        raise ValueError("source_sed must be finite and non-negative.")

    lo = max(float(freq[0]), float(s_freq[0]))
    hi = min(float(freq[-1]), float(s_freq[-1]))
    if freq_bounds_hz is not None:
        b_lo, b_hi = float(freq_bounds_hz[0]), float(freq_bounds_hz[1])
        if not (np.isfinite(b_lo) and np.isfinite(b_hi) and 0.0 < b_lo < b_hi):
            raise ValueError(f"Invalid freq_bounds_hz: {freq_bounds_hz!r}.")
        lo = max(lo, b_lo)
        hi = min(hi, b_hi)

    if lo > hi:
        raise ValueError("No overlapping frequency interval between source and sensitivity curves.")

    # Evaluate on the union of source grid nodes, sensitivity nodes, and overlap endpoints
    # so narrow sensitivity minima between coarse source grid points are never missed.
    union_pts = [np.array([lo, hi], dtype=float)]
    f_in = freq[(freq >= lo) & (freq <= hi)]
    sf_in = s_freq[(s_freq >= lo) & (s_freq <= hi)]
    if f_in.size > 0:
        union_pts.append(f_in)
    if sf_in.size > 0:
        union_pts.append(sf_in)
    eval_freq = np.unique(np.concatenate(union_pts))

    log_eval = np.log10(eval_freq)
    log_s_freq = np.log10(s_freq)
    sens_interp = np.power(10.0, np.interp(log_eval, log_s_freq, np.log10(s_val)))

    if freq.size == 1:
        # Single-frequency overlap (lo == hi == freq[0])
        if sed.ndim == 1:
            return np.asarray(float(sed[0] / sens_interp[0]), dtype=float)
        return np.asarray(sed[:, 0] / sens_interp[0], dtype=float)

    log_freq = np.log10(freq)

    def _max_ratio_for_row(row: np.ndarray) -> float:
        if np.all(row > 0.0):
            src_eval = np.power(10.0, np.interp(log_eval, log_freq, np.log10(row)))
            return float(np.max(src_eval / sens_interp))
        # Safe linear-in-log-frequency interpolation when some source bins are zero.
        # Because linear / exponential can attain an interior maximum between union
        # nodes, evaluate the exact analytic stationary point u* = 1/m - a/b on each
        # interval where the source is linearly rising/falling against exponential sens.
        src_eval = np.interp(log_eval, log_freq, row)
        best = float(np.max(src_eval / sens_interp))
        for j in range(log_eval.size - 1):
            dt = float(log_eval[j + 1] - log_eval[j])
            if dt <= 0.0:
                continue
            a = float(src_eval[j])
            b = float(src_eval[j + 1] - src_eval[j]) / dt
            if b == 0.0:
                continue
            s0 = float(sens_interp[j])
            s1 = float(sens_interp[j + 1])
            m = math.log(s1 / s0) / dt
            if abs(m) <= 1e-12:
                continue
            u_star = (1.0 / m) - (a / b)
            if 0.0 < u_star < dt:
                val = (a + b * u_star) / (s0 * math.exp(m * u_star))
                if val > best:
                    best = val
        return best

    if sed.ndim == 1:
        return np.asarray(_max_ratio_for_row(sed), dtype=float)

    ratios = np.empty(sed.shape[0], dtype=float)
    for i in range(sed.shape[0]):
        ratios[i] = _max_ratio_for_row(sed[i])
    return ratios


def cumulative_source_counts(
    flux_values: np.ndarray,
    thresholds: np.ndarray,
    *,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact cumulative source counts `N(> S_th)` for sorted or unsorted fluxes.

    Args:
        flux_values: 1D array of finite source fluxes `(N,)`.
        thresholds: 1D array of finite threshold fluxes `(M,)`.
        weights: Optional non-negative source weights of shape `(N,)`.

    Returns:
        1D float array of shape `(M,)` containing weighted counts of sources
        strictly exceeding each threshold (`flux > threshold`).
    """
    fl = np.asarray(flux_values, dtype=float)
    th = np.asarray(thresholds, dtype=float)
    if fl.ndim != 1 or not np.all(np.isfinite(fl)):
        raise ValueError("flux_values must be a 1D finite array.")
    if th.ndim != 1 or not np.all(np.isfinite(th)):
        raise ValueError("thresholds must be a 1D finite array.")
    if fl.size == 0:
        return np.zeros(th.size, dtype=float)

    order = np.argsort(fl)
    fl_sorted = fl[order]
    idx = np.searchsorted(fl_sorted, th, side="right")
    if weights is None:
        return np.asarray(fl.size - idx, dtype=float)

    w = np.asarray(weights, dtype=float)
    if w.shape != fl.shape or not np.all(np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("weights must match flux_values with non-negative finite values.")
    w_sorted = w[order]
    suffix = np.concatenate((np.cumsum(w_sorted[::-1])[::-1], np.array([0.0])))
    return np.asarray(suffix[idx], dtype=float)
