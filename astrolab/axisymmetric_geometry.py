"""Axisymmetric surfaces of revolution, Galactic sightline intersections, and path averages.

Provides the geometric primitives needed to turn a projected, rotationally symmetric
structure (a bubble, lobe, halo cavity, or outflow cone described by a cylindrical-radius
profile `R(z)`) into per-sightline entry/exit distances, chord depths, path-averaged
fields, and pixel volumes as seen by an observer in the Galactic plane.

Units and conventions:
    * Lengths in kpc; angles in radians; volumes returned in `cm^3`.
    * Galactocentric Cartesian frame with the Galactic Centre at the origin, the rotation
      axis of the surface along `z`, and the observer at `(r_sun_kpc, 0, 0)`.
    * A sightline with Galactic longitude `l` and latitude `b` is
      `x(s) = x_obs + s * n_hat` with `n_hat = (-cos l cos b, sin l cos b, sin b)` and
      `s >= 0` the distance from the observer in kpc.
    * A point is inside the surface when its cylindrical radius satisfies `r < R(z)`.
      `R(z) = 0` outside `[z_min_kpc, z_max_kpc]`, so flat end caps are handled naturally.

Applicability limits:
    * Sightline crossings are located by a uniform scan followed by bisection. Chords
      shorter than the scan spacing (grazing sightlines) are reported as misses.
    * `depth_kpc = s_exit - s_enter` spans the first entry to the last exit. For surfaces
      that a sightline crosses more than once (`n_segments > 1`) this over-counts the
      interior path; the segment count is returned so callers can audit that case.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import astropy.constants as const
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import PchipInterpolator

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

KPC_TO_CM: float = float(const.kpc.cgs.value)
"""Kiloparsec in centimetres (IAU 2015 via Astropy)."""

_PROFILE_CHECK_POINTS: int = 2049


def _finite_array(name: str, value: ArrayLike) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite.")
    return arr


def _positive_scalar(name: str, value: float) -> float:
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return val


def _profile_nodes(name: str, z: ArrayLike, r: ArrayLike) -> tuple[FloatArray, FloatArray]:
    z_arr = _finite_array(f"z_{name}_kpc", z)
    r_arr = _finite_array(f"r_{name}_kpc", r)
    if z_arr.ndim != 1 or z_arr.shape != r_arr.shape or z_arr.size < 2:
        raise ValueError(f"{name} profile needs matching 1D z and r arrays with >= 2 nodes.")
    if z_arr[0] < 0.0 or np.any(np.diff(z_arr) <= 0.0):
        raise ValueError(f"z_{name}_kpc must be non-negative and strictly increasing.")
    if np.any(r_arr < 0.0):
        raise ValueError(f"r_{name}_kpc must be non-negative.")
    return z_arr, r_arr


@dataclass(frozen=True)
class AxisymmetricSurface:
    """Closed surface of revolution `r = R(z)` about the `z` axis.

    Attributes:
        radius_fn: Vectorized callable mapping heights `z` [kpc] inside
            `[z_min_kpc, z_max_kpc]` to cylindrical radii `R(z) >= 0` [kpc].
        z_min_kpc: Lowest height covered by the surface [kpc].
        z_max_kpc: Highest height covered by the surface [kpc].
        r_max_kpc: Upper bound on `R(z)` over the whole surface [kpc]; used to bracket
            sightline scans, so it must not be smaller than the true maximum radius.
    """

    radius_fn: Callable[[FloatArray], FloatArray]
    z_min_kpc: float
    z_max_kpc: float
    r_max_kpc: float

    def __post_init__(self) -> None:
        z_lo = float(self.z_min_kpc)
        z_hi = float(self.z_max_kpc)
        if not (np.isfinite(z_lo) and np.isfinite(z_hi)) or z_hi <= z_lo:
            raise ValueError("z_max_kpc must exceed z_min_kpc and both must be finite.")
        r_max = _positive_scalar("r_max_kpc", self.r_max_kpc)
        z_check = np.linspace(z_lo, z_hi, _PROFILE_CHECK_POINTS)
        r_check = np.asarray(self.radius_fn(z_check), dtype=np.float64)
        if r_check.shape != z_check.shape or not np.all(np.isfinite(r_check)):
            raise ValueError("radius_fn must return finite radii with the shape of its input.")
        if np.any(r_check < 0.0):
            raise ValueError("radius_fn must return non-negative radii.")
        if np.any(r_check > r_max * (1.0 + 1e-12)):
            raise ValueError("r_max_kpc is smaller than the sampled maximum of radius_fn.")

    def radius(self, z_kpc: ArrayLike) -> FloatArray:
        """Return `R(z)` [kpc], with `R = 0` outside `[z_min_kpc, z_max_kpc]`."""
        z = _finite_array("z_kpc", z_kpc)
        out = np.zeros(z.shape, dtype=np.float64)
        covered = (z >= self.z_min_kpc) & (z <= self.z_max_kpc)
        if np.any(covered):
            out[covered] = np.asarray(self.radius_fn(z[covered]), dtype=np.float64)
        return out

    @classmethod
    def sphere(cls, radius_kpc: float, center_z_kpc: float = 0.0) -> AxisymmetricSurface:
        """Sphere of radius `radius_kpc` centred on the axis at height `center_z_kpc`."""
        a = _positive_scalar("radius_kpc", radius_kpc)
        zc = float(center_z_kpc)
        if not np.isfinite(zc):
            raise ValueError("center_z_kpc must be finite.")

        def _radius(z: FloatArray) -> FloatArray:
            return np.sqrt(np.maximum(a * a - (z - zc) ** 2, 0.0))

        return cls(radius_fn=_radius, z_min_kpc=zc - a, z_max_kpc=zc + a, r_max_kpc=a)

    @classmethod
    def from_profiles(
        cls,
        z_north_kpc: ArrayLike,
        r_north_kpc: ArrayLike,
        z_south_kpc: ArrayLike | None = None,
        r_south_kpc: ArrayLike | None = None,
    ) -> AxisymmetricSurface:
        """Build a surface from tabulated northern and southern `R(|z|)` profiles.

        Each hemisphere is interpolated with a shape-preserving monotone cubic (PCHIP), which
        never overshoots the nodes, so `R(z)` stays non-negative and bounded by the largest
        tabulated radius. Heights `z >= 0` use the northern profile and `z < 0` the southern
        one; `R = 0` outside each hemisphere's tabulated height range.

        Args:
            z_north_kpc: Strictly increasing northern heights `z >= 0` [kpc].
            r_north_kpc: Northern radii `R(z)` [kpc] at `z_north_kpc`.
            z_south_kpc: Strictly increasing southern depths `|z| >= 0` [kpc]; if omitted,
                the southern lobe mirrors the northern one.
            r_south_kpc: Southern radii [kpc] at `z_south_kpc`.
        """
        zn, rn = _profile_nodes("north", z_north_kpc, r_north_kpc)
        if (z_south_kpc is None) != (r_south_kpc is None):
            raise ValueError("Provide both z_south_kpc and r_south_kpc, or neither.")
        if z_south_kpc is None or r_south_kpc is None:
            zs, rs = zn, rn
        else:
            zs, rs = _profile_nodes("south", z_south_kpc, r_south_kpc)
        north = PchipInterpolator(zn, rn, extrapolate=False)
        south = PchipInterpolator(zs, rs, extrapolate=False)

        def _radius(z: FloatArray) -> FloatArray:
            out = np.zeros(z.shape, dtype=np.float64)
            is_north = z >= 0.0
            in_north = is_north & (z >= zn[0]) & (z <= zn[-1])
            in_south = ~is_north & (-z >= zs[0]) & (-z <= zs[-1])
            out[in_north] = np.maximum(north(z[in_north]), 0.0)
            out[in_south] = np.maximum(south(-z[in_south]), 0.0)
            return out

        return cls(
            radius_fn=_radius,
            z_min_kpc=-float(zs[-1]),
            z_max_kpc=float(zn[-1]),
            r_max_kpc=float(max(rn.max(), rs.max())),
        )


@dataclass(frozen=True)
class RayIntersections:
    """Entry/exit geometry of Galactic sightlines through an axisymmetric surface.

    All arrays share the broadcast shape of the input longitudes and latitudes. Sightlines
    that miss the surface have `hit = False`, `depth_kpc = 0`, `n_segments = 0`, and NaN in
    every distance and position field (there is no physical entry or exit point to report).

    Attributes:
        hit: True where the sightline passes through the interior.
        s_enter_kpc: Distance from the observer to the first entry point [kpc]
            (`0` if the observer is inside the surface).
        s_exit_kpc: Distance from the observer to the last exit point [kpc].
        depth_kpc: Chord depth `s_exit - s_enter` [kpc].
        s_mid_kpc: Distance to the chord midpoint [kpc].
        r_enter_kpc: Cylindrical radius of the entry point [kpc].
        z_enter_kpc: Height of the entry point [kpc].
        r_exit_kpc: Cylindrical radius of the exit point [kpc].
        z_exit_kpc: Height of the exit point [kpc].
        n_segments: Number of disjoint interior intervals resolved by the scan.
    """

    hit: BoolArray
    s_enter_kpc: FloatArray
    s_exit_kpc: FloatArray
    depth_kpc: FloatArray
    s_mid_kpc: FloatArray
    r_enter_kpc: FloatArray
    z_enter_kpc: FloatArray
    r_exit_kpc: FloatArray
    z_exit_kpc: FloatArray
    n_segments: IntArray


def galactic_ray_direction(lon_rad: ArrayLike, lat_rad: ArrayLike) -> FloatArray:
    """Unit vector `n_hat = (-cos l cos b, sin l cos b, sin b)` of a Galactic sightline.

    The observer sits at `(r_sun, 0, 0)` and `(l, b) = (0, 0)` points at the Galactic Centre.
    Returns an array of shape `broadcast(lon, lat).shape + (3,)`.
    """
    lon, lat = np.broadcast_arrays(
        _finite_array("lon_rad", lon_rad), _finite_array("lat_rad", lat_rad)
    )
    cos_b = np.cos(lat)
    return np.stack([-np.cos(lon) * cos_b, np.sin(lon) * cos_b, np.sin(lat)], axis=-1)


def ray_cylindrical_coordinates(
    s_kpc: ArrayLike,
    lon_rad: ArrayLike,
    lat_rad: ArrayLike,
    *,
    r_sun_kpc: float = 8.2,
) -> tuple[FloatArray, FloatArray]:
    """Galactocentric cylindrical `(r, z)` [kpc] at distance `s_kpc` along a sightline.

    Uses `r^2 = r_sun^2 - 2 r_sun s cos b cos l + s^2 cos^2 b` and `z = s sin b`. The three
    inputs broadcast against each other.
    """
    r0 = _positive_scalar("r_sun_kpc", r_sun_kpc)
    s = np.asarray(s_kpc, dtype=np.float64)
    lon = np.asarray(lon_rad, dtype=np.float64)
    lat = np.asarray(lat_rad, dtype=np.float64)
    p = s * np.cos(lat)
    x = r0 - p * np.cos(lon)
    y = p * np.sin(lon)
    return np.hypot(x, y), s * np.sin(lat)


def _scan_brackets(
    surface: AxisymmetricSurface, lon: FloatArray, lat: FloatArray, r0: float
) -> tuple[FloatArray, FloatArray, BoolArray]:
    """Per-sightline distance bracket `[s_lo, s_hi]` that can contain interior points.

    Intersects the exact solution of `r(s) <= r_max` with the range of `s` for which
    `z(s)` lies inside `[z_min, z_max]`.
    """
    cos_b = np.cos(lat)
    sin_b = np.sin(lat)
    disc = surface.r_max_kpc**2 - (r0 * np.sin(lon)) ** 2
    reachable = disc >= 0.0
    root = np.sqrt(np.where(reachable, disc, 0.0))
    s_lo = np.zeros(lon.shape, dtype=np.float64)
    s_hi = np.full(lon.shape, np.inf, dtype=np.float64)

    # Radial bracket: projected distance p = s cos b solves p^2 - 2 r0 cos(l) p + r0^2 <= r_max^2
    oblique = cos_b > 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        s_lo = np.where(oblique, np.maximum(s_lo, (r0 * np.cos(lon) - root) / cos_b), s_lo)
        s_hi = np.where(oblique, np.minimum(s_hi, (r0 * np.cos(lon) + root) / cos_b), s_hi)
    # A sightline along the rotation axis direction keeps r = r0 for all s
    reachable &= oblique | (r0 <= surface.r_max_kpc)

    # Vertical bracket: z(s) = s sin b must lie inside [z_min, z_max]
    upward = sin_b > 1e-12
    downward = sin_b < -1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        s_lo = np.where(upward, np.maximum(s_lo, surface.z_min_kpc / sin_b), s_lo)
        s_hi = np.where(upward, np.minimum(s_hi, surface.z_max_kpc / sin_b), s_hi)
        s_lo = np.where(downward, np.maximum(s_lo, surface.z_max_kpc / sin_b), s_lo)
        s_hi = np.where(downward, np.minimum(s_hi, surface.z_min_kpc / sin_b), s_hi)
    in_plane = ~(upward | downward)
    reachable &= ~in_plane | ((surface.z_min_kpc <= 0.0) & (surface.z_max_kpc >= 0.0))

    valid = reachable & np.isfinite(s_hi) & (s_hi > s_lo)
    return s_lo, s_hi, valid


def ray_axisymmetric_intersections(
    surface: AxisymmetricSurface,
    lon_rad: ArrayLike,
    lat_rad: ArrayLike,
    *,
    r_sun_kpc: float = 8.2,
    n_scan: int = 512,
    n_bisect: int = 48,
    ray_chunk_size: int = 4096,
) -> RayIntersections:
    """Find where Galactic sightlines enter and exit an axisymmetric surface.

    Solves `r(s) = R(z(s))` with `r^2(s) = r_sun^2 - 2 r_sun s cos b cos l + s^2 cos^2 b`
    and `z(s) = s sin b`. Each sightline is scanned on `n_scan` uniform samples inside an
    analytic bracket, then the first entry and last exit are refined by `n_bisect`
    bisection steps (absolute accuracy `bracket / n_scan / 2^n_bisect`).

    Args:
        surface: Surface of revolution `R(z)`.
        lon_rad: Galactic longitudes [rad].
        lat_rad: Galactic latitudes in `[-pi/2, pi/2]` [rad]; broadcast against `lon_rad`.
        r_sun_kpc: Galactocentric distance of the observer [kpc].
        n_scan: Uniform scan samples per sightline (>= 8).
        n_bisect: Bisection refinements per crossing (>= 1).
        ray_chunk_size: Sightlines processed per vectorized chunk (bounds peak memory).

    Returns:
        `RayIntersections` with the broadcast shape of `lon_rad` and `lat_rad`.
    """
    r0 = _positive_scalar("r_sun_kpc", r_sun_kpc)
    if n_scan < 8 or n_bisect < 1 or ray_chunk_size < 1:
        raise ValueError("n_scan must be >= 8, n_bisect >= 1, and ray_chunk_size >= 1.")
    lon_b, lat_b = np.broadcast_arrays(
        _finite_array("lon_rad", lon_rad), _finite_array("lat_rad", lat_rad)
    )
    if np.any(np.abs(lat_b) > 0.5 * np.pi + 1e-12):
        raise ValueError("lat_rad must lie within [-pi/2, pi/2].")
    shape = lon_b.shape
    lon = np.ascontiguousarray(lon_b, dtype=np.float64).ravel()
    lat = np.ascontiguousarray(lat_b, dtype=np.float64).ravel()
    n_ray = lon.size

    s_lo, s_hi, valid = _scan_brackets(surface, lon, lat, r0)
    hit = np.zeros(n_ray, dtype=bool)
    s_enter = np.full(n_ray, np.nan)
    s_exit = np.full(n_ray, np.nan)
    n_segments = np.zeros(n_ray, dtype=np.int64)

    def _inside(s: FloatArray, lon_sub: FloatArray, lat_sub: FloatArray) -> BoolArray:
        r, z = ray_cylindrical_coordinates(s, lon_sub, lat_sub, r_sun_kpc=r0)
        return r < surface.radius(z)

    def _bisect(
        s_out: FloatArray, s_in: FloatArray, lon_sub: FloatArray, lat_sub: FloatArray
    ) -> FloatArray:
        """Refine a crossing bracketed by an outside point `s_out` and inside point `s_in`."""
        for _ in range(n_bisect):
            mid = 0.5 * (s_out + s_in)
            inside_mid = _inside(mid, lon_sub, lat_sub)
            s_in = np.where(inside_mid, mid, s_in)
            s_out = np.where(inside_mid, s_out, mid)
        return 0.5 * (s_out + s_in)

    t_scan = np.linspace(0.0, 1.0, n_scan)
    idx_valid = np.flatnonzero(valid)
    for start in range(0, idx_valid.size, ray_chunk_size):
        idx = idx_valid[start : start + ray_chunk_size]
        lo = s_lo[idx][:, None]
        span = (s_hi[idx] - s_lo[idx])[:, None]
        s_grid = lo + span * t_scan[None, :]
        inside = _inside(s_grid, lon[idx][:, None], lat[idx][:, None])
        any_inside = inside.any(axis=1)
        if not np.any(any_inside):
            continue
        rows = np.flatnonzero(any_inside)
        sub = idx[rows]
        ins = inside[rows]
        grid = s_grid[rows]
        first = np.argmax(ins, axis=1)
        last = n_scan - 1 - np.argmax(ins[:, ::-1], axis=1)
        row_ids = np.arange(rows.size)

        # Entry: bracket edge if already inside at the first sample, else bisect
        enter = grid[row_ids, first].copy()
        need = first > 0
        if np.any(need):
            enter[need] = _bisect(
                grid[row_ids[need], first[need] - 1],
                grid[row_ids[need], first[need]],
                lon[sub[need]],
                lat[sub[need]],
            )
        # Exit: bracket edge if still inside at the last sample, else bisect
        leave = grid[row_ids, last].copy()
        need = last < n_scan - 1
        if np.any(need):
            leave[need] = _bisect(
                grid[row_ids[need], last[need] + 1],
                grid[row_ids[need], last[need]],
                lon[sub[need]],
                lat[sub[need]],
            )

        rising = np.count_nonzero(ins[:, 1:] & ~ins[:, :-1], axis=1) + ins[:, 0].astype(np.int64)
        hit[sub] = True
        s_enter[sub] = enter
        s_exit[sub] = leave
        n_segments[sub] = rising

    depth = np.where(hit, s_exit - s_enter, 0.0)
    s_mid = 0.5 * (s_enter + s_exit)
    r_in, z_in = ray_cylindrical_coordinates(s_enter, lon, lat, r_sun_kpc=r0)
    r_out, z_out = ray_cylindrical_coordinates(s_exit, lon, lat, r_sun_kpc=r0)
    return RayIntersections(
        hit=hit.reshape(shape),
        s_enter_kpc=s_enter.reshape(shape),
        s_exit_kpc=s_exit.reshape(shape),
        depth_kpc=depth.reshape(shape),
        s_mid_kpc=s_mid.reshape(shape),
        r_enter_kpc=r_in.reshape(shape),
        z_enter_kpc=z_in.reshape(shape),
        r_exit_kpc=r_out.reshape(shape),
        z_exit_kpc=z_out.reshape(shape),
        n_segments=n_segments.reshape(shape),
    )


def line_of_sight_average(
    field_fn: Callable[[FloatArray, FloatArray], FloatArray],
    surface: AxisymmetricSurface,
    lon_rad: ArrayLike,
    lat_rad: ArrayLike,
    *,
    r_sun_kpc: float = 8.2,
    n_nodes: int = 16,
    intersections: RayIntersections | None = None,
    ray_chunk_size: int = 2048,
) -> tuple[FloatArray, RayIntersections]:
    """Path-average a scalar or spectral field between a sightline's entry and exit points.

    Evaluates `<f>(l, b) = (1 / d) * integral_{s_-}^{s_+} f(r(s), z(s)) ds` with an
    `n_nodes`-point Gauss-Legendre rule on `[s_-, s_+]`. For single-segment convex or
    star-shaped intersections (`intersections.n_segments <= 1`) the path stays strictly
    inside the surface; for multi-segment rays (`n_segments > 1`) the integral spans
    `[s_enter, s_exit]` including exterior gaps, so callers should audit `n_segments`.

    Args:
        field_fn: Callable `(r_kpc, z_kpc) -> f` receiving two arrays of shape
            `(n_rays, n_nodes)` (signed heights `z`) and returning an array of shape
            `(n_rays, n_nodes)` or `(n_rays, n_nodes, ...)` for spectral fields.
        surface: Surface of revolution bounding the averaging path.
        lon_rad: Galactic longitudes [rad].
        lat_rad: Galactic latitudes [rad]; broadcast against `lon_rad`.
        r_sun_kpc: Galactocentric distance of the observer [kpc].
        n_nodes: Gauss-Legendre nodes along each chord (>= 2).
        intersections: Optional precomputed `ray_axisymmetric_intersections` result for the
            same `(lon_rad, lat_rad, r_sun_kpc)`; recomputed with default settings if omitted.
        ray_chunk_size: Sightlines evaluated per `field_fn` call (bounds peak memory).

    Returns:
        Tuple `(average, intersections)`. `average` has shape
        `broadcast(lon, lat).shape + trailing field shape` in the units of `field_fn`, and is
        NaN on sightlines that miss the surface (`intersections.hit` is False).
    """
    if n_nodes < 2 or ray_chunk_size < 1:
        raise ValueError("n_nodes must be >= 2 and ray_chunk_size >= 1.")
    lon_b, lat_b = np.broadcast_arrays(
        _finite_array("lon_rad", lon_rad), _finite_array("lat_rad", lat_rad)
    )
    shape = lon_b.shape
    if intersections is None:
        intersections = ray_axisymmetric_intersections(surface, lon_b, lat_b, r_sun_kpc=r_sun_kpc)
    elif intersections.hit.shape != shape:
        raise ValueError("intersections do not match the broadcast shape of lon_rad and lat_rad.")
    lon = np.ascontiguousarray(lon_b, dtype=np.float64).ravel()
    lat = np.ascontiguousarray(lat_b, dtype=np.float64).ravel()
    hit = intersections.hit.ravel()
    s_enter = intersections.s_enter_kpc.ravel()
    depth = intersections.depth_kpc.ravel()

    nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
    u_nodes = 0.5 * (nodes + 1.0)
    u_weights = 0.5 * weights

    idx_hit = np.flatnonzero(hit)
    average: FloatArray | None = None
    for start in range(0, idx_hit.size, ray_chunk_size):
        idx = idx_hit[start : start + ray_chunk_size]
        s = s_enter[idx][:, None] + depth[idx][:, None] * u_nodes[None, :]
        r, z = ray_cylindrical_coordinates(
            s, lon[idx][:, None], lat[idx][:, None], r_sun_kpc=r_sun_kpc
        )
        values = np.asarray(field_fn(r, z), dtype=np.float64)
        if values.shape[:2] != s.shape:
            raise ValueError("field_fn must return an array of shape (n_rays, n_nodes, ...).")
        chunk_avg = np.tensordot(values, u_weights, axes=([1], [0]))
        if average is None:
            average = np.full((lon.size, *chunk_avg.shape[1:]), np.nan, dtype=np.float64)
        average[idx] = chunk_avg
    if average is None:
        z_probe = 0.5 * (surface.z_min_kpc + surface.z_max_kpc)
        probe = np.asarray(
            field_fn(np.zeros((1, n_nodes), dtype=np.float64), np.full((1, n_nodes), z_probe)),
            dtype=np.float64,
        )
        if probe.shape[:2] != (1, n_nodes):
            raise ValueError("field_fn must return an array of shape (n_rays, n_nodes, ...).")
        average = np.full((lon.size, *probe.shape[2:]), np.nan, dtype=np.float64)
    return average.reshape(shape + average.shape[1:]), intersections


def pixel_prism_volume_cm3(
    depth_kpc: ArrayLike, distance_kpc: ArrayLike, solid_angle_sr: ArrayLike
) -> FloatArray:
    """Volume `V = Omega * D^2 * d` [cm^3] of a sky pixel treated as a prism.

    Args:
        depth_kpc: Line-of-sight thickness `d >= 0` of the emitting region [kpc].
        distance_kpc: Distance `D >= 0` at which the pixel's sky area is evaluated [kpc].
        solid_angle_sr: Pixel solid angle `Omega >= 0` [sr].

    The prism approximation equals the exact cone-frustum volume `Omega * integral s^2 ds`
    up to the relative correction `d^2 / (12 D^2)` when `D` is the chord midpoint distance.
    """
    depth = _finite_array("depth_kpc", depth_kpc)
    dist = _finite_array("distance_kpc", distance_kpc)
    omega = _finite_array("solid_angle_sr", solid_angle_sr)
    if np.any(depth < 0.0) or np.any(dist < 0.0) or np.any(omega < 0.0):
        raise ValueError("depth_kpc, distance_kpc, and solid_angle_sr must be non-negative.")
    return omega * dist * dist * depth * KPC_TO_CM**3
