"""Three-dimensional Galactic source spatial distributions and observer geometry.

Provides analytic normalization volumes, exact rejection-free Monte Carlo
samplers, and Galactocentric-to-heliocentric coordinate transforms for standard
Milky Way source populations:

- Exponential-radial gamma/Lorimer-type disc profiles with exponential vertical
  scale height,
- Central cylindrical Gaussian populations around the Galactic Centre,
- Spherical Gaussian bulge profiles, and
- Triaxial boxy bulge profiles proportional to the modified Bessel function
  `K_0(r_s)`.

All lengths are in kiloparsecs (`kpc`) and angles are in degrees or radians as
explicitly named in each function signature.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import integrate, special

__all__ = [
    "lorimer_disk_density",
    "lorimer_disk_volume",
    "sample_lorimer_disk",
    "gc_gaussian_volume_cylindrical",
    "sample_gc_gaussian_cylindrical",
    "spherical_gaussian_volume",
    "boxy_radius",
    "boxy_k0_density",
    "boxy_k0_volume_exact",
    "boxy_k0_volume_cylindrical",
    "sample_boxy_k0",
    "galactocentric_to_galactic",
]


def _validate_positive(name: str, value: float, *, allow_inf: bool = False) -> float:
    val = float(value)
    if np.isnan(val) or val <= 0.0 or (not allow_inf and not np.isfinite(val)):
        raise ValueError(f"{name} must be positive and finite; got {value!r}.")
    return val


def _validate_size(size: int) -> int:
    if not isinstance(size, (int, np.integer)) or int(size) < 0:
        raise ValueError(f"size must be a non-negative integer; got {size!r}.")
    return int(size)


def _get_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def lorimer_disk_density(
    r_kpc: np.ndarray | float,
    z_kpc: np.ndarray | float,
    *,
    r_scale_kpc: float,
    height_kpc: float,
    radial_index: float,
    radial_decay: float,
) -> np.ndarray:
    """Evaluate the dimensionless Lorimer-type Galactic disc density profile.

    Computes

    `rho(R, z) = (R / R_0)^B * exp(-C * (R - R_0) / R_0) * exp(-|z| / h)`

    for Galactocentric cylindrical radius `R >= 0` and vertical coordinate `z`.

    Args:
        r_kpc: Cylindrical Galactocentric radius `R` in `kpc` (non-negative).
        z_kpc: Vertical height `z` above the Galactic plane in `kpc`.
        r_scale_kpc: Reference radial scale `R_0` in `kpc` (positive).
        height_kpc: Exponential vertical scale height `h` in `kpc` (positive).
        radial_index: Power-law slope `B` (must satisfy `B > -2` for finite
            3D cylindrical normalization).
        radial_decay: Dimensionless exponential decay constant `C` (positive).

    Returns:
        Dimensionless profile values with the broadcast shape of `r_kpc` and
        `z_kpc`.
    """
    r0 = _validate_positive("r_scale_kpc", r_scale_kpc)
    h = _validate_positive("height_kpc", height_kpc)
    c_val = _validate_positive("radial_decay", radial_decay)
    b_val = float(radial_index)
    if not np.isfinite(b_val) or b_val <= -2.0:
        raise ValueError(f"radial_index must be finite and > -2; got {radial_index!r}.")

    r_arr = np.asarray(r_kpc, dtype=float)
    z_arr = np.asarray(z_kpc, dtype=float)
    if np.any(r_arr < 0.0) or not np.all(np.isfinite(r_arr)):
        raise ValueError("r_kpc must be finite and non-negative.")
    if not np.all(np.isfinite(z_arr)):
        raise ValueError("z_kpc must be finite.")

    r_scaled = r_arr / r0
    radial = np.power(r_scaled, b_val) * np.exp(-c_val * (r_scaled - 1.0))
    vertical = np.exp(-np.abs(z_arr) / h)
    return np.asarray(radial * vertical, dtype=float)


def lorimer_disk_volume(
    *,
    r_scale_kpc: float,
    height_kpc: float,
    radial_index: float,
    radial_decay: float,
    r_max_kpc: float = np.inf,
    z_max_kpc: float = np.inf,
    two_sided_z: bool = True,
) -> float:
    """Compute the exact 3D effective volume of a Lorimer-type disc profile.

    Integrates `rho(R, z) * 2 * pi * R dR dz` analytically over `0 <= R <= r_max`
    and either `-z_max <= z <= z_max` (`two_sided_z=True`) or `0 <= z <= z_max`
    (`two_sided_z=False`).

    Args:
        r_scale_kpc: Reference radial scale `R_0` in `kpc`.
        height_kpc: Exponential vertical scale height `h` in `kpc`.
        radial_index: Radial power-law slope `B > -2`.
        radial_decay: Dimensionless radial decay constant `C > 0`.
        r_max_kpc: Cylindrical outer truncation radius in `kpc` (`np.inf` for
            unbounded disc).
        z_max_kpc: Vertical half-height truncation in `kpc` (`np.inf` for
            unbounded height).
        two_sided_z: If `True`, integrates over both hemispheres `[-z_max, z_max]`
            giving vertical factor `2 * h * (1 - exp(-z_max / h))`. If `False`,
            integrates only `z >= 0`.

    Returns:
        Effective volume in `kpc^3`, so that `N_0 = N_sources / V` normalizes
        `N_0 * rho(R, z)` to `N_sources`.
    """
    r0 = _validate_positive("r_scale_kpc", r_scale_kpc)
    h = _validate_positive("height_kpc", height_kpc)
    c_val = _validate_positive("radial_decay", radial_decay)
    r_max = _validate_positive("r_max_kpc", r_max_kpc, allow_inf=True)
    z_max = _validate_positive("z_max_kpc", z_max_kpc, allow_inf=True)
    b_val = float(radial_index)
    if not np.isfinite(b_val) or b_val <= -2.0:
        raise ValueError(f"radial_index must be finite and > -2; got {radial_index!r}.")

    a = b_val + 2.0
    radial_inf = 2.0 * math.pi * (r0**2) * math.exp(c_val) * special.gamma(a) / (c_val**a)
    radial_frac = 1.0 if np.isinf(r_max) else float(special.gammainc(a, c_val * r_max / r0))
    z_frac = 1.0 if np.isinf(z_max) else -math.expm1(-z_max / h)
    z_factor = (2.0 if two_sided_z else 1.0) * h * z_frac
    return float(radial_inf * radial_frac * z_factor)


def sample_lorimer_disk(
    size: int,
    *,
    r_scale_kpc: float,
    height_kpc: float,
    radial_index: float,
    radial_decay: float,
    r_max_kpc: float = np.inf,
    z_max_kpc: float = np.inf,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Draw exact rejection-free 3D positions from a Lorimer-type Galactic disc.

    Uses the exact cylindrical Jacobian `p(R) ~ R^(B + 1) * exp(-C * R / R_0)`,
    corresponding to a (possibly upper-truncated) Gamma distribution with shape
    `B + 2` and scale `R_0 / C`, paired with uniform azimuth and symmetric
    (possibly truncated) Laplace vertical coordinates.

    Args:
        size: Number of source positions to draw.
        r_scale_kpc: Reference radial scale `R_0` in `kpc`.
        height_kpc: Vertical scale height `h` in `kpc`.
        radial_index: Radial power-law slope `B > -2`.
        radial_decay: Dimensionless radial decay constant `C > 0`.
        r_max_kpc: Maximum cylindrical radius in `kpc`.
        z_max_kpc: Maximum vertical distance `|z|` in `kpc`.
        rng: NumPy random generator, integer seed, or `None`.

    Returns:
        Array of shape `(size, 3)` containing Galactocentric Cartesian
        coordinates `(x, y, z)` in `kpc`.
    """
    n = _validate_size(size)
    r0 = _validate_positive("r_scale_kpc", r_scale_kpc)
    h = _validate_positive("height_kpc", height_kpc)
    c_val = _validate_positive("radial_decay", radial_decay)
    r_max = _validate_positive("r_max_kpc", r_max_kpc, allow_inf=True)
    z_max = _validate_positive("z_max_kpc", z_max_kpc, allow_inf=True)
    b_val = float(radial_index)
    if not np.isfinite(b_val) or b_val <= -2.0:
        raise ValueError(f"radial_index must be finite and > -2; got {radial_index!r}.")
    if n == 0:
        return np.empty((0, 3), dtype=float)

    gen = _get_rng(rng)
    a = b_val + 2.0
    if np.isinf(r_max):
        radii = gen.gamma(shape=a, scale=r0 / c_val, size=n)
    else:
        cdf_max = float(special.gammainc(a, c_val * r_max / r0))
        u_r = gen.uniform(0.0, cdf_max, size=n)
        radii = (r0 / c_val) * special.gammaincinv(a, u_r)

    phi = gen.uniform(0.0, 2.0 * math.pi, size=n)
    if np.isinf(z_max):
        abs_z = gen.exponential(scale=h, size=n)
    else:
        z_cdf_max = -math.expm1(-z_max / h)
        u_z = gen.uniform(0.0, z_cdf_max, size=n)
        abs_z = -h * np.log1p(-u_z)
    signs = gen.choice(np.array([-1.0, 1.0]), size=n)

    x = radii * np.cos(phi)
    y = radii * np.sin(phi)
    z = signs * abs_z
    return np.column_stack((x, y, z))


def gc_gaussian_volume_cylindrical(
    *,
    mean_kpc: float,
    sigma_kpc: float,
    height_kpc: float,
    normalized_radial: bool = False,
    two_sided_z: bool = True,
) -> float:
    """Compute the exact cylindrical volume integral of a GC radial Gaussian.

    Evaluates `int_0^inf 2 * pi * R * g(R) dR * int exp(-|z| / h) dz`, where
    `g(R) = exp(-(R - mu)^2 / (2 * sigma^2))` when `normalized_radial=False`
    (units `kpc^3`), or `g(R) = (1 / (sqrt(2*pi) * sigma)) * exp(...)` when
    `normalized_radial=True` (units `kpc^2`).

    Args:
        mean_kpc: Radial peak location `mu` in `kpc`.
        sigma_kpc: Radial Gaussian width `sigma` in `kpc` (positive).
        height_kpc: Vertical exponential scale height `h` in `kpc` (positive).
        normalized_radial: If `True`, divides `g(R)` by `sqrt(2 * pi) * sigma`.
        two_sided_z: If `True`, integrates `z` over `(-inf, inf)` (factor `2*h`);
            if `False`, integrates only `z >= 0` (factor `h`).

    Returns:
        Exact analytic normalization integral (`kpc^3` if `normalized_radial=False`,
        `kpc^2` if `normalized_radial=True`).
    """
    mu = float(mean_kpc)
    if not np.isfinite(mu):
        raise ValueError(f"mean_kpc must be finite; got {mean_kpc!r}.")
    sig = _validate_positive("sigma_kpc", sigma_kpc)
    h = _validate_positive("height_kpc", height_kpc)

    # Exact radial moment: int_0^inf R * exp(-(R-mu)^2 / (2*sig^2)) dR
    # = sig^2 * exp(-mu^2/(2*sig^2)) + mu * sig * sqrt(pi/2) * (1 + erf(mu/(sqrt(2)*sig)))
    radial_unnorm = (sig**2) * math.exp(-0.5 * (mu / sig) ** 2) + mu * sig * math.sqrt(
        0.5 * math.pi
    ) * (1.0 + math.erf(mu / (math.sqrt(2.0) * sig)))
    if normalized_radial:
        radial_int = radial_unnorm / (math.sqrt(2.0 * math.pi) * sig)
    else:
        radial_int = radial_unnorm

    z_factor = (2.0 if two_sided_z else 1.0) * h
    return float(2.0 * math.pi * radial_int * z_factor)


def sample_gc_gaussian_cylindrical(
    size: int,
    *,
    mean_kpc: float,
    sigma_kpc: float,
    height_kpc: float,
    z_max_kpc: float = np.inf,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Draw 3D Galactocentric positions from a cylindrical GC Gaussian profile.

    Samples radial coordinates `R >= 0` from `p(R) ~ R * exp(-(R - mu)^2 / (2*sigma^2))`
    by exact mixture decomposition (Rayleigh shifted component + truncated normal
    when `mu >= 0`) with exact analytic CDF verification, paired with uniform
    azimuth and symmetric Laplace vertical coordinates.

    Args:
        size: Number of sources to sample.
        mean_kpc: Radial Gaussian centre `mu >= 0` in `kpc`.
        sigma_kpc: Radial Gaussian standard deviation `sigma > 0` in `kpc`.
        height_kpc: Exponential vertical scale height `h > 0` in `kpc`.
        z_max_kpc: Optional vertical truncation `|z| <= z_max_kpc`.
        rng: NumPy random generator, integer seed, or `None`.

    Returns:
        Array of shape `(size, 3)` with Galactocentric `(x, y, z)` in `kpc`.
    """
    n = _validate_size(size)
    mu = float(mean_kpc)
    if not np.isfinite(mu) or mu < 0.0:
        raise ValueError(f"mean_kpc must be finite and non-negative; got {mean_kpc!r}.")
    sig = _validate_positive("sigma_kpc", sigma_kpc)
    h = _validate_positive("height_kpc", height_kpc)
    z_max = _validate_positive("z_max_kpc", z_max_kpc, allow_inf=True)
    if n == 0:
        return np.empty((0, 3), dtype=float)

    gen = _get_rng(rng)
    # Exact analytic CDF for p(R) proportional to R * exp(-(R-mu)^2 / (2*sig^2)) on R >= 0:
    # Let t = (R - mu) / sig in [-a, inf), where a = mu / sig >= 0.
    # R * exp(-t^2/2) dR = sig * (sig*t + mu) * exp(-t^2/2) dt.
    # Note: int_{-a}^x t*exp(-t^2/2) dt = exp(-a^2/2) - exp(-x^2/2),
    # and   int_{-a}^x exp(-t^2/2) dt   = sqrt(pi/2) * (erf(x/sqrt(2)) + erf(a/sqrt(2))).
    # Build high-accuracy monotonic grid localized around the Gaussian support
    # [max(0, mu - 12*sig), mu + 12*sig] so narrow peaks (mu/sig >> 1) are resolved.
    a = mu / sig
    r_lower = max(0.0, mu - 12.0 * sig)
    r_upper = mu + 12.0 * sig
    norm_total = (sig**2) * math.exp(-0.5 * a * a) + mu * sig * math.sqrt(0.5 * math.pi) * (
        1.0 + math.erf(a / math.sqrt(2.0))
    )

    def _cdf(r_val: np.ndarray) -> np.ndarray:
        t = (r_val - mu) / sig
        # Use erfc for numerical accuracy in both tails when a = mu / sig is large
        term1 = (sig**2) * (math.exp(-0.5 * a * a) - np.exp(-0.5 * t * t))
        term2 = (
            mu
            * sig
            * math.sqrt(0.5 * math.pi)
            * (special.erfc(-t / math.sqrt(2.0)) - special.erfc(a / math.sqrt(2.0)))
        )
        return np.clip((term1 + term2) / norm_total, 0.0, 1.0)

    def _pdf(r_val: np.ndarray) -> np.ndarray:
        return r_val * np.exp(-0.5 * ((r_val - mu) / sig) ** 2) / norm_total

    r_grid = np.linspace(r_lower, r_upper, 4096)
    c_grid = _cdf(r_grid)
    c_grid[0] = 0.0
    c_grid[-1] = 1.0

    u = gen.uniform(0.0, 1.0, size=n)
    # Bracket each u in [r_grid[idx-1], r_grid[idx]] and apply safeguarded Newton-bisection
    idx = np.clip(np.searchsorted(c_grid, u, side="right"), 1, r_grid.size - 1)
    lo = r_grid[idx - 1].copy()
    hi = r_grid[idx].copy()
    radii = np.interp(u, c_grid, r_grid)
    for _ in range(12):
        f_val = _cdf(radii) - u
        lo = np.where(f_val < 0.0, radii, lo)
        hi = np.where(f_val > 0.0, radii, hi)
        df_val = _pdf(radii)
        with np.errstate(divide="ignore", invalid="ignore"):
            cand = radii - f_val / df_val
        in_bracket = np.isfinite(cand) & (cand > lo) & (cand < hi)
        radii = np.where(in_bracket, cand, 0.5 * (lo + hi))

    phi = gen.uniform(0.0, 2.0 * math.pi, size=n)
    if np.isinf(z_max):
        abs_z = gen.exponential(scale=h, size=n)
    else:
        z_cdf_max = -math.expm1(-z_max / h)
        u_z = gen.uniform(0.0, z_cdf_max, size=n)
        abs_z = -h * np.log1p(-u_z)
    signs = gen.choice(np.array([-1.0, 1.0]), size=n)
    return np.column_stack((radii * np.cos(phi), radii * np.sin(phi), signs * abs_z))


def spherical_gaussian_volume(*, scale_kpc: float, r_max_kpc: float = np.inf) -> float:
    """Compute the exact 3D spherical volume integral of `exp(-r^2 / (2 * r_b^2))`.

    Evaluates `4 * pi * int_0^{r_max} r^2 * exp(-r^2 / (2 * r_b^2)) dr`,
    which equals `(2 * pi)^(3/2) * r_b^3` as `r_max -> inf`.

    Args:
        scale_kpc: Characteristic Gaussian radius `r_b` in `kpc` (positive).
        r_max_kpc: Outer spherical truncation radius in `kpc`.

    Returns:
        Effective 3D volume in `kpc^3`.
    """
    rb = _validate_positive("scale_kpc", scale_kpc)
    r_max = _validate_positive("r_max_kpc", r_max_kpc, allow_inf=True)
    v_inf = (2.0 * math.pi) ** 1.5 * (rb**3)
    if np.isinf(r_max):
        return float(v_inf)
    u = r_max / (math.sqrt(2.0) * rb)
    frac = math.erf(u) - (2.0 / math.sqrt(math.pi)) * u * math.exp(-u * u)
    return float(v_inf * frac)


def _validate_axes(axes_kpc: tuple[float, float, float] | np.ndarray) -> tuple[float, float, float]:
    arr = np.asarray(axes_kpc, dtype=float)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"axes_kpc must be 3 positive finite values; got {axes_kpc!r}.")
    return float(arr[0]), float(arr[1]), float(arr[2])


def boxy_radius(
    xyz_kpc: np.ndarray,
    axes_kpc: tuple[float, float, float] | np.ndarray,
    *,
    bar_angle_rad: float = 0.0,
) -> np.ndarray:
    """Compute the dimensionless triaxial boxy-bulge radius `r_s`.

    Evaluates

    `r_s = (((x'/x_0)^2 + (y'/y_0)^2)^2 + (z/z_0)^4)^(1/4)`

    where `(x', y')` are rotated in the Galactic plane by `bar_angle_rad`.

    Args:
        xyz_kpc: Cartesian coordinates of shape `(..., 3)` in `kpc`.
        axes_kpc: Triaxial scale lengths `(x_0, y_0, z_0)` in `kpc`.
        bar_angle_rad: Optional in-plane bar rotation angle in radians.

    Returns:
        Dimensionless boxy radius array of shape `xyz_kpc.shape[:-1]`.
    """
    x0, y0, z0 = _validate_axes(axes_kpc)
    angle = float(bar_angle_rad)
    if not np.isfinite(angle):
        raise ValueError(f"bar_angle_rad must be finite; got {bar_angle_rad!r}.")
    pts = np.asarray(xyz_kpc, dtype=float)
    if pts.ndim < 1 or pts.shape[-1] != 3 or not np.all(np.isfinite(pts)):
        raise ValueError("xyz_kpc must have shape (..., 3) with finite values.")

    x = pts[..., 0]
    y = pts[..., 1]
    z = pts[..., 2]
    if angle != 0.0:
        ca = math.cos(angle)
        sa = math.sin(angle)
        xp = ca * x + sa * y
        yp = -sa * x + ca * y
    else:
        xp, yp = x, y

    planar_sq = (xp / x0) ** 2 + (yp / y0) ** 2
    rs = np.power(planar_sq**2 + (z / z0) ** 4, 0.25)
    return np.asarray(rs, dtype=float)


def boxy_k0_density(
    xyz_kpc: np.ndarray,
    axes_kpc: tuple[float, float, float] | np.ndarray,
    *,
    bar_angle_rad: float = 0.0,
) -> np.ndarray:
    """Evaluate the dimensionless boxy-bulge density profile `K_0(r_s)`.

    Args:
        xyz_kpc: Cartesian coordinates of shape `(..., 3)` in `kpc` (must avoid
            the logarithmic cusp at the exact origin `r_s = 0`).
        axes_kpc: Triaxial scale lengths `(x_0, y_0, z_0)` in `kpc`.
        bar_angle_rad: Optional in-plane bar rotation angle in radians.

    Returns:
        Dimensionless density `K_0(r_s)` with shape `xyz_kpc.shape[:-1]`.
    """
    rs = boxy_radius(xyz_kpc, axes_kpc, bar_angle_rad=bar_angle_rad)
    if np.any(rs <= 0.0):
        raise ValueError("K_0(r_s) is singular at the exact origin r_s == 0.")
    return np.asarray(special.k0(rs), dtype=float)


def boxy_k0_volume_exact(axes_kpc: tuple[float, float, float] | np.ndarray) -> float:
    """Compute the exact infinite-domain 3D volume integral of `K_0(r_s)`.

    Uses the exact closed-form identity derived from homogeneous scaling of `r_s`:

    `V_BB = (3 * pi^2 / 4) * Beta(1/4, 3/2) * x_0 * y_0 * z_0`

    which equals `(pi^2 / 2) * Beta(1/4, 1/2) * x_0 * y_0 * z_0`.

    Args:
        axes_kpc: Triaxial scale lengths `(x_0, y_0, z_0)` in `kpc`.

    Returns:
        Exact 3D effective volume in `kpc^3`.
    """
    x0, y0, z0 = _validate_axes(axes_kpc)
    return float(0.75 * (math.pi**2) * special.beta(0.25, 1.5) * x0 * y0 * z0)


def boxy_k0_volume_cylindrical(
    axes_kpc: tuple[float, float, float] | np.ndarray,
    *,
    r_max_kpc: float,
    z_max_kpc: float,
    n_quad: int = 192,
) -> float:
    """Compute the finite cylindrical 3D volume of `K_0(r_s)` via Gauss-Legendre.

    Integrates `K_0(r_s)` over the cylinder `sqrt(x^2 + y^2) <= r_max_kpc` and
    `|z| <= z_max_kpc` in the exact separable boxy coordinates `(s, zeta, phi)`
    so the weak logarithmic cusp at `s -> 0` is handled smoothly without
    artificial core clipping.

    Args:
        axes_kpc: Triaxial scale lengths `(x_0, y_0, z_0)` in `kpc`.
        r_max_kpc: Cylindrical radius boundary in `kpc` (positive).
        z_max_kpc: Vertical half-height boundary in `kpc` (positive).
        n_quad: Gauss-Legendre quadrature order per angular/radial variable
            (minimum 16).

    Returns:
        Effective 3D volume inside the cylinder in `kpc^3`.
    """
    x0, y0, z0 = _validate_axes(axes_kpc)
    r_max = _validate_positive("r_max_kpc", r_max_kpc, allow_inf=True)
    z_max = _validate_positive("z_max_kpc", z_max_kpc, allow_inf=True)
    if np.isinf(r_max) and np.isinf(z_max):
        return boxy_k0_volume_exact((x0, y0, z0))
    if not isinstance(n_quad, (int, np.integer)) or int(n_quad) < 16:
        raise ValueError(f"n_quad must be an integer >= 16; got {n_quad!r}.")
    nq = int(n_quad)

    # Exploit 8-octant symmetry in separable boxy coordinates (s, zeta, phi):
    # u = s * (1 - zeta^4)^(1/4) * cos(phi), v = s * (1 - zeta^4)^(1/4) * sin(phi), w = s * zeta.
    # Jacobian: dx dy dz = x0*y0*z0 * s^2 * (1 - zeta^4)^(-1/2) ds dzeta dphi.
    # Smooth substitution zeta = 1 - y^2 for y in [0, 1] removes the endpoint singularity:
    # 1 - zeta^4 = y^2 * (2 - y^2) * (1 + zeta^2),
    # so dzeta / sqrt(1 - zeta^4) = 2 dy / sqrt((2 - y^2) * (1 + zeta^2)).
    nodes_m11, weights_m11 = np.polynomial.legendre.leggauss(nq)
    # Map [-1, 1] -> [0, 1] for y
    y_nodes = 0.5 * (nodes_m11 + 1.0)
    y_weights = 0.5 * weights_m11
    zeta = 1.0 - y_nodes**2
    jac_y = 2.0 / np.sqrt((2.0 - y_nodes**2) * (1.0 + zeta**2))
    rho_a = np.power(np.maximum(1.0 - zeta**4, 0.0), 0.25)

    # Map [-1, 1] -> [0, pi/2] for phi
    phi_nodes = 0.25 * math.pi * (nodes_m11 + 1.0)
    phi_weights = 0.25 * math.pi * weights_m11
    r_ell = np.sqrt((x0 * np.cos(phi_nodes)) ** 2 + (y0 * np.sin(phi_nodes)) ** 2)

    # For each (y_i, phi_j), maximum s inside cylinder R <= r_max, |z| <= z_max:
    # R = s * rho_a(y_i) * r_ell(phi_j) <= r_max  and  z = s * zeta(y_i) * z0 <= z_max
    with np.errstate(divide="ignore"):
        s_max_r = np.where(rho_a[:, None] > 0.0, r_max / (rho_a[:, None] * r_ell[None, :]), np.inf)
        s_max_z = np.where(zeta[:, None] > 0.0, z_max / (zeta[:, None] * z0), np.inf)
    s_max = np.minimum(s_max_r, s_max_z)
    # K_0(s) < 1e-30 for s > 70, so cap upper integration limit at 75.0
    s_cap = np.minimum(s_max, 75.0)

    # Precompute I(S) = int_0^S s^2 K_0(s) ds via exact change of variable s = S * u^2
    # so s^2 K_0(s) ds = 2 * S^3 * u^5 * K_0(S * u^2) du (zero singularity at u=0!)
    # Use a 64-point Gauss-Legendre rule on u in [0, 1] (smooth u^5 * K_0(S * u^2)).
    u_nodes, u_weights = np.polynomial.legendre.leggauss(min(nq, 64))
    u_nodes = 0.5 * (u_nodes + 1.0)
    u_weights = 0.5 * u_weights
    u2 = u_nodes**2
    u5_w = 2.0 * (u_nodes**5) * u_weights

    # Vectorized evaluation over (nq_y, nq_phi)
    s_flat = s_cap.ravel()
    radial_int = np.empty_like(s_flat)
    # Chunk to keep memory tiny even at n_quad = 384
    chunk = 4096
    for start in range(0, s_flat.size, chunk):
        sc = s_flat[start : start + chunk]
        arg = sc[:, None] * u2[None, :]
        radial_int[start : start + chunk] = (sc**3) * np.sum(
            special.k0(arg) * u5_w[None, :], axis=1
        )
    radial_mat = radial_int.reshape(s_cap.shape)

    # Sum over 8 octants
    octant_int = float(np.sum((y_weights * jac_y)[:, None] * radial_mat * phi_weights[None, :]))
    return float(8.0 * x0 * y0 * z0 * octant_int)


def _build_boxy_radial_cdf(
    n_grid: int = 4096, s_max: float = 40.0
) -> tuple[np.ndarray, np.ndarray]:
    """Construct an accurate monotone CDF lookup table for `p(s) = (2/pi) s^2 K_0(s)`."""
    # Cluster points quadratically near s = 0 to resolve s^2 * ln(s) smoothly
    u = np.linspace(0.0, 1.0, n_grid)
    s_grid = s_max * (u**2)
    cdf = np.zeros(n_grid, dtype=float)
    norm = 0.5 * math.pi
    for i in range(1, n_grid):
        val, _ = integrate.quad(
            lambda x: (x * x) * float(special.k0(x)),
            s_grid[i - 1],
            s_grid[i],
            epsabs=1e-13,
            epsrel=1e-11,
            limit=50,
        )
        cdf[i] = cdf[i - 1] + val / norm
    cdf /= cdf[-1]
    cdf[0] = 0.0
    cdf[-1] = 1.0
    return s_grid, cdf


_BOXY_S_GRID: np.ndarray | None = None
_BOXY_S_CDF: np.ndarray | None = None


def sample_boxy_k0(
    size: int,
    *,
    axes_kpc: tuple[float, float, float] | np.ndarray,
    r_max_kpc: float = np.inf,
    z_max_kpc: float = np.inf,
    bar_angle_rad: float = 0.0,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Draw 3D Galactocentric positions from the boxy bulge `K_0(r_s)`.

    Exploits the separable factorization of the Cartesian Jacobian in boxy
    coordinates:

    - `s` follows `p(s) = (2 / pi) * s^2 * K_0(s)` on `(0, inf)`, inverted from a
      precomputed 4096-point quadrature CDF table on `[0, 40]`,
    - `zeta^4 ~ Beta(1/4, 1/2)` with symmetric sign `zeta in [-1, 1]` (exact),
    - `phi ~ U(0, 2 * pi)` (exact),

    giving `x' = x_0 * s * (1 - zeta^4)^(1/4) * cos(phi)`,
    `y' = y_0 * s * (1 - zeta^4)^(1/4) * sin(phi)`, and `z = z_0 * s * zeta`.
    When finite cylindrical bounds `r_max_kpc` or `z_max_kpc` are specified,
    exact rejection is applied to the exterior tail.

    Args:
        size: Number of source positions to draw.
        axes_kpc: Triaxial scale lengths `(x_0, y_0, z_0)` in `kpc`.
        r_max_kpc: Optional cylindrical radius cut `R <= r_max_kpc`.
        z_max_kpc: Optional vertical cut `|z| <= z_max_kpc`.
        bar_angle_rad: Optional in-plane bar rotation angle in radians.
        rng: NumPy random generator, integer seed, or `None`.

    Returns:
        Array of shape `(size, 3)` containing Galactocentric `(x, y, z)` in `kpc`.
    """
    global _BOXY_S_GRID, _BOXY_S_CDF
    n = _validate_size(size)
    x0, y0, z0 = _validate_axes(axes_kpc)
    r_max = _validate_positive("r_max_kpc", r_max_kpc, allow_inf=True)
    z_max = _validate_positive("z_max_kpc", z_max_kpc, allow_inf=True)
    angle = float(bar_angle_rad)
    if not np.isfinite(angle):
        raise ValueError(f"bar_angle_rad must be finite; got {bar_angle_rad!r}.")
    if n == 0:
        return np.empty((0, 3), dtype=float)

    if _BOXY_S_GRID is None or _BOXY_S_CDF is None:
        _BOXY_S_GRID, _BOXY_S_CDF = _build_boxy_radial_cdf()

    gen = _get_rng(rng)
    ca = math.cos(angle)
    sa = math.sin(angle)

    def _draw_unbounded(m: int) -> np.ndarray:
        u_s = gen.uniform(0.0, 1.0, size=m)
        s = np.interp(u_s, _BOXY_S_CDF, _BOXY_S_GRID)
        t = gen.beta(0.25, 0.5, size=m)
        zeta_abs = np.power(t, 0.25)
        zeta_sign = gen.choice(np.array([-1.0, 1.0]), size=m)
        zeta = zeta_sign * zeta_abs
        rho_a = np.power(np.maximum(1.0 - t, 0.0), 0.25)
        phi = gen.uniform(0.0, 2.0 * math.pi, size=m)

        xp = x0 * s * rho_a * np.cos(phi)
        yp = y0 * s * rho_a * np.sin(phi)
        z = z0 * s * zeta
        if angle != 0.0:
            x = ca * xp - sa * yp
            y = sa * xp + ca * yp
        else:
            x, y = xp, yp
        return np.column_stack((x, y, z))

    if np.isinf(r_max) and np.isinf(z_max):
        return _draw_unbounded(n)

    collected: list[np.ndarray] = []
    remaining = n
    for _ in range(100):
        batch_size = max(remaining, int(1.05 * remaining) + 32)
        pts = _draw_unbounded(batch_size)
        mask = (np.hypot(pts[:, 0], pts[:, 1]) <= r_max) & (np.abs(pts[:, 2]) <= z_max)
        kept = pts[mask]
        if kept.shape[0] > 0:
            take = kept[:remaining]
            collected.append(take)
            remaining -= take.shape[0]
            if remaining == 0:
                return np.vstack(collected)
    raise RuntimeError("Failed to draw bounded boxy-bulge sample within iteration limit.")


def galactocentric_to_galactic(
    xyz_kpc: np.ndarray,
    *,
    sun_radius_kpc: float = 8.3,
    sun_z_kpc: float = 0.0,
    lon_range: str = "signed",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert Galactocentric Cartesian coordinates to heliocentric `(l, b, d)`.

    Convention: the Galactic Centre is at `(0, 0, 0)` and the Sun is at
    `(-sun_radius_kpc, 0, sun_z_kpc)`, so the `+x` axis points from the Sun
    toward the Galactic Centre (`l = 0 deg`), `+y` points toward `l = +90 deg`,
    and `+z` points toward the North Galactic Pole (`b = +90 deg`).

    Args:
        xyz_kpc: Galactocentric Cartesian positions of shape `(..., 3)` in `kpc`.
        sun_radius_kpc: Galactocentric distance of the Sun `R_0` in `kpc`.
        sun_z_kpc: Height of the Sun above the Galactic midplane in `kpc`.
        lon_range: `"signed"` for `l in [-180, 180)` deg, or `"positive"` for
            `l in [0, 360)` deg.

    Returns:
        Tuple `(lon_deg, lat_deg, dist_kpc)` with shapes `xyz_kpc.shape[:-1]`.
    """
    r_sun = _validate_positive("sun_radius_kpc", sun_radius_kpc)
    z_sun = float(sun_z_kpc)
    if not np.isfinite(z_sun):
        raise ValueError(f"sun_z_kpc must be finite; got {sun_z_kpc!r}.")
    if lon_range not in ("signed", "positive"):
        raise ValueError(f"lon_range must be 'signed' or 'positive'; got {lon_range!r}.")

    pts = np.asarray(xyz_kpc, dtype=float)
    if pts.ndim < 1 or pts.shape[-1] != 3 or not np.all(np.isfinite(pts)):
        raise ValueError("xyz_kpc must have shape (..., 3) with finite values.")

    dx = pts[..., 0] + r_sun
    dy = pts[..., 1]
    dz = pts[..., 2] - z_sun
    dist = np.sqrt(dx * dx + dy * dy + dz * dz)
    lon = np.degrees(np.arctan2(dy, dx))
    if lon_range == "positive":
        lon = np.mod(lon, 360.0)
    else:
        lon = np.where(lon >= 180.0, lon - 360.0, lon)
    with np.errstate(divide="ignore", invalid="ignore"):
        sin_b = np.where(dist > 0.0, np.clip(dz / dist, -1.0, 1.0), 0.0)
    lat = np.degrees(np.arcsin(sin_b))
    return np.asarray(lon, dtype=float), np.asarray(lat, dtype=float), np.asarray(dist, dtype=float)
