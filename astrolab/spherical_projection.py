"""Optically thin Abel / line-of-sight projection of spherical 3D emissivity profiles.

Computes projected 2D surface brightness profiles, enclosed cumulative fluxes, exact
2D-to-3D luminosity closure, and containment radii (`R_39`, `R_68`) for arbitrary
spherically symmetric volumetric emissivities `q(r)` supported on `[r_min_cm, r_max_cm]`.

Evaluating the line-of-sight integral directly in the path coordinate `z = sqrt(r^2 - b^2)`
completely eliminates the integrable `1 / sqrt(r^2 - b^2)` Abel singularity at the tangent
point `r = b`, enabling high-order Gauss-Legendre integration even across sharp
inner/outer shell boundaries.

Units and conventions:
    * Impact parameters `b_cm` and radii (`r_min_cm`, `r_max_cm`, `split_radii_cm`) in `cm`
      (or any consistent length unit shared with `emissivity_fn`).
    * Volumetric emissivity `q(r)` in `[unit] cm^-3` (e.g. `cm^-3 s^-1 GeV^-1` or
      `erg cm^-3 s^-1`).
    * Total 3D luminosity: `L_3D = 4 pi integral_{r_min}^{r_max} r^2 q(r) dr`.
    * Full line-of-sight column integral (`per_steradian=False`):
      `S(b) = 2 integral_{z_min(b)}^{z_max(b)} q(sqrt(b^2 + z^2)) dz`, satisfying
      `2 pi integral_0^{r_max} S(b) b db = L_3D`.
    * Surface brightness per steradian (`per_steradian=True`, default):
      `I(b) = S(b) / (4 pi) = (1 / (2 pi)) integral_{z_min(b)}^{z_max(b)} q(sqrt(b^2 + z^2)) dz`,
      satisfying `4 pi * 2 pi integral_0^{r_max} I(b) b db = L_3D`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

FloatArray = NDArray[np.float64]


def _non_negative_array(name: str, value: ArrayLike) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError(f"{name} must be finite and non-negative.")
    return arr


def _positive_scalar(name: str, value: float) -> float:
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return val


def _non_negative_scalar(name: str, value: float) -> float:
    val = float(value)
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return val


def _validate_split_radii(split_radii_cm: Sequence[float]) -> list[float]:
    validated: list[float] = []
    for rk in split_radii_cm:
        val = float(rk)
        if not np.isfinite(val) or val < 0.0:
            raise ValueError(f"split_radii_cm entries must be finite and non-negative; got {rk!r}.")
        validated.append(val)
    return validated


def project_spherical_emissivity(
    b_cm: ArrayLike,
    emissivity_fn: Callable[[FloatArray], FloatArray],
    r_max_cm: float,
    *,
    r_min_cm: float = 0.0,
    split_radii_cm: Sequence[float] = (),
    n_per_segment: int = 64,
    per_steradian: bool = True,
    allow_negative: bool = False,
) -> FloatArray:
    """Project a spherical volumetric emissivity `q(r)` onto 2D impact parameter `b`.

    Integrates directly along the line-of-sight coordinate `z in [z_min(b), z_max(b)]`
    with `r = sqrt(b^2 + z^2)` via piecewise Gauss-Legendre quadrature split at any
    specified `split_radii_cm` strictly inside `(max(b, r_min_cm), r_max_cm)`.

    Args:
        b_cm: Impact parameter(s) `b >= 0` in `cm`.
        emissivity_fn: Callable mapping a 1D float64 array of radii `r` [cm] to
            volumetric emissivity `q(r)`.
        r_max_cm: Outer truncation radius `r_max > 0` in `cm` (`q(r) = 0` for `r > r_max`).
        r_min_cm: Inner cavity radius `r_min >= 0` in `cm` (`q(r) = 0` for `r < r_min`).
        split_radii_cm: Optional finite non-negative radial breakpoints (e.g. discontinuities
            or diffusion scales) where `z`-quadrature is split.
        n_per_segment: Gauss-Legendre nodes per `z` sub-interval (`>= 4`, default `64`).
        per_steradian: If `True`, return surface brightness per steradian `I(b) = S(b) / (4 pi)`;
            if `False`, return the full column integral `S(b) = 2 integral q dz`.
        allow_negative: If `False` (default), raise `ValueError` if `emissivity_fn` returns
            any negative value.

    Returns:
        Projected surface brightness array matching the shape of `b_cm` (`0.0` for `b >= r_max`).
    """
    r_min = _non_negative_scalar("r_min_cm", r_min_cm)
    r_max = _positive_scalar("r_max_cm", r_max_cm)
    if r_max <= r_min:
        raise ValueError("r_max_cm must be strictly greater than r_min_cm.")
    n_seg = int(n_per_segment)
    if n_seg < 4:
        raise ValueError("n_per_segment must be at least 4.")

    b_in = _non_negative_array("b_cm", b_cm)
    orig_shape = b_in.shape
    bv = np.atleast_1d(b_in).ravel()

    valid_splits = _validate_split_radii(split_radii_cm)
    extra_r = sorted({rk for rk in valid_splits if r_min < rk < r_max})
    gl_x, gl_w = np.polynomial.legendre.leggauss(n_seg)
    prefactor = (1.0 / (2.0 * math.pi)) if per_steradian else 2.0

    out = np.zeros_like(bv, dtype=np.float64)
    for idx, b_val in enumerate(bv):
        if b_val >= r_max:
            continue
        b2 = b_val * b_val
        z_max = math.sqrt(max(r_max * r_max - b2, 0.0))
        z_min = math.sqrt(max(r_min * r_min - b2, 0.0)) if b_val < r_min else 0.0
        if z_max <= z_min:
            continue

        z_splits = [math.sqrt(rk * rk - b2) for rk in extra_r if rk > max(b_val, r_min)]
        edges = [z_min, *z_splits, z_max]

        z_all: list[FloatArray] = []
        w_all: list[FloatArray] = []
        for z0, z1 in zip(edges[:-1], edges[1:]):
            if z1 <= z0:
                continue
            half = 0.5 * (z1 - z0)
            mid = 0.5 * (z1 + z0)
            z_all.append(mid + half * gl_x)
            w_all.append(half * gl_w)

        if not z_all:
            continue
        z_nodes = np.concatenate(z_all)
        w_nodes = np.concatenate(w_all)
        r_nodes = np.hypot(b_val, z_nodes)
        q_vals = np.asarray(emissivity_fn(r_nodes), dtype=np.float64)
        if not np.all(np.isfinite(q_vals)):
            raise ValueError(f"Non-finite emissivity encountered during projection at b = {b_val}.")
        if not allow_negative and np.any(q_vals < 0.0):
            raise ValueError(
                f"Negative emissivity ({float(np.min(q_vals)):.3e}) encountered at b = {b_val}; "
                "set allow_negative=True for signed projection."
            )
        out[idx] = prefactor * float(np.dot(q_vals, w_nodes))

    return out.reshape(orig_shape)


def uniform_shell_projection(
    b_cm: ArrayLike,
    r_min_cm: float,
    r_max_cm: float,
    emissivity: float = 1.0,
    *,
    per_steradian: bool = True,
) -> FloatArray:
    """Exact analytic projection of uniform shell `q(r) = emissivity` on `[r_min, r_max]`.

    For `r_max = 2 r_min`, exhibits limb brightening with exact ratio `I(r_min) / I(0) = sqrt(3)`.
    """
    r_min = _non_negative_scalar("r_min_cm", r_min_cm)
    r_max = _positive_scalar("r_max_cm", r_max_cm)
    if r_max <= r_min:
        raise ValueError("r_max_cm must be strictly greater than r_min_cm.")
    q0 = float(emissivity)
    if not np.isfinite(q0) or q0 < 0.0:
        raise ValueError("emissivity must be finite and non-negative.")

    b = _non_negative_array("b_cm", b_cm)
    z_out = np.sqrt(np.maximum(r_max * r_max - b * b, 0.0))
    z_in = np.sqrt(np.maximum(r_min * r_min - b * b, 0.0))
    prefactor = (1.0 / (2.0 * math.pi)) if per_steradian else 2.0
    return prefactor * q0 * (z_out - z_in)


def inverse_r_shell_projection(
    b_cm: ArrayLike,
    r_min_cm: float,
    r_max_cm: float,
    scale_cm: float = 1.0,
    *,
    per_steradian: bool = True,
) -> FloatArray:
    """Exact analytic projection of steady-state `q(r) = scale_cm / r` on `[r_min, r_max]`.

    Requires `r_min_cm > 0` so the central line of sight `b = 0` is finite:
    `S(0) = 2 scale_cm ln(r_max / r_min)`. For `r_max = 2 r_min`, the exact limb-to-center
    ratio is `I(r_min) / I(0) = arccosh(2) / ln(2) ~= 1.8999686`.
    """
    r_min = _positive_scalar("r_min_cm", r_min_cm)
    r_max = _positive_scalar("r_max_cm", r_max_cm)
    if r_max <= r_min:
        raise ValueError("r_max_cm must be strictly greater than r_min_cm.")
    sc = _non_negative_scalar("scale_cm", scale_cm)

    b_in = _non_negative_array("b_cm", b_cm)
    scalar = b_in.ndim == 0
    bv = np.atleast_1d(b_in).ravel()
    out = np.zeros_like(bv, dtype=np.float64)

    zero_mask = bv == 0.0
    inner_mask = (bv > 0.0) & (bv < r_min)
    shell_mask = (bv >= r_min) & (bv < r_max)

    if np.any(zero_mask):
        out[zero_mask] = math.log(r_max / r_min)
    if np.any(inner_mask):
        bi = bv[inner_mask]
        out[inner_mask] = np.arccosh(r_max / bi) - np.arccosh(r_min / bi)
    if np.any(shell_mask):
        bs = bv[shell_mask]
        out[shell_mask] = np.arccosh(r_max / bs)

    prefactor = (1.0 / (2.0 * math.pi)) if per_steradian else 2.0
    res = prefactor * sc * out
    return res.reshape(()) if scalar else res.reshape(b_in.shape)


def projected_luminosity_quadrature(
    emissivity_fn: Callable[[FloatArray], FloatArray],
    r_max_cm: float,
    *,
    r_min_cm: float = 0.0,
    split_radii_cm: Sequence[float] = (),
    n_b: int = 64,
    n_z: int = 64,
    allow_negative: bool = False,
) -> float:
    """Compute total 2D-projected luminosity `2 pi integral_0^{r_max} S(b) b db` via Gauss-Legendre.

    Splits the impact-parameter integral at `r_min_cm` and all `split_radii_cm` strictly inside
    `(0, r_max_cm)`, and applies the substitution `u = sqrt(b_hi^2 - b^2)` (`b db = -u du`) on
    each sub-interval to remove the `sqrt(r_edge - b)` shell-edge cusp algebraically. For
    finite-thickness smooth shells (e.g. `(r_max - r_min) / r_min >= 1e-2`), `n_b = n_z = 64`
    matches the 3D volume integral `4 pi integral r^2 q(r) dr` to `< 1e-12` relative error;
    ultra-thin shells (`Delta R / R_1 <= 1e-5`) converge systematically with increasing `n_b`.
    """
    r_min = _non_negative_scalar("r_min_cm", r_min_cm)
    r_max = _positive_scalar("r_max_cm", r_max_cm)
    if r_max <= r_min:
        raise ValueError("r_max_cm must be strictly greater than r_min_cm.")
    nb = int(n_b)
    nz = int(n_z)
    if nb < 8 or nz < 8:
        raise ValueError("n_b and n_z must be at least 8.")

    valid_splits = _validate_split_radii(split_radii_cm)
    cand = [r_min, *valid_splits]
    splits = sorted({rk for rk in cand if 0.0 < rk < r_max})
    edges = [0.0, *splits, r_max]

    gl_x, gl_w = np.polynomial.legendre.leggauss(nb)
    total = 0.0

    for b0, b1 in zip(edges[:-1], edges[1:]):
        u_max = math.sqrt(max(b1 * b1 - b0 * b0, 0.0))
        if u_max <= 0.0:
            continue
        half = 0.5 * u_max
        mid = 0.5 * u_max
        u_nodes = mid + half * gl_x
        b_nodes = np.sqrt(np.maximum(b1 * b1 - u_nodes * u_nodes, 0.0))
        s_vals = project_spherical_emissivity(
            b_nodes,
            emissivity_fn,
            r_max,
            r_min_cm=r_min,
            split_radii_cm=valid_splits,
            n_per_segment=nz,
            per_steradian=False,
            allow_negative=allow_negative,
        )
        total += float(2.0 * math.pi * np.dot(s_vals * u_nodes, half * gl_w))

    return total


def projected_enclosed_flux(
    b_grid_cm: ArrayLike,
    surface_brightness: ArrayLike,
    *,
    per_steradian: bool = True,
) -> FloatArray:
    """Compute cumulative 2D enclosed flux `F(b_0 <= b <= b_i)` on a sorted grid `b_grid_cm`.

    Integrates `factor * 2 pi integral_{b_0}^{b_i} I(b) b db` assuming piecewise-linear `I(b)`
    between grid nodes (exact polynomial integral of `b * I_linear(b)` on each cell). When
    `b_grid_cm[0] == 0`, this is the full enclosed flux `F(< b_i)`; when `b_grid_cm[0] > 0`,
    it is the enclosed flux inside the sampled annulus `[b_grid_cm[0], b_i]`.

    If `per_steradian=True`, `factor = 4 pi` so total enclosed flux equals 3D luminosity `L_3D`;
    if `per_steradian=False`, `factor = 1`.
    """
    b = _non_negative_array("b_grid_cm", b_grid_cm)
    sb = _non_negative_array("surface_brightness", surface_brightness)
    if b.ndim != 1 or sb.ndim != 1 or b.size != sb.size or b.size < 2:
        raise ValueError("b_grid_cm and surface_brightness must be 1D arrays of equal length >= 2.")
    if np.any(np.diff(b) <= 0.0):
        raise ValueError("b_grid_cm must be strictly increasing.")

    b0 = b[:-1]
    b1 = b[1:]
    db = b1 - b0
    i0 = sb[:-1]
    i1 = sb[1:]
    seg = (db / 6.0) * (i0 * (2.0 * b0 + b1) + i1 * (b0 + 2.0 * b1))
    factor = (8.0 * math.pi * math.pi) if per_steradian else (2.0 * math.pi)
    cum = np.empty_like(b, dtype=np.float64)
    cum[0] = 0.0
    cum[1:] = factor * np.cumsum(seg)
    return cum


def projected_containment_radius(
    b_grid_cm: ArrayLike,
    surface_brightness: ArrayLike,
    *,
    fraction: float = 0.39,
) -> float:
    """Return 2D containment radius `R_f` enclosing `fraction` of the sampled projected flux.

    Inverts the exact piecewise-linear cumulative flux integral of `projected_enclosed_flux`:
    inside the bracketing cell `[b_i, b_{i+1}]` with `I(b_i + x) = I_i + k x`, solves
    `b_i I_i x + 0.5 (I_i + b_i k) x^2 + (k / 3) x^3 = target` via `scipy.optimize.brentq`,
    matching exact geometry (`R_f = sqrt(b_0^2 + f (b_max^2 - b_0^2))` for constant brightness).

    Note:
        When `b_grid_cm[0] == 0`, returns the full-source 2D containment radius (for a 2D
        Gaussian `exp(-b^2 / (2 sigma^2))`, `fraction = 1 - exp(-0.5) ~= 0.39347` yields `sigma`).
        When `b_grid_cm[0] > 0`, returns the containment radius within the sampled annulus
        `[b_grid_cm[0], b_grid_cm[-1]]`.

    Args:
        b_grid_cm: Strictly increasing 1D array of impact parameters `b >= 0`.
        surface_brightness: Corresponding non-negative 1D array `I(b)` or `S(b)`.
        fraction: Target enclosed flux fraction in `(0, 1)` (default `0.39`).

    Returns:
        Containment radius `R_f` in the same length unit as `b_grid_cm`.
    """
    frac = float(fraction)
    if not np.isfinite(frac) or not (0.0 < frac < 1.0):
        raise ValueError("fraction must lie strictly inside (0, 1).")

    b = _non_negative_array("b_grid_cm", b_grid_cm)
    sb = _non_negative_array("surface_brightness", surface_brightness)
    cum = projected_enclosed_flux(b, sb, per_steradian=False)
    total = float(cum[-1])
    if total <= 0.0:
        raise ValueError("Total enclosed projected flux must be strictly positive.")

    target_cum = frac * total
    # First index where cum[idx + 1] >= target_cum (handles flat zero-brightness plateaus cleanly)
    idx = int(np.searchsorted(cum, target_cum, side="left")) - 1
    idx = max(0, min(idx, b.size - 2))
    while idx < b.size - 2 and cum[idx + 1] <= cum[idx]:
        idx += 1

    delta_flux_needed = (target_cum - float(cum[idx])) / (2.0 * math.pi)
    if delta_flux_needed <= 0.0:
        return float(b[idx])

    b_i = float(b[idx])
    db = float(b[idx + 1] - b[idx])
    i_0 = float(sb[idx])
    i_1 = float(sb[idx + 1])
    slope = (i_1 - i_0) / db

    def _cell_integral(x: float) -> float:
        return b_i * i_0 * x + 0.5 * (i_0 + b_i * slope) * x * x + (slope / 3.0) * x * x * x

    full_cell = _cell_integral(db)
    if delta_flux_needed >= full_cell:
        return float(b[idx + 1])

    x_root = float(
        brentq(lambda x: _cell_integral(x) - delta_flux_needed, 0.0, db, xtol=1e-15, rtol=1e-14)
    )
    return b_i + x_root


def uniform_shell_path_length(
    b_cm: ArrayLike,
    r_inner_cm: float,
    r_outer_cm: float,
) -> FloatArray:
    """Chord length `s(b)` of a line of sight through a uniform shell `[r_inner, r_outer]`.

    `s(b) = 2 [sqrt(r_outer^2 - b^2) - sqrt(r_inner^2 - b^2)]` for `b < r_inner`,
    `s(b) = 2 sqrt(r_outer^2 - b^2)` for `r_inner <= b <= r_outer`, and `0` outside. The chord
    peaks at the inner-edge tangent `b = r_inner`, and its disc integral recovers the shell
    volume: `2 pi integral_0^{r_outer} s(b) b db = (4 pi / 3) (r_outer^3 - r_inner^3)`.

    Args:
        b_cm: Impact parameter(s) `b >= 0` in `cm` (or any length unit shared with the radii).
        r_inner_cm: Inner shell radius `r_inner >= 0` (`0` gives a solid sphere).
        r_outer_cm: Outer shell radius `r_outer > r_inner`.

    Returns:
        Path length through the emitting shell in the input length unit (shape of `b_cm`).
    """
    return uniform_shell_projection(
        b_cm,
        r_inner_cm,
        r_outer_cm,
        emissivity=1.0,
        per_steradian=False,
    )


def uniform_shell_limb_boost(
    r_inner_cm: ArrayLike,
    r_outer_cm: ArrayLike,
    *,
    r_reference_cm: ArrayLike | None = None,
    aperture_average: bool = False,
) -> FloatArray:
    """Limb-brightening factor of a uniform, optically thin spherical shell.

    Ratio of the peak (inner-edge tangent, `b = r_inner`) surface brightness to a mean
    surface brightness defined over a projected disc of radius `r_reference`:

        B_ref = (3 / 2) r_reference^2 sqrt(r_outer^2 - r_inner^2) / (r_outer^3 - r_inner^3).

    When `aperture_average=False` (default), the denominator is the total 3D shell
    luminosity spread over `pi r_reference^2`. When `aperture_average=True` and
    `r_reference < r_outer` (a straddling shell extending outside `r_reference`), the
    denominator is instead the true mean surface brightness *inside* the projected aperture
    `b <= r_reference`, i.e. `B_aperture = B_ref / f_R` where the enclosed luminosity
    fraction is `f_R = 1 - (r_outer^2 - r_reference^2)^(3/2) / (r_outer^3 - r_inner^3)`.

    With `r_reference = r_outer` (default), both conventions coincide and give exact limits:
    a solid sphere (`r_inner = 0`) yields `B = 3 / 2`, and a thin shell of width
    `w = r_outer - r_inner` yields `B -> sqrt(r_outer / (2 w))`.

    Args:
        r_inner_cm: Inner shell radius/radii `r_inner >= 0` in `cm` (any consistent unit).
        r_outer_cm: Outer shell radius/radii `r_outer > r_inner`.
        r_reference_cm: Radius of the projected reference disc (defaults to `r_outer_cm`).
        aperture_average: If True, normalize by the actual mean surface brightness inside
            `b <= r_reference_cm` (dividing `B_ref` by the enclosed luminosity fraction
            `f_R` whenever `r_reference_cm < r_outer_cm`).

    Returns:
        Dimensionless boost factor, broadcast over the inputs.
    """
    r_in = _non_negative_array("r_inner_cm", r_inner_cm)
    r_out = np.asarray(r_outer_cm, dtype=np.float64)
    if not np.all(np.isfinite(r_out)) or np.any(r_out <= 0.0):
        raise ValueError("r_outer_cm must be finite and strictly positive.")
    if np.any(r_out <= r_in):
        raise ValueError("r_outer_cm must be strictly greater than r_inner_cm.")
    r_ref = r_out if r_reference_cm is None else np.asarray(r_reference_cm, dtype=np.float64)
    if not np.all(np.isfinite(r_ref)) or np.any(r_ref <= 0.0):
        raise ValueError("r_reference_cm must be finite and strictly positive.")

    width = r_out - r_in
    cubic = r_out * r_out + r_out * r_in + r_in * r_in
    boost_ref = 1.5 * r_ref * r_ref * np.sqrt((r_out + r_in) / width) / cubic
    if not aperture_average:
        return boost_ref
    if np.any(r_ref < r_in):
        raise ValueError("aperture_average=True requires r_reference_cm >= r_inner_cm.")
    # Exact full-disc shortcut avoids any cancellation as r_in -> r_out (even 1-ULP thin shells).
    # For partial apertures (r_ref < r_out), branch by r_in / r_out:
    #   - r_in <= 0.5 r_out: rationalised numerator (a^3 - s^3) - b^3 avoids c/a -> 0 cancellation;
    #   - r_in > 0.5 r_out:  1 - s^3 / (a^3 - b^3) avoids a^3 - b^3 cancellation in thin shells.
    r_c = np.minimum(r_ref, r_out)
    s_out = np.sqrt(np.maximum(r_out * r_out - r_c * r_c, 0.0))
    a2, c2 = r_out * r_out, r_c * r_c
    num_outer = c2 * (3.0 * a2 * a2 - 3.0 * a2 * c2 + c2 * c2) / (r_out**3 + s_out**3)
    f_small = (num_outer - r_in**3) / (width * cubic)
    f_thin = 1.0 - (s_out**3) / (width * cubic)
    f_partial = np.where(r_in <= 0.5 * r_out, f_small, f_thin)
    f_enclosed = np.where(r_ref >= r_out, 1.0, f_partial)
    return boost_ref / f_enclosed
