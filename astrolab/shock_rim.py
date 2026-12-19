"""Cooling-limited thickness and limb brightening of non-thermal rims at a shock.

Particles accelerated at a shock of speed `v_sh` radiate for an effective time
`t_eff = min(t_cool, t_age)` while they are advected and diffuse away from it. Scale
estimates of the transport lengths on the two sides of the shock are

    l_in  = max[(v_sh / r) t_eff, sqrt(D t_eff)]     (downstream: advection and diffusion),
    l_out = min[D / v_sh, sqrt(D t_eff)]             (upstream: diffusion against the inflow),

where `r` is the shock compression ratio and `D` the spatial diffusion coefficient at the
particle energy. The emitting layer has total thickness `l = l_in + l_out`.

Projected on the sky, a uniform optically thin shell is limb brightened. Two idealised
geometries are compared for a spherical shock of radius `R`:

    * interior shell  `[R - l, R]`: the whole layer is placed inside the shock;
    * straddling shell `[R - l_in, R + l_out]`: the layer straddles the shock as the
      transport lengths imply.

Both boosts are referred to the mean brightness over the projected shock disc `pi R^2`
(see `astrolab.spherical_projection.uniform_shell_limb_boost`), and inner radii are clamped
at `0` once a transport length exceeds `R` (solid-sphere limit).

Units and conventions: Gaussian cgs (`cm`, `s`, `cm^2 s^-1`, `cm s^-1`); all inputs broadcast.
The lengths are scale estimates, not solutions of the spatial transport equation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from astrolab.spherical_projection import uniform_shell_limb_boost

FloatArray = NDArray[np.float64]

__all__ = [
    "RimWidthResult",
    "cooling_limited_rim_width",
    "downstream_transport_length",
    "upstream_transport_length",
]


def _positive_array(name: str, value: ArrayLike) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must contain finite strictly positive values.")
    return arr


def _positive_or_infinite_array(name: str, value: ArrayLike) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 0 or np.any(np.isnan(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must contain strictly positive values.")
    return arr


def upstream_transport_length(
    d_cm2_s: ArrayLike,
    v_sh_cm_s: ArrayLike,
    t_eff_s: ArrayLike,
) -> FloatArray:
    """Upstream precursor length `l_out = min(D / v_sh, sqrt(D t_eff))` in `cm`.

    Args:
        d_cm2_s: Spatial diffusion coefficient `D > 0` in `cm^2 s^-1`.
        v_sh_cm_s: Shock speed `v_sh > 0` in `cm s^-1`.
        t_eff_s: Effective radiating time `t_eff > 0` in `s`.

    Returns:
        Upstream transport length in `cm`, broadcast over the inputs.
    """
    diff = _positive_array("d_cm2_s", d_cm2_s)
    v_sh = _positive_array("v_sh_cm_s", v_sh_cm_s)
    t_eff = _positive_array("t_eff_s", t_eff_s)
    return np.minimum(diff / v_sh, np.sqrt(diff * t_eff))


def downstream_transport_length(
    d_cm2_s: ArrayLike,
    v_sh_cm_s: ArrayLike,
    t_eff_s: ArrayLike,
    compression_ratio: float = 4.0,
) -> FloatArray:
    """Downstream transport length `l_in = max((v_sh / r) t_eff, sqrt(D t_eff))` in `cm`.

    Args:
        d_cm2_s: Spatial diffusion coefficient `D > 0` in `cm^2 s^-1`.
        v_sh_cm_s: Shock speed `v_sh > 0` in `cm s^-1`.
        t_eff_s: Effective radiating time `t_eff > 0` in `s`.
        compression_ratio: Shock compression ratio `r > 1` (downstream flow speed `v_sh / r`
            in the shock frame; default `4`).

    Returns:
        Downstream transport length in `cm`, broadcast over the inputs.
    """
    diff = _positive_array("d_cm2_s", d_cm2_s)
    v_sh = _positive_array("v_sh_cm_s", v_sh_cm_s)
    t_eff = _positive_array("t_eff_s", t_eff_s)
    ratio = float(compression_ratio)
    if not np.isfinite(ratio) or ratio <= 1.0:
        raise ValueError("compression_ratio must be finite and greater than 1.")
    return np.maximum((v_sh / ratio) * t_eff, np.sqrt(diff * t_eff))


@dataclass(frozen=True)
class RimWidthResult:
    """Cooling-limited rim widths and limb-brightening factors (arrays broadcast together).

    Attributes:
        t_eff_s: Effective radiating time `min(t_cool, t_age)` in `s`.
        l_in_cm: Downstream transport length in `cm`.
        l_out_cm: Upstream transport length in `cm`.
        l_total_cm: Total emitting-layer thickness `l_in + l_out` in `cm`.
        boost_interior: Limb boost of the interior shell `[R - l_total, R]`.
        boost_straddling: Limb boost of the straddling shell `[R - l_in, R + l_out]`,
            normalised by total shell luminosity over the fixed shock disc `pi R^2`
            (can fall below 1 when a large fraction of the shell lies at `b > R`).
        boost_straddling_aperture: Limb boost of the straddling shell normalised by the
            actual mean surface brightness inside the projected aperture `b <= R`
            (`boost_straddling / f_R`, strictly >= 1).
        boost_straddling_full_disk: Limb boost of the straddling shell normalised by the
            mean surface brightness over its full emitting disc `b <= R + l_out`
            (minimum ~1.468 at `r_in / r_out = (sqrt(3) - 1) / 2`; 1.5 for a solid sphere).
        angular_width_deg: Angle `arctan(l_total / distance)` subtended by the layer in
            degrees, or `None` when no distance was given.
    """

    t_eff_s: FloatArray
    l_in_cm: FloatArray
    l_out_cm: FloatArray
    l_total_cm: FloatArray
    boost_interior: FloatArray
    boost_straddling: FloatArray
    angular_width_deg: FloatArray | None
    boost_straddling_aperture: FloatArray
    boost_straddling_full_disk: FloatArray


def cooling_limited_rim_width(
    d_cm2_s: ArrayLike,
    v_sh_cm_s: ArrayLike,
    t_cool_s: ArrayLike,
    t_age_s: ArrayLike,
    r_shock_cm: float,
    *,
    compression_ratio: float = 4.0,
    distance_cm: float | None = None,
) -> RimWidthResult:
    """Emitting-layer thickness and limb boost of a cooling-limited rim at a spherical shock.

    Args:
        d_cm2_s: Spatial diffusion coefficient `D > 0` in `cm^2 s^-1` at the particle energy.
        v_sh_cm_s: Shock speed `v_sh > 0` in `cm s^-1`.
        t_cool_s: Radiative cooling time `t_cool > 0` in `s` (`inf` for no cooling).
        t_age_s: Source age `t_age > 0` in `s`; `t_eff = min(t_cool, t_age)` must be finite.
        r_shock_cm: Shock radius `R > 0` in `cm`.
        compression_ratio: Shock compression ratio `r > 1` (default `4`).
        distance_cm: Optional distance to the rim in `cm` for the angular width.

    Returns:
        `RimWidthResult` with the transport lengths, both limb boosts, and the angular width.
    """
    t_cool = _positive_or_infinite_array("t_cool_s", t_cool_s)
    t_age = _positive_or_infinite_array("t_age_s", t_age_s)
    radius = float(r_shock_cm)
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("r_shock_cm must be finite and strictly positive.")
    t_eff = np.minimum(t_cool, t_age)
    if not np.all(np.isfinite(t_eff)):
        raise ValueError("min(t_cool_s, t_age_s) must be finite.")

    l_in = downstream_transport_length(d_cm2_s, v_sh_cm_s, t_eff, compression_ratio)
    l_out = upstream_transport_length(d_cm2_s, v_sh_cm_s, t_eff)
    l_total = l_in + l_out

    inner_interior = np.maximum(radius - l_total, 0.0)
    boost_interior = uniform_shell_limb_boost(inner_interior, radius)
    inner_straddling = np.maximum(radius - l_in, 0.0)
    outer_straddling = radius + l_out
    boost_straddling = uniform_shell_limb_boost(
        inner_straddling,
        outer_straddling,
        r_reference_cm=radius,
        aperture_average=False,
    )
    boost_straddling_aperture = uniform_shell_limb_boost(
        inner_straddling,
        outer_straddling,
        r_reference_cm=radius,
        aperture_average=True,
    )
    boost_straddling_full_disk = uniform_shell_limb_boost(
        inner_straddling,
        outer_straddling,
        r_reference_cm=None,
    )

    angular_width = None
    if distance_cm is not None:
        distance = float(distance_cm)
        if not np.isfinite(distance) or distance <= 0.0:
            raise ValueError("distance_cm must be finite and strictly positive.")
        angular_width = np.degrees(np.arctan2(l_total, distance))

    return RimWidthResult(
        t_eff_s=np.broadcast_to(t_eff, l_total.shape).copy(),
        l_in_cm=l_in,
        l_out_cm=l_out,
        l_total_cm=l_total,
        boost_interior=boost_interior,
        boost_straddling=boost_straddling,
        angular_width_deg=angular_width,
        boost_straddling_aperture=boost_straddling_aperture,
        boost_straddling_full_disk=boost_straddling_full_disk,
    )
