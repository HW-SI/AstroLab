"""Relativistic isotropic two-photon decay kinematics and spectral integration.

Implements exact fixed-mass two-body decay M -> gamma + gamma (e.g., neutral pion
decay pi0 -> 2 gamma or eta -> 2 gamma) in natural units (hbar = c = 1, energies in GeV).

For an isotropically decaying parent particle of rest mass `m` and laboratory total
energy `E_parent >= m`, each decay photon is uniformly distributed on
`[E_min, E_max]` where `E_min * E_max = m^2 / 4` and `E_min + E_max = E_parent`.
Integrating over a laboratory parent differential spectrum `S_parent(E_parent)` yields
a photon spectrum strictly symmetric in `ln(E_gamma)` around `E_gamma = m / 2`:

    S_gamma(E_gamma) = 2 B_r * integral_{Y_gamma}^{E_max} S_parent(E) / sqrt(E^2 - m^2) dE

where `Y_gamma = E_gamma + m^2 / (4 E_gamma)` is the minimum parent energy capable of
producing a photon of energy `E_gamma`. Using the hyperbolic substitution
`E = m cosh(u)` removes the inverse-square-root integrable endpoint singularity at
`E = m` cleanly (`dE / sqrt(E^2 - m^2) = du`).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def _positive_scalar(name: str, value: float) -> float:
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return val


def _positive_array(name: str, value: ArrayLike) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must be finite and strictly positive.")
    return arr


def two_photon_energy_bounds(
    parent_energy_gev: ArrayLike,
    parent_mass_gev: float,
) -> tuple[FloatArray, FloatArray]:
    """Return `(e_min_gev, e_max_gev)` for isotropic `M -> gamma + gamma` decay.

    Uses `e_max = 0.5 * (E + sqrt((E - m)(E + m)))` and `e_min = m^2 / (4 e_max)`
    to avoid catastrophic cancellation for ultra-relativistic parents (`E >> m`).

    Args:
        parent_energy_gev: Parent total energy `E >= m` in GeV.
        parent_mass_gev: Parent rest mass `m > 0` in GeV.

    Returns:
        Tuple `(e_min_gev, e_max_gev)` of float64 arrays in GeV satisfying
        `e_min * e_max == m^2 / 4` and `e_min + e_max == E`.
    """
    m = _positive_scalar("parent_mass_gev", parent_mass_gev)
    e = _positive_array("parent_energy_gev", parent_energy_gev)
    if np.any(e < m):
        raise ValueError("parent_energy_gev must be >= parent_mass_gev.")
    p = np.sqrt(np.maximum((e - m) * (e + m), 0.0))
    e_max = 0.5 * (e + p)
    e_min = (0.25 * m * m) / e_max
    return e_min, e_max


def minimum_parent_energy_two_photon(
    photon_energy_gev: ArrayLike,
    parent_mass_gev: float,
) -> FloatArray:
    """Return minimum parent total energy `Y_gamma = E_gamma + m^2 / (4 E_gamma)` [GeV].

    Invariant under logarithmic reflection `E_gamma -> (m^2 / 4) / E_gamma` around
    `E_gamma = m / 2`, where `Y_gamma` attains its exact minimum `m`.

    Args:
        photon_energy_gev: Photon energy `E_gamma > 0` in GeV.
        parent_mass_gev: Parent rest mass `m > 0` in GeV.

    Returns:
        Minimum parent total energy `Y_gamma >= m` in GeV.
    """
    m = _positive_scalar("parent_mass_gev", parent_mass_gev)
    eg = _positive_array("photon_energy_gev", photon_energy_gev)
    return eg + (0.25 * m * m) / eg


def excess_minimum_parent_energy(
    photon_energy_gev: ArrayLike,
    parent_mass_gev: float,
) -> FloatArray:
    """Return `Y_gamma - m = (E_gamma - m/2)^2 / E_gamma` without peak cancellation.

    Directly computing `Y_gamma - m` loses digits when `E_gamma` is close to `m/2`;
    this factored identity stays exact and non-negative down to `E_gamma == m/2`.

    Args:
        photon_energy_gev: Photon energy `E_gamma > 0` in GeV.
        parent_mass_gev: Parent rest mass `m > 0` in GeV.

    Returns:
        Non-negative `Y_gamma - m` in GeV.
    """
    m = _positive_scalar("parent_mass_gev", parent_mass_gev)
    eg = _positive_array("photon_energy_gev", photon_energy_gev)
    diff = eg - 0.5 * m
    return (diff * diff) / eg


def isotropic_two_photon_kernel(
    photon_energy_gev: ArrayLike,
    parent_energy_gev: ArrayLike,
    parent_mass_gev: float,
    *,
    branching_ratio: float = 1.0,
) -> FloatArray:
    """Return single-parent two-photon decay kernel `dN_gamma / dE_gamma` [GeV^-1].

    For a parent of total energy `E > m` and mass `m`, the kernel is the top-hat
    `2 * B_r / sqrt(E^2 - m^2)` for `E_min <= E_gamma <= E_max` and `0` outside.
    Inputs `photon_energy_gev` and `parent_energy_gev` broadcast via NumPy rules.

    Args:
        photon_energy_gev: Photon energy `E_gamma > 0` in GeV.
        parent_energy_gev: Parent total energy `E > m` in GeV.
        parent_mass_gev: Parent rest mass `m > 0` in GeV.
        branching_ratio: Decay branching ratio `B_r` in `(0, 1]` (default `1.0`).

    Returns:
        Differential photon yield per parent decay in GeV^-1.
    """
    m = _positive_scalar("parent_mass_gev", parent_mass_gev)
    br = float(branching_ratio)
    if not np.isfinite(br) or br <= 0.0 or br > 1.0:
        raise ValueError("branching_ratio must be finite and in (0, 1].")
    eg = _positive_array("photon_energy_gev", photon_energy_gev)
    ep = _positive_array("parent_energy_gev", parent_energy_gev)
    if np.any(ep <= m):
        raise ValueError(
            "parent_energy_gev must strictly exceed parent_mass_gev for a finite top-hat kernel."
        )
    eg_b, ep_b = np.broadcast_arrays(eg, ep)
    e_min, e_max = two_photon_energy_bounds(ep_b, m)
    p = np.sqrt((ep_b - m) * (ep_b + m))
    inside = (eg_b >= e_min) & (eg_b <= e_max)
    out = np.zeros_like(eg_b, dtype=np.float64)
    out[inside] = (2.0 * br) / p[inside]
    return out


def isotropic_two_photon_spectrum(
    photon_energy_gev: ArrayLike,
    parent_spectrum_fn: Callable[[FloatArray], FloatArray],
    parent_mass_gev: float,
    parent_energy_max_gev: float,
    *,
    branching_ratio: float = 1.0,
    n_quad: int = 128,
) -> FloatArray:
    """Integrate isotropic `M -> gamma + gamma` decay via singularity-free `E = m cosh(u)`.

    Computes `S_gamma(E_gamma) = 2 * B_r * integral_{u_min}^{u_max} S_parent(m cosh u) du`,
    where `u_min = arccosh(Y_gamma / m)` and `u_max = arccosh(E_max / m)`. Because
    `dE / sqrt(E^2 - m^2) = du`, the integrand is smooth even at `E_gamma = m / 2`
    (`u_min = 0`).

    Args:
        photon_energy_gev: Photon energies `E_gamma > 0` in GeV.
        parent_spectrum_fn: Callable mapping parent total energy `E` [GeV] (float64 array)
            to differential parent spectrum `dN_parent / dE` (or `d sigma / dE`).
        parent_mass_gev: Parent rest mass `m > 0` in GeV.
        parent_energy_max_gev: Upper kinematic parent total energy `E_max >= m` in GeV.
        branching_ratio: Decay branching ratio `B_r` in `(0, 1]` (default `1.0`).
        n_quad: Gauss-Legendre nodes per photon energy (default `128`).

    Returns:
        Photon differential spectrum in the same normalization units as `parent_spectrum_fn`
        per GeV (matching the shape of `photon_energy_gev`).
    """
    m = _positive_scalar("parent_mass_gev", parent_mass_gev)
    e_max = _positive_scalar("parent_energy_max_gev", parent_energy_max_gev)
    if e_max < m:
        raise ValueError("parent_energy_max_gev must be >= parent_mass_gev.")
    br = float(branching_ratio)
    if not np.isfinite(br) or br <= 0.0 or br > 1.0:
        raise ValueError("branching_ratio must be finite and in (0, 1].")
    if int(n_quad) < 8:
        raise ValueError("n_quad must be at least 8.")

    eg_in = _positive_array("photon_energy_gev", photon_energy_gev)
    orig_shape = eg_in.shape
    eg = np.atleast_1d(eg_in).ravel()

    out = np.zeros_like(eg, dtype=np.float64)
    if e_max == m:
        return out.reshape(orig_shape)

    y_excess = excess_minimum_parent_energy(eg, m)
    y_max_excess = e_max - m
    active = y_excess < y_max_excess
    if not np.any(active):
        return out.reshape(orig_shape)

    # Exact arccosh(1 + x) = log1p(x + sqrt(x * (x + 2))) avoids cancellation near u = 0
    x_min = y_excess[active] / m
    x_max = y_max_excess / m
    u_min = np.log1p(x_min + np.sqrt(x_min * (x_min + 2.0)))
    u_max = float(np.log1p(x_max + np.sqrt(x_max * (x_max + 2.0))))

    nodes, weights = np.polynomial.legendre.leggauss(int(n_quad))
    half = 0.5 * (u_max - u_min)[:, None]
    mid = 0.5 * (u_max + u_min)[:, None]
    u_grid = mid + half * nodes[None, :]
    e_grid = m * np.cosh(u_grid)
    spec_vals = np.asarray(parent_spectrum_fn(e_grid), dtype=np.float64)
    if spec_vals.shape != e_grid.shape:
        raise ValueError(
            f"parent_spectrum_fn returned shape {spec_vals.shape}, expected {e_grid.shape}."
        )
    if not np.all(np.isfinite(spec_vals)):
        raise ValueError("parent_spectrum_fn returned non-finite values.")

    integrals = np.sum(spec_vals * weights[None, :], axis=1) * half[:, 0]
    out[active] = (2.0 * br) * integrals
    return out.reshape(orig_shape)
