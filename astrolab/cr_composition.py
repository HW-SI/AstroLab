"""Multi-species cosmic-ray spectra: common energy grid, all-particle sum and mass moments.

Conventions: every species intensity ``I_i(E)`` must be a differential intensity per unit
energy **per nucleus** (e.g. cm^-2 s^-1 sr^-1 GeV^-1) evaluated at the same kind of energy
(kinetic or total energy per nucleus) as the common grid.  Species computed on a momentum-
per-nucleon grid therefore occupy different energy ranges (``E = A T_n``) and must be
re-sampled onto one grid before summation.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def _finite(name: str, value: ArrayLike, *, positive: bool = False) -> FloatArray:
    """Return a finite float64 array that is non-negative (or strictly positive)."""
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite.")
    if positive and np.any(arr <= 0.0):
        raise ValueError(f"{name} must be strictly positive.")
    if not positive and np.any(arr < 0.0):
        raise ValueError(f"{name} must be non-negative.")
    return arr


def resample_spectrum_loglog(
    energy_grid: ArrayLike, energy: ArrayLike, intensity: ArrayLike, *, zero_below: bool = True
) -> FloatArray:
    """Re-sample a tabulated spectrum onto ``energy_grid`` by piecewise power-law interpolation.

    Between two tabulated nodes with positive intensity the interpolation is linear in
    ``(ln E, ln I)``; if either bracketing value is exactly zero (e.g. an underflowed
    exponential tail) it is linear in ``(ln E, I)``.  Grid points below ``energy[0]`` are
    set to zero when ``zero_below`` (the spectrum is physically truncated there, e.g. at an
    injection threshold); otherwise they raise.  Points above ``energy[-1]`` always raise,
    so a too-short table is never silently extended.
    """
    e_out = _finite("energy_grid", energy_grid, positive=True)
    e_in = _finite("energy", energy, positive=True)
    i_in = _finite("intensity", intensity)
    if e_in.ndim != 1 or e_in.shape != i_in.shape or np.any(np.diff(e_in) <= 0.0):
        raise ValueError("energy must be 1-D, strictly increasing, and match intensity.")
    if np.any(e_out > e_in[-1]):
        raise ValueError("energy_grid extends above the tabulated energy range.")
    below = e_out < e_in[0]
    if np.any(below) and not zero_below:
        raise ValueError("energy_grid extends below the tabulated energy range.")

    out = np.zeros_like(e_out)
    inside = ~below
    x_in = np.log(e_in)
    x = np.log(e_out[inside])
    j = np.clip(np.searchsorted(x_in, x, side="right") - 1, 0, e_in.size - 2)
    t = (x - x_in[j]) / (x_in[j + 1] - x_in[j])
    lo, hi = i_in[j], i_in[j + 1]
    positive = (lo > 0.0) & (hi > 0.0)
    linear = lo + t * (hi - lo)
    with np.errstate(divide="ignore", invalid="ignore"):
        power = np.exp(np.log(lo) + t * (np.log(hi) - np.log(lo)))
    out[inside] = np.where(positive, power, linear)
    return out


def combine_all_particle_spectrum(
    energy_grid: ArrayLike,
    species_spectra: Sequence[tuple[ArrayLike, ArrayLike]],
    *,
    zero_below: bool = True,
) -> tuple[FloatArray, FloatArray]:
    """Re-sample each ``(energy_i, intensity_i)`` onto ``energy_grid`` and sum them.

    Returns ``(per_species, total)`` with shapes ``(n_species, n_E)`` and ``(n_E,)``.
    See :func:`resample_spectrum_loglog` for the interpolation and range rules.
    """
    if len(species_spectra) == 0:
        raise ValueError("species_spectra must contain at least one species.")
    per_species = np.stack(
        [
            resample_spectrum_loglog(energy_grid, e, i, zero_below=zero_below)
            for e, i in species_spectra
        ]
    )
    return per_species, per_species.sum(axis=0)


def mean_log_mass(species_intensities: ArrayLike, mass_numbers: ArrayLike) -> FloatArray:
    """Flux-weighted mean logarithmic mass ``<ln A> = sum_i I_i ln A_i / sum_i I_i``.

    ``species_intensities`` has shape ``(n_species, ...)`` on a common energy grid.  Raises
    if any intensity is negative or the total flux vanishes anywhere (undefined moment).
    """
    flux = _finite("species_intensities", species_intensities)
    mass = _finite("mass_numbers", mass_numbers, positive=True)
    if mass.ndim != 1 or flux.shape[0] != mass.size:
        raise ValueError("species_intensities must have shape (len(mass_numbers), ...).")
    total = flux.sum(axis=0)
    if np.any(total <= 0.0):
        raise ValueError("Total flux must be strictly positive wherever <ln A> is evaluated.")
    ln_a = np.log(mass).reshape((-1,) + (1,) * (flux.ndim - 1))
    return (flux * ln_a).sum(axis=0) / total


def ln_a_from_xmax(
    xmax: ArrayLike, xmax_p: ArrayLike, xmax_fe: ArrayLike, a_fe: float = 56.0
) -> FloatArray:
    """Map a mean shower depth onto ``ln A`` by proton/iron interpolation (superposition).

    ``ln A = (Xmax - Xmax_p) / (Xmax_Fe - Xmax_p) * ln A_Fe``; all depths in the same units
    (conventionally g cm^-2) from the same hadronic model at the same energy.  Values
    outside the reference interval are returned unclipped (they can be negative).
    """
    x = np.asarray(xmax, dtype=np.float64)
    xp = np.asarray(xmax_p, dtype=np.float64)
    xfe = np.asarray(xmax_fe, dtype=np.float64)
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(xp)) and np.all(np.isfinite(xfe))):
        raise ValueError("Shower depths must be finite.")
    if np.any(xfe == xp):
        raise ValueError("Xmax_Fe must differ from Xmax_p (zero denominator).")
    a = float(a_fe)
    if not a > 1.0:
        raise ValueError("a_fe must exceed 1.")
    return (x - xp) / (xfe - xp) * np.log(a)
