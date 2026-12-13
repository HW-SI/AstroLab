"""Unit tests for astrolab.cr_composition (spectral resampling, sums and mass moments)."""

from __future__ import annotations

import numpy as np
import pytest

from astrolab import cr_composition as cc


def test_resample_is_exact_for_power_laws_and_truncates_below() -> None:
    """Log-log interpolation reproduces power laws; below-range is zero; above-range raises."""
    e_tab = np.logspace(1, 6, 26)
    grid = np.logspace(0, 6, 301)
    out = cc.resample_spectrum_loglog(grid, e_tab, 3.0 * e_tab**-2.7)
    inside = grid >= e_tab[0]
    np.testing.assert_allclose(out[inside], 3.0 * grid[inside] ** -2.7, rtol=1e-12)
    assert np.all(out[~inside] == 0.0)
    with pytest.raises(ValueError):
        cc.resample_spectrum_loglog(np.array([1e7]), e_tab, e_tab**-2.7)
    with pytest.raises(ValueError):
        cc.resample_spectrum_loglog(grid, e_tab, e_tab**-2.7, zero_below=False)


def test_resample_handles_underflowed_tails() -> None:
    """Zero tabulated values use linear interpolation instead of producing NaN."""
    e_tab = np.array([1.0, 10.0, 100.0])
    out = cc.resample_spectrum_loglog(np.array([1.0, np.sqrt(1000.0), 100.0]), e_tab, [1.0, 1.0, 0])
    np.testing.assert_allclose(out, [1.0, 0.5, 0.0], atol=1e-15)


def test_combine_all_particle_spectrum_sums_species() -> None:
    """The all-particle total equals the sum of re-sampled species on the common grid."""
    grid = np.logspace(0, 4, 50)
    spectra = [(np.logspace(-1, 5, 61), np.logspace(-1, 5, 61) ** -2.0), (grid, 2.0 * grid**-3)]
    per, total = cc.combine_all_particle_spectrum(grid, spectra)
    assert per.shape == (2, grid.size)
    np.testing.assert_allclose(total, grid**-2.0 + 2.0 * grid**-3, rtol=1e-12)


def test_mean_log_mass_limits() -> None:
    """Pure species, equal fluxes, scale invariance, and bounds of <ln A>."""
    masses = np.array([1.0, 4.0, 56.0])
    pure_p = np.array([[1.0, 2.0], [0.0, 0.0], [0.0, 0.0]])
    np.testing.assert_allclose(cc.mean_log_mass(pure_p, masses), 0.0, atol=1e-15)
    pure_fe = pure_p[::-1]
    np.testing.assert_allclose(cc.mean_log_mass(pure_fe, masses), np.log(56.0), rtol=1e-15)
    equal = np.ones((3, 4))
    np.testing.assert_allclose(cc.mean_log_mass(equal, masses), np.log(masses).mean(), rtol=1e-14)
    rng = np.random.default_rng(1)
    flux = rng.random((3, 20))
    np.testing.assert_allclose(
        cc.mean_log_mass(7.0 * flux, masses), cc.mean_log_mass(flux, masses), rtol=1e-14
    )
    ln_a = cc.mean_log_mass(flux, masses)
    assert np.all((ln_a >= 0.0) & (ln_a <= np.log(56.0)))


def test_mean_log_mass_rejects_invalid_flux() -> None:
    """Negative or vanishing total flux raises (undefined moment)."""
    masses = np.array([1.0, 56.0])
    with pytest.raises(ValueError):
        cc.mean_log_mass(np.array([[1.0], [-0.5]]), masses)
    with pytest.raises(ValueError):
        cc.mean_log_mass(np.zeros((2, 3)), masses)


def test_ln_a_from_xmax_endpoints() -> None:
    """Eq. (18) maps the proton and iron reference depths onto 0 and ln 56."""
    np.testing.assert_allclose(cc.ln_a_from_xmax(750.0, 750.0, 650.0), 0.0, atol=1e-15)
    np.testing.assert_allclose(cc.ln_a_from_xmax(650.0, 750.0, 650.0), np.log(56.0), rtol=1e-15)
    assert cc.ln_a_from_xmax(760.0, 750.0, 650.0) < 0.0  # unclipped outside the interval
    with pytest.raises(ValueError):
        cc.ln_a_from_xmax(700.0, 700.0, 700.0)
