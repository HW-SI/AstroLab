"""Unit tests for astrolab.two_body_decay."""

from __future__ import annotations

import numpy as np
import pytest

from astrolab.hadronic_pp import M_PI0_GEV
from astrolab.two_body_decay import (
    excess_minimum_parent_energy,
    isotropic_two_photon_kernel,
    isotropic_two_photon_spectrum,
    minimum_parent_energy_two_photon,
    two_photon_energy_bounds,
)


def test_two_photon_bounds_exact_identities() -> None:
    m = M_PI0_GEV
    e_parent = np.array([m, 0.2, 1.0, 100.0, 1.0e6])
    e_min, e_max = two_photon_energy_bounds(e_parent, m)

    # E_min * E_max == m^2 / 4 and E_min + E_max == E_parent
    np.testing.assert_allclose(e_min * e_max, 0.25 * m * m, rtol=1e-13)
    np.testing.assert_allclose(e_min + e_max, e_parent, rtol=1e-13)
    assert e_min[0] == pytest.approx(0.5 * m, rel=1e-14)
    assert e_max[0] == pytest.approx(0.5 * m, rel=1e-14)


def test_minimum_parent_energy_log_symmetry_and_cancellation_free_excess() -> None:
    m = M_PI0_GEV
    z = np.linspace(0.0, 10.0, 25)
    e_plus = 0.5 * m * np.exp(z)
    e_minus = 0.5 * m * np.exp(-z)

    y_plus = minimum_parent_energy_two_photon(e_plus, m)
    y_minus = minimum_parent_energy_two_photon(e_minus, m)
    np.testing.assert_allclose(y_plus, y_minus, rtol=1e-14)

    # Exact cancellation-free excess near peak
    eg_near = 0.5 * m * (1.0 + 1.0e-7)
    exc = float(excess_minimum_parent_energy(eg_near, m))
    expected = (eg_near - 0.5 * m) ** 2 / eg_near
    assert exc == pytest.approx(expected, rel=1e-14)
    assert float(excess_minimum_parent_energy(0.5 * m, m)) == 0.0


def test_isotropic_two_photon_kernel_tophat_conservation() -> None:
    m = M_PI0_GEV
    ep = 5.0
    e_min, e_max = two_photon_energy_bounds(ep, m)
    eg = np.linspace(e_min, e_max, 4001)
    k = isotropic_two_photon_kernel(eg, ep, m, branching_ratio=0.988)

    n_phot = np.trapezoid(k, eg)
    e_phot = np.trapezoid(eg * k, eg)
    assert n_phot == pytest.approx(2.0 * 0.988, rel=1e-6)
    assert e_phot == pytest.approx(0.988 * ep, rel=1e-6)
    assert float(isotropic_two_photon_kernel(0.5 * e_min, ep, m)) == 0.0
    assert float(isotropic_two_photon_kernel(1.5 * e_max, ep, m)) == 0.0


def test_isotropic_two_photon_spectrum_exact_conservation_and_symmetry() -> None:
    """Smooth exponential parent spectrum satisfies exact photon-number and energy conservation."""
    m = M_PI0_GEV
    e_max = 10.0
    t_scale = 0.45

    def parent_spec(e_pi: np.ndarray) -> np.ndarray:
        return np.exp(-(e_pi - m) / t_scale)

    # Exact analytical parent number & energy integrals on [m, e_max]
    delta = e_max - m
    n_parent = t_scale * (1.0 - np.exp(-delta / t_scale))
    e_parent = m * n_parent + t_scale * (t_scale - (delta + t_scale) * np.exp(-delta / t_scale))

    # Check exact log-symmetry around m/2
    z = np.linspace(0.05, 3.0, 20)
    s_plus = isotropic_two_photon_spectrum(0.5 * m * np.exp(z), parent_spec, m, e_max, n_quad=96)
    s_minus = isotropic_two_photon_spectrum(0.5 * m * np.exp(-z), parent_spec, m, e_max, n_quad=96)
    np.testing.assert_allclose(s_plus, s_minus, rtol=1e-12)

    # Integrate photon spectrum in ln(E_gamma) split at m/2 to verify conservation
    lo, hi = two_photon_energy_bounds(e_max, m)
    gl_x, gl_w = np.polynomial.legendre.leggauss(128)
    n_tot = 0.0
    e_tot = 0.0
    for a, b in ((np.log(lo), np.log(0.5 * m)), (np.log(0.5 * m), np.log(hi))):
        half, mid = 0.5 * (b - a), 0.5 * (b + a)
        eg = np.exp(mid + half * gl_x)
        de = eg * half * gl_w
        sg = isotropic_two_photon_spectrum(eg, parent_spec, m, e_max, n_quad=96)
        n_tot += float(np.dot(sg, de))
        e_tot += float(np.dot(eg * sg, de))

    assert n_tot == pytest.approx(2.0 * n_parent, rel=1e-8)
    assert e_tot == pytest.approx(e_parent, rel=1e-8)


def test_two_body_decay_validation_guards() -> None:
    with pytest.raises(ValueError):
        two_photon_energy_bounds(0.1, M_PI0_GEV)
    with pytest.raises(ValueError):
        isotropic_two_photon_kernel(0.1, M_PI0_GEV, M_PI0_GEV)
    with pytest.raises(ValueError):
        isotropic_two_photon_spectrum(
            0.1, lambda e: np.ones_like(e), M_PI0_GEV, 1.0, branching_ratio=1.5
        )
