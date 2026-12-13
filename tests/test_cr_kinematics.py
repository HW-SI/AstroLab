"""Unit tests for astrolab.cr_kinematics (relativistic nuclear kinematics and injection shapes)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from astrolab import cr_kinematics as ck

M = ck.M_PROTON_GEV


def test_energy_momentum_round_trips() -> None:
    """p -> T_n -> p and p -> E_tot -> p are identities over 12 decades."""
    p = np.logspace(-3, 9, 97)
    np.testing.assert_allclose(
        ck.momentum_per_nucleon_from_kinetic(ck.kinetic_energy_per_nucleon(p)), p, rtol=1e-12
    )
    e_tot = ck.total_energy_nucleus(p, 56.0)
    np.testing.assert_allclose(ck.momentum_per_nucleon_from_total_energy(e_tot, 56.0), p, rtol=1e-9)
    np.testing.assert_allclose(e_tot - 56.0 * M, 56.0 * ck.kinetic_energy_per_nucleon(p), rtol=1e-6)


def test_limits_and_reference_values() -> None:
    """Non-relativistic/ultra-relativistic limits, beta at p = m, rigidity and p0 at 100 MeV/n."""
    p_small = 1e-4
    np.testing.assert_allclose(ck.kinetic_energy_per_nucleon(p_small), p_small**2 / (2 * M), 1e-7)
    np.testing.assert_allclose(ck.kinetic_energy_per_nucleon(1e8), 1e8 - M, rtol=1e-12)
    np.testing.assert_allclose(ck.beta_from_momentum(M), 1.0 / np.sqrt(2.0), rtol=1e-14)
    np.testing.assert_allclose(ck.rigidity_gv(1.0, 56.0, 26.0), 56.0 / 26.0, rtol=1e-15)
    np.testing.assert_allclose(
        ck.momentum_per_nucleon_from_kinetic(0.1), 0.444583, rtol=2e-6
    )  # 100 MeV/nucleon threshold


def test_density_jacobian_preserves_counts() -> None:
    """int N_p dp equals int N_E dE for kinetic energy per nucleus E = A T_n."""
    a = 4.0
    p = np.logspace(np.log10(0.3), 5, 40001)
    n_p = p**-2.6 * np.exp(-p / 1e4)
    energy = a * ck.kinetic_energy_per_nucleon(p)
    n_e = ck.convert_density_dp_to_de(n_p, p, a)
    np.testing.assert_allclose(np.trapezoid(n_e, energy), np.trapezoid(n_p, p), rtol=1e-6)


def test_rigidity_cutoff_shape() -> None:
    """The cutoff factor is exactly e^-1 at A p = Z p_max and scales with charge."""
    p_max = 5e7
    for a, z in ((1.0, 1.0), (56.0, 26.0)):
        p_cut = z * p_max / a
        ratio = ck.rigidity_cutoff_power_law(p_cut, a, z, 2.24, p_max) / (a * p_cut) ** -2.24
        np.testing.assert_allclose(ratio, np.exp(-1.0), rtol=1e-12)
    far = ck.rigidity_cutoff_power_law(1e15, 1.0, 1.0, 2.0, p_max)
    assert far == 0.0  # clean underflow, no NaN


def test_power_law_mean_analytic_and_limits() -> None:
    """Exact alpha = 2 luminosity moment, alpha = 1 limit, continuity and quadrature."""
    expected = np.log(100.0) / (1e-37 - 1e-39)
    np.testing.assert_allclose(ck.power_law_mean(1e37, 1e39, 2.0), expected, rtol=1e-12)
    np.testing.assert_allclose(ck.power_law_mean(1e37, 1e39, 2.0), 4.6516871e37, rtol=1e-7)
    np.testing.assert_allclose(
        ck.power_law_mean(2.0, 50.0, 1.0), (50.0 - 2.0) / np.log(25.0), rtol=1e-12
    )
    for alpha in (1.0, 2.0):
        np.testing.assert_allclose(
            ck.power_law_mean(2.0, 50.0, alpha + 1e-9),
            ck.power_law_mean(2.0, 50.0, alpha),
            rtol=1e-7,
        )
    num = quad(lambda x: x**-1.7, 2.0, 50.0)[0]
    den = quad(lambda x: x**-2.7, 2.0, 50.0)[0]
    np.testing.assert_allclose(ck.power_law_mean(2.0, 50.0, 2.7), num / den, rtol=1e-10)


def test_boundary_checks() -> None:
    """Invalid physical inputs raise instead of propagating NaNs."""
    with pytest.raises(ValueError):
        ck.kinetic_energy_per_nucleon(-1.0)
    with pytest.raises(ValueError):
        ck.momentum_per_nucleon_from_total_energy(0.5, 1.0)
    with pytest.raises(ValueError):
        ck.rigidity_gv(1.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        ck.convert_density_dp_to_de([1.0, np.nan], [1.0, 2.0], 1.0)
    with pytest.raises(ValueError):
        ck.power_law_mean(10.0, 1.0, 2.0)
