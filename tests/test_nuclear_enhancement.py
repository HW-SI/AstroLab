"""Unit tests for astrolab.nuclear_enhancement (Kafexhiu et al. 2014 Sec. IV)."""

from __future__ import annotations

import numpy as np
import pytest

from astrolab.hadronic_pp import pp_inelastic_cross_section
from astrolab.nuclear_enhancement import (
    high_energy_nuclear_growth,
    nuclear_enhancement_coefficients,
    nuclear_enhancement_direct_sum,
    nuclear_enhancement_factor,
    sihver_reaction_cross_section,
    wounded_nucleon_factor,
)

# Gaisser (2002) cosmic-ray & Meyer (1985) local ISM abundances from draft.tex L657
_CR_A = np.array([1.0, 4.0, 14.0, 25.0, 56.0])
_CR_Y = np.array([1.0, 5.51e-2, 3.25e-3, 1.61e-3, 3.68e-4])
_ISM_A = np.array([1.0, 4.0, 12.0, 14.0, 16.0, 20.0, 24.0, 28.0, 32.0, 56.0])
_ISM_Y = np.array(
    [1.0, 9.59e-2, 4.65e-4, 8.3e-5, 8.3e-4, 1.2e-4, 3.87e-5, 3.69e-5, 1.59e-5, 3.25e-5]
)


def test_pure_hydrogen_limit_is_exact_unity() -> None:
    coeffs = nuclear_enhancement_coefficients([1.0], [1.0], [1.0], [1.0])
    assert coeffs.eps_c == pytest.approx(1.0, rel=1e-15)
    assert coeffs.eps_1 == 0.0
    assert coeffs.eps_2 == 0.0
    tps = np.array([1.0, 10.0, 1.0e4, 1.0e6])
    eps = nuclear_enhancement_factor(tps, coeffs, pp_inelastic_cross_section)
    np.testing.assert_allclose(eps, 1.0, rtol=1e-15)


def test_kafexhiu_ism_coefficients_and_direct_sum_closure() -> None:
    coeffs = nuclear_enhancement_coefficients(_CR_A, _CR_Y, _ISM_A, _ISM_Y)
    assert coeffs.eps_c == pytest.approx(1.3685354, rel=1e-10)
    assert coeffs.eps_1 == pytest.approx(0.29038717987037593, rel=1e-10)
    assert coeffs.eps_2 == pytest.approx(0.10493245410555103, rel=1e-10)

    tps = np.array([1.0, 2.0, 10.0, 100.0, 1.0e3, 1.0e4, 1.0e5, 1.0e6])
    eps_split = nuclear_enhancement_factor(tps, coeffs, pp_inelastic_cross_section)
    eps_sum = nuclear_enhancement_direct_sum(
        tps, _CR_A, _CR_Y, _ISM_A, _ISM_Y, pp_inelastic_cross_section
    )

    np.testing.assert_allclose(eps_split, eps_sum, rtol=1e-13)
    assert eps_split[2] == pytest.approx(1.7899584777620627, rel=1e-10)
    assert eps_split[-1] == pytest.approx(1.692959318, rel=1e-7)

    # High-energy growth G(1e3) == 1 and G(1e6) ~ 1.4942
    g_vals = high_energy_nuclear_growth(np.array([10.0, 1.0e3, 1.0e6]), pp_inelastic_cross_section)
    assert g_vals[0] == 1.0
    assert g_vals[1] == pytest.approx(1.0, rel=1e-15)
    assert g_vals[2] == pytest.approx(1.494197175, rel=1e-7)


def test_wounded_nucleon_and_sihver_sanity() -> None:
    sig_phe = float(sihver_reaction_cross_section(1.0, 4.0))
    sig_he_he = float(sihver_reaction_cross_section(4.0, 4.0))
    assert sig_phe > 80.0 and sig_he_he > sig_phe
    w = float(wounded_nucleon_factor(4.0, 4.0, sig_phe, sig_phe, sig_he_he))
    assert 2.0 < w < 8.0


def test_low_energy_policy_guards() -> None:
    coeffs = nuclear_enhancement_coefficients(_CR_A, _CR_Y, _ISM_A, _ISM_Y)
    # Default policy raises below 1 GeV/nucleon so callers never silently integrate divergence
    with pytest.raises(ValueError):
        nuclear_enhancement_factor(0.5, coeffs, pp_inelastic_cross_section)
    # Explicit raw policy evaluates Eq. (24) directly for divergence diagnostics
    raw_val = float(
        nuclear_enhancement_factor(0.5, coeffs, pp_inelastic_cross_section, low_energy_policy="raw")
    )
    assert raw_val > 2.5
    clamped = float(
        nuclear_enhancement_factor(
            0.5,
            coeffs,
            pp_inelastic_cross_section,
            min_valid_energy_gev=1.0,
            low_energy_policy="clamp",
        )
    )
    at_one = float(nuclear_enhancement_factor(1.0, coeffs, pp_inelastic_cross_section))
    assert clamped == pytest.approx(at_one, rel=1e-15)
