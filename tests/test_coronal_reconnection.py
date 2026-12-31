"""Unit tests for astrolab.coronal_reconnection."""

from __future__ import annotations

import math

import numpy as np
import pytest

from astrolab.coronal_reconnection import (
    M_P_ERG,
    band_luminosity_ratio,
    broken_powerlaw_injection,
    critical_eddington_ratio,
    critical_eddington_ratio_karavola,
    eddington_luminosity,
    gravitational_radius_cm,
    karavola_optical_depth,
    log10_minimum_calorimetric_sigma,
    maximum_muon_neutrino_flux,
    powerlaw_photon_density,
    reconnection_magnetic_field,
    threshold_proton_energy_erg,
    xray_compactness,
)
from astrolab.leptonic_radiation import C_CGS, KEV_TO_ERG


def test_gravitational_radius_and_eddington() -> None:
    rg_1e7 = float(gravitational_radius_cm(1e7))
    assert rg_1e7 == pytest.approx(1.477e12, rel=5e-3)
    assert float(eddington_luminosity(1e7)) == pytest.approx(1.26e45, rel=1e-12)


def test_band_luminosity_ratio_exact_log_limit() -> None:
    ratio = band_luminosity_ratio((0.1, 100.0), (2.0, 10.0), photon_index=2.0)
    assert ratio == pytest.approx(math.log(1000.0) / math.log(5.0), rel=1e-12)
    # Continuity through photon_index = 2.0
    r_plus = band_luminosity_ratio((0.1, 100.0), (2.0, 10.0), photon_index=2.0 + 1e-7)
    r_minus = band_luminosity_ratio((0.1, 100.0), (2.0, 10.0), photon_index=2.0 - 1e-7)
    assert 0.5 * (r_plus + r_minus) == pytest.approx(ratio, rel=1e-6)


def test_reconnection_field_and_compactness_scaling() -> None:
    r = float(3.0 * gravitational_radius_cm(1e7))
    b1 = float(reconnection_magnetic_field(1e43, r))
    b2 = float(reconnection_magnetic_field(4e43, r))
    assert b2 == pytest.approx(2.0 * b1, rel=1e-12)
    # Expected ~1e4 G for L_X = 1e43, M = 1e7 Msun, R = 3 r_g
    assert 1e3 < b1 < 1e5
    l_x_comp = float(xray_compactness(1e43, r))
    assert l_x_comp > 0.0


def test_powerlaw_photon_density_normalization() -> None:
    l_x = 1e43
    r = 4.5e12
    e_grid = np.geomspace(0.1 * KEV_TO_ERG, 100.0 * KEV_TO_ERG, 4000)
    n_ph = powerlaw_photon_density(e_grid, l_x, r, photon_index=2.0, density_factor=1.0)
    u_num = float(np.trapezoid(e_grid * n_ph, e_grid))
    u_exact = l_x / (r**2 * C_CGS)
    assert u_num == pytest.approx(u_exact, rel=1e-4)
    # Zero outside band
    assert float(powerlaw_photon_density(0.05 * KEV_TO_ERG, l_x, r)) == 0.0
    assert float(powerlaw_photon_density(150.0 * KEV_TO_ERG, l_x, r)) == 0.0


@pytest.mark.parametrize("s_p", [2.0, 3.0, 3.3, 4.0])
def test_broken_powerlaw_injection_exact_luminosity(s_p: float) -> None:
    l_p = 2.0e42
    e_br = 1e4 * M_P_ERG
    e_max = 1e8 * M_P_ERG
    e_lo = np.geomspace(M_P_ERG, e_br, 2000)
    e_hi = np.geomspace(e_br, e_max, 2000)
    e_all = np.concatenate([e_lo, e_hi[1:]])
    q = broken_powerlaw_injection(e_all, l_p=l_p, e_break_erg=e_br, s_p=s_p, e_max_erg=e_max)
    l_num = float(np.trapezoid(e_all * q, e_all))
    assert l_num == pytest.approx(l_p, rel=2e-4)
    # Continuity at e_br
    q_left = float(broken_powerlaw_injection(e_br * (1.0 - 1e-7), l_p, e_br, s_p, e_max))
    q_right = float(broken_powerlaw_injection(e_br * (1.0 + 1e-7), l_p, e_br, s_p, e_max))
    assert q_left == pytest.approx(q_right, rel=1e-5)


def test_calorimetry_and_flux_limits() -> None:
    assert float(threshold_proton_energy_erg(0.1)) / 1.602176634 == pytest.approx(935.0, rel=0.02)
    lam_crit = critical_eddington_ratio(np.array([1e3, 1e4, 1e5, 1e6, 1e7]))
    np.testing.assert_allclose(lam_crit, [2.8, 0.28, 0.028, 2.8e-3, 2.8e-3], rtol=1e-12)
    # Unrounded Karavola Eq. 3.7 agrees with 2800/sigma_p to within ~20%
    lam_k = critical_eddington_ratio_karavola(np.array([1e4, 1e5]), r_tilde=3.0)
    assert lam_k[0] / lam_k[1] == pytest.approx(10.0, rel=1e-12)
    assert np.isinf(float(log10_minimum_calorimetric_sigma(1e-3)))
    assert float(log10_minimum_calorimetric_sigma(0.28)) == pytest.approx(4.0, rel=1e-12)

    # Karavola optical depth saturates above E_p,*
    r = float(3.0 * gravitational_radius_cm(1e7))
    tau_low = float(karavola_optical_depth(1e4 * M_P_ERG, 1e43, r))
    tau_mid = float(karavola_optical_depth(1e5 * M_P_ERG, 1e43, r))
    tau_hi1 = float(karavola_optical_depth(2e6 * M_P_ERG, 1e43, r))
    tau_hi2 = float(karavola_optical_depth(1e7 * M_P_ERG, 1e43, r))
    assert tau_mid == pytest.approx(10.0 * tau_low, rel=1e-12)
    assert tau_hi1 == pytest.approx(tau_hi2, rel=1e-12)

    # Flux formula check
    f_max = float(maximum_muon_neutrino_flux(1e43, 1e26, eta_ratio=0.2))
    assert f_max == pytest.approx(0.025 * 1e43 / (4.0 * math.pi * 1e52), rel=1e-12)
