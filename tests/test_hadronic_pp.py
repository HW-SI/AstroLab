"""Unit tests for astrolab.hadronic_pp (Kafexhiu et al. 2014)."""

from __future__ import annotations

import numpy as np
import pytest

from astrolab.hadronic_pp import (
    M_PI0_GEV,
    PP_MODEL_NAMES,
    inclusive_neutral_pion_cross_section,
    neutral_pion_multiplicity,
    pp_delta_approx_differential_cross_section,
    pp_exclusive_two_pion_fit,
    pp_gamma_differential_cross_section,
    pp_gamma_energy_bounds,
    pp_gamma_peak,
    pp_gamma_shape,
    pp_inelastic_cross_section,
    pp_pion_max_cm_momentum,
    pp_pion_max_energy,
    pp_pion_threshold,
    pp_single_pi0_cross_section,
    pp_two_pi0_cross_section,
)


def test_threshold_and_kinematic_endpoints() -> None:
    t_th = pp_pion_threshold()
    assert t_th == pytest.approx(0.2796622638130566, rel=1e-14)
    assert float(pp_pion_max_cm_momentum(t_th)) == 0.0
    assert float(pp_inelastic_cross_section(t_th)) == 0.0
    assert float(pp_single_pi0_cross_section(t_th)) == 0.0
    assert float(pp_gamma_differential_cross_section(np.nextafter(t_th, 0.0), 0.0675)) == 0.0

    # Above threshold: E_min * E_max == m_pi^2 / 4, E_min + E_max == E_pi^max
    tps = np.array([t_th, np.nextafter(t_th, np.inf), 0.3, 1.0, 100.0, 1.0e6])
    epi_max = pp_pion_max_energy(tps)
    e_min, e_max = pp_gamma_energy_bounds(tps)
    np.testing.assert_allclose(e_min * e_max, 0.25 * M_PI0_GEV**2, rtol=1e-13)
    np.testing.assert_allclose(e_min + e_max, epi_max, rtol=1e-13)
    assert epi_max[0] == pytest.approx(0.14468546, rel=1e-6)
    assert e_min[0] == pytest.approx(0.04628920, rel=1e-6)
    assert e_max[0] == pytest.approx(0.09839627, rel=1e-6)


def test_inelastic_and_inclusive_pi0_cross_section_anchors() -> None:
    # Verified numerical anchors from Kafexhiu et al. (2014) Eqs. (1)-(7)
    assert float(pp_inelastic_cross_section(1.0)) == pytest.approx(22.51903667, rel=1e-7)
    assert float(pp_inelastic_cross_section(10.0)) == pytest.approx(29.46998690, rel=1e-7)
    assert float(pp_inelastic_cross_section(1.0e6)) == pytest.approx(57.19964099, rel=1e-7)

    assert float(pp_single_pi0_cross_section(0.3)) == pytest.approx(0.003131646148, rel=1e-7)
    assert float(pp_two_pi0_cross_section(0.55)) == 0.0
    assert float(pp_two_pi0_cross_section(1.0)) == pytest.approx(0.1348652955, rel=1e-7)
    assert float(inclusive_neutral_pion_cross_section(1.25)) == pytest.approx(5.228541327, rel=1e-7)
    assert float(inclusive_neutral_pion_cross_section(2.0)) == pytest.approx(9.641261205, rel=1e-7)
    assert float(inclusive_neutral_pion_cross_section(5.0)) == pytest.approx(17.40819508, rel=1e-7)

    # Exclusive Fig. 3 caption weighted sum matches Eq. (5) within a few percent near 1.5-2 GeV
    w_sum = 2.0 * float(pp_exclusive_two_pion_fit(2.0, "pp2pi0")) + float(
        pp_exclusive_two_pion_fit(2.0, "x_pip_pi0")
    )
    assert w_sum == pytest.approx(5.59119469, rel=1e-6)


def test_four_model_multiplicities_and_differential_cross_sections() -> None:
    # Independent 1 TeV regression benchmarks across all 4 models
    expected_mult = {
        "geant4": 4.93020365,
        "pythia8": 4.58331422,
        "sibyll": 4.46799838,
        "qgsjet": 6.12836783,
    }
    expected_ds_100 = {
        "geant4": 0.14669440,
        "pythia8": 0.19307727,
        "sibyll": 0.22753588,
        "qgsjet": 0.23945290,
    }
    for m in PP_MODEL_NAMES:
        assert float(neutral_pion_multiplicity(1000.0, model=m)) == pytest.approx(
            expected_mult[m], rel=1e-6
        )
        assert float(pp_gamma_differential_cross_section(1000.0, 100.0, model=m)) == pytest.approx(
            expected_ds_100[m], rel=1e-6
        )


def test_log_symmetry_support_and_prd_vs_arxiv_1gev_boundary() -> None:
    half_m = 0.5 * M_PI0_GEV
    z = np.linspace(0.0, 6.0, 30)
    for m in PP_MODEL_NAMES:
        d_plus = pp_gamma_differential_cross_section(1000.0, half_m * np.exp(z), model=m)
        d_minus = pp_gamma_differential_cross_section(1000.0, half_m * np.exp(-z), model=m)
        a_max = float(pp_gamma_peak(1000.0, model=m))
        assert np.max(np.abs(d_plus - d_minus)) / a_max < 1e-13
        assert float(pp_gamma_shape(1000.0, half_m, model=m)) == pytest.approx(1.0, rel=1e-15)

        e_min, e_max = pp_gamma_energy_bounds(1000.0)
        assert float(pp_gamma_shape(1000.0, e_min, model=m)) == 0.0
        assert float(pp_gamma_shape(1000.0, e_max, model=m)) == 0.0
        assert float(pp_gamma_shape(1000.0, np.nextafter(e_max, np.inf), model=m)) == 0.0

    # PRD vs arXiv Table V at T_p = 1.0 GeV, E_gamma = 0.2 GeV
    d_prd = float(
        pp_gamma_differential_cross_section(1.0, 0.2, model="geant4", boundary_convention="prd")
    )
    d_arxiv = float(
        pp_gamma_differential_cross_section(1.0, 0.2, model="geant4", boundary_convention="arxiv")
    )
    assert d_prd == pytest.approx(21.48816646, rel=1e-6)
    assert d_arxiv == pytest.approx(27.36538072, rel=1e-6)


def test_geant4_extrapolation_guard_and_delta_approx_exact_moments() -> None:
    with pytest.raises(ValueError):
        inclusive_neutral_pion_cross_section(2.0e5, model="geant4", allow_extrapolation=False)
    val_ext = float(
        inclusive_neutral_pion_cross_section(1.0e6, model="geant4", allow_extrapolation=True)
    )
    assert val_ext == pytest.approx(1408.88863, rel=1e-6)

    # Delta approximation exact number & energy integrals at T_p = 100 GeV
    tp = 100.0
    k_pi = 0.17
    sig_in = float(pp_inelastic_cross_section(tp))
    epi = k_pi * tp
    p_pi = np.sqrt(epi * epi - M_PI0_GEV**2)
    lo, hi = 0.5 * (epi - p_pi), 0.5 * (epi + p_pi)
    eg = np.linspace(lo * (1.0 + 1e-9), hi * (1.0 - 1e-9), 5000)
    ds = pp_delta_approx_differential_cross_section(tp, eg, k_pi=k_pi)
    assert np.trapezoid(ds, eg) == pytest.approx(2.0 * sig_in, rel=1e-5)
    assert np.trapezoid(eg * ds, eg) == pytest.approx(epi * sig_in, rel=1e-5)


def test_native_branch_consistency_and_shape_extrapolation_guard() -> None:
    half_m = 0.5 * M_PI0_GEV
    # Geant4 native branch must vanish identically below 1 GeV for both peak and shape
    assert float(pp_gamma_peak(0.5, model="geant4", native_branch=True)) == 0.0
    assert float(pp_gamma_shape(0.5, half_m, model="geant4", native_branch=True)) == 0.0
    assert (
        float(pp_gamma_shape(np.nextafter(1.0, 0.0), half_m, model="geant4", native_branch=True))
        == 0.0
    )
    assert float(pp_gamma_shape(1.0, half_m, model="geant4", native_branch=True)) == pytest.approx(
        1.0
    )

    # High-energy native branches turn on at >= T_tran (single-generator panel convention)
    assert (
        float(pp_gamma_shape(np.nextafter(50.0, 0.0), half_m, model="pythia8", native_branch=True))
        == 0.0
    )
    assert float(
        pp_gamma_shape(50.0, half_m, model="pythia8", native_branch=True)
    ) == pytest.approx(1.0)
    assert (
        float(pp_gamma_shape(np.nextafter(100.0, 0.0), half_m, model="sibyll", native_branch=True))
        == 0.0
    )
    assert float(
        pp_gamma_shape(100.0, half_m, model="sibyll", native_branch=True)
    ) == pytest.approx(1.0)

    from astrolab.hadronic_pp import pp_gamma_shape_params

    with pytest.raises(ValueError):
        pp_gamma_shape_params(2.0e5, model="geant4", allow_extrapolation=False)
