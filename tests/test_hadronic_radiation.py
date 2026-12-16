"""Unit tests for astrolab.hadronic_radiation."""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest

from astrolab.cr_kinematics import (
    C_CGS,
    M_PROTON_GEV,
    beta_from_momentum,
    momentum_per_nucleon_from_kinetic,
)
from astrolab.hadronic_pp import (
    M_PI0_GEV,
    inclusive_neutral_pion_cross_section,
    pp_gamma_differential_cross_section,
    pp_inelastic_cross_section,
    pp_pion_max_energy,
    pp_pion_threshold,
)
from astrolab.hadronic_radiation import (
    gamma_emissivity_delta_approx,
    gamma_emissivity_from_density,
    gamma_emissivity_from_intensity,
    gamma_emissivity_from_momentum_intensity,
    min_proton_kinetic_energy_for_gamma,
    secondary_spectrum_moments,
)
from astrolab.two_body_decay import minimum_parent_energy_two_photon


def test_min_proton_kinetic_energy_inverts_kinematics_to_machine_precision() -> None:
    t_th = pp_pion_threshold()
    eg = np.array([1.0e-4, 0.01, 0.0674884, 0.2, 1.0, 100.0, 1.0e5])
    t_min = min_proton_kinetic_energy_for_gamma(eg)

    # Inside the threshold LAB photon window [0.04629, 0.09840] GeV, T_min == T_th
    assert t_min[2] == pytest.approx(t_th, rel=1e-15)

    # Outside the threshold window, E_pi^max(T_min) == Y_gamma(E_gamma)
    outside = np.array([0, 1, 3, 4, 5, 6])
    y_req = minimum_parent_energy_two_photon(eg[outside], M_PI0_GEV)
    epi_got = pp_pion_max_energy(t_min[outside])
    np.testing.assert_allclose(epi_got, y_req, rtol=1e-13)


def test_momentum_vs_kinetic_and_density_vs_intensity_consistency() -> None:
    ds_g4 = partial(pp_gamma_differential_cross_section, model="geant4")

    def j_p(p: np.ndarray) -> np.ndarray:
        return (p**-2.0) * np.exp(-p / 1.0e4)

    eg = np.array([0.02, 0.0674884, 0.5, 10.0, 1000.0])

    # 1. Momentum-intensity wrapper vs explicit kinetic intensity with dp/dT = 1/beta
    phi_mom = gamma_emissivity_from_momentum_intensity(
        eg, j_p, hydrogen_density_cm3=1.0, dsigma_fn=ds_g4, tp_max_gev=1.0e5, prefactor_override=1.0
    )

    def j_t(tp: np.ndarray) -> np.ndarray:
        p = momentum_per_nucleon_from_kinetic(tp)
        return j_p(p) / beta_from_momentum(p)

    phi_kin = gamma_emissivity_from_intensity(
        eg, j_t, hydrogen_density_cm3=1.0, dsigma_fn=ds_g4, tp_max_gev=1.0e5, prefactor_override=1.0
    )
    np.testing.assert_allclose(phi_mom, phi_kin, rtol=1e-14)

    # 2. Direct momentum-variable integration matches T-variable integration
    # int J_p(p) D(T(p), E_g) dp == int J_p(p(T)) (dp/dT) D(T, E_g) dT
    p_max = float(momentum_per_nucleon_from_kinetic(1.0e5))
    t_mins = min_proton_kinetic_energy_for_gamma(eg)
    p_mins = momentum_per_nucleon_from_kinetic(t_mins)
    gl_x, gl_w = np.polynomial.legendre.leggauss(64)
    p_breaks = [
        float(momentum_per_nucleon_from_kinetic(b))
        for b in (0.56, 1.0, 2.0, 4.0, 5.0, 20.0, 50.0, 100.0)
    ]
    phi_direct_p = np.zeros_like(eg)
    for i, (e_val, p0) in enumerate(zip(eg, p_mins)):
        edges = [p0, *[b for b in p_breaks if p0 < b < p_max], p_max]
        acc = 0.0
        for a, b in zip(edges[:-1], edges[1:]):
            la, lb = np.log(a), np.log(b)
            p_n = np.exp(0.5 * (la + lb) + 0.5 * (lb - la) * gl_x)
            dp_w = p_n * 0.5 * (lb - la) * gl_w
            t_n = p_n * p_n / (np.sqrt(p_n * p_n + M_PROTON_GEV**2) + M_PROTON_GEV)
            acc += float(np.dot(j_p(p_n) * ds_g4(t_n, np.full_like(t_n, e_val)), dp_w))
        phi_direct_p[i] = acc
    np.testing.assert_allclose(phi_mom, phi_direct_p, rtol=1e-10)

    # 3. Density interface matches intensity interface via J(T) = (beta c / 4 pi) N_p(T)
    def density_fn(tp: np.ndarray) -> np.ndarray:
        return tp**-2.2

    def eq_intensity(tp: np.ndarray) -> np.ndarray:
        beta = beta_from_momentum(momentum_per_nucleon_from_kinetic(tp))
        return (beta * C_CGS / (4.0 * np.pi)) * density_fn(tp)

    q_dens = gamma_emissivity_from_density(
        eg, density_fn, hydrogen_density_cm3=2.5, dsigma_fn=ds_g4, n_per_segment=32
    )
    q_int = gamma_emissivity_from_intensity(
        eg, eq_intensity, hydrogen_density_cm3=2.5, dsigma_fn=ds_g4, n_per_segment=32
    )
    np.testing.assert_allclose(q_dens, q_int, rtol=1e-14)


def test_secondary_spectrum_moments_and_convolved_log_symmetry() -> None:
    ds_g4 = partial(pp_gamma_differential_cross_section, model="geant4")
    sig_pi_g4 = partial(inclusive_neutral_pion_cross_section, model="geant4")

    mom = secondary_spectrum_moments(
        np.array([0.4, 10.0, 1000.0]), ds_g4, sig_pi_g4, pp_inelastic_cross_section, n_quad=96
    )
    assert mom.r_number[0] == pytest.approx(1.097138, rel=1e-4)
    assert mom.r_number[2] == pytest.approx(1.052454, rel=1e-4)
    assert mom.k_gamma[2] == pytest.approx(0.130603, rel=1e-4)

    # Convolved Phi_gamma(E_gamma) must itself be strictly log-symmetric around m_pi/2
    z = np.array([0.2, 0.8, 1.8])
    half_m = 0.5 * M_PI0_GEV
    phi_plus = gamma_emissivity_from_momentum_intensity(
        half_m * np.exp(z),
        lambda p: (p**-2.0) * np.exp(-p / 1.0e4),
        hydrogen_density_cm3=1.0,
        dsigma_fn=ds_g4,
        tp_max_gev=1.0e5,
        prefactor_override=1.0,
        n_per_segment=32,
    )
    phi_minus = gamma_emissivity_from_momentum_intensity(
        half_m * np.exp(-z),
        lambda p: (p**-2.0) * np.exp(-p / 1.0e4),
        hydrogen_density_cm3=1.0,
        dsigma_fn=ds_g4,
        tp_max_gev=1.0e5,
        prefactor_override=1.0,
        n_per_segment=32,
    )
    np.testing.assert_allclose(phi_plus, phi_minus, rtol=1e-11)


def test_delta_approx_singularity_free_convergence_and_edge_guards() -> None:
    ds_g4 = partial(pp_gamma_differential_cross_section, model="geant4")
    half_m = 0.5 * M_PI0_GEV

    def j_t_fig15(tp: np.ndarray) -> np.ndarray:
        p = momentum_per_nucleon_from_kinetic(tp)
        return (p**-2.0) * np.exp(-p / 1.0e4) / beta_from_momentum(p)

    eg_test = np.array([0.01, half_m, 1.0, 100.0, 1080.27, 5443.58])
    d64 = gamma_emissivity_delta_approx(
        eg_test,
        j_t_fig15,
        hydrogen_density_cm3=1.0,
        tp_max_gev=1.0e5,
        n_quad=64,
        prefactor_override=1.0,
    )
    d128 = gamma_emissivity_delta_approx(
        eg_test,
        j_t_fig15,
        hydrogen_density_cm3=1.0,
        tp_max_gev=1.0e5,
        n_quad=128,
        prefactor_override=1.0,
    )
    np.testing.assert_allclose(d64, d128, rtol=1e-11)

    phi_pk = float(
        gamma_emissivity_from_intensity(
            half_m,
            j_t_fig15,
            hydrogen_density_cm3=1.0,
            dsigma_fn=ds_g4,
            tp_max_gev=1.0e5,
            prefactor_override=1.0,
        )
    )
    assert d128[1] / phi_pk == pytest.approx(2.84805, rel=1e-4)

    # Validation guards: NaN/negative tp_min_gev, threshold divide-by-zero, inversion overflow
    with pytest.raises(ValueError):
        gamma_emissivity_from_intensity(
            1.0, j_t_fig15, hydrogen_density_cm3=1.0, dsigma_fn=ds_g4, tp_min_gev=np.nan
        )
    with pytest.raises(ValueError):
        gamma_emissivity_from_intensity(
            1.0, j_t_fig15, hydrogen_density_cm3=1.0, dsigma_fn=ds_g4, tp_min_gev=-1.0
        )
    with pytest.raises(ValueError):
        min_proton_kinetic_energy_for_gamma(1.0e200)
    with np.errstate(all="raise"):
        m_th = secondary_spectrum_moments(
            np.array([pp_pion_threshold()]),
            ds_g4,
            partial(inclusive_neutral_pion_cross_section, model="geant4"),
            pp_inelastic_cross_section,
        )
        assert float(m_th.r_number[0]) == 0.0 and float(m_th.k_gamma[0]) == 0.0
