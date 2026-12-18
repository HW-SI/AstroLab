"""Unit tests for astrolab.faraday_mass_loading."""

from __future__ import annotations

import numpy as np
import pytest

from astrolab.faraday_mass_loading import (
    K_RM_MG_PC,
    K_RM_RAD_M2_CGS,
    KPC_TO_CM,
    MJY_TO_CGS,
    accreted_mass_budget,
    approaching_receding_flux_ratio,
    compact_jet_photosphere_diameter,
    electron_acceleration_efficiency,
    faraday_mass_fraction,
    faraday_rotating_density_and_mass,
    max_subluminal_inclination,
    relativistic_rotativity_ratio,
    ssa_sphere_equipartition,
    ssa_sphere_peak_tau,
    turbulent_depolarization_b_parallel,
)
from astrolab.jet_synchrotron import equipartition_jet_base


def test_faraday_constant_and_analytical_mass_scaling() -> None:
    # Hughes et al. (2026) Eqs. (16)-(18): K_RM ~ 812 (paper rounds to 810),
    # n_e,rot = 3.80e3 cm^-3 and M_rot(cube) = 6.36e21 g at W=100, B=1 mG, l=1e14 cm.
    assert K_RM_MG_PC == pytest.approx(811.9012, rel=1e-4)
    res_cube = faraday_rotating_density_and_mass(100.0, 1.0e-3, 1.0e14, geometry="cube")
    res_sph = faraday_rotating_density_and_mass(100.0, 1.0e-3, 1.0e14, geometry="sphere")
    assert float(res_cube.n_e_rot_cm3) == pytest.approx(3800.6, rel=5e-4)
    assert float(res_cube.mass_g) == pytest.approx(6.357e21, rel=5e-4)
    assert float(res_sph.mass_g / res_cube.mass_g) == pytest.approx(np.pi / 6.0, rel=1e-13)
    # Round-trip Faraday depth identity
    w_back = K_RM_RAD_M2_CGS * float(res_cube.n_e_rot_cm3) * 1.0e-3 * 1.0e14
    assert w_back == pytest.approx(100.0, rel=1e-14)


def test_turbulent_depolarization_projection() -> None:
    b_bar, b_par = turbulent_depolarization_b_parallel(0.20, 0.04, np.deg2rad(45.0))
    assert float(b_bar) == pytest.approx(0.04, rel=1e-14)
    assert float(b_par) == pytest.approx(0.04, rel=1e-14)

    _, b_par_arr = turbulent_depolarization_b_parallel(
        np.array([0.2, 0.2]), np.array([0.01, 0.1]), np.deg2rad(np.array([30.0, 60.0]))
    )
    np.testing.assert_allclose(
        b_par_arr,
        np.array(
            [0.2 * 0.1 / np.tan(np.deg2rad(30.0)), 0.2 * np.sqrt(0.1) / np.tan(np.deg2rad(60.0))]
        ),
        rtol=1e-13,
    )


def test_ssa_sphere_equipartition_closure_and_jet_synchrotron_crosscheck() -> None:
    # Exact peak tau values for uniform_slab at p = 2, 2.5, 3 and sphere_exact down to p -> 1+
    taus = ssa_sphere_peak_tau(np.array([2.0, 2.5, 3.0]), tau_mode="uniform_slab")
    np.testing.assert_allclose(taus, np.array([0.35419926, 0.50363563, 0.63902963]), rtol=1e-6)
    tau_near1 = float(ssa_sphere_peak_tau(1.0001, tau_mode="sphere_exact"))
    assert 0.0 < tau_near1 < 0.01
    # Scalar vs. vector exact consistency down to p -> 1+ AND cancellation-free sphere_exact
    for mode in ("uniform_slab", "sphere_exact"):
        t_s = float(ssa_sphere_peak_tau(1.0001, tau_mode=mode))
        t_v = float(ssa_sphere_peak_tau(np.full(33, 1.0001), tau_mode=mode)[0])
        assert t_v == pytest.approx(t_s, rel=1e-13)
    eq_near1 = ssa_sphere_equipartition(
        196.4, 1.28e9, 5.5, 1.00001, 10.0, 1.0e4, tau_mode="sphere_exact"
    )
    assert np.isfinite(eq_near1.b_perp_g) and np.isfinite(eq_near1.radius_cm)
    assert float(eq_near1.b_perp_g) > 0.0 and float(eq_near1.radius_cm) > 0.0
    # Verify exact transcendental equation e^tau = 1 + ((p+4)/5) * tau
    p_vec = np.linspace(1.8, 3.4, 50)
    t_vec = ssa_sphere_peak_tau(p_vec, tau_mode="uniform_slab")
    np.testing.assert_allclose(np.exp(t_vec), 1.0 + 0.2 * (p_vec + 4.0) * t_vec, rtol=1e-13)

    # Exact cross-check against astrolab.jet_synchrotron.equipartition_jet_base in asymptotic mode
    eq_ssa = ssa_sphere_equipartition(
        flux_mjy=200.0,
        nu_peak_hz=1.28e9,
        distance_kpc=5.5,
        p=2.5,
        gamma_min=10.0,
        gamma_max=1.0e4,
        equipartition_ratio=1.0,
        tau_mode="asymptotic",
        pitch_angle_averaged=True,
        kinetic_energy=False,
    )
    eq_jet = equipartition_jet_base(
        200.0,
        5.5,
        p=2.5,
        nu_break_hz=1.28e9,
        gamma_min=10.0,
        gamma_max=1.0e4,
        kinetic_energy=False,
    )
    assert float(eq_ssa.b_perp_g) == pytest.approx(float(eq_jet.b_eq_g), rel=1e-12)
    assert float(eq_ssa.radius_cm) == pytest.approx(float(eq_jet.r_transverse_cm), rel=1e-12)

    # Check exact u_e / u_b closure and flux closure in uniform_slab and sphere_exact modes
    for mode in ("uniform_slab", "sphere_exact"):
        res = ssa_sphere_equipartition(
            flux_mjy=196.4,
            nu_peak_hz=1.28e9,
            distance_kpc=5.5,
            p=2.5,
            gamma_min=10.0,
            gamma_max=1.0e4,
            equipartition_ratio=2.5,
            tau_mode=mode,
        )
        assert float(res.u_e_erg_cm3 / res.u_b_erg_cm3) == pytest.approx(2.5, rel=1e-13)
        assert float(res.diameter_cm) == pytest.approx(2.0 * float(res.radius_cm), rel=1e-14)
        assert bool(res.asymptotic_domain_valid)
        assert 0.10 < float(res.b_perp_g) < 0.40
        assert 0.8e14 < float(res.radius_cm) < 2.0e14

    # Verify flux-distance scaling at fixed p=2: R ~ F^((p+6)/(2p+13)) * D^((2p+12)/(2p+13))
    r1 = ssa_sphere_equipartition(100.0, 1.28e9, 5.0, 2.5, 10.0, 1e4)
    r2 = ssa_sphere_equipartition(200.0, 1.28e9, 5.0, 2.5, 10.0, 1e4)
    assert float(r2.radius_cm / r1.radius_cm) == pytest.approx(
        2.0 ** ((2.5 + 6.0) / 18.0), rel=1e-12
    )
    assert KPC_TO_CM > 3.0e21 and MJY_TO_CGS == 1e-26


def test_rotativity_acceleration_accretion_and_beaming() -> None:
    # Hughes et al. (2026) Section 4.4 benchmarks (Jones & O'Dell 1977 Eq. 10)
    r_g3_a35 = float(relativistic_rotativity_ratio(3.0, -0.35))
    r_g3_a60 = float(relativistic_rotativity_ratio(3.0, -0.60))
    assert 5.0 < r_g3_a60 < r_g3_a35 < 10.0
    r_g10_a35 = float(relativistic_rotativity_ratio(10.0, -0.35))
    r_g10_a60 = float(relativistic_rotativity_ratio(10.0, -0.60))
    assert 27.0 < r_g10_a60 < r_g10_a35 < 46.0

    # Acceleration efficiency monotonic in kappa_M
    e1 = float(electron_acceleration_efficiency(33.0, 50.0, kappa_m=1.0))
    e03 = float(electron_acceleration_efficiency(33.0, 50.0, kappa_m=0.3))
    e01 = float(electron_acceleration_efficiency(33.0, 50.0, kappa_m=0.1))
    assert 0.0 < e01 < e03 < e1 < 1.0
    assert e1 == pytest.approx(33.0 / 83.0, rel=1e-14)

    # Compact jet diameter and accreted mass budget
    l_cj = float(
        compact_jet_photosphere_diameter(
            1.28e9, 5.5, np.deg2rad(5.0), z_ref_cm=1.35e14, nu_ref_hz=8.3e9, d_ref_kpc=4.0
        )
    )
    assert 0.7e14 < l_cj < 1.4e14
    m_acc = float(accreted_mass_budget(5.5, eta_rad=0.05, t_flare_s=12.0 * 3600.0))
    assert m_acc == pytest.approx(1.39e24, rel=1e-14)
    assert float(faraday_mass_fraction(1.39e21, m_acc)) == pytest.approx(1.0e-3, rel=1e-14)

    # Subluminal inclination bound and beaming ratio
    i_max = float(max_subluminal_inclination(3.18, 5.5))
    assert np.deg2rad(40.0) < i_max < np.deg2rad(80.0)
    rf = float(approaching_receding_flux_ratio(0.5, np.deg2rad(60.0), 1.0))
    assert rf == pytest.approx((1.25 / 0.75), rel=1e-14)


def test_validation_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        faraday_rotating_density_and_mass(-10.0, 1e-3, 1e14)
    with pytest.raises(ValueError):
        faraday_rotating_density_and_mass(10.0, 1e-3, 1e14, geometry="cylinder")
    with pytest.raises(ValueError):
        turbulent_depolarization_b_parallel(0.2, 1.5, 0.5)
    with pytest.raises(ValueError):
        ssa_sphere_equipartition(200.0, 1.28e9, 5.5, p=0.9, gamma_min=3.0, gamma_max=1e4)
    with pytest.raises(ValueError):
        ssa_sphere_equipartition(200.0, 1.28e9, 5.5, p=2.5, gamma_min=100.0, gamma_max=50.0)
    with pytest.raises(ValueError):
        relativistic_rotativity_ratio(1.0, -0.5)
    with pytest.raises(ValueError):
        relativistic_rotativity_ratio(3.0, 0.2)
    with pytest.raises(ValueError):
        approaching_receding_flux_ratio(1.0, 0.5, 1.0)
    with pytest.raises(ValueError):
        electron_acceleration_efficiency(30.0, 50.0, kappa_m=1.5)
    with pytest.raises(ValueError):
        accreted_mass_budget(5.5, m_acc_ref_g=float("nan"))
    with pytest.raises(ValueError):
        compact_jet_photosphere_diameter(1.28e9, 5.5, 0.1, z_ref_cm=1e14, nu_ref_hz=float("nan"))

    # Scalar vs. >32-element vector sphere_exact consistency across the small-tau switch
    p_grid = np.linspace(1.00001, 3.0, 33)
    for p_probe in (1.020, 1.025, 1.050, 1.250, 1.350, 2.500):
        arr = np.concatenate([[p_probe], p_grid])
        t_scalar = float(ssa_sphere_peak_tau(p_probe, tau_mode="sphere_exact"))
        t_vector = float(ssa_sphere_peak_tau(arr, tau_mode="sphere_exact")[0])
        assert abs(t_scalar - t_vector) < 1e-13
