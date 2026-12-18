"""Unit tests for astrolab.irradiated_companion."""

from __future__ import annotations

import numpy as np
import pytest

from astrolab.intrabinary_shock import ibs_surface_mesh
from astrolab.irradiated_companion import (
    binary_mass_function_msun,
    companion_dipole_channeling_field_g,
    companion_evaporation_budget,
    direct_heating_temperature_map,
    eggleton_roche_radius,
    ibs_heating_temperature_map,
    measure_optical_max_phase_shift,
    roche_l1_distance_from_companion,
    roche_lobe_surface_mesh,
    synthesize_companion_light_curves,
)


def test_mass_function_eggleton_and_roche_mesh() -> None:
    # PSR J2215+5135 timing: P_b = 4.14 hr, x = 0.468141433 lt-s
    f_m = binary_mass_function_msun(0.468141433, 4.14 * 3600.0)
    assert 0.0030 < f_m < 0.0045

    # Equal-mass binary q = 1 => L1 at exact midpoint 0.5, Eggleton R_L ~ 0.379
    assert roche_l1_distance_from_companion(1.0) == pytest.approx(0.5, rel=1e-12)
    assert float(eggleton_roche_radius(1.0)) == pytest.approx(0.3789, rel=2e-3)

    # Roche-lobe mesh for q = 7.0, f1 = 0.99 matches Eggleton volume-equivalent radius within ~2%
    mesh = roche_lobe_surface_mesh(7.0, 0.99, n_theta=20, n_phi=32)
    rl_egg = float(eggleton_roche_radius(1.0 / 7.0))
    assert mesh.r_equiv_over_a == pytest.approx(rl_egg, rel=0.03)
    assert mesh.r_nose_from_comp > mesh.r_equiv_over_a
    # Normals are unit vectors pointing outward
    np.testing.assert_allclose(np.linalg.norm(mesh.normals, axis=-1), 1.0, atol=1e-12)


def test_direct_vs_ibs_heating_phase_shift_and_luminosity_penalty() -> None:
    q = 7.0
    a_cm = 1.1e11
    comp = roche_lobe_surface_mesh(q, 0.88, n_theta=20, n_phi=36)
    phases = np.linspace(0.0, 1.0, 72, endpoint=False)

    # Direct heating is strictly symmetric around phi_B = 0.5 => Delta phi == 0
    h_dir = direct_heating_temperature_map(comp, 6400.0, 1.0e35, a_cm)
    lc_dir = synthesize_companion_light_curves(
        comp, h_dir.t_eff_k, phases, np.deg2rad(85.0), a_cm, 3.0, a_v_mag=0.75
    )
    shift_dir = measure_optical_max_phase_shift(phases, lc_dir["V"])
    assert abs(shift_dir) < 1e-3
    # Day side (phase 0.5) brighter than night side (phase 0.0), and blue amplitude > red amplitude
    amp_b = float(np.max(lc_dir["B"]) - np.min(lc_dir["B"]))
    amp_r = float(np.max(lc_dir["R"]) - np.min(lc_dir["R"]))
    assert amp_b > amp_r > 0.5

    # Swept-back IBS heating (beta=0.5, v_rel=0.28):
    # 1) produces a negative optical phase shift (max slightly before phi_B = 0.5)
    # 2) prompt deflection intercepts less power per unit L_H than direct heating!
    ibs = ibs_surface_mesh(0.5, 0.28, n_theta=28, n_phi=36, r_companion_over_a=comp.r_equiv_over_a)
    h_ibs = ibs_heating_temperature_map(
        comp, ibs, 6400.0, 1.0e35, a_cm, reprocess_mode="prompt_beamed"
    )
    h_ibs_rs16 = ibs_heating_temperature_map(
        comp, ibs, 6400.0, 1.0e35, a_cm, reprocess_mode="prompt_beamed_rs16"
    )
    lc_ibs = synthesize_companion_light_curves(
        comp, h_ibs.t_eff_k, phases, np.deg2rad(85.0), a_cm, 3.0, a_v_mag=0.75
    )
    shift_ibs = measure_optical_max_phase_shift(phases, lc_ibs["V"])
    assert shift_ibs < -0.002
    assert h_ibs_rs16.intercepted_fraction < h_ibs.intercepted_fraction < h_dir.intercepted_fraction

    # Strict validation rejects NaN, constant light curves, and invalid wind_power
    with pytest.raises(ValueError):
        measure_optical_max_phase_shift(np.arange(4) / 4.0, np.array([1.0, np.nan, 3.0, 4.0]))
    with pytest.raises(ValueError):
        measure_optical_max_phase_shift(np.arange(4) / 4.0, np.ones(4))
    with pytest.raises(ValueError):
        direct_heating_temperature_map(comp, 6400.0, 1.0e35, a_cm, wind_power=3)


def test_evaporation_budget_1pq_audit_and_magnetospheric_field() -> None:
    # PSR J2215+5135: q=5.94 gives v_orb=411 km/s, v_W=115 km/s, Mdot=1.70e-9 Msun/yr, tau~135 Myr
    ev = companion_evaporation_budget(
        beta=0.5,
        v_rel=0.28,
        edot_erg_s=7.4e34,
        x_lt_s=0.468141433,
        period_s=4.14 * 3600.0,
        inclination_rad=np.deg2rad(89.0),
        q_mass_ratio=5.94,
        m_companion_msun=0.23,
    )
    assert ev.v_wind_kms == pytest.approx(115.0, rel=1e-2)
    assert ev.mdot_exact_msun_yr == pytest.approx(1.70e-9, rel=2e-2)
    assert ev.mdot_v1_omitting_1pq_msun_yr / ev.mdot_exact_msun_yr == pytest.approx(6.94, rel=1e-12)
    assert 120.0 < ev.tau_evap_myr < 160.0

    # Companion dipole channeling field: Edot=1e34, a=1e11 => 8.16 G * (r0/rc)^3
    b_c = float(companion_dipole_channeling_field_g(1.0e34, 1.0e11, 1.0))
    assert b_c == pytest.approx(8.17, rel=2e-2)

    with pytest.raises(ValueError):
        roche_lobe_surface_mesh(7.0, 1.2)
    with pytest.raises(ValueError):
        binary_mass_function_msun(-1.0, 3600.0)


def test_subgrid_phase_shift_and_extreme_grazing_stability() -> None:
    # Exact sub-grid recovery of an off-grid minimum at phi = 0.5 - 0.0137
    phases = np.linspace(0.0, 1.0, 64, endpoint=False)
    true_shift = -0.0137
    d_ang = ((phases - (0.5 + true_shift) + 0.5) % 1.0) - 0.5
    mags = 18.5 + 12.0 * (d_ang**2)
    rec = measure_optical_max_phase_shift(phases, mags)
    assert rec == pytest.approx(true_shift, abs=1e-12)

    # Extreme sweep-back (v_rel = 0.20) must remain 100% finite without beam_norm collapse
    comp = roche_lobe_surface_mesh(5.94, 0.90, n_theta=16, n_phi=24)
    ibs = ibs_surface_mesh(0.5, 0.20, n_theta=28, n_phi=36, r_companion_over_a=comp.r_equiv_over_a)
    h = ibs_heating_temperature_map(comp, ibs, 6400.0, 5.0e34, 9.8e10)
    assert np.all(np.isfinite(h.t_eff_k))
    assert np.all(h.t_eff_k >= 6000.0)

    # Strict boundary validation (inclination=pi, superluminal i=1e-4, and duplicate phases)
    with pytest.raises(ValueError):
        companion_evaporation_budget(0.5, 0.28, 7.4e34, 0.468, 14904.0, np.pi, 5.94, 0.23)
    with pytest.raises(ValueError):
        companion_evaporation_budget(0.5, 0.28, 7.4e34, 0.468, 14904.0, 1.0e-4, 5.94, 0.23)
    with pytest.raises(ValueError):
        measure_optical_max_phase_shift(np.array([0.0, 0.5, 1.0]), np.array([20.0, 18.5, 20.0]))
