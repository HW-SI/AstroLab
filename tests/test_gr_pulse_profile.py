"""Independent unit tests for `astrolab.gr_pulse_profile`."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq

from astrolab.gr_pulse_profile import (
    C_KM_S,
    OblateRayCache,
    SchwarzschildRayTable,
    compute_spot_flux_totals,
    compute_spot_pulse_profile,
    corotation_radius_km,
    equatorial_crossing,
    exact_geodesic_crossing_radius,
    oblate_surface,
    schwarzschild_radius_km,
    schwarzschild_ray_exact,
    trace_schwarzschild_ray,
)


def test_flat_space_and_radial_geodesic_limits() -> None:
    # Flat-space (r_s = 0): alpha == psi_e, J == 1, dt == R(1 - cos psi_e)/c, r_d = b/sin psi_d.
    r_em = 12.0
    for psi in (0.0, 0.35, 1.1, 1.5):
        ray = schwarzschild_ray_exact(0.0, r_em, psi)
        assert ray["visible"]
        assert np.isclose(ray["alpha_rad"], psi, atol=1e-12, rtol=0.0)
        assert np.isclose(ray["jacobian"], 1.0, rtol=1e-10, atol=0.0)
        assert np.isclose(ray["delay_s"], r_em * (1.0 - np.cos(psi)) / C_KM_S, atol=1e-14, rtol=0.0)

    # Radial ray (b = 0) on curved Schwarzschild star: delay vanishes, J == 1 - r_s/R.
    r_s = schwarzschild_radius_km(1.4)
    ray0 = schwarzschild_ray_exact(r_s, r_em, 0.0)
    assert np.isclose(ray0["delay_s"], 0.0, atol=1e-15, rtol=0.0)
    assert np.isclose(ray0["jacobian"], 1.0 - r_s / r_em, rtol=1e-12, atol=0.0)

    # Flat-space equatorial crossing matches exact Cartesian line-plane intercept.
    inc = np.radians(58.0)
    theta = np.radians(135.0)
    phi = np.radians(30.0)
    r_vec = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
    k_vec = np.array([np.sin(inc), 0.0, np.cos(inc)])
    psi_e = float(np.arccos(np.dot(r_vec, k_vec)))
    b_flat = r_em * np.sin(psi_e)
    s_cart = -r_em * r_vec[2] / k_vec[2]
    r_d_cart = float(np.linalg.norm(r_em * r_vec + s_cart * k_vec))

    cr = equatorial_crossing(
        theta, phi, inc, b_flat, 0.0, psi_e, r_in_km=20.0, method="beloborodov"
    )
    assert bool(cr["has_crossing"])
    assert np.isclose(float(cr["r_d_km"]), r_d_cart, rtol=1e-12, atol=0.0)


def test_codex_exact_schwarzschild_crossing_controls() -> None:
    # Independent 8-digit benchmarks for 1.4 Msun, 12 km sphere, i = 58 deg, phi = 0.
    r_s = schwarzschild_radius_km(1.4)
    r_em = 12.0
    inc = np.radians(58.0)
    assert np.isclose(r_s, 4.13455011, rtol=1e-7, atol=0.0)
    assert np.isclose(corotation_radius_km(1.4, 447.9), 28.62678674, rtol=1e-7, atol=0.0)

    benchmarks = [
        (120.0, 49.299143, 11.237007, 21.035835, 21.035746, 21.818670, True),
        (135.0, 60.567366, 12.909082, 24.191085, 24.191008, 32.400331, True),
        (166.0, 82.132995, 14.682613, 27.537808, 27.537740, 57.630323, False),
    ]
    tbl = SchwarzschildRayTable(r_s, r_em, r_em, n_alpha=256)
    for th_deg, al_deg, b_ref, rd_eq2_ref, rd_ex_ref, dt_us_ref, pass_ref in benchmarks:
        th = np.radians(th_deg)
        psi_e = th - inc
        ray = schwarzschild_ray_exact(r_s, r_em, psi_e)
        assert np.isclose(np.degrees(ray["alpha_rad"]), al_deg, atol=1e-5, rtol=0.0)
        assert np.isclose(ray["b_km"], b_ref, atol=2e-6, rtol=0.0)
        assert np.isclose(ray["delay_s"] * 1e6, dt_us_ref, atol=5e-5, rtol=0.0)

        # Lookup table agrees with exact inversion to < 2e-5 rad & < 2e-5 km.
        ev = tbl.evaluate(psi_e)
        assert np.isclose(float(ev["b_km"]), b_ref, atol=2e-5, rtol=0.0)

        cr_eq2 = equatorial_crossing(th, 0.0, inc, ray["b_km"], r_s, psi_e, 24.5, "beloborodov")
        cr_ex = equatorial_crossing(th, 0.0, inc, ray["b_km"], r_s, psi_e, 24.5, "exact")
        rd_exact = exact_geodesic_crossing_radius(r_s, ray["b_km"], float(cr_eq2["psi_d_rad"]))
        assert np.isclose(float(cr_eq2["r_d_km"]), rd_eq2_ref, atol=2e-6, rtol=0.0)
        assert np.isclose(rd_exact, rd_ex_ref, atol=2e-6, rtol=0.0)
        assert bool(cr_eq2["transmitted"]) is pass_ref
        assert bool(cr_ex["transmitted"]) is pass_ref

    # Exact occultation boundary azimuth at theta = 150 deg, R_in = 24.5 km.
    th150 = np.radians(150.0)

    def _rd_diff(phi_val: float, exact: bool) -> float:
        c = np.cos(inc) * np.cos(th150) + np.sin(inc) * np.sin(th150) * np.cos(phi_val)
        psi = float(np.arccos(c))
        ray = schwarzschild_ray_exact(r_s, r_em, psi)
        cr = equatorial_crossing(th150, phi_val, inc, ray["b_km"], r_s, psi, 24.5, "beloborodov")
        if not exact:
            return float(cr["r_d_km"]) - 24.5
        return exact_geodesic_crossing_radius(r_s, ray["b_km"], float(cr["psi_d_rad"])) - 24.5

    phi_eq2 = np.degrees(brentq(_rd_diff, np.radians(45.0), np.radians(90.0), args=(False,)))
    phi_ex = np.degrees(brentq(_rd_diff, np.radians(45.0), np.radians(90.0), args=(True,)))
    assert np.isclose(phi_eq2, 84.210392, atol=1e-4, rtol=0.0)
    assert np.isclose(phi_ex, 84.205993, atol=1e-4, rtol=0.0)


def test_oblate_surface_and_static_star_flux_closure() -> None:
    # Oblate polar radius & equatorial beta match independent AlGendy-Morsink values.
    surf_p = oblate_surface(1.4, 12.0, 447.9, np.array([0.0, 0.5 * np.pi]), oblate=True)
    assert np.isclose(surf_p["r_km"][0], 11.46032197, rtol=1e-7, atol=0.0)
    assert np.isclose(surf_p["beta"][1], 0.13913946, rtol=1e-7, atol=0.0)

    # Zero-spin spherical area integrates to 4 pi R^2.
    th = np.linspace(0.0, np.pi, 401)
    s0 = oblate_surface(1.4, 12.0, 0.0, th, oblate=False)
    area = 2.0 * np.pi * float(np.trapezoid(s0["area_factor_km2"], th))
    assert np.isclose(area, 4.0 * np.pi * 144.0, rtol=1e-4, atol=0.0)

    # Static isotropic spherical star (2 hemispheres = full sphere) gives exact
    # F_bol * D^2 = pi * I'_bol * A_R * R^2!
    r_em = 12.0
    r_s = schwarzschild_radius_km(1.4)
    a_r = 1.0 - r_s / r_em
    p_north = compute_spot_pulse_profile(
        1.4,
        r_em,
        0.0,
        0.4,
        0.0,
        0.0,
        0.5 * np.pi,
        1e6,
        n_phases=8,
        n_radial=24,
        n_azim=32,
        oblate=False,
    )
    p_south = compute_spot_pulse_profile(
        1.4,
        r_em,
        0.0,
        0.4,
        np.pi,
        0.0,
        0.5 * np.pi,
        1e6,
        n_phases=8,
        n_radial=24,
        n_azim=32,
        oblate=False,
    )
    f_tot = p_north["flux_no_occ"] + p_south["flux_no_occ"]
    exact_f = np.pi * a_r * (r_em * r_em)
    assert np.allclose(f_tot, exact_f, rtol=3e-3, atol=0.0)


def test_disc_mask_monotonicity_and_symmetries() -> None:
    # Wholly northern spot is completely unaffected by equatorial disc.
    p_n = compute_spot_pulse_profile(
        1.4,
        12.0,
        447.9,
        np.radians(58.0),
        np.radians(14.0),
        0.0,
        np.radians(33.0),
        12.5,
        n_phases=32,
        n_radial=10,
        n_azim=12,
        oblate=False,
        beam_h=-0.65,
    )
    assert np.allclose(p_n["flux_occ"], p_n["flux_no_occ"], rtol=1e-14, atol=0.0)

    # Southern spot: 0 <= F_occ <= F_no_occ, monotonic in R_in, and R_in -> inf recovers F_no_occ.
    r_ins = (13.0, 18.0, 24.5, 40.0, 1.0e5)
    prev = None
    for r_in in r_ins:
        ps = compute_spot_pulse_profile(
            1.4,
            12.0,
            447.9,
            np.radians(58.0),
            np.radians(166.0),
            np.pi,
            np.radians(33.0),
            r_in,
            n_phases=32,
            n_radial=10,
            n_azim=12,
            oblate=False,
            beam_h=-0.65,
        )
        assert np.all(ps["flux_occ"] >= -1e-15)
        assert np.all(ps["flux_occ"] <= ps["flux_no_occ"] + 1e-12)
        if prev is not None:
            assert np.all(ps["flux_occ"] >= prev - 1e-12)
        prev = ps["flux_occ"]
    assert np.allclose(prev, ps["flux_no_occ"], rtol=1e-12, atol=0.0)

    # Pole-on observer (i = 0): zero rotational modulation.
    p0 = compute_spot_pulse_profile(
        1.4,
        12.0,
        447.9,
        0.0,
        np.radians(40.0),
        0.0,
        np.radians(20.0),
        24.5,
        n_phases=32,
        n_radial=10,
        n_azim=12,
        oblate=True,
    )
    assert np.ptp(p0["flux_no_occ"]) / np.mean(p0["flux_no_occ"]) < 1e-10


def test_ray_tracer_and_oblate_cache_consistency() -> None:
    r_s = schwarzschild_radius_km(1.4)
    # Traced ray total deflection up to r_max = 1e6 km matches exact Psi(R; b).
    tr = trace_schwarzschild_ray(
        r_s, 12.0, np.radians(45.0), np.radians(60.0), r_max_km=1e6, n_pts=250
    )
    ray = schwarzschild_ray_exact(r_s, 12.0, float(tr["dpsi_rad"][-1]))
    assert np.isclose(np.degrees(ray["alpha_rad"]), 60.0, atol=5e-3, rtol=0.0)

    # OblateRayCache phase-integrated totals match full arrival-phase remapped profile.
    cache = OblateRayCache(1.4, 12.0, 447.9, oblate=True, n_r=16, n_psi=192)
    f_no_fast, f_occ_fast = compute_spot_flux_totals(
        cache,
        np.radians(58.0),
        np.radians(150.0),
        np.radians(33.0),
        24.5,
        n_phases=64,
        n_radial=10,
        n_azim=12,
        beam_h=-0.65,
    )
    prof = compute_spot_pulse_profile(
        1.4,
        12.0,
        447.9,
        np.radians(58.0),
        np.radians(150.0),
        0.0,
        np.radians(33.0),
        24.5,
        n_phases=64,
        n_radial=10,
        n_azim=12,
        oblate=True,
        beam_h=-0.65,
    )
    assert np.isclose(f_no_fast, float(np.mean(prof["flux_no_occ"])), rtol=3e-3, atol=0.0)
    assert np.isclose(f_occ_fast, float(np.mean(prof["flux_occ"])), rtol=5e-3, atol=0.0)


def test_validation_errors() -> None:
    with pytest.raises(ValueError):
        schwarzschild_radius_km(-1.0)
    with pytest.raises(ValueError):
        oblate_surface(1.4, 5.0, 447.9, np.array([0.5]))  # inside photon sphere
    with pytest.raises(ValueError):
        equatorial_crossing(2.0, 0.0, 0.5 * np.pi, 10.0, 4.0, 1.0, 20.0)  # edge-on singular
    with pytest.raises(ValueError):
        equatorial_crossing(2.0, 0.0, 0.5, 10.0, 4.0, 1.0, 20.0, method="invalid")
