"""Independent unit tests for `astrolab.schwarzschild_rays`."""

from __future__ import annotations

import numpy as np
import pytest

from astrolab.schwarzschild_rays import (
    C_KM_S,
    SchwarzschildRayTable,
    corotation_radius_km,
    equatorial_crossing,
    exact_geodesic_crossing_radius,
    limb_jacobian_exact,
    oblate_surface,
    outward_deflection_from_b,
    schwarzschild_radius_km,
    schwarzschild_ray_exact,
    trace_schwarzschild_ray,
)


def test_flat_space_and_radial_geodesic_limits() -> None:
    r_em = 12.0
    for psi in (0.0, 0.35, 1.1, 1.5):
        ray = schwarzschild_ray_exact(0.0, r_em, psi)
        assert ray["visible"]
        assert np.isclose(ray["alpha_rad"], psi, atol=1e-12, rtol=0.0)
        assert np.isclose(ray["jacobian"], 1.0, rtol=1e-10, atol=0.0)
        assert np.isclose(ray["delay_s"], r_em * (1.0 - np.cos(psi)) / C_KM_S, atol=1e-14, rtol=0.0)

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


def test_near_limb_quadrature_and_inward_branch() -> None:
    r_s = schwarzschild_radius_km(1.4)
    r_em = 12.0
    psi_max, j_limb = limb_jacobian_exact(r_s, r_em)
    assert np.isclose(j_limb, 0.69362035, rtol=1e-6, atol=0.0)

    # Near-limb direct solver must stay smooth and match J_limb all the way to alpha = pi/2.
    for eps in (0.0, 1e-6, 1e-4, 1e-3):
        ray = schwarzschild_ray_exact(r_s, r_em, psi_max - eps * eps)
        assert ray["visible"]
        assert abs(ray["jacobian"] - j_limb) < 5e-3

    # Exact oblate inward-branch counterexample (theta=45 deg, phi=180 deg, alpha=92 deg):
    # r_emit = 11.730161 km, mu = +0.0222038, psi_in = 125.237592 deg -> MUST be visible!
    surf = oblate_surface(1.4, 12.0, 447.9, np.array([np.radians(45.0)]), oblate=True)
    r45 = float(surf["r_km"][0])
    psi_in_deg = 125.237592
    ray_in = schwarzschild_ray_exact(
        r_s, r45, np.radians(psi_in_deg), r_ref_km=12.0, allow_inward=True, r_min_surface_km=11.46
    )
    assert ray_in["visible"] and ray_in["inward"]
    assert np.isclose(np.degrees(ray_in["alpha_rad"]), 92.0, atol=1e-3, rtol=0.0)


def test_exact_crossings_and_branch_discrimination() -> None:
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
    for th_deg, al_deg, b_ref, rd_eq2_ref, rd_ex_ref, dt_us_ref, pass_ref in benchmarks:
        th = np.radians(th_deg)
        psi_e = th - inc
        ray = schwarzschild_ray_exact(r_s, r_em, psi_e)
        assert np.isclose(np.degrees(ray["alpha_rad"]), al_deg, atol=1e-5, rtol=0.0)
        assert np.isclose(ray["b_km"], b_ref, atol=2e-6, rtol=0.0)
        assert np.isclose(ray["delay_s"] * 1e6, dt_us_ref, atol=5e-5, rtol=0.0)
        cr_eq2 = equatorial_crossing(th, 0.0, inc, ray["b_km"], r_s, psi_e, 24.5, "beloborodov")
        cr_ex = equatorial_crossing(th, 0.0, inc, ray["b_km"], r_s, psi_e, 24.5, "exact")
        rd_exact = exact_geodesic_crossing_radius(r_s, ray["b_km"], float(cr_eq2["psi_d_rad"]))
        assert np.isclose(float(cr_eq2["r_d_km"]), rd_eq2_ref, atol=2e-6, rtol=0.0)
        assert np.isclose(rd_exact, rd_ex_ref, atol=2e-6, rtol=0.0)
        assert bool(cr_eq2["transmitted"]) is pass_ref
        assert bool(cr_ex["transmitted"]) is pass_ref

    # Decisive branch-discriminating point: theta=150, i=58, phi=84.208 deg, R_in=24.5 km.
    # Beloborodov gives 24.50007 km (BLOCKED); exact geodesic gives 24.49994 km (TRANSMITTED)!
    th150 = np.radians(150.0)
    phi_mid = np.radians(84.208)
    psi_mid = float(
        np.arccos(np.cos(inc) * np.cos(th150) + np.sin(inc) * np.sin(th150) * np.cos(phi_mid))
    )
    ray_m = schwarzschild_ray_exact(r_s, r_em, psi_mid)
    cr_b = equatorial_crossing(
        th150, phi_mid, inc, ray_m["b_km"], r_s, psi_mid, 24.5, "beloborodov"
    )
    cr_e = equatorial_crossing(th150, phi_mid, inc, ray_m["b_km"], r_s, psi_mid, 24.5, "exact")
    assert bool(cr_b["transmitted"]) is False
    assert bool(cr_e["transmitted"]) is True
    assert np.isnan(float(cr_e["r_d_km"]))  # exact mode does not pass off Eq. 2 as exact r_d


def test_ray_table_matches_exact_solver_and_tracer() -> None:
    r_s = schwarzschild_radius_km(1.4)
    tbl = SchwarzschildRayTable(r_s, 12.0, 12.0, n_alpha=256)
    psi_vals = np.radians([5.0, 40.0, 75.0, 100.0])
    ev = tbl.evaluate(psi_vals)
    for k, psi in enumerate(psi_vals):
        ray = schwarzschild_ray_exact(r_s, 12.0, float(psi))
        assert bool(ev["visible"][k])
        assert np.isclose(float(ev["b_km"][k]), ray["b_km"], rtol=1e-4, atol=0.0)
        assert np.isclose(float(ev["delay_s"][k]), ray["delay_s"], rtol=0.0, atol=1e-9)
        # Outward deflection evaluated from the impact parameter closes the inversion.
        psi_back = float(outward_deflection_from_b(r_s, 12.0, ray["b_km"]))
        assert np.isclose(psi_back, psi, rtol=0.0, atol=1e-10)
    assert not bool(tbl.evaluate(np.array([tbl.psi_max + 1e-3]))["visible"][0])

    # Ray tracer matches exact Psi(R; b).
    tr = trace_schwarzschild_ray(
        r_s, 12.0, np.radians(45.0), np.radians(60.0), r_max_km=1e6, n_pts=250
    )
    ray = schwarzschild_ray_exact(r_s, 12.0, float(tr["dpsi_rad"][-1]))
    assert np.isclose(np.degrees(ray["alpha_rad"]), 60.0, atol=5e-3, rtol=0.0)


def test_validation_errors() -> None:
    with pytest.raises(ValueError):
        schwarzschild_radius_km(-1.0)
    with pytest.raises(ValueError):
        oblate_surface(1.4, 5.0, 447.9, np.array([0.5]))
    with pytest.raises(ValueError):
        SchwarzschildRayTable(schwarzschild_radius_km(2.2), 11.0)  # Psi_max >= pi rejected clearly
    with pytest.raises(ValueError):
        equatorial_crossing(2.0, 0.0, 0.5 * np.pi, 10.0, 4.0, 1.0, 20.0)
    with pytest.raises(ValueError):
        equatorial_crossing(2.0, 0.0, 0.5, 10.0, 4.13, 1.0, 4.0)  # R_in <= r_s rejected
    with pytest.raises(ValueError):
        equatorial_crossing(2.0, 0.0, 0.5, np.nan, 4.0, 1.0, 20.0)  # NaN rejected
    with pytest.raises(ValueError):
        outward_deflection_from_b(4.0, 12.0, 20.0)  # b beyond local escape maximum
