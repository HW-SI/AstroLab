"""Independent unit tests for `astrolab.gr_pulse_profile`."""

from __future__ import annotations

import numpy as np
import pytest

from astrolab.gr_pulse_profile import (
    C_KM_S,
    OblateRayCache,
    SchwarzschildRayTable,
    compute_spot_flux_totals,
    compute_spot_pulse_profile,
    corotation_radius_km,
    equatorial_crossing,
    exact_geodesic_crossing_radius,
    limb_jacobian_exact,
    oblate_surface,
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


def test_near_limb_quadrature_inward_branch_and_cache_radial_limit() -> None:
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

    # OblateRayCache small-angle radial limit: b -> R * psi_e and exact crossing classification!
    cache = OblateRayCache(1.4, 12.0, 447.9, oblate=True, n_r=16, n_psi=128)
    inc = 0.5 * np.pi - 0.0005
    th = 0.5 * np.pi + 0.0005
    psi_small = 0.001
    ev = cache.evaluate(np.array([12.0]), np.array([psi_small]))
    assert np.isclose(float(ev["b_km"][0]), 0.012, rtol=1e-3, atol=0.0)
    cr = equatorial_crossing(
        th, 0.0, inc, float(ev["b_km"][0]), r_s, psi_small, 24.5, "beloborodov"
    )
    assert np.isclose(float(cr["r_d_km"]), 24.0, rtol=2e-3, atol=0.0)
    assert bool(cr["transmitted"]) is True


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


def test_independent_relativistic_transfer_doppler_aberration_and_normal() -> None:
    # Single tiny equatorial spot on a spinning spherical star: compare approaching (phi=-pi/2)
    # vs receding (phi=+pi/2) instantaneous fluxes directly against exact analytic formulas!
    # At theta=pi/2, i=pi/2, phi = -/+ pi/2: psi_e = pi/2, so alpha, J, A_R, beta, gamma are
    # identical, while cos(xi) = +/- sin(alpha) => delta_app / delta_rec = (1 + b sa)/(1 - b sa)!
    m_star, r_eq, f_spin = 1.4, 12.0, 447.9
    r_s = schwarzschild_radius_km(m_star)
    surf = oblate_surface(m_star, r_eq, f_spin, np.array([0.5 * np.pi]), oblate=False)
    beta_eq = float(surf["beta"][0])
    gamma_eq = float(surf["gamma"][0])
    a_r = float(surf["a_r"][0])
    ray90 = schwarzschild_ray_exact(r_s, r_eq, 0.5 * np.pi)
    sin_a = float(np.sin(ray90["alpha_rad"]))
    cos_a = float(np.cos(ray90["alpha_rad"]))
    jac = float(ray90["jacobian"])

    zeta = 1e-3
    domega = 2.0 * np.pi * (1.0 - np.cos(zeta))
    for bh in (0.0, -0.65):
        inc = np.radians(60.0)
        p = compute_spot_pulse_profile(
            m_star,
            r_eq,
            f_spin,
            inc,
            0.5 * np.pi,
            0.0,
            zeta,
            1e6,
            n_phases=128,
            n_radial=2,
            n_azim=4,
            oblate=False,
            beam_h=bh,
        )
        # Approaching (phi_em = -pi/2) MUST be brighter than receding (phi_em = +pi/2)!
        # Compute exact analytic flux at phi = -/+ pi/2 (where psi_e = pi/2!).
        cx = sin_a * np.sin(inc)
        da = 1.0 / (gamma_eq * (1.0 - beta_eq * cx))
        dr = 1.0 / (gamma_eq * (1.0 + beta_eq * cx))
        fa_ex = (
            a_r
            * (da**4)
            * (1.0 + bh * da * cos_a)
            * (da * cos_a)
            * jac
            * gamma_eq
            * r_eq
            * r_eq
            * domega
        )
        fr_ex = (
            a_r
            * (dr**4)
            * (1.0 + bh * dr * cos_a)
            * (dr * cos_a)
            * jac
            * gamma_eq
            * r_eq
            * r_eq
            * domega
        )
        # Arrival phase at psi_e = pi/2 is (phi_em / 2pi + f * delay_90) % 1.
        ph_app = (0.75 + f_spin * ray90["delay_s"]) % 1.0
        ph_rec = (0.25 + f_spin * ray90["delay_s"]) % 1.0
        ph_ext = np.append(p["phases"], 1.0)
        fl_ext = np.append(p["flux_no_occ"], p["flux_no_occ"][0])
        fa_num = float(np.interp(ph_app, ph_ext, fl_ext))
        fr_num = float(np.interp(ph_rec, ph_ext, fl_ext))
        # Catches delta^4->delta^3, missing gamma, reversed Doppler sign, and missing aberration!
        assert np.isclose(fa_num, fa_ex, rtol=3e-3, atol=0.0)
        assert np.isclose(fr_num, fr_ex, rtol=3e-3, atol=0.0)
        assert np.isclose(fa_num / fr_num, fa_ex / fr_ex, rtol=3e-3, atol=0.0)

    # Oblate normal projection sign check: on an oblate star viewed pole-on (i=0),
    # a northern spot at theta=45 deg tilts northward (toward observer) so mu > cos(alpha)!
    p_obl = compute_spot_pulse_profile(
        m_star,
        r_eq,
        f_spin,
        0.0,
        np.radians(45.0),
        0.0,
        zeta,
        1e6,
        n_phases=8,
        n_radial=2,
        n_azim=4,
        oblate=True,
        beam_h=0.0,
    )
    s45 = oblate_surface(m_star, r_eq, f_spin, np.array([np.radians(45.0)]), oblate=True)
    r45 = float(s45["r_km"][0])
    q45 = float(s45["q"][0])
    ray45 = schwarzschild_ray_exact(r_s, r45, np.radians(45.0), r_ref_km=r_eq)
    # At i=0, k_dot_theta = -sin(45), so mu = (cos_a + q * sin_a) / sqrt(1 + q^2).
    mu_exact = (np.cos(ray45["alpha_rad"]) + q45 * np.sin(ray45["alpha_rad"])) / np.sqrt(
        1.0 + q45 * q45
    )
    f45_ex = (
        float(s45["a_r"][0])
        * (
            float(s45["gamma"][0]) ** (-5)
        )  # delta = 1/gamma since cos_xi = 0 at i=0 => delta^5 = gamma^-5
        * mu_exact
        * ray45["jacobian"]
        * float(s45["gamma"][0])
        * r45
        * r45
        * np.sqrt(1.0 + q45 * q45)
        * domega
    )
    assert np.isclose(float(p_obl["flux_no_occ"][0]), f45_ex, rtol=5e-3, atol=0.0)


def test_oblate_surface_static_closure_and_cache_consistency() -> None:
    r_em = 12.0
    r_s = schwarzschild_radius_km(1.4)
    a_r = 1.0 - r_s / r_em
    p_n = compute_spot_pulse_profile(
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
    p_s = compute_spot_pulse_profile(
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
    assert np.allclose(
        p_n["flux_no_occ"] + p_s["flux_no_occ"], np.pi * a_r * r_em * r_em, rtol=3e-3, atol=0.0
    )

    # Exact analytic arrival-phase Jacobian in compute_spot_flux_totals matches remapped mean flux.
    cache = OblateRayCache(1.4, 12.0, 447.9, oblate=True, n_r=16, n_psi=224)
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
        oblate_cache=cache,
    )
    assert np.isclose(f_no_fast, float(np.mean(prof["flux_no_occ"])), rtol=2e-3, atol=0.0)
    assert np.isclose(f_occ_fast, float(np.mean(prof["flux_occ"])), rtol=3e-3, atol=0.0)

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
        compute_spot_pulse_profile(1.4, 12.0, 447.9, 0.5, 1.0, 0.0, 0.3, 24.5, beam_h=-1.2)
    cache_bad = OblateRayCache(1.5, 12.0, 447.9, oblate=True, n_r=8, n_psi=64)
    with pytest.raises(ValueError):
        compute_spot_pulse_profile(
            1.4, 12.0, 447.9, 0.5, 1.0, 0.0, 0.3, 24.5, oblate=True, oblate_cache=cache_bad
        )
