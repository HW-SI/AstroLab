"""Independent unit tests for `astrolab.pulse_profile`."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import poisson

from astrolab.pulse_profile import (
    OblateRayCache,
    asimov_profile_likelihood_grid,
    compute_spot_flux_totals,
    compute_spot_pulse_profile,
    poisson_profile_nll,
    sample_circular_cap_mesh,
    two_spot_bolometric_profile,
)
from astrolab.schwarzschild_rays import (
    equatorial_crossing,
    oblate_surface,
    schwarzschild_radius_km,
    schwarzschild_ray_exact,
)


def test_cap_mesh_solid_angle_and_cache_radial_limit() -> None:
    zeta = np.radians(33.0)
    th, ph, dom = sample_circular_cap_mesh(np.radians(40.0), 0.3, zeta, n_radial=6, n_azim=9)
    assert th.size == ph.size == dom.size == 54
    assert np.isclose(float(np.sum(dom)), 2.0 * np.pi * (1.0 - np.cos(zeta)), rtol=1e-14, atol=0.0)

    # OblateRayCache small-angle radial limit: b -> R * psi_e and exact crossing classification!
    r_s = schwarzschild_radius_km(1.4)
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


def test_two_spot_profile_is_exact_sum_of_single_spots() -> None:
    kw = {"n_phases": 16, "n_radial": 4, "n_azim": 6, "oblate": False, "beam_h": -0.65}
    inc, th_p, zeta = np.radians(58.0), np.radians(14.0), np.radians(33.0)
    two = two_spot_bolometric_profile(
        1.4, 12.0, 447.9, inc, th_p, np.pi - th_p, zeta, zeta, 24.5, 16, 4, 6, False, -0.65
    )
    p1 = compute_spot_pulse_profile(1.4, 12.0, 447.9, inc, th_p, 0.0, zeta, 24.5, **kw)
    p2 = compute_spot_pulse_profile(1.4, 12.0, 447.9, inc, np.pi - th_p, np.pi, zeta, 24.5, **kw)
    assert np.array_equal(two["phases"], p1["phases"])
    assert np.array_equal(two["p1_occ"], p1["flux_occ"])
    assert np.array_equal(two["p2_no"], p2["flux_no_occ"])
    assert np.array_equal(two["tot_occ"], p1["flux_occ"] + p2["flux_occ"])
    assert np.array_equal(two["tot_no"], p1["flux_no_occ"] + p2["flux_no_occ"])
    # Disc blocking only removes flux; the antipodal southern secondary is partly occulted.
    assert np.all(two["tot_occ"] <= two["tot_no"] + 1e-15)
    assert float(np.sum(two["p2_occ"])) < float(np.sum(two["p2_no"]))


def test_poisson_nll_and_asimov_likelihood_grid() -> None:
    rng = np.random.default_rng(20260614)
    lam = rng.uniform(20.0, 200.0, size=12)
    counts = rng.poisson(lam).astype(np.float64)
    assert np.isclose(
        poisson_profile_nll(counts, lam), -float(np.sum(poisson.logpmf(counts, lam))), rtol=1e-12
    )
    # Floor keeps empty model bins finite; zero counts in a floored bin cost only the floor.
    assert np.isfinite(poisson_profile_nll(np.array([0.0, 3.0]), np.array([0.0, 3.0])))

    # Asimov data drawn from template 2 of a 2x3 grid: Gibbs' inequality puts the minimum there.
    shapes = rng.dirichlet(np.full(12, 5.0), size=(2, 3))
    truth = shapes[0, 2]
    asimov = truth * 1.5e5
    valid = np.ones((2, 3), dtype=bool)
    valid[1, 0] = False
    nll = asimov_profile_likelihood_grid(asimov, shapes, valid)
    assert nll.shape == (2, 3) and np.isnan(nll[1, 0])
    assert np.unravel_index(int(np.nanargmin(nll)), nll.shape) == (0, 2)
    assert np.isclose(nll[1, 2], poisson_profile_nll(asimov, shapes[1, 2] * 1.5e5), rtol=1e-15)
    dnll = asimov_profile_likelihood_grid(asimov, shapes, valid, relative=True)
    assert float(np.nanmin(dnll)) == 0.0
    assert np.allclose(dnll, nll - np.nanmin(nll), rtol=0.0, atol=1e-9, equal_nan=True)


def test_validation_errors() -> None:
    with pytest.raises(ValueError):
        compute_spot_pulse_profile(1.4, 12.0, 447.9, 0.5, 1.0, 0.0, 0.3, 24.5, beam_h=-1.2)
    cache_bad = OblateRayCache(1.5, 12.0, 447.9, oblate=True, n_r=8, n_psi=64)
    with pytest.raises(ValueError):
        compute_spot_pulse_profile(
            1.4, 12.0, 447.9, 0.5, 1.0, 0.0, 0.3, 24.5, oblate=True, oblate_cache=cache_bad
        )
    with pytest.raises(ValueError):
        sample_circular_cap_mesh(0.5, 0.0, 0.0)
    with pytest.raises(ValueError):
        asimov_profile_likelihood_grid(np.ones(4), np.ones((2, 2, 5)))
    # Medium #9: reject negative/NaN models and unnormalized/NaN valid templates
    with pytest.raises(ValueError):
        poisson_profile_nll(np.array([0.0, 1.0]), np.array([-100.0, 1.0]))
    with pytest.raises(ValueError):
        poisson_profile_nll(np.array([-1.0, 1.0]), np.array([1.0, 1.0]))
    with pytest.raises(ValueError):
        asimov_profile_likelihood_grid(np.ones(4), np.full((1, 1, 4), 0.5))
    bad_nan = np.full((1, 1, 4), 0.25)
    bad_nan[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        asimov_profile_likelihood_grid(np.ones(4), bad_nan, valid=np.array([[True]]))
