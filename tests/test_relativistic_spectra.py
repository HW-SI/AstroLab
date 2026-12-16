"""Unit tests for astrolab.relativistic_spectra."""

from __future__ import annotations

import math

import numpy as np
import pytest

from astrolab import relativistic_spectra as rs
from astrolab.jet_synchrotron import beta_from_gamma, doppler_factor


def test_small_angle_probabilities_and_sampling() -> None:
    th17 = math.radians(17.0)
    th1 = math.radians(1.0)
    p_uni = rs.small_angle_probability(th17, distribution="uniform", min_angle_rad=th1)
    p_iso = rs.small_angle_probability(th17, distribution="isotropic", min_angle_rad=0.0)
    assert np.isclose(p_uni, 16.0 / 89.0, rtol=1e-13, atol=0.0)
    assert np.isclose(p_iso, 1.0 - math.cos(th17), rtol=1e-13, atol=0.0)
    assert np.isclose(p_uni / p_iso, (16.0 / 89.0) / (1.0 - math.cos(th17)), rtol=1e-13, atol=0.0)
    assert np.isclose(p_uni / p_iso, 4.114298585, rtol=1e-7, atol=0.0)

    rng = np.random.default_rng(101)
    th_iso_s = rs.sample_inclination_angle(40000, distribution="isotropic", rng=rng)
    th_uni_s = rs.sample_inclination_angle(
        40000, distribution="uniform", min_angle_rad=th1, rng=rng
    )
    assert np.isclose(np.mean(np.cos(th_iso_s)), 0.5, rtol=0.02, atol=0.0)
    assert np.isclose(np.mean(th_uni_s), 0.5 * (th1 + 0.5 * math.pi), rtol=0.02, atol=0.0)


def test_doppler_moment_analytic_vs_monte_carlo() -> None:
    gam = 3.0
    th1 = math.radians(1.0)
    m3_iso = rs.doppler_moment_analytic(gam, 3.0, distribution="isotropic")
    m3_uni = rs.doppler_moment_analytic(gam, 3.0, distribution="uniform", min_angle_rad=th1)
    m4_iso = rs.doppler_moment_analytic(gam, 4.0, distribution="isotropic")
    m4_uni = rs.doppler_moment_analytic(gam, 4.0, distribution="uniform", min_angle_rad=th1)

    # Exact closed-form check for isotropic <delta^k> = int_0^1 [Gamma(1 - beta*mu)]^-k dmu
    beta = math.sqrt(1.0 - 1.0 / (gam * gam))
    exact_m3_iso = (1.0 / (gam**3 * beta)) * 0.5 * ((1.0 - beta) ** (-2) - 1.0)
    assert np.isclose(m3_iso, exact_m3_iso, rtol=1e-10, atol=0.0)
    assert m3_uni / m3_iso > 3.9
    assert m4_uni / m4_iso > 4.7

    # Monte Carlo cross-check
    th_s = rs.sample_inclination_angle(50000, distribution="isotropic", rng=55)
    d_s = doppler_factor(beta, th_s, receding=False)
    assert np.isclose(np.mean(d_s**3), m3_iso, rtol=0.03, atol=0.0)


def test_transform_log_sed_exact_powerlaw_and_bounds() -> None:
    freq = np.logspace(10, 26, 200)
    alpha = 0.7  # S(nu) = S0 * (nu / 1e15)^(-alpha)
    sed = 1e-13 * (freq / 1e15) ** (-alpha)
    tgt = np.logspace(12, 24, 50)
    out = rs.transform_log_sed(
        freq, sed, tgt, frequency_ratio=2.5, amplitude_ratio=4.0, bounds="raise"
    )
    expected = 4.0 * 1e-13 * ((tgt / 2.5) / 1e15) ** (-alpha)
    assert np.allclose(out, expected, rtol=1e-12, atol=0.0)

    with pytest.raises(ValueError):
        rs.transform_log_sed(
            freq,
            sed,
            np.array([1e9, 1e15]),
            frequency_ratio=1.0,
            amplitude_ratio=1.0,
            bounds="raise",
        )
    out_zero = rs.transform_log_sed(
        freq, sed, np.array([1e9, 1e15]), frequency_ratio=1.0, amplitude_ratio=1.0, bounds="zero"
    )
    assert out_zero[0] == 0.0 and np.isclose(out_zero[1], 1e-13, rtol=1e-12, atol=0.0)


def test_boost_two_sided_jet_sed_identities_and_geometry() -> None:
    freq = np.logspace(8, 28, 300)
    sed = 1e-13 * (freq / 1e18) ** 0.2 * np.exp(-freq / 1e26)
    tgt = np.logspace(12, 24, 60)
    th_ref = math.radians(51.0)
    d_ref = 1.06
    gam = 2.5

    # Exact identity at reference source (both one-sided and two-sided)
    for cj in (False, True):
        for geom in ("continuous", "moving_blob"):
            s_id = rs.boost_two_sided_jet_sed(
                freq,
                sed,
                tgt,
                gamma_bulk=gam,
                viewing_angle_rad=th_ref,
                ref_viewing_angle_rad=th_ref,
                distance_kpc=d_ref,
                ref_distance_kpc=d_ref,
                geometry=geom,
                include_counterjet=cj,
                bounds="zero",
            )
            ref_tgt = rs.transform_log_sed(
                freq, sed, tgt, frequency_ratio=1.0, amplitude_ratio=1.0, bounds="zero"
            )
            tol = 1e-5 if cj else 1e-12
            assert np.allclose(s_id, ref_tgt, rtol=tol, atol=0.0)

    # Exact d^-2 scaling and continuous (delta^3) vs moving_blob (delta^4) ratio on flat SED
    flat_sed = np.full_like(freq, 1e-13)
    th_small = math.radians(10.0)
    beta = float(beta_from_gamma(gam))
    d_rat = float(doppler_factor(beta, th_small) / doppler_factor(beta, th_ref))
    s_cont = rs.boost_two_sided_jet_sed(
        freq,
        flat_sed,
        tgt,
        gamma_bulk=gam,
        viewing_angle_rad=th_small,
        ref_viewing_angle_rad=th_ref,
        distance_kpc=2.0 * d_ref,
        ref_distance_kpc=d_ref,
        geometry="continuous",
        include_counterjet=False,
    )
    s_blob = rs.boost_two_sided_jet_sed(
        freq,
        flat_sed,
        tgt,
        gamma_bulk=gam,
        viewing_angle_rad=th_small,
        ref_viewing_angle_rad=th_ref,
        distance_kpc=2.0 * d_ref,
        ref_distance_kpc=d_ref,
        geometry="moving_blob",
        include_counterjet=False,
    )
    assert np.allclose(s_cont, 0.25 * (d_rat**3) * 1e-13, rtol=1e-12, atol=0.0)
    assert np.allclose(s_blob / s_cont, d_rat, rtol=1e-12, atol=0.0)


def test_boost_two_sided_curved_spectrum_forward_inverse_forward() -> None:
    """Verify exact two-sided recursion on a strongly curved spectrum at non-ref angles."""
    x = np.geomspace(1e-3, 1e3, 4001)

    def _single_a(xv: np.ndarray) -> np.ndarray:
        return (xv**3 / (1.0 + xv**3)) * np.exp(-np.sqrt(xv))

    th_ref = math.radians(51.0)
    for gam in (1.8, 3.0):
        beta = float(beta_from_gamma(gam))
        dp_ref = float(doppler_factor(beta, th_ref, receding=False))
        dm_ref = float(doppler_factor(beta, th_ref, receding=True))
        q_ref = dm_ref / dp_ref
        s_ref_exact = _single_a(x) + (q_ref**3) * _single_a(x / q_ref)

        for th_deg in (10.0, 51.0):
            th_t = math.radians(th_deg)
            dp_t = float(doppler_factor(beta, th_t, receding=False))
            dm_t = float(doppler_factor(beta, th_t, receding=True))
            f_sc = 0.5
            rp = dp_t / dp_ref
            rm = dm_t / dp_ref
            xq = np.array([0.3, 1.0, 5.0])
            expected = (rp**3) * _single_a(xq / (f_sc * rp)) + (rm**3) * _single_a(xq / (f_sc * rm))
            got = rs.boost_two_sided_jet_sed(
                x,
                s_ref_exact,
                xq,
                gamma_bulk=gam,
                viewing_angle_rad=th_t,
                ref_viewing_angle_rad=th_ref,
                distance_kpc=1.0,
                ref_distance_kpc=1.0,
                geometry="continuous",
                frequency_scale=f_sc,
                include_counterjet=True,
                template_frame="two_sided",
                bounds="zero",
            )
            assert np.allclose(got, expected, rtol=2e-3, atol=0.0)

            got_direct = rs.boost_two_sided_jet_sed(
                x,
                _single_a(x),
                xq,
                gamma_bulk=gam,
                viewing_angle_rad=th_t,
                ref_viewing_angle_rad=th_ref,
                distance_kpc=1.0,
                ref_distance_kpc=1.0,
                geometry="continuous",
                frequency_scale=f_sc,
                include_counterjet=True,
                template_frame="single_jet",
                bounds="zero",
            )
            assert np.allclose(got_direct, expected, rtol=1e-4, atol=0.0)


def test_boost_two_sided_near_90_deg_continuity() -> None:
    """Verify near-90 deg (q -> 1) sub-grid implicit recursion never fails or clips."""
    x = np.geomspace(1e-5, 1e2, 2001)
    a_true = np.exp(-x)
    gam = 1.8
    beta = float(beta_from_gamma(gam))
    th_ref = math.radians(89.9999)
    dp_ref = float(doppler_factor(beta, th_ref, receding=False))
    dm_ref = float(doppler_factor(beta, th_ref, receding=True))
    q_ref = dm_ref / dp_ref
    s_ref = a_true + (q_ref**3) * np.exp(-x / q_ref)

    xq = np.geomspace(1e-4, 10.0, 40)
    got_self = rs.boost_two_sided_jet_sed(
        x,
        s_ref,
        xq,
        gamma_bulk=gam,
        viewing_angle_rad=th_ref,
        ref_viewing_angle_rad=th_ref,
        distance_kpc=1.0,
        ref_distance_kpc=1.0,
        geometry="continuous",
        include_counterjet=True,
        template_frame="two_sided",
        bounds="zero",
    )
    expected_self = np.exp(-xq) + (q_ref**3) * np.exp(-xq / q_ref)
    assert np.allclose(got_self, expected_self, rtol=1e-4, atol=0.0)

    # Also test shifting to theta = 20 deg from near-90 deg reference
    th_t = math.radians(20.0)
    dp_t = float(doppler_factor(beta, th_t, receding=False))
    dm_t = float(doppler_factor(beta, th_t, receding=True))
    rp, rm = dp_t / dp_ref, dm_t / dp_ref
    expected_20 = (rp**3) * np.exp(-xq / rp) + (rm**3) * np.exp(-xq / rm)
    got_20 = rs.boost_two_sided_jet_sed(
        x,
        s_ref,
        xq,
        gamma_bulk=gam,
        viewing_angle_rad=th_t,
        ref_viewing_angle_rad=th_ref,
        distance_kpc=1.0,
        ref_distance_kpc=1.0,
        geometry="continuous",
        include_counterjet=True,
        template_frame="two_sided",
        bounds="zero",
    )
    assert np.allclose(got_20, expected_20, rtol=2e-3, atol=0.0)


def test_boost_two_sided_240_node_active_band_identity() -> None:
    """Verify two-sided reference identity on a realistic 240-node broadband SED grid."""
    freq = np.geomspace(1e7, 1e29, 240)
    # Realistic smooth synchrotron + gamma-ray template spanning 22 decades
    syn = 1e-13 * np.power(freq / 1e14, 0.15) * np.exp(-freq / 1e20)
    gam_comp = 1e-17 * np.power(freq / 1e24, -0.07) * np.exp(-freq / 1e27)
    sed = syn + gam_comp
    th_ref = math.radians(51.0)
    got = rs.boost_two_sided_jet_sed(
        freq,
        sed,
        freq,
        gamma_bulk=1.8,
        viewing_angle_rad=th_ref,
        ref_viewing_angle_rad=th_ref,
        distance_kpc=1.06,
        ref_distance_kpc=1.06,
        geometry="continuous",
        include_counterjet=True,
        template_frame="two_sided",
        bounds="zero",
    )
    active = (freq >= 1e8) & (freq <= 3e27) & (sed > 1e-24)
    rel_err = np.max(np.abs(got[active] - sed[active]) / sed[active])
    assert rel_err < 1e-3


def test_relativistic_spectra_validation() -> None:
    with pytest.raises(ValueError):
        rs.doppler_moment_analytic(0.9, 3.0)
    with pytest.raises(ValueError):
        rs.sample_inclination_angle(10, distribution="bad")
    with pytest.raises(ValueError):
        rs.boost_two_sided_jet_sed(
            np.logspace(10, 20, 10),
            np.ones(10),
            np.logspace(12, 18, 5),
            gamma_bulk=2.0,
            viewing_angle_rad=0.5,
            ref_viewing_angle_rad=0.5,
            distance_kpc=1.0,
            ref_distance_kpc=1.0,
            geometry="invalid",
        )
