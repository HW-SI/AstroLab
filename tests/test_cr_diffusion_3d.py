"""Unit tests for astrolab.cr_diffusion_3d."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad

from astrolab.cr_diffusion_3d import (
    PC_TO_CM,
    YEAR_TO_S,
    _checked_unit_interval,
    _h_kernel,
    _j0_tail,
    _j1_tail,
    bohm_diffusion_coefficient,
    continuous_point_density,
    continuous_shell_density,
    continuous_shell_region_fraction,
    diffusion_break_momentum,
    diffusion_length_cm,
    point_green_density,
    shell_green_density,
    shell_region_fraction,
    uniform_ball_region_fraction,
)


def test_bohm_diffusion_and_break_momentum_roundtrip() -> None:
    d_1pev = float(bohm_diffusion_coefficient(1.0e6, 10.0e-6, ultrarelativistic=True))
    assert math.isclose(d_1pev, 1.0e28 / 3.0, rel_tol=1.0e-12)

    d_1pev_exact = float(bohm_diffusion_coefficient(1.0e6, 10.0e-6, ultrarelativistic=False))
    assert math.isclose(d_1pev_exact, d_1pev, rel_tol=1.0e-11)

    d_nr = float(bohm_diffusion_coefficient(0.5, 10.0e-6, ultrarelativistic=False))
    d_ur = float(bohm_diffusion_coefficient(0.5, 10.0e-6, ultrarelativistic=True))
    assert d_nr < d_ur

    r_30 = 30.0 * PC_TO_CM
    t_1e5 = 1.0e5 * YEAR_TO_S
    pb_gev = float(diffusion_break_momentum(r_30, t_1e5, 10.0e-6, ultrarelativistic=True))
    assert math.isclose(pb_gev / 1.0e6, 0.20366, rel_tol=1.0e-3)

    for ur in (True, False):
        for r_pc in (0.01, 10.0, 30.0, 60.0):
            r_cm = r_pc * PC_TO_CM
            pb = float(diffusion_break_momentum(r_cm, t_1e5, 10.0e-6, ultrarelativistic=ur))
            d_val = float(bohm_diffusion_coefficient(pb, 10.0e-6, ultrarelativistic=ur))
            rd = float(diffusion_length_cm(d_val, t_1e5))
            assert math.isclose(rd, r_cm, rel_tol=1.0e-12)


def test_green_function_conservation_and_second_moment() -> None:
    rd = 25.0 * PC_TO_CM
    r_shell = 30.0 * PC_TO_CM
    gl_x, gl_w = np.polynomial.legendre.leggauss(96)

    def integrate_radial(fn, edges):
        acc = 0.0
        for r0, r1 in zip(edges[:-1], edges[1:]):
            half = 0.5 * (r1 - r0)
            mid = 0.5 * (r1 + r0)
            r = mid + half * gl_x
            acc += float(np.dot(fn(r), half * gl_w))
        return acc

    edges_pt = [0.0, rd, 3.0 * rd, 6.0 * rd, 12.0 * rd]
    norm_pt = integrate_radial(
        lambda r: 4.0 * math.pi * r * r * point_green_density(r, rd), edges_pt
    )
    r2_pt = integrate_radial(
        lambda r: 4.0 * math.pi * (r**4) * point_green_density(r, rd), edges_pt
    )
    assert math.isclose(norm_pt, 1.0, rel_tol=1.0e-13)
    assert math.isclose(r2_pt, 1.5 * rd * rd, rel_tol=1.0e-13)

    edges_sh = [0.0, r_shell, r_shell + rd, r_shell + 4.0 * rd, r_shell + 12.0 * rd]
    norm_sh = integrate_radial(
        lambda r: 4.0 * math.pi * r * r * shell_green_density(r, r_shell, rd), edges_sh
    )
    r2_sh = integrate_radial(
        lambda r: 4.0 * math.pi * (r**4) * shell_green_density(r, r_shell, rd), edges_sh
    )
    assert math.isclose(norm_sh, 1.0, rel_tol=1.0e-13)
    assert math.isclose(r2_sh, r_shell * r_shell + 1.5 * rd * rd, rel_tol=1.0e-13)


def test_tail_kernels_continuity_and_subnormal_support() -> None:
    # Verify smooth continuity across asymptotic switchover and non-zero subnormals at 26.5
    for fn, x_sw in [(_h_kernel, 12.0), (_j0_tail, 11.5), (_j1_tail, 11.5)]:
        v_lo = float(fn(math.nextafter(x_sw, 0.0)))
        v_hi = float(fn(x_sw))
        assert math.isclose(v_lo, v_hi, rel_tol=1.0e-11)

    assert float(_h_kernel(26.5)) > 0.0
    assert float(_j0_tail(26.5)) > 0.0
    assert float(_j1_tail(26.5)) > 0.0


def test_shell_densities_origin_taylor_and_steady_state() -> None:
    a = 30.0 * PC_TO_CM
    d = 3.0e27
    t = 1.0e6 * YEAR_TO_S
    rd = float(diffusion_length_cm(d, t))

    k0 = float(shell_green_density(0.0, a, rd))
    k_tiny = float(shell_green_density(1.0e-12 * a, a, rd))
    k_pt = float(point_green_density(a, rd))
    assert math.isclose(k0, k_pt, rel_tol=1.0e-14)
    assert math.isclose(k_tiny, k0, rel_tol=1.0e-12)

    # Near-origin Taylor expansion sign & continuity across r / min(a, rd) = 1e-5 switch
    for x0 in (1.0, 10.0, 18.0, 26.0, 26.5, 26.7):
        # Dimensionless: a = x0, rd = 1 -> D = 0.25, t = 1
        f0 = float(continuous_shell_density(0.0, x0, 0.25, 1.0))
        f_lo = float(continuous_shell_density(0.99e-5, x0, 0.25, 1.0))
        f_hi = float(continuous_shell_density(1.01e-5, x0, 0.25, 1.0))
        assert f0 > 0.0
        assert f_lo >= f0  # Non-negative O(eps^2) curvature around r=0
        assert math.isclose(f_lo, f_hi, rel_tol=1.0e-6)
        assert math.isclose(f0, f_hi, rel_tol=1.0e-6)

    # Steady-state limit t -> inf tested with atol=0.0 on dimensionless 4 pi D max(r, a) f
    t_huge = 1.0e14 * YEAR_TO_S
    radii = np.array([0.0, 0.5 * a, a, 2.0 * a, 5.0 * a])
    f_ss = continuous_shell_density(radii, a, d, t_huge)
    dimless_ss = 4.0 * math.pi * d * np.maximum(radii, a) * f_ss
    assert np.allclose(dimless_ss, 1.0, rtol=1.0e-3, atol=0.0)

    f_pt = continuous_point_density(np.array([a, 2.0 * a]), d, t_huge)
    dimless_pt = 4.0 * math.pi * d * np.array([a, 2.0 * a]) * f_pt
    assert np.allclose(dimless_pt, 1.0, rtol=1.0e-3, atol=0.0)


def test_three_way_continuous_shell_region_fraction_equivalence() -> None:
    a = 30.0 * PC_TO_CM
    t = 1.0e6 * YEAR_TO_S
    rd_ratios = np.geomspace(1.0e-3, 1.0e3, 19)
    d_vals = ((rd_ratios * a) ** 2) / (4.0 * t)

    for r_min, r_max in [
        (30.0 * PC_TO_CM, 60.0 * PC_TO_CM),
        (30.0 * PC_TO_CM, 40.0 * PC_TO_CM),
        (0.0, 60.0 * PC_TO_CM),
        (15.0 * PC_TO_CM, 45.0 * PC_TO_CM),
        (45.0 * PC_TO_CM, 80.0 * PC_TO_CM),
    ]:
        m_u = continuous_shell_region_fraction(
            r_min, r_max, a, d_vals, t, method="time_u", n_quad=96
        )
        m_r = continuous_shell_region_fraction(
            r_min, r_max, a, d_vals, t, method="radial", n_quad=96
        )
        m_a = continuous_shell_region_fraction(r_min, r_max, a, d_vals, t, method="analytic")
        assert np.allclose(m_u, m_a, rtol=1.0e-10, atol=0.0)
        assert np.allclose(m_r, m_a, rtol=1.0e-10, atol=0.0)


def test_extreme_geometries_thin_shells_and_solid_ball() -> None:
    # Regression suite for extreme R_d/R_1 = 1e-4 .. 1e4 and thin shells Delta R / R_1 = 1e-4
    extreme_cases = [
        (1.0, 2.0, 1.0e4),
        (0.5, 1.5, 1.0e4),
        (1.0, 1.0001, 1.0e4),
        (0.5, 0.5001, 1.0e4),
        (0.0, 0.01, 1.0e4),
        (1.0005, 2.0, 1.0e-4),
    ]
    for r1, r2, rd in extreme_cases:
        d, t = 0.25, rd * rd
        m_a = float(continuous_shell_region_fraction(r1, r2, 1.0, d, t, method="analytic"))
        m_r = float(continuous_shell_region_fraction(r1, r2, 1.0, d, t, method="radial"))
        m_u = float(continuous_shell_region_fraction(r1, r2, 1.0, d, t, method="time_u"))
        assert m_a > 0.0
        assert math.isclose(m_a, m_r, rel_tol=1.0e-10, abs_tol=0.0)
        assert math.isclose(m_u, m_a, rel_tol=1.0e-8, abs_tol=0.0)

    # Interior thin shell in uniform solid ball at tiny R_d -> exact volume ratio r2^3 - r1^3
    m_ball_in = float(uniform_ball_region_fraction(0.5, 0.5001, 1.0, 0.25, 1.0e-8, n_quad=96))
    exact_vol = 0.5001**3 - 0.5**3
    assert math.isclose(m_ball_in, exact_vol, rel_tol=1.0e-10)

    # Small central aperture [0, 0.01] at huge R_d = 1e4 cross-checked against adaptive quad
    m_ball_ctr = float(uniform_ball_region_fraction(0.0, 0.01, 1.0, 0.25, 1.0e8, n_quad=96))
    ref_ctr, _ = quad(
        lambda a: 3.0
        * a
        * a
        * float(continuous_shell_region_fraction(0.0, 0.01, a, 0.25, 1.0e8, method="analytic")),
        0.0,
        1.0,
        points=[0.01],
        epsabs=0.0,
        epsrel=1.0e-11,
    )
    assert math.isclose(m_ball_ctr, ref_ctr, rel_tol=1.0e-8)


def test_asymptotic_regimes_and_solid_ball_contrast() -> None:
    a = 30.0 * PC_TO_CM
    t = 1.0e5 * YEAR_TO_S

    rd_small = 0.05 * a
    d_small = rd_small * rd_small / (4.0 * t)
    m_low = float(continuous_shell_region_fraction(a, 2.0 * a, a, d_small, t, method="analytic"))
    expected_low = 0.5 + rd_small / (3.0 * math.sqrt(math.pi) * a)
    assert math.isclose(m_low, expected_low, rel_tol=1.0e-6)

    r2_thin = 1.005 * a
    rd_1d = np.array([0.05 * a, 0.07 * a])
    d_1d = (rd_1d**2) / (4.0 * t)
    m_1d = continuous_shell_region_fraction(a, r2_thin, a, d_1d, t, method="analytic")
    slope_1d = float(np.log(m_1d[1] / m_1d[0]) / np.log(d_1d[1] / d_1d[0]))
    assert abs(slope_1d - (-0.5)) < 0.04

    rd_3d = np.array([100.0 * a, 200.0 * a])
    d_3d = (rd_3d**2) / (4.0 * t)
    m_3d = continuous_shell_region_fraction(a, 2.0 * a, a, d_3d, t, method="analytic")
    expected_3d = ((2.0 * a) ** 2 - a * a) / (2.0 * d_3d * t)
    assert np.allclose(m_3d, expected_3d, rtol=0.02, atol=0.0)
    slope_3d = float(np.log(m_3d[1] / m_3d[0]) / np.log(d_3d[1] / d_3d[0]))
    assert abs(slope_3d - (-1.0)) < 0.015

    m_imp = shell_region_fraction(a, 2.0 * a, a, rd_3d)
    slope_imp = float(np.log(m_imp[1] / m_imp[0]) / np.log(d_3d[1] / d_3d[0]))
    assert abs(slope_imp - (-1.5)) < 0.02

    m_ball_small = float(uniform_ball_region_fraction(a, 2.0 * a, a, d_small, t, n_quad=64))
    assert m_ball_small < 0.04
    assert m_low > 0.5


def test_input_validation_and_probability_guards() -> None:
    with pytest.raises(ValueError):
        diffusion_length_cm(-1.0, 1.0)
    with pytest.raises(ValueError):
        bohm_diffusion_coefficient(1.0e3, 0.0)
    with pytest.raises(ValueError):
        continuous_point_density(0.0, 1.0e27, 1.0e12)
    with pytest.raises(ValueError):
        shell_region_fraction(60.0, 30.0, 30.0, 10.0)
    with pytest.raises(ValueError):
        continuous_shell_region_fraction(30.0, 60.0, 30.0, 1.0e27, 1.0e12, method="bogus")
    with pytest.raises(ValueError):
        _checked_unit_interval("test", np.array([-1.0e-6]))
    with pytest.raises(ValueError):
        _checked_unit_interval("test", np.array([1.0 + 1.0e-6]))
