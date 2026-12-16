"""Unit tests for astrolab.spherical_projection."""

from __future__ import annotations

import math

import numpy as np
import pytest

from astrolab.cr_diffusion_3d import PC_TO_CM, YEAR_TO_S, continuous_shell_density
from astrolab.spherical_projection import (
    inverse_r_shell_projection,
    project_spherical_emissivity,
    projected_containment_radius,
    projected_enclosed_flux,
    projected_luminosity_quadrature,
    uniform_shell_projection,
)


def test_uniform_shell_projection_and_limb_brightening() -> None:
    r1 = 30.0 * PC_TO_CM
    r2 = 60.0 * PC_TO_CM
    b = np.array([0.0, 0.5 * r1, r1, 1.5 * r1, 0.99 * r2, r2, 1.2 * r2])

    num = project_spherical_emissivity(
        b, lambda r: np.ones_like(r), r2, r_min_cm=r1, n_per_segment=32, per_steradian=True
    )
    ana = uniform_shell_projection(b, r1, r2, emissivity=1.0, per_steradian=True)
    assert np.allclose(num, ana, rtol=1.0e-12, atol=1.0e-15)
    assert num[-2] == 0.0 and num[-1] == 0.0

    limb_ratio = float(num[2] / num[0])
    assert math.isclose(limb_ratio, math.sqrt(3.0), rel_tol=1.0e-12)


def test_inverse_r_steady_shell_projection() -> None:
    r1 = 30.0 * PC_TO_CM
    r2 = 60.0 * PC_TO_CM
    b = np.array([0.0, 0.25 * r1, 0.8 * r1, r1, 1.4 * r1, 0.999 * r2, r2, 1.5 * r2])

    num = project_spherical_emissivity(
        b, lambda r: r1 / r, r2, r_min_cm=r1, n_per_segment=64, per_steradian=True
    )
    ana = inverse_r_shell_projection(b, r1, r2, scale_cm=r1, per_steradian=True)
    assert np.allclose(num, ana, rtol=1.0e-11, atol=1.0e-15)

    expected_ratio = math.acosh(2.0) / math.log(2.0)
    assert math.isclose(float(num[3] / num[0]), expected_ratio, rel_tol=1.0e-11)


def test_2d_to_3d_flux_closure_and_thin_shell_convergence() -> None:
    r1 = 30.0 * PC_TO_CM
    r2 = 60.0 * PC_TO_CM
    gl_x, gl_w = np.polynomial.legendre.leggauss(96)
    half = 0.5 * (r2 - r1)
    mid = 0.5 * (r2 + r1)
    r_nodes = mid + half * gl_x
    w_nodes = half * gl_w

    l_3d_u = (4.0 / 3.0) * math.pi * (r2**3 - r1**3)
    l_2d_u = projected_luminosity_quadrature(
        lambda r: np.ones_like(r), r2, r_min_cm=r1, n_b=48, n_z=32
    )
    assert math.isclose(l_2d_u, l_3d_u, rel_tol=1.0e-13)

    l_3d_inv = 2.0 * math.pi * r1 * (r2**2 - r1**2)
    l_2d_inv = projected_luminosity_quadrature(lambda r: r1 / r, r2, r_min_cm=r1, n_b=64, n_z=64)
    assert math.isclose(l_2d_inv, l_3d_inv, rel_tol=1.0e-12)

    d_val = 1.0e28 / 3.0
    t_val = 1.0e6 * YEAR_TO_S

    def q_diff(r):
        return continuous_shell_density(r, r1, d_val, t_val)

    l_3d_d = float(np.dot(4.0 * math.pi * r_nodes * r_nodes * q_diff(r_nodes), w_nodes))
    l_2d_d = projected_luminosity_quadrature(q_diff, r2, r_min_cm=r1, n_b=64, n_z=64)
    assert math.isclose(l_2d_d, l_3d_d, rel_tol=1.0e-12)

    # Ultra-thin shell quadrature-order convergence (Delta R / R_1 = 1e-6)
    l_3d_thin = (4.0 / 3.0) * math.pi * ((1.0 + 1.0e-6) ** 3 - 1.0)
    err_64 = (
        abs(
            projected_luminosity_quadrature(
                lambda r: np.ones_like(r), 1.0 + 1.0e-6, r_min_cm=1.0, n_b=64, n_z=32
            )
            - l_3d_thin
        )
        / l_3d_thin
    )
    err_128 = (
        abs(
            projected_luminosity_quadrature(
                lambda r: np.ones_like(r), 1.0 + 1.0e-6, r_min_cm=1.0, n_b=128, n_z=32
            )
            - l_3d_thin
        )
        / l_3d_thin
    )
    assert err_128 < err_64 * 1.0e-2
    assert err_128 < 1.0e-8


def test_enclosed_flux_and_exact_containment_radius() -> None:
    # Exact cubic inverse for constant brightness on sparse & annular grids
    for grid, expected in [
        ([0.0, 1.0], 0.5),
        ([0.0, 0.01, 1.0], 0.5),
        ([1.0, 2.0], math.sqrt(1.0 + 0.25 * 3.0)),
    ]:
        got = projected_containment_radius(grid, np.ones(len(grid)), fraction=0.25)
        assert math.isclose(got, expected, rel_tol=1.0e-13)

    # Zero-brightness plateau & linearly falling cell to zero
    b_plat = np.array([0.0, 1.0, 2.0, 3.0])
    i_plat = np.array([0.0, 0.0, 1.0, 0.0])
    r_mid = projected_containment_radius(b_plat, i_plat, fraction=0.5)
    assert 1.0 < r_mid < 3.0
    # Verify exact flux inversion consistency
    cum = projected_enclosed_flux(b_plat, i_plat, per_steradian=False)
    assert cum[1] == 0.0 and cum[-1] > 0.0

    # 2D circular Gaussian: fraction = 1 - exp(-0.5) => R_f == sigma
    sigma = 17.5
    b = np.linspace(0.0, 8.0 * sigma, 2001)
    sb = np.exp(-0.5 * (b / sigma) ** 2)
    frac_1sig = 1.0 - math.exp(-0.5)
    r39 = projected_containment_radius(b, sb, fraction=frac_1sig)
    assert math.isclose(r39, sigma, rel_tol=1.0e-5)

    cum_g = projected_enclosed_flux(b, sb, per_steradian=False)
    assert math.isclose(float(cum_g[-1]), 2.0 * math.pi * sigma * sigma, rel_tol=1.0e-5)


def test_input_validation_and_negative_emissivity_guard() -> None:
    with pytest.raises(ValueError):
        project_spherical_emissivity(-1.0, lambda r: r, 10.0)
    with pytest.raises(ValueError):
        project_spherical_emissivity(0.0, lambda r: -r, 10.0)
    # Explicit signed projection succeeds when allow_negative=True
    signed = float(project_spherical_emissivity(0.0, lambda r: -r, 1.0, allow_negative=True))
    assert signed < 0.0
    with pytest.raises(ValueError):
        project_spherical_emissivity(
            0.0, lambda r: np.ones_like(r), 10.0, split_radii_cm=[math.nan]
        )
    with pytest.raises(ValueError):
        project_spherical_emissivity(0.0, lambda r: np.ones_like(r), 10.0, split_radii_cm=[-1.0])
    with pytest.raises(ValueError):
        uniform_shell_projection(0.0, 20.0, 10.0)
    with pytest.raises(ValueError):
        inverse_r_shell_projection(0.0, 0.0, 10.0)
    with pytest.raises(ValueError):
        projected_containment_radius(np.array([0.0, 1.0]), np.array([1.0, 1.0]), fraction=1.0)
    with pytest.raises(ValueError):
        projected_enclosed_flux(np.array([0.0, 2.0, 1.0]), np.array([1.0, 1.0, 1.0]))
