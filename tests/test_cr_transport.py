"""Unit tests for astrolab.cr_transport (thin-disk halo transport in Hankel space)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import j0, j1

from astrolab import cr_transport as ct
from astrolab.cr_kinematics import KPC_TO_CM


def test_escape_rate_limits_and_continuity() -> None:
    """2 D k coth(kH) -> 2D/H at k = 0, -> 2 D k for kH >> 1, smooth across the series switch."""
    d, h = 3e28, 5.0 * KPC_TO_CM
    np.testing.assert_allclose(ct.thin_disk_escape_rate(d, 0.0, h), 2 * d / h, rtol=1e-15)
    k_big = 100.0 / h
    np.testing.assert_allclose(ct.thin_disk_escape_rate(d, k_big, h), 2 * d * k_big, rtol=1e-12)
    k_edge = np.array([1e-4 * (1 - 1e-9), 1e-4 * (1 + 1e-9)]) / h
    vals = ct.thin_disk_escape_rate(d, k_edge, h)
    np.testing.assert_allclose(vals[0], vals[1], rtol=1e-12)
    grid = ct.thin_disk_escape_rate(np.array([1e28, 2e28]), np.array([[0.0], [1e-22]]), h)
    assert grid.shape == (2, 2)


def test_uniform_disk_transform_on_axis() -> None:
    """int_0^R r' J0(k r') dr' = R J1(kR)/k and -> R^2/2 at k = 0."""
    radius = 20.0
    r = np.linspace(0.0, radius, 20001)
    k = np.array([0.0, 0.1, 0.5, 2.0, 7.0])
    s = ct.axisymmetric_source_transform(r, np.ones_like(r), k, 0.0)
    expected = np.where(k > 0, radius * j1(k * radius) / np.where(k > 0, k, 1.0), radius**2 / 2)
    np.testing.assert_allclose(s, expected, rtol=1e-5, atol=1e-6 * radius**2)
    printed = ct.axisymmetric_source_transform(r, np.ones_like(r), k, 0.0, "printed_difference")
    np.testing.assert_allclose(printed, s, rtol=1e-12)  # kernels coincide on axis


def test_azimuthal_kernel_matches_direct_angular_average() -> None:
    """J0(kr)J0(kr') equals the brute-force azimuthal mean of J0(k |x - x'|) off axis."""
    r_obs = 8.5
    r = np.linspace(0.0, 20.0, 1601)
    nu = 14.0 * np.exp(-((r - 4.675) ** 2) / 9.0)
    phi = np.linspace(0.0, 2 * np.pi, 1024, endpoint=False)
    for k in (0.3, 1.7):
        dist = np.sqrt(r_obs**2 + r[:, None] ** 2 - 2 * r_obs * r[:, None] * np.cos(phi))
        radial = r * nu * j0(k * dist).mean(axis=1)
        direct = np.trapezoid(radial, r)
        s = ct.axisymmetric_source_transform(r, nu, np.array([k]), r_obs)[0]
        np.testing.assert_allclose(s, direct, rtol=1e-9, atol=1e-10)


def test_printed_kernel_uv_limit() -> None:
    """Off axis the printed J0[k(r - r')] kernel gives k S(k) -> 2 r nu(r)."""
    r_obs = 8.5
    r = np.linspace(0.0, 20.0, 16001)  # node at r_obs, ~25 nodes per period at k = 64
    nu = 14.0 * np.exp(-((r - 4.675) ** 2) / 9.0)
    k = np.array([64.0])
    ks_printed = k * ct.axisymmetric_source_transform(r, nu, k, r_obs, "printed_difference")
    limit = 2 * r_obs * 14.0 * np.exp(-((r_obs - 4.675) ** 2) / 9.0)
    np.testing.assert_allclose(limit, 46.83570, rtol=1e-6)
    np.testing.assert_allclose(ks_printed, 46.83461, rtol=5e-5)  # survey quadrature at k=64
    ks_exact = k * ct.axisymmetric_source_transform(r, nu, k, r_obs)
    assert abs(ks_exact[0]) < 1e-3


def _gaussian_density_quad(w, r_obs, d, h_kpc, loss, q_rate):
    """Semi-analytic N for nu = exp(-r^2/w^2) kpc^-2: S(k) = J0(k r_obs) w^2/2 e^{-k^2 w^2/4}."""

    def integrand(k):
        disk = ct.thin_disk_escape_rate(d, k / KPC_TO_CM, h_kpc * KPC_TO_CM) + loss
        return k * j0(k * r_obs) * 0.5 * w**2 * np.exp(-0.25 * (k * w) ** 2) / disk

    return (
        q_rate
        * quad(integrand, 0.0, 12.0 / w, limit=400, epsabs=0, epsrel=1e-12)[0]
        / (KPC_TO_CM**2)
    )


def test_solver_matches_semi_analytic_gaussian_source() -> None:
    """Loss-only solver equals 1-D quadrature over the analytic Gaussian Hankel transform."""
    w, h_kpc, d, loss = 3.0, 5.0, np.array([1e28, 1e30]), 3e6
    r = np.linspace(0.0, 30.0, 6001)
    k = (12.0 / w) * np.linspace(0.0, 1.0, 2001) ** 2
    p = np.array([1.0, 10.0])
    for r_obs in (0.0, 5.0):
        n = ct.solve_thin_disk_density(
            r, np.exp(-(r**2) / w**2), k, r_obs, p, np.full(2, 2.0), d, h_kpc, loss, 0.0, 4.5
        )
        expected = [_gaussian_density_quad(w, r_obs, di, h_kpc, loss, 2.0) for di in d]
        np.testing.assert_allclose(n, expected, rtol=1e-5)


@pytest.mark.parametrize("r_obs", [0.0, 8.5])
def test_infinite_uniform_sheet_limit(r_obs: float) -> None:
    """Uniform sheet, no losses: N(0) = Q_area H / (2 D) with Q_area = nu Q / kpc^2 (cgs)."""
    radius, h_kpc, d, nu, q_rate = 60.0, 2.0, 2e29, 3.0, 5.0
    r = np.linspace(0.0, radius, 6001)
    k = 40.0 * np.linspace(0.0, 1.0, 4001) ** 2
    p = np.array([1.0, 2.0])
    n = ct.solve_thin_disk_density(
        r, np.full_like(r, nu), k, r_obs, p, np.full(2, q_rate), d, h_kpc, 0.0, 0.0, 4.5
    )
    expected = (nu / KPC_TO_CM**2) * q_rate * (h_kpc * KPC_TO_CM) / (2 * d)
    np.testing.assert_allclose(n, expected, rtol=1e-3)


def test_reacceleration_zeta_zero_and_constant_loss_power_law() -> None:
    """zeta = 0 returns Q; constant L with a power law Q matches the closed form exactly."""
    p = np.logspace(np.log10(0.4), 4, 300)
    q = p**-2.2
    loss = np.full((3, p.size), 2e7)
    np.testing.assert_array_equal(ct.reacceleration_source_term(p, q, loss, 0.0, 4.5)[1], q)
    zeta, s = 1e7, 4.5
    alpha = zeta * s / 2e7
    x, x0, g = np.log(p), np.log(p[0]), s - alpha - 2.2
    history = alpha * np.exp((alpha - s) * x) * (np.exp(g * x) - np.exp(g * x0)) / g
    got = ct.reacceleration_source_term(p, q, loss, zeta, s)
    np.testing.assert_allclose(got[2], q + history, rtol=1e-11)


def test_reacceleration_matches_nested_quadrature() -> None:
    """The O(N_p) recurrence agrees with direct nested scipy quadrature on a trial spectrum."""
    zeta, s, p0, p1, delta = 1.0e7, 4.5, 0.44458, 3.0, 0.33

    def loss_fn(u):
        return 1.2 * zeta * (1.0 + (u / p1) ** delta)

    def q_fn(u):
        return u**-2.25 * np.exp(-u / 300.0)

    def direct(p):
        def inner(lp):
            return quad(lambda lu: 1.0 / loss_fn(np.exp(lu)), lp, np.log(p), epsrel=1e-12)[0]

        def outer(lp):
            u = np.exp(lp)
            return (u / p) ** s * q_fn(u) * zeta * s / loss_fn(u) * np.exp(zeta * s * inner(lp))

        return q_fn(p) + quad(outer, np.log(p0), np.log(p), limit=200, epsrel=1e-10)[0]

    p = np.logspace(np.log10(p0), 3, 700)
    got = ct.reacceleration_source_term(p, q_fn(p), loss_fn(p)[None, :], zeta, s)[0]
    for target in (1.0, 10.0, 100.0, 900.0):
        i = int(np.argmin(np.abs(p - target)))
        np.testing.assert_allclose(got[i], direct(p[i]), rtol=1e-3)


def test_solver_linearity_and_validation() -> None:
    """Doubling Q doubles N exactly; malformed grids and kernels raise."""
    r = np.linspace(0.0, 20.0, 201)
    nu = np.exp(-((r - 4.675) ** 2) / 9.0)
    k = np.linspace(0.0, 10.0, 129)
    p = np.logspace(-0.3, 3, 64)
    q = p**-2.2
    d = 1e28 * p**0.33
    args = (d, 5.0, 1e6, 1.04e7, 4.5)
    n1 = ct.solve_thin_disk_density(r, nu, k, 8.5, p, q, *args)
    n2 = ct.solve_thin_disk_density(r, nu, k, 8.5, p, 2.0 * q, *args)
    np.testing.assert_allclose(n2, 2.0 * n1, rtol=1e-13)
    stacked = ct.solve_thin_disk_density(r, nu, k, 8.5, p, np.stack([q, 3 * q]), *args)
    np.testing.assert_allclose(stacked[1], 3.0 * n1, rtol=1e-13)
    with pytest.raises(ValueError):
        ct.solve_thin_disk_density(r, nu, k + 0.1, 8.5, p, q, *args)
    with pytest.raises(ValueError):
        ct.axisymmetric_source_transform(r, nu, k, 8.5, kernel="difference")
    with pytest.raises(ValueError):
        ct.reacceleration_source_term(p, q, np.full((1, p.size), 1e6), 1e7, 4.5)
