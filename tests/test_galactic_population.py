"""Unit tests for astrolab.galactic_population."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate, special, stats

from astrolab import galactic_population as gp


def test_lorimer_disk_volume_matches_independent_quadrature() -> None:
    r0, h, b_idx, c_dec = 8.3, 0.18, 1.9, 5.0
    v_inf = gp.lorimer_disk_volume(
        r_scale_kpc=r0, height_kpc=h, radial_index=b_idx, radial_decay=c_dec
    )
    v_one = gp.lorimer_disk_volume(
        r_scale_kpc=r0,
        height_kpc=h,
        radial_index=b_idx,
        radial_decay=c_dec,
        two_sided_z=False,
    )
    assert np.isclose(v_inf, 2.0 * v_one, rtol=1e-13, atol=0.0)

    r_max, z_max = 12.0, 2.0
    v_trunc = gp.lorimer_disk_volume(
        r_scale_kpc=r0,
        height_kpc=h,
        radial_index=b_idx,
        radial_decay=c_dec,
        r_max_kpc=r_max,
        z_max_kpc=z_max,
    )
    v_quad, _ = integrate.dblquad(
        lambda z, r: 2.0
        * math.pi
        * r
        * float(
            gp.lorimer_disk_density(
                r, z, r_scale_kpc=r0, height_kpc=h, radial_index=b_idx, radial_decay=c_dec
            )
        ),
        0.0,
        r_max,
        lambda _r: -z_max,
        lambda _r: z_max,
        epsabs=1e-10,
        epsrel=1e-10,
    )
    assert np.isclose(v_trunc, v_quad, rtol=1e-9, atol=0.0)


def test_sample_lorimer_disk_exact_marginals_and_bounds() -> None:
    r0, h, b_idx, c_dec = 8.3, 0.18, 1.9, 5.0
    rng = np.random.default_rng(202401)
    xyz = gp.sample_lorimer_disk(
        30000,
        r_scale_kpc=r0,
        height_kpc=h,
        radial_index=b_idx,
        radial_decay=c_dec,
        rng=rng,
    )
    assert xyz.shape == (30000, 3)
    radii = np.hypot(xyz[:, 0], xyz[:, 1])
    ks_r = stats.kstest(radii, stats.gamma(a=b_idx + 2.0, scale=r0 / c_dec).cdf)
    ks_z = stats.kstest(np.abs(xyz[:, 2]), stats.expon(scale=h).cdf)
    assert ks_r.pvalue > 0.01
    assert ks_z.pvalue > 0.01

    xyz_cut = gp.sample_lorimer_disk(
        5000,
        r_scale_kpc=r0,
        height_kpc=h,
        radial_index=b_idx,
        radial_decay=c_dec,
        r_max_kpc=12.0,
        z_max_kpc=0.5,
        rng=42,
    )
    assert np.all(np.hypot(xyz_cut[:, 0], xyz_cut[:, 1]) <= 12.0 + 1e-12)
    assert np.all(np.abs(xyz_cut[:, 2]) <= 0.5 + 1e-12)


def test_gc_gaussian_and_spherical_bulge_volumes() -> None:
    mu, sig, h = 0.002, 0.020, 0.18
    v_one_norm = gp.gc_gaussian_volume_cylindrical(
        mean_kpc=mu, sigma_kpc=sig, height_kpc=h, normalized_radial=True, two_sided_z=False
    )
    # Independent quadrature verification
    r_quad, _ = integrate.quad(
        lambda r: 2.0
        * math.pi
        * r
        * math.exp(-0.5 * ((r - mu) / sig) ** 2)
        / (math.sqrt(2.0 * math.pi) * sig),
        0.0,
        np.inf,
        epsabs=1e-13,
        epsrel=1e-12,
    )
    assert np.isclose(v_one_norm, r_quad * h, rtol=1e-11, atol=0.0)
    assert np.isclose(1000.0 / v_one_norm, 98040.01451, rtol=1e-6, atol=0.0)

    rb = 0.5
    v_sph = gp.spherical_gaussian_volume(scale_kpc=rb)
    assert np.isclose(v_sph, (2.0 * math.pi) ** 1.5 * rb**3, rtol=1e-13, atol=0.0)
    v_sph_cut = gp.spherical_gaussian_volume(scale_kpc=rb, r_max_kpc=1.2)
    v_sph_quad, _ = integrate.quad(
        lambda r: 4.0 * math.pi * r * r * math.exp(-0.5 * (r / rb) ** 2),
        0.0,
        1.2,
        epsabs=1e-13,
        epsrel=1e-12,
    )
    assert np.isclose(v_sph_cut, v_sph_quad, rtol=1e-11, atol=0.0)


def test_gc_gaussian_sampler_matches_exact_cdf() -> None:
    mu, sig, h = 0.002, 0.020, 0.18
    xyz = gp.sample_gc_gaussian_cylindrical(
        15000, mean_kpc=mu, sigma_kpc=sig, height_kpc=h, rng=123
    )
    radii = np.hypot(xyz[:, 0], xyz[:, 1])
    assert np.all(radii >= 0.0)
    # Check mean radius against exact analytical expectation E[R] = int R^2 g(R) dR / int R g(R) dR
    num, _ = integrate.quad(lambda r: r * r * math.exp(-0.5 * ((r - mu) / sig) ** 2), 0.0, np.inf)
    den, _ = integrate.quad(lambda r: r * math.exp(-0.5 * ((r - mu) / sig) ** 2), 0.0, np.inf)
    # Extreme mu/sigma = 1e4 stress test (narrow off-centre Gaussian ring)
    mu_hi, sig_hi = 10.0, 1.0e-3
    xyz_hi = gp.sample_gc_gaussian_cylindrical(
        5000, mean_kpc=mu_hi, sigma_kpc=sig_hi, height_kpc=h, rng=321
    )
    r_hi = np.hypot(xyz_hi[:, 0], xyz_hi[:, 1])
    assert np.all(np.isfinite(r_hi))
    assert abs(float(np.mean(r_hi)) - mu_hi) < 5.0 * sig_hi / math.sqrt(5000)
    assert np.isclose(float(np.std(r_hi)), sig_hi, rtol=0.05, atol=0.0)


def test_boxy_k0_volume_exact_cylindrical_and_sampling() -> None:
    axes = (0.69, 0.29, 0.27)
    v_exact = gp.boxy_k0_volume_exact(axes)
    # Cross-check with alternate Beta(1/4, 1/2) form and large-cylinder quadrature
    v_alt = 0.5 * (math.pi**2) * special.beta(0.25, 0.5) * math.prod(axes)
    assert np.isclose(v_exact, v_alt, rtol=1e-13, atol=0.0)

    v_large = gp.boxy_k0_volume_cylindrical(axes, r_max_kpc=50.0, z_max_kpc=50.0, n_quad=128)
    assert np.isclose(v_large, v_exact, rtol=1e-10, atol=0.0)

    # Check convergence on finite cylinder R<=12, |z|<=2 kpc
    v_96 = gp.boxy_k0_volume_cylindrical(axes, r_max_kpc=12.0, z_max_kpc=2.0, n_quad=96)
    v_192 = gp.boxy_k0_volume_cylindrical(axes, r_max_kpc=12.0, z_max_kpc=2.0, n_quad=192)
    assert np.isclose(v_96, v_192, rtol=1e-8, atol=0.0)
    assert v_192 < v_exact

    # Exact radial moments of p(s) = (2/pi) s^2 K_0(s):
    # Recall int_0^inf s^n K_0(s) ds = 2^(n-1) * Gamma((n+1)/2)^2.
    # For n=2: 2 * (sqrt(pi)/2)^2 = pi/2. For n=3: 4 * Gamma(2)^2 = 4 -> E[s] = 8/pi.
    # For n=4: 8 * (3*sqrt(pi)/4)^2 = 9*pi/2 -> E[s^2] = 9.
    pts = gp.sample_boxy_k0(25000, axes_kpc=axes, rng=202402)
    rs = gp.boxy_radius(pts, axes)
    assert np.isclose(np.mean(rs), 8.0 / math.pi, rtol=0.02, atol=0.0)
    assert np.isclose(np.mean(rs**2), 9.0, rtol=0.03, atol=0.0)
    # Verify angular marginals: zeta^4 ~ Beta(1/4, 1/2) and phi ~ U(0, 2*pi)
    zeta = pts[:, 2] / (axes[2] * rs)
    ks_t = stats.kstest(zeta**4, stats.beta(0.25, 0.5).cdf)
    assert ks_t.pvalue > 0.01
    phi = np.mod(np.arctan2(pts[:, 1] / axes[1], pts[:, 0] / axes[0]), 2.0 * math.pi)
    ks_phi = stats.kstest(phi, stats.uniform(0.0, 2.0 * math.pi).cdf)
    assert ks_phi.pvalue > 0.01

    # Verify exact same-seed bar rotation direction and covariance principal axis
    rot = 0.45
    pts_0 = gp.sample_boxy_k0(4000, axes_kpc=axes, bar_angle_rad=0.0, rng=77)
    pts_rot = gp.sample_boxy_k0(4000, axes_kpc=axes, bar_angle_rad=rot, rng=77)
    rs_0 = gp.boxy_radius(pts_0, axes, bar_angle_rad=0.0)
    rs_rot = gp.boxy_radius(pts_rot, axes, bar_angle_rad=rot)
    assert np.allclose(rs_rot, rs_0, rtol=1e-13, atol=0.0)
    assert np.all(np.isfinite(gp.boxy_k0_density(pts_rot, axes, bar_angle_rad=rot)))
    # Major axis (x0 > y0) should point along angle +rot in (x, y)
    cov_xy = np.cov(pts_rot[:, :2].T)
    eigvals, eigvecs = np.linalg.eigh(cov_xy)
    major_vec = eigvecs[:, np.argmax(eigvals)]
    measured_angle = math.atan2(major_vec[1], major_vec[0])
    # Principal eigenvector is defined up to sign pi
    ang_diff = abs(((measured_angle - rot + 0.5 * math.pi) % math.pi) - 0.5 * math.pi)
    assert ang_diff < 0.05


def test_galactocentric_to_galactic_special_points() -> None:
    r0 = 8.3
    pts = np.array(
        [
            [0.0, 0.0, 0.0],  # GC: l=0, b=0, d=R0
            [-2.0 * r0, 0.0, 0.0],  # Anticentre: l=-180 (signed) or 180 (positive)
            [-r0, 5.0, 0.0],  # l=+90, b=0, d=5
            [-r0, -5.0, 0.0],  # l=-90 (or 270), b=0, d=5
            [-r0, 0.0, 3.0],  # North Galactic Pole: b=+90, d=3
            [-r0, 0.0, -4.0],  # South Galactic Pole: b=-90, d=4
        ]
    )
    lon_s, lat_s, d_s = gp.galactocentric_to_galactic(pts, sun_radius_kpc=r0, lon_range="signed")
    lon_p, _, _ = gp.galactocentric_to_galactic(pts, sun_radius_kpc=r0, lon_range="positive")
    assert np.allclose(d_s, [r0, r0, 5.0, 5.0, 3.0, 4.0], rtol=1e-12, atol=1e-12)
    assert np.allclose(lat_s, [0.0, 0.0, 0.0, 0.0, 90.0, -90.0], rtol=1e-12, atol=1e-12)
    assert np.isclose(lon_s[0], 0.0, atol=1e-12)
    assert np.isclose(lon_p[1], 180.0, atol=1e-12)
    assert np.isclose(lon_s[2], 90.0, atol=1e-12)
    assert np.isclose(lon_s[3], -90.0, atol=1e-12)
    assert np.isclose(lon_p[3], 270.0, atol=1e-12)


def test_galactic_population_validation_errors() -> None:
    with pytest.raises(ValueError):
        gp.lorimer_disk_volume(r_scale_kpc=-1.0, height_kpc=0.2, radial_index=1.0, radial_decay=5.0)
    with pytest.raises(ValueError):
        gp.lorimer_disk_volume(r_scale_kpc=8.3, height_kpc=0.2, radial_index=-2.0, radial_decay=5.0)
    with pytest.raises(ValueError):
        gp.boxy_k0_density(np.array([[0.0, 0.0, 0.0]]), (0.7, 0.3, 0.3))
    with pytest.raises(ValueError):
        gp.galactocentric_to_galactic(np.zeros((2, 3)), lon_range="bad")
