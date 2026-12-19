"""Independent unit tests for `astrolab.axisymmetric_geometry`."""

from __future__ import annotations

import numpy as np
import pytest

from astrolab.axisymmetric_geometry import (
    KPC_TO_CM,
    AxisymmetricSurface,
    galactic_ray_direction,
    line_of_sight_average,
    pixel_prism_volume_cm3,
    ray_axisymmetric_intersections,
    ray_cylindrical_coordinates,
)

R_SUN = 8.2


def _cos_psi(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Cosine of the angle between a sightline and the Sun -> Galactic Centre direction."""
    return np.cos(lon) * np.cos(lat)


def test_ray_direction_is_unit_vector_pointing_at_galactic_centre() -> None:
    np.testing.assert_allclose(galactic_ray_direction(0.0, 0.0), [-1.0, 0.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(galactic_ray_direction(0.3, 0.5 * np.pi)[2], 1.0, atol=1e-15)

    rng = np.random.default_rng(11)
    lon = rng.uniform(-np.pi, np.pi, 50)
    lat = rng.uniform(-0.5 * np.pi, 0.5 * np.pi, 50)
    n_hat = galactic_ray_direction(lon, lat)
    assert n_hat.shape == (50, 3)
    np.testing.assert_allclose(np.linalg.norm(n_hat, axis=-1), 1.0, rtol=1e-14)

    # Cylindrical coordinates agree with the explicit Cartesian ray equation
    s = rng.uniform(0.1, 20.0, 50)
    pos = np.array([R_SUN, 0.0, 0.0]) + s[:, None] * n_hat
    r, z = ray_cylindrical_coordinates(s, lon, lat, r_sun_kpc=R_SUN)
    np.testing.assert_allclose(r, np.hypot(pos[:, 0], pos[:, 1]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(z, pos[:, 2], rtol=1e-12, atol=1e-12)

    r_gc, z_gc = ray_cylindrical_coordinates(R_SUN, 0.0, 0.0, r_sun_kpc=R_SUN)
    assert abs(float(r_gc)) < 1e-12 and abs(float(z_gc)) < 1e-12


def test_centred_sphere_chords_and_tangent_match_analytic() -> None:
    radius = 3.0
    surface = AxisymmetricSurface.sphere(radius)
    rng = np.random.default_rng(5)
    lon = rng.uniform(-0.5, 0.5, 400)
    lat = rng.uniform(-0.5, 0.5, 400)
    cos_psi = _cos_psi(lon, lat)
    impact = R_SUN * np.sqrt(1.0 - cos_psi**2)
    inter = ray_axisymmetric_intersections(surface, lon, lat, r_sun_kpc=R_SUN)

    inside = impact < 0.98 * radius
    outside = impact > 1.02 * radius
    assert inside.sum() > 50 and outside.sum() > 50
    assert np.all(inter.hit[inside])
    chord = 2.0 * np.sqrt(radius**2 - impact[inside] ** 2)
    np.testing.assert_allclose(inter.depth_kpc[inside], chord, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(inter.s_mid_kpc[inside], R_SUN * cos_psi[inside], rtol=1e-9)
    np.testing.assert_array_equal(inter.n_segments[inside], 1)

    # Entry and exit points lie on the sphere
    for r_pt, z_pt in (
        (inter.r_enter_kpc, inter.z_enter_kpc),
        (inter.r_exit_kpc, inter.z_exit_kpc),
    ):
        np.testing.assert_allclose(np.hypot(r_pt[inside], z_pt[inside]), radius, rtol=1e-9)

    # Sightlines beyond the tangent angle sin(psi_t) = a / R_sun miss the sphere
    assert not np.any(inter.hit[outside])
    np.testing.assert_array_equal(inter.depth_kpc[outside], 0.0)
    np.testing.assert_array_equal(inter.n_segments[outside], 0)
    assert np.all(np.isnan(inter.s_enter_kpc[outside]))


def test_offcentre_sphere_and_observer_inside_surface() -> None:
    radius, z_c = 2.0, 5.0
    surface = AxisymmetricSurface.sphere(radius, center_z_kpc=z_c)
    rng = np.random.default_rng(8)
    lon = rng.uniform(-0.3, 0.3, 400)
    lat = rng.uniform(0.25, 0.85, 400)
    n_hat = galactic_ray_direction(lon, lat)
    to_centre = np.array([-R_SUN, 0.0, z_c])
    s_closest = n_hat @ to_centre
    impact = np.sqrt(to_centre @ to_centre - s_closest**2)
    inter = ray_axisymmetric_intersections(surface, lon, lat, r_sun_kpc=R_SUN)

    inside = impact < 0.95 * radius
    assert inside.sum() > 30
    assert np.all(inter.hit[inside])
    chord = 2.0 * np.sqrt(radius**2 - impact[inside] ** 2)
    np.testing.assert_allclose(inter.depth_kpc[inside], chord, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(inter.s_mid_kpc[inside], s_closest[inside], rtol=1e-9)
    assert not np.any(inter.hit[impact > 1.05 * radius])

    # Observer inside a large sphere: the path starts at the observer in every direction
    big = 10.0
    surface_big = AxisymmetricSurface.sphere(big)
    lon_all = np.array([0.0, 0.7, np.pi, -2.0, 0.3, 0.3])
    lat_all = np.array([0.0, 0.4, 0.0, -1.0, 0.5 * np.pi, -0.5 * np.pi])
    cos_psi = _cos_psi(lon_all, lat_all)
    s_exit = R_SUN * cos_psi + np.sqrt(big**2 - R_SUN**2 * (1.0 - cos_psi**2))
    inter_big = ray_axisymmetric_intersections(surface_big, lon_all, lat_all, r_sun_kpc=R_SUN)
    assert np.all(inter_big.hit)
    np.testing.assert_array_equal(inter_big.s_enter_kpc, 0.0)
    np.testing.assert_allclose(inter_big.s_exit_kpc, s_exit, rtol=1e-9)
    np.testing.assert_allclose(inter_big.depth_kpc, s_exit, rtol=1e-9)


def test_tabulated_profiles_caps_symmetry_and_interpolation() -> None:
    cylinder = AxisymmetricSurface.from_profiles([0.0, 2.0], [3.0, 3.0])
    assert cylinder.z_min_kpc == -2.0 and cylinder.z_max_kpc == 2.0
    assert cylinder.r_max_kpc == 3.0

    # In-plane chords of a cylinder
    lon = np.array([0.0, 0.1, 0.2])
    inter = ray_axisymmetric_intersections(cylinder, lon, 0.0, r_sun_kpc=R_SUN)
    chord = 2.0 * np.sqrt(9.0 - (R_SUN * np.sin(lon)) ** 2)
    np.testing.assert_allclose(inter.depth_kpc, chord, rtol=1e-9)
    np.testing.assert_allclose(inter.z_enter_kpc, 0.0, atol=1e-12)

    # A rising sightline enters through the side wall and leaves through the flat top cap
    lat = 0.25
    side_entry = (R_SUN - 3.0) / np.cos(lat)
    cap_exit = 2.0 / np.sin(lat)
    capped = ray_axisymmetric_intersections(cylinder, 0.0, lat, r_sun_kpc=R_SUN)
    assert bool(capped.hit)
    np.testing.assert_allclose(capped.s_enter_kpc, side_entry, rtol=1e-9)
    np.testing.assert_allclose(capped.s_exit_kpc, cap_exit, rtol=1e-9)
    np.testing.assert_allclose(capped.z_exit_kpc, 2.0, rtol=1e-9)

    # A mirrored surface gives identical depths at +b and -b
    lats = np.linspace(0.02, 0.3, 9)
    north = ray_axisymmetric_intersections(cylinder, 0.05, lats, r_sun_kpc=R_SUN)
    south = ray_axisymmetric_intersections(cylinder, 0.05, -lats, r_sun_kpc=R_SUN)
    np.testing.assert_allclose(north.depth_kpc, south.depth_kpc, rtol=1e-12)

    # Separate northern and southern profiles, with R = 0 outside the tabulated heights
    lobes = AxisymmetricSurface.from_profiles([0.0, 2.0], [3.0, 3.0], [0.0, 1.0], [1.0, 1.0])
    np.testing.assert_allclose(lobes.radius([1.5, -0.5, -1.5, 2.5]), [3.0, 1.0, 0.0, 0.0])
    assert lobes.z_min_kpc == -1.0 and lobes.r_max_kpc == 3.0

    # Shape-preserving interpolation of a smooth lobe stays accurate and non-negative
    z_nodes = np.linspace(0.0, 6.0, 25)
    lobe = AxisymmetricSurface.from_profiles(z_nodes, 2.0 * np.sin(np.pi * z_nodes / 6.0))
    z_test = np.linspace(0.0, 6.0, 301)
    r_test = lobe.radius(z_test)
    np.testing.assert_allclose(r_test, 2.0 * np.sin(np.pi * z_test / 6.0), atol=5e-3)
    assert np.all(r_test >= 0.0) and np.all(r_test <= 2.0 + 1e-12)

    # Steep-endpoint Beta-teardrop profile with R=0 endpoints stays strictly non-negative
    zg = np.linspace(0.0, 11.8, 250)
    u = zg / 11.8
    rg = 4.1 * (u**0.75) * ((1.0 - u) ** 0.45)
    rg[0] = 0.0
    rg[-1] = 0.0
    teardrop = AxisymmetricSurface.from_profiles(zg, rg)
    assert np.all(teardrop.radius(np.linspace(0.0, 11.8, 2049)) >= 0.0)


def test_line_of_sight_average_is_exact_for_polynomial_fields() -> None:
    radius = 3.0
    surface = AxisymmetricSurface.sphere(radius)
    lon, lat = np.meshgrid(np.linspace(-0.15, 0.15, 7), np.linspace(-0.2, 0.2, 5))
    inter = ray_axisymmetric_intersections(surface, lon, lat, r_sun_kpc=R_SUN)
    assert np.all(inter.hit)
    s_mid, depth = inter.s_mid_kpc, inter.depth_kpc
    cos_b, cos_l = np.cos(lat), np.cos(lon)

    expected_z = s_mid * np.sin(lat)
    expected_r2 = (
        R_SUN**2 - 2.0 * R_SUN * cos_b * cos_l * s_mid + cos_b**2 * (s_mid**2 + depth**2 / 12.0)
    )

    ones, _ = line_of_sight_average(lambda r, z: np.ones_like(r), surface, lon, lat)
    np.testing.assert_allclose(ones, 1.0, rtol=1e-13)
    mean_z, _ = line_of_sight_average(lambda r, z: z, surface, lon, lat, intersections=inter)
    np.testing.assert_allclose(mean_z, expected_z, rtol=1e-9, atol=1e-9)
    mean_r2, _ = line_of_sight_average(lambda r, z: r * r, surface, lon, lat, n_nodes=4)
    np.testing.assert_allclose(mean_r2, expected_r2, rtol=1e-9)

    # Spectral fields keep their trailing axis; chunking does not change the result
    def _stacked(r: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.stack([np.ones_like(r), z, r * r], axis=-1)

    spectral, returned = line_of_sight_average(_stacked, surface, lon, lat, ray_chunk_size=4)
    assert spectral.shape == (5, 7, 3)
    assert returned.hit.shape == (5, 7)
    np.testing.assert_allclose(spectral[..., 0], 1.0, rtol=1e-13)
    np.testing.assert_allclose(spectral[..., 1], expected_z, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(spectral[..., 2], expected_r2, rtol=1e-9)

    # Sightlines that miss the surface have no defined average and preserve spectral shape
    missed, miss_inter = line_of_sight_average(lambda r, z: z, surface, 1.0, 0.0)
    assert not bool(miss_inter.hit)
    assert np.isnan(missed)

    miss_spec, miss_spec_inter = line_of_sight_average(_stacked, surface, [1.0, -1.0], [0.0, 0.0])
    assert not np.any(miss_spec_inter.hit)
    assert miss_spec.shape == (2, 3)
    assert np.all(np.isnan(miss_spec))


def test_prism_volumes_close_on_sphere_volume() -> None:
    unit_volume = float(pixel_prism_volume_cm3(1.0, 1.0, 1.0))
    assert unit_volume == pytest.approx(KPC_TO_CM**3, rel=1e-12)
    np.testing.assert_allclose(
        pixel_prism_volume_cm3([2.0, 0.0], [3.0, 5.0], 1e-4),
        [2.0 * 9.0 * 1e-4 * KPC_TO_CM**3, 0.0],
        rtol=1e-14,
    )

    radius = 0.5
    surface = AxisymmetricSurface.sphere(radius)
    half_angle = 1.05 * np.arcsin(radius / R_SUN)
    n_side = 241
    edges = np.linspace(-half_angle, half_angle, n_side + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    lon, lat = np.meshgrid(centres, centres)
    solid_angle = np.cos(lat) * (edges[1] - edges[0]) ** 2
    inter = ray_axisymmetric_intersections(surface, lon, lat, r_sun_kpc=R_SUN)
    distance = np.where(inter.hit, inter.s_mid_kpc, 0.0)
    volume = pixel_prism_volume_cm3(inter.depth_kpc, distance, solid_angle).sum()
    exact = 4.0 / 3.0 * np.pi * radius**3 * KPC_TO_CM**3
    assert abs(volume / exact - 1.0) < 5e-3


def test_invalid_inputs_are_rejected() -> None:
    surface = AxisymmetricSurface.sphere(1.0)
    with pytest.raises(ValueError):
        ray_axisymmetric_intersections(surface, 0.0, 0.0, n_scan=4)
    with pytest.raises(ValueError):
        ray_axisymmetric_intersections(surface, 0.0, 2.0)
    with pytest.raises(ValueError):
        ray_axisymmetric_intersections(surface, np.nan, 0.0)
    with pytest.raises(ValueError):
        AxisymmetricSurface.from_profiles([0.0, 2.0, 1.0], [1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        AxisymmetricSurface.from_profiles([0.0, 1.0], [1.0, -1.0])
    with pytest.raises(ValueError):
        AxisymmetricSurface(lambda z: np.full_like(z, 2.0), -1.0, 1.0, r_max_kpc=1.0)
    with pytest.raises(ValueError):
        pixel_prism_volume_cm3(-1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        surface.radius(np.nan)
    with pytest.raises(ValueError):
        surface.radius([0.0, np.inf])
    with pytest.raises(ValueError):
        line_of_sight_average(lambda r, z: z, surface, 0.0, 0.0, n_nodes=1)
