"""Independent unit tests for `astrolab.radiation_fields`."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad, trapezoid

from astrolab.axisymmetric_geometry import AxisymmetricSurface, line_of_sight_average
from astrolab.leptonic_radiation import blackbody_photon_density
from astrolab.radiation_fields import (
    A_RAD_EV_CM3_K4,
    EV_TO_ERG,
    HC_EV_UM,
    K_B_EV_K,
    GreybodyComponent,
    SpatialISRFGrid,
    band_energy_density,
    band_mean_photon_energy,
    band_subgrid,
    blackbody_u_lambda,
    composite_isrf_grid,
    greybody_u_lambda,
    merge_starlight_and_dust,
    photon_energy_ev,
    photon_number_density,
    power_law_tail,
    split_isrf_components,
)

# Energy-weighted mean photon energy of a blackbody in units of k_B T:
# Gamma(5) zeta(5) / (Gamma(4) zeta(4)) = 4 zeta(5) / zeta(4)
PLANCK_MEAN_X = 4.0 * 1.0369277551433699 / (np.pi**4 / 90.0)


def _planck_grid(temp_k: float, n: int = 800) -> np.ndarray:
    """Wavelength grid [um] spanning `h c / (lambda k_B T)` from 60 down to 1e-3."""
    return HC_EV_UM / (K_B_EV_K * temp_k * np.geomspace(60.0, 1.0e-3, n))


def _planck_fraction_longward(wavelength_um: float, temp_k: float) -> float:
    """Fraction of a blackbody's energy density at wavelengths above `wavelength_um`.

    Evaluates `(15 / pi^4) * integral_0^x0 x^3 / (exp(x) - 1) dx` with
    `x0 = h c / (lambda k_B T)` by adaptive quadrature, independently of the module.
    """
    x_edge = HC_EV_UM / (wavelength_um * K_B_EV_K * temp_k)
    integral, _ = quad(lambda x: x**3 / np.expm1(x), 0.0, x_edge)
    return float(integral / (np.pi**4 / 15.0))


def test_blackbody_closes_on_stefan_boltzmann_and_wien() -> None:
    assert HC_EV_UM == pytest.approx(1.2398419843, rel=1e-9)
    assert float(photon_energy_ev(1.0)) == pytest.approx(HC_EV_UM, rel=1e-15)

    for temp in (2.73, 35.0, 5000.0):
        lam = _planck_grid(temp)
        u_num = float(band_energy_density(lam, blackbody_u_lambda(lam, temp)))
        assert u_num == pytest.approx(A_RAD_EV_CM3_K4 * temp**4, rel=1e-4)

    # CMB energy density at 2.73 K is about 0.26 eV cm^-3
    assert 0.260 < A_RAD_EV_CM3_K4 * 2.73**4 < 0.265

    # Wien displacement law for u_lambda: lambda_peak * T = 2897.77 um K
    temp = 300.0
    lam = np.linspace(5.0, 20.0, 60001)
    lam_peak = lam[np.argmax(blackbody_u_lambda(lam, temp))]
    assert lam_peak * temp == pytest.approx(2897.77, rel=1e-4)

    # A greybody carries exactly the requested energy density
    lam = _planck_grid(40.0)
    u_grey = float(band_energy_density(lam, greybody_u_lambda(lam, 40.0, 0.7)))
    assert u_grey == pytest.approx(0.7, rel=1e-4)
    np.testing.assert_array_equal(greybody_u_lambda(lam, 40.0, 0.0), 0.0)


def test_wavelength_to_energy_conversion_conserves_energy_and_number() -> None:
    rng = np.random.default_rng(3)
    lam = np.geomspace(0.1, 1000.0, 200)
    u_lam = rng.uniform(0.1, 2.0, size=(2, lam.size)) * lam**-1.3

    eps, n_eps = photon_number_density(lam, u_lam, energy_unit="eV")
    assert n_eps.shape == (2, lam.size)
    assert np.all(np.diff(eps) > 0.0)
    np.testing.assert_allclose(eps, (HC_EV_UM / lam)[::-1], rtol=1e-15)

    # Energy density: integral eps n d(eps) equals integral u_lambda d(lambda)
    u_from_energy = trapezoid(eps**2 * n_eps, np.log(eps), axis=-1)
    np.testing.assert_allclose(u_from_energy, band_energy_density(lam, u_lam), rtol=1e-12)

    # Photon number density: integral n d(eps) equals integral u_lambda lambda / (h c) d(lambda)
    n_from_energy = trapezoid(eps * n_eps, np.log(eps), axis=-1)
    n_from_lambda = trapezoid(u_lam * lam**2 / HC_EV_UM, np.log(lam), axis=-1)
    np.testing.assert_allclose(n_from_energy, n_from_lambda, rtol=1e-12)

    # cgs output is the same density per erg, and matches the Planck photon density
    eps_erg, n_erg = photon_number_density(lam, u_lam)
    np.testing.assert_allclose(eps_erg, eps * EV_TO_ERG, rtol=1e-15)
    np.testing.assert_allclose(n_erg, n_eps / EV_TO_ERG, rtol=1e-15)

    temp = 2.73
    lam_bb = _planck_grid(temp, n=120)
    eps_bb, n_bb = photon_number_density(lam_bb, blackbody_u_lambda(lam_bb, temp))
    np.testing.assert_allclose(n_bb, blackbody_photon_density(eps_bb, temp), rtol=1e-9)

    with pytest.raises(ValueError):
        photon_number_density(lam, u_lam, energy_unit="keV")
    with pytest.raises(ValueError):
        photon_number_density(lam[::-1], u_lam)


def test_band_integrals_are_additive_and_mean_energies_are_correct() -> None:
    lam = np.geomspace(0.1, 1000.0, 400)
    u_lam = greybody_u_lambda(lam, 5000.0, 1.0) + greybody_u_lambda(lam, 30.0, 0.5)

    total = band_energy_density(lam, u_lam)
    parts = (
        band_energy_density(lam, u_lam, None, 3.0)
        + band_energy_density(lam, u_lam, 3.0, 300.0)
        + band_energy_density(lam, u_lam, 300.0, None)
    )
    np.testing.assert_allclose(parts, total, rtol=1e-12)

    # Edge nodes are added exactly at the band limits
    lam_sub, u_sub = band_subgrid(lam, u_lam, 3.0, 300.0)
    assert lam_sub[0] == 3.0 and lam_sub[-1] == 300.0
    assert u_sub.shape == lam_sub.shape
    assert np.all(np.diff(lam_sub) > 0.0)

    # A narrow band has the photon energy of its centre
    narrow = band_mean_photon_energy(lam, u_lam, 9.9, 10.1)
    assert float(narrow) == pytest.approx(HC_EV_UM / 10.0, rel=1e-3)

    # A full blackbody has <eps> = 3.832 k_B T
    for temp in (2.73, 5000.0):
        lam_bb = _planck_grid(temp)
        mean = float(band_mean_photon_energy(lam_bb, blackbody_u_lambda(lam_bb, temp)))
        assert mean == pytest.approx(PLANCK_MEAN_X * K_B_EV_K * temp, rel=1e-3)

    # An empty band has zero energy and an undefined mean
    zero = np.zeros_like(lam)
    assert float(band_energy_density(lam, zero)) == 0.0
    assert np.isnan(band_mean_photon_energy(lam, zero))

    with pytest.raises(ValueError):
        band_energy_density(lam, u_lam, 0.01, 3.0)
    with pytest.raises(ValueError):
        band_energy_density(lam, u_lam, 300.0, 3.0)
    with pytest.raises(ValueError):
        band_energy_density(lam, -u_lam)


def test_split_components_close_on_total_energy_and_order_by_photon_energy() -> None:
    lam = np.geomspace(0.1, 1000.0, 400)
    u_lam = np.stack(
        [
            greybody_u_lambda(lam, 5000.0, 1.0) + greybody_u_lambda(lam, 30.0, 0.5),
            greybody_u_lambda(lam, 4000.0, 0.2) + greybody_u_lambda(lam, 60.0, 2.0),
        ]
    )
    comps = split_isrf_components(lam, u_lam, cmb_temperature_k=2.73)
    assert set(comps) == {"starlight", "dust", "far_tail", "cmb"}

    closure = (
        comps["starlight"].energy_density_ev_cm3
        + comps["dust"].energy_density_ev_cm3
        + comps["far_tail"].energy_density_ev_cm3
    )
    np.testing.assert_allclose(closure, band_energy_density(lam, u_lam), rtol=1e-12)
    assert comps["starlight"].wavelength_um[-1] == 3.0
    assert comps["dust"].wavelength_um[0] == 3.0 and comps["dust"].wavelength_um[-1] == 300.0
    assert comps["dust"].u_lambda.shape == (2, comps["dust"].wavelength_um.size)

    # The undiluted CMB blackbody is independent of the input field
    cmb = comps["cmb"]
    assert float(cmb.energy_density_ev_cm3) == pytest.approx(A_RAD_EV_CM3_K4 * 2.73**4, rel=1e-3)
    assert float(cmb.mean_photon_energy_ev) == pytest.approx(
        PLANCK_MEAN_X * K_B_EV_K * 2.73, rel=1e-3
    )

    # Mean photon energies are ordered starlight > dust > far tail > CMB
    for row in range(2):
        star = comps["starlight"].mean_photon_energy_ev[row]
        dust = comps["dust"].mean_photon_energy_ev[row]
        tail = comps["far_tail"].mean_photon_energy_ev[row]
        assert star > dust > tail > float(cmb.mean_photon_energy_ev)
        assert star > HC_EV_UM / 3.0 and HC_EV_UM / 300.0 < dust < HC_EV_UM / 3.0

    # Without a CMB, and with a grid ending exactly at the dust limit, only two bands remain
    lam_short = np.geomspace(0.1, 300.0, 200)
    short = split_isrf_components(
        lam_short, greybody_u_lambda(lam_short, 5000.0, 1.0), cmb_temperature_k=None
    )
    assert set(short) == {"starlight", "dust"}

    with pytest.raises(ValueError):
        split_isrf_components(lam[lam < 200.0], u_lam[:, lam < 200.0])


def test_power_law_tail_and_starlight_dust_merge() -> None:
    lam_star = np.geomspace(0.09, 5.0, 15)
    star = np.stack([2.0 * lam_star**-1.5, 0.3 * lam_star**-2.2])
    tail, slope = power_law_tail(lam_star, star, [10.0, 100.0])
    np.testing.assert_allclose(slope, [-1.5, -2.2], rtol=1e-10)
    np.testing.assert_allclose(tail[0], 2.0 * np.array([10.0, 100.0]) ** -1.5, rtol=1e-10)
    np.testing.assert_allclose(tail[1], 0.3 * np.array([10.0, 100.0]) ** -2.2, rtol=1e-10)

    lam_dust = np.geomspace(3.0, 1000.0, 120)
    dust = greybody_u_lambda(lam_dust, 30.0, 0.5)
    lam, star_out, dust_out = merge_starlight_and_dust(lam_star, star, lam_dust, dust)
    assert lam.size == 135 and np.all(np.diff(lam) > 0.0)
    assert star_out.shape == (2, 135) and dust_out.shape == (135,)

    # Starlight is reproduced inside its table and continued as a power law beyond 5 um
    np.testing.assert_allclose(star_out[0], 2.0 * lam**-1.5, rtol=1e-9)
    np.testing.assert_allclose(star_out[1], 0.3 * lam**-2.2, rtol=1e-9)

    # Dust is untouched on its own nodes and vanishes shortward of its table
    np.testing.assert_array_equal(dust_out[lam < 3.0], 0.0)
    np.testing.assert_allclose(dust_out[np.isin(lam, lam_dust)], dust, rtol=1e-12)

    with pytest.raises(ValueError):
        power_law_tail(lam_star, -star, [10.0])
    with pytest.raises(ValueError):
        power_law_tail(lam_star, star, [10.0], n_fit=1)
    with pytest.raises(ValueError):
        power_law_tail(lam_star, star, [np.nan])
    lam_nan = lam_star.copy()
    lam_nan[-1] = np.nan
    with pytest.raises(ValueError):
        power_law_tail(lam_nan, star, [10.0])
    for bad_first in (np.nan, np.inf, -1.0):
        lam_bad = lam_star.copy()
        lam_bad[0] = bad_first
        with pytest.raises(ValueError):
            power_law_tail(lam_bad, star, [10.0])


def _toy_grid(q: float = 1.7) -> tuple[SpatialISRFGrid, np.ndarray]:
    """Grid whose `(r, z)` dependence is bilinear below 2 kpc and `z^-q` above.

    The linear branch `2^-q (1.6 - 0.3 z)` meets the power law `z^-q` at `z = 2 kpc`, so the
    tabulated nodes at `z = 0, 1, 2 kpc` lie on one straight line in `z`.
    """
    r = np.array([0.0, 2.0, 4.0, 6.0, 8.0])
    z = np.array([0.0, 1.0, 2.0, 5.0, 10.0])
    lam = np.geomspace(0.1, 1000.0, 40)
    spectrum = lam**-0.8
    radial = 1.0 + 0.5 * r
    vertical = np.where(z >= 2.0, np.maximum(z, 2.0) ** -q, 2.0**-q * (1.6 - 0.3 * z))
    u_lam = radial[:, None, None] * vertical[None, :, None] * spectrum[None, None, :]
    return SpatialISRFGrid(r_kpc=r, z_kpc=z, wavelength_um=lam, u_lambda=u_lam), spectrum


def test_spatial_grid_bilinear_interpolation_and_symmetry() -> None:
    grid, spectrum = _toy_grid()

    # Bilinear interpolation is exact for a + b r + c z + d r z inside one cell block
    r_q = np.array([0.3, 1.7, 3.1, 7.9])
    z_q = np.array([0.2, 0.9, 1.4, 1.99])
    expected = (1.0 + 0.5 * r_q) * 2.0**-1.7 * (1.6 - 0.3 * z_q)
    values = grid.u_lambda_at(r_q, z_q)
    assert values.shape == (4, 40)
    np.testing.assert_allclose(values, expected[:, None] * spectrum[None, :], rtol=1e-12)

    # Symmetric about the plane, exact on nodes, and broadcastable
    np.testing.assert_allclose(grid.u_lambda_at(r_q, -z_q), values, rtol=1e-15)
    np.testing.assert_allclose(grid.u_lambda_at(4.0, 5.0), grid.u_lambda[2, 3], rtol=1e-14)
    assert grid.u_lambda_at(r_q[:, None], z_q[None, :]).shape == (4, 4, 40)

    # Band-integrated energy density agrees with integrating the interpolated spectrum
    np.testing.assert_allclose(
        grid.energy_density_at(r_q, z_q, 1.0, 100.0),
        band_energy_density(grid.wavelength_um, values, 1.0, 100.0),
        rtol=1e-14,
    )

    with pytest.raises(ValueError):
        grid.u_lambda_at(8.5, 0.0)
    with pytest.raises(ValueError):
        SpatialISRFGrid(
            r_kpc=grid.r_kpc,
            z_kpc=grid.z_kpc + 0.5,
            wavelength_um=grid.wavelength_um,
            u_lambda=grid.u_lambda,
        )
    with pytest.raises(ValueError):
        SpatialISRFGrid(
            r_kpc=grid.r_kpc,
            z_kpc=grid.z_kpc,
            wavelength_um=grid.wavelength_um,
            u_lambda=grid.u_lambda[:, :-1],
        )


def test_spatial_grid_height_extrapolation_rules() -> None:
    q = 1.7
    grid, _ = _toy_grid(q)

    # Fitted slope inside r_split, fixed z^-1 at and beyond it
    np.testing.assert_allclose(grid.z_extrapolation_slope[:2], -q, rtol=1e-12)
    np.testing.assert_array_equal(grid.z_extrapolation_slope[2:], -1.0)

    top = grid.u_lambda[:, -1, :]
    np.testing.assert_allclose(grid.u_lambda_at(0.0, 20.0), top[0] * 2.0**-q, rtol=1e-12)
    np.testing.assert_allclose(grid.u_lambda_at(6.0, 20.0), top[3] / 2.0, rtol=1e-12)
    mixed = 0.5 * top[1] * 2.0**-q + 0.5 * top[2] / 2.0
    np.testing.assert_allclose(grid.u_lambda_at(3.0, -20.0), mixed, rtol=1e-12)

    # The extrapolation is anchored at the last node, so the field is continuous there
    below = grid.u_lambda_at([1.0, 5.0], 10.0)
    above = grid.u_lambda_at([1.0, 5.0], 10.0 + 1e-9)
    np.testing.assert_allclose(above, below, rtol=1e-8)

    # Columns with a vanishing top node fall back to z^-1 and stay zero
    u_zero = grid.u_lambda.copy()
    u_zero[0, -1, :] = 0.0
    holed = SpatialISRFGrid(
        r_kpc=grid.r_kpc, z_kpc=grid.z_kpc, wavelength_um=grid.wavelength_um, u_lambda=u_zero
    )
    np.testing.assert_array_equal(holed.z_extrapolation_slope[0], -1.0)
    np.testing.assert_array_equal(holed.u_lambda_at(0.0, 30.0), 0.0)


def test_composite_grid_reproduces_component_energy_densities() -> None:
    r = np.linspace(0.0, 8.0, 9)
    z = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 7.0, 10.0])
    lam = np.geomspace(0.05, 3000.0, 500)

    def _star(rr: np.ndarray, zz: np.ndarray) -> np.ndarray:
        return 10.0 * np.exp(-rr / 3.0 - zz / 1.0)

    def _dust(rr: np.ndarray, zz: np.ndarray) -> np.ndarray:
        return 2.0 * np.exp(-rr / 4.0 - zz / 2.0)

    grid = composite_isrf_grid(
        r,
        z,
        lam,
        [GreybodyComponent("starlight", 4000.0, _star), GreybodyComponent("dust", 40.0, _dust)],
    )
    rr, zz = np.meshgrid(r, z, indexing="ij")
    total = grid.energy_density_at(rr, zz)
    np.testing.assert_allclose(total, _star(rr, zz) + _dust(rr, zz), rtol=1e-3)

    # Wavelength bands follow the analytic Planck fractions of each greybody. A 4000 K
    # spectrum carries ~5.5% of its energy longward of 3 um (and a 40 K one the same
    # fraction longward of 300 um), so the 3-300 um band holds more than the dust alone.
    star_beyond_3 = _planck_fraction_longward(3.0, 4000.0)
    star_beyond_300 = _planck_fraction_longward(300.0, 4000.0)
    dust_beyond_3 = _planck_fraction_longward(3.0, 40.0)
    dust_beyond_300 = _planck_fraction_longward(300.0, 40.0)
    assert 0.05 < star_beyond_3 < 0.06
    assert dust_beyond_300 == pytest.approx(star_beyond_3, rel=1e-9)

    star_band = grid.energy_density_at(0.0, 0.0, None, 3.0)
    dust_band = grid.energy_density_at(0.0, 0.0, 3.0, 300.0)
    expected_star_band = 10.0 * (1.0 - star_beyond_3) + 2.0 * (1.0 - dust_beyond_3)
    star_in_dust_band = 10.0 * (star_beyond_3 - star_beyond_300)
    dust_in_dust_band = 2.0 * (dust_beyond_3 - dust_beyond_300)
    assert float(star_band) == pytest.approx(expected_star_band, rel=2e-3)
    assert float(dust_band) == pytest.approx(star_in_dust_band + dust_in_dust_band, rel=2e-3)
    assert float(dust_band) > 2.0

    with pytest.raises(ValueError):
        composite_isrf_grid(r, z, lam, [])
    with pytest.raises(ValueError):
        composite_isrf_grid(r, z, lam, [GreybodyComponent("bad", 40.0, lambda a, b: -a)])


def test_path_average_of_uniform_field_returns_the_local_spectrum() -> None:
    r = np.linspace(0.0, 8.0, 5)
    z = np.array([0.0, 1.0, 2.0, 5.0, 10.0])
    lam = np.geomspace(0.1, 1000.0, 30)
    spectrum = greybody_u_lambda(lam, 4000.0, 1.0) + greybody_u_lambda(lam, 40.0, 0.3)
    u_lam = np.broadcast_to(spectrum, (r.size, z.size, lam.size)).copy()
    grid = SpatialISRFGrid(r_kpc=r, z_kpc=z, wavelength_um=lam, u_lambda=u_lam)

    surface = AxisymmetricSurface.sphere(3.0)
    lon, lat = np.meshgrid(np.linspace(-0.2, 0.2, 5), np.linspace(-0.2, 0.2, 4))
    mean, inter = line_of_sight_average(grid.u_lambda_at, surface, lon, lat)
    assert np.all(inter.hit)
    assert mean.shape == (4, 5, 30)
    np.testing.assert_allclose(mean, np.broadcast_to(spectrum, mean.shape), rtol=1e-12)
