"""Unit tests for astrolab.survey_selection."""

from __future__ import annotations

import math

import numpy as np
import pytest

from astrolab import survey_selection as ss


def test_longitude_wrapping_and_sky_masks() -> None:
    lons = np.array([-170.0, -45.0, 0.0, 60.0, 130.0, 230.0, 350.0])
    lats = np.array([0.0, 2.0, 0.0, -1.5, 4.0, -4.5, 15.0])

    # Signed symmetric box |l| <= 47.5, |b| <= 47.5 -> -45, 0, 350 (-10)
    m_int = ss.rectangular_sky_mask(
        lons,
        lats,
        lon_bounds_deg=(0.0, 47.5),
        lat_bounds_deg=(0.0, 47.5),
        abs_lon=True,
        abs_lat=True,
    )
    assert np.array_equal(m_int, np.array([False, True, True, False, False, False, True]))

    # LHAASO outer region 125 <= l <= 235, |b| <= 5 -> -170 (190), 130, 230
    m_lhaaso = ss.rectangular_sky_mask(
        lons, lats, lon_bounds_deg=(125.0, 235.0), lat_bounds_deg=(0.0, 5.0), abs_lat=True
    )
    assert np.array_equal(m_lhaaso, np.array([True, False, False, False, True, True, False]))

    # Wrapped zero-crossing interval (350, 10) with boundary endpoints 0, -180, 180, 360
    lons_edge = np.array([0.0, 10.0, 350.0, 360.0, -180.0, 180.0])
    lats_edge = np.zeros_like(lons_edge)
    m_wrap = ss.rectangular_sky_mask(
        lons_edge, lats_edge, lon_bounds_deg=(350.0, 10.0), lat_bounds_deg=(-5.0, 5.0)
    )
    assert np.array_equal(m_wrap, np.array([True, True, True, True, False, False]))
    om_wrap = ss.rectangular_solid_angle_sr((350.0, 10.0), (-5.0, 5.0))
    om_sym = ss.rectangular_solid_angle_sr((0.0, 10.0), (0.0, 5.0), abs_lon=True, abs_lat=True)
    assert np.isclose(om_wrap, om_sym, rtol=1e-13, atol=0.0)


def test_solid_angles_and_flux_intensity_roundtrip() -> None:
    # Full sky = 4*pi
    full_sky = ss.rectangular_solid_angle_sr(
        (0.0, 360.0), (-90.0, 90.0), abs_lon=False, abs_lat=False
    )
    assert np.isclose(full_sky, 4.0 * math.pi, rtol=1e-13, atol=0.0)

    # Disjoint symmetric bands: 10 <= |b| <= 20 across full longitude
    om_inter = ss.rectangular_solid_angle_sr((0.0, 180.0), (10.0, 20.0), abs_lon=True, abs_lat=True)
    expected = 2.0 * math.pi * 2.0 * (math.sin(math.radians(20.0)) - math.sin(math.radians(10.0)))
    assert np.isclose(om_inter, expected, rtol=1e-13, atol=0.0)

    # HAWC inner: 43 <= l <= 73, |b| <= 2
    om_hawc = ss.rectangular_solid_angle_sr((43.0, 73.0), (0.0, 2.0), abs_lat=True)
    assert np.isclose(
        om_hawc, math.radians(30.0) * 2.0 * math.sin(math.radians(2.0)), rtol=1e-13, atol=0.0
    )

    flux = np.array([1e-12, 3.5e-11])
    inten = ss.flux_to_intensity(flux, om_hawc)
    assert np.allclose(ss.intensity_to_flux(inten, om_hawc), flux, rtol=1e-14, atol=0.0)


def test_chunked_accumulation_matches_direct_sum() -> None:
    rng = np.random.default_rng(77)
    n_src, n_e = 500, 12
    full_spectra = rng.uniform(0.1, 2.0, size=(n_src, n_e))
    weights = rng.uniform(0.5, 1.5, size=n_src)
    masks = {
        "r1": rng.random(n_src) < 0.3,
        "r2": rng.random(n_src) < 0.6,
        "empty": np.zeros(n_src, dtype=bool),
    }

    acc = ss.accumulate_region_spectra(
        lambda idx: full_spectra[idx], n_src, masks, chunk_size=37, weights=weights
    )
    for name, mask in masks.items():
        direct = np.sum(full_spectra[mask] * weights[mask, None], axis=0)
        assert np.allclose(acc[name], direct, rtol=1e-13, atol=1e-15)


def test_sensitivity_crossing_and_cumulative_counts() -> None:
    freq = np.logspace(25, 28, 31)
    sens_f = np.array([1e25, 1e27, 1e28])
    sens_s = np.array([1e-12, 1e-13, 1e-12])
    # Source 0 equals sensitivity at 1e27 (ratio=1), source 1 is 3x brighter, source 2 is 0.2x
    s0 = np.full_like(freq, 1e-13)
    seds = np.vstack((s0, 3.0 * s0, 0.2 * s0))
    ratios = ss.sensitivity_crossing_ratio(freq, seds, sens_f, sens_s)
    assert np.allclose(ratios, [1.0, 3.0, 0.2], rtol=1e-12, atol=0.0)

    # Union-grid counterexamples: sensitivity dip between coarse source nodes
    r_dip = ss.sensitivity_crossing_ratio(
        np.array([1.0, 10.0]),
        np.array([1.0, 1.0]),
        np.array([1.0, 3.0, 10.0]),
        np.array([2.0, 0.5, 2.0]),
    )
    assert np.isclose(float(r_dip), 2.0, rtol=1e-12, atol=0.0)
    # Continuous band overlap when sensitivity sits strictly inside coarse source nodes
    r_sub = ss.sensitivity_crossing_ratio(
        np.array([1.0, 10.0]), np.array([1.0, 1.0]), np.array([2.0, 8.0]), np.array([0.5, 0.5])
    )
    assert np.isclose(float(r_sub), 2.0, rtol=1e-12, atol=0.0)
    # Zero-flux endpoint interior stationary maximum: source [0, 1], sens [0.01, 2] on [1, 10]
    r_zero = ss.sensitivity_crossing_ratio(
        np.array([1.0, 10.0]), np.array([0.0, 1.0]), np.array([1.0, 10.0]), np.array([0.01, 2.0])
    )
    exact_zero_max = 1.0 / (0.01 * math.e * math.log(200.0))
    assert np.isclose(float(r_zero), exact_zero_max, rtol=1e-12, atol=0.0)

    fluxes = np.array([1.0, 3.0, 10.0, 30.0, 100.0])
    thresholds = np.array([0.5, 3.0, 10.0, 50.0, 200.0])
    counts = ss.cumulative_source_counts(fluxes, thresholds)
    assert np.array_equal(counts, np.array([5.0, 3.0, 2.0, 1.0, 0.0]))
    assert np.all(np.diff(counts) <= 0.0)

    w = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    wcounts = ss.cumulative_source_counts(fluxes, thresholds, weights=w)
    assert np.array_equal(wcounts, np.array([15.0, 12.0, 9.0, 5.0, 0.0]))


def test_survey_selection_validation() -> None:
    with pytest.raises(ValueError):
        ss.rectangular_solid_angle_sr((-10.0, -20.0), (0.0, 5.0))
    with pytest.raises(ValueError):
        ss.flux_to_intensity(1.0, 0.0)
    with pytest.raises(ValueError):
        ss.accumulate_region_spectra(
            lambda idx: np.ones((idx.size, 2)), 3, {"bad": np.array([1.0, np.nan, 0.0])}
        )
    with pytest.raises(ValueError):
        ss.sensitivity_crossing_ratio(
            np.array([1e10, 1e11]),
            np.array([1.0, 1.0]),
            np.array([1e20, 1e21]),
            np.array([1.0, 1.0]),
        )
