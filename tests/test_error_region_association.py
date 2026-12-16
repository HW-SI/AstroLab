"""Unit tests for astrolab.error_region_association."""

from __future__ import annotations

import numpy as np
import pytest

from astrolab.error_region_association import (
    ShiftedEllipse,
    ellipse_area_deg2,
    first_containment_scale,
    galactic_longitude_geometric_expectation,
    galactic_longitude_scramble_test,
    match_catalog_to_regions,
    points_in_ellipses,
    synchronized_galactic_longitude_scramble_test,
)


def test_shifted_ellipse_construction_and_areas() -> None:
    """Asymmetric bounds shift centers accurately and distinguish coordinate vs tangent areas."""
    e = ShiftedEllipse.from_asymmetric_bounds(
        ra_deg=359.8,
        dec_deg=60.0,
        ra_err_plus=1.2,
        ra_err_minus=0.4,
        dec_err_plus=0.9,
        dec_err_minus=0.3,
        label="test_asym",
    )
    assert e.ra_center_deg == pytest.approx(0.2, abs=1e-12)
    assert e.dec_center_deg == pytest.approx(60.3, abs=1e-12)
    assert e.semi_ra_deg == pytest.approx(0.8, abs=1e-12)
    assert e.semi_dec_deg == pytest.approx(0.6, abs=1e-12)
    assert not e.is_circle

    c = ShiftedEllipse.from_circle(ra_deg=120.0, dec_deg=60.0, radius_deg=1.3, label="circ")
    a_coord = ellipse_area_deg2([e, c], scale=1.5, projection="coordinate_plane")
    a_tang = ellipse_area_deg2([e, c], scale=1.5, projection="tangent_plane")
    assert a_coord[0] == pytest.approx(np.pi * (1.5 * 0.8) * (1.5 * 0.6), rel=1e-14)
    assert a_tang[0] == pytest.approx(a_coord[0] * np.cos(np.radians(60.3)), rel=1e-14)
    # True angular circle keeps identical area in both conventions.
    assert a_coord[1] == pytest.approx(np.pi * (1.5 * 1.3) ** 2, rel=1e-14)
    assert a_tang[1] == pytest.approx(a_coord[1], rel=1e-14)

    with pytest.raises(ValueError):
        ShiftedEllipse.from_asymmetric_bounds(10.0, 10.0, -0.5, 0.5, 0.5, 0.5)
    with pytest.raises(ValueError):
        ShiftedEllipse(10.0, 95.0, 1.0, 1.0)


def test_ra_wraparound_containment_and_unique_vs_pairs() -> None:
    """Containment handles 0/360 RA wraparound, pairs vs unique counts, and scale rings."""
    e1 = ShiftedEllipse.from_asymmetric_bounds(359.9, 0.0, 1.0, 1.0, 1.0, 1.0, label="r1")
    e2 = ShiftedEllipse.from_asymmetric_bounds(0.4, 0.0, 1.0, 1.0, 1.0, 1.0, label="r2")
    # Source 0 lies in BOTH e1 and e2 across the 0/360 seam; source 1 only in e1; source 2 outside.
    ra = np.array([0.1, 359.1, 180.0])
    dec = np.array([0.0, 0.0, 0.0])
    mask = points_in_ellipses(ra, dec, [e1, e2], scale=1.0)
    assert mask.tolist() == [[True, True, False], [True, False, False]]

    res = match_catalog_to_regions(ra, dec, [e1, e2], scale=1.0)
    assert res.n_pairs == 3
    assert res.n_unique_sources == 2
    assert res.counts_per_region.tolist() == [2, 1]

    # First containment scale across nested rings [1.0, 1.1, 1.3, 1.5].
    scales = [1.0, 1.1, 1.3, 1.5]
    assert first_containment_scale(0.1, 0.0, e1, scales) == 0
    assert first_containment_scale(359.9 + 1.2, 0.0, e1, scales) == 2
    assert first_containment_scale(359.9 + 2.0, 0.0, e1, scales) == -1


def test_galactic_longitude_scramble_test_null_and_planted_signal() -> None:
    """Scramble test matches expected mean on isotropic sky and detects planted excess."""
    rng = np.random.default_rng(7)
    regions = [
        ShiftedEllipse.from_circle(ra_deg=float(ra), dec_deg=15.0, radius_deg=2.0)
        for ra in np.linspace(10.0, 350.0, 15)
    ]
    # Plant 12 sources directly at region centers on top of 200 isotropic background sources.
    bg_ra = rng.uniform(0.0, 360.0, 200)
    bg_dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, 200)))
    sig_ra = np.array([r.ra_center_deg for r in regions[:12]])
    sig_dec = np.array([r.dec_center_deg for r in regions[:12]])
    ra_all = np.concatenate([bg_ra, sig_ra])
    dec_all = np.concatenate([bg_dec, sig_dec])

    out = galactic_longitude_scramble_test(
        ra_all, dec_all, regions, count_mode="pairs", n_trials=400, batch_size=100, rng=rng
    )
    assert out["observed"] >= 12
    assert out["expected_mean"] < 5.0
    assert out["p_value_plus1"] < 0.01
    assert out["sigma_plus1"] > 2.5

    # Pure isotropic background should match its own scramble expectation closely.
    out_null = galactic_longitude_scramble_test(
        bg_ra, bg_dec, regions, count_mode="unique", n_trials=400, batch_size=100, rng=rng
    )
    expected_geo = (
        200.0
        * float(ellipse_area_deg2(regions, projection="tangent_plane").sum())
        / (4.0 * np.pi * (180.0 / np.pi) ** 2)
    )
    assert abs(out_null["expected_mean"] - expected_geo) < 0.35

    # Geometric expectation agrees with MC mean and synchronized min-p handles subsets.
    geom_exp = galactic_longitude_geometric_expectation(bg_ra, bg_dec, regions, n_lon=360)
    assert abs(geom_exp - out_null["expected_mean"]) < 0.25

    masks = {"all": np.ones(ra_all.size, dtype=bool), "first_half": np.arange(ra_all.size) < 120}
    sync = synchronized_galactic_longitude_scramble_test(
        ra_all, dec_all, masks, regions, n_trials=200, batch_size=100, rng=rng
    )
    assert sync["post_trial_p_plus1"] >= sync["min_p_observed_plus1"] - 1e-12
    assert sync["post_trial_p_plus1"] <= sync["bonferroni_p_plus1"] + 0.05

    # Unified ra_is_arc area/containment and physical validation guards.
    e_hi = ShiftedEllipse(10.0, 60.0, 1.0, 1.0, is_circle=False)
    assert ellipse_area_deg2([e_hi], projection="tangent_plane", ra_is_arc=True)[
        0
    ] == pytest.approx(np.pi, rel=1e-14)
    with pytest.raises(ValueError):
        ShiftedEllipse(10.0, 10.0, 1.0, 2.0, is_circle=True)
    with pytest.raises(ValueError):
        points_in_ellipses([10.0], [95.0], [e_hi])
