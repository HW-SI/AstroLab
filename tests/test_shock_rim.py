"""Unit tests for astrolab.shock_rim."""

from __future__ import annotations

import math

import numpy as np
import pytest

from astrolab.shock_rim import (
    cooling_limited_rim_width,
    downstream_transport_length,
    upstream_transport_length,
)
from astrolab.spherical_projection import uniform_shell_limb_boost


def test_upstream_length_switches_between_precursor_and_diffusion_limits() -> None:
    v_sh = 2.0
    diff = np.array([1.0, 1.0])
    t_eff = np.array([0.01, 100.0])
    # sqrt(D t) = 0.1 and 10; D / v_sh = 0.5.
    l_out = upstream_transport_length(diff, v_sh, t_eff)
    np.testing.assert_allclose(l_out, [0.1, 0.5], rtol=1e-14)


def test_downstream_length_switches_between_advection_and_diffusion_limits() -> None:
    v_sh = 2.0
    diff = np.array([1.0, 1.0])
    t_eff = np.array([0.01, 100.0])
    # (v_sh / r) t = 0.005 and 50 for r = 4; sqrt(D t) = 0.1 and 10.
    l_in = downstream_transport_length(diff, v_sh, t_eff)
    np.testing.assert_allclose(l_in, [0.1, 50.0], rtol=1e-14)

    l_in_weak = downstream_transport_length(diff, v_sh, t_eff, compression_ratio=2.0)
    np.testing.assert_allclose(l_in_weak, [0.1, 100.0], rtol=1e-14)


def test_rim_width_uses_min_of_cooling_time_and_age() -> None:
    radius, v_sh, diff = 1.0e3, 2.0, 1.0
    young = cooling_limited_rim_width(diff, v_sh, np.inf, 4.0, radius)
    cooled = cooling_limited_rim_width(diff, v_sh, 4.0, 1.0e6, radius)
    assert float(young.t_eff_s) == 4.0
    assert float(cooled.t_eff_s) == 4.0
    assert float(young.l_total_cm) == float(cooled.l_total_cm)

    # t_eff = 4: l_in = max(0.5 * 4, 2) = 2, l_out = min(0.5, 2) = 0.5.
    assert math.isclose(float(cooled.l_in_cm), 2.0, rel_tol=1e-14)
    assert math.isclose(float(cooled.l_out_cm), 0.5, rel_tol=1e-14)
    assert math.isclose(float(cooled.l_total_cm), 2.5, rel_tol=1e-14)
    assert cooled.angular_width_deg is None


def test_rim_boosts_match_shell_geometry_and_thin_limit() -> None:
    radius, v_sh, diff, t_cool = 1.0e3, 2.0, 1.0, 4.0
    rim = cooling_limited_rim_width(diff, v_sh, t_cool, 1.0e6, radius, distance_cm=5.0e4)

    expected_interior = uniform_shell_limb_boost(radius - 2.5, radius)
    expected_straddling = uniform_shell_limb_boost(
        radius - 2.0,
        radius + 0.5,
        r_reference_cm=radius,
    )
    assert math.isclose(float(rim.boost_interior), float(expected_interior), rel_tol=1e-14)
    assert math.isclose(float(rim.boost_straddling), float(expected_straddling), rel_tol=1e-14)

    # Thin shell: both geometries approach sqrt(R / (2 l)) to first order in l / R.
    thin = math.sqrt(radius / (2.0 * 2.5))
    assert math.isclose(float(rim.boost_interior), thin, rel_tol=5e-3)
    assert math.isclose(float(rim.boost_straddling), thin, rel_tol=5e-3)

    expected_angle = math.degrees(math.atan2(2.5, 5.0e4))
    assert math.isclose(float(rim.angular_width_deg), expected_angle, rel_tol=1e-13)


def test_rim_width_clamps_inner_radius_for_layers_thicker_than_the_shock_radius() -> None:
    radius, v_sh = 100.0, 1.0
    diff = np.array([1.0e-4, 1.0e6])
    rim = cooling_limited_rim_width(diff, v_sh, 1.0e3, 9.0, radius)

    # D = 1e-4, t_eff = 9: l_in = 2.25 (advection), l_out = 1e-4 (precursor): thin shell.
    assert math.isclose(rim.l_in_cm[0], 2.25, rel_tol=1e-14)
    assert math.isclose(rim.l_out_cm[0], 1.0e-4, rel_tol=1e-14)

    # D = 1e6, t_eff = 9: l_in = l_out = sqrt(D t) = 3000 > R, i.e. a solid sphere inside.
    assert math.isclose(rim.l_in_cm[1], 3000.0, rel_tol=1e-14)
    assert math.isclose(rim.l_out_cm[1], 3000.0, rel_tol=1e-14)
    assert math.isclose(rim.boost_interior[1], 1.5, rel_tol=1e-14)
    outer = radius + 3000.0
    assert math.isclose(rim.boost_straddling[1], 1.5 * radius**2 / outer**2, rel_tol=1e-13)

    assert rim.l_total_cm.shape == (2,)
    assert rim.t_eff_s.shape == (2,)
    assert np.all(rim.boost_interior >= 1.5 - 1e-12)
    assert rim.boost_interior[0] > rim.boost_interior[1]


def test_rim_width_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        cooling_limited_rim_width(1.0, 1.0, np.inf, np.inf, 1.0)
    with pytest.raises(ValueError):
        cooling_limited_rim_width(-1.0, 1.0, 1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        cooling_limited_rim_width(1.0, 1.0, 1.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        cooling_limited_rim_width(1.0, 1.0, 1.0, 1.0, 1.0, distance_cm=-2.0)
    with pytest.raises(ValueError):
        downstream_transport_length(1.0, 1.0, 1.0, compression_ratio=1.0)
    with pytest.raises(ValueError):
        upstream_transport_length(1.0, 0.0, 1.0)
