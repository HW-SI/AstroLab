"""Unit tests for astrolab.leaky_box."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad

from astrolab.leaky_box import (
    escape_optical_depth,
    finite_age_escape_spectrum,
    finite_age_storage_power,
    finite_age_upper_energy,
    leaky_box_energy_budget,
    power_law_diffusion_escape_time,
)
from astrolab.leptonic_radiation import finite_age_one_zone_spectrum

P_INJ = 2.2
K_INJ = 3.0


def _power_law(energy: np.ndarray) -> np.ndarray:
    return K_INJ * np.power(energy, -P_INJ)


def _escape_time(grid: np.ndarray, escape: dict[str, float]) -> np.ndarray:
    rate = np.zeros_like(grid)
    if "t_adv_s" in escape:
        rate = rate + 1.0 / escape["t_adv_s"]
    if "t_diff0_s" in escape:
        scaled = np.power(grid / escape["e0_erg"], escape["delta"])
        rate = rate + scaled / escape["t_diff0_s"]
    return np.where(rate > 0.0, 1.0 / np.where(rate > 0.0, rate, 1.0), np.inf)


def test_power_law_diffusion_escape_time_scaling_and_geometry() -> None:
    energy = np.array([1.0, 8.0, 27.0])
    t_diff = power_law_diffusion_escape_time(energy, 2.0, 0.5, 1.0, 1.0 / 3.0)
    np.testing.assert_allclose(t_diff, 2.0 / np.array([1.0, 2.0, 3.0]), rtol=1e-13)

    t_sphere = power_law_diffusion_escape_time(energy, 2.0, 0.5, 1.0, 1.0 / 3.0, geom_factor=6.0)
    np.testing.assert_allclose(t_sphere, t_diff * 4.0 / 6.0, rtol=1e-13)

    t_bohm = power_law_diffusion_escape_time(energy, 2.0, 0.5, 4.0, 1.0)
    np.testing.assert_allclose(t_bohm, 2.0 * 4.0 / energy, rtol=1e-13)

    with pytest.raises(ValueError):
        power_law_diffusion_escape_time(energy, -1.0, 0.5, 1.0, 1.0 / 3.0)
    with pytest.raises(ValueError):
        power_law_diffusion_escape_time(energy, 2.0, 0.5, 1.0, 1.0 / 3.0, geom_factor=0.0)


@pytest.mark.parametrize("delta", [1.0 / 3.0, 0.5, 1.0, 1.4])
def test_escape_optical_depth_matches_direct_quadrature(delta: float) -> None:
    b0, t_adv, t_diff0, e0 = 0.7, 3.0, 5.0, 2.0
    e_lo, e_hi = 0.4, 9.0

    def integrand(energy: float) -> float:
        rate = 1.0 / t_adv + (energy / e0) ** delta / t_diff0
        return rate / (b0 * energy * energy)

    expected, _ = quad(integrand, e_lo, e_hi, epsabs=0.0, epsrel=1e-12)
    tau = escape_optical_depth(
        e_lo,
        e_hi,
        b0,
        t_adv_s=t_adv,
        t_diff0_s=t_diff0,
        e0_erg=e0,
        delta=delta,
    )
    assert math.isclose(float(tau), expected, rel_tol=1e-10)

    tau_adv = escape_optical_depth(e_lo, e_hi, b0, t_adv_s=t_adv)
    assert math.isclose(float(tau_adv), (1.0 / e_lo - 1.0 / e_hi) / (b0 * t_adv), rel_tol=1e-13)
    assert float(escape_optical_depth(e_lo, e_lo, b0, t_adv_s=t_adv, t_diff0_s=t_diff0)) == 0.0
    assert float(escape_optical_depth(e_lo, e_hi, b0)) == 0.0


def test_escape_optical_depth_delta_to_one_limit_is_continuous() -> None:
    e_lo = np.geomspace(1e-2, 1e2, 9)
    e_hi = e_lo * np.array([1.0 + 1e-9, 1.001, 1.5, 3.0, 10.0, 1e2, 1e3, 1e4, 1e6])
    b0, t_diff0, e0 = 0.9, 4.0, 1.3

    tau_log = escape_optical_depth(e_lo, e_hi, b0, t_diff0_s=t_diff0, e0_erg=e0, delta=1.0)
    expected = np.log(e_hi / e_lo) / (b0 * t_diff0 * e0)
    np.testing.assert_allclose(tau_log, expected, rtol=1e-13)

    for offset in (1e-9, -1e-9):
        tau_near = escape_optical_depth(
            e_lo,
            e_hi,
            b0,
            t_diff0_s=t_diff0,
            e0_erg=e0,
            delta=1.0 + offset,
        )
        np.testing.assert_allclose(tau_near, tau_log, rtol=1e-6)


def test_no_escape_spectrum_matches_closed_form_across_cooling_break() -> None:
    b0, t_age, e_max = 2.0, 0.25, 50.0  # cooling break at E_br = 1 / (b0 t_age) = 2
    energy = np.geomspace(1e-3, 49.0, 60)

    e_up = finite_age_upper_energy(energy, b0, t_age, e_max)
    assert np.all(e_up[energy >= 2.0] == e_max)
    assert np.all(e_up[energy < 1.9] < e_max)

    slope = 1.0 - P_INJ
    integral = K_INJ * (np.power(energy, slope) - np.power(e_up, slope)) / (P_INJ - 1.0)
    expected = integral / (b0 * energy**2)
    got = finite_age_escape_spectrum(energy, _power_law, b0, t_age, e_max)
    np.testing.assert_allclose(got, expected, rtol=1e-9)

    # Far below the break the electrons are uncooled: N = Q t_age.
    assert math.isclose(got[0], _power_law(energy[:1])[0] * t_age, rel_tol=2e-3)

    # Nothing is injected at or above E_max, and scalar input keeps its shape.
    beyond = finite_age_escape_spectrum(np.array([e_max, 60.0]), _power_law, b0, t_age, e_max)
    assert np.all(beyond == 0.0)
    assert np.shape(finite_age_escape_spectrum(1.0, _power_law, b0, t_age, e_max)) == ()


def test_steady_state_spectrum_with_escape_matches_quad() -> None:
    b0, e_max = 1.5, 30.0
    t_adv, t_diff0, delta = 2.0, 6.0, 1.0 / 3.0

    def integrand(log_e_prime: float, energy: float) -> float:
        e_prime = math.exp(log_e_prime)
        tau = escape_optical_depth(energy, e_prime, b0, t_adv_s=t_adv, t_diff0_s=t_diff0)
        return K_INJ * e_prime ** (1.0 - P_INJ) * math.exp(-float(tau))

    for energy in (0.05, 0.7, 4.0, 25.0):
        integral, _ = quad(
            integrand,
            math.log(energy),
            math.log(e_max),
            args=(energy,),
            epsabs=0.0,
            epsrel=1e-11,
            limit=200,
        )
        got = finite_age_escape_spectrum(
            energy,
            _power_law,
            b0,
            np.inf,
            e_max,
            t_adv_s=t_adv,
            t_diff0_s=t_diff0,
            delta=delta,
            n_panels=4,
        )
        assert math.isclose(float(got), integral / (b0 * energy**2), rel_tol=1e-7)


def test_zero_escape_limit_agrees_with_one_zone_characteristic_solver() -> None:
    b0, t_age, e_min, e_max = 1.0, 0.5, 1e-3, 1e2
    grid = np.geomspace(e_min, e_max, 400)
    reference = finite_age_one_zone_spectrum(grid, _power_law(grid), b0 * grid**2, t_age)
    got = finite_age_escape_spectrum(grid, _power_law, b0, t_age, e_max)
    np.testing.assert_allclose(got[:-1], reference[:-1], rtol=1e-6)
    assert got[-1] == 0.0
    assert reference[-1] == 0.0


def test_spectral_slopes_below_and_above_cooling_break() -> None:
    b0, t_age, e_max = 1.0, 1.0, 1e6

    cooled = finite_age_escape_spectrum(np.array([30.0, 33.0]), _power_law, b0, t_age, e_max)
    slope_cooled = math.log(cooled[1] / cooled[0]) / math.log(33.0 / 30.0)
    assert abs(slope_cooled + (P_INJ + 1.0)) < 1e-3

    young = finite_age_escape_spectrum(np.array([1.0e-4, 1.1e-4]), _power_law, b0, t_age, e_max)
    slope_young = math.log(young[1] / young[0]) / math.log(1.1)
    assert abs(slope_young + P_INJ) < 1e-3


@pytest.mark.parametrize(
    "escape",
    [
        {},
        {"t_diff0_s": 3.0, "e0_erg": 1.0, "delta": 1.0 / 3.0},
        {"t_adv_s": 2.0, "t_diff0_s": 40.0, "e0_erg": 1.0, "delta": 1.0},
    ],
)
def test_energy_budget_closes_for_finite_age_solution(escape: dict[str, float]) -> None:
    b0, t_age, e_min, e_max = 1.0, 1.0, 1e-3, 1e2
    grid = np.geomspace(e_min, e_max, 1200)
    spectrum = finite_age_escape_spectrum(grid, _power_law, b0, t_age, e_max, **escape)
    storage = finite_age_storage_power(_power_law, b0, t_age, e_min, e_max, **escape)
    budget = leaky_box_energy_budget(
        grid,
        spectrum,
        _power_law(grid),
        b0 * grid**2,
        _escape_time(grid, escape),
        storage_power_erg_s=storage,
    )

    exact_injected = K_INJ * (e_min ** (2.0 - P_INJ) - e_max ** (2.0 - P_INJ)) / (P_INJ - 2.0)
    assert math.isclose(budget.injected_erg_s, exact_injected, rel_tol=1e-5)
    assert abs(budget.closure) < 1e-3
    assert budget.storage_erg_s > 0.0
    assert budget.boundary_erg_s > 0.0
    assert budget.radiated_erg_s > 0.0
    assert (budget.escaped_erg_s > 0.0) == bool(escape)
    assert math.isclose(
        budget.accounted_erg_s,
        budget.injected_erg_s * (1.0 + budget.closure),
        rel_tol=1e-12,
    )


def test_energy_budget_closes_in_steady_state_with_boundary_flux() -> None:
    b0, e_min, e_max, t_adv = 1.0, 1e-2, 1e2, 20.0
    grid = np.geomspace(e_min, e_max, 1200)
    spectrum = finite_age_escape_spectrum(
        grid,
        _power_law,
        b0,
        np.inf,
        e_max,
        t_adv_s=t_adv,
        n_panels=4,
    )
    assert finite_age_storage_power(_power_law, b0, np.inf, e_min, e_max, t_adv_s=t_adv) == 0.0
    budget = leaky_box_energy_budget(grid, spectrum, _power_law(grid), b0 * grid**2, t_adv)
    assert budget.storage_erg_s == 0.0
    assert budget.boundary_erg_s > 0.0
    assert abs(budget.closure) < 1e-3


def test_storage_power_matches_direct_quadrature_and_limits() -> None:
    b0, t_age, e_lo, e_max = 1.0, 2.0, 1e-3, 1e2  # cooling break at E_br = 0.5
    e_start = e_lo / (1.0 - b0 * t_age * e_lo)

    def integrand(log_e_prime: float) -> float:
        e_prime = math.exp(log_e_prime)
        return K_INJ * e_prime ** (2.0 - P_INJ) / (1.0 + b0 * t_age * e_prime)

    expected, _ = quad(integrand, math.log(e_start), math.log(e_max), epsabs=0.0, epsrel=1e-12)
    got = finite_age_storage_power(_power_law, b0, t_age, e_lo, e_max)
    assert math.isclose(got, expected, rel_tol=1e-9)
    # Cross-check against direct time finite-difference dW/dt of the stored energy
    grid_t = np.geomspace(e_lo, e_max, 1500)
    ln_g = np.log(grid_t)
    dt = 1.0e-4 * t_age
    w_p = float(
        np.trapezoid(
            grid_t**2 * finite_age_escape_spectrum(grid_t, _power_law, b0, t_age + dt, e_max), ln_g
        )
    )
    w_m = float(
        np.trapezoid(
            grid_t**2 * finite_age_escape_spectrum(grid_t, _power_law, b0, t_age - dt, e_max), ln_g
        )
    )
    assert math.isclose(got, (w_p - w_m) / (2.0 * dt), rel_tol=5e-4)

    assert finite_age_storage_power(_power_law, b0, np.inf, e_lo, e_max) == 0.0
    assert finite_age_storage_power(_power_law, b0, t_age, 0.6, e_max) == 0.0
    leaky = finite_age_storage_power(_power_law, b0, t_age, e_lo, e_max, t_adv_s=1.0)
    assert 0.0 < leaky < got


def test_invalid_inputs_raise() -> None:
    grid = np.geomspace(1e-2, 1e1, 16)
    ones = np.ones_like(grid)

    def negative_injection(energy: np.ndarray) -> np.ndarray:
        return -np.ones_like(energy)

    def wrong_shape_injection(energy: np.ndarray) -> np.ndarray:
        return np.ones(3)

    with pytest.raises(ValueError):
        escape_optical_depth(2.0, 1.0, 1.0, t_adv_s=1.0)
    with pytest.raises(ValueError):
        escape_optical_depth(1.0, 2.0, 1.0, t_adv_s=-1.0)
    with pytest.raises(ValueError):
        finite_age_escape_spectrum(grid, _power_law, -1.0, 1.0, 10.0)
    with pytest.raises(ValueError):
        finite_age_escape_spectrum(grid, _power_law, 1.0, 1.0, 10.0, n_nodes=2)
    with pytest.raises(ValueError):
        finite_age_escape_spectrum(grid, _power_law, 1.0, 1.0, 10.0, n_panels=0)
    with pytest.raises(ValueError):
        finite_age_escape_spectrum(grid, negative_injection, 1.0, 1.0, 10.0)
    with pytest.raises(ValueError):
        finite_age_escape_spectrum(grid, wrong_shape_injection, 1.0, 1.0, 10.0)
    with pytest.raises(ValueError):
        leaky_box_energy_budget(grid[:2], ones[:2], ones[:2], ones[:2], 1.0)
    with pytest.raises(ValueError):
        leaky_box_energy_budget(grid[::-1], ones, ones, ones, 1.0)
    with pytest.raises(ValueError):
        leaky_box_energy_budget(grid, ones, ones, ones, -1.0)
    with pytest.raises(ValueError):
        leaky_box_energy_budget(grid, ones, ones, ones, 1.0, storage_power_erg_s=-1.0)
    # Non-zero upper boundary flux must be rejected rather than silently corrupting closure
    with pytest.raises(ValueError):
        leaky_box_energy_budget(grid, ones, ones, ones, np.inf)


def test_strong_escape_and_near_equal_energy_precision() -> None:
    # Near-equal energy precision for optical depth (nextafter single-ULP spacing)
    e0 = 1.9
    e1 = math.nextafter(e0, 2.0)
    tau = float(escape_optical_depth(e0, e1, 1.0, t_adv_s=1.0))
    exact_tau = (e1 - e0) / (e0 * e1)
    assert math.isclose(tau, exact_tau, rel_tol=1e-12)

    # Strong advective escape benchmark: Q(E) = E^-2, b0 = 1, E = 1, E_max = 10, t_age = inf
    # Exact solution: N(1) = t_adv * [1 - exp(-0.9 / t_adv)]
    q_inv2 = lambda e: np.power(e, -2.0)  # noqa: E731
    for t_adv in (1e-3, 1e-4, 1e-5, 1e-7):
        got = float(finite_age_escape_spectrum(1.0, q_inv2, 1.0, np.inf, 10.0, t_adv_s=t_adv))
        exact = t_adv * (1.0 - math.exp(-0.9 / t_adv))
        assert math.isclose(got, exact, rel_tol=1e-11), f"t_adv={t_adv}: {got} vs {exact}"

    # High-energy Gaussian injection peak beyond tau = 45 must NOT be truncated away!
    def q_gauss(e: np.ndarray) -> np.ndarray:
        return 1.0e30 * np.exp(-0.5 * ((e - 5.0) / 0.15) ** 2)

    got_g = float(finite_age_escape_spectrum(1.0, q_gauss, 1.0, np.inf, 10.0, t_adv_s=1.0 / 60.0))
    ref_g, _ = quad(
        lambda ep: float(q_gauss(np.array([ep]))[0]) * math.exp(-60.0 * (1.0 - 1.0 / ep)),
        1.0,
        10.0,
        points=[5.0],
        epsabs=0.0,
        epsrel=1e-12,
    )
    assert math.isclose(got_g, ref_g, rel_tol=1e-10)
