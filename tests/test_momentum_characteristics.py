"""Unit tests for astrolab.momentum_characteristics."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate

from astrolab import momentum_characteristics as mc


def test_characteristic_map_and_jacobian_vs_dop853_ode() -> None:
    """Verify exact forward/inverse map & Jacobian against DOP853 variational ODE."""
    t_start = 1.0e10
    t_end = 5.0e11
    t_grid = np.geomspace(t_start, t_end, 4000)

    # Power-law adiabatic decay L_ref(t) = (t/t0)^(-0.4) and B(t) = B0 * (t/t0)^(-0.9)
    l_ref = np.power(t_grid / t_start, -0.4)
    b_t = 2.0e-4 * np.power(t_grid / t_start, -0.9)
    b_syn = mc.synchrotron_ic_loss_coeff(b_t, u_ph_erg_cm3=0.0)
    b_ic = float(mc.synchrotron_ic_loss_coeff(0.0, u_ph_erg_cm3=4.17e-13))

    for history in ("current", "flux_freezing", "frozen_injection"):
        j_arr = mc.separable_cooling_integral(
            t_grid, l_ref, b_syn, b_ic_time=b_ic, field_history=history
        )
        l_to_end = float(l_ref[-1] / l_ref[0])
        j_val = float(j_arr[0])

        # Integrate forward coupled ODE (p, dp/dp0) via DOP853 from t_start to t_end
        p0_test = 1.0e-11  # g cm/s (~ 200 GeV/c)

        def _rhs(s: float, y: np.ndarray) -> np.ndarray:
            p, sens = y[0], y[1]
            dlnl_ds = -0.4 / s
            l_st = (s / t_start) ** (-0.4)
            if history == "current":
                b_loc = 2.0e-4 * (s / t_start) ** (-0.9)
            elif history == "flux_freezing":
                b_loc = 2.0e-4 * (l_st**2)
            else:
                b_loc = 2.0e-4
            b_tot = float(mc.synchrotron_ic_loss_coeff(b_loc, u_ph_erg_cm3=4.17e-13))
            dp = p * dlnl_ds - b_tot * p * p
            dsens = (dlnl_ds - 2.0 * b_tot * p) * sens
            return np.array([dp, dsens])

        sol = integrate.solve_ivp(
            _rhs, (t_start, t_end), np.array([p0_test, 1.0]), method="DOP853", rtol=1e-12, atol=0.0
        )
        assert sol.success
        p_ode = float(sol.y[0, -1])
        dp_dp0_ode = float(sol.y[1, -1])

        p_analytic = float(mc.linear_quadratic_loss_map(p0_test, l_to_end, j_val))
        p_inv, jac_inv, valid = mc.inverse_momentum_jacobian(p_analytic, l_to_end, j_val)
        assert bool(valid)
        assert np.isclose(p_analytic, p_ode, rtol=1e-6, atol=0.0)
        assert np.isclose(float(p_inv), p0_test, rtol=1e-12, atol=0.0)
        assert np.isclose(float(jac_inv), 1.0 / dp_dp0_ode, rtol=1e-6, atol=0.0)


def test_downstream_particle_number_conservation() -> None:
    """Verify exact total particle number conservation under adiabatic + radiative cooling."""
    t_grid = np.linspace(1.0e10, 5.0e11, 60)
    w_t = np.full_like(t_grid, 1.0e48)
    l_ref = np.power(t_grid / t_grid[0], -0.3)
    l_to_end = l_ref[-1] / l_ref
    b_syn = mc.synchrotron_ic_loss_coeff(np.full_like(t_grid, 4.0e-5))
    j_to_end = mc.separable_cooling_integral(t_grid, l_ref, b_syn, field_history="current")

    # Compactly supported smooth log-normal injection spectrum so zero boundary outflow occurs
    p_grid = np.geomspace(1.0e-15, 1.0e-10, 800)
    p_peak = 3.0e-13
    sigma = 0.6

    def _eval_f(idx: int, p_in: np.ndarray) -> np.ndarray:
        del idx
        # dN/dp = 4 pi p^2 f(p) is log-normal centered at p_peak
        ln_r = np.log(p_in / p_peak)
        return np.exp(-0.5 * (ln_r / sigma) ** 2) / (4.0 * math.pi * p_in * p_in * p_in)

    # Pure adiabatic conservation
    n_loss_ad = mc.accumulate_cooled_spectrum(
        t_grid, w_t, p_grid, l_to_end, np.zeros_like(t_grid), _eval_f
    )
    # Adiabatic + synchrotron cooling conservation
    n_loss_rad = mc.accumulate_cooled_spectrum(t_grid, w_t, p_grid, l_to_end, j_to_end, _eval_f)

    # Exact total injected particle count: int_t W(t) dt * int_p 4 pi p^2 f(p) dp
    f_ref = _eval_f(0, p_grid)
    n_per_vol = float(np.trapezoid(4.0 * math.pi * p_grid * p_grid * f_ref, p_grid))
    n_inj_total = float(np.trapezoid(w_t, t_grid)) * n_per_vol
    n_out_ad = float(np.trapezoid(4.0 * math.pi * p_grid * p_grid * n_loss_ad, p_grid))
    n_out_rad = float(np.trapezoid(4.0 * math.pi * p_grid * p_grid * n_loss_rad, p_grid))

    assert np.isclose(n_out_ad, n_inj_total, rtol=2e-4, atol=0.0)
    assert np.isclose(n_out_rad, n_inj_total, rtol=2e-4, atol=0.0)
    # Cooling shifts particles downward: mean momentum must strictly decrease
    mean_p_ad = float(np.trapezoid(4.0 * math.pi * (p_grid**3) * n_loss_ad, p_grid)) / n_out_ad
    mean_p_rad = float(np.trapezoid(4.0 * math.pi * (p_grid**3) * n_loss_rad, p_grid)) / n_out_rad
    assert mean_p_rad < mean_p_ad


def test_significant_outflow_particle_conservation() -> None:
    """Verify exact particle conservation when ~40% of cooled particles exit below p_grid[0]."""
    t_grid = np.linspace(1.0e10, 4.0e11, 50)
    w_t = np.full_like(t_grid, 1.0e48)
    l_ref = np.power(t_grid / t_grid[0], -0.4)
    l_to_end = l_ref[-1] / l_ref
    b_syn = mc.synchrotron_ic_loss_coeff(np.full_like(t_grid, 8.0e-5))
    j_to_end = mc.separable_cooling_integral(t_grid, l_ref, b_syn, field_history="current")

    # Truncate p_grid above the cooled peak so a substantial fraction exits below p_lo
    p_lo = 1.8e-13
    p_grid = np.geomspace(p_lo, 1.0e-10, 600)
    p_peak = 3.0e-13
    sigma = 0.5

    def _eval_f(idx: int, p_in: np.ndarray) -> np.ndarray:
        del idx
        ln_r = np.log(p_in / p_peak)
        return np.exp(-0.5 * (ln_r / sigma) ** 2) / (4.0 * math.pi * (p_in**3))

    n_rad = mc.accumulate_cooled_spectrum(t_grid, w_t, p_grid, l_to_end, j_to_end, _eval_f)
    n_in_grid = float(np.trapezoid(4.0 * math.pi * p_grid * p_grid * n_rad, p_grid))

    # Exact total injected over full support (analytical Gaussian integral = sqrt(2 pi) * sigma)
    n_inj_total = float(np.trapezoid(w_t, t_grid)) * math.sqrt(2.0 * math.pi) * sigma

    # Exact outflow below p_lo: particles injected with p' < p_cut(t) where L p' / (1 + J p') < p_lo
    dt = np.diff(t_grid)
    tw = np.zeros_like(t_grid)
    tw[0] = 0.5 * dt[0]
    tw[-1] = 0.5 * dt[-1]
    tw[1:-1] = 0.5 * (dt[:-1] + dt[1:])
    n_outflow = 0.0
    for i in range(t_grid.size):
        denom = float(l_to_end[i] - j_to_end[i] * p_lo)
        if denom <= 0.0:
            # All particles injected at t_i cool below p_lo
            frac_below = 1.0
        else:
            p_cut = p_lo / denom
            z = math.log(p_cut / p_peak) / (math.sqrt(2.0) * sigma)
            frac_below = 0.5 * (1.0 + math.erf(z))
        n_outflow += float(tw[i] * w_t[i]) * math.sqrt(2.0 * math.pi) * sigma * frac_below

    assert 0.20 < n_outflow / n_inj_total < 0.85
    assert np.isclose(n_in_grid + n_outflow, n_inj_total, rtol=2e-4, atol=0.0)


def test_characteristics_cutoff_and_validation() -> None:
    # Momenta above L / J must return valid=False, p_init=nan, jac=0
    p_init, jac, valid = mc.inverse_momentum_jacobian(np.array([0.5, 1.5]), 1.0, 1.0)
    assert valid[0] and not valid[1]
    assert np.isclose(p_init[0], 1.0, rtol=1e-13) and math.isnan(float(p_init[1]))
    assert np.isclose(jac[0], 4.0, rtol=1e-13) and jac[1] == 0.0

    with pytest.raises(ValueError):
        mc.separable_cooling_integral(
            np.array([1.0, 2.0]), np.array([1.0, 0.9]), np.array([0.1, 0.1]), field_history="bad"
        )
    with pytest.raises(ValueError):
        mc.adiabatic_expansion_factor(-1.0, 1.0)
    # Reject NaN in time_s and bad callback outputs in accumulate_cooled_spectrum
    with pytest.raises(ValueError):
        mc.accumulate_cooled_spectrum(
            np.array([1.0, np.nan]),
            np.array([1.0, 1.0]),
            np.array([1.0, 2.0]),
            np.array([1.0, 1.0]),
            np.array([0.0, 0.0]),
            lambda i, p: np.ones_like(p),
        )
    with pytest.raises(ValueError):
        mc.accumulate_cooled_spectrum(
            np.array([1.0, 2.0]),
            np.array([1.0, 1.0]),
            np.array([1.0, 2.0]),
            np.array([1.0, 1.0]),
            np.array([0.0, 0.0]),
            lambda i, p: -np.ones_like(p),
        )
    with pytest.raises(ValueError):
        mc.accumulate_cooled_spectrum(
            np.array([1.0, 2.0]),
            np.array([1.0, 1.0]),
            np.array([1.0, 2.0]),
            np.array([1.0, 1.0]),
            np.array([0.0, 0.0]),
            lambda i, p: np.ones((p.size, 1)),
        )
