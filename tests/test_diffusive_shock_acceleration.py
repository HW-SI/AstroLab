"""Unit tests for astrolab.diffusive_shock_acceleration."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate, special

from astrolab import diffusive_shock_acceleration as dsa


def test_pressure_integral_and_normalization_closure() -> None:
    x_min, x_max = 1.0e-2, 1.0e5
    # Exact analytic asinh check at alpha = 4
    i4 = dsa.pressure_integral(4.0, x_min, x_max)
    assert np.isclose(i4, math.asinh(x_max) - math.asinh(x_min), rtol=1e-13, atol=0.0)
    # Continuity through alpha = 4
    i4_eps = dsa.pressure_integral(4.0 + 1e-7, x_min, x_max)
    assert np.isclose(i4_eps, i4, rtol=1e-5, atol=0.0)
    # Exact asymptotic upper bound for alpha = 4.3: 0.5 * B(0.35, 0.15)
    i43_inf = 0.5 * float(special.beta(0.35, 0.15))
    i43_wide = dsa.pressure_integral(4.3, 1.0e-10, 1.0e12)
    assert np.isclose(i43_wide, i43_inf, rtol=1e-3, atol=0.0)

    # Direct quadrature of CR pressure: (4 pi / 3) int p^3 v f(p) dp == xi_CR * rho * v_sh^2
    rho = 2.0e-24
    v_sh = 3.0e8
    xi_cr = 0.1
    norm_a, _ = dsa.pressure_normalization(xi_cr, rho, v_sh, alpha=4.2, x_min=x_min, x_max=x_max)
    m = dsa.M_P_G
    c = dsa.C_CGS

    def _p_integrand(ln_x: float) -> float:
        x = math.exp(ln_x)
        p = x * m * c
        v = c * x / math.hypot(1.0, x)
        f = norm_a * (x ** (-4.2))
        return (4.0 * math.pi / 3.0) * (p**4) * v * f  # dp = p d(ln x)

    p_cr, _ = integrate.quad(
        _p_integrand, math.log(x_min), math.log(x_max), epsabs=0.0, epsrel=1e-12
    )
    assert np.isclose(p_cr, xi_cr * rho * v_sh * v_sh, rtol=1e-10, atol=0.0)


def test_magnetic_field_scalings_and_compression() -> None:
    rho = np.full(4, 1.27 * dsa.M_P_G)
    v = np.array([1.0e8, 2.0e8, 5.0e8, 1.0e9])
    b0 = 3.0e-6

    b1_b4, b2_b4 = dsa.bell_amplified_field(rho, v, xi_cr=0.1, alpha=4.0, i_alpha=14.0, chi=3.0)
    assert np.allclose(b2_b4 / b1_b4, math.sqrt(11.0), rtol=1e-13, atol=0.0)
    q2_b4 = (b2_b4**2) / (8.0 * math.pi * rho)
    slope_b4 = np.log10(q2_b4[-1] / q2_b4[0]) / np.log10(v[-1] / v[0])
    assert np.isclose(slope_b4, 3.0, rtol=1e-12, atol=0.0)

    _, b2_b43 = dsa.bell_amplified_field(rho, v, xi_cr=0.1, alpha=4.3, i_alpha=6.6667, chi=3.0)
    q2_b43 = (b2_b43**2) / (8.0 * math.pi * rho)
    slope_b43 = np.log10(q2_b43[-1] / q2_b43[0]) / np.log10(v[-1] / v[0])
    assert np.isclose(slope_b43, 2.7, rtol=1e-12, atol=0.0)

    _, b2_mod = dsa.resonant_amplified_field(rho, v, xi_cr=0.1, b0_g=b0, modified=True)
    q2_mod = (b2_mod**2) / (8.0 * math.pi * rho)
    slope_mod = np.log10(q2_mod[-1] / q2_mod[0]) / np.log10(v[-1] / v[0])
    assert np.isclose(slope_mod, 2.0, rtol=1e-12, atol=0.0)

    _, b2_res = dsa.resonant_amplified_field(rho, v, xi_cr=0.1, b0_g=b0, modified=False)
    q2_res = (b2_res**2) / (8.0 * math.pi * rho)
    slope_res = np.log10(q2_res[-1] / q2_res[0]) / np.log10(v[-1] / v[0])
    assert np.isclose(slope_res, 1.0, rtol=1e-12, atol=0.0)


def test_bell_max_momentum_and_electron_balance() -> None:
    r_sh = 11.457 * 3.085677581491367e18
    v_sh = 2.2619e7
    rho = 1.27 * dsa.M_P_G
    p_max_p = dsa.bell_max_momentum(r_sh, v_sh, rho, xi_cr=0.1, alpha=4.0, chi=3.0)
    x_root = p_max_p / (dsa.M_P_G * dsa.C_CGS)
    i_val = dsa.pressure_integral(4.0, 3.0 * v_sh / dsa.C_CGS, x_root)
    rhs = (
        (3.0 * dsa.E_CHARGE_ESU * r_sh / (10.0 * dsa.M_P_G * dsa.C_CGS**2))
        * (math.sqrt(4.0 * math.pi * rho) / dsa.C_CGS)
        * (0.1 * v_sh * v_sh / i_val)
    )
    assert np.isclose(x_root, rhs, rtol=1e-11, atol=0.0)

    # Electron balance check: t_acc(p_max_e) == t_loss_eff(p_max_e) in radiative regime
    b1 = 50.0e-6
    b2 = math.sqrt(11.0) * b1
    t_age = 2000.0 * 365.25 * 86400.0
    p_e, regime = dsa.radiative_max_electron_momentum(3.0e8, b1, b2, t_age)
    assert regime == "radiative"
    t_acc = float(dsa.bohm_acceleration_time(p_e, 3.0e8, b1, b2))
    # Independent residence-time-weighted loss timescale
    r = 4.0
    w1, w2 = 1.0 / b1, r / b2
    b_pref = (4.0 * dsa.SIGMA_T_CM2) / (3.0 * dsa.M_E_G**2 * dsa.C_CGS**2)
    b_eff = (w1 * b_pref * b1**2 / (8 * math.pi) + w2 * b_pref * b2**2 / (8 * math.pi)) / (w1 + w2)
    t_loss = 1.0 / (b_eff * p_e)
    assert np.isclose(t_acc, t_loss, rtol=1e-12, atol=0.0)

    # Age-limited regime when field is weak and age is short
    p_e_age, reg_age = dsa.radiative_max_electron_momentum(1.0e8, 3.0e-6, 1.0e-5, 1.0e9)
    assert reg_age == "age"
    assert np.isclose(
        float(dsa.bohm_acceleration_time(p_e_age, 1.0e8, 3.0e-6, 1.0e-5)), 1.0e9, rtol=1e-12
    )


def test_free_escape_spectrum_exact_escape_identity() -> None:
    p_inj = 1.0e-2
    p_max = 1.0e3
    alpha = 4.3
    p = np.geomspace(1.0, 5.0e3, 400)
    f = dsa.free_escape_spectrum(p, p_inj, p_max, alpha=alpha, norm_a=2.5)

    # Low-momentum exact power law: f(p) == norm_a * (p / p_inj)^(-alpha)
    low = p < 0.02 * p_max
    assert np.allclose(f[low], 2.5 * np.power(p[low] / p_inj, -alpha), rtol=1e-12, atol=0.0)

    # Exact Caprioli+2009 escape identity: -d/d(ln p)[p^alpha f(p)] == alpha * p^alpha * f(p) * G(p)
    eps = 1e-5
    p_test = np.geomspace(0.15 * p_max, 2.5 * p_max, 40)
    f_p = dsa.free_escape_spectrum(p_test * (1.0 + eps), p_inj, p_max, alpha=alpha, norm_a=2.5)
    f_m = dsa.free_escape_spectrum(p_test * (1.0 - eps), p_inj, p_max, alpha=alpha, norm_a=2.5)
    f_0 = dsa.free_escape_spectrum(p_test, p_inj, p_max, alpha=alpha, norm_a=2.5)
    lhs = -(
        ((p_test * (1.0 + eps)) ** alpha) * f_p - ((p_test * (1.0 - eps)) ** alpha) * f_m
    ) / math.log((1.0 + eps) / (1.0 - eps))
    rhs = alpha * (p_test**alpha) * f_0 * dsa.escape_kernel(p_test, p_max)
    assert np.allclose(lhs, rhs, rtol=1e-7, atol=0.0)

    # Electron radiative cutoff matches Zirakashvili & Aharonian (2007)
    fe = dsa.radiative_cutoff_electron_spectrum(p, f, p_max_e_cgs=500.0, k_ep=1.0e-3)
    assert np.all(np.isfinite(fe)) and np.all(fe >= 0.0)
    assert np.allclose(fe[p < 5.0], 1.0e-3 * f[p < 5.0], rtol=1e-4, atol=0.0)


def test_dsa_validation() -> None:
    with pytest.raises(ValueError):
        dsa.pressure_integral(4.0, 10.0, 5.0)
    with pytest.raises(ValueError):
        dsa.bell_amplified_field(1e-24, 1e8, xi_cr=0.1, alpha=3.0, i_alpha=10.0)
    with pytest.raises(ValueError):
        dsa.bohm_acceleration_time(1.0, 1e8, 1e-5, 1e-5, compression_ratio=1.0)
    # Sub-Bohm eta < 1 must be rejected
    with pytest.raises(ValueError):
        dsa.bohm_acceleration_time(1.0, 1e8, 1e-5, 1e-5, eta1=0.5)
    with pytest.raises(ValueError):
        dsa.radiative_max_electron_momentum(1e8, 1e-5, 1e-5, 1e10, eta2=0.5)
    # Deep cutoff tail must underflow cleanly to exact 0.0 (no artificial floor plateau)
    f_deep = dsa.free_escape_spectrum(np.array([1e6]), 1.0, 10.0, alpha=4.0, norm_a=1.0)
    assert float(f_deep[0]) == 0.0
    # Unphysical tiny shock with no Bell root above x_min must raise ValueError (both modes)
    with pytest.raises(ValueError):
        dsa.bell_max_momentum(1.0, 1e5, 1e-30, xi_cr=1e-6, alpha=4.0)
    with pytest.raises(ValueError):
        dsa.bell_max_momentum(1.0, 1e5, 1e-30, xi_cr=1e-6, alpha=4.0, i_override=14.0)
