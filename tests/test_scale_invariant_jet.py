"""Unit tests for `astrolab.scale_invariant_jet`."""

from __future__ import annotations

import numpy as np
import pytest

from astrolab import scale_invariant_jet as sij


def test_hs03_canonical_limits_and_eq6_factor_of_two() -> None:
    # Canonical Falcke & Biermann (1995) / Markoff+2003 limit: p = 2, alpha_thick = 0, q = 2
    ex = sij.hs03_break_vs_luminosity_exponents(2.0, 0.0, accretion_exponent_q=2.0)
    assert ex.dln_nub_dln_mdot == pytest.approx(2.0 / 3.0, rel=1e-14)
    assert ex.dln_nub_dln_mass == pytest.approx(-1.0 / 3.0, rel=1e-14)
    assert ex.dln_lnu_dln_mdot == pytest.approx(17.0 / 12.0, rel=1e-14)
    assert ex.dln_lnu_dln_mass == pytest.approx(17.0 / 12.0, rel=1e-14)
    assert ex.dln_nub_dln_lnu_const_m == pytest.approx(8.0 / 17.0, rel=1e-14)
    assert ex.dln_nub_dln_lnu_const_mdot == pytest.approx(-4.0 / 17.0, rel=1e-14)
    assert ex.dln_nub_dln_lx == pytest.approx(1.0 / 3.0, rel=1e-14)
    assert ex.dln_lnu_dln_lx == pytest.approx(17.0 / 24.0, rel=1e-14)

    # Exact HS03 mass exponent reproduces Russell+2013 Eq. (9) numerator (-6),
    # whereas literal Russell+2013 Eq. (6) typo yields 2x steeper mass slope (-12).
    for p in (2.0, 2.5, 3.0):
        for ath in (0.0, 0.25, 0.5):
            ex_exact = sij.hs03_break_vs_luminosity_exponents(p, ath, convention="exact")
            ex_typo = sij.hs03_break_vs_luminosity_exponents(p, ath, convention="russell2013_eq6")
            eq9_formula = (-6.0 / (17.0 + 4.0 * ath)) * ((p + 2.0) / (p + 4.0))
            assert ex_exact.dln_nub_dln_lnu_const_mdot == pytest.approx(eq9_formula, rel=1e-14)
            assert ex_typo.dln_nub_dln_lnu_const_mdot == pytest.approx(2.0 * eq9_formula, rel=1e-14)

    # Exact HS03 arbitrary-p luminosity scaling vs Russell+2013 Eq. (7) (fixed p = 2)
    assert sij.hs03_monochromatic_luminosity_exponents(
        0.0, p=2.0, formula="hs03_general"
    ) == pytest.approx((17.0 / 12.0, 17.0 / 12.0), rel=1e-14)
    assert sij.hs03_monochromatic_luminosity_exponents(
        0.0, p=3.0, formula="hs03_general"
    ) == pytest.approx((19.0 / 14.0, 19.0 / 14.0), rel=1e-14)
    assert sij.hs03_monochromatic_luminosity_exponents(
        0.5, p=3.0, formula="hs03_general"
    ) == pytest.approx(((19.0 - 4.5) / 14.0, (19.0 + 2.5) / 14.0), rel=1e-14)
    ex_gen = sij.hs03_break_vs_luminosity_exponents(3.0, 0.5, luminosity_formula="hs03_general")
    assert ex_gen.dln_nub_dln_lnu_const_m == pytest.approx(18.0 / 29.0, rel=1e-14)

    # Mass scatter across 3-30 M_sun (factor 10): exact [2.154, 2.276] vs Eq.6 typo [4.642, 5.179]
    assert sij.mass_scatter_factor(3.0, 30.0, 3.0, convention="exact") == pytest.approx(
        10.0 ** (5.0 / 14.0), rel=1e-14
    )
    assert sij.mass_scatter_factor(3.0, 30.0, 3.0, convention="russell2013_eq6") == pytest.approx(
        10.0 ** (5.0 / 7.0), rel=1e-14
    )


def test_hs03_envelopes_alternative_scenarios_and_beta_inversion() -> None:
    env = sij.hs03_exponent_envelope((2.0, 3.0), (0.0, 0.5), accretion_exponent_q=2.0)
    # Russell+2013 Eqs. (10) & (11): 0.53 +/- 0.08 and -0.23 +/- 0.02
    assert abs(env["dln_nub_dln_lnu_const_m"].mid - 0.5346) < 1e-3
    assert abs(env["dln_nub_dln_lnu_const_m"].half_width - 0.0808) < 1e-3
    assert abs(env["dln_nub_dln_lnu_const_mdot"].mid - (-0.2313)) < 1e-3
    assert abs(env["dln_nub_dln_lnu_const_mdot"].half_width - 0.0208) < 1e-3

    # Radiatively efficient inflow (q = 1): nu_b ~ L_X^(2/3) for p = 2
    ex_eff = sij.hs03_break_vs_luminosity_exponents(2.0, 0.0, accretion_exponent_q=1.0)
    assert ex_eff.dln_nub_dln_lx == pytest.approx(2.0 / 3.0, rel=1e-14)

    # Disc-anchored FAZ (R_FAZ ~ R_disc ~ L_X^-1/3 -> zeta = -1/3): nu_b ~ L_X^(2/3)
    ex_faz = sij.hs03_break_vs_luminosity_exponents(
        2.0, 0.0, accretion_exponent_q=2.0, r_faz_lx_exponent=-1.0 / 3.0
    )
    assert ex_faz.dln_nub_dln_lx == pytest.approx(2.0 / 3.0, rel=1e-14)

    # Variable jet radiative efficiency inversion (Russell+2013 §3.2.3: slope 0.05 -> beta = 11.92)
    inv = sij.invert_efficiency_exponent_beta(
        0.05, p=2.0, alpha_thick=0.0, accretion_exponent_q=2.0
    )
    assert inv.beta == pytest.approx((8.0 / 0.05 - 17.0) / 12.0, rel=1e-14)
    assert inv.implied_dln_lnu_dln_lx == pytest.approx(20.0 / 3.0, rel=1e-14)
    # Round-trip check through hs03_break_vs_luminosity_exponents
    ex_rt = sij.hs03_break_vs_luminosity_exponents(2.0, 0.0, eta_exponent_beta=inv.beta)
    assert ex_rt.dln_nub_dln_lnu_const_m == pytest.approx(0.05, rel=1e-14)
    assert ex_rt.dln_lnu_dln_lx == pytest.approx(inv.implied_dln_lnu_dln_lx, rel=1e-14)


def test_edd_luminosity_and_loglog_scaling_fit() -> None:
    l1 = sij.edd_luminosity_erg_s(1.0, hydrogen_mass_fraction=1.0)
    assert abs(l1 / 1.257e38 - 1.0) < 1e-3
    l_sol = sij.edd_luminosity_erg_s(10.0, hydrogen_mass_fraction=0.70)
    assert l_sol == pytest.approx(10.0 * sij.C_EDD_SOLAR_ERG_S, rel=1e-14)
    l_ovr = sij.edd_luminosity_erg_s(np.array([5.0, 10.0]), c_edd_override=1.38e38)
    assert np.allclose(l_ovr, np.array([6.9e38, 1.38e39]), rtol=1e-14)

    # Exact recovery + deterministic bootstrap
    rng = np.random.default_rng(7)
    lx = np.linspace(31.0, 38.0, 20)
    ly = 34.5 + 0.56 * (lx - 35.0) + rng.normal(0.0, 0.08, size=lx.size)
    fit = sij.fit_loglog_scaling(lx, ly, x_log10=True, y_log10=True, n_bootstrap=400, seed=123)
    fit_same = sij.fit_loglog_scaling(lx, ly, x_log10=True, y_log10=True, n_bootstrap=400, seed=123)
    assert fit.slope == pytest.approx(fit_same.slope, rel=1e-15)
    assert fit.boot_slope_std == pytest.approx(fit_same.boot_slope_std, rel=1e-15)
    assert abs(fit.slope - 0.56) < 3.0 * fit.slope_err
    assert fit.boot_slope_lo68 < fit.slope < fit.boot_slope_hi68

    # Narrow dynamic range at large offset (doubly centered regression & bootstrap)
    lx_narrow = 35.0 + np.array([0.0, 1.0, 2.0, 3.0]) * 1.0e-6
    ly_narrow = 14.0 + 0.5 * (lx_narrow - 35.0)
    fit_narrow = sij.fit_loglog_scaling(
        lx_narrow, ly_narrow, x_log10=True, y_log10=True, n_bootstrap=50, seed=5
    )
    assert fit_narrow.slope == pytest.approx(0.5, rel=1e-9)
    assert fit_narrow.boot_slope_mean == pytest.approx(0.5, rel=1e-9)


def test_scale_invariant_jet_validation() -> None:
    with pytest.raises(ValueError):
        sij.hs03_break_frequency_exponents(0.8)
    with pytest.raises(ValueError):
        sij.hs03_break_frequency_exponents(2.0, convention="bad")
    with pytest.raises(ValueError):
        sij.hs03_monochromatic_luminosity_exponents(0.0, formula="bad")
    with pytest.raises(ValueError):
        # Straddles pole alpha_thick = 17/8 = 2.125 even when grid does not land on it
        sij.hs03_exponent_envelope((2.0, 3.0), (2.0, 2.3), n_grid=10)
    with pytest.raises(ValueError):
        sij.hs03_exponent_envelope(
            (2.0, 3.0), (2.0, 2.3), luminosity_formula="hs03_general", n_grid=10
        )
    with pytest.raises(ValueError):
        sij.edd_luminosity_erg_s(-1.0)
    with pytest.raises(ValueError):
        sij.edd_luminosity_erg_s(10.0, hydrogen_mass_fraction=1.5)
    with pytest.raises(ValueError):
        sij.mass_scatter_factor(10.0, 5.0, 2.0)
    with pytest.raises(ValueError):
        sij.invert_efficiency_exponent_beta(0.0)
    with pytest.raises(ValueError):
        sij.fit_loglog_scaling([1.0, 2.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        sij.fit_loglog_scaling([-1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        sij.fit_loglog_scaling([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], n_bootstrap=-0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sij.fit_loglog_scaling([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], n_bootstrap=True)
