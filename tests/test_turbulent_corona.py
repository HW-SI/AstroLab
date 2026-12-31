"""Unit tests for astrolab.turbulent_corona."""

from __future__ import annotations

import numpy as np

from astrolab.coronal_reconnection import gravitational_radius_cm
from astrolab.turbulent_corona import (
    build_turbulent_corona_state,
    compute_turbulent_corona_spectrum,
    coronal_radius_powerlaw,
    coronal_radius_step,
    schwarzschild_radius_cm,
    solve_chang_cooper_steady_state,
)


def test_schwarzschild_convention_and_radius_prescriptions() -> None:
    """Explicit R_S = 2 r_g check (R_cal=3 => 6 r_g) and PL/step prescriptions."""
    m_bh = 1.0e7
    r_s = float(schwarzschild_radius_cm(m_bh))
    r_g = float(gravitational_radius_cm(m_bh))
    assert np.isclose(r_s, 2.0 * r_g, rtol=1e-12)
    # R_cal = 3 corresponds to R_tilde_Karavola = 6 r_g
    assert np.isclose(3.0 * r_s / r_g, 6.0, rtol=1e-12)

    assert np.isclose(float(coronal_radius_powerlaw(0.46)), 3.0, rtol=1e-12)
    assert np.isclose(float(coronal_radius_powerlaw(10.0)), 3.0, rtol=1e-12)  # lower clamp
    assert np.isclose(float(coronal_radius_powerlaw(1.0e-5)), 30.0, rtol=1e-12)  # upper clamp

    assert float(coronal_radius_step(0.39)) == 30.0
    assert float(coronal_radius_step(0.40)) == 3.0


def test_plasma_state_magnetic_closure_and_nr_luminosity() -> None:
    """Verify U_B = P_th / beta, sigma_p = 1/(3 R_cal beta), and NR L_B scaling."""
    st = build_turbulent_corona_state(1.0e44, 0.1, k_x=20.0, r_cal=30.0, alpha=0.1, beta=1.0)
    u_b = st.b_gauss**2 / (8.0 * np.pi)
    assert np.isclose(u_b, st.p_th_erg_cm3 / 1.0, rtol=1e-12)
    assert np.isclose(st.sigma_p, 1.0 / (3.0 * 30.0 * 1.0), rtol=1e-3)
    # For R_cal=30, beta=1 -> sigma_p ~ 0.011 << 1 so exact L_B matches NR formula within 1%
    assert np.isclose(st.l_b_erg_s, st.l_b_nr_erg_s, rtol=0.015)


def test_chang_cooper_positivity_conservation_and_analytic_slopes() -> None:
    """Chang-Cooper solver must be non-negative, conserve particles, and match 3-q slope."""
    y = np.linspace(0.0, 16.0, 321)  # E from 1 to e^16
    dy = float(y[1] - y[0])
    e = np.exp(y)

    for q in (5.0 / 3.0, 2.0):
        # Pure diffusion A(E) = A0 * E^(q - 2) with high-energy escape sink (constant upward flux)
        a_rate = 1.0 * np.power(e / 100.0, q - 2.0)
        r_cool = np.zeros_like(e)
        r_esc = np.where(e > 5.0e5, 1.0e4, 1.0e-8)
        q_inj = np.zeros_like(e)
        idx_inj = int(np.argmin(np.abs(e - 100.0)))
        q_inj[idx_inj] = 1.0 / dy

        u = solve_chang_cooper_steady_state(y, a_rate, r_cool, r_esc, q_inj)
        assert np.all(u >= 0.0)

        # Exact discrete particle conservation: sum_i (r_esc * u) dy == sum_i q_inj dy
        n_esc = float(np.sum(r_esc * u) * dy)
        n_inj = float(np.sum(q_inj) * dy)
        assert np.isclose(n_esc, n_inj, rtol=1e-6)

        # Well-conditioned moderate escape gives machine-precision conservation (<1e-12)
        u_mod = solve_chang_cooper_steady_state(y, a_rate, r_cool, np.full_like(e, 1.0e-2), q_inj)
        assert np.isclose(float(np.sum(1.0e-2 * u_mod) * dy), n_inj, rtol=1e-12)

        # Constant-flux regime above injection: u = E n_E ~ E^(2 - q) => E u = E^2 n_E ~ E^(3 - q)
        mask_hi = (e > 300.0) & (e < 2.0e4)
        slope_hi, _ = np.polyfit(y[mask_hi], np.log(e[mask_hi] * u[mask_hi]), 1)
        assert np.isclose(slope_hi, 3.0 - q, atol=0.08)

        # Below injection (zero flux): u ~ E^3 => d ln u / dy ~ 3
        mask_lo = (e > 3.0) & (e < 40.0)
        slope_lo, _ = np.polyfit(y[mask_lo], np.log(u[mask_lo]), 1)
        assert np.isclose(slope_lo, 3.0, atol=0.05)

        # Cooling-wall zero-escape pileup limit gives Wien equilibrium E u ~ E^4
        r_cool_wall = 1.0e2 * np.power(e / 5.0e5, 4.0)
        u_pileup = solve_chang_cooper_steady_state(
            y, a_rate, r_cool_wall, np.full_like(e, 1.0e-8), q_inj
        )
        slope_pileup, _ = np.polyfit(y[mask_hi], np.log(e[mask_hi] * u_pileup[mask_hi]), 1)
        assert np.isclose(slope_pileup, 4.0, atol=0.05)


def test_pp_neutrino_yield_exact_half_and_grid_convergence() -> None:
    """Pure-pp neutrino power equals 0.5 * L_{pp,loss}; 1 TeV injection is grid-invariant."""
    from astrolab.hadronic_pp import M_PROTON_GEV, pp_inelastic_cross_section
    from astrolab.photomeson import C_CGS, GEV_TO_ERG
    from astrolab.turbulent_corona import MB_TO_CM2

    spec_pp = compute_turbulent_corona_spectrum(
        4.0e43,
        0.457,
        k_x=14.39845,
        r_cal=3.0,
        q=5.0 / 3.0,
        eta_tur=18.0,
        f_inj_1tev=4.0e-5,
        alpha=0.1,
        beta=1.0,
        n_p_grid=109,
        include_pgamma=False,
        include_pp=True,
        include_meson_cooling=False,
    )
    y = np.log(spec_pp.eps_p_gev)
    ep_erg = spec_pp.eps_p_gev * GEV_TO_ERG
    tp = np.maximum(spec_pp.eps_p_gev - M_PROTON_GEV, 0.0)
    r_pp = 0.5 * spec_pp.state.n_p_cm3 * C_CGS * (pp_inelastic_cross_section(tp) * MB_TO_CM2)
    l_pp_loss = spec_pp.state.volume_cm3 * float(np.trapezoid(spec_pp.u_p_cm3 * ep_erg * r_pp, y))
    l_nu_tot = float(np.trapezoid(spec_pp.nu_sed_erg_s, np.log(spec_pp.eps_nu_gev)))
    assert np.isclose(l_nu_tot, 0.5 * l_pp_loss, rtol=1e-12)

    # Two-point conservative 1 TeV deposition: 109 (aligned) vs 110 (off-node) vs 217 agree <1%
    vals = [
        compute_turbulent_corona_spectrum(
            4.0e43,
            0.457,
            k_x=14.39845,
            r_cal=3.0,
            q=5.0 / 3.0,
            eta_tur=18.0,
            f_inj_1tev=4.0e-5,
            alpha=0.1,
            beta=1.0,
            n_p_grid=np_n,
        ).l_nu_1_100_tev_erg_s
        for np_n in (109, 110, 217)
    ]
    assert abs(vals[0] - vals[2]) / vals[2] < 0.01
    assert abs(vals[1] - vals[2]) / vals[2] < 0.02


def test_ngc1068_and_mkm20_single_source_spectra() -> None:
    """Single-source corona solver recovers physical MKM20 & NGC 1068 scales."""
    spec = compute_turbulent_corona_spectrum(
        4.0e43,
        0.457,
        k_x=14.39845,
        r_cal=3.0,
        q=5.0 / 3.0,
        eta_tur=18.0,
        f_inj_1tev=4.0e-5,
        alpha=0.1,
        beta=1.0,
    )
    assert np.all(spec.u_p_cm3 >= 0.0)
    assert np.all(spec.nu_sed_erg_s >= 0.0)
    # NGC 1068 Model A' benchmark: L_nu(1-100 TeV) ~ (0.4-0.5)e42 erg/s
    assert 2.0e41 < spec.l_nu_1_100_tev_erg_s < 1.0e42
    # Thermal X-ray 2-10 keV luminosity must match input L_X = 4e43 erg/s
    e_fine = np.geomspace(2.0e-6, 1.0e-5, 100)
    sed_fine = np.exp(
        np.interp(
            np.log(e_fine),
            np.log(spec.eps_gamma_gev),
            np.log(np.maximum(spec.thermal_xray_sed_erg_s, 1.0e-300)),
        )
    )
    lx_rec = float(np.trapezoid(sed_fine, np.log(e_fine)))
    assert np.isclose(lx_rec, 4.0e43, rtol=5e-3)
