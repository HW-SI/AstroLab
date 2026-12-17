"""Unit tests for `astrolab.leptonic_bubble`."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate

from astrolab import leptonic_bubble as lb


def test_power_law_injection_normalization_all_indices() -> None:
    edot = 1.0e39
    e_lo = 511.0 * lb.KEV_TO_ERG
    e_hi = 5.0e11 * lb.KEV_TO_ERG  # 500 TeV
    for gamma in (1.0, 1.6, 2.0, 2.5):
        n0, ndot = lb.power_law_injection_norm(edot, e_lo, e_hi, gamma)
        e_int, _ = integrate.quad(
            lambda u: math.exp(u) * math.exp(u) * n0 * (math.exp(u) ** (-gamma)),
            math.log(e_lo),
            math.log(e_hi),
            epsrel=1e-12,
        )
        n_int, _ = integrate.quad(
            lambda u: math.exp(u) * n0 * (math.exp(u) ** (-gamma)),
            math.log(e_lo),
            math.log(e_hi),
            epsrel=1e-12,
        )
        assert np.isclose(e_int, edot, rtol=1e-10)
        assert np.isclose(n_int, ndot, rtol=1e-10)


def test_kn_ic_suppression_thomson_and_kn_limits() -> None:
    e_grid = np.geomspace(1.0e-3, 1.0e4, 40)  # ~1 GeV to ~10^4 erg (~6 PeV)
    p_ic, f_kn = lb.kn_ic_suppression_factor(e_grid, t_rad_k=2.7255)
    assert np.all(np.isfinite(p_ic)) and np.all(p_ic > 0.0)
    # Low-energy electrons (E ~ 1 GeV on CMB) are deep in Thomson limit: f_kn ~ 1
    assert abs(float(f_kn[0]) - 1.0) < 5e-3
    # Ultra-high-energy electrons (E ~ PeV on CMB) are strongly KN-suppressed: f_kn < 0.05
    assert float(f_kn[-1]) < 0.05
    # Strictly decreasing with energy
    assert bool(np.all(np.diff(f_kn) <= 1e-6))


def test_electron_evolution_exact_conservation_adiabatic_and_radiative() -> None:
    edges, centers = lb.build_log_energy_bins(1.0e-7, 1.0e4, 180)
    # Smooth Gaussian-in-log-E packet supported well inside grid
    n0 = np.exp(-0.5 * ((np.log(centers) - math.log(1.0e-1)) / 0.8) ** 2) * 1.0e48
    n_tot_0 = float(np.sum(n0))
    e_tot_0 = float(np.sum(n0 * centers))

    # 1. Pure adiabatic expansion (B = 0, no IC): exact N conservation and E_new == (R0/R1) E_0
    r0, r1 = 1.0e18, 1.5e18
    out_ad = lb.evolve_electron_population_step(edges, n0, r0, r1, b_gauss=0.0, dt_s=1.0e10)
    assert np.isclose(float(np.sum(out_ad["n_bin"])), n_tot_0, rtol=1e-13)
    assert np.isclose(float(out_ad["e_tot_erg"]), e_tot_0 * (r0 / r1), rtol=1e-13)
    assert np.isclose(
        float(out_ad["e_tot_erg"]) + float(out_ad["e_ad_work_erg"]), e_tot_0, rtol=1e-13
    )

    # 2. Pure radiative cooling + injection: exact energy ledger closure
    b_val = 200.0e-6
    dt = 1.0e10
    p_ic, _ = lb.kn_ic_suppression_factor(centers, t_rad_k=2.7255)
    dn_inj = 0.05 * n0
    e_inj = float(np.sum(dn_inj * centers))
    out_rad = lb.evolve_electron_population_step(
        edges,
        n0,
        r0,
        1.05 * r0,
        b_gauss=b_val,
        dt_s=dt,
        dn_inj_bin=dn_inj,
        p_ic_centers_erg_s=p_ic,
        n_substeps=4,
    )
    lhs = float(out_rad["e_tot_erg"]) - e_tot_0
    rhs = (
        e_inj
        - float(out_rad["e_ad_work_erg"])
        - float(out_rad["e_rad_syn_erg"])
        - float(out_rad["e_rad_ic_erg"])
        - float(out_rad["e_below_grid_erg"])
    )
    assert abs(lhs - rhs) / max(e_tot_0, 1e-30) < 1e-12
    assert np.all(out_rad["n_bin"] >= 0.0)


def test_broadband_sed_bolometric_consistency_and_chevalier_min_energy() -> None:
    edges, centers = lb.build_log_energy_bins(1.0e-6, 1.0e3, 120)
    # Power-law electron population E^-1.6 between 10 MeV and 100 TeV
    in_b = (centers >= 1.6e-5) & (centers <= 1.6e2)
    de = edges[1:] - edges[:-1]
    counts = np.where(in_b, 1.0e44 * np.power(centers, -1.6) * de, 0.0)
    b = 50.0e-6
    nu = np.geomspace(1.0e6, 1.0e28, 300)

    syn_iso, ic_iso, tot_iso = lb.bubble_broadband_sed(
        edges, counts, b, nu, synchrotron_kernel="isotropic"
    )
    syn_mono, _, _ = lb.bubble_broadband_sed(
        edges, counts, b, nu, synchrotron_kernel="monochromatic"
    )
    # Bolometric synchrotron luminosity matches sum(counts * P_syn(E)) to < 3%
    l_syn_exact = float(np.sum(counts * lb.SYN_COEFF_PER_G2 * (b**2) * (centers**2)))
    l_syn_iso = float(np.trapezoid(syn_iso, np.log(nu)))
    l_syn_mono = float(np.trapezoid(syn_mono, np.log(nu)))
    assert abs(l_syn_iso - l_syn_exact) / l_syn_exact < 0.03
    assert abs(l_syn_mono - l_syn_exact) / l_syn_exact < 0.05
    assert np.all(tot_iso >= syn_iso) and float(np.max(ic_iso)) > 0.0

    # Radio spectral index for p=1.6 power-law electrons is alpha = -(p-1)/2 = -0.30
    alpha_r, _ = lb.power_law_spectral_index(nu, syn_iso, np.array([1.4e9, 4.8e9, 8.5e9]))
    assert abs(alpha_r - (-0.30)) < 0.03

    # Chevalier (2005) Eq. (46) exact benchmark (950 yr intersection)
    nu_b_ref = 4.9640e15
    l_nub_ref = 3.6688e21
    r_ref = 1.57613885 * 3.085677581491367e18
    e_min, b_min = lb.chevalier_minimum_energy(
        r_ref, nu_b_ref, l_nub_ref, alpha_low=-0.30768, alpha_high=-0.72810
    )
    assert abs(e_min - 1.6674e48) / 1.6674e48 < 1e-3
    assert abs(b_min * 1e6 - 193.06) / 193.06 < 1e-3
    with pytest.raises(ValueError):
        lb.chevalier_minimum_energy(r_ref, nu_b_ref, l_nub_ref, alpha_low=-0.3, alpha_high=-0.4)


def test_lagrangian_zero_diffusion_cooling_and_projection() -> None:
    edges, centers = lb.build_log_energy_bins(1.0e-12, 1.0e3, 120)
    pkt_e0 = np.geomspace(1.0e-5, 1.0e2, 40)
    pkt_n = np.linspace(1.0e42, 2.0e42, 40)
    b_val = 2.0e-4
    dt_step = 1.0e9
    n_steps = 50

    pkt_e = pkt_e0.copy()
    e_rad_tot = 0.0
    for _ in range(n_steps):
        out = lb.evolve_lagrangian_packets(pkt_e, pkt_n, 1.0e18, 1.0e18, b_val, dt_step)
        pkt_e = out["pkt_e_erg"]
        e_rad_tot += float(out["e_rad_syn_erg"])

    # Exact analytic synchrotron solution across 50 steps with zero rebinning diffusion
    e_exact = pkt_e0 / (1.0 + lb.SYN_COEFF_PER_G2 * (b_val**2) * (n_steps * dt_step) * pkt_e0)
    assert np.allclose(pkt_e, e_exact, rtol=1e-12)
    e_start = float(np.sum(pkt_n * pkt_e0))
    e_end = float(np.sum(pkt_n * pkt_e))
    assert abs((e_end - e_start) + e_rad_tot) / e_start < 1e-13

    # Projection onto fixed log bins conserves both N and E to machine precision
    n_bin, n_out, e_out = lb.project_packets_to_bins(pkt_e, pkt_n, edges)
    assert n_out == 0.0 and abs(e_out) == 0.0
    assert abs(float(np.sum(n_bin)) - float(np.sum(pkt_n))) / float(np.sum(pkt_n)) < 1e-13
    assert abs(float(np.sum(n_bin * centers)) - e_end) / e_end < 1e-13


def test_continuous_injection_fast_cooling_steady_state() -> None:
    # Constant B=0.02 G, continuous injection Q(E) ~ E^-1.6 over [511 keV, 500 TeV] for dt=1 yr.
    e_min = 511.0 * lb.KEV_TO_ERG
    e_max = 500.0e9 * lb.KEV_TO_ERG
    g = 1.6
    b_val = 0.02
    dt = 3.15576e7
    edot = 1.0e40
    # Use a broad grid NOT aligned with e_min / e_max to verify zero support-boundary bias!
    edges, centers = lb.build_log_energy_bins(1.0e-11, 2.0e3, 140)
    out = lb.continuous_injection_cooled_bins(
        edges, edot * dt, e_min, e_max, g, 1.0e17, 1.0e17, b_val, dt
    )
    q0, ndot_exact = lb.power_law_injection_norm(edot, e_min, e_max, g)
    n_exact = ndot_exact * dt
    # Exact 0th moment (particle number) AND 1st moment (energy) conservation
    n_got = float(np.sum(out["pkt_n"]) + out["n_below_grid"] + out["n_above_grid"])
    e_got = float(
        out["e_tot_erg"]
        + out["e_rad_syn_erg"]
        + out["e_rad_ic_erg"]
        + out["e_ad_work_erg"]
        + out["e_below_grid_erg"]
        + out["e_above_grid_erg"]
    )
    assert abs(n_got - n_exact) / n_exact < 1e-13
    assert abs(e_got - edot * dt) / (edot * dt) < 1e-13

    # Verify zero particle-number bias across multiple grid resolutions (70, 90, 180, 360)
    for nb in (70, 90, 180, 360):
        e_b, _ = lb.build_log_energy_bins(1.0e-11, 2.0e3, nb)
        o_b = lb.continuous_injection_cooled_bins(
            e_b, 1.0, e_min, e_max, g, 1.0e17, 1.0e17, b_val, dt
        )
        _, n1 = lb.power_law_injection_norm(1.0, e_min, e_max, g)
        n_b_got = float(np.sum(o_b["pkt_n"]) + o_b["n_below_grid"] + o_b["n_above_grid"])
        assert abs(n_b_got - n1) / n1 < 1e-13

    b_syn = lb.SYN_COEFF_PER_G2 * (b_val**2)
    dln_e = np.log(edges[1:] / edges[:-1])
    n_proj, _, _ = lb.project_packets_to_bins(out["pkt_e_erg"], out["pkt_n"], edges)
    n_model = n_proj / (centers * dln_e)
    mask = (centers >= 1.0e9 * lb.KEV_TO_ERG) & (centers <= 100.0e9 * lb.KEV_TO_ERG)
    n_exact_spec = (q0 / (b_syn * centers[mask] ** 2)) * (
        (centers[mask] ** (1.0 - g) - e_max ** (1.0 - g)) / (g - 1.0)
    )
    assert np.allclose(n_model[mask], n_exact_spec, rtol=5e-2)
    l_syn_inst = float(np.sum(out["pkt_n"] * b_syn * (out["pkt_e_erg"] ** 2)))
    assert 0.90 * edot < l_syn_inst < 1.05 * edot


def test_continuous_injection_zero_loss_and_kn_ic_oracle() -> None:
    from scipy.integrate import solve_ivp

    e_min = 511.0 * lb.KEV_TO_ERG
    e_max = 500.0e9 * lb.KEV_TO_ERG
    g = 1.6
    dt = 3.15576e7
    edges, _ = lb.build_log_energy_bins(1.0e-11, 2.0e3, 90)
    _, n_exact = lb.power_law_injection_norm(1.0, e_min, e_max, g)

    # 1. Exact zero-loss limit (B = 0, no IC, fixed radius)
    o0 = lb.continuous_injection_cooled_bins(edges, 1.0, e_min, e_max, g, 1e17, 1e17, 0.0, dt)
    assert abs(float(np.sum(o0["pkt_n"])) - n_exact) / n_exact < 1e-14
    assert abs(float(o0["e_tot_erg"]) - 1.0) < 1e-14
    assert float(o0["e_rad_syn_erg"]) == 0.0 and float(o0["e_ad_work_erg"]) == 0.0

    # 2. Continuity as B -> 0+ and dt / t_cool -> 0
    o_tiny_b = lb.continuous_injection_cooled_bins(
        edges, 1.0, e_min, e_max, g, 1e17, 1e17, 1.0e-12, dt
    )
    o_tiny_dt = lb.continuous_injection_cooled_bins(
        edges, 1.0, e_min, e_max, g, 1e17, 1e17, 1.0e-4, 1.0e-4
    )
    for o_lim in (o_tiny_b, o_tiny_dt):
        assert abs(float(np.sum(o_lim["pkt_n"])) - n_exact) / n_exact < 1e-14
        assert abs(float(o_lim["e_tot_erg"]) - 1.0) < 1e-8
        assert np.allclose(o_lim["pkt_n"], o0["pkt_n"], rtol=1e-6, atol=1e-12)

    # 3b. R3-M1 regression: IC cooling zero at e_max but positive on interior must stay continuous
    e_ic_t = np.geomspace(0.5, 8.0, 41)
    ln_ic_t = np.log(np.array([0.1, 3.0, 4.0, 10.0]))
    b_ic_t = np.array([1.0, 1.0, 0.0, 0.0])
    o_b0 = lb.continuous_injection_cooled_bins(
        e_ic_t, 1.0, 1.0, 4.0, 1.6, 1.0, 1.0, 0.0, 1.0, ln_e_ic_grid=ln_ic_t, b_ic_grid=b_ic_t
    )
    o_btiny = lb.continuous_injection_cooled_bins(
        e_ic_t, 1.0, 1.0, 4.0, 1.6, 1.0, 1.0, 1.0e-12, 1.0, ln_e_ic_grid=ln_ic_t, b_ic_grid=b_ic_t
    )
    assert float(o_b0["e_rad_ic_erg"]) > 0.3
    assert abs(float(o_b0["e_tot_erg"]) - float(o_btiny["e_tot_erg"])) < 1e-10
    assert abs(float(o_b0["e_rad_ic_erg"]) - float(o_btiny["e_rad_ic_erg"])) < 1e-10

    # 3c. R3-M3 + R4-H1 regression: rest-energy floor E >= m_e c^2 never radiated away!
    for mult in (0.5, 1.0, 1.01, 2.0, 10.0):
        e0_val = mult * lb.M_E_C2_ERG
        st1 = lb.evolve_lagrangian_packets(
            np.array([e0_val]), np.array([1.0]), 1e18, 1e18, 1.0, 1e9
        )
        e_fin1 = float(st1["pkt_e_erg"][0])
        e_rad1 = float(st1["e_rad_syn_erg"])
        assert abs((e_fin1 + e_rad1) - e0_val) / e0_val < 1e-14
        if mult <= 1.0:
            assert e_fin1 == pytest.approx(e0_val) and e_rad1 == 0.0
        else:
            assert e_fin1 >= lb.M_E_C2_ERG - 1e-18
            assert e_rad1 <= (e0_val - lb.M_E_C2_ERG) + 1e-18
            # Exact time-step invariance: 1 step == 100 substeps!
            e_cur = np.array([e0_val])
            rad_sub = 0.0
            for _ in range(100):
                st_sub = lb.evolve_lagrangian_packets(e_cur, np.array([1.0]), 1e18, 1e18, 1.0, 1e7)
                e_cur = st_sub["pkt_e_erg"]
                rad_sub += float(st_sub["e_rad_syn_erg"])
            assert abs(float(e_cur[0]) - e_fin1) / e_fin1 < 1e-12
            assert abs(rad_sub - e_rad1) / max(e_rad1, 1e-30) < 1e-12

    # Continuous injection on [m_e c^2, 2 m_e c^2] never radiates rest energy
    edges_rest, _ = lb.build_log_energy_bins(0.5 * lb.M_E_C2_ERG, 4.0 * lb.M_E_C2_ERG, 40)
    ci_rest = lb.continuous_injection_cooled_bins(
        edges_rest, 1.0, lb.M_E_C2_ERG, 2.0 * lb.M_E_C2_ERG, 1.6, 1e18, 1e18, 1.0, 1e9
    )
    _, n_ci_rest = lb.power_law_injection_norm(1.0, lb.M_E_C2_ERG, 2.0 * lb.M_E_C2_ERG, 1.6)
    e_rest_tot = n_ci_rest * lb.M_E_C2_ERG
    assert float(ci_rest["e_tot_erg"]) >= e_rest_tot - 1e-12
    assert float(ci_rest["e_rad_syn_erg"]) <= (1.0 - e_rest_tot) + 1e-12

    # Fixed-grid solver respects rest-energy floor and grouping invariance (1x100 == 2x50 == 100x1)
    mc = lb.M_E_C2_ERG
    for mult_fg in (1.01, 2.0, 10.0):
        edges_fg = mc * mult_fg * (1.5 ** np.arange(-9.5, 5.51))
        counts_fg = np.zeros(len(edges_fg) - 1)
        counts_fg[9] = 1.0  # center[9] == mc * mult_fg exactly
        out_1x100 = lb.evolve_electron_population_step(
            edges_fg, counts_fg, 1.0, 1.0, 1.0, 1.0e9, n_substeps=100
        )
        assert float(out_1x100["e_rad_syn_erg"]) <= mc * (mult_fg - 1.0) * (1.0 + 1e-12)
        assert float(out_1x100["e_tot_erg"]) >= mc * (1.0 - 1e-12)
        n_tot_100 = float(np.sum(out_1x100["n_bin"])) + float(out_1x100["n_rest_res"])
        assert abs(n_tot_100 - 1.0) < 1e-13
        for n_calls, n_sub in ((2, 50), (100, 1)):
            c_cur = counts_fg.copy()
            r_cur = 0.0
            rad_acc = 0.0
            for _ in range(n_calls):
                out_k = lb.evolve_electron_population_step(
                    edges_fg,
                    c_cur,
                    1.0,
                    1.0,
                    1.0,
                    1.0e9 / n_calls,
                    n_substeps=n_sub,
                    n_rest_res=r_cur,
                )
                c_cur = out_k["n_bin"]
                r_cur = float(out_k["n_rest_res"])
                rad_acc += float(out_k["e_rad_syn_erg"])
            assert abs(float(out_k["e_tot_erg"]) - float(out_1x100["e_tot_erg"])) / mc < 1e-12
            assert abs(rad_acc - float(out_1x100["e_rad_syn_erg"])) / mc < 1e-12
            assert abs((float(np.sum(c_cur)) + r_cur) - 1.0) < 1e-13

    # Compression crossing m_e c^2 (downward, on-threshold, upward) is time-step invariant
    for mult_c, r_ratio_c, b_c in (
        (2.0, 0.8, 1.0),
        (2.0, 0.5, 1.0),
        (1.0, 0.5, 0.1),
        (0.8, 0.5, 1.0),
        (0.8, 0.5, 0.1),
    ):
        e0_c = mult_c * mc
        st_c1 = lb.evolve_lagrangian_packets(
            np.array([e0_c]), np.array([1.0]), 1.0, r_ratio_c, b_c, 1.0e9
        )
        e_cur = np.array([e0_c])
        rad_c100 = 0.0
        r_prev = 1.0
        for step_i in range(1, 101):
            r_nxt = r_ratio_c ** (step_i / 100.0)
            st_ci = lb.evolve_lagrangian_packets(e_cur, np.array([1.0]), r_prev, r_nxt, b_c, 1.0e7)
            e_cur = st_ci["pkt_e_erg"]
            rad_c100 += float(st_ci["e_rad_syn_erg"])
            r_prev = r_nxt
        assert abs(float(st_c1["pkt_e_erg"][0]) - float(e_cur[0])) / mc < 1e-12
        assert abs(float(st_c1["e_rad_syn_erg"]) - rad_c100) / max(rad_c100, mc) < 1e-12
        if mult_c == 0.8 and r_ratio_c == 0.5 and b_c == 1.0:
            # Exact analytic benchmark: adiabatic to m_e c^2, then sliding E_rad = -ln(0.625) mc
            assert abs(float(st_c1["pkt_e_erg"][0]) - mc) / mc < 1e-14
            assert abs(float(st_c1["e_rad_syn_erg"]) - (-math.log(0.625) * mc)) / mc < 1e-14

    # 4. Pure KN-IC continuous injection compared against standalone per-age solve_ivp oracle
    e_grid = np.geomspace(1.0e-12, 1.0e4, 240)
    p_ic, _ = lb.kn_ic_suppression_factor(e_grid, t_rad_k=2.7255)
    ln_e = np.log(e_grid)
    b_ic = p_ic / (e_grid * e_grid)
    dt_ic = 1.0e11  # ~3.2 kyr, substantial KN-IC cooling above 10 TeV
    o_ic = lb.continuous_injection_cooled_bins(
        edges, 1.0, e_min, e_max, g, 1e18, 1e18, 0.0, dt_ic, ln_e_ic_grid=ln_e, b_ic_grid=b_ic
    )
    assert abs(float(np.sum(o_ic["pkt_n"])) - n_exact) / n_exact < 1e-13
    assert abs((float(o_ic["e_tot_erg"]) + float(o_ic["e_rad_ic_erg"])) - 1.0) < 1e-13
    # Standalone solve_ivp oracle over 16 injection energies x 12 age nodes
    e_inj_s, n_inj_s, _ = lb.power_law_injection_packets(e_min, e_max, g, 32, total_energy_erg=1.0)
    s_quad = np.linspace(0.0, dt_ic, 13)
    e_tot_ref = 0.0
    for s_val, w_val in zip(0.5 * (s_quad[:-1] + s_quad[1:]), np.full(12, 1.0 / 12.0)):
        for ej, nj in zip(e_inj_s, n_inj_s):
            sol = solve_ivp(
                lambda _t, y: [-float(np.interp(math.log(y[0]), ln_e, b_ic)) * y[0] ** 2],
                (0.0, float(s_val)),
                [float(ej)],
                rtol=1e-9,
                atol=0.0,
            )
            e_tot_ref += w_val * float(nj) * float(sol.y[0, -1])
    assert abs(float(o_ic["e_tot_erg"]) - e_tot_ref) / e_tot_ref < 1e-2


def test_kn_midpoint_accuracy_and_subrel_consistency() -> None:
    from scipy.integrate import solve_ivp

    e0 = 500.0e9 * lb.KEV_TO_ERG
    e_grid = np.geomspace(1.0 * lb.EV_TO_ERG, 1.0e4 * lb.KEV_TO_ERG * 1e9, 240)
    p_ic, _ = lb.kn_ic_suppression_factor(e_grid, t_rad_k=2.7255)
    ln_e = np.log(e_grid)
    b_ic = p_ic / (e_grid * e_grid)
    t_cool0 = e0 / float(np.interp(math.log(e0), ln_e, p_ic))
    sol = solve_ivp(
        lambda _t, y: [-float(np.interp(math.log(y[0]), ln_e, b_ic)) * y[0] ** 2],
        (0.0, t_cool0),
        [e0],
        rtol=1e-11,
        atol=0.0,
    )
    e_ref = float(sol.y[0, -1])
    e_cur = np.array([e0])
    n_cur = np.array([1.0])
    for _ in range(8):
        step = lb.evolve_lagrangian_packets(
            e_cur, n_cur, 1e18, 1e18, 0.0, t_cool0 / 8.0, ln_e_ic_grid=ln_e, b_ic_grid=b_ic
        )
        e_cur = step["pkt_e_erg"]
    assert abs(float(e_cur[0]) - e_ref) / e_ref < 0.01

    edges, _ = lb.build_log_energy_bins(1.0 * lb.EV_TO_ERG, 100.0 * lb.KEV_TO_ERG, 20)
    nu = np.geomspace(1e7, 1e18, 40)
    syn_i, ic_i, _ = lb.bubble_broadband_sed(
        edges, np.ones(20), 1e-4, nu, synchrotron_kernel="isotropic"
    )
    syn_m, _, _ = lb.bubble_broadband_sed(
        edges, np.ones(20), 1e-4, nu, synchrotron_kernel="monochromatic"
    )
    assert (
        float(np.max(syn_i)) == 0.0 and float(np.max(syn_m)) == 0.0 and float(np.max(ic_i)) == 0.0
    )


def test_leptonic_bubble_validation() -> None:
    edges, centers = lb.build_log_energy_bins(1.0, 16.0, 4)
    cnt, n_out, e_out = lb.project_packets_to_bins(np.array([32.0]), np.array([5.0]), edges)
    assert (
        float(np.sum(cnt)) == 0.0 and n_out == pytest.approx(5.0) and e_out == pytest.approx(160.0)
    )

    # Fixed-grid high-energy compression overflow must report to n_above/e_above (not e_below!)
    n_top = np.array([0.0, 0.0, 0.0, 1.0])
    step_hi = lb.evolve_electron_population_step(edges, n_top, 2.0, 1.0, 0.0, 1.0)
    assert float(step_hi["n_bin"][-1]) == 0.0
    assert float(step_hi["n_below_grid"]) == 0.0 and float(step_hi["e_below_grid_erg"]) == 0.0
    assert float(step_hi["n_above_grid"]) == pytest.approx(1.0)
    assert float(step_hi["e_above_grid_erg"]) == pytest.approx(2.0 * float(centers[-1]))

    # R3-M4 regression: particles remaining inside [edges[0], edges[-1]] must report zero escapes
    step_in_hi = lb.evolve_electron_population_step(edges, n_top, 1.2, 1.0, 0.0, 1.0)
    assert float(step_in_hi["n_above_grid"]) == 0.0 and float(step_in_hi["e_above_grid_erg"]) == 0.0
    n_bot = np.array([1.0, 0.0, 0.0, 0.0])
    step_in_lo = lb.evolve_electron_population_step(edges, n_bot, 1.0, 1.2, 0.0, 1.0)
    assert float(step_in_lo["n_below_grid"]) == 0.0 and float(step_in_lo["e_below_grid_erg"]) == 0.0
    assert float(step_in_lo["e_boundary_proj_erg"]) != 0.0

    # Coalesce helper preserves N and E identically
    p_e, p_n, n_lo, e_lo, n_hi, e_hi = lb.coalesce_lagrangian_packets(
        np.array([2.5, 6.0]), np.array([3.0, 4.0]), edges
    )
    assert n_lo == 0.0 and n_hi == 0.0 and e_lo == 0.0 and e_hi == 0.0
    assert float(np.sum(p_n)) == pytest.approx(7.0)
    assert float(np.sum(p_n * p_e)) == pytest.approx(3.0 * 2.5 + 4.0 * 6.0)

    with pytest.raises(ValueError):
        lb.power_law_injection_norm(1e38, 1.0, 0.5, 2.0)
    with pytest.raises(ValueError):
        lb.build_log_energy_bins(1.0, 10.0, 2)
    with pytest.raises(ValueError):
        lb.evolve_lagrangian_packets(np.array([-1.0]), np.array([1.0]), 1e18, 1e18, 1e-5, 1e6)
    with pytest.raises(ValueError):
        lb.evolve_lagrangian_packets(
            np.array([1.0]), np.array([1.0]), 1e18, 1e18, 1e-5, 1e6, ln_e_ic_grid=np.array([0.0])
        )
    with pytest.raises(ValueError):
        lb.evolve_lagrangian_packets(
            np.array([1.0]),
            np.array([1.0]),
            1e18,
            1e18,
            0.0,
            1.0,
            ln_e_ic_grid=np.array([-1.0, 1.0]),
            b_ic_grid=np.array([-0.1, -0.1]),
        )
    with pytest.raises(ValueError):
        lb.project_packets_to_bins(
            np.array([2.0]), np.array([1.0]), np.array([1.0, 2.0, 5.0, 9.0, 16.0])
        )
    with pytest.raises(ValueError):
        lb.bubble_broadband_sed(edges, np.full(4, np.nan), 1e-4, np.geomspace(1e8, 1e12, 10))
    with pytest.raises(ValueError):
        lb.band_luminosity(np.geomspace(1e8, 1e12, 10), -np.ones(10), 1e9, 1e11)
    with pytest.raises(ValueError):
        lb.band_luminosity(np.array([10.0, 1.0]), np.array([1.0, 1.0]), 1.0, 10.0)
    with pytest.raises(ValueError):
        lb.power_law_spectral_index(
            np.array([10.0, 1.0]), np.array([1.0, 1.0]), np.array([2.0, 5.0])
        )
