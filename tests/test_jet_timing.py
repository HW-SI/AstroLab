"""Independent unit tests for astrolab.jet_timing."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import gamma as gamma_fn

from astrolab.jet_timing import (
    C_CGS,
    E_CHARGE_ESU,
    KPC_TO_CM,
    M_E_CGS,
    MJY_TO_CGS,
    ZDCFResult,
    beta_from_gamma,
    doppler_factor,
    equipartition_jet_base,
    flare_brightness_and_equipartition,
    iccf_centroid,
    invert_jet_speed_from_lag,
    jet_frequency_lag,
    lorentz_factor,
    photosphere_distance,
    propagation_lag,
    two_sided_flux_ratio,
    zdcf,
    zdcf_fisher_moments,
    zdcf_peak_likelihood,
)


def test_doppler_and_flux_ratio_identities() -> None:
    """Verify relativistic Doppler limits, small-angle stability, and flux ratios."""
    assert doppler_factor(0.0, 0.7) == pytest.approx(1.0, rel=1e-14)
    assert two_sided_flux_ratio(0.0, 0.7, alpha=0.2) == pytest.approx(1.0, rel=1e-14)

    beta = 0.65
    g = lorentz_factor(beta)
    assert beta_from_gamma(g) == pytest.approx(beta, rel=1e-13)
    assert doppler_factor(beta, 0.5 * np.pi, receding=False) == pytest.approx(1.0 / g, rel=1e-14)
    assert doppler_factor(beta, 0.5 * np.pi, receding=True) == pytest.approx(1.0 / g, rel=1e-14)

    th = np.deg2rad(32.0)
    assert doppler_factor(beta, th, receding=False) == pytest.approx(
        doppler_factor(beta, np.pi - th, receding=True), rel=1e-14
    )

    # Overflow-safe beta_from_gamma at extreme Gamma (M6)
    assert np.isfinite(beta_from_gamma(1.0e180))
    assert beta_from_gamma(1.0e180) == 1.0

    # Small-angle ultra-relativistic stability
    b_ultra = 1.0 - 1.0e-10
    th_tiny = 1.0e-5
    d_exact = 1.0 / (
        (1.0 / np.sqrt((1.0 - b_ultra) * (1.0 + b_ultra)))
        * ((1.0 - b_ultra) + 2.0 * b_ultra * np.sin(0.5 * th_tiny) ** 2)
    )
    assert doppler_factor(b_ultra, th_tiny) == pytest.approx(d_exact, rel=1e-13)

    # Russell et al. (2024) flat-spectrum flux ratio check at beta=0.38, theta=25,40,53 deg
    thetas_deg = np.array([25.0, 40.0, 53.0])
    ratios = two_sided_flux_ratio(0.38, np.deg2rad(thetas_deg), alpha=0.0)
    expected_ratios = (
        (1.0 + 0.38 * np.cos(np.deg2rad(thetas_deg)))
        / (1.0 - 0.38 * np.cos(np.deg2rad(thetas_deg)))
    ) ** 2
    np.testing.assert_allclose(ratios, expected_ratios, rtol=1e-13)
    np.testing.assert_allclose(ratios, [4.2051, 3.3170, 2.5376], atol=1e-4)

    r_cont = two_sided_flux_ratio(0.5, np.deg2rad(35.0), alpha=-0.5, discrete=False)
    r_disc = two_sided_flux_ratio(0.5, np.deg2rad(35.0), alpha=-0.5, discrete=True)
    assert r_disc == pytest.approx(
        r_cont * (1.0 + 0.5 * np.cos(np.deg2rad(35.0))) / (1.0 - 0.5 * np.cos(np.deg2rad(35.0))),
        rel=1e-14,
    )


def test_lag_closure_inversion_and_counterjet_cancellation() -> None:
    """Verify Blandford-Konigl lag closure, extreme inversion (M6), and Maccarone (2022)."""
    z_norm = 1.89e22
    beta = 0.38
    th = np.deg2rad(40.0)
    nu_x = 1.209e18
    nu_9 = 9.0e9
    nu_55 = 5.5e9

    tau_x9 = jet_frequency_lag(nu_x, nu_9, z_norm, beta, th, anchor_first_at_zero=True)
    tau_x9_none = jet_frequency_lag(None, nu_9, z_norm, beta, th, anchor_first_at_zero=True)
    assert tau_x9 == pytest.approx(tau_x9_none, rel=1e-14)
    tau_x55 = jet_frequency_lag(nu_x, nu_55, z_norm, beta, th, anchor_first_at_zero=True)
    tau_955 = jet_frequency_lag(nu_9, nu_55, z_norm, beta, th)

    assert tau_x55 == pytest.approx(tau_x9 + tau_955, rel=1e-14)
    assert tau_x55 / tau_x9 == pytest.approx(9.0 / 5.5, rel=1e-14)
    assert jet_frequency_lag(nu_55, nu_9, z_norm, beta, th) == pytest.approx(-tau_955, rel=1e-14)
    assert jet_frequency_lag(nu_9, nu_9, z_norm, beta, th) == pytest.approx(0.0, abs=1e-15)

    dz = photosphere_distance(nu_55, z_norm) - photosphere_distance(nu_9, z_norm)
    assert propagation_lag(0.0, dz, beta, 0.5 * np.pi) == pytest.approx(
        dz / (beta * C_CGS), rel=1e-14
    )

    t0 = 42.0
    tau_x9_t0 = jet_frequency_lag(
        nu_x, nu_9, z_norm, beta, th, launch_offset_s=t0, anchor_first_at_zero=True
    )
    tau_x55_t0 = jet_frequency_lag(
        nu_x, nu_55, z_norm, beta, th, launch_offset_s=t0, anchor_first_at_zero=True
    )
    assert (tau_x55_t0 - tau_x9_t0) == pytest.approx(tau_955, rel=1e-14)

    for receding in (False, True):
        tau_test = propagation_lag(0.0, dz, beta, th, receding=receding)
        b_rec, g_rec = invert_jet_speed_from_lag(dz, tau_test, th, receding=receding)
        assert b_rec == pytest.approx(beta, rel=1e-12)
        assert g_rec == pytest.approx(lorentz_factor(beta), rel=1e-12)

    # Ultra-relativistic cancellation-free inversion (M6 counterexample)
    b_max = float(np.nextafter(1.0, 0.0))
    g_true = lorentz_factor(b_max)
    for th_s in (0.0, 1.0e-8, 1.0e-6):
        tau_u = propagation_lag(0.0, C_CGS, b_max, th_s)
        b_u, g_u = invert_jet_speed_from_lag(C_CGS, tau_u, th_s)
        assert b_u == pytest.approx(b_max, rel=1e-12)
        assert g_u == pytest.approx(g_true, rel=1e-3)

    # Maccarone et al. (2022) exact symmetric counter-jet arrival-time cancellation
    for b_t, th_t in [(0.38, np.deg2rad(40.0)), (0.85, np.deg2rad(18.0)), (0.15, np.deg2rad(72.0))]:
        d_app = doppler_factor(b_t, th_t, receding=False)
        d_rec = doppler_factor(b_t, th_t, receding=True)
        tau_app = jet_frequency_lag(nu_9, nu_55, d_app * z_norm, b_t, th_t, receding=False)
        tau_rec = jet_frequency_lag(nu_9, nu_55, d_rec * z_norm, b_t, th_t, receding=True)
        assert tau_app == pytest.approx(tau_rec, rel=1e-14)


def test_equipartition_jet_base_scaling_domain_and_closure() -> None:
    """Verify exact C1 exponents, kappa_geom, large p, p=1/2 smoothness, domain check, tau=1."""
    for p in (1.5, 2.0, 2.6, 3.5):
        a_expected = (p + 6.0) / (2.0 * p + 13.0)
        base = equipartition_jet_base(4.0, 5.2, p, nu_break_hz=6.0e13)
        s2 = equipartition_jet_base(8.0, 5.2, p, nu_break_hz=6.0e13)
        d2 = equipartition_jet_base(4.0, 10.4, p, nu_break_hz=6.0e13)
        nu2 = equipartition_jet_base(4.0, 5.2, p, nu_break_hz=6.0e17)
        kap2 = equipartition_jet_base(4.0, 5.2, p, nu_break_hz=6.0e13, radius_to_axial_factor=2.0)

        assert float(base.a_p) == pytest.approx(a_expected, rel=1e-14)
        assert np.log2(float(s2.z_norm_cm_hz) / float(base.z_norm_cm_hz)) == pytest.approx(
            a_expected, rel=1e-12
        )
        assert np.log2(float(d2.z_norm_cm_hz) / float(base.z_norm_cm_hz)) == pytest.approx(
            2.0 * a_expected, rel=1e-12
        )
        assert float(nu2.z_norm_cm_hz) == pytest.approx(float(base.z_norm_cm_hz), rel=1e-14)
        assert float(nu2.r_base_cm) == pytest.approx(float(base.r_base_cm) * 1.0e-4, rel=1e-14)
        assert float(nu2.b_eq_g) == pytest.approx(float(base.b_eq_g) * 1.0e4, rel=1e-14)
        # kappa_geom scales axial z_norm & r_base without altering transverse R' or B'
        assert float(kap2.r_transverse_cm) == pytest.approx(float(base.r_transverse_cm), rel=1e-14)
        assert float(kap2.r_base_cm) == pytest.approx(2.0 * float(base.r_base_cm), rel=1e-14)
        assert float(kap2.z_norm_cm_hz) == pytest.approx(2.0 * float(base.z_norm_cm_hz), rel=1e-14)
        assert float(kap2.b_eq_g) == pytest.approx(float(base.b_eq_g), rel=1e-14)

    # Smoothness across p=2 (total & kinetic) AND p=1 (kinetic) (M7)
    for p0, kin in ((2.0, False), (2.0, True), (1.0, True)):
        z_lo = float(equipartition_jet_base(4.0, 5.2, p0 - 1e-7, kinetic_energy=kin).z_norm_cm_hz)
        z_eq = float(equipartition_jet_base(4.0, 5.2, p0, kinetic_energy=kin).z_norm_cm_hz)
        z_hi = float(equipartition_jet_base(4.0, 5.2, p0 + 1e-7, kinetic_energy=kin).z_norm_cm_hz)
        assert z_eq == pytest.approx(0.5 * (z_lo + z_hi), rel=1e-7)

    # Large p overflow safety & ultra-narrow kinetic integral stability (M7)
    res_p40 = equipartition_jet_base(4.0, 5.2, 40.0, nu_break_hz=6.0e13)
    assert np.isfinite(float(res_p40.z_norm_cm_hz)) and float(res_p40.z_norm_cm_hz) > 0.0
    res_tiny = equipartition_jet_base(
        4.0, 5.2, 1.0, gamma_min=1.0, gamma_max=float(np.nextafter(1.0, 2.0)), kinetic_energy=True
    )
    assert np.isfinite(float(res_tiny.y_integral)) and float(res_tiny.y_integral) > 0.0

    # Asymptotic break-electron domain diagnostic (M7)
    res_ok = equipartition_jet_base(
        4.0,
        5.2,
        2.6,
        nu_break_hz=6.0e13,
        gamma_min=1.0,
        gamma_max=1.0e6,
        check_asymptotic_domain=True,
    )
    assert bool(res_ok.asymptotic_domain_valid) is True
    assert 10.0 < float(res_ok.gamma_char_break) < 40.0
    res_bad = equipartition_jet_base(
        4.0, 5.2, 2.6, nu_break_hz=6.0e13, gamma_min=1.0e4, gamma_max=1.0e6
    )
    assert bool(res_bad.asymptotic_domain_valid) is False
    with pytest.raises(ValueError, match="asymptotics invalid"):
        equipartition_jet_base(
            4.0,
            5.2,
            2.6,
            nu_break_hz=6.0e13,
            gamma_min=1.0,
            gamma_max=2.0,
            check_asymptotic_domain=True,
        )

    # Direct physical closure: tau(nu_b) == 1 and S_thick(nu_b) == 4.0 mJy
    p = 2.6
    nu_b = 6.0e13
    res = equipartition_jet_base(4.0, 5.2, p, nu_break_hz=nu_b, gamma_min=1.0, gamma_max=1.0e6)
    r_f = float(res.r_transverse_cm)
    b_eq = float(res.b_eq_g)
    y_int = (1.0e6 ** (2.0 - p) - 1.0) / (2.0 - p)
    k_norm = (b_eq**2 / (8.0 * np.pi)) / (M_E_CGS * C_CGS**2 * y_int)
    ang_j = 0.5 * np.sqrt(np.pi) * gamma_fn((p + 5.0) / 4.0) / gamma_fn((p + 7.0) / 4.0)
    ang_a = 0.5 * np.sqrt(np.pi) * gamma_fn((p + 6.0) / 4.0) / gamma_fn((p + 8.0) / 4.0)
    j_nu = (
        (np.sqrt(3.0) * E_CHARGE_ESU**3 / (4.0 * np.pi * M_E_CGS * C_CGS**2 * (p + 1.0)))
        * gamma_fn(p / 4.0 + 19.0 / 12.0)
        * gamma_fn(p / 4.0 - 1.0 / 12.0)
        * ang_j
        * k_norm
        * b_eq ** ((p + 1.0) / 2.0)
        * (2.0 * np.pi * M_E_CGS * C_CGS * nu_b / (3.0 * E_CHARGE_ESU)) ** (-(p - 1.0) / 2.0)
    )
    a_nu = (
        (np.sqrt(3.0) * E_CHARGE_ESU**3 / (8.0 * np.pi * M_E_CGS))
        * (3.0 * E_CHARGE_ESU / (2.0 * np.pi * M_E_CGS**3 * C_CGS**5)) ** (p / 2.0)
        * (M_E_CGS * C_CGS**2) ** (p - 1.0)
        * gamma_fn((3.0 * p + 2.0) / 12.0)
        * gamma_fn((3.0 * p + 22.0) / 12.0)
        * ang_a
        * k_norm
        * b_eq ** ((p + 2.0) / 2.0)
        * nu_b ** (-(p + 4.0) / 2.0)
    )
    assert a_nu * r_f == pytest.approx(1.0, rel=1e-12)
    s_rec = (np.pi * r_f**2 / (5.2 * KPC_TO_CM) ** 2) * (j_nu / a_nu) / MJY_TO_CGS
    assert s_rec == pytest.approx(4.0, rel=1e-12)


def test_flare_energetics_exact_values() -> None:
    """Verify exact brightness temperature and Fender (2006) bounds (catches M07)."""
    fe_4m = flare_brightness_and_equipartition(0.4, 5.5, 5.2, 240.0, eta_pe=2.0)
    assert float(fe_4m.e_min_erg) == pytest.approx(3.249656e37, rel=1e-5)
    assert float(fe_4m.p_min_erg_s) == pytest.approx(1.354023e35, rel=1e-5)
    assert float(fe_4m.b_eq_g) == pytest.approx(0.839774, rel=1e-5)
    assert float(fe_4m.r_min_ic_cm) == pytest.approx(1.878064e11, rel=1e-5)
    assert float(fe_4m.brightness_temp_k) == pytest.approx(6.813288e8, rel=1e-5)

    fe_1m = flare_brightness_and_equipartition(0.4, 5.5, 5.2, 60.0, eta_pe=2.0)
    assert float(fe_1m.brightness_temp_k) == pytest.approx(1.090126e10, rel=1e-5)


def test_zdcf_fisher_moments_exact_eq13_and_irregular_recovery() -> None:
    """Verify Alexander Eqs. 5-8, exact Eq. 13 (H2 counterexample), edge truncation & M04."""
    r_val, n_val = 0.5, 11
    m = 10.0
    expected_zbar = np.arctanh(r_val) + (r_val / (2.0 * m)) * (
        1.0 + (5.0 + r_val**2) / (4.0 * m) + (11.0 + 2.0 * r_val**2 + 3.0 * r_val**4) / (8.0 * m**2)
    )
    expected_sz = np.sqrt(
        (1.0 / m)
        * (
            1.0
            + (4.0 - r_val**2) / (2.0 * m)
            + (22.0 - 6.0 * r_val**2 - 3.0 * r_val**4) / (6.0 * m**2)
        )
    )
    zb, sz, drm, drp = zdcf_fisher_moments(r_val, n_val)
    assert float(zb) == pytest.approx(expected_zbar, rel=1e-14)
    assert float(sz) == pytest.approx(expected_sz, rel=1e-14)
    assert float(drm) == pytest.approx(abs(np.tanh(expected_zbar - expected_sz) - r_val), rel=1e-14)
    assert float(drp) == pytest.approx(abs(np.tanh(expected_zbar + expected_sz) - r_val), rel=1e-14)

    # Exact |r| == 1 boundary (L1)
    zb1, sz1, drm1, drp1 = zdcf_fisher_moments(1.0, 11)
    assert np.isposinf(float(zb1)) and np.isfinite(float(sz1))
    assert float(drm1) == 0.0 and float(drp1) == 0.0

    # Decisive Alexander Eq. (13) counterexample (H2): r=(0.69, 0.70), n=(11, 100)
    # Fixed-moment approx wrongly picks bin 0 (0.519 vs 0.481);
    # exact Eq. (13) picks bin 1 (0.4414 vs 0.5586).
    syn_res = ZDCFResult(
        lags=np.array([0.0, 1.0]),
        lag_err_minus=np.array([0.2, 0.2]),
        lag_err_plus=np.array([0.2, 0.2]),
        r=np.array([0.69, 0.70]),
        r_err_minus=np.array([0.1, 0.05]),
        r_err_plus=np.array([0.1, 0.05]),
        n_pairs=np.array([11, 100]),
        n_rejected=np.array([0, 0]),
        bin_edges=np.array([[-0.2, 0.2], [0.8, 1.2]]),
    )
    pk_h2 = zdcf_peak_likelihood(syn_res, grid_size=1201)
    assert pk_h2.ml_index == 1
    assert pk_h2.likelihood[0] == pytest.approx(0.441419, abs=2e-4)
    assert pk_h2.likelihood[1] == pytest.approx(0.558581, abs=2e-4)
    assert pk_h2.edge_truncated is True
    assert 0.55 < pk_h2.enclosed_probability < 0.68

    # Interior 5-bin likelihood benchmark catching M04 (target 0.34134 vs 0.49)
    res_m04 = ZDCFResult(
        lags=np.array([-2.0, -1.0, 0.0, 1.0, 2.0]),
        lag_err_minus=np.full(5, 0.2),
        lag_err_plus=np.full(5, 0.2),
        r=np.array([0.25, 0.55, 0.72, 0.55, 0.25]),
        r_err_minus=np.full(5, 0.1),
        r_err_plus=np.full(5, 0.1),
        n_pairs=np.full(5, 20),
        n_rejected=np.zeros(5, dtype=int),
        bin_edges=np.column_stack([np.arange(-2, 3) - 0.1, np.arange(-2, 3) + 0.1]),
    )
    pk_m04 = zdcf_peak_likelihood(res_m04, grid_size=801)
    assert pk_m04.ml_index == 2
    assert pk_m04.edge_truncated is False
    assert pk_m04.enclosed_probability == pytest.approx(0.682689, abs=0.015)

    # Irregularly sampled multi-pulse lag recovery
    rng = np.random.default_rng(12345)
    t1 = np.sort(rng.uniform(0.0, 60.0, 95))
    t2 = np.sort(rng.uniform(0.0, 60.0, 90))
    t2 = t2[(t2 < 24.0) | (t2 > 30.0)]
    true_lag = 3.2

    def _signal(t: np.ndarray) -> np.ndarray:
        return (
            1.5 * np.exp(-0.5 * ((t - 12.0) / 1.8) ** 2)
            + 2.0 * np.exp(-0.5 * ((t - 38.0) / 2.2) ** 2)
            + 1.0 * np.exp(-0.5 * ((t - 50.0) / 1.5) ** 2)
        )

    y1 = _signal(t1) + rng.normal(0.0, 0.06, len(t1))
    y2 = _signal(t2 - true_lag) + rng.normal(0.0, 0.06, len(t2))

    res = zdcf(t1, y1, t2, y2, min_pairs=11, lag_range=(-12.0, 12.0))
    assert np.all(res.n_pairs >= 11)
    assert np.all(np.diff(res.lags) > 0.0)
    assert int(np.sum(res.n_rejected)) > 0

    pk = zdcf_peak_likelihood(res, lag_window=(-10.0, 10.0), grid_size=601)
    assert abs(pk.peak_lag - true_lag) < 0.35
    assert pk.err_minus > 0.0 and pk.err_plus > 0.0
    assert np.sum(pk.likelihood) == pytest.approx(1.0, rel=1e-12)

    res_rev = zdcf(t2, y2, t1, y1, min_pairs=11, lag_range=(-12.0, 12.0))
    pk_rev = zdcf_peak_likelihood(res_rev, lag_window=(-10.0, 10.0), grid_size=601)
    assert abs(pk_rev.peak_lag + true_lag) < 0.35

    iccf = iccf_centroid(t1, y1, t2, y2, np.linspace(-10.0, 10.0, 401))
    assert iccf.has_positive_peak is True
    assert abs(iccf.peak_lag - true_lag) < 0.25
    assert abs(iccf.centroid_lag - true_lag) < 0.25


def test_validation_guards_constant_segments_and_tie_blocks() -> None:
    """Verify domain guards, H3 non-binary constant NaNs, and L1 float tie-block preservation."""
    with pytest.raises(ValueError):
        doppler_factor(1.0, 0.5)
    with pytest.raises(ValueError):
        doppler_factor(np.nan, 0.5)
    with pytest.raises(ValueError):
        doppler_factor(0.5, -0.1)
    with pytest.raises(ValueError):
        invert_jet_speed_from_lag(1.0e12, -10.0, np.deg2rad(80.0))
    with pytest.raises(ValueError):
        invert_jet_speed_from_lag(0.0, 10.0, np.deg2rad(40.0))
    with pytest.raises(ValueError):
        jet_frequency_lag(np.nan, 9.0e9, 1.0e22, 0.38, 0.5, anchor_first_at_zero=True)
    with pytest.raises(ValueError):
        equipartition_jet_base(-1.0, 5.2, 2.6)
    with pytest.raises(ValueError):
        equipartition_jet_base(4.0, 5.2, 0.3)
    with pytest.raises(ValueError):
        zdcf_fisher_moments(0.5, np.inf)
    with pytest.raises(ValueError):
        zdcf_fisher_moments(0.5, 11.5)
    with pytest.raises(ValueError):
        zdcf(np.arange(15.0), np.full(15, np.nan), np.arange(15.0), np.arange(15.0))

    # H3: non-binary-exact constants (0.1, 0.3, 1e8) & one-sided constants MUST return all NaN!
    t = np.arange(20.0)
    for const_val in (0.1, 0.3, 1.0, 1.0e8):
        y_c = np.full(20, const_val)
        res_cc = zdcf(t, y_c, t, y_c, min_pairs=11)
        assert np.all(np.isnan(res_cc.r))
        res_cs = zdcf(t, y_c, t, np.sin(t), min_pairs=11)
        assert np.all(np.isnan(res_cs.r))
        ic_cc = iccf_centroid(t, y_c, t, y_c, np.arange(-3.0, 4.0))
        assert np.all(np.isnan(ic_cc.r))
        assert ic_cc.has_positive_peak is False

    # L1: strictly anti-correlated ICCF has no positive peak
    ic_neg = iccf_centroid(t, t, t, -t, np.array([-2.0, -1.0, 0.0, 1.0, 2.0]))
    assert ic_neg.has_positive_peak is False
    assert np.isnan(ic_neg.centroid_lag)

    # L1: float grid t = np.arange(40) * 0.1 with eps_lag=0 must NOT fragment ties
    t_f = np.arange(40.0) * 0.1
    y_f = np.exp(-0.5 * ((t_f - 1.5) / 0.3) ** 2) + 0.05 * np.sin(7.0 * t_f)
    res_f = zdcf(t_f, y_f, t_f, y_f, min_pairs=11, eps_lag=0.0, lag_range=(-1.05, 1.05))
    assert len(res_f.lags) == 21
    zero_bins = np.flatnonzero(np.abs(res_f.lags) < 1e-9)
    assert len(zero_bins) == 1
    assert int(res_f.n_pairs[int(zero_bins[0])]) == len(t_f)
    assert float(res_f.r[int(zero_bins[0])]) == pytest.approx(1.0, abs=1e-12)
