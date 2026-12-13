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
    # Zero speed limit
    assert doppler_factor(0.0, 0.7) == pytest.approx(1.0, rel=1e-14)
    assert two_sided_flux_ratio(0.0, 0.7, alpha=0.2) == pytest.approx(1.0, rel=1e-14)

    # Transverse viewing (theta = pi/2): approaching == receding == 1 / Gamma
    beta = 0.65
    g = lorentz_factor(beta)
    assert beta_from_gamma(g) == pytest.approx(beta, rel=1e-13)
    assert doppler_factor(beta, 0.5 * np.pi, receding=False) == pytest.approx(1.0 / g, rel=1e-14)
    assert doppler_factor(beta, 0.5 * np.pi, receding=True) == pytest.approx(1.0 / g, rel=1e-14)

    # Side exchange: approaching at theta == receding at pi - theta
    th = np.deg2rad(32.0)
    assert doppler_factor(beta, th, receding=False) == pytest.approx(
        doppler_factor(beta, np.pi - th, receding=True), rel=1e-14
    )

    # Small-angle ultra-relativistic stability: beta = 1 - 1e-10, theta = 1e-5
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

    # Discrete knot exponent (3 - alpha) > continuous (2 - alpha) for receding=False, theta<90
    r_cont = two_sided_flux_ratio(0.5, np.deg2rad(35.0), alpha=-0.5, discrete=False)
    r_disc = two_sided_flux_ratio(0.5, np.deg2rad(35.0), alpha=-0.5, discrete=True)
    assert r_disc == pytest.approx(
        r_cont * (1.0 + 0.5 * np.cos(np.deg2rad(35.0))) / (1.0 - 0.5 * np.cos(np.deg2rad(35.0))),
        rel=1e-14,
    )


def test_lag_closure_inversion_and_counterjet_cancellation() -> None:
    """Verify Blandford-Konigl lag closure, round-trip inversion, and Maccarone (2022)."""
    z_norm = 1.89e22  # cm Hz
    beta = 0.38
    th = np.deg2rad(40.0)
    nu_x = 1.209e18  # 5 keV in Hz
    nu_9 = 9.0e9
    nu_55 = 5.5e9

    tau_x9 = jet_frequency_lag(nu_x, nu_9, z_norm, beta, th, anchor_first_at_zero=True)
    tau_x55 = jet_frequency_lag(nu_x, nu_55, z_norm, beta, th, anchor_first_at_zero=True)
    tau_955 = jet_frequency_lag(nu_9, nu_55, z_norm, beta, th)

    # Exact closure and q=1 frequency ratio
    assert tau_x55 == pytest.approx(tau_x9 + tau_955, rel=1e-14)
    assert tau_x55 / tau_x9 == pytest.approx(9.0 / 5.5, rel=1e-14)

    # Antisymmetry on swapping endpoints
    assert jet_frequency_lag(nu_55, nu_9, z_norm, beta, th) == pytest.approx(-tau_955, rel=1e-14)
    assert jet_frequency_lag(nu_9, nu_9, z_norm, beta, th) == pytest.approx(0.0, abs=1e-15)

    # Transverse limit: tau = dz / (beta c)
    dz = photosphere_distance(nu_55, z_norm) - photosphere_distance(nu_9, z_norm)
    assert propagation_lag(0.0, dz, beta, 0.5 * np.pi) == pytest.approx(
        dz / (beta * C_CGS), rel=1e-14
    )

    # Launch offset cancels in radio-radio difference
    t0 = 42.0
    tau_x9_t0 = jet_frequency_lag(
        nu_x, nu_9, z_norm, beta, th, launch_offset_s=t0, anchor_first_at_zero=True
    )
    tau_x55_t0 = jet_frequency_lag(
        nu_x, nu_55, z_norm, beta, th, launch_offset_s=t0, anchor_first_at_zero=True
    )
    assert (tau_x55_t0 - tau_x9_t0) == pytest.approx(tau_955, rel=1e-14)

    # Round-trip speed inversion for both approaching and receding branches
    for receding in (False, True):
        tau_test = propagation_lag(0.0, dz, beta, th, receding=receding)
        b_rec, g_rec = invert_jet_speed_from_lag(dz, tau_test, th, receding=receding)
        assert b_rec == pytest.approx(beta, rel=1e-12)
        assert g_rec == pytest.approx(lorentz_factor(beta), rel=1e-12)

    # Maccarone et al. (2022) exact symmetric counter-jet arrival-time cancellation:
    # At fixed observed nu, comoving nu' = nu / delta => z_app,rec = (delta_app,rec * Z_0) / nu
    # => tau = (z / (beta c)) * (1 -/+ beta mu) = (Z_0 / (nu beta c Gamma)) independent of side!
    for b_t, th_t in [(0.38, np.deg2rad(40.0)), (0.85, np.deg2rad(18.0)), (0.15, np.deg2rad(72.0))]:
        d_app = doppler_factor(b_t, th_t, receding=False)
        d_rec = doppler_factor(b_t, th_t, receding=True)
        tau_app = jet_frequency_lag(nu_9, nu_55, d_app * z_norm, b_t, th_t, receding=False)
        tau_rec = jet_frequency_lag(nu_9, nu_55, d_rec * z_norm, b_t, th_t, receding=True)
        assert tau_app == pytest.approx(tau_rec, rel=1e-14)


def test_equipartition_jet_base_scaling_and_self_consistency() -> None:
    """Verify exact C1 exponents, nu_b invariance, smoothness at p=2, and tau=1 closure."""
    # Exact scaling exponents a_p = (p+6)/(2p+13) and 2*a_p across p values
    for p in (1.5, 2.0, 2.6, 3.5):
        a_expected = (p + 6.0) / (2.0 * p + 13.0)
        base = equipartition_jet_base(4.0, 5.2, p, nu_break_hz=6.0e13)
        s2 = equipartition_jet_base(8.0, 5.2, p, nu_break_hz=6.0e13)
        d2 = equipartition_jet_base(4.0, 10.4, p, nu_break_hz=6.0e13)
        nu2 = equipartition_jet_base(4.0, 5.2, p, nu_break_hz=6.0e17)

        assert float(base.a_p) == pytest.approx(a_expected, rel=1e-14)
        assert np.log2(float(s2.z_norm_cm_hz) / float(base.z_norm_cm_hz)) == pytest.approx(
            a_expected, rel=1e-12
        )
        assert np.log2(float(d2.z_norm_cm_hz) / float(base.z_norm_cm_hz)) == pytest.approx(
            2.0 * a_expected, rel=1e-12
        )
        # Z = R_F * nu_b is strictly independent of nu_b while R_F ~ 1/nu_b, B_eq ~ nu_b
        assert float(nu2.z_norm_cm_hz) == pytest.approx(float(base.z_norm_cm_hz), rel=1e-14)
        assert float(nu2.r_base_cm) == pytest.approx(float(base.r_base_cm) * 1.0e-4, rel=1e-14)
        assert float(nu2.b_eq_g) == pytest.approx(float(base.b_eq_g) * 1.0e4, rel=1e-14)

    # Smoothness across p = 2 (total energy) and p = 1, 2 (kinetic energy)
    z_lo = float(equipartition_jet_base(4.0, 5.2, 2.0 - 1e-8).z_norm_cm_hz)
    z_eq = float(equipartition_jet_base(4.0, 5.2, 2.0).z_norm_cm_hz)
    z_hi = float(equipartition_jet_base(4.0, 5.2, 2.0 + 1e-8).z_norm_cm_hz)
    assert z_eq == pytest.approx(0.5 * (z_lo + z_hi), rel=1e-7)

    zk_lo = float(equipartition_jet_base(4.0, 5.2, 2.0 - 1e-8, kinetic_energy=True).z_norm_cm_hz)
    zk_eq = float(equipartition_jet_base(4.0, 5.2, 2.0, kinetic_energy=True).z_norm_cm_hz)
    zk_hi = float(equipartition_jet_base(4.0, 5.2, 2.0 + 1e-8, kinetic_energy=True).z_norm_cm_hz)
    assert zk_eq == pytest.approx(0.5 * (zk_lo + zk_hi), rel=1e-7)

    # Independent physical closure: plug returned (R_F, B_eq) back into Rybicki & Lightman
    # tau(nu_b) == 1 and S_thick(nu_b) == 4.0 mJy!
    p = 2.6
    nu_b = 6.0e13
    s_in = 4.0
    d_in = 5.2
    res = equipartition_jet_base(s_in, d_in, p, nu_break_hz=nu_b, gamma_min=1.0, gamma_max=1.0e6)
    r_f = float(res.r_base_cm)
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
    s_rec = (np.pi * r_f**2 / (d_in * KPC_TO_CM) ** 2) * (j_nu / a_nu) / MJY_TO_CGS
    assert s_rec == pytest.approx(s_in, rel=1e-12)


def test_flare_energetics_4u1728_order_of_magnitude() -> None:
    """Verify brightness temperature and Fender (2006) bounds for a 4U 1728-34 flare."""
    # ~0.4 mJy rise at 5.5 GHz in ~240 s (4 min) at 5.2 kpc -> Fender minimum energy
    fe_4m = flare_brightness_and_equipartition(0.4, 5.5, 5.2, 240.0, eta_pe=2.0)
    assert 1.0e37 < float(fe_4m.e_min_erg) < 5.0e37
    assert float(fe_4m.p_min_erg_s) == pytest.approx(float(fe_4m.e_min_erg) / 240.0, rel=1e-14)
    assert 0.5 < float(fe_4m.b_eq_g) < 2.0
    # Fast ~60-90 s stacked rise yields T_b > 4.5e9 K (exact dt^-2 scaling)
    fe_1m = flare_brightness_and_equipartition(0.4, 5.5, 5.2, 60.0, eta_pe=2.0)
    assert float(fe_1m.brightness_temp_k) == pytest.approx(
        16.0 * float(fe_4m.brightness_temp_k), rel=1e-14
    )
    assert float(fe_1m.brightness_temp_k) > 4.5e9


def test_zdcf_fisher_moments_and_irregular_lag_recovery() -> None:
    """Verify exact Alexander (2013) Eqs. 5-8, duplicate rejection, ZDCF & ICCF lag recovery."""
    # Independent check of Alexander Eqs. 5-8 at r=0.5, n=11 (m=10)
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

    # Irregularly sampled multi-pulse light curve with known positive lag = +3.2 min
    rng = np.random.default_rng(12345)
    t1 = np.sort(rng.uniform(0.0, 60.0, 95))
    t2 = np.sort(rng.uniform(0.0, 60.0, 90))
    # Insert a realistic gap in t2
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
    assert int(np.sum(res.n_rejected)) > 0  # duplicate-index exclusion active

    pk = zdcf_peak_likelihood(res, lag_window=(-10.0, 10.0))
    assert abs(pk.peak_lag - true_lag) < 0.35
    assert pk.err_minus > 0.0 and pk.err_plus > 0.0
    assert np.sum(pk.likelihood) == pytest.approx(1.0, rel=1e-12)

    # Swapping series reverses the recovered lag sign
    res_rev = zdcf(t2, y2, t1, y1, min_pairs=11, lag_range=(-12.0, 12.0))
    pk_rev = zdcf_peak_likelihood(res_rev, lag_window=(-10.0, 10.0))
    assert abs(pk_rev.peak_lag + true_lag) < 0.35

    # Cross-check with ICCF centroid
    iccf = iccf_centroid(t1, y1, t2, y2, np.linspace(-10.0, 10.0, 401))
    assert abs(iccf.peak_lag - true_lag) < 0.25
    assert abs(iccf.centroid_lag - true_lag) < 0.25


def test_validation_guards_and_constant_segment_handling() -> None:
    """Verify strict domain/NaN validation and explicit NaN flagging on constant bins."""
    with pytest.raises(ValueError):
        doppler_factor(1.0, 0.5)
    with pytest.raises(ValueError):
        doppler_factor(np.nan, 0.5)
    with pytest.raises(ValueError):
        doppler_factor(0.5, -0.1)
    with pytest.raises(ValueError):
        invert_jet_speed_from_lag(1.0e12, -10.0, np.deg2rad(80.0))  # acausal
    with pytest.raises(ValueError):
        invert_jet_speed_from_lag(0.0, 10.0, np.deg2rad(40.0))
    with pytest.raises(ValueError):
        equipartition_jet_base(-1.0, 5.2, 2.6)
    with pytest.raises(ValueError):
        equipartition_jet_base(4.0, 5.2, 0.3)
    with pytest.raises(ValueError):
        zdcf(np.arange(15.0), np.full(15, np.nan), np.arange(15.0), np.arange(15.0))

    # Constant y1 must yield NaN correlations without crashing
    t = np.arange(20.0)
    res_const = zdcf(t, np.ones(20), t, np.sin(t), min_pairs=11)
    assert np.all(np.isnan(res_const.r))
    assert np.all(np.isnan(res_const.r_err_plus))


def test_zdcf_preserves_central_tie_block_on_regular_grid() -> None:
    """Regular-grid autocorrelation must keep all N zero-lag pairs in one intact bin."""
    t = np.arange(40.0)
    y = np.exp(-0.5 * ((t - 15.0) / 3.0) ** 2) + 0.05 * np.sin(0.7 * t)
    res = zdcf(t, y, t, y, min_pairs=11, eps_lag=0.1, lag_range=(-10.0, 10.0))
    zero_bins = np.flatnonzero(np.abs(res.lags) < 1e-9)
    assert len(zero_bins) == 1
    z_idx = int(zero_bins[0])
    assert int(res.n_pairs[z_idx]) == len(t)
    assert float(res.r[z_idx]) == pytest.approx(1.0, abs=1e-12)
    assert np.all(np.diff(res.lags) > 0.5)
