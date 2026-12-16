"""Unit tests for astrolab.catalog_association (sky geometry, KDE null, WStat, on/off)."""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord

from astrolab.catalog_association import (
    angular_separation_deg,
    empirical_tail_probability,
    galactic_plane_kde_sample,
    galactic_to_icrs_deg,
    icrs_to_galactic_deg,
    jet_cone_coincidence_counts,
    on_off_separation_analysis,
    position_angle_deg,
    scramble_galactic_longitude,
    source_level_empirical_null,
    wstat_profile_ts,
)


def _random_sky(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Isotropic random positions (lon in [0, 360), lat in [-90, 90])."""
    return rng.uniform(0.0, 360.0, n), np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n)))


def test_separation_matches_astropy() -> None:
    """Vincenty separation agrees with SkyCoord.separation, including poles and wrap."""
    rng = np.random.default_rng(0)
    ra1, dec1 = _random_sky(rng, 2000)
    ra2, dec2 = _random_sky(rng, 2000)
    ra1[:4] = [359.9999, 0.0, 10.0, 0.0]
    ra2[:4] = [0.0001, 180.0, 190.0, 0.0]
    dec1[:4] = [5.0, 90.0, 20.0, -89.0]
    dec2[:4] = [5.0, 89.5, -20.0, -89.0 + 1e-8]
    ours = angular_separation_deg(ra1, dec1, ra2, dec2)
    ref = SkyCoord(ra1 * u.deg, dec1 * u.deg).separation(SkyCoord(ra2 * u.deg, dec2 * u.deg))
    assert np.max(np.abs(ours - ref.deg)) < 1e-10
    assert ours[2] == pytest.approx(180.0, abs=1e-10)
    assert ours[3] == pytest.approx(1e-8, rel=1e-6)
    # Broadcasting: one point against many.
    assert angular_separation_deg(0.0, 0.0, ra2, dec2).shape == (2000,)


def test_position_angle_matches_astropy() -> None:
    """East-of-North position angle agrees with SkyCoord.position_angle modulo 360."""
    rng = np.random.default_rng(1)
    ra1, dec1 = _random_sky(rng, 2000)
    ra2, dec2 = _random_sky(rng, 2000)
    ours = position_angle_deg(ra1, dec1, ra2, dec2)
    ref = SkyCoord(ra1 * u.deg, dec1 * u.deg).position_angle(SkyCoord(ra2 * u.deg, dec2 * u.deg))
    diff = np.abs((ours - ref.deg + 180.0) % 360.0 - 180.0)
    assert np.max(diff) < 1e-10
    assert np.all((ours >= 0.0) & (ours < 360.0))
    assert position_angle_deg(10.0, 0.0, 10.0, 1.0) == pytest.approx(0.0, abs=1e-12)
    assert position_angle_deg(10.0, 0.0, 11.0, 0.0) == pytest.approx(90.0, abs=1e-12)
    assert position_angle_deg(359.5, 0.0, 0.5, 0.0) == pytest.approx(90.0, abs=1e-12)


def test_wstat_boundaries_and_li_ma_identity() -> None:
    """Analytic boundary cases and agreement with Li & Ma Eq. (17) and the Cash form."""
    alpha = 0.2
    ts, sig = wstat_profile_ts(0, 25, alpha)
    assert float(ts) == pytest.approx(2 * 25 * np.log(1 + alpha), rel=1e-14)
    assert float(sig) < 0.0
    ts, sig = wstat_profile_ts(7, 0, alpha)
    assert float(ts) == pytest.approx(2 * 7 * np.log((1 + alpha) / alpha), rel=1e-14)
    assert float(sig) > 0.0
    ts, sig = wstat_profile_ts(0, 0, alpha)
    assert float(ts) == 0.0 and float(sig) == 0.0
    ts, _ = wstat_profile_ts(5, 50, 0.1)
    assert float(ts) < 1e-12

    rng = np.random.default_rng(2)
    n_on = rng.integers(1, 200, 500).astype(float)
    n_off = rng.integers(1, 2000, 500).astype(float)
    a = rng.uniform(1e-4, 3.0, 500)
    ts, sig = wstat_profile_ts(n_on, n_off, a)
    tot = n_on + n_off
    # Li & Ma Eq. (17) squared: S^2 = 2 [n_on ln(...) + n_off ln(...)].
    li_ma_ts = 2.0 * (
        n_on * np.log((1 + a) / a * n_on / tot) + n_off * np.log((1 + a) * n_off / tot)
    )
    assert np.allclose(ts, li_ma_ts, rtol=1e-12, atol=1e-12)
    # Independent Cash form: 2 sum [n ln(n / mu0) - (n - mu0)] with the null MLE background.
    b0 = tot / (1 + a)
    cash = 2 * (n_on * np.log(n_on / (a * b0)) - (n_on - a * b0))
    cash += 2 * (n_off * np.log(n_off / b0) - (n_off - b0))
    assert np.allclose(ts, cash, rtol=1e-10, atol=1e-10)
    assert np.all(np.sign(sig) == np.sign(n_on - a * n_off))


def test_kde_sample_respects_cuts_and_bandwidth() -> None:
    """KDE draws satisfy |b| < 20 and r_GC > 4, are seed-deterministic, and scale with bw."""
    rng = np.random.default_rng(3)
    l_real = np.concatenate([rng.normal(0.0, 30.0, 60), rng.uniform(-180, 180, 15)])
    b_real = rng.normal(0.0, 4.0, 75)
    l_s, b_s = galactic_plane_kde_sample(l_real, b_real, 20_000, seed=4)
    assert l_s.shape == b_s.shape == (20_000,)
    assert np.all(np.abs(b_s) < 20.0)
    assert np.all(angular_separation_deg(l_s, b_s, 0.0, 0.0) > 4.0)
    assert np.all((l_s >= 0.0) & (l_s < 360.0))
    l2, b2 = galactic_plane_kde_sample(l_real, b_real, 20_000, seed=4)
    assert np.array_equal(l_s, l2) and np.array_equal(b_s, b2)
    _, b_narrow = galactic_plane_kde_sample(l_real, b_real, 20_000, bw_scale=0.7, seed=5)
    _, b_wide = galactic_plane_kde_sample(l_real, b_real, 20_000, bw_scale=1.4, seed=5)
    assert np.std(b_wide) > np.std(b_narrow)


def test_on_off_exact_null_and_injected_signal() -> None:
    """A synthetic sample that is an exact multiple of the data gives TS = 0; injection is seen."""
    rng = np.random.default_rng(6)
    edges = np.logspace(-2, np.log10(20.0), 34)
    base = 10.0 ** rng.uniform(-1.5, np.log10(19.9), 400)
    sim = np.repeat(base, 10)
    null = on_off_separation_analysis(base, sim, edges)
    assert null.alpha == pytest.approx(0.1, rel=1e-15)
    assert np.allclose(null.expected_counts, null.obs_counts, rtol=0, atol=1e-12)
    assert np.max(null.bin_ts) < 1e-10
    assert null.ts_sum < 1e-10 and null.ts_pooled < 1e-10

    obs = np.concatenate([base, np.full(5, 0.3)])
    sig = on_off_separation_analysis(obs, sim, edges)
    assert sig.alpha == pytest.approx(0.1, rel=1e-15)
    expected_ts, expected_sigma = wstat_profile_ts(null.n_obs_on + 5, 10 * null.n_obs_on, 0.1)
    assert sig.ts_pooled == pytest.approx(float(expected_ts), rel=1e-12)
    assert sig.sigma_pooled == pytest.approx(float(expected_sigma), rel=1e-12)
    hit = np.searchsorted(edges, 0.3) - 1
    assert sig.ts_sum == pytest.approx(sig.bin_ts[hit], rel=1e-10)
    assert sig.ts_pos_sum == pytest.approx(sig.bin_ts[hit], rel=1e-10)
    assert sig.sigma_sum_1dof == pytest.approx(np.sqrt(sig.ts_sum))
    assert sig.p_chi2_k <= 1.0 and sig.sigma_chi2_k > 0.0
    with pytest.raises(ValueError):
        on_off_separation_analysis([0.5], sim, edges)


def test_jet_cone_geometry_wrap_and_symmetry() -> None:
    """Two-sided cone counting with 0/360 wraparound and jet/counter-jet symmetry."""
    src_ra, src_dec = np.array([10.0]), np.array([0.0])
    tgt_ra = np.array([10.0, 10.0, 11.0, 10.0, 10.0 + np.sin(np.radians(5.0))])
    tgt_dec = np.array([1.0, -1.0, 0.0, 3.0, np.cos(np.radians(5.0))])
    # North (PA 0), south (PA 180), east (PA 90), far north, and PA ~ 5 deg.
    assert jet_cone_coincidence_counts(src_ra, src_dec, [0.0], tgt_ra, tgt_dec) == (3, 4)
    assert jet_cone_coincidence_counts(src_ra, src_dec, [355.0], tgt_ra, tgt_dec) == (3, 4)
    assert jet_cone_coincidence_counts(src_ra, src_dec, [175.0], tgt_ra, tgt_dec) == (3, 4)
    assert jet_cone_coincidence_counts(src_ra, src_dec, [90.0], tgt_ra, tgt_dec) == (1, 4)
    assert jet_cone_coincidence_counts(src_ra, src_dec, [45.0], tgt_ra, tgt_dec) == (0, 4)
    assert jet_cone_coincidence_counts(
        src_ra, src_dec, [0.0], tgt_ra, tgt_dec, max_sep_deg=4.0
    ) == (4, 5)


def test_source_level_empirical_null_and_input_guards() -> None:
    """Empirical null calibrates clustered targets and guards reject invalid/NaN inputs."""
    rng = np.random.default_rng(42)
    pool_l = rng.uniform(-60.0, 60.0, 4000) % 360.0
    pool_b = rng.normal(0.0, 3.0, 4000)
    # Tightly clustered targets create multi-pair overdispersion (var > mean).
    tgt_l = np.concatenate([np.full(5, 10.0), rng.uniform(-50.0, 50.0, 20)]) % 360.0
    tgt_b = np.concatenate([np.full(5, 0.5), rng.normal(0.0, 2.0, 20)])
    emp = source_level_empirical_null(
        pool_l,
        pool_b,
        tgt_l,
        tgt_b,
        n_sources=40,
        obs_signed_sigma_pooled=0.0,
        n_trials=1000,
        seed=1,
    )
    assert emp.n_trials == 1000
    assert emp.null_var_n_on > emp.null_mean_n_on
    assert 0.35 <= emp.p_one_sided <= 0.65

    with pytest.raises(ValueError):
        galactic_plane_kde_sample([10, 20, 30], [1, 2, 3], 100, max_abs_b=0.0)
    with pytest.raises(ValueError):
        galactic_plane_kde_sample(
            [0.0, 0.1, -0.1], [0.0, 0.1, -0.1], 100, min_gc_sep_deg=179.0, max_iters=5
        )
    with pytest.raises(ValueError):
        wstat_profile_ts(np.nan, 10.0, 0.1)
    with pytest.raises(ValueError):
        on_off_separation_analysis([np.nan, 5.0], [1.0, 5.0], [0.01, 1.0, 20.0])


def test_icrs_galactic_roundtrip_and_scramble_preserves_b() -> None:
    """Pure-NumPy ICRS <-> Galactic matches Astropy to < 1e-11 deg and preserves exact b."""
    rng = np.random.default_rng(10)
    ra, dec = _random_sky(rng, 1000)
    l_ours, b_ours = icrs_to_galactic_deg(ra, dec)
    sc_gal = SkyCoord(ra * u.deg, dec * u.deg, frame="icrs").galactic
    dl = np.abs((l_ours - sc_gal.l.deg + 180.0) % 360.0 - 180.0)
    db = np.abs(b_ours - sc_gal.b.deg)
    assert np.max(dl) < 1e-11
    assert np.max(db) < 1e-11

    ra_rt, dec_rt = galactic_to_icrs_deg(l_ours, b_ours)
    dra = np.abs((ra_rt - ra + 180.0) % 360.0 - 180.0)
    ddec = np.abs(dec_rt - dec)
    assert np.max(dra) < 1e-11
    assert np.max(ddec) < 1e-11

    ra_scr, dec_scr = scramble_galactic_longitude(ra[:50], dec[:50], n_trials=20, rng=rng)
    assert ra_scr.shape == dec_scr.shape == (20, 50)
    l_scr, b_scr = icrs_to_galactic_deg(ra_scr, dec_scr)
    assert np.max(np.abs(b_scr - b_ours[:50][None, :])) < 1e-11
    assert np.std(l_scr) > 90.0  # uniform on [0, 360) has std ~ 103.9


def test_empirical_tail_probability_all_tails_and_guards() -> None:
    """Empirical tail probabilities handle greater, less, two-sided, and extreme tails."""
    null = np.linspace(-2.0, 2.0, 1001)
    gt = empirical_tail_probability(1.0, null, tail="greater")
    assert gt["p_value"] == pytest.approx(251 / 1001, rel=1e-12)
    assert gt["p_value_plus1"] == pytest.approx(252 / 1002, rel=1e-12)
    assert gt["sigma"] > 0.0 and np.isfinite(gt["sigma_plus1"])

    lt = empirical_tail_probability(-1.0, null, tail="less")
    assert lt["p_value"] == pytest.approx(251 / 1001, rel=1e-12)

    two = empirical_tail_probability(1.0, null, tail="two-sided")
    assert two["p_value"] == pytest.approx(502 / 1001, rel=1e-12)

    extreme = empirical_tail_probability(10.0, null, tail="greater")
    assert extreme["p_value"] == 0.0 and np.isinf(extreme["sigma"])
    assert np.isfinite(extreme["sigma_plus1"]) and extreme["sigma_plus1"] > 3.0

    with pytest.raises(ValueError):
        empirical_tail_probability(np.nan, null)
    with pytest.raises(ValueError):
        empirical_tail_probability(0.0, [])
