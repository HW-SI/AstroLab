"""Unit tests for astrolab.detector_response."""

from __future__ import annotations

import numpy as np
import pytest

from astrolab.detector_response import (
    ICECUBE_10YR_LIVETIME_S,
    build_likelihood_templates,
    earth_column_nucleon_cm2,
    energy_dispersion_matrix,
    expected_event_counts,
    fit_unbinned_point_source,
    folded_energy_counts,
    icecube_northern_effective_area_cm2,
    simulate_binned_likelihood_recovery,
    simulate_point_source_recovery,
)


def test_effective_area_earth_absorption_and_monotonicity() -> None:
    e_tev = np.geomspace(0.1, 1e4, 60)
    a_hor = icecube_northern_effective_area_cm2(e_tev, 0.0)
    a_mid = icecube_northern_effective_area_cm2(e_tev, 40.0)
    a_pol = icecube_northern_effective_area_cm2(e_tev, 80.0)
    assert np.all(a_hor > 0.0)
    assert np.all(a_mid > 0.0)
    assert np.all(a_pol > 0.0)
    # Earth column increases monotonically with northern declination
    assert float(earth_column_nucleon_cm2(80.0)) > float(earth_column_nucleon_cm2(40.0)) > 0.0
    # At 1 PeV, high-declination effective area is strongly suppressed by Earth absorption
    assert float(icecube_northern_effective_area_cm2(1000.0, 80.0)) < 0.05 * float(
        icecube_northern_effective_area_cm2(1000.0, 0.0)
    )


def test_smearing_matrix_column_normalization_and_count_conservation() -> None:
    e_true = np.geomspace(0.1, 1e5, 120)
    e_edges = np.geomspace(0.1, 1e5, 31)
    mat = energy_dispersion_matrix(e_true, e_edges)
    assert mat.shape == (30, 120)
    assert np.all(mat >= 0.0)
    np.testing.assert_allclose(np.sum(mat, axis=0), 1.0, rtol=1e-12, atol=1e-12)

    # Folded counts sum identically to expected_event_counts
    phi = 1e-11 * e_true ** (-2.5)
    mu_tot = expected_event_counts(e_true, phi, dec_deg=20.0, livetime_s=ICECUBE_10YR_LIVETIME_S)
    mu_bins = folded_energy_counts(
        e_true, phi, dec_deg=20.0, e_rec_edges_tev=e_edges, livetime_s=ICECUBE_10YR_LIVETIME_S
    )
    assert float(np.sum(mu_bins)) == pytest.approx(mu_tot, rel=1e-12)
    # Linear scaling with flux normalization and live time
    mu_2x = expected_event_counts(
        e_true, 2.0 * phi, dec_deg=20.0, livetime_s=ICECUBE_10YR_LIVETIME_S
    )
    assert mu_2x == pytest.approx(2.0 * mu_tot, rel=1e-12)


def test_ngc1068_observed_powerlaw_event_count_order_of_magnitude() -> None:
    # NGC 1068 published unblinded power law: phi_1TeV = 4.34e-11, gamma = 3.24 -> ~65 events
    e_true = np.geomspace(0.1, 1e4, 300)
    phi = 4.34e-11 * e_true ** (-3.24)
    mu = expected_event_counts(e_true, phi, dec_deg=-0.01)
    assert 30.0 < mu < 120.0


def test_unbinned_likelihood_recovers_strong_injected_signal() -> None:
    e_edges = np.geomspace(0.1, 1e5, 31)
    templates = build_likelihood_templates(dec_deg=39.4, e_rec_edges_tev=e_edges)
    e_true = np.geomspace(0.1, 1e5, 160)
    # Strong hard signal (~40 events, gamma=2.4)
    phi_sig = 3.0e-11 * e_true ** (-2.4)
    counts_bin = folded_energy_counts(e_true, phi_sig, dec_deg=39.4, e_rec_edges_tev=e_edges)
    rng = np.random.default_rng(42)
    sim = simulate_point_source_recovery(
        dec_deg=39.4,
        folded_signal_counts=counts_bin,
        e_rec_edges_tev=e_edges,
        n_trials=20,
        rng=rng,
        templates=templates,
    )
    assert np.mean(sim["ts"]) > 15.0
    assert np.mean(sim["detected"]) > 0.85
    assert 1.8 < float(np.median(sim["gamma_hat"])) < 3.0

    # Empty event array returns cleanly
    ns0, g0, ts0 = fit_unbinned_point_source(np.array([]), np.array([], dtype=int), templates)
    assert ns0 == 0.0 and ts0 == 0.0


def test_binned_likelihood_matches_unbinned_regime() -> None:
    e_edges = np.geomspace(0.1, 1e5, 31)
    templates = build_likelihood_templates(dec_deg=39.4, e_rec_edges_tev=e_edges)
    e_true = np.geomspace(0.1, 1e5, 160)
    phi_sig = 3.0e-11 * e_true ** (-2.4)
    counts_bin = folded_energy_counts(e_true, phi_sig, dec_deg=39.4, e_rec_edges_tev=e_edges)
    # Paired comparison between binned Poisson LLR and unbinned Braun+2008 LLR
    sim_sig_b = simulate_binned_likelihood_recovery(
        dec_deg=39.4,
        folded_signal_counts=counts_bin,
        e_rec_edges_tev=e_edges,
        n_trials=80,
        rng=np.random.default_rng(7),
        templates=templates,
    )
    sim_sig_u = simulate_point_source_recovery(
        dec_deg=39.4,
        folded_signal_counts=counts_bin,
        e_rec_edges_tev=e_edges,
        n_trials=30,
        rng=np.random.default_rng(7),
        templates=templates,
    )
    sim_bkg_b = simulate_binned_likelihood_recovery(
        dec_deg=39.4,
        folded_signal_counts=np.zeros_like(counts_bin),
        e_rec_edges_tev=e_edges,
        n_trials=120,
        rng=np.random.default_rng(19),
        conditioned_at_least_one=False,
        templates=templates,
    )
    assert float(np.mean(sim_sig_b["detected"])) > 0.90
    assert float(np.mean(sim_sig_u["detected"])) > 0.90
    assert float(np.mean(sim_bkg_b["detected"])) < 0.25
    # Both estimators yield consistent median TS (within 35%) and spectral index (within 0.3)
    ts_b, ts_u = float(np.median(sim_sig_b["ts"])), float(np.median(sim_sig_u["ts"]))
    assert 0.65 * ts_u < ts_b < 1.35 * ts_u
    assert (
        abs(float(np.median(sim_sig_b["gamma_hat"])) - float(np.median(sim_sig_u["gamma_hat"])))
        < 0.35
    )
