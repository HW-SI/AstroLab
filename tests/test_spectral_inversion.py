"""Independent unit tests for `astrolab.spectral_inversion`."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.special import gamma, gammaincc

from astrolab.spectral_inversion import (
    EV_PER_GEV,
    GEV_TO_ERG,
    MODEL_NAMES,
    MODEL_PARAMETER_NAMES,
    SpectralFitResult,
    broken_power_law_spectrum,
    cr_total_energy_erg,
    exponential_cutoff_power_law,
    fit_spectral_model,
    log_grid_quadrature_weights,
    particle_spectrum,
    power_law_spectrum,
    profile_amplitude_fit,
)

# Ten logarithmic gamma-ray bins and a particle grid for the synthetic fitting problems
E_GAMMA = np.geomspace(1.33, 237.0, 10)
PARTICLE_ENERGY = np.geomspace(1.0, 1.0e4, 500)


def _upper_incomplete_gamma(a: float, x: float) -> float:
    """Upper incomplete gamma function `Gamma(a, x)` for non-zero `a > -1` and `x > 0`.

    Uses SciPy's regularized function for `a > 0` and one step of the recurrence
    `Gamma(a + 1, x) = a Gamma(a, x) + x^a exp(-x)` for `-1 < a < 0`.
    """
    if a > 0.0:
        return float(gamma(a) * gammaincc(a, x))
    upper_next = gamma(a + 1.0) * gammaincc(a + 1.0, x)
    return float((upper_next - x**a * np.exp(-x)) / a)


def _toy_response(e_gamma: np.ndarray, energy: np.ndarray, width: float = 0.3) -> np.ndarray:
    """Toy radiative response in which a particle of energy `E` radiates around `E / 10`.

    Returns `R[j, k] = K(E_gamma_j, E_k) w_k` with a log-normal kernel `K` of logarithmic
    width `width` and trapezoidal weights `w_k`, so that `flux_j = sum_k R[j, k] N(E_k)`.
    """
    ln_offset = np.log(10.0 * e_gamma[:, None] / energy[None, :])
    kernel = np.exp(-0.5 * (ln_offset / width) ** 2) / energy[None, :]
    return kernel * log_grid_quadrature_weights(energy)[None, :]


def _synthetic_spectrum(model: str, params: list[float]) -> tuple[np.ndarray, ...]:
    """Noiseless binned spectrum, 5% uncertainties, and response for a known particle model."""
    response = _toy_response(E_GAMMA, PARTICLE_ENERGY)
    flux = response @ particle_spectrum(model, PARTICLE_ENERGY, params)
    return flux, 0.05 * flux, response


def test_parametric_spectra_follow_their_definitions() -> None:
    assert MODEL_NAMES == ("PL", "EPL", "BPL")
    assert [len(MODEL_PARAMETER_NAMES[name]) for name in MODEL_NAMES] == [2, 3, 4]

    energy = np.array([1.0, 10.0, 100.0, 1000.0])
    ratio = energy / 10.0

    pl = power_law_spectrum(energy, 2.0, 2.5)
    np.testing.assert_allclose(pl, 2.0 * ratio**-2.5, rtol=1e-13)

    epl = exponential_cutoff_power_law(energy, 2.0, 2.5, 300.0)
    np.testing.assert_allclose(epl, pl * np.exp(-energy / 300.0), rtol=1e-13)

    # A different anchor energy only rescales the amplitude
    pl_anchor = power_law_spectrum(energy, 2.0, 2.5, e0=1.0)
    np.testing.assert_allclose(pl_anchor, 2.0 * energy**-2.5, rtol=1e-13)

    # The broken power law has the two slopes on either side of a continuous break
    e_break = 50.0
    bpl = broken_power_law_spectrum(energy, 2.0, e_break, 2.0, 3.0)
    below = 2.0 * ratio**-2.0
    above = 2.0 * (e_break / 10.0) ** -2.0 * (energy / e_break) ** -3.0
    np.testing.assert_allclose(bpl, np.where(energy < e_break, below, above), rtol=1e-13)
    near_break = [e_break * (1.0 - 1e-12), e_break]
    edge = broken_power_law_spectrum(near_break, 2.0, e_break, 2.0, 3.0)
    assert edge[0] == pytest.approx(edge[1], rel=1e-10)

    # A very steep post-break slope neither overflows nor produces NaN
    steep = broken_power_law_spectrum(energy, 1.0, 5.0, 2.2, 107.16)
    assert np.all(np.isfinite(steep)) and np.all(steep >= 0.0)
    assert steep[0] == pytest.approx(10.0**2.2, rel=1e-13)
    assert np.all(np.diff(steep) < 0.0)

    # Parameter-vector dispatch broadcasts over leading axes
    batch = particle_spectrum("EPL", energy, [[2.0, 2.5, 300.0], [0.5, 1.8, 2000.0]])
    second = exponential_cutoff_power_law(energy, 0.5, 1.8, 2000.0)
    assert batch.shape == (2, 4)
    np.testing.assert_allclose(batch[0], epl, rtol=1e-13)
    np.testing.assert_allclose(batch[1], second, rtol=1e-13)
    np.testing.assert_allclose(particle_spectrum("PL", energy, [2.0, 2.5]), pl, rtol=1e-13)
    bpl_vector = particle_spectrum("BPL", energy, [2.0, e_break, 2.0, 3.0])
    np.testing.assert_allclose(bpl_vector, bpl, rtol=1e-13)

    with pytest.raises(ValueError):
        particle_spectrum("LOGPARABOLA", energy, [1.0, 2.0])
    with pytest.raises(ValueError):
        particle_spectrum("EPL", energy, [1.0, 2.0])
    with pytest.raises(ValueError):
        power_law_spectrum([-1.0, 1.0], 1.0, 2.0)
    with pytest.raises(ValueError):
        exponential_cutoff_power_law(energy, 1.0, 2.0, 0.0)


def test_total_energy_of_power_laws_is_analytic() -> None:
    amp_ev = 3.0e50  # particles per eV at the 10 GeV anchor
    amp_gev = amp_ev * EV_PER_GEV

    # Single power law: W = A e0^alpha E_min^(2 - alpha) / (alpha - 2)
    for alpha, e_min in ((2.6, 1.0), (2.05, 5.6), (4.5, 30.0)):
        expected = GEV_TO_ERG * amp_gev * 10.0**alpha * e_min ** (2.0 - alpha) / (alpha - 2.0)
        value = cr_total_energy_erg("PL", [amp_ev, alpha], e_min)
        assert float(value) == pytest.approx(expected, rel=1e-12)
    pl_reference = float(cr_total_energy_erg("PL", [amp_ev, 2.6], 1.0))

    # The same spectrum quoted per GeV, and the amplitude anchored at 1 GeV instead of 10 GeV
    per_gev = cr_total_energy_erg("PL", [amp_gev, 2.6], 1.0, amplitude_per_gev=True)
    assert float(per_gev) == pytest.approx(pl_reference, rel=1e-13)
    anchored = cr_total_energy_erg("PL", [amp_ev, 2.6], 1.0, e0_gev=1.0)
    assert pl_reference / float(anchored) == pytest.approx(10.0**2.6, rel=1e-12)

    # The integral diverges for alpha <= 2, and a zero amplitude carries no energy
    assert np.isinf(cr_total_energy_erg("PL", [amp_ev, 2.0], 1.0))
    assert np.isinf(cr_total_energy_erg("PL", [amp_ev, 1.7], 1.0))
    assert float(cr_total_energy_erg("PL", [0.0, 1.7], 1.0)) == 0.0

    # Broken power law: closed forms of the branches below and above the break
    e_break, alpha_1, alpha_2 = 250.0, 1.8, 3.2
    k = 2.0 - alpha_1
    lower = 10.0**alpha_1 * (e_break**k - 1.0) / k
    upper = (e_break / 10.0) ** -alpha_1 * e_break**2 / (alpha_2 - 2.0)
    expected_bpl = GEV_TO_ERG * amp_gev * (lower + upper)
    bpl = cr_total_energy_erg("BPL", [amp_ev, e_break, alpha_1, alpha_2], 1.0)
    assert float(bpl) == pytest.approx(expected_bpl, rel=1e-12)

    # alpha_1 = 2 exactly: E^2 N is flat below the break, so that branch is logarithmic
    expected_flat = GEV_TO_ERG * amp_gev * 100.0 * (np.log(1000.0) + 1.0)
    flat = cr_total_energy_erg("BPL", [amp_ev, 1000.0, 2.0, 3.0], 1.0)
    assert float(flat) == pytest.approx(expected_flat, rel=1e-12)

    # A degenerate, extremely steep post-break slope is integrated as given
    expected_steep = GEV_TO_ERG * amp_gev * 100.0 * (np.log(1000.0) + 1.0 / 105.16)
    steep = cr_total_energy_erg("BPL", [amp_ev, 1000.0, 2.0, 107.16], 1.0)
    assert float(steep) == pytest.approx(expected_steep, rel=1e-12)

    # E_min above the break: only the continuous upper branch contributes
    expected_above = GEV_TO_ERG * amp_gev * 2.0**-1.8 * 5.0**-3.2 * 100.0**2 / 1.2
    above = cr_total_energy_erg("BPL", [amp_ev, 20.0, 1.8, 3.2], 100.0)
    assert float(above) == pytest.approx(expected_above, rel=1e-12)

    # Equal slopes reduce to the single power law wherever the break sits
    for e_break_same in (0.3, 40.0, 5.0e4):
        same = cr_total_energy_erg("BPL", [amp_ev, e_break_same, 2.6, 2.6], 1.0)
        assert float(same) == pytest.approx(pl_reference, rel=1e-12)

    # A post-break slope <= 2 diverges unless the amplitude vanishes
    assert np.isinf(cr_total_energy_erg("BPL", [amp_ev, 50.0, 2.4, 1.9], 1.0))
    assert float(cr_total_energy_erg("BPL", [0.0, 50.0, 2.4, 1.9], 1.0)) == 0.0

    # Leading axes are vectorized
    batch = [[amp_ev, 250.0, 1.8, 3.2], [amp_ev, 1000.0, 2.0, 3.0]]
    both = cr_total_energy_erg("BPL", batch, 1.0)
    np.testing.assert_allclose(both, [expected_bpl, expected_flat], rtol=1e-12)

    with pytest.raises(ValueError):
        cr_total_energy_erg("PL", [-1.0, 2.5], 1.0)
    with pytest.raises(ValueError):
        cr_total_energy_erg("PL", [1.0, np.nan], 1.0)
    with pytest.raises(ValueError):
        cr_total_energy_erg("PL", [1.0, 2.5], 0.0)
    with pytest.raises(ValueError):
        cr_total_energy_erg("BPL", [1.0, 2.5, 3.0], 1.0)


def test_total_energy_of_cutoff_power_law_matches_incomplete_gamma() -> None:
    amp_ev = 1.0e48

    # W = A e0^alpha E_cut^(2 - alpha) Gamma(2 - alpha, E_min / E_cut), with cutoffs far
    # above, comparable to, and below E_min
    cases = ((1.5, 300.0, 1.0), (2.4, 2319.0, 1.0), (2.2, 0.5, 1.0), (2.6, 1.0e7, 5.6))
    for alpha, e_cut, e_min in cases:
        a = 2.0 - alpha
        moment = 10.0**alpha * e_cut**a * _upper_incomplete_gamma(a, e_min / e_cut)
        expected = GEV_TO_ERG * amp_ev * EV_PER_GEV * moment
        value = cr_total_energy_erg("EPL", [amp_ev, alpha, e_cut], e_min)
        assert float(value) == pytest.approx(expected, rel=1e-8)

    # The default quadrature is converged
    params = [amp_ev, 2.4, 2319.0]
    coarse = cr_total_energy_erg("EPL", params, 1.0)
    fine = cr_total_energy_erg("EPL", params, 1.0, n_panels=48, n_per_panel=16)
    assert float(coarse) == pytest.approx(float(fine), rel=1e-10)

    # A cutoff far above every energy of interest recovers the pure power law from below
    huge = float(cr_total_energy_erg("EPL", [amp_ev, 2.6, 1.0e13], 1.0))
    pure = float(cr_total_energy_erg("PL", [amp_ev, 2.6], 1.0))
    assert huge == pytest.approx(pure, rel=1e-6)
    assert huge < pure

    # Leading axes are vectorized
    rows = np.array([[amp_ev, 1.5, 300.0], [amp_ev, 2.4, 2319.0]])
    stacked = cr_total_energy_erg("EPL", np.stack([rows, rows]), 1.0)
    assert stacked.shape == (2, 2)
    np.testing.assert_allclose(stacked[0], stacked[1], rtol=1e-13)
    assert float(stacked[0, 1]) == pytest.approx(float(coarse), rel=1e-13)

    with pytest.raises(ValueError):
        cr_total_energy_erg("EPL", [amp_ev, 2.4, -5.0], 1.0)
    with pytest.raises(ValueError):
        cr_total_energy_erg("EPL", [amp_ev, 2.4, 100.0], 1.0, n_per_panel=2)


def test_total_energy_matches_numerical_integration_of_the_spectra() -> None:
    # Ties the spectrum functions to the energy integrals: W = integral E^2 N d(ln E)
    e_min = 5.6
    grid = np.geomspace(e_min, 1.0e9, 400001)
    cases = (
        ("PL", [2.0e49, 2.7]),
        ("EPL", [2.0e49, 2.1, 800.0]),
        ("BPL", [2.0e49, 120.0, 1.9, 3.4]),
    )
    for model, params in cases:
        per_gev = particle_spectrum(model, grid, params) * EV_PER_GEV
        numeric = GEV_TO_ERG * float(trapezoid(grid**2 * per_gev, np.log(grid)))
        value = float(cr_total_energy_erg(model, params, e_min))
        # The PL tail beyond the 1e9 GeV grid edge carries 1.7e-6 of the energy
        assert value == pytest.approx(numeric, rel=1e-5)


def test_log_grid_quadrature_weights_integrate_power_laws() -> None:
    energy = np.geomspace(1.0, 1.0e4, 2001)
    weights = log_grid_quadrature_weights(energy)
    assert weights.shape == energy.shape
    assert np.all(weights > 0.0)

    # integral dE / E is exact for the trapezoidal rule in ln E
    assert float(np.sum(weights / energy)) == pytest.approx(np.log(1.0e4), rel=1e-13)
    # integral E^-2 dE = 1 - 1e-4, second-order accurate
    assert float(np.sum(weights * energy**-2.0)) == pytest.approx(1.0 - 1.0e-4, rel=1e-5)
    # Identical to the trapezoidal rule applied to E g(E) in ln E
    values = energy**-2.3
    reference = float(trapezoid(values * energy, np.log(energy)))
    assert float(np.sum(weights * values)) == pytest.approx(reference, rel=1e-12)

    with pytest.raises(ValueError):
        log_grid_quadrature_weights([1.0])
    with pytest.raises(ValueError):
        log_grid_quadrature_weights([1.0, 3.0, 2.0])
    with pytest.raises(ValueError):
        log_grid_quadrature_weights([0.0, 1.0, 2.0])


def test_profile_amplitude_fit_closed_form() -> None:
    # Unweighted mean of two points: A = 1.5, chi2 = 0.25 + 0.25
    amp, chi2 = profile_amplitude_fit([1.0, 2.0], [1.0, 1.0], [1.0, 1.0])
    assert float(amp) == pytest.approx(1.5, rel=1e-14)
    assert float(chi2) == pytest.approx(0.5, rel=1e-14)

    # Inverse-variance weights: A = (1 + 3/4) / (1 + 1/4) = 1.4, chi2 = 0.16 + 0.64
    amp, chi2 = profile_amplitude_fit([1.0, 3.0], [1.0, 2.0], [1.0, 1.0])
    assert float(amp) == pytest.approx(1.4, rel=1e-14)
    assert float(chi2) == pytest.approx(0.8, rel=1e-13)

    # Batched bases: exactly proportional, identically zero, and anti-correlated
    y = np.array([2.0, 4.0, 6.0])
    sigma = np.array([0.5, 1.0, 2.0])
    bases = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -3.0]])
    chi2_null = float(np.sum((y / sigma) ** 2))
    assert chi2_null == pytest.approx(41.0, rel=1e-14)

    amp, chi2 = profile_amplitude_fit(y, sigma, bases)
    assert amp.shape == (3,) and chi2.shape == (3,)
    np.testing.assert_allclose(amp, [2.0, 0.0, 0.0], atol=1e-13)
    np.testing.assert_allclose(chi2, [0.0, chi2_null, chi2_null], atol=1e-11)

    signed, chi2_signed = profile_amplitude_fit(y, sigma, bases, non_negative=False)
    np.testing.assert_allclose(signed, [2.0, 0.0, -2.0], atol=1e-13)
    np.testing.assert_allclose(chi2_signed, [0.0, chi2_null, 0.0], atol=1e-11)

    # Per-unit-amplitude fluxes whose squares underflow float64 are still fitted exactly
    tiny, chi2_tiny = profile_amplitude_fit(y, sigma, 1.0e-200 * bases[0])
    assert float(tiny) == pytest.approx(2.0e200, rel=1e-12)
    assert float(chi2_tiny) == pytest.approx(0.0, abs=1e-11)

    # Extreme simultaneous rescaling (1e-160 and 1e+160) neither underflows nor overflows 1/sigma^2
    for scale_fac in (1.0e-160, 1.0e160):
        amp_s, chi2_s = profile_amplitude_fit(
            y * scale_fac, sigma * scale_fac, bases[0] * scale_fac
        )
        assert float(amp_s) == pytest.approx(2.0, rel=1e-12)
        assert float(chi2_s) == pytest.approx(0.0, abs=1e-11)

    with pytest.raises(ValueError):
        profile_amplitude_fit(y, [0.5, 0.0, 2.0], bases)
    with pytest.raises(ValueError):
        profile_amplitude_fit(y, sigma[:2], bases)
    with pytest.raises(ValueError):
        profile_amplitude_fit(y, sigma, bases[:, :2])
    with pytest.raises(ValueError):
        profile_amplitude_fit([2.0, np.nan, 6.0], sigma, bases)


def test_fit_recovers_cutoff_power_law_and_ranks_models() -> None:
    truth = [4.0, 2.2, 500.0]
    flux, sigma, response = _synthetic_spectrum("EPL", truth)

    fit = fit_spectral_model("EPL", flux, sigma, response, PARTICLE_ENERGY)
    assert isinstance(fit, SpectralFitResult)
    assert fit.model == "EPL" and fit.dof == 7
    np.testing.assert_allclose(fit.params, truth, rtol=1e-4)
    assert fit.chi2 < 1e-6
    assert fit.chi2 < fit.grid_chi2
    assert fit.chi2_red == pytest.approx(fit.chi2 / 7.0, rel=1e-12, abs=1e-300)
    np.testing.assert_allclose(fit.model_flux, flux, rtol=1e-5)
    assert fit.flags == () and not fit.degenerate

    # The returned amplitude reproduces the model flux through the response
    folded = response @ particle_spectrum("EPL", PARTICLE_ENERGY, fit.params)
    np.testing.assert_allclose(folded, fit.model_flux, rtol=1e-10)

    # A single power law cannot follow the cutoff
    poor = fit_spectral_model("PL", flux, sigma, response, PARTICLE_ENERGY)
    assert poor.dof == 8
    assert poor.chi2_red > 10.0
    assert poor.chi2 > 1.0e3 * fit.chi2


def test_fit_recovers_power_law_and_flags_degenerate_cutoff() -> None:
    truth = [4.0, 2.4]
    flux, sigma, response = _synthetic_spectrum("PL", truth)

    fit = fit_spectral_model("PL", flux, sigma, response, PARTICLE_ENERGY)
    assert fit.dof == 8
    np.testing.assert_allclose(fit.params, truth, rtol=1e-6)
    assert fit.chi2 < 1e-8
    assert fit.flags == ()

    # Fitting a cutoff to a pure power law pushes E_cut beyond the particle grid
    over = fit_spectral_model("EPL", flux, sigma, response, PARTICLE_ENERGY)
    assert over.params[2] > PARTICLE_ENERGY[-1]
    assert "cutoff_above_grid" in over.flags and over.degenerate
    assert over.params[1] == pytest.approx(2.4, abs=0.05)
    assert over.chi2 < 1.0

    # An index range that excludes the truth is reported as sitting on its bound
    bounds = {"alpha": (2.6, 3.0)}
    pinned = fit_spectral_model("PL", flux, sigma, response, PARTICLE_ENERGY, bounds=bounds)
    assert pinned.params[1] == pytest.approx(2.6, abs=1e-3)
    assert "at_bound:alpha" in pinned.flags and pinned.degenerate
    assert pinned.chi2 > fit.chi2


def test_fit_recovers_broken_power_law() -> None:
    # Break placed midway between two particle-grid nodes
    e_break = float(np.sqrt(PARTICLE_ENERGY[309] * PARTICLE_ENERGY[310]))
    assert 300.0 < e_break < 305.0
    truth = [4.0, e_break, 1.8, 3.1]
    flux, sigma, response = _synthetic_spectrum("BPL", truth)

    fit = fit_spectral_model("BPL", flux, sigma, response, PARTICLE_ENERGY)
    assert fit.dof == 6
    np.testing.assert_allclose(fit.params, truth, rtol=2e-2)
    assert fit.chi2 < 1e-2
    assert "break_unresolved" not in fit.flags

    poor = fit_spectral_model("PL", flux, sigma, response, PARTICLE_ENERGY)
    assert poor.chi2_red > 10.0

    # Grid refinement keeps BPL break stable even on weak-break spectra with wide error bars
    weak_flux, _, _ = _synthetic_spectrum("BPL", [4.0, 1200.0, 2.5, 2.85])
    wide_sigma = 0.20 * weak_flux
    grid_coarse = np.geomspace(1.0, 1.0e4, 240)
    grid_fine = np.geomspace(1.0, 1.0e4, 640)
    f_c = fit_spectral_model(
        "BPL", weak_flux, wide_sigma, _toy_response(E_GAMMA, grid_coarse), grid_coarse
    )
    f_f = fit_spectral_model(
        "BPL", weak_flux, wide_sigma, _toy_response(E_GAMMA, grid_fine), grid_fine
    )
    assert abs(f_c.params[1] / f_f.params[1] - 1.0) < 0.05
    assert abs(f_c.chi2 - f_f.chi2) < 1e-3


def test_fit_rejects_invalid_problems() -> None:
    flux, sigma, response = _synthetic_spectrum("PL", [4.0, 2.4])

    with pytest.raises(ValueError):
        fit_spectral_model("BPL", flux[:4], sigma[:4], response[:4], PARTICLE_ENERGY)
    with pytest.raises(ValueError):
        fit_spectral_model("PL", flux, sigma, response[:, :-1], PARTICLE_ENERGY)
    with pytest.raises(ValueError):
        fit_spectral_model("PL", flux, sigma, response, PARTICLE_ENERGY[::-1])
    with pytest.raises(ValueError):
        fit_spectral_model("PL", flux, sigma, response, PARTICLE_ENERGY, n_starts=0)
    with pytest.raises(ValueError):
        fit_spectral_model("PL", flux, sigma, response, PARTICLE_ENERGY, n_grid=(1,))
    with pytest.raises(ValueError):
        fit_spectral_model(
            "PL", flux, sigma, response, PARTICLE_ENERGY, bounds={"e_cut": (1.0, 10.0)}
        )
    with pytest.raises(ValueError):
        fit_spectral_model(
            "PL", flux, sigma, response, PARTICLE_ENERGY, bounds={"alpha": (3.0, 2.0)}
        )
    with pytest.raises(ValueError):
        fit_spectral_model("LOGPARABOLA", flux, sigma, response, PARTICLE_ENERGY)


def test_fit_tracks_mixed_converged_and_failed_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Failed starts never silently override converged minima or corrupt multimodal flags."""
    from types import SimpleNamespace

    import astrolab.spectral_inversion as si

    flux, sigma, response = _synthetic_spectrum("PL", [4.0, 2.4])
    calls = {"n": 0}

    def _mixed_least_squares(fun, x0, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            # Unconverged iterate sitting closer to the true alpha=2.4 (lower chi2)
            x_bad = np.array([2.40])
            return SimpleNamespace(x=x_bad, fun=fun(x_bad), success=False)
        # Converged iterate at slightly offset alpha=2.55 (higher chi2)
        x_ok = np.array([2.55])
        return SimpleNamespace(x=x_ok, fun=fun(x_ok), success=True)

    monkeypatch.setattr(si, "least_squares", _mixed_least_squares)
    res = fit_spectral_model("PL", flux, sigma, response, PARTICLE_ENERGY, n_starts=2)
    assert res.params[1] == pytest.approx(2.55, abs=1e-6)
    assert "unconverged_start_lower_chi2" in res.flags
    assert "optimizer_unconverged" not in res.flags
    assert "multimodal_minimum" not in res.flags

    # If every start fails to converge, flag optimizer_unconverged explicitly
    def _all_failed(fun, x0, **kwargs):
        x_bad = np.array([2.41])
        return SimpleNamespace(x=x_bad, fun=fun(x_bad), success=False)

    monkeypatch.setattr(si, "least_squares", _all_failed)
    res_fail = fit_spectral_model("PL", flux, sigma, response, PARTICLE_ENERGY, n_starts=2)
    assert "optimizer_unconverged" in res_fail.flags
    assert "multimodal_minimum" not in res_fail.flags
