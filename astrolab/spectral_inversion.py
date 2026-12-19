"""Parametric particle spectra, energy moments, and variable-projection spectral fitting.

Provides the power-law (PL), exponential-cutoff power-law (EPL), and continuous broken
power-law (BPL) particle distributions commonly fitted to gamma-ray spectra, exact total
energy integrals above a minimum energy, and a weighted non-linear least-squares fitter
that eliminates the linear amplitude analytically (variable projection).

Units and conventions:
    * `N(E)` is a differential particle number spectrum `dN/dE` per unit energy, anchored
      at a reference energy `e0`:
        - PL:  `N = A (E/e0)^-alpha`
        - EPL: `N = A (E/e0)^-alpha exp(-E/E_cut)`
        - BPL: `N = A (E/e0)^-alpha_1` for `E < E_break`, and
               `N = A (E_break/e0)^(alpha_2 - alpha_1) (E/e0)^-alpha_2` above (continuous).
    * Spectrum functions are unit-agnostic: `energy`, `e0`, `e_cut`, and `e_break` share one
      energy unit and `N` carries the unit of `amplitude`.
    * Parameter vectors use the column order `[A, alpha]` (PL), `[A, alpha, E_cut]` (EPL),
      and `[A, E_break, alpha_1, alpha_2]` (BPL).
    * `cr_total_energy_erg` takes energies in GeV (total particle energy `E`, not kinetic)
      and amplitudes in `eV^-1` by default, and returns erg.

Applicability limits:
    * Energy integrals extend to infinity. They diverge, and are returned as `inf`, when
      the high-energy slope is `<= 2` (PL `alpha`, BPL `alpha_2`).
    * Degenerate best-fit parameters (cutoffs far above the fitted band, very steep
      post-break slopes) are integrated as given and never clipped or dropped.
    * `fit_spectral_model` minimizes an uncorrelated chi-square. When bin errors are
      correlated the reduced chi-square only ranks models relative to each other.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares

FloatArray = NDArray[np.float64]

GEV_TO_ERG: float = 1.602176634e-3
"""Exact GeV to erg conversion."""

EV_PER_GEV: float = 1.0e9
"""Electron-volts per GeV."""

MODEL_NAMES: tuple[str, ...] = ("PL", "EPL", "BPL")
"""Supported particle spectrum models."""

MODEL_PARAMETER_NAMES: dict[str, tuple[str, ...]] = {
    "PL": ("amplitude", "alpha"),
    "EPL": ("amplitude", "alpha", "e_cut"),
    "BPL": ("amplitude", "e_break", "alpha_1", "alpha_2"),
}
"""Parameter-vector column order of each model."""

_DEFAULT_GRID: dict[str, tuple[int, ...]] = {"PL": (121,), "EPL": (41, 41), "BPL": (17, 21, 21)}


def _validate_model(model: str) -> str:
    if model not in MODEL_NAMES:
        raise ValueError(f"model must be one of {MODEL_NAMES}.")
    return model


def _positive_scalar(name: str, value: float) -> float:
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return val


def _positive_array(name: str, value: ArrayLike) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must be finite and strictly positive.")
    return arr


def power_law_spectrum(
    energy: ArrayLike, amplitude: ArrayLike, alpha: ArrayLike, *, e0: float = 10.0
) -> FloatArray:
    """Power-law spectrum `N(E) = A (E/e0)^-alpha` (inputs broadcast)."""
    e = _positive_array("energy", energy)
    ref = _positive_scalar("e0", e0)
    amp = np.asarray(amplitude, dtype=np.float64)
    index = np.asarray(alpha, dtype=np.float64)
    return amp * np.exp(-index * np.log(e / ref))


def exponential_cutoff_power_law(
    energy: ArrayLike,
    amplitude: ArrayLike,
    alpha: ArrayLike,
    e_cut: ArrayLike,
    *,
    e0: float = 10.0,
) -> FloatArray:
    """Cutoff power law `N(E) = A (E/e0)^-alpha exp(-E/E_cut)` (inputs broadcast).

    `amplitude` is the normalization in front of the exponential factor.
    """
    e = _positive_array("energy", energy)
    ref = _positive_scalar("e0", e0)
    cut = _positive_array("e_cut", e_cut)
    exponent = -np.asarray(alpha, dtype=np.float64) * np.log(e / ref) - e / cut
    return np.asarray(amplitude, dtype=np.float64) * np.exp(exponent)


def broken_power_law_spectrum(
    energy: ArrayLike,
    amplitude: ArrayLike,
    e_break: ArrayLike,
    alpha_1: ArrayLike,
    alpha_2: ArrayLike,
    *,
    e0: float = 10.0,
) -> FloatArray:
    """Continuous broken power law anchored at `e0` (inputs broadcast).

    `N(E) = A (E/e0)^-alpha_1` below `E_break` and
    `N(E) = A (E_break/e0)^-alpha_1 (E/E_break)^-alpha_2` at and above it. The upper branch
    is evaluated relative to `E_break`, so very steep `alpha_2` cannot overflow.
    """
    e = _positive_array("energy", energy)
    ref = _positive_scalar("e0", e0)
    brk = _positive_array("e_break", e_break)
    a1 = np.asarray(alpha_1, dtype=np.float64)
    a2 = np.asarray(alpha_2, dtype=np.float64)
    below = -a1 * np.log(e / ref)
    above = -a1 * np.log(brk / ref) - a2 * np.log(e / brk)
    return np.asarray(amplitude, dtype=np.float64) * np.exp(np.where(e < brk, below, above))


def particle_spectrum(
    model: str, energy: ArrayLike, params: ArrayLike, *, e0: float = 10.0
) -> FloatArray:
    """Evaluate a PL, EPL, or BPL spectrum from a parameter vector.

    Args:
        model: `"PL"`, `"EPL"`, or `"BPL"`.
        energy: Particle energies, shape `(M,)`.
        params: Parameter vectors in the model's column order, shape `(..., n_par)`.
        e0: Reference energy in the unit of `energy`.

    Returns:
        `N(E)` of shape `(..., M)` in the unit of the amplitude column.
    """
    key = _validate_model(model)
    par = np.asarray(params, dtype=np.float64)
    n_par = len(MODEL_PARAMETER_NAMES[key])
    if par.shape[-1] != n_par:
        raise ValueError(f"{key} params must have {n_par} columns.")
    e = np.asarray(energy, dtype=np.float64)
    cols = [par[..., i, None] for i in range(n_par)]
    if key == "PL":
        return power_law_spectrum(e, cols[0], cols[1], e0=e0)
    if key == "EPL":
        return exponential_cutoff_power_law(e, cols[0], cols[1], cols[2], e0=e0)
    return broken_power_law_spectrum(e, cols[0], cols[1], cols[2], cols[3], e0=e0)


def _expm1_over_x(x: FloatArray) -> FloatArray:
    """Return `(exp(x) - 1) / x` with the `x -> 0` limit handled."""
    small = np.abs(x) < 1.0e-8
    safe = np.where(small, 1.0, x)
    return np.where(small, 1.0 + 0.5 * x, np.expm1(safe) / safe)


def _tail_integral(e_lo: FloatArray, alpha: FloatArray) -> FloatArray:
    """Return `integral_{e_lo}^inf E (E/e_lo)^-alpha dE = e_lo^2 / (alpha - 2)`.

    The integral diverges for `alpha <= 2`, where `inf` is returned.
    """
    convergent = alpha > 2.0
    safe = np.where(convergent, alpha - 2.0, 1.0)
    return np.where(convergent, e_lo * e_lo / safe, np.inf)


def cr_total_energy_erg(
    model: str,
    params: ArrayLike,
    e_min_gev: float,
    e0_gev: float = 10.0,
    *,
    amplitude_per_gev: bool = False,
    n_panels: int = 24,
    n_per_panel: int = 12,
    cutoff_efolds: float = 50.0,
) -> FloatArray:
    """Total particle energy `W(> E_min) = integral_{E_min}^inf E N(E) dE` in erg.

    PL and BPL use exact piecewise-analytic integrals. EPL uses composite Gauss-Legendre
    quadrature in `ln E` on `[E_min, E_min + cutoff_efolds * E_cut]` (`n_panels` panels of
    `n_per_panel` nodes), which stays accurate for cutoffs many decades above `E_min`.

    Args:
        model: `"PL"`, `"EPL"`, or `"BPL"`.
        params: Parameter vectors in the model's column order, shape `(..., n_par)`, with
            energies in GeV and non-negative amplitudes in `eV^-1` (or `GeV^-1`).
        e_min_gev: Lower integration limit `E_min` [GeV].
        e0_gev: Reference energy of the amplitude [GeV].
        amplitude_per_gev: Set True if the amplitude column is in `GeV^-1`, not `eV^-1`.
        n_panels: Number of logarithmic panels for the EPL quadrature (>= 1).
        n_per_panel: Gauss-Legendre nodes per panel (>= 4).
        cutoff_efolds: EPL upper limit in units of `E_cut` above `E_min` (truncation error
            below `exp(-cutoff_efolds)`).

    Returns:
        `W` in erg with shape `params.shape[:-1]`; `inf` where the integral diverges.
    """
    key = _validate_model(model)
    e_min = _positive_scalar("e_min_gev", e_min_gev)
    e0 = _positive_scalar("e0_gev", e0_gev)
    par = np.asarray(params, dtype=np.float64)
    n_par = len(MODEL_PARAMETER_NAMES[key])
    if par.shape[-1] != n_par or not np.all(np.isfinite(par)):
        raise ValueError(f"{key} params must be finite with {n_par} columns.")
    amp = par[..., 0]
    if np.any(amp < 0.0):
        raise ValueError("Amplitudes must be non-negative.")
    amp_gev = amp if amplitude_per_gev else amp * EV_PER_GEV

    if key == "PL":
        alpha = par[..., 1]
        e_lo = np.full(alpha.shape, e_min)
        moment = np.exp(-alpha * np.log(e_min / e0)) * _tail_integral(e_lo, alpha)
    elif key == "EPL":
        if n_panels < 1 or n_per_panel < 4 or cutoff_efolds <= 0.0:
            raise ValueError("Need n_panels >= 1, n_per_panel >= 4, and cutoff_efolds > 0.")
        alpha = par[..., 1]
        e_cut = _positive_array("E_cut", par[..., 2])
        x_gl, w_gl = np.polynomial.legendre.leggauss(n_per_panel)
        edges = np.linspace(0.0, 1.0, n_panels + 1)
        width = np.diff(edges)
        t_nodes = (edges[:-1, None] + width[:, None] * 0.5 * (x_gl[None, :] + 1.0)).ravel()
        t_weights = (width[:, None] * 0.5 * w_gl[None, :]).ravel()
        ln_lo = np.log(e_min)
        ln_span = np.log(e_min + cutoff_efolds * e_cut) - ln_lo
        e = np.exp(ln_lo + ln_span[..., None] * t_nodes)
        # integral E N dE = integral E^2 N d(ln E)
        exponent = (2.0 - alpha[..., None]) * np.log(e / e0) - e / e_cut[..., None]
        moment = e0 * e0 * ln_span * (np.exp(exponent) @ t_weights)
    else:
        e_break = _positive_array("E_break", par[..., 1])
        alpha_1 = par[..., 2]
        alpha_2 = par[..., 3]
        # Lower branch on [E_min, E_break] (empty if E_min >= E_break)
        log_range = np.maximum(np.log(e_break / e_min), 0.0)
        k = 2.0 - alpha_1
        lower_norm = e0 * e0 * np.exp(k * np.log(e_min / e0))
        lower = lower_norm * log_range * _expm1_over_x(k * log_range)
        # Upper branch on [max(E_min, E_break), inf); a divergent tail stays inf
        e_lo = np.maximum(e_break, e_min)
        continuity = np.exp(-alpha_1 * np.log(e_break / e0) - alpha_2 * np.log(e_lo / e_break))
        tail = _tail_integral(e_lo, alpha_2)
        with np.errstate(invalid="ignore"):
            upper = np.where(np.isinf(tail), np.inf, continuity * tail)
        moment = lower + upper
    with np.errstate(invalid="ignore"):
        energy_gev = np.where(amp_gev > 0.0, amp_gev * moment, 0.0)
    return GEV_TO_ERG * energy_gev


def log_grid_quadrature_weights(energy: ArrayLike) -> FloatArray:
    """Trapezoidal weights `w_k` in `ln E` such that `integral g(E) dE ~ sum_k g(E_k) w_k`.

    Useful for folding a radiative kernel `K(E_gamma, E)` into a response matrix
    `R = K * w[None, :]` for `fit_spectral_model`.
    """
    e = _positive_array("energy", energy)
    if e.ndim != 1 or e.size < 2 or np.any(np.diff(e) <= 0.0):
        raise ValueError("energy must be a strictly increasing 1D array with >= 2 points.")
    dln = np.diff(np.log(e))
    weights = np.zeros_like(e)
    weights[:-1] += 0.5 * dln
    weights[1:] += 0.5 * dln
    return weights * e


def profile_amplitude_fit(
    y_obs: ArrayLike, sigma: ArrayLike, basis_flux: ArrayLike, *, non_negative: bool = True
) -> tuple[FloatArray, FloatArray]:
    """Best linear amplitude and chi-square of `y ~ A * basis` with Gaussian errors.

    Solves `A_* = sum(y f / sigma^2) / sum(f^2 / sigma^2)` and
    `chi^2 = sum(((y - A_* f) / sigma)^2)` for each basis vector `f`.

    Args:
        y_obs: Observed values, shape `(n_bins,)`.
        sigma: Strictly positive 1-sigma uncertainties, shape `(n_bins,)`.
        basis_flux: Model predictions for unit amplitude, shape `(..., n_bins)`.
        non_negative: If True (default), amplitudes are constrained to `A >= 0`.

    Returns:
        Tuple `(amplitude, chi2)`, each of shape `basis_flux.shape[:-1]`. A basis that is
        identically zero returns `amplitude = 0`.
    """
    y = np.asarray(y_obs, dtype=np.float64)
    sig = _positive_array("sigma", sigma)
    basis = np.asarray(basis_flux, dtype=np.float64)
    if y.ndim != 1 or sig.shape != y.shape or basis.shape[-1] != y.size:
        raise ValueError("y_obs and sigma must be 1D and match the last axis of basis_flux.")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(basis))):
        raise ValueError("y_obs and basis_flux must be finite.")
    # Scale-invariant weighted projection: normalize sigma and basis independently so
    # extreme scales (e.g. 1e-160 or 1e+160) never overflow or underflow 1 / sigma^2.
    y_w = y / sig
    s_scale = float(np.median(sig))
    sig_n = sig / s_scale
    b_scale = np.max(np.abs(basis), axis=-1)
    safe_b = np.where(b_scale > 0.0, b_scale, 1.0)
    w_unit = (basis / safe_b[..., None]) / sig_n
    w_scale = np.max(np.abs(w_unit), axis=-1)
    safe_w = np.where(w_scale > 0.0, w_scale, 1.0)
    unit = w_unit / safe_w[..., None]
    num = unit @ y_w
    den = np.sum(unit * unit, axis=-1)
    amp_unit = np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), 0.0)
    if non_negative:
        amp_unit = np.maximum(amp_unit, 0.0)
    resid = y_w - amp_unit[..., None] * unit
    chi2 = np.sum(resid * resid, axis=-1)
    active = (b_scale > 0.0) & (w_scale > 0.0)
    amplitude = np.where(active, (amp_unit / safe_w) * (s_scale / safe_b), 0.0)
    return np.asarray(amplitude, dtype=np.float64), np.asarray(chi2, dtype=np.float64)


@dataclass(frozen=True)
class SpectralFitResult:
    """Best-fit particle spectrum from `fit_spectral_model`.

    Attributes:
        model: `"PL"`, `"EPL"`, or `"BPL"`.
        params: Best-fit parameter vector in the model's column order (amplitude first).
        chi2: Minimum chi-square.
        dof: Degrees of freedom `n_bins - n_par`.
        chi2_red: Reduced chi-square `chi2 / dof`.
        model_flux: Best-fit model prediction in each bin, shape `(n_bins,)`.
        grid_chi2: Best chi-square found by the coarse grid scan before refinement.
        flags: Degeneracy diagnostics (e.g. `"at_bound:e_cut"`, `"cutoff_above_grid"`,
            `"break_unresolved"`); empty for a well-constrained interior optimum.
    """

    model: str
    params: FloatArray
    chi2: float
    dof: int
    chi2_red: float
    model_flux: FloatArray
    grid_chi2: float
    flags: tuple[str, ...]

    @property
    def degenerate(self) -> bool:
        """True if any degeneracy flag was raised."""
        return len(self.flags) > 0


def _shape_names(model: str) -> tuple[str, ...]:
    return MODEL_PARAMETER_NAMES[model][1:]


def _unit_spectra(model: str, theta: FloatArray, energy: FloatArray, e0: float) -> FloatArray:
    """Unit-amplitude spectra, shape `(n, M)`, for internal shape vectors `theta` `(n, k)`.

    Energy-like shape parameters (`e_cut`, `e_break`) are stored as `log10` in `theta`.
    """
    e = energy[None, :]
    if model == "PL":
        return power_law_spectrum(e, 1.0, theta[:, 0:1], e0=e0)
    if model == "EPL":
        return exponential_cutoff_power_law(e, 1.0, theta[:, 0:1], 10.0 ** theta[:, 1:2], e0=e0)
    return broken_power_law_spectrum(
        e, 1.0, 10.0 ** theta[:, 0:1], theta[:, 1:2], theta[:, 2:3], e0=e0
    )


def fit_spectral_model(
    model: str,
    y_obs: ArrayLike,
    sigma: ArrayLike,
    response: ArrayLike,
    particle_energy: ArrayLike,
    *,
    e0: float = 10.0,
    bounds: dict[str, tuple[float, float]] | None = None,
    n_grid: tuple[int, ...] | None = None,
    n_starts: int = 8,
    bound_tolerance: float = 1.0e-3,
) -> SpectralFitResult:
    """Fit a PL, EPL, or BPL particle spectrum to a binned spectrum by variable projection.

    The model prediction is linear in the particle spectrum,
    `flux_j = sum_k response[j, k] * N(E_k)`, so the amplitude is eliminated analytically
    with `profile_amplitude_fit` and only the shape parameters are optimized: a coarse grid
    scan seeds `n_starts` bounded least-squares refinements of the projected residuals.

    Args:
        model: `"PL"`, `"EPL"`, or `"BPL"`.
        y_obs: Observed spectrum, shape `(n_bins,)`.
        sigma: Strictly positive 1-sigma uncertainties, shape `(n_bins,)`.
        response: Linear response `(n_bins, M)` mapping `N(E_k)` to the observed quantity
            (radiative kernel times quadrature weights, in the units of `y_obs` per unit of
            `N`).
        particle_energy: Strictly increasing particle energies `E_k`, shape `(M,)`, in the
            energy unit of `e0`.
        e0: Reference energy of the amplitude.
        bounds: Optional `(low, high)` limits keyed by shape-parameter name (`"alpha"`,
            `"e_cut"`, `"e_break"`, `"alpha_1"`, `"alpha_2"`). Defaults: indices in
            `[0.5, 6]`, `e_break` within the particle grid, and `e_cut` from the grid minimum
            to 100 times the grid maximum.
        n_grid: Grid points per shape parameter for the coarse scan (model default if None).
        n_starts: Number of best grid points refined by least squares (>= 1).
        bound_tolerance: Fraction of a parameter's bounded range within which a best-fit
            value is flagged as sitting on that bound.

    Returns:
        `SpectralFitResult` with amplitude in units of `y_obs` per unit `response`.
    """
    key = _validate_model(model)
    ref = _positive_scalar("e0", e0)
    y = np.asarray(y_obs, dtype=np.float64)
    sig = _positive_array("sigma", sigma)
    resp = np.asarray(response, dtype=np.float64)
    energy = _positive_array("particle_energy", particle_energy)
    if energy.ndim != 1 or energy.size < 2 or np.any(np.diff(energy) <= 0.0):
        raise ValueError("particle_energy must be a strictly increasing 1D array.")
    if y.ndim != 1 or sig.shape != y.shape or resp.shape != (y.size, energy.size):
        raise ValueError("response must have shape (len(y_obs), len(particle_energy)).")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(resp))):
        raise ValueError("y_obs and response must be finite.")
    names = _shape_names(key)
    dof = y.size - (len(names) + 1)
    if dof <= 0:
        raise ValueError("Not enough bins for the number of fitted parameters.")
    if n_starts < 1:
        raise ValueError("n_starts must be >= 1.")

    limits = {
        "alpha": (0.5, 6.0),
        "alpha_1": (0.5, 6.0),
        "alpha_2": (0.5, 6.0),
        "e_cut": (float(energy[0]), 100.0 * float(energy[-1])),
        "e_break": (float(energy[0]), float(energy[-1])),
    }
    if bounds is not None:
        unknown = set(bounds) - set(names)
        if unknown:
            raise ValueError(f"Unknown bound keys for {key}: {sorted(unknown)}.")
        limits.update({k: (float(v[0]), float(v[1])) for k, v in bounds.items()})
    is_log = np.array([name.startswith("e_") for name in names])
    lo = np.empty(len(names))
    hi = np.empty(len(names))
    for i, name in enumerate(names):
        low, high = limits[name]
        if not (np.isfinite(low) and np.isfinite(high)) or high <= low:
            raise ValueError(f"Invalid bounds for {name}.")
        if is_log[i]:
            if low <= 0.0:
                raise ValueError(f"Bounds for {name} must be strictly positive.")
            low, high = np.log10(low), np.log10(high)
        lo[i], hi[i] = low, high

    def _projected(theta: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Amplitude, chi-square, and unit-amplitude flux for shape vectors `(n, k)`."""
        basis = _unit_spectra(key, theta, energy, ref) @ resp.T
        amplitude, chi2 = profile_amplitude_fit(y, sig, basis)
        return amplitude, chi2, basis

    def _residuals(theta_1d: FloatArray) -> FloatArray:
        amplitude, _, basis = _projected(theta_1d[None, :])
        return (y - amplitude[0] * basis[0]) / sig

    # Coarse grid scan over the bounded shape-parameter box
    counts = _DEFAULT_GRID[key] if n_grid is None else tuple(int(n) for n in n_grid)
    if len(counts) != len(names) or any(n < 2 for n in counts):
        raise ValueError(f"n_grid must give >= 2 points for each of {names}.")
    axes = [np.linspace(lo[i], hi[i], counts[i]) for i in range(len(names))]
    theta_grid = np.stack([m.ravel() for m in np.meshgrid(*axes, indexing="ij")], axis=-1)
    _, chi2_grid, _ = _projected(theta_grid)
    order_all = np.argsort(chi2_grid, kind="stable")
    span = hi - lo
    best_theta = theta_grid[order_all[0]].copy()
    best_chi2 = float(chi2_grid[order_all[0]])
    grid_chi2 = best_chi2

    # Select well-separated multi-start seeds across normalized shape space so local
    # refinements do not cluster inside a single shallow valley.
    selected: list[int] = [int(order_all[0])]
    if key == "BPL" and n_starts > 1:
        # Ensure at least one seed per e_break slice to probe distinct break-energy basins
        chi2_3d = chi2_grid.reshape(counts)
        n_slices = min(4, counts[0], n_starts)
        slice_bounds = np.linspace(0, counts[0], n_slices + 1, dtype=int)
        for s_lo, s_hi in zip(slice_bounds[:-1], slice_bounds[1:]):
            if s_hi <= s_lo:
                continue
            sub_idx = int(np.argmin(chi2_3d[s_lo:s_hi]))
            i0, i1, i2 = np.unravel_index(sub_idx, (s_hi - s_lo, counts[1], counts[2]))
            flat_idx = int(np.ravel_multi_index((s_lo + i0, i1, i2), counts))
            if flat_idx not in selected and len(selected) < n_starts:
                selected.append(flat_idx)

    norm_grid = (theta_grid - lo) / span
    for idx_cand in order_all[1:]:
        if len(selected) >= n_starts:
            break
        idx_i = int(idx_cand)
        if idx_i in selected:
            continue
        dists = np.linalg.norm(norm_grid[selected] - norm_grid[idx_i], axis=1)
        if np.all(dists >= 0.18):
            selected.append(idx_i)
    for idx_cand in order_all[1:]:
        if len(selected) >= n_starts:
            break
        idx_i = int(idx_cand)
        if idx_i not in selected:
            selected.append(idx_i)

    # Local refinement of the projected residuals from separated starting points;
    # keep converged and unconverged candidates strictly separated.
    converged: list[tuple[FloatArray, float]] = []
    unconverged: list[tuple[FloatArray, float]] = []
    for start in theta_grid[selected]:
        sol = least_squares(
            _residuals, start, bounds=(lo, hi), xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=600
        )
        chi2_sol = float(np.sum(sol.fun * sol.fun))
        if np.isfinite(chi2_sol):
            x_sol = np.asarray(sol.x, dtype=np.float64)
            if bool(sol.success):
                converged.append((x_sol, chi2_sol))
            else:
                unconverged.append((x_sol, chi2_sol))

    flags: list[str] = []
    if converged:
        best_theta, best_chi2 = min(converged, key=lambda item: item[1])
        if unconverged and min(c for _, c in unconverged) < best_chi2 - 1e-9:
            flags.append("unconverged_start_lower_chi2")
    else:
        flags.append("optimizer_unconverged")
        if unconverged:
            cand_theta, cand_chi2 = min(unconverged, key=lambda item: item[1])
            if cand_chi2 < best_chi2:
                best_theta, best_chi2 = cand_theta, cand_chi2

    amplitude, chi2_final, basis = _projected(best_theta[None, :])
    shape_values = np.where(is_log, 10.0**best_theta, best_theta)
    params = np.concatenate([[float(amplitude[0])], shape_values])

    for i, name in enumerate(names):
        if min(best_theta[i] - lo[i], hi[i] - best_theta[i]) <= bound_tolerance * span[i]:
            flags.append(f"at_bound:{name}")
    if key == "EPL" and shape_values[1] > energy[-1]:
        flags.append("cutoff_above_grid")
    if key == "BPL" and abs(shape_values[2] - shape_values[1]) < 1.0e-3:
        flags.append("break_unresolved")
    if amplitude[0] <= 0.0:
        flags.append("zero_amplitude")
    # Flag genuinely distinct converged local minima with statistically comparable chi-square
    if converged:
        best_norm = (best_theta - lo) / span
        for x_sol, chi2_sol in converged:
            dist = float(np.linalg.norm((x_sol - lo) / span - best_norm))
            if (
                dist > 0.15
                and chi2_sol <= best_chi2 + 1.0
                and chi2_sol <= 1.25 * max(best_chi2, 1e-6)
            ):
                flags.append("multimodal_minimum")
                break

    return SpectralFitResult(
        model=key,
        params=params,
        chi2=float(chi2_final[0]),
        dof=int(dof),
        chi2_red=float(chi2_final[0]) / dof,
        model_flux=amplitude[0] * basis[0],
        grid_chi2=grid_chi2,
        flags=tuple(flags),
    )
