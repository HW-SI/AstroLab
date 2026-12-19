"""Finite-age one-zone leaky-box electron spectra with radiative cooling and escape.

Solves the volume-integrated kinetic equation of a source that switched on a time `t_age`
ago and injects continuously,

    dN/dt = d[b(E) N]/dE - N / t_esc(E) + Q(E),        N(E, t = 0) = 0,

for quadratic (synchrotron + Thomson inverse-Compton) losses `b(E) = b0 E^2` and an escape
rate `1 / t_esc = 1 / t_adv + 1 / t_diff(E)` made of energy-independent advection and
power-law diffusive escape `t_diff(E) = t_diff0 (E / E0)^-delta`. Along a cooling
characteristic the survival probability is `exp(-tau)` with the escape optical depth

    tau(E, E') = integral_E^E' dE'' / [b(E'') t_esc(E'')] = tau_adv + tau_diff,
    tau_adv    = (1 / E - 1 / E') / (b0 t_adv),
    tau_diff   = (E / E0)^(delta - 1) expm1[(delta - 1) ln(E' / E)]
                 / [(delta - 1) b0 t_diff0 E0],

whose `delta -> 1` limit `ln(E' / E) / (b0 t_diff0 E0)` is reached without cancellation.
The finite-age solution is

    N(E) = 1 / (b0 E^2) integral_E^E_up(E) Q(E') exp[-tau(E, E')] dE',
    E_up(E) = min(E_max, E / (1 - b0 t_age E))   if b0 t_age E < 1,   else E_max,

with cooling-break energy `E_br = 1 / (b0 t_age)`.

Units and conventions:
    * Gaussian cgs throughout: energies in `erg`, times in `s`, lengths in `cm`.
    * `E` is the total (ultra-relativistic) electron energy. `N(E) = dN/dE` in `erg^-1` is
      the volume-integrated differential electron number and `Q(E)` in `s^-1 erg^-1` the
      differential injection rate.
    * `b0` in `erg^-1 s^-1`, so `b(E) = b0 E^2` is the loss rate in `erg s^-1`.
    * Powers are in `erg s^-1`.

Applicability: quadratic losses only (no Klein-Nishina, adiabatic, or bremsstrahlung terms)
and time-independent `Q`, `b0`, and escape times. `Q` must be smooth on each integration
range; a hard injection cutoff is imposed through `e_max_erg`, not inside `Q`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

__all__ = [
    "LeakyBoxEnergyBudget",
    "escape_optical_depth",
    "finite_age_escape_spectrum",
    "finite_age_storage_power",
    "finite_age_upper_energy",
    "leaky_box_energy_budget",
    "power_law_diffusion_escape_time",
]


def _positive_scalar(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return val


def _positive_or_infinite(name: str, value: float) -> float:
    val = float(value)
    if math.isnan(val) or val <= 0.0:
        raise ValueError(f"{name} must be strictly positive (use numpy.inf to disable).")
    return val


def _finite_scalar(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite.")
    return val


def _positive_array(name: str, value: ArrayLike) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must contain finite strictly positive values.")
    return arr


def _gauss_legendre_unit(n_nodes: int, n_panels: int) -> tuple[FloatArray, FloatArray]:
    """Composite Gauss-Legendre abscissae and weights on the unit interval `[0, 1]`."""
    order = int(n_nodes)
    panels = int(n_panels)
    if order < 4:
        raise ValueError("n_nodes must be at least 4.")
    if panels < 1:
        raise ValueError("n_panels must be at least 1.")
    gl_x, gl_w = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(0.0, 1.0, panels + 1)
    lower = edges[:-1, None]
    step = np.diff(edges)[:, None]
    nodes = lower + 0.5 * step * (gl_x[None, :] + 1.0)
    weights = 0.5 * step * gl_w[None, :]
    return nodes.ravel(), weights.ravel()


def _log_trapezoid_weights(grid: FloatArray) -> FloatArray:
    """Trapezoidal weights in `ln(grid)` for a strictly increasing 1D grid."""
    dln = np.diff(np.log(grid))
    weights = np.zeros_like(grid)
    weights[:-1] += 0.5 * dln
    weights[1:] += 0.5 * dln
    return weights


def _optical_depth_from_log_ratio(
    e_erg: FloatArray,
    log_ratio: FloatArray,
    b0: float,
    t_adv: float,
    t_diff0: float,
    e0: float,
    delta: float,
) -> FloatArray:
    """Escape optical depth `tau(E, E exp(log_ratio))` for `log_ratio >= 0` (broadcasting)."""
    shape = np.broadcast_shapes(np.shape(e_erg), np.shape(log_ratio))
    tau = np.zeros(shape, dtype=np.float64)
    if math.isfinite(t_adv):
        tau = tau - np.expm1(-log_ratio) / (b0 * t_adv * e_erg)
    if math.isfinite(t_diff0):
        slope = delta - 1.0
        growth = log_ratio if slope == 0.0 else np.expm1(slope * log_ratio) / slope
        tau = tau + np.power(e_erg / e0, slope) * growth / (b0 * t_diff0 * e0)
    return tau


def _evaluate_injection(
    q_fn: Callable[[FloatArray], FloatArray],
    energy_erg: FloatArray,
) -> FloatArray:
    q_vals = np.asarray(q_fn(energy_erg), dtype=np.float64)
    if q_vals.shape != energy_erg.shape:
        raise ValueError("q_fn must return an array with the same shape as its energy input.")
    if not np.all(np.isfinite(q_vals)) or np.any(q_vals < 0.0):
        raise ValueError("q_fn must return finite non-negative injection rates.")
    return q_vals


def power_law_diffusion_escape_time(
    energy_erg: ArrayLike,
    r_cm: float,
    d0_cm2_s: float,
    e0_erg: float,
    delta: float,
    geom_factor: float = 4.0,
) -> FloatArray:
    """Diffusive escape time `t_diff = R^2 / (g D(E))` for `D(E) = D0 (E / E0)^delta`.

    Args:
        energy_erg: Particle energy/energies `E > 0` in `erg`.
        r_cm: Size `R > 0` of the confinement region in `cm`.
        d0_cm2_s: Diffusion coefficient `D0 > 0` at the reference energy, in `cm^2 s^-1`.
        e0_erg: Reference energy `E0 > 0` in `erg`.
        delta: Energy index of the diffusion coefficient (`1` for Bohm, `1/3` for Kolmogorov).
        geom_factor: Geometric prefactor `g > 0` (`4` for the one-dimensional `R^2 / 4D`
            convention, `6` for three-dimensional isotropic diffusion out of a sphere).

    Returns:
        Escape time in `s` with the shape of `energy_erg`.
    """
    energy = _positive_array("energy_erg", energy_erg)
    radius = _positive_scalar("r_cm", r_cm)
    d0 = _positive_scalar("d0_cm2_s", d0_cm2_s)
    e0 = _positive_scalar("e0_erg", e0_erg)
    index = _finite_scalar("delta", delta)
    geom = _positive_scalar("geom_factor", geom_factor)
    return (radius * radius / (geom * d0)) * np.power(energy / e0, -index)


def escape_optical_depth(
    e_erg: ArrayLike,
    e_prime_erg: ArrayLike,
    b0_cgs: float,
    t_adv_s: float = np.inf,
    t_diff0_s: float = np.inf,
    e0_erg: float = 1.0,
    delta: float = 1.0 / 3.0,
) -> FloatArray:
    """Escape optical depth `tau(E, E')` accumulated while cooling from `E'` down to `E`.

    Evaluates `tau = integral_E^E' dE'' / [b0 E''^2 t_esc(E'')]` with
    `1 / t_esc = 1 / t_adv + (E'' / E0)^delta / t_diff0` in closed form, using `expm1` so
    that nearly equal energies and the logarithmic `delta -> 1` limit lose no precision.

    Args:
        e_erg: Final (observed) electron energy `E > 0` in `erg`.
        e_prime_erg: Injection energy `E' >= E` in `erg` (broadcast against `e_erg`).
        b0_cgs: Quadratic loss coefficient `b0 > 0` in `erg^-1 s^-1` (`b = b0 E^2`).
        t_adv_s: Energy-independent advective escape time in `s` (`inf` disables advection).
        t_diff0_s: Diffusive escape time at `e0_erg` in `s` (`inf` disables diffusion).
        e0_erg: Reference energy `E0 > 0` of the diffusive escape time, in `erg`.
        delta: Energy index of the diffusion coefficient, `t_diff = t_diff0 (E / E0)^-delta`.

    Returns:
        Dimensionless optical depth `tau >= 0`, broadcast over `e_erg` and `e_prime_erg`.
    """
    energy = _positive_array("e_erg", e_erg)
    energy_prime = _positive_array("e_prime_erg", e_prime_erg)
    if np.any(energy_prime < energy):
        raise ValueError("e_prime_erg must be greater than or equal to e_erg.")
    b0 = _positive_scalar("b0_cgs", b0_cgs)
    t_adv = _positive_or_infinite("t_adv_s", t_adv_s)
    t_diff0 = _positive_or_infinite("t_diff0_s", t_diff0_s)
    e0 = _positive_scalar("e0_erg", e0_erg)
    index = _finite_scalar("delta", delta)
    # Use log1p((E' - E) / E) so near-equal energies lose no significant digits
    log_ratio = np.log1p((energy_prime - energy) / energy)
    return _optical_depth_from_log_ratio(energy, log_ratio, b0, t_adv, t_diff0, e0, index)


def finite_age_upper_energy(
    e_erg: ArrayLike,
    b0_cgs: float,
    t_age_s: float,
    e_max_erg: float,
) -> FloatArray:
    """Largest injection energy `E_up(E)` that has cooled to `E` within the source age.

    `E_up = min(E_max, E / (1 - b0 t_age E))` below the cooling break `E_br = 1 / (b0 t_age)`
    and `E_up = E_max` at and above it (also for `t_age = inf`, the steady state). For
    `E >= E_max` the result is `E_max`, i.e. an empty injection range.

    Args:
        e_erg: Electron energy/energies `E > 0` in `erg`.
        b0_cgs: Quadratic loss coefficient `b0 > 0` in `erg^-1 s^-1`.
        t_age_s: Source age `t_age > 0` in `s` (`inf` for the steady state).
        e_max_erg: Maximum injected energy `E_max > 0` in `erg`.

    Returns:
        `E_up` in `erg` with the shape of `e_erg`.
    """
    energy = _positive_array("e_erg", e_erg)
    b0 = _positive_scalar("b0_cgs", b0_cgs)
    t_age = _positive_or_infinite("t_age_s", t_age_s)
    e_max = _positive_scalar("e_max_erg", e_max_erg)
    cooled = b0 * t_age * energy
    young = cooled < 1.0
    remaining = np.where(young, 1.0 - cooled, 1.0)
    return np.where(young, np.minimum(e_max, energy / remaining), e_max)


def _log_integration_width(
    energy: FloatArray,
    b0: float,
    t_age: float,
    e_max: float,
) -> FloatArray:
    """`ln(E_up / E) >= 0`, evaluated with `log1p` so that `E << E_br` keeps full precision."""
    cooled = b0 * t_age * energy
    young = cooled < 1.0
    width_age = np.where(young, -np.log1p(-np.where(young, cooled, 0.0)), np.inf)
    width_max = np.log(e_max / energy)
    return np.maximum(np.minimum(width_max, width_age), 0.0)


def finite_age_escape_spectrum(
    e_erg: ArrayLike,
    q_fn: Callable[[FloatArray], FloatArray],
    b0_cgs: float,
    t_age_s: float,
    e_max_erg: float,
    *,
    t_adv_s: float = np.inf,
    t_diff0_s: float = np.inf,
    e0_erg: float = 1.0,
    delta: float = 1.0 / 3.0,
    n_nodes: int = 80,
    n_panels: int = 1,
) -> FloatArray:
    """Finite-age electron spectrum `N(E)` with quadratic cooling and advective/diffusive escape.

    Integrates the characteristic solution
    `N(E) = 1 / (b0 E^2) integral_E^E_up Q(E') exp[-tau(E, E')] dE'` with Gauss-Legendre
    quadrature in `ln E'` on `[ln E, ln E_up(E)]`, where `E_up` is given by
    `finite_age_upper_energy` and `tau` by `escape_optical_depth`.

    Args:
        e_erg: Electron energy/energies `E > 0` in `erg` at which to evaluate `N`.
        q_fn: Vectorised injection rate `Q(E')` in `s^-1 erg^-1`; it is called with a float64
            array of energies in `erg` and must return a non-negative array of the same shape.
            `Q` must be smooth on `[E, E_max]`; impose a hard cutoff through `e_max_erg`.
        b0_cgs: Quadratic loss coefficient `b0 > 0` in `erg^-1 s^-1` (`b = b0 E^2`).
        t_age_s: Source age `t_age > 0` in `s` (`inf` gives the steady-state solution).
        e_max_erg: Maximum injected energy `E_max > 0` in `erg` (`N = 0` for `E >= E_max`).
        t_adv_s: Energy-independent advective escape time in `s` (`inf` disables advection).
        t_diff0_s: Diffusive escape time at `e0_erg` in `s` (`inf` disables diffusion).
        e0_erg: Reference energy `E0 > 0` of the diffusive escape time, in `erg`.
        delta: Energy index of the diffusion coefficient, `t_diff = t_diff0 (E / E0)^-delta`.
        n_nodes: Gauss-Legendre order per panel (`>= 4`, default `80`).
        n_panels: Number of equal panels in `ln E'` (default `1`; raise for convergence tests
            or for optical depths that vary by more than a few tens across the range).

    Returns:
        `N(E) = dN/dE` in `erg^-1` with the shape of `e_erg`.
    """
    energy_in = _positive_array("e_erg", e_erg)
    b0 = _positive_scalar("b0_cgs", b0_cgs)
    t_age = _positive_or_infinite("t_age_s", t_age_s)
    e_max = _positive_scalar("e_max_erg", e_max_erg)
    t_adv = _positive_or_infinite("t_adv_s", t_adv_s)
    t_diff0 = _positive_or_infinite("t_diff0_s", t_diff0_s)
    e0 = _positive_scalar("e0_erg", e0_erg)
    index = _finite_scalar("delta", delta)
    nodes, weights = _gauss_legendre_unit(n_nodes, n_panels)

    energy = np.atleast_1d(energy_in).ravel()
    width = _log_integration_width(energy, b0, t_age, e_max)

    # Strong-escape domain splitting: when tau(E, E_up) > 45, split [0, width] at the
    # point w_split where tau(E, E exp(w_split)) = 45 so BOTH the sharp low-E' boundary
    # layer [0, w_split] AND the remaining high-E' interval [w_split, width] are resolved
    # by full Gauss-Legendre quadrature (never discarding high-E' injection peaks!).
    tau_split = 45.0
    tau_end = _optical_depth_from_log_ratio(energy, width, b0, t_adv, t_diff0, e0, index)
    steep = (width > 0.0) & (tau_end > tau_split)

    def _integrate_segment(e_sub: FloatArray, w_lo: FloatArray, w_hi: FloatArray) -> FloatArray:
        span = w_hi - w_lo
        log_ratio = w_lo[:, None] + span[:, None] * nodes[None, :]
        energy_prime = e_sub[:, None] * np.exp(log_ratio)
        q_vals = _evaluate_injection(q_fn, energy_prime)
        tau = _optical_depth_from_log_ratio(
            e_sub[:, None], log_ratio, b0, t_adv, t_diff0, e0, index
        )
        return span * ((q_vals * energy_prime * np.exp(-tau)) @ weights)

    integral = np.zeros_like(energy)
    normal = ~steep & (width > 0.0)
    if np.any(normal):
        integral[normal] = _integrate_segment(
            energy[normal], np.zeros(int(np.sum(normal)), dtype=np.float64), width[normal]
        )
    if np.any(steep):
        e_st = energy[steep]
        lo = np.zeros_like(e_st)
        hi = width[steep].copy()
        for _ in range(56):
            mid = 0.5 * (lo + hi)
            tau_mid = _optical_depth_from_log_ratio(e_st, mid, b0, t_adv, t_diff0, e0, index)
            above = tau_mid > tau_split
            hi = np.where(above, mid, hi)
            lo = np.where(above, lo, mid)
        w_split = hi
        integral[steep] = _integrate_segment(
            e_st, np.zeros_like(e_st), w_split
        ) + _integrate_segment(e_st, w_split, width[steep])
    return (integral / (b0 * energy * energy)).reshape(energy_in.shape)


def finite_age_storage_power(
    q_fn: Callable[[FloatArray], FloatArray],
    b0_cgs: float,
    t_age_s: float,
    e_lo_erg: float,
    e_max_erg: float,
    *,
    t_adv_s: float = np.inf,
    t_diff0_s: float = np.inf,
    e0_erg: float = 1.0,
    delta: float = 1.0 / 3.0,
    n_nodes: int = 80,
    n_panels: int = 1,
) -> float:
    """Rate `dW/dt` at which the electron energy stored above `e_lo_erg` still grows.

    For the finite-age solution the stored energy `W = integral_{E_lo}^{E_max} E N dE` grows
    at the rate carried today by the oldest cohort, i.e. by the electrons injected at switch-on
    that have survived escape and still lie above `E_lo`:

        dW/dt = integral_{E_up(E_lo)}^{E_max} Q(E') eps(E') exp[-tau(eps(E'), E')] dE',
        eps(E') = E' / (1 + b0 t_age E'),

    where `eps(E')` is the present energy of an electron injected with `E'` a time `t_age`
    ago. It closes the instantaneous power budget of `leaky_box_energy_budget` exactly and
    vanishes in the steady state (`t_age = inf`) or once `E_lo >= E_br = 1 / (b0 t_age)`.

    Args:
        q_fn: Vectorised injection rate `Q(E')` in `s^-1 erg^-1` (see
            `finite_age_escape_spectrum`), smooth on `[E_up(E_lo), E_max]`.
        b0_cgs: Quadratic loss coefficient `b0 > 0` in `erg^-1 s^-1`.
        t_age_s: Source age `t_age > 0` in `s` (`inf` returns `0`).
        e_lo_erg: Lower energy bound `E_lo > 0` of the stored-energy integral, in `erg`.
        e_max_erg: Maximum injected energy `E_max > 0` in `erg`.
        t_adv_s: Energy-independent advective escape time in `s` (`inf` disables advection).
        t_diff0_s: Diffusive escape time at `e0_erg` in `s` (`inf` disables diffusion).
        e0_erg: Reference energy `E0 > 0` of the diffusive escape time, in `erg`.
        delta: Energy index of the diffusion coefficient.
        n_nodes: Gauss-Legendre order per panel (`>= 4`, default `80`).
        n_panels: Number of equal panels in `ln E'` (default `1`).

    Returns:
        Storage power `dW/dt >= 0` in `erg s^-1`.
    """
    b0 = _positive_scalar("b0_cgs", b0_cgs)
    t_age = _positive_or_infinite("t_age_s", t_age_s)
    e_lo = _positive_scalar("e_lo_erg", e_lo_erg)
    e_max = _positive_scalar("e_max_erg", e_max_erg)
    t_adv = _positive_or_infinite("t_adv_s", t_adv_s)
    t_diff0 = _positive_or_infinite("t_diff0_s", t_diff0_s)
    e0 = _positive_scalar("e0_erg", e0_erg)
    index = _finite_scalar("delta", delta)
    nodes, weights = _gauss_legendre_unit(n_nodes, n_panels)

    cooled_lo = b0 * t_age * e_lo
    if not math.isfinite(t_age) or cooled_lo >= 1.0:
        return 0.0
    e_start = e_lo / (1.0 - cooled_lo)
    if e_start >= e_max:
        return 0.0

    width = math.log(e_max / e_start)
    energy_prime = e_start * np.exp(width * nodes)
    cooled = b0 * t_age * energy_prime
    energy_now = energy_prime / (1.0 + cooled)
    tau = _optical_depth_from_log_ratio(
        energy_now,
        np.log1p(cooled),
        b0,
        t_adv,
        t_diff0,
        e0,
        index,
    )
    q_vals = _evaluate_injection(q_fn, energy_prime)
    integrand = q_vals * energy_prime * energy_now * np.exp(-tau)
    return float(width * np.dot(integrand, weights))


@dataclass(frozen=True)
class LeakyBoxEnergyBudget:
    """Instantaneous power budget of a one-zone leaky box (all powers in `erg s^-1`).

    Attributes:
        injected_erg_s: Injected power `integral E Q dE` over the grid.
        radiated_erg_s: Radiated power `integral b(E) N dE`.
        escaped_erg_s: Power carried away by escaping particles `integral E N / t_esc dE`.
        boundary_erg_s: Energy flux `E_lo b(E_lo) N(E_lo)` of particles cooling below the
            lowest grid energy `E_lo`.
        storage_erg_s: Growth rate `dW/dt` of the stored particle energy (`0` in steady state).
        stored_energy_erg: Stored particle energy `W = integral E N dE` in `erg`.
    """

    injected_erg_s: float
    radiated_erg_s: float
    escaped_erg_s: float
    boundary_erg_s: float
    storage_erg_s: float
    stored_energy_erg: float

    @property
    def accounted_erg_s(self) -> float:
        """Sum of all sinks: radiated + escaped + boundary flux + storage growth."""
        sinks = self.radiated_erg_s + self.escaped_erg_s
        return sinks + self.boundary_erg_s + self.storage_erg_s

    @property
    def closure(self) -> float:
        """Relative conservation error `accounted / injected - 1` (`0` when energy closes)."""
        return self.accounted_erg_s / self.injected_erg_s - 1.0


def leaky_box_energy_budget(
    e_erg: ArrayLike,
    n_e: ArrayLike,
    q_e: ArrayLike,
    b_e: ArrayLike,
    t_esc_s: ArrayLike,
    *,
    storage_power_erg_s: float = 0.0,
) -> LeakyBoxEnergyBudget:
    """Audit energy conservation of a leaky-box snapshot on an energy grid.

    Multiplying the kinetic equation by `E` and integrating over `[E_lo, E_hi]` (with
    `N(E_hi) = 0`) gives the exact instantaneous balance

        integral E Q dE = integral b N dE + integral E N / t_esc dE
                          + E_lo b(E_lo) N(E_lo) + dW/dt,

    i.e. injected = radiated + escaped + low-energy boundary flux + storage growth. The
    integrals are evaluated with the trapezoidal rule in `ln E`; `dW/dt` is not available
    from a single snapshot and is supplied by the caller (`finite_age_storage_power` for the
    finite-age solution, `0` for a steady state).

    Args:
        e_erg: Strictly increasing 1D energy grid in `erg` (`>= 3` points) whose top edge is
            at or above the maximum injected energy.
        n_e: Electron spectrum `N(E) >= 0` in `erg^-1` on the grid.
        q_e: Injection rate `Q(E) >= 0` in `s^-1 erg^-1` on the grid.
        b_e: Energy-loss rate `b(E) > 0` in `erg s^-1` on the grid.
        t_esc_s: Total escape time in `s` (scalar or array on the grid; `inf` for no escape).
        storage_power_erg_s: Growth rate `dW/dt >= 0` of the stored energy in `erg s^-1`.

    Returns:
        `LeakyBoxEnergyBudget` with every term and the relative closure error.
    """
    energy = _positive_array("e_erg", e_erg)
    if energy.ndim != 1 or energy.size < 3 or np.any(np.diff(energy) <= 0.0):
        raise ValueError("e_erg must be a strictly increasing 1D grid with at least 3 points.")
    spectrum = np.asarray(n_e, dtype=np.float64)
    injection = np.asarray(q_e, dtype=np.float64)
    loss = np.asarray(b_e, dtype=np.float64)
    for name, arr in (("n_e", spectrum), ("q_e", injection), ("b_e", loss)):
        if arr.shape != energy.shape:
            raise ValueError(f"{name} must have the same shape as e_erg.")
        if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
            raise ValueError(f"{name} must contain finite non-negative values.")
    if np.any(loss <= 0.0):
        raise ValueError("b_e must be strictly positive.")
    t_esc = np.broadcast_to(np.asarray(t_esc_s, dtype=np.float64), energy.shape)
    if np.any(np.isnan(t_esc)) or np.any(t_esc <= 0.0):
        raise ValueError("t_esc_s must be strictly positive (use numpy.inf for no escape).")
    storage = _finite_scalar("storage_power_erg_s", storage_power_erg_s)
    if storage < 0.0:
        raise ValueError("storage_power_erg_s must be non-negative.")

    weights = _log_trapezoid_weights(energy)
    injected = float(np.dot(weights, energy * energy * injection))
    if injected <= 0.0:
        raise ValueError("The injected power on the grid must be strictly positive.")
    radiated = float(np.dot(weights, energy * loss * spectrum))
    escaped = float(np.dot(weights, energy * energy * spectrum / t_esc))
    stored = float(np.dot(weights, energy * energy * spectrum))
    boundary = float(energy[0] * loss[0] * spectrum[0])
    upper_boundary = float(energy[-1] * loss[-1] * spectrum[-1])
    if upper_boundary > 1.0e-6 * injected:
        raise ValueError(
            "Upper grid edge carries non-negligible cooling flux "
            f"({upper_boundary / injected:.3e} of injected power); extend e_erg to E_max."
        )
    return LeakyBoxEnergyBudget(
        injected_erg_s=injected,
        radiated_erg_s=radiated,
        escaped_erg_s=escaped,
        boundary_erg_s=boundary,
        storage_erg_s=storage,
        stored_energy_erg=stored,
    )
