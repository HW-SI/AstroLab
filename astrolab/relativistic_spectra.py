"""Relativistic Doppler beaming, viewing-angle priors, and SED transformations.

Provides domain-general relativistic spectral-transformation primitives built on
`astrolab.jet_synchrotron.doppler_factor`:

- Isotropic (`cos(theta) ~ U`) vs uniform-angle (`theta ~ U`) jet-axis sampling,
- Analytic small-angle probabilities and Doppler boosting moments `<delta^k>`,
- Strict log-log spectral frequency shifting and amplitude scaling without silent
  extrapolation, and
- Two-sided (approaching + receding) relativistic jet SED rescaling explicitly
  distinguishing stationary continuous jets (`nu F_nu ~ delta^3`) from moving
  isotropic blobs (`nu F_nu ~ delta^4`).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import integrate

from astrolab.jet_synchrotron import beta_from_gamma, doppler_factor

__all__ = [
    "sample_inclination_angle",
    "small_angle_probability",
    "doppler_moment_analytic",
    "transform_log_sed",
    "boost_two_sided_jet_sed",
]


def _validate_angle_bounds(min_angle_rad: float, max_angle_rad: float) -> tuple[float, float]:
    lo = float(min_angle_rad)
    hi = float(max_angle_rad)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        raise ValueError("Angle bounds must be finite.")
    if lo < 0.0 or hi > 0.5 * math.pi + 1e-12 or lo >= hi:
        raise ValueError(f"Require 0 <= min_angle_rad < max_angle_rad <= pi/2; got [{lo}, {hi}].")
    return lo, min(hi, 0.5 * math.pi)


def _get_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def sample_inclination_angle(
    size: int,
    *,
    distribution: str = "isotropic",
    min_angle_rad: float = 0.0,
    max_angle_rad: float = 0.5 * math.pi,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Sample jet viewing angles `theta` between the jet axis and line of sight.

    Args:
        size: Number of angles to draw.
        distribution: `"isotropic"` for random 3D axis orientation
            (`p(theta) ~ sin(theta)`, i.e. `cos(theta) ~ U`) or `"uniform"` for
            a flat prior in angle (`theta ~ U`).
        min_angle_rad: Lower inclination bound in radians (`>= 0`).
        max_angle_rad: Upper inclination bound in radians (`<= pi/2`).
        rng: NumPy random generator, integer seed, or `None`.

    Returns:
        Array of viewing angles in radians with shape `(size,)`.
    """
    if not isinstance(size, (int, np.integer)) or int(size) < 0:
        raise ValueError(f"size must be a non-negative integer; got {size!r}.")
    n = int(size)
    lo, hi = _validate_angle_bounds(min_angle_rad, max_angle_rad)
    if distribution not in ("isotropic", "uniform"):
        raise ValueError(f"distribution must be 'isotropic' or 'uniform'; got {distribution!r}.")
    if n == 0:
        return np.empty(0, dtype=float)

    gen = _get_rng(rng)
    if distribution == "uniform":
        return gen.uniform(lo, hi, size=n)
    cos_hi = math.cos(hi)
    cos_lo = math.cos(lo)
    cos_theta = gen.uniform(cos_hi, cos_lo, size=n)
    return np.arccos(np.clip(cos_theta, -1.0, 1.0))


def small_angle_probability(
    threshold_angle_rad: float,
    *,
    distribution: str = "isotropic",
    min_angle_rad: float = 0.0,
    max_angle_rad: float = 0.5 * math.pi,
) -> float:
    """Compute the exact probability `P(theta <= threshold_angle_rad)`.

    Args:
        threshold_angle_rad: Cutoff angle in radians.
        distribution: `"isotropic"` or `"uniform"`.
        min_angle_rad: Support lower bound in radians.
        max_angle_rad: Support upper bound in radians.

    Returns:
        Exact cumulative probability in `[0, 1]`.
    """
    lo, hi = _validate_angle_bounds(min_angle_rad, max_angle_rad)
    if distribution not in ("isotropic", "uniform"):
        raise ValueError(f"distribution must be 'isotropic' or 'uniform'; got {distribution!r}.")
    th = float(threshold_angle_rad)
    if not np.isfinite(th):
        raise ValueError(f"threshold_angle_rad must be finite; got {threshold_angle_rad!r}.")
    if th <= lo:
        return 0.0
    if th >= hi:
        return 1.0
    if distribution == "uniform":
        return float((th - lo) / (hi - lo))
    return float((math.cos(lo) - math.cos(th)) / (math.cos(lo) - math.cos(hi)))


def doppler_moment_analytic(
    gamma_bulk: float,
    power: float,
    *,
    distribution: str = "isotropic",
    min_angle_rad: float = 0.0,
    max_angle_rad: float = 0.5 * math.pi,
    receding: bool = False,
) -> float:
    """Compute the exact expectation `<delta(theta)^power>` over viewing angle.

    Uses `astrolab.jet_synchrotron.doppler_factor` and adaptive quadrature.

    Args:
        gamma_bulk: Bulk Lorentz factor `Gamma >= 1`.
        power: Real exponent `k` applied to the Doppler factor `delta`.
        distribution: `"isotropic"` (`p(theta) ~ sin(theta)`) or `"uniform"`
            (`p(theta) = const`).
        min_angle_rad: Lower viewing-angle bound in radians.
        max_angle_rad: Upper viewing-angle bound in radians.
        receding: If `True`, evaluates the receding counter-jet Doppler factor.

    Returns:
        Expected value `<delta^power>`.
    """
    gam = float(gamma_bulk)
    if not np.isfinite(gam) or gam < 1.0:
        raise ValueError(f"gamma_bulk must be finite and >= 1; got {gamma_bulk!r}.")
    k = float(power)
    if not np.isfinite(k):
        raise ValueError(f"power must be finite; got {power!r}.")
    lo, hi = _validate_angle_bounds(min_angle_rad, max_angle_rad)
    if distribution not in ("isotropic", "uniform"):
        raise ValueError(f"distribution must be 'isotropic' or 'uniform'; got {distribution!r}.")

    beta = float(beta_from_gamma(gam))
    if distribution == "uniform":
        norm = hi - lo

        def _integrand(th: float) -> float:
            d_val = float(doppler_factor(beta, th, receding=receding))
            return (d_val**k) / norm

    else:
        norm = math.cos(lo) - math.cos(hi)

        def _integrand(th: float) -> float:
            d_val = float(doppler_factor(beta, th, receding=receding))
            return (d_val**k) * math.sin(th) / norm

    val, _ = integrate.quad(_integrand, lo, hi, epsabs=1e-13, epsrel=1e-11, limit=200)
    return float(val)


def transform_log_sed(
    frequency_hz: np.ndarray,
    sed_values: np.ndarray,
    target_frequency_hz: np.ndarray,
    *,
    frequency_ratio: np.ndarray | float,
    amplitude_ratio: np.ndarray | float,
    bounds: str = "raise",
) -> np.ndarray:
    """Shift and rescale a positive SED template in log-log space.

    Evaluates

    `S_out(nu) = amplitude_ratio * S_in(nu / frequency_ratio)`

    via linear interpolation in `(log10(nu), log10(S))`. Never silently
    extrapolates beyond the tabulated domain of `frequency_hz`.

    Args:
        frequency_hz: Strictly increasing positive template frequencies in `Hz`
            with shape `(M,)`.
        sed_values: Strictly positive template `nu F_nu` (or `nu L_nu`) values
            with shape `(M,)`.
        target_frequency_hz: Positive target frequencies in `Hz` with shape `(K,)`.
        frequency_ratio: Positive frequency shift factor(s) `R_nu`, scalar or
            shape `(N,)`.
        amplitude_ratio: Non-negative amplitude scale factor(s) `A`, scalar or
            shape `(N,)` broadcastable with `frequency_ratio`.
        bounds: Out-of-domain policy: `"raise"` (raises `ValueError`), `"zero"`
            (sets out-of-range evaluations to `0.0`), or `"nan"` (sets to `np.nan`).

    Returns:
        Transformed SED array of shape `(K,)` if `frequency_ratio` and
        `amplitude_ratio` are scalars, or shape `(N, K)` for 1D parameter arrays.
    """
    if bounds not in ("raise", "zero", "nan"):
        raise ValueError(f"bounds must be 'raise', 'zero', or 'nan'; got {bounds!r}.")
    freq = np.asarray(frequency_hz, dtype=float)
    sed = np.asarray(sed_values, dtype=float)
    tgt = np.asarray(target_frequency_hz, dtype=float)
    if freq.ndim != 1 or freq.size < 2 or not np.all(np.isfinite(freq)) or np.any(freq <= 0.0):
        raise ValueError("frequency_hz must be a 1D array of >=2 positive finite values.")
    if np.any(np.diff(freq) <= 0.0):
        raise ValueError("frequency_hz must be strictly increasing.")
    if sed.shape != freq.shape or not np.all(np.isfinite(sed)) or np.any(sed <= 0.0):
        raise ValueError("sed_values must match frequency_hz and be strictly positive and finite.")
    if tgt.ndim != 1 or tgt.size < 1 or not np.all(np.isfinite(tgt)) or np.any(tgt <= 0.0):
        raise ValueError("target_frequency_hz must be a 1D array of positive finite values.")

    fr_arr = np.asarray(frequency_ratio, dtype=float)
    am_arr = np.asarray(amplitude_ratio, dtype=float)
    if not np.all(np.isfinite(fr_arr)) or np.any(fr_arr <= 0.0):
        raise ValueError("frequency_ratio must be strictly positive and finite.")
    if not np.all(np.isfinite(am_arr)) or np.any(am_arr < 0.0):
        raise ValueError("amplitude_ratio must be non-negative and finite.")
    scalar_out = fr_arr.ndim == 0 and am_arr.ndim == 0
    fr_1d, am_1d = np.broadcast_arrays(np.atleast_1d(fr_arr), np.atleast_1d(am_arr))
    if fr_1d.ndim != 1:
        raise ValueError("frequency_ratio and amplitude_ratio must be scalar or 1D arrays.")

    log_f = np.log10(freq)
    log_s = np.log10(sed)
    log_q = np.log10(tgt)[None, :] - np.log10(fr_1d)[:, None]

    in_bounds = (log_q >= log_f[0] - 1e-12) & (log_q <= log_f[-1] + 1e-12)
    if bounds == "raise" and not np.all(in_bounds):
        raise ValueError(
            "Shifted query frequencies fall outside the template domain "
            f"[{freq[0]:.3e}, {freq[-1]:.3e}] Hz."
        )

    log_q_clamped = np.clip(log_q, log_f[0], log_f[-1])
    log_interp = np.interp(log_q_clamped, log_f, log_s)
    out = am_1d[:, None] * np.power(10.0, log_interp)
    if bounds == "zero":
        out = np.where(in_bounds, out, 0.0)
    elif bounds == "nan":
        out = np.where(in_bounds, out, np.nan)

    return out[0] if scalar_out else out


def _invert_two_sided_template(
    frequency_hz: np.ndarray,
    total_sed: np.ndarray,
    *,
    counter_ratio: float,
    boost_exponent: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert `S_tot(nu) = A(nu) + q^k A(nu / q)` (`0 < q < 1`) from high to low frequency.

    Because `q < 1` implies `nu / q > nu`, stepping downward in log-frequency
    solves the linear functional equation on a subdivision grid aligned with
    the input nodes. Above `frequency_hz[-1]`, `A` is assumed to vanish
    (finite-domain support convention), so a non-vanishing template at the
    highest frequency node carries an `O(w/(1+w))` finite-support boundary
    effect at `nu_max` as `q -> 1`. Values are floored at `1e-300` only to
    guard against unphysical non-positive input combinations.
    """
    log_f = np.log10(frequency_hz)
    n_intervals = max(1, frequency_hz.size - 1)
    subdiv = max(4, math.ceil(2048 / n_intervals))
    n_fine = subdiv * n_intervals + 1
    log_grid = np.linspace(log_f[0], log_f[-1], n_fine)
    s_grid = np.power(10.0, np.interp(log_grid, log_f, np.log10(total_sed)))

    if counter_ratio <= 0.0:
        return np.power(10.0, log_grid), s_grid
    if counter_ratio >= 1.0 - 1e-12:
        return np.power(10.0, log_grid), 0.5 * s_grid

    dlog = float(log_grid[1] - log_grid[0])
    shift_log = -math.log10(counter_ratio)  # > 0 since q < 1
    shift_steps = shift_log / dlog
    k_step = int(math.floor(shift_steps))
    frac = shift_steps - k_step
    weight = counter_ratio**boost_exponent

    a_grid = np.empty_like(s_grid)
    if shift_steps >= 1.0:
        k_step = int(math.floor(shift_steps))
        frac = shift_steps - k_step
        for i in range(n_fine - 1, -1, -1):
            j = i + k_step
            if j >= n_fine - 1:
                a_shifted = a_grid[n_fine - 1] if j == n_fine - 1 and frac == 0.0 else 0.0
            else:
                v0 = a_grid[j]
                v1 = a_grid[j + 1]
                if v0 > 0.0 and v1 > 0.0:
                    a_shifted = math.exp((1.0 - frac) * math.log(v0) + frac * math.log(v1))
                else:
                    a_shifted = (1.0 - frac) * v0 + frac * v1
            a_grid[i] = max(s_grid[i] - weight * a_shifted, 1e-300)
    else:
        # Sub-grid frequency shift (q -> 1 near theta = 90 deg):
        # Solve S_i = A_i + w * ((1 - s) * A_i + s * A_{i+1}) implicitly for A_i,
        # which stays strictly well-conditioned (denom >= 1) and matches S / 2 at q = 1.
        s = shift_steps
        denom = 1.0 + weight * (1.0 - s)
        a_grid[n_fine - 1] = s_grid[n_fine - 1] / (1.0 + weight)
        for i in range(n_fine - 2, -1, -1):
            a_grid[i] = max((s_grid[i] - weight * s * a_grid[i + 1]) / denom, 1e-300)

    return np.power(10.0, log_grid), a_grid


def boost_two_sided_jet_sed(
    frequency_hz: np.ndarray,
    ref_sed_erg_cm2_s: np.ndarray,
    target_frequency_hz: np.ndarray,
    *,
    gamma_bulk: float,
    viewing_angle_rad: np.ndarray | float,
    ref_viewing_angle_rad: float,
    distance_kpc: np.ndarray | float,
    ref_distance_kpc: float,
    geometry: str = "continuous",
    luminosity_scale: np.ndarray | float = 1.0,
    frequency_scale: np.ndarray | float = 1.0,
    include_counterjet: bool = True,
    template_frame: str = "two_sided",
    bounds: str = "zero",
) -> np.ndarray:
    """Rescale an observed reference jet SED to new distances, angles, and scales.

    Transforms a reference-source `nu F_nu` SED measured at `(d_ref, theta_ref)`
    to arbitrary target sources with bulk Lorentz factor `gamma_bulk`. For a
    single jet component with Doppler factor `delta`,

    `S(nu) = (d_ref / d)^2 * L_scale * D^k * S_ref(nu / (F_scale * D))`, `D = delta / delta_ref`,

    with `k = 3` for a stationary continuous jet (`geometry="continuous"`) and
    `k = 4` for a moving isotropic blob (`geometry="moving_blob"`).

    When `include_counterjet=True`, both approaching (`delta_+`) and receding
    (`delta_-`) jets are summed. If `template_frame="two_sided"`, the intrinsic
    approaching component `A(nu)` is first recovered from `S_ref(nu) = A(nu) +
    q^k A(nu/q)` (`q = delta_{-,ref} / delta_{+,ref} < 1`) via exact downward
    recursion before shifting each jet independently—preserving exact relativistic
    covariance even for strongly curved spectra at arbitrary target angles and
    frequency scales. If `template_frame="single_jet"`, `ref_sed_erg_cm2_s` is
    treated directly as the approaching-jet spectrum at `(d_ref, theta_ref)`.

    Args:
        frequency_hz: Strictly increasing template frequencies in `Hz` `(M,)`.
        ref_sed_erg_cm2_s: Strictly positive reference SED `nu F_nu` `(M,)`.
        target_frequency_hz: Output frequency grid in `Hz` `(K,)`.
        gamma_bulk: Bulk Lorentz factor `Gamma >= 1`.
        viewing_angle_rad: Target viewing angle(s) `theta in [0, pi/2]` in rad.
        ref_viewing_angle_rad: Reference viewing angle `theta_ref` in rad.
        distance_kpc: Target distance(s) in `kpc` (positive).
        ref_distance_kpc: Reference distance in `kpc` (positive).
        geometry: `"continuous"` (`delta^3`) or `"moving_blob"` (`delta^4`).
        luminosity_scale: Dimensionless intrinsic luminosity multiplier(s)
            (e.g. `(M / M_ref)^a`), scalar or 1D.
        frequency_scale: Dimensionless intrinsic frequency multiplier(s)
            (e.g. `(M / M_ref)^b`), scalar or 1D.
        include_counterjet: If `True`, sums approaching and receding jets. When
            `False`, scales `ref_sed_erg_cm2_s` directly as a one-sided template
            by `(delta_+ / delta_{+,ref})^k` (`template_frame` is ignored).
        template_frame: Applies when `include_counterjet=True`: `"two_sided"`
            (default; recovers single-jet component via downward recursion) or
            `"single_jet"` (reference SED is already a single approaching jet).
        bounds: Out-of-domain handling passed to `transform_log_sed`.

    Returns:
        Observed `nu F_nu` SED with shape `(K,)` for scalar target inputs or
        `(N, K)` for 1D target arrays.
    """
    gam = float(gamma_bulk)
    if not np.isfinite(gam) or gam < 1.0:
        raise ValueError(f"gamma_bulk must be finite and >= 1; got {gamma_bulk!r}.")
    d_ref = float(ref_distance_kpc)
    if not np.isfinite(d_ref) or d_ref <= 0.0:
        raise ValueError(f"ref_distance_kpc must be positive and finite; got {ref_distance_kpc!r}.")
    th_ref = float(ref_viewing_angle_rad)
    if not np.isfinite(th_ref) or th_ref < 0.0 or th_ref > 0.5 * math.pi + 1e-12:
        raise ValueError(f"ref_viewing_angle_rad must be in [0, pi/2]; got {th_ref!r}.")
    if geometry == "continuous":
        k_exp = 3.0
    elif geometry == "moving_blob":
        k_exp = 4.0
    else:
        raise ValueError(f"geometry must be 'continuous' or 'moving_blob'; got {geometry!r}.")
    if template_frame not in ("two_sided", "single_jet"):
        raise ValueError(
            f"template_frame must be 'two_sided' or 'single_jet'; got {template_frame!r}."
        )

    th = np.asarray(viewing_angle_rad, dtype=float)
    dist = np.asarray(distance_kpc, dtype=float)
    l_sc = np.asarray(luminosity_scale, dtype=float)
    f_sc = np.asarray(frequency_scale, dtype=float)
    if not np.all(np.isfinite(th)) or np.any(th < 0.0) or np.any(th > 0.5 * math.pi + 1e-12):
        raise ValueError("viewing_angle_rad must be finite and within [0, pi/2].")
    if not np.all(np.isfinite(dist)) or np.any(dist <= 0.0):
        raise ValueError("distance_kpc must be strictly positive and finite.")
    if not np.all(np.isfinite(l_sc)) or np.any(l_sc < 0.0):
        raise ValueError("luminosity_scale must be non-negative and finite.")
    if not np.all(np.isfinite(f_sc)) or np.any(f_sc <= 0.0):
        raise ValueError("frequency_scale must be strictly positive and finite.")

    scalar_out = th.ndim == 0 and dist.ndim == 0 and l_sc.ndim == 0 and f_sc.ndim == 0
    th_1d, dist_1d, l_1d, f_1d = np.broadcast_arrays(
        np.atleast_1d(th), np.atleast_1d(dist), np.atleast_1d(l_sc), np.atleast_1d(f_sc)
    )
    if th_1d.ndim != 1:
        raise ValueError("Target inputs must be scalars or 1D arrays.")

    beta = float(beta_from_gamma(gam))
    d_plus_ref = float(doppler_factor(beta, th_ref, receding=False))
    d_minus_ref = float(doppler_factor(beta, th_ref, receding=True))
    d_plus = np.asarray(doppler_factor(beta, th_1d, receding=False), dtype=float)

    inv_d2 = (d_ref / dist_1d) ** 2
    if not include_counterjet:
        ratio_plus = d_plus / d_plus_ref
        out = transform_log_sed(
            frequency_hz,
            ref_sed_erg_cm2_s,
            target_frequency_hz,
            frequency_ratio=f_1d * ratio_plus,
            amplitude_ratio=inv_d2 * l_1d * (ratio_plus**k_exp),
            bounds=bounds,
        )
        return out[0] if scalar_out else out

    d_minus = np.asarray(doppler_factor(beta, th_1d, receding=True), dtype=float)
    r_ref_counter = d_minus_ref / d_plus_ref

    if template_frame == "two_sided":
        freq_arr = np.asarray(frequency_hz, dtype=float)
        sed_arr = np.asarray(ref_sed_erg_cm2_s, dtype=float)
        if freq_arr.ndim != 1 or freq_arr.size < 2 or np.any(np.diff(freq_arr) <= 0.0):
            raise ValueError("frequency_hz must be strictly increasing 1D array.")
        if (
            sed_arr.shape != freq_arr.shape
            or np.any(sed_arr <= 0.0)
            or not np.all(np.isfinite(sed_arr))
        ):
            raise ValueError("ref_sed_erg_cm2_s must match frequency_hz and be strictly positive.")
        single_freq, single_jet_ref = _invert_two_sided_template(
            freq_arr,
            sed_arr,
            counter_ratio=r_ref_counter,
            boost_exponent=k_exp,
        )
    else:
        single_freq = np.asarray(frequency_hz, dtype=float)
        single_jet_ref = np.asarray(ref_sed_erg_cm2_s, dtype=float)

    ratio_p = d_plus / d_plus_ref
    ratio_m = d_minus / d_plus_ref
    s_app = transform_log_sed(
        single_freq,
        single_jet_ref,
        target_frequency_hz,
        frequency_ratio=f_1d * ratio_p,
        amplitude_ratio=inv_d2 * l_1d * (ratio_p**k_exp),
        bounds=bounds,
    )
    s_rec = transform_log_sed(
        single_freq,
        single_jet_ref,
        target_frequency_hz,
        frequency_ratio=f_1d * ratio_m,
        amplitude_ratio=inv_d2 * l_1d * (ratio_m**k_exp),
        bounds=bounds,
    )
    out = s_app + s_rec
    return out[0] if scalar_out else out
