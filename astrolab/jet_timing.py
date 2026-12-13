"""Relativistic compact-jet timing, synchrotron-break scaling, and irregular ZDCF.

Implements general-purpose physics and time-series primitives for self-absorbed
conical jets and unevenly sampled multi-band flare timing:

- Relativistic Doppler factors and two-sided continuous/discrete jet flux ratios
  using cancellation-resistant trigonometry near small viewing angles.
- Generalized Blandford-Konigl (1979) self-absorbed photosphere scaling and
  signed observer propagation + photon path-saving lags, plus cancellation-free
  exact speed inversion.
- First-principles Rybicki & Lightman (1979) / Chaty et al. (2011) /
  Russell et al. (2020) one-zone isotropic synchrotron self-absorption
  equipartition jet-base scale calibration with explicit transverse-to-axial
  mapping (``radius_to_axial_factor``), log-gamma overflow safety, kinetic and
  total electron-energy conventions, and break-electron validity diagnostics.
- Causality brightness temperature, inverse-Compton minimum radius, and
  Fender (2006) synchrotron flare minimum-energy / equipartition estimates.
- Alexander (2013) uninterpolated z-transformed discrete correlation function
  (ZDCF) with outward-from-median binning, intact central tie-block handling,
  per-bin duplicate-index exclusion, constant-segment guards, finite-sample
  Fisher-z moments (Eqs. 5-8), and exact Eq. (13) peak likelihood integrating
  over latent population Fisher-z ``u``, plus standard two-way ICCF centroid.

Unit conventions
----------------
Unless noted explicitly in the parameter name, internal calculations use CGS
units: lengths in ``cm``, frequencies in ``Hz``, times in ``s``, angles in
``rad``, magnetic fields in ``G``, energies in ``erg``, temperatures in ``K``,
and flux densities/distances in ``mJy`` and ``kpc`` at astrophysical boundaries.

References
----------
- Blandford & Konigl (1979), ApJ 232, 34
- Rybicki & Lightman (1979), Radiative Processes in Astrophysics
- Peterson et al. (1998), PASP 110, 660
- Fender (2006), Compact Stellar X-ray Sources, Ch. 9 (astro-ph/0303339)
- Chaty, Dubus & Raichoor (2011), A&A 529, A3
- Alexander (2013), arXiv:1302.1508
- Tetarenko et al. (2019), MNRAS 482, 2950
- Russell et al. (2020), MNRAS 498, 5772; Russell et al. (2024), Nature 627, 763
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy import constants as const
from astropy import units as u
from scipy.special import gammaln

__all__ = [
    "C_CGS",
    "E_CHARGE_ESU",
    "M_E_CGS",
    "K_B_CGS",
    "KPC_TO_CM",
    "MJY_TO_CGS",
    "JetBaseEquipartition",
    "FlareEnergetics",
    "ZDCFResult",
    "PeakLagResult",
    "ICCFResult",
    "lorentz_factor",
    "beta_from_gamma",
    "doppler_factor",
    "two_sided_flux_ratio",
    "photosphere_distance",
    "propagation_lag",
    "jet_frequency_lag",
    "invert_jet_speed_from_lag",
    "equipartition_jet_base",
    "flare_brightness_and_equipartition",
    "zdcf_fisher_moments",
    "zdcf",
    "zdcf_peak_likelihood",
    "iccf_centroid",
]

C_CGS: float = float(const.c.to_value(u.cm / u.s))
E_CHARGE_ESU: float = float(const.e.esu.value)
M_E_CGS: float = float(const.m_e.to_value(u.g))
K_B_CGS: float = float(const.k_B.to_value(u.erg / u.K))
KPC_TO_CM: float = float((1.0 * u.kpc).to_value(u.cm))
MJY_TO_CGS: float = 1.0e-26  # 1 mJy = 1e-26 erg s^-1 cm^-2 Hz^-1


@dataclass(frozen=True)
class JetBaseEquipartition:
    """Result of one-zone synchrotron self-absorption equipartition scaling.

    Attributes
    ----------
    z_norm_cm_hz:
        Axial propagation scale ``kappa_geom * R_transverse * nu_b`` (cm Hz).
    r_transverse_cm:
        Transverse emitting-zone radius ``R'`` at ``nu_break_hz`` (cm), or None.
    r_base_cm:
        Axial base distance ``z_base = kappa_geom * R'`` at ``nu_break_hz`` (cm), or None.
    b_eq_g:
        Comoving equipartition magnetic field ``B'`` at ``nu_break_hz`` (G), or None.
    a_p:
        Flux-luminosity exponent ``(p + 6) / (2 p + 13)``.
    y_integral:
        Dimensionless electron-energy cutoff integral ``Y(gamma_min, gamma_max, p)``.
    gamma_char_break:
        Characteristic electron Lorentz factor radiating at ``nu_b'``
        (``sqrt(nu_b' / (1.5 * nu_L'))``), or None when ``nu_break_hz`` is omitted.
    asymptotic_domain_valid:
        Whether ``gamma_min <= gamma_char_break <= gamma_max`` holds for all entries,
        or None when ``nu_break_hz`` is omitted.
    """

    z_norm_cm_hz: np.ndarray
    r_transverse_cm: np.ndarray | None
    r_base_cm: np.ndarray | None
    b_eq_g: np.ndarray | None
    a_p: np.ndarray
    y_integral: np.ndarray
    gamma_char_break: np.ndarray | None
    asymptotic_domain_valid: np.ndarray | None


@dataclass(frozen=True)
class FlareEnergetics:
    """Brightness temperature and Fender (2006) minimum-energy flare estimates."""

    brightness_temp_k: np.ndarray
    r_min_ic_cm: np.ndarray
    e_min_erg: np.ndarray
    p_min_erg_s: np.ndarray
    b_eq_g: np.ndarray


@dataclass(frozen=True)
class ZDCFResult:
    """Output of Alexander (2013) uninterpolated ZDCF."""

    lags: np.ndarray
    lag_err_minus: np.ndarray
    lag_err_plus: np.ndarray
    r: np.ndarray
    r_err_minus: np.ndarray
    r_err_plus: np.ndarray
    n_pairs: np.ndarray
    n_rejected: np.ndarray
    bin_edges: np.ndarray  # shape (n_bins, 2) -> [min_lag, max_lag]


@dataclass(frozen=True)
class PeakLagResult:
    """Output of Alexander (2013) Eq. (13) ZDCF peak-likelihood analysis."""

    peak_lag: float
    err_minus: float
    err_plus: float
    ml_index: int
    lags: np.ndarray
    likelihood: np.ndarray
    enclosed_probability: float
    edge_truncated: bool
    multimodal: bool


@dataclass(frozen=True)
class ICCFResult:
    """Output of two-way linear-interpolation CCF (Peterson et al. 1998)."""

    lags: np.ndarray
    r: np.ndarray
    peak_lag: float
    peak_r: float
    centroid_lag: float
    has_positive_peak: bool


def _as_finite_float_array(value: object, name: str) -> tuple[np.ndarray, bool]:
    arr = np.asarray(value, dtype=float)
    is_scalar = arr.ndim == 0
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr, is_scalar


def _validate_beta(beta: np.ndarray, *, allow_zero: bool = True) -> None:
    if allow_zero:
        if np.any((beta < 0.0) | (beta >= 1.0)):
            raise ValueError("beta must satisfy 0 <= beta < 1.")
    else:
        if np.any((beta <= 0.0) | (beta >= 1.0)):
            raise ValueError("beta must satisfy 0 < beta < 1.")


def _validate_inclination(inclination_rad: np.ndarray) -> None:
    if np.any((inclination_rad < 0.0) | (inclination_rad > np.pi)):
        raise ValueError("inclination_rad must lie in [0, pi].")


def _one_minus_beta_mu(
    beta: np.ndarray,
    inclination_rad: np.ndarray,
    *,
    receding: bool = False,
) -> np.ndarray:
    """Evaluate 1 - beta*cos(theta) (approaching) or 1 + beta*cos(theta) stably."""
    half = 0.5 * inclination_rad
    if receding:
        return (1.0 - beta) + 2.0 * beta * np.cos(half) ** 2
    return (1.0 - beta) + 2.0 * beta * np.sin(half) ** 2


def _pearson_safe(a: np.ndarray, b: np.ndarray) -> float:
    """Numerically guarded Pearson r that rejects constant/near-constant inputs."""
    n = len(a)
    if n < 3:
        return np.nan
    ptp_a = float(np.ptp(a))
    ptp_b = float(np.ptp(b))
    scale_a = max(1.0, float(np.max(np.abs(a))))
    scale_b = max(1.0, float(np.max(np.abs(b))))
    if ptp_a <= 1.0e-13 * scale_a or ptp_b <= 1.0e-13 * scale_b:
        return np.nan
    da = a - np.mean(a)
    db = b - np.mean(b)
    sa2 = float(np.dot(da, da))
    sb2 = float(np.dot(db, db))
    if sa2 <= 0.0 or sb2 <= 0.0:
        return np.nan
    return float(np.clip(np.dot(da, db) / np.sqrt(sa2 * sb2), -1.0, 1.0))


def lorentz_factor(beta: float | np.ndarray) -> float | np.ndarray:
    """Compute bulk Lorentz factor Gamma = (1 - beta^2)^(-1/2) without cancellation."""
    b, is_scalar = _as_finite_float_array(beta, "beta")
    _validate_beta(b, allow_zero=True)
    gamma = 1.0 / np.sqrt((1.0 - b) * (1.0 + b))
    return float(gamma) if is_scalar else gamma


def beta_from_gamma(gamma: float | np.ndarray) -> float | np.ndarray:
    """Compute dimensionless speed beta = sqrt((1 - 1/Gamma)(1 + 1/Gamma)).

    Overflow-safe for arbitrarily large finite ``gamma``. Note that in IEEE-754
    float64, ``1 - beta = 1 / (2 Gamma^2)`` underflows below machine epsilon
    for ``Gamma > ~1e8``, where float64 rounds ``beta`` to ``1.0``.
    """
    g, is_scalar = _as_finite_float_array(gamma, "gamma")
    if np.any(g < 1.0):
        raise ValueError("gamma must satisfy gamma >= 1.")
    inv_g = 1.0 / g
    beta = np.sqrt((1.0 - inv_g) * (1.0 + inv_g))
    return float(beta) if is_scalar else beta


def doppler_factor(
    beta: float | np.ndarray,
    inclination_rad: float | np.ndarray,
    *,
    receding: bool = False,
) -> float | np.ndarray:
    """Relativistic Doppler factor delta = [Gamma (1 -/+ beta cos(theta))]^(-1)."""
    b, b_sc = _as_finite_float_array(beta, "beta")
    th, th_sc = _as_finite_float_array(inclination_rad, "inclination_rad")
    _validate_beta(b, allow_zero=True)
    _validate_inclination(th)
    gamma = 1.0 / np.sqrt((1.0 - b) * (1.0 + b))
    geom = _one_minus_beta_mu(b, th, receding=receding)
    delta = 1.0 / (gamma * geom)
    return float(delta) if (b_sc and th_sc) else delta


def two_sided_flux_ratio(
    beta: float | np.ndarray,
    inclination_rad: float | np.ndarray,
    alpha: float | np.ndarray = 0.0,
    *,
    discrete: bool = False,
) -> float | np.ndarray:
    """Approaching-to-receding flux density ratio for S_nu ~ nu^alpha.

    Uses exponent ``2 - alpha`` for a steady continuous jet (default) and
    ``3 - alpha`` for discrete optically thin ejecta knots.
    """
    b, b_sc = _as_finite_float_array(beta, "beta")
    th, th_sc = _as_finite_float_array(inclination_rad, "inclination_rad")
    al, al_sc = _as_finite_float_array(alpha, "alpha")
    _validate_beta(b, allow_zero=True)
    _validate_inclination(th)
    num = _one_minus_beta_mu(b, th, receding=True)
    den = _one_minus_beta_mu(b, th, receding=False)
    k = 3.0 if discrete else 2.0
    ratio = (num / den) ** (k - al)
    return float(ratio) if (b_sc and th_sc and al_sc) else ratio


def photosphere_distance(
    nu_hz: float | np.ndarray,
    z_norm_cm_hz: float | np.ndarray,
    *,
    q: float = 1.0,
    nu_ref_hz: float = 1.0,
) -> float | np.ndarray:
    """Generalized Blandford-Konigl self-absorbed photosphere axial distance.

    For ``q = 1`` and ``nu_ref_hz = 1`` (default), returns ``z(nu) = Z / nu``
    where ``Z = z_norm_cm_hz`` has units of ``cm Hz``. For general ``q > 0``,
    ``z_norm_cm_hz`` is interpreted as ``z(nu_ref_hz) * nu_ref_hz`` so that
    ``z(nu) = (z_norm_cm_hz / nu_ref_hz) * (nu / nu_ref_hz)**(-q)``.
    """
    nu = np.asarray(nu_hz, dtype=float)
    nu_sc = nu.ndim == 0
    if np.any(np.isnan(nu)) or np.any(nu <= 0.0):
        raise ValueError("nu_hz must be strictly positive (may be +inf for z=0 anchor).")
    z_norm, z_sc = _as_finite_float_array(z_norm_cm_hz, "z_norm_cm_hz")
    if np.any(z_norm <= 0.0):
        raise ValueError("z_norm_cm_hz must be strictly positive.")
    if not np.isfinite(q) or q <= 0.0:
        raise ValueError("q must be finite and strictly positive.")
    if not np.isfinite(nu_ref_hz) or nu_ref_hz <= 0.0:
        raise ValueError("nu_ref_hz must be finite and strictly positive.")

    z_ref = z_norm / nu_ref_hz
    with np.errstate(divide="ignore"):
        z = np.where(np.isposinf(nu), 0.0, z_ref * (nu / nu_ref_hz) ** (-q))
    return float(z) if (nu_sc and z_sc) else z


def propagation_lag(
    z1_cm: float | np.ndarray,
    z2_cm: float | np.ndarray,
    beta: float | np.ndarray,
    inclination_rad: float | np.ndarray,
    *,
    receding: bool = False,
    launch_offset_s: float | np.ndarray = 0.0,
) -> float | np.ndarray:
    """Signed observer lag (s) for a disturbance propagating from z1 to z2.

    Positive lag means emission at ``z2`` arrives after ``z1``:
    ``tau_12 = ((z2 - z1) / (beta * c)) * (1 -/+ beta * cos(theta)) + launch_offset_s``.
    """
    z1, s1 = _as_finite_float_array(z1_cm, "z1_cm")
    z2, s2 = _as_finite_float_array(z2_cm, "z2_cm")
    b, sb = _as_finite_float_array(beta, "beta")
    th, sth = _as_finite_float_array(inclination_rad, "inclination_rad")
    t0, st0 = _as_finite_float_array(launch_offset_s, "launch_offset_s")
    if np.any(z1 < 0.0) or np.any(z2 < 0.0):
        raise ValueError("z1_cm and z2_cm must be non-negative.")
    _validate_beta(b, allow_zero=False)
    _validate_inclination(th)

    geom = _one_minus_beta_mu(b, th, receding=receding)
    tau = ((z2 - z1) / (b * C_CGS)) * geom + t0
    return float(tau) if (s1 and s2 and sb and sth and st0) else tau


def jet_frequency_lag(
    nu1_hz: float | np.ndarray | None,
    nu2_hz: float | np.ndarray,
    z_norm_cm_hz: float | np.ndarray,
    beta: float | np.ndarray,
    inclination_rad: float | np.ndarray,
    *,
    q: float = 1.0,
    nu_ref_hz: float = 1.0,
    receding: bool = False,
    launch_offset_s: float | np.ndarray = 0.0,
    anchor_first_at_zero: bool = False,
) -> float | np.ndarray:
    """Observer lag (s) between higher frequency ``nu1_hz`` and lower ``nu2_hz``.

    When ``anchor_first_at_zero=True``, ``z1`` is set to ``0`` (e.g. X-ray
    launch anchor); ``nu1_hz`` may be ``None``, or if provided must still be
    valid and strictly positive.
    """
    if anchor_first_at_zero:
        if nu1_hz is not None:
            nu1_check = np.asarray(nu1_hz, dtype=float)
            if np.any(np.isnan(nu1_check)) or np.any(nu1_check <= 0.0):
                raise ValueError("nu1_hz must be strictly positive (or None when anchored at z=0).")
        z1: float | np.ndarray = 0.0
    else:
        if nu1_hz is None:
            raise ValueError("nu1_hz is required when anchor_first_at_zero=False.")
        z1 = photosphere_distance(nu1_hz, z_norm_cm_hz, q=q, nu_ref_hz=nu_ref_hz)
    z2 = photosphere_distance(nu2_hz, z_norm_cm_hz, q=q, nu_ref_hz=nu_ref_hz)
    return propagation_lag(
        z1,
        z2,
        beta,
        inclination_rad,
        receding=receding,
        launch_offset_s=launch_offset_s,
    )


def invert_jet_speed_from_lag(
    delta_z_cm: float | np.ndarray,
    lag_s: float | np.ndarray,
    inclination_rad: float | np.ndarray,
    *,
    receding: bool = False,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Invert exact bulk speed ``(beta, gamma)`` from axial separation and lag.

    Evaluates ``eps = 1/beta - 1 = c*tau/delta_z - 2*sin^2(theta/2)`` for the
    approaching branch (and ``- 2*cos^2(theta/2)`` for the receding branch) to
    avoid catastrophic cancellation near ``beta -> 1, theta -> 0``. Raises
    ``ValueError`` when any entry violates causality (``eps <= 0``) or has
    non-positive ``delta_z_cm``.
    """
    dz, sdz = _as_finite_float_array(delta_z_cm, "delta_z_cm")
    tau, stau = _as_finite_float_array(lag_s, "lag_s")
    th, sth = _as_finite_float_array(inclination_rad, "inclination_rad")
    if np.any(dz <= 0.0):
        raise ValueError("delta_z_cm must be strictly positive for speed inversion.")
    _validate_inclination(th)

    half = 0.5 * th
    trig_term = 2.0 * np.cos(half) ** 2 if receding else 2.0 * np.sin(half) ** 2
    eps = (C_CGS * tau / dz) - trig_term
    if np.any(eps <= 0.0):
        raise ValueError(
            "Infeasible/acausal lag: c*tau/delta_z - 2*sin^2(theta/2) (or cos^2) must exceed 0."
        )
    inv_beta = 1.0 + eps
    beta = 1.0 / inv_beta
    gamma = inv_beta / np.sqrt(eps * (2.0 + eps))
    if sdz and stau and sth:
        return float(beta), float(gamma)
    return beta, gamma


def _power_law_moment_integral(
    exponent: np.ndarray, gamma_min: float, gamma_max: float
) -> np.ndarray:
    """Evaluate int_{gmin}^{gmax} gamma^(exponent - 1) dgamma smoothly across exponent=0."""
    log_ratio = np.log(gamma_max / gamma_min)
    x = exponent * log_ratio
    small = np.abs(x) < 1.0e-7
    safe_exp = np.where(small, 1.0, exponent)
    series = log_ratio * (1.0 + x * (0.5 + x * (1.0 / 6.0 + x / 24.0)))
    exact = np.expm1(x) / safe_exp
    return (gamma_min**exponent) * np.where(small, series, exact)


def _kinetic_energy_integral(p_arr: np.ndarray, gamma_min: float, gamma_max: float) -> np.ndarray:
    """Evaluate int_{gmin}^{gmax} (gamma - 1) gamma^(-p) dgamma without cancellation."""
    if gamma_min == 1.0 and (gamma_max - gamma_min) < 1.0e-3:
        # 8-pt Gauss-Legendre on u = gamma - 1 in [0, delta] avoids Y_tot - Y_num cancellation
        nodes, weights = np.polynomial.legendre.leggauss(8)
        delta = gamma_max - 1.0
        u_q = 0.5 * delta * (nodes + 1.0)
        w_q = 0.5 * delta * weights
        g_q = 1.0 + u_q
        integrand = u_q * np.power(g_q, -p_arr[..., None])
        return np.sum(integrand * w_q, axis=-1)
    y_tot = _power_law_moment_integral(2.0 - p_arr, gamma_min, gamma_max)
    y_num = _power_law_moment_integral(1.0 - p_arr, gamma_min, gamma_max)
    return y_tot - y_num


def equipartition_jet_base(
    flux_mjy: float | np.ndarray,
    dist_kpc: float | np.ndarray,
    p: float | np.ndarray,
    *,
    nu_break_hz: float | np.ndarray | None = None,
    gamma_min: float = 1.0,
    gamma_max: float = 1.0e6,
    xi_eq: float = 1.0,
    kinetic_energy: bool = False,
    area_factor: float = float(np.pi),
    path_factor: float = 1.0,
    tau_factor: float = 1.0,
    radius_to_axial_factor: float = 1.0,
    doppler: float | np.ndarray = 1.0,
    doppler_flux_exp: float = 3.0,
    check_asymptotic_domain: bool = False,
) -> JetBaseEquipartition:
    """First-principles one-zone isotropic synchrotron-break equipartition scale.

    Solves the Rybicki & Lightman (1979) isotropic pitch-angle-averaged
    synchrotron self-absorption break conditions in the infinite power-law
    asymptotic regime (valid when the break-radiating electron Lorentz factor
    ``gamma_char_break`` lies strictly inside ``[gamma_min, gamma_max]``):

    1. Equipartition: ``U_e = K m_e c^2 Y = xi_eq * B'^2 / (8 pi)``
    2. Unit optical depth at the break: ``alpha_nu'(nu_b') * (path_factor * R') = 1``
    3. Break flux density: ``S_nu' D^2 = area_factor * R'^2 * (j_nu' / alpha_nu') * tau_factor``

    The transverse emitting-zone radius ``R'`` is mapped to an axial jet-base
    distance via ``z_base = radius_to_axial_factor * R'`` (default ``1.0``; for
    a conical jet of half-opening angle ``phi``, ``radius_to_axial_factor = 1/tan(phi)``).
    When ``doppler > 0`` is supplied, ``S' = S / delta^doppler_flux_exp`` (``3.0``
    for an isotropic discrete zone, ``2.0`` for a steady continuous jet) and
    ``nu_b' = nu_b / delta``, yielding ``Z_axial = radius_to_axial_factor * delta * R' * nu_b'``.
    Log-gamma functions are used throughout so large ``p`` never overflows.
    """
    s_mjy, _ = _as_finite_float_array(flux_mjy, "flux_mjy")
    d_kpc, _ = _as_finite_float_array(dist_kpc, "dist_kpc")
    p_arr, _ = _as_finite_float_array(p, "p")
    delta, _ = _as_finite_float_array(doppler, "doppler")
    if np.any(s_mjy <= 0.0):
        raise ValueError("flux_mjy must be strictly positive.")
    if np.any(d_kpc <= 0.0):
        raise ValueError("dist_kpc must be strictly positive.")
    if np.any(p_arr <= 0.5):
        raise ValueError("Electron power-law index p must exceed 0.5.")
    if np.any(delta <= 0.0):
        raise ValueError("doppler must be strictly positive.")
    if not (np.isfinite(gamma_min) and np.isfinite(gamma_max)):
        raise ValueError("gamma_min and gamma_max must be finite.")
    if gamma_min < 1.0 or gamma_max <= gamma_min:
        raise ValueError("Require 1 <= gamma_min < gamma_max.")
    for val, name in (
        (xi_eq, "xi_eq"),
        (area_factor, "area_factor"),
        (path_factor, "path_factor"),
        (tau_factor, "tau_factor"),
        (radius_to_axial_factor, "radius_to_axial_factor"),
    ):
        if not np.isfinite(val) or val <= 0.0:
            raise ValueError(f"{name} must be finite and strictly positive.")
    if not np.isfinite(doppler_flux_exp):
        raise ValueError("doppler_flux_exp must be finite.")

    # Compute log(c_j) and log(c_a) via gammaln to prevent overflow at large p
    log_ang_j = (
        np.log(0.5 * np.sqrt(np.pi)) + gammaln((p_arr + 5.0) / 4.0) - gammaln((p_arr + 7.0) / 4.0)
    )
    log_ang_a = (
        np.log(0.5 * np.sqrt(np.pi)) + gammaln((p_arr + 6.0) / 4.0) - gammaln((p_arr + 8.0) / 4.0)
    )

    log_cj = (
        np.log(np.sqrt(3.0) * E_CHARGE_ESU**3 / (4.0 * np.pi * M_E_CGS * C_CGS**2))
        - np.log(p_arr + 1.0)
        + gammaln(p_arr / 4.0 + 19.0 / 12.0)
        + gammaln(p_arr / 4.0 - 1.0 / 12.0)
        + log_ang_j
        - 0.5 * (p_arr - 1.0) * np.log(2.0 * np.pi * M_E_CGS * C_CGS / (3.0 * E_CHARGE_ESU))
    )
    log_ca = (
        np.log(np.sqrt(3.0) * E_CHARGE_ESU**3 / (8.0 * np.pi * M_E_CGS))
        + 0.5 * p_arr * np.log(3.0 * E_CHARGE_ESU / (2.0 * np.pi * M_E_CGS**3 * C_CGS**5))
        + (p_arr - 1.0) * np.log(M_E_CGS * C_CGS**2)
        + gammaln((3.0 * p_arr + 2.0) / 12.0)
        + gammaln((3.0 * p_arr + 22.0) / 12.0)
        + log_ang_a
    )

    if kinetic_energy:
        y_int = _kinetic_energy_integral(p_arr, gamma_min, gamma_max)
    else:
        y_int = _power_law_moment_integral(2.0 - p_arr, gamma_min, gamma_max)
    if np.any(y_int <= 0.0) or not np.all(np.isfinite(y_int)):
        raise ValueError("Electron energy cutoff integral Y failed to remain finite and positive.")

    log_k_over_b2 = np.log(xi_eq / (8.0 * np.pi * M_E_CGS * C_CGS**2)) - np.log(y_int)
    a_p = (p_arr + 6.0) / (2.0 * p_arr + 13.0)

    log_s_prime = np.log(s_mjy * MJY_TO_CGS) - doppler_flux_exp * np.log(delta)
    log_d_cm = np.log(d_kpc * KPC_TO_CM)
    log_denom = (
        np.log(area_factor * tau_factor)
        + (log_cj - log_ca)
        + (log_ca + log_k_over_b2 + np.log(path_factor)) / (p_arr + 6.0)
    )
    log_r_nu_prime = a_p * (log_s_prime + 2.0 * log_d_cm - log_denom)
    r_nu_obs = delta * np.exp(log_r_nu_prime)
    z_norm = radius_to_axial_factor * r_nu_obs

    r_trans: np.ndarray | None = None
    r_base: np.ndarray | None = None
    b_eq: np.ndarray | None = None
    gamma_char: np.ndarray | None = None
    domain_ok: np.ndarray | None = None
    if nu_break_hz is not None:
        nu_b, _ = _as_finite_float_array(nu_break_hz, "nu_break_hz")
        if np.any(nu_b <= 0.0):
            raise ValueError("nu_break_hz must be strictly positive.")
        nu_b_prime = nu_b / delta
        r_trans = r_nu_obs / nu_b
        r_base = radius_to_axial_factor * r_trans
        log_b_eq = (-2.0 / (p_arr + 6.0)) * (
            log_ca + log_k_over_b2 + np.log(path_factor) + np.log(r_trans)
        ) + ((p_arr + 4.0) / (p_arr + 6.0)) * np.log(nu_b_prime)
        b_eq = np.exp(log_b_eq)

        # Characteristic Lorentz factor radiating at nu_b' (~ 1.5 * nu_L * gamma^2)
        nu_l_per_g = E_CHARGE_ESU / (2.0 * np.pi * M_E_CGS * C_CGS)
        gamma_char = np.sqrt(nu_b_prime / (1.5 * nu_l_per_g * b_eq))
        domain_ok = (gamma_char >= gamma_min) & (gamma_char <= gamma_max)
        if check_asymptotic_domain and not np.all(domain_ok):
            raise ValueError(
                "Break-radiating electron energy gamma_char_break lies outside "
                f"[{gamma_min}, {gamma_max}]; infinite power-law synchrotron asymptotics invalid."
            )

    return JetBaseEquipartition(
        z_norm_cm_hz=np.asarray(z_norm, dtype=float),
        r_transverse_cm=None if r_trans is None else np.asarray(r_trans, dtype=float),
        r_base_cm=None if r_base is None else np.asarray(r_base, dtype=float),
        b_eq_g=None if b_eq is None else np.asarray(b_eq, dtype=float),
        a_p=np.asarray(a_p, dtype=float),
        y_integral=np.asarray(y_int, dtype=float),
        gamma_char_break=None if gamma_char is None else np.asarray(gamma_char, dtype=float),
        asymptotic_domain_valid=None if domain_ok is None else np.asarray(domain_ok, dtype=bool),
    )


def flare_brightness_and_equipartition(
    delta_flux_mjy: float | np.ndarray,
    nu_ghz: float | np.ndarray,
    dist_kpc: float | np.ndarray,
    rise_time_s: float | np.ndarray,
    *,
    eta_pe: float = 1.0,
    t_ic_k: float = 1.0e12,
) -> FlareEnergetics:
    """Causality brightness temperature and Fender (2006) minimum-energy bounds.

    Computes the uniform-disc unbeamed brightness temperature ``T_b`` for
    source radius ``R <= c * rise_time_s``, the inverse-Compton minimum radius
    at ceiling ``t_ic_k`` (default ``1e12 K``), and Fender (2006) Eqs. 9.2-9.4
    equipartition ``E_min``, ``P_min = E_min / rise_time_s``, and ``B_eq``
    assuming ``p = 2``, volume ``4 pi (c dt)^3 / 3``, and ``eta = 1 + U_p/U_e``.
    """
    s_mjy, _ = _as_finite_float_array(delta_flux_mjy, "delta_flux_mjy")
    f_ghz, _ = _as_finite_float_array(nu_ghz, "nu_ghz")
    d_kpc, _ = _as_finite_float_array(dist_kpc, "dist_kpc")
    dt_s, _ = _as_finite_float_array(rise_time_s, "rise_time_s")
    for arr, name in (
        (s_mjy, "delta_flux_mjy"),
        (f_ghz, "nu_ghz"),
        (d_kpc, "dist_kpc"),
        (dt_s, "rise_time_s"),
    ):
        if np.any(arr <= 0.0):
            raise ValueError(f"{name} must be strictly positive.")
    if not np.isfinite(eta_pe) or eta_pe < 1.0:
        raise ValueError("eta_pe = 1 + U_p/U_e must be finite and >= 1.")
    if not np.isfinite(t_ic_k) or t_ic_k <= 0.0:
        raise ValueError("t_ic_k must be finite and strictly positive.")

    s_cgs = s_mjy * MJY_TO_CGS
    nu_hz = f_ghz * 1.0e9
    d_cm = d_kpc * KPC_TO_CM
    omega_max = np.pi * (C_CGS * dt_s / d_cm) ** 2
    t_b = (C_CGS**2 * s_cgs) / (2.0 * K_B_CGS * nu_hz**2 * omega_max)
    r_min = d_cm * np.sqrt((C_CGS**2 * s_cgs) / (2.0 * np.pi * K_B_CGS * nu_hz**2 * t_ic_k))

    # Fender (2006) Eqs. 9.2-9.4 (p=2, V = 4/3 pi (c dt)^3)
    e_min = (
        3.0e33
        * (eta_pe ** (4.0 / 7.0))
        * (dt_s ** (9.0 / 7.0))
        * (f_ghz ** (2.0 / 7.0))
        * (s_mjy ** (4.0 / 7.0))
        * (d_kpc ** (8.0 / 7.0))
    )
    p_min = e_min / dt_s
    b_eq = (
        30.0
        * (eta_pe ** (2.0 / 7.0))
        * (s_mjy ** (2.0 / 7.0))
        * (d_kpc ** (4.0 / 7.0))
        * (dt_s ** (-6.0 / 7.0))
        * (f_ghz ** (1.0 / 7.0))
    )
    return FlareEnergetics(
        brightness_temp_k=np.asarray(t_b, dtype=float),
        r_min_ic_cm=np.asarray(r_min, dtype=float),
        e_min_erg=np.asarray(e_min, dtype=float),
        p_min_erg_s=np.asarray(p_min, dtype=float),
        b_eq_g=np.asarray(b_eq, dtype=float),
    )


def zdcf_fisher_moments(
    r: float | np.ndarray,
    n: int | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Alexander (2013) Eqs. 5-8 finite-sample Fisher-z moments and r errors.

    Returns ``(z_bar, s_z, dr_minus, dr_plus)`` for correlation ``r`` in ``[-1, 1]``
    evaluated on finite integer ``n >= 4`` independent pairs (``m = n - 1``).
    Exact ``|r| == 1`` yields ``z_bar = +/-inf``, finite ``s_z``, and ``dr = 0``.
    """
    r_arr = np.asarray(r, dtype=float)
    n_arr = np.asarray(n, dtype=float)
    if not np.all(np.isfinite(n_arr)) or np.any(n_arr < 4.0) or np.any(n_arr != np.floor(n_arr)):
        raise ValueError("n must be a finite integer >= 4 for Alexander (2013) Fisher-z expansion.")
    finite_r = np.isfinite(r_arr)
    if np.any(np.abs(r_arr[finite_r]) > 1.0 + 1.0e-12):
        raise ValueError("Correlation r must lie in [-1, 1].")

    r_clipped = np.clip(r_arr, -1.0, 1.0)
    is_unit = finite_r & (np.abs(r_clipped) >= 1.0 - 1.0e-15)
    r_interior = np.where(is_unit, 0.0, r_clipped)

    m = n_arr - 1.0
    r2 = r_clipped * r_clipped
    r4 = r2 * r2
    s_z2 = (1.0 / m) * (1.0 + (4.0 - r2) / (2.0 * m) + (22.0 - 6.0 * r2 - 3.0 * r4) / (6.0 * m * m))
    s_z = np.sqrt(s_z2)

    zeta = np.arctanh(r_interior)
    z_bar_int = zeta + (r_interior / (2.0 * m)) * (
        1.0
        + (5.0 + r_interior**2) / (4.0 * m)
        + (11.0 + 2.0 * r_interior**2 + 3.0 * r_interior**4) / (8.0 * m * m)
    )
    z_bar = np.where(is_unit, np.where(r_clipped >= 0.0, np.inf, -np.inf), z_bar_int)

    dr_minus_int = np.abs(np.tanh(z_bar_int - s_z) - r_interior)
    dr_plus_int = np.abs(np.tanh(z_bar_int + s_z) - r_interior)
    dr_minus = np.where(is_unit, 0.0, dr_minus_int)
    dr_plus = np.where(is_unit, 0.0, dr_plus_int)

    # Preserve NaN entries explicitly for degenerate constant bins
    z_bar = np.where(finite_r, z_bar, np.nan)
    s_z = np.where(finite_r, s_z, np.nan)
    dr_minus = np.where(finite_r, dr_minus, np.nan)
    dr_plus = np.where(finite_r, dr_plus, np.nan)
    return z_bar, s_z, dr_minus, dr_plus


def _collect_bins_outward(
    taus: np.ndarray,
    idx1: np.ndarray,
    idx2: np.ndarray,
    indices: np.ndarray,
    *,
    min_pairs: int,
    eps_lag: float,
    exclude_duplicate_indices: bool,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, int]]:
    """Walk sorted pair indices outward from the median to form ZDCF bins."""
    bins: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
    n_total = len(indices)
    pos = 0
    while pos < n_total:
        used1: set[int] = set()
        used2: set[int] = set()
        cur_t: list[float] = []
        cur_i: list[int] = []
        cur_j: list[int] = []
        rejected = 0
        while pos < n_total:
            k = int(indices[pos])
            t_val = float(taus[k])
            i_val = int(idx1[k])
            j_val = int(idx2[k])
            if len(cur_t) >= min_pairs and abs(t_val - cur_t[-1]) > eps_lag:
                break
            pos += 1
            if exclude_duplicate_indices and (i_val in used1 or j_val in used2):
                rejected += 1
                continue
            used1.add(i_val)
            used2.add(j_val)
            cur_t.append(t_val)
            cur_i.append(i_val)
            cur_j.append(j_val)
        if len(cur_t) >= min_pairs:
            bins.append(
                (
                    np.asarray(cur_t, dtype=float),
                    np.asarray(cur_i, dtype=np.intp),
                    np.asarray(cur_j, dtype=np.intp),
                    rejected,
                )
            )
    return bins


def zdcf(
    t1: np.ndarray,
    y1: np.ndarray,
    t2: np.ndarray,
    y2: np.ndarray,
    *,
    min_pairs: int = 11,
    eps_lag: float = 0.0,
    lag_range: tuple[float, float] | None = None,
    exclude_duplicate_indices: bool = True,
) -> ZDCFResult:
    """Compute Alexander (2013) uninterpolated ZDCF for positive lag = t2 - t1.

    Bins candidate pairs outward from the median lag in both directions,
    keeping any central tie block intact, enforcing at least ``min_pairs``
    independent pairs per bin (rejecting duplicate ``t1`` or ``t2`` indices
    within a bin when ``exclude_duplicate_indices=True``), and evaluating
    local sample Pearson correlations with Alexander Eqs. (5-8) Fisher-z errors.
    """
    t1_a, _ = _as_finite_float_array(t1, "t1")
    y1_a, _ = _as_finite_float_array(y1, "y1")
    t2_a, _ = _as_finite_float_array(t2, "t2")
    y2_a, _ = _as_finite_float_array(y2, "y2")
    if t1_a.ndim != 1 or y1_a.ndim != 1 or t2_a.ndim != 1 or y2_a.ndim != 1:
        raise ValueError("t1, y1, t2, y2 must all be 1D arrays.")
    if len(t1_a) != len(y1_a) or len(t2_a) != len(y2_a):
        raise ValueError("Time and value arrays must have matching lengths.")
    if not isinstance(min_pairs, (int, np.integer)) or min_pairs < 4:
        raise ValueError("min_pairs must be an integer >= 4.")
    if len(t1_a) < min_pairs or len(t2_a) < min_pairs:
        raise ValueError("Each light curve must contain at least min_pairs points.")
    if not np.isfinite(eps_lag) or eps_lag < 0.0:
        raise ValueError("eps_lag must be finite and non-negative.")

    n1, n2 = len(t1_a), len(t2_a)
    tau_mat = t2_a[None, :] - t1_a[:, None]
    i_grid, j_grid = np.broadcast_arrays(
        np.arange(n1, dtype=np.intp)[:, None],
        np.arange(n2, dtype=np.intp)[None, :],
    )
    taus = tau_mat.ravel()
    idx1 = i_grid.ravel()
    idx2 = j_grid.ravel()

    if lag_range is not None:
        lo, hi = float(lag_range[0]), float(lag_range[1])
        if not (np.isfinite(lo) and np.isfinite(hi)) or lo >= hi:
            raise ValueError("lag_range must be a finite (low, high) pair with low < high.")
        mask = (taus >= lo) & (taus <= hi)
        taus = taus[mask]
        idx1 = idx1[mask]
        idx2 = idx2[mask]

    if len(taus) < min_pairs:
        raise ValueError("Too few pairs within lag_range to form any ZDCF bin.")

    # Guard against IEEE-754 tie fragmentation (e.g. t = np.arange(40)*0.1 with eps_lag=0)
    time_scale = max(1.0, float(np.max(np.abs(t1_a))), float(np.max(np.abs(t2_a))))
    eff_eps = max(float(eps_lag), 1.0e-12 * time_scale)

    order = np.lexsort((idx2, idx1, taus))
    taus = taus[order]
    idx1 = idx1[order]
    idx2 = idx2[order]

    mid = len(taus) // 2
    tau_mid = float(taus[mid])
    start_right = int(np.searchsorted(taus, tau_mid - eff_eps, side="left"))
    right_indices = np.arange(start_right, len(taus), dtype=np.intp)
    left_indices = np.arange(start_right - 1, -1, -1, dtype=np.intp)

    right_bins = _collect_bins_outward(
        taus,
        idx1,
        idx2,
        right_indices,
        min_pairs=min_pairs,
        eps_lag=eff_eps,
        exclude_duplicate_indices=exclude_duplicate_indices,
    )
    left_bins = _collect_bins_outward(
        taus,
        idx1,
        idx2,
        left_indices,
        min_pairs=min_pairs,
        eps_lag=eff_eps,
        exclude_duplicate_indices=exclude_duplicate_indices,
    )
    all_bins = list(reversed(left_bins)) + right_bins
    if not all_bins:
        raise ValueError("Could not form any bin with at least min_pairs independent pairs.")

    n_bins = len(all_bins)
    lags = np.empty(n_bins, dtype=float)
    lag_err_m = np.empty(n_bins, dtype=float)
    lag_err_p = np.empty(n_bins, dtype=float)
    r_vals = np.empty(n_bins, dtype=float)
    n_pairs_arr = np.empty(n_bins, dtype=int)
    n_rej_arr = np.empty(n_bins, dtype=int)
    edges = np.empty((n_bins, 2), dtype=float)

    for b_idx, (bt, bi, bj, rej) in enumerate(all_bins):
        n_k = len(bt)
        mean_t = float(np.mean(bt))
        q16, q84 = np.quantile(bt, [0.1586552539, 0.8413447461])
        lags[b_idx] = mean_t
        lag_err_m[b_idx] = max(0.0, mean_t - float(q16))
        lag_err_p[b_idx] = max(0.0, float(q84) - mean_t)
        edges[b_idx, 0] = float(np.min(bt))
        edges[b_idx, 1] = float(np.max(bt))
        n_pairs_arr[b_idx] = n_k
        n_rej_arr[b_idx] = rej
        r_vals[b_idx] = _pearson_safe(y1_a[bi], y2_a[bj])

    _, _, dr_m, dr_p = zdcf_fisher_moments(r_vals, n_pairs_arr)
    return ZDCFResult(
        lags=lags,
        lag_err_minus=lag_err_m,
        lag_err_plus=lag_err_p,
        r=r_vals,
        r_err_minus=dr_m,
        r_err_plus=dr_p,
        n_pairs=n_pairs_arr,
        n_rejected=n_rej_arr,
        bin_edges=edges,
    )


def zdcf_peak_likelihood(
    result: ZDCFResult,
    *,
    lag_window: tuple[float, float] | None = None,
    grid_size: int = 801,
    u_limit: float = 6.0,
) -> PeakLagResult:
    """Evaluate exact Alexander (2013) Eq. (13) peak likelihood and fiducial bounds.

    Fixes each bin's observed ``z_i = atanh(r_i)`` and integrates over the
    latent population Fisher-z coordinate ``u``:

    ``g_i(u) = N(z_i | z_bar(tanh u, n_i), s_z(tanh u, n_i)^2)``
    ``L_i = int g_i(u) prod_{j != i} [int_{-inf}^u g_j(v) dv] du``

    Integrates ``0.3413447`` probability mass on each side of the ML lag on
    the piecewise-uniform lag density (bounded below by the ML bin half-width),
    and reports ``enclosed_probability``, ``edge_truncated``, and ``multimodal``.
    """
    if grid_size < 101 or grid_size % 2 == 0:
        raise ValueError("grid_size must be an odd integer >= 101.")
    if not np.isfinite(u_limit) or u_limit <= 1.0:
        raise ValueError("u_limit must be finite and > 1.")

    valid = np.isfinite(result.r) & np.isfinite(result.lags)
    if lag_window is not None:
        lo, hi = float(lag_window[0]), float(lag_window[1])
        if not (np.isfinite(lo) and np.isfinite(hi)) or lo >= hi:
            raise ValueError("lag_window must be a finite (low, high) pair with low < high.")
        valid &= (result.lags >= lo) & (result.lags <= hi)

    idx = np.flatnonzero(valid)
    if len(idx) < 2:
        raise ValueError("Need at least 2 valid ZDCF bins inside lag_window for peak likelihood.")

    lags = result.lags[idx]
    r_sub = np.clip(result.r[idx], -1.0 + 1.0e-12, 1.0 - 1.0e-12)
    z_obs = np.arctanh(r_sub)
    n_sub = result.n_pairs[idx]
    edges_sub = result.bin_edges[idx]

    # Expand u_limit if any observed |z_obs| approaches it
    u_max = max(float(u_limit), float(np.max(np.abs(z_obs))) + 3.0)
    u_grid = np.linspace(-u_max, u_max, grid_size)
    du = float(u_grid[1] - u_grid[0])
    rho_u = np.tanh(u_grid)  # (G,)

    # Evaluate z_bar(tanh u, n_i) and s_z(tanh u, n_i) on (n_b, G)
    n_b = len(idx)
    z_bar_mat, s_z_mat, _, _ = zdcf_fisher_moments(rho_u[None, :], n_sub[:, None])
    log_g = (
        -0.5 * ((z_obs[:, None] - z_bar_mat) / s_z_mat) ** 2
        - np.log(s_z_mat)
        - 0.5 * np.log(2.0 * np.pi)
    )
    # Stabilize per-bin density normalization over the u-grid
    row_max = np.max(log_g, axis=1, keepdims=True)
    g_unnorm = np.exp(log_g - row_max)
    g_area = np.trapezoid(g_unnorm, dx=du, axis=1)[:, None]
    if np.any(g_area <= 0.0) or not np.all(np.isfinite(g_area)):
        raise ValueError("Degenerate bin likelihood density in zdcf_peak_likelihood.")
    g_norm = g_unnorm / g_area

    # Cumulative distribution G_j(u) = int_{-u_max}^u g_j(v) dv via trapezoid rule
    trap_step = 0.5 * (g_norm[:, :-1] + g_norm[:, 1:]) * du
    cdf_g = np.concatenate((np.zeros((n_b, 1), dtype=float), np.cumsum(trap_step, axis=1)), axis=1)
    cdf_g = np.clip(cdf_g, 0.0, 1.0)
    # Floor tiny positive value inside log to avoid -inf where CDF is strictly 0
    with np.errstate(divide="ignore"):
        log_cdf = np.where(cdf_g > 0.0, np.log(cdf_g), -1.0e300)

    like = np.empty(n_b, dtype=float)
    for i in range(n_b):
        # Product over j != i of G_j(u) in log space
        sum_log_other = np.sum(log_cdf, axis=0) - log_cdf[i, :]
        # Zero out grid points where any other bin's CDF is strictly 0
        valid_u = sum_log_other > -1.0e200
        if not np.any(valid_u):
            like[i] = 0.0
            continue
        integrand = np.zeros(grid_size, dtype=float)
        integrand[valid_u] = g_norm[i, valid_u] * np.exp(sum_log_other[valid_u])
        like[i] = float(np.trapezoid(integrand, dx=du))

    l_sum = float(np.sum(like))
    if l_sum <= 0.0 or not np.isfinite(l_sum):
        raise ValueError("Peak likelihood integration collapsed to zero.")
    like_prob = like / l_sum

    ml_idx = int(np.argmax(like_prob))
    peak_lag = float(lags[ml_idx])

    # Detect multimodality (any secondary local maximum > 20% of global maximum)
    local_max_indices = [
        k
        for k in range(n_b)
        if (k == 0 or like_prob[k] >= like_prob[k - 1])
        and (k == n_b - 1 or like_prob[k] >= like_prob[k + 1])
        and like_prob[k] > 0.20 * like_prob[ml_idx]
    ]
    multimodal = len(local_max_indices) > 1

    # Piecewise-uniform lag cell boundaries around each bin center
    cell_edges = np.empty(n_b + 1, dtype=float)
    cell_edges[1:-1] = 0.5 * (lags[:-1] + lags[1:])
    left_half = max(
        0.5 * (edges_sub[0, 1] - edges_sub[0, 0]),
        0.5 * (lags[1] - lags[0]),
    )
    right_half = max(
        0.5 * (edges_sub[-1, 1] - edges_sub[-1, 0]),
        0.5 * (lags[-1] - lags[-2]),
    )
    cell_edges[0] = lags[0] - left_half
    cell_edges[-1] = lags[-1] + right_half

    cdf_edges = np.concatenate(([0.0], np.cumsum(like_prob)))
    cdf_edges[-1] = 1.0
    w_ml = cell_edges[ml_idx + 1] - cell_edges[ml_idx]
    frac_ml = float(np.clip((peak_lag - cell_edges[ml_idx]) / w_ml, 0.0, 1.0))
    cdf_peak = float(cdf_edges[ml_idx] + frac_ml * like_prob[ml_idx])

    target_one_side = 0.3413447461
    c_lo_raw = cdf_peak - target_one_side
    c_hi_raw = cdf_peak + target_one_side
    edge_truncated = bool(c_lo_raw < 0.0 or c_hi_raw > 1.0)
    c_lo = max(0.0, c_lo_raw)
    c_hi = min(1.0, c_hi_raw)
    lag_lo = float(np.interp(c_lo, cdf_edges, cell_edges))
    lag_hi = float(np.interp(c_hi, cdf_edges, cell_edges))

    # Minimum resolution floor of the ML bin width (Alexander 2013 Sec. 4.2)
    min_half_minus = max(0.0, peak_lag - float(edges_sub[ml_idx, 0]))
    min_half_plus = max(0.0, float(edges_sub[ml_idx, 1]) - peak_lag)
    err_minus = max(peak_lag - lag_lo, min_half_minus)
    err_plus = max(lag_hi - peak_lag, min_half_plus)

    # Actual enclosed probability of [peak_lag - err_minus, peak_lag + err_plus]
    cdf_at_lo = float(np.interp(peak_lag - err_minus, cell_edges, cdf_edges))
    cdf_at_hi = float(np.interp(peak_lag + err_plus, cell_edges, cdf_edges))
    enclosed_prob = float(np.clip(cdf_at_hi - cdf_at_lo, 0.0, 1.0))

    return PeakLagResult(
        peak_lag=peak_lag,
        err_minus=float(err_minus),
        err_plus=float(err_plus),
        ml_index=ml_idx,
        lags=lags,
        likelihood=like_prob,
        enclosed_probability=enclosed_prob,
        edge_truncated=edge_truncated,
        multimodal=multimodal,
    )


def iccf_centroid(
    t1: np.ndarray,
    y1: np.ndarray,
    t2: np.ndarray,
    y2: np.ndarray,
    lags: np.ndarray,
    *,
    threshold: float = 0.8,
) -> ICCFResult:
    """Two-way linear-interpolation CCF (Peterson et al. 1998) peak and centroid.

    Positive lag means ``y2`` lags behind ``y1`` (evaluating ``y2(t1 + lag)``
    and ``y1(t2 - lag)`` on their respective overlap domains and averaging).
    When no strictly positive correlation exists, ``has_positive_peak=False``
    and ``centroid_lag=nan``.
    """
    t1_a, _ = _as_finite_float_array(t1, "t1")
    y1_a, _ = _as_finite_float_array(y1, "y1")
    t2_a, _ = _as_finite_float_array(t2, "t2")
    y2_a, _ = _as_finite_float_array(y2, "y2")
    lag_a, _ = _as_finite_float_array(lags, "lags")
    if t1_a.ndim != 1 or y1_a.ndim != 1 or t2_a.ndim != 1 or y2_a.ndim != 1 or lag_a.ndim != 1:
        raise ValueError("All inputs to iccf_centroid must be 1D arrays.")
    if len(t1_a) != len(y1_a) or len(t2_a) != len(y2_a):
        raise ValueError("Time and flux arrays must have matching lengths.")
    if len(t1_a) < 3 or len(t2_a) < 3:
        raise ValueError("Light curves must have at least 3 samples.")
    if len(lag_a) < 2 or np.any(np.diff(lag_a) <= 0.0):
        raise ValueError("lags must be strictly increasing with at least 2 points.")
    if not (0.0 < threshold < 1.0):
        raise ValueError("threshold must lie strictly in (0, 1).")

    o1 = np.argsort(t1_a)
    o2 = np.argsort(t2_a)
    t1_s, y1_s = t1_a[o1], y1_a[o1]
    t2_s, y2_s = t2_a[o2], y2_a[o2]
    if np.any(np.diff(t1_s) <= 0.0) or np.any(np.diff(t2_s) <= 0.0):
        raise ValueError("Light curve timestamps must be strictly increasing for ICCF.")

    r_out = np.full(len(lag_a), np.nan, dtype=float)
    for idx, tau in enumerate(lag_a):
        t1_shifted = t1_s + tau
        m1 = (t1_shifted >= t2_s[0]) & (t1_shifted <= t2_s[-1])
        r12 = (
            _pearson_safe(y1_s[m1], np.interp(t1_shifted[m1], t2_s, y2_s))
            if int(np.sum(m1)) >= 3
            else np.nan
        )

        t2_shifted = t2_s - tau
        m2 = (t2_shifted >= t1_s[0]) & (t2_shifted <= t1_s[-1])
        r21 = (
            _pearson_safe(np.interp(t2_shifted[m2], t1_s, y1_s), y2_s[m2])
            if int(np.sum(m2)) >= 3
            else np.nan
        )

        if np.isfinite(r12) and np.isfinite(r21):
            r_out[idx] = 0.5 * (r12 + r21)
        elif np.isfinite(r12):
            r_out[idx] = r12
        elif np.isfinite(r21):
            r_out[idx] = r21

    finite = np.isfinite(r_out)
    if not np.any(finite):
        return ICCFResult(
            lags=lag_a,
            r=r_out,
            peak_lag=np.nan,
            peak_r=np.nan,
            centroid_lag=np.nan,
            has_positive_peak=False,
        )

    peak_idx = int(np.nanargmax(r_out))
    peak_lag = float(lag_a[peak_idx])
    peak_r = float(r_out[peak_idx])
    if peak_r <= 0.0:
        return ICCFResult(
            lags=lag_a,
            r=r_out,
            peak_lag=peak_lag,
            peak_r=peak_r,
            centroid_lag=np.nan,
            has_positive_peak=False,
        )

    cut = threshold * peak_r
    lo_i = peak_idx
    while lo_i > 0 and np.isfinite(r_out[lo_i - 1]) and r_out[lo_i - 1] >= cut:
        lo_i -= 1
    hi_i = peak_idx
    while hi_i < len(lag_a) - 1 and np.isfinite(r_out[hi_i + 1]) and r_out[hi_i + 1] >= cut:
        hi_i += 1
    sl = slice(lo_i, hi_i + 1)
    weights = np.maximum(r_out[sl], 0.0)
    w_sum = float(np.sum(weights))
    centroid_lag = float(np.sum(lag_a[sl] * weights) / w_sum) if w_sum > 0.0 else peak_lag

    return ICCFResult(
        lags=lag_a,
        r=r_out,
        peak_lag=peak_lag,
        peak_r=peak_r,
        centroid_lag=centroid_lag,
        has_positive_peak=True,
    )
