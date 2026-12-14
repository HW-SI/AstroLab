"""Relativistic compact-jet kinematics, self-absorbed photosphere lags, and equipartition.

General-purpose physics primitives for self-absorbed conical jets in X-ray binaries and AGN:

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

Uneven-sampling cross-correlation lag estimators (ZDCF, ICCF) live in
`astrolab.time_series_ccf`.

Unit conventions and frames
---------------------------
Unless noted explicitly in the parameter name, internal calculations use CGS
units: lengths in ``cm``, frequencies in ``Hz``, times in ``s``, angles in
``rad``, magnetic fields in ``G``, energies in ``erg``, temperatures in ``K``,
and flux densities/distances in ``mJy`` and ``kpc`` at astrophysical boundaries.
Primed quantities are measured in the comoving jet frame; ``inclination_rad`` is the
angle between the approaching jet axis and the line of sight.

Failure boundaries
------------------
Speeds must satisfy ``0 <= beta < 1`` (``> 0`` for propagation lags); acausal lags raise
in the speed inversion; the equipartition solution assumes the infinite power-law
synchrotron asymptotics, valid only when ``gamma_char_break`` lies inside
``[gamma_min, gamma_max]`` (reported, optionally enforced).

References
----------
- Blandford & Konigl (1979), ApJ 232, 34
- Rybicki & Lightman (1979), Radiative Processes in Astrophysics
- Fender (2006), Compact Stellar X-ray Sources, Ch. 9 (astro-ph/0303339)
- Chaty, Dubus & Raichoor (2011), A&A 529, A3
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
