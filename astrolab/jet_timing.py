"""Relativistic compact-jet timing, synchrotron-break scaling, and irregular ZDCF.

Implements general-purpose physics and time-series primitives for self-absorbed
conical jets and unevenly sampled multi-band flare timing:

- Relativistic Doppler factors and two-sided continuous/discrete jet flux ratios
  using cancellation-resistant trigonometry near small viewing angles.
- Generalized Blandford-Konigl (1979) self-absorbed photosphere scaling and
  signed observer propagation + photon path-saving lags, plus exact inversion.
- First-principles Rybicki & Lightman (1979) / Chaty et al. (2011) /
  Russell et al. (2020) one-zone isotropic synchrotron self-absorption
  equipartition jet-base scale calibration.
- Causality brightness temperature, inverse-Compton minimum radius, and
  Fender (2006) synchrotron flare minimum-energy / equipartition estimates.
- Alexander (2013) uninterpolated z-transformed discrete correlation function
  (ZDCF) with outward-from-median binning, per-bin duplicate-index exclusion,
  finite-sample Fisher-z moments (Eqs. 5-8), and peak likelihood (Eq. 13), plus
  standard two-way linear-interpolation CCF (ICCF) centroid cross-check.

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
from scipy.special import gamma as gamma_fn
from scipy.special import log_ndtr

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
    """Result of one-zone synchrotron self-absorption equipartition scaling."""

    z_norm_cm_hz: np.ndarray
    r_base_cm: np.ndarray | None
    b_eq_g: np.ndarray | None
    a_p: np.ndarray
    y_integral: np.ndarray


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


@dataclass(frozen=True)
class ICCFResult:
    """Output of two-way linear-interpolation CCF (Peterson et al. 1998)."""

    lags: np.ndarray
    r: np.ndarray
    peak_lag: float
    peak_r: float
    centroid_lag: float


def _as_finite_float_array(value: object, name: str) -> tuple[np.ndarray, bool]:
    arr = np.asarray(value, dtype=float)
    is_scalar = arr.ndim == 0
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr, is_scalar


def _validate_beta(beta: np.ndarray, *, allow_zero: bool = True) -> None:
    lo = 0.0 if allow_zero else 0.0
    if allow_zero:
        if np.any((beta < lo) | (beta >= 1.0)):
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
    """Compute dimensionless speed beta = sqrt((Gamma - 1)(Gamma + 1)) / Gamma."""
    g, is_scalar = _as_finite_float_array(gamma, "gamma")
    if np.any(g < 1.0):
        raise ValueError("gamma must satisfy gamma >= 1.")
    beta = np.sqrt((g - 1.0) * (g + 1.0)) / g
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
    nu1_hz: float | np.ndarray,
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
    """Observer lag (s) between higher frequency ``nu1_hz`` and lower ``nu2_hz``."""
    z1 = (
        0.0
        if anchor_first_at_zero
        else photosphere_distance(nu1_hz, z_norm_cm_hz, q=q, nu_ref_hz=nu_ref_hz)
    )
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

    Raises ``ValueError`` when any entry violates causality (``beta >= 1``) or
    has non-positive ``delta_z_cm``.
    """
    dz, sdz = _as_finite_float_array(delta_z_cm, "delta_z_cm")
    tau, stau = _as_finite_float_array(lag_s, "lag_s")
    th, sth = _as_finite_float_array(inclination_rad, "inclination_rad")
    if np.any(dz <= 0.0):
        raise ValueError("delta_z_cm must be strictly positive for speed inversion.")
    _validate_inclination(th)

    sign = -1.0 if receding else 1.0
    inv_beta = (C_CGS * tau / dz) + sign * np.cos(th)
    if np.any(inv_beta <= 1.0):
        raise ValueError("Infeasible/acausal lag: c*tau/delta_z +/- cos(theta) must exceed 1.")
    beta = 1.0 / inv_beta
    gamma = inv_beta / np.sqrt((inv_beta - 1.0) * (inv_beta + 1.0))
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
    # Series: (exp(x) - 1) / exponent = log_ratio * (1 + x/2 + x^2/6 + x^3/24)
    series = log_ratio * (1.0 + x * (0.5 + x * (1.0 / 6.0 + x / 24.0)))
    exact = np.expm1(x) / safe_exp
    return (gamma_min**exponent) * np.where(small, series, exact)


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
    doppler: float | np.ndarray = 1.0,
    doppler_flux_exp: float = 3.0,
) -> JetBaseEquipartition:
    """First-principles one-zone isotropic synchrotron-break equipartition scale.

    Solves the Rybicki & Lightman (1979) isotropic pitch-angle-averaged
    synchrotron self-absorption break conditions:

    1. Equipartition: ``U_e = K m_e c^2 Y = xi_eq * B^2 / (8 pi)``
    2. Unit optical depth at the break: ``alpha_nu(nu_b') * (path_factor * R_F) = 1``
    3. Break flux density: ``S_nu' D^2 = area_factor * R_F^2 * (j_nu / alpha_nu) * tau_factor``

    For ``tau_factor = 1.0`` (default), ``nu_b`` is the exact intersection of
    the optically thick and optically thin power-law asymptotes (Chaty et al.
    2011; Russell et al. 2020 Appendix C). When ``doppler > 0`` is supplied,
    comoving flux and frequency are transformed as ``S' = S / delta^doppler_flux_exp``
    and ``nu_b' = nu_b / delta``, yielding ``Z_obs = R_F * nu_b = delta * R_F * nu_b'``.

    Notice that for fixed ``doppler``, ``Z_obs = R_F * nu_b`` is strictly
    independent of ``nu_b`` and scales as ``(S_nu,b D^2)^((p+6)/(2p+13))``.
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
    ):
        if not np.isfinite(val) or val <= 0.0:
            raise ValueError(f"{name} must be finite and strictly positive.")
    if not np.isfinite(doppler_flux_exp):
        raise ValueError("doppler_flux_exp must be finite.")

    # Rybicki & Lightman (1979) Eqs. 6.36 & 6.53 averaged over isotropic pitch angles
    ang_j = 0.5 * np.sqrt(np.pi) * gamma_fn((p_arr + 5.0) / 4.0) / gamma_fn((p_arr + 7.0) / 4.0)
    ang_a = 0.5 * np.sqrt(np.pi) * gamma_fn((p_arr + 6.0) / 4.0) / gamma_fn((p_arr + 8.0) / 4.0)

    c_j = (
        (np.sqrt(3.0) * E_CHARGE_ESU**3 / (4.0 * np.pi * M_E_CGS * C_CGS**2 * (p_arr + 1.0)))
        * gamma_fn(p_arr / 4.0 + 19.0 / 12.0)
        * gamma_fn(p_arr / 4.0 - 1.0 / 12.0)
        * ang_j
        * (2.0 * np.pi * M_E_CGS * C_CGS / (3.0 * E_CHARGE_ESU)) ** (-(p_arr - 1.0) / 2.0)
    )
    c_a = (
        (np.sqrt(3.0) * E_CHARGE_ESU**3 / (8.0 * np.pi * M_E_CGS))
        * (3.0 * E_CHARGE_ESU / (2.0 * np.pi * M_E_CGS**3 * C_CGS**5)) ** (p_arr / 2.0)
        * (M_E_CGS * C_CGS**2) ** (p_arr - 1.0)
        * gamma_fn((3.0 * p_arr + 2.0) / 12.0)
        * gamma_fn((3.0 * p_arr + 22.0) / 12.0)
        * ang_a
    )

    y_tot = _power_law_moment_integral(2.0 - p_arr, gamma_min, gamma_max)
    if kinetic_energy:
        y_num = _power_law_moment_integral(1.0 - p_arr, gamma_min, gamma_max)
        y_int = y_tot - y_num
    else:
        y_int = y_tot

    k_over_b2 = xi_eq / (8.0 * np.pi * M_E_CGS * C_CGS**2 * y_int)
    a_p = (p_arr + 6.0) / (2.0 * p_arr + 13.0)

    s_prime = (s_mjy * MJY_TO_CGS) / (delta**doppler_flux_exp)
    d_cm = d_kpc * KPC_TO_CM
    denom = (
        area_factor
        * (c_j / c_a)
        * tau_factor
        * (c_a * k_over_b2 * path_factor) ** (1.0 / (p_arr + 6.0))
    )
    r_nu_prime = (s_prime * d_cm**2 / denom) ** a_p
    z_norm = delta * r_nu_prime

    r_base: np.ndarray | None = None
    b_eq: np.ndarray | None = None
    if nu_break_hz is not None:
        nu_b, _ = _as_finite_float_array(nu_break_hz, "nu_break_hz")
        if np.any(nu_b <= 0.0):
            raise ValueError("nu_break_hz must be strictly positive.")
        nu_b_prime = nu_b / delta
        r_base = z_norm / nu_b
        b_eq = (c_a * k_over_b2 * path_factor * r_base) ** (-2.0 / (p_arr + 6.0)) * (
            nu_b_prime ** ((p_arr + 4.0) / (p_arr + 6.0))
        )

    return JetBaseEquipartition(
        z_norm_cm_hz=np.asarray(z_norm, dtype=float),
        r_base_cm=None if r_base is None else np.asarray(r_base, dtype=float),
        b_eq_g=None if b_eq is None else np.asarray(b_eq, dtype=float),
        a_p=np.asarray(a_p, dtype=float),
        y_integral=np.asarray(y_int, dtype=float),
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

    Returns ``(z_bar, s_z, dr_minus, dr_plus)`` for sample correlation ``r``
    evaluated on ``n >= 4`` independent pairs (``m = n - 1``).
    """
    r_arr = np.asarray(r, dtype=float)
    n_arr = np.asarray(n, dtype=float)
    if np.any(np.isnan(n_arr)) or np.any(n_arr < 4.0):
        raise ValueError("n must be >= 4 for Alexander (2013) Fisher-z expansion.")
    finite_r = np.isfinite(r_arr)
    if np.any(np.abs(r_arr[finite_r]) > 1.0 + 1.0e-12):
        raise ValueError("Correlation r must lie in [-1, 1].")

    r_clamped = np.clip(r_arr, -1.0 + 1.0e-12, 1.0 - 1.0e-12)
    m = n_arr - 1.0
    r2 = r_clamped * r_clamped
    r4 = r2 * r2
    zeta = np.arctanh(r_clamped)

    z_bar = zeta + (r_clamped / (2.0 * m)) * (
        1.0 + (5.0 + r2) / (4.0 * m) + (11.0 + 2.0 * r2 + 3.0 * r4) / (8.0 * m * m)
    )
    s_z2 = (1.0 / m) * (1.0 + (4.0 - r2) / (2.0 * m) + (22.0 - 6.0 * r2 - 3.0 * r4) / (6.0 * m * m))
    s_z = np.sqrt(s_z2)

    dr_minus = np.abs(np.tanh(z_bar - s_z) - r_clamped)
    dr_plus = np.abs(np.tanh(z_bar + s_z) - r_clamped)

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
            # Once bin meets min_pairs and next lag breaks the tie tolerance, close bin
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
    enforcing at least ``min_pairs`` independent pairs per bin (rejecting
    duplicate ``t1`` or ``t2`` indices within a bin when
    ``exclude_duplicate_indices=True``), and evaluates local sample Pearson
    correlations with Alexander Eqs. (5-8) Fisher-z error bars.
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

    # Pairwise lag matrix tau_ij = t2[j] - t1[i]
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

    # Deterministic ascending sort by (tau, i, j)
    order = np.lexsort((idx2, idx1, taus))
    taus = taus[order]
    idx1 = idx1[order]
    idx2 = idx2[order]

    mid = len(taus) // 2
    # Keep any central tie block (e.g. tau == 0 on regular grids) intact in one bin
    tau_mid = float(taus[mid])
    start_right = int(np.searchsorted(taus, tau_mid - eps_lag, side="left"))
    right_indices = np.arange(start_right, len(taus), dtype=np.intp)
    left_indices = np.arange(start_right - 1, -1, -1, dtype=np.intp)

    right_bins = _collect_bins_outward(
        taus,
        idx1,
        idx2,
        right_indices,
        min_pairs=min_pairs,
        eps_lag=eps_lag,
        exclude_duplicate_indices=exclude_duplicate_indices,
    )
    left_bins = _collect_bins_outward(
        taus,
        idx1,
        idx2,
        left_indices,
        min_pairs=min_pairs,
        eps_lag=eps_lag,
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

        a = y1_a[bi]
        b = y2_a[bj]
        da = a - np.mean(a)
        db = b - np.mean(b)
        sa = float(np.sqrt(np.dot(da, da) / (n_k - 1)))
        sb = float(np.sqrt(np.dot(db, db) / (n_k - 1)))
        if sa <= 0.0 or sb <= 0.0:
            r_vals[b_idx] = np.nan
        else:
            r_k = float(np.dot(da, db) / ((n_k - 1) * sa * sb))
            # Clamp only tiny IEEE-754 rounding past +/-1
            r_vals[b_idx] = float(np.clip(r_k, -1.0, 1.0))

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
    grid_size: int = 401,
) -> PeakLagResult:
    """Evaluate Alexander (2013) Eq. (13) peak likelihood and 1-sigma lag bounds.

    Computes ``L_i = int g_i(u) prod_{j != i} Phi((u - mu_j)/sigma_j) du`` in
    Fisher-z space across valid finite bins inside ``lag_window``, normalizes
    over the lag axis, and integrates ``0.3413447`` probability mass on each
    side of the maximum-likelihood lag (bounded below by half the ML bin width).
    """
    if grid_size < 51 or grid_size % 2 == 0:
        raise ValueError("grid_size must be an odd integer >= 51.")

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
    r_sub = result.r[idx]
    n_sub = result.n_pairs[idx]
    edges_sub = result.bin_edges[idx]

    mu, sig, _, _ = zdcf_fisher_moments(r_sub, n_sub)
    # Standard normal integration variable t in [-8, 8] -> u = mu_i + sig_i * t
    t_grid = np.linspace(-8.0, 8.0, grid_size)
    dt = t_grid[1] - t_grid[0]
    log_phi_t = -0.5 * t_grid**2 - 0.5 * np.log(2.0 * np.pi)

    n_b = len(idx)
    like = np.empty(n_b, dtype=float)
    for i in range(n_b):
        u_grid = mu[i] + sig[i] * t_grid  # (G,)
        # Evaluate log CDF for all j != i in vectorized form
        z_mat = (u_grid[None, :] - mu[:, None]) / sig[:, None]  # (n_b, G)
        log_cdfs = log_ndtr(z_mat)
        log_cdfs[i, :] = 0.0
        log_integrand = log_phi_t + np.sum(log_cdfs, axis=0)
        # Trapezoidal integration in log-sum-exp form for numerical stability
        m_max = float(np.max(log_integrand))
        vals = np.exp(log_integrand - m_max)
        integral = float(np.trapezoid(vals, dx=dt)) * np.exp(m_max)
        like[i] = integral

    # Normalize discrete peak probabilities to sum to 1
    l_sum = float(np.sum(like))
    if l_sum <= 0.0 or not np.isfinite(l_sum):
        raise ValueError("Peak likelihood integration collapsed to zero.")
    like_prob = like / l_sum

    ml_idx = int(np.argmax(like_prob))
    peak_lag = float(lags[ml_idx])

    # Build piecewise-uniform density over cell boundaries around each bin center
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
    # Cumulative probability at the peak_lag point (midpoint fraction inside ML cell)
    w_ml = cell_edges[ml_idx + 1] - cell_edges[ml_idx]
    frac_ml = np.clip((peak_lag - cell_edges[ml_idx]) / w_ml, 0.0, 1.0)
    cdf_peak = float(cdf_edges[ml_idx] + frac_ml * like_prob[ml_idx])

    target_one_side = 0.3413447461
    c_lo = max(0.0, cdf_peak - target_one_side)
    c_hi = min(1.0, cdf_peak + target_one_side)
    lag_lo = float(np.interp(c_lo, cdf_edges, cell_edges))
    lag_hi = float(np.interp(c_hi, cdf_edges, cell_edges))

    # Respect minimum resolution of the ML bin width (Alexander 2013 Sec. 4.2)
    min_half_minus = max(0.0, peak_lag - float(edges_sub[ml_idx, 0]))
    min_half_plus = max(0.0, float(edges_sub[ml_idx, 1]) - peak_lag)
    err_minus = max(peak_lag - lag_lo, min_half_minus)
    err_plus = max(lag_hi - peak_lag, min_half_plus)

    return PeakLagResult(
        peak_lag=peak_lag,
        err_minus=float(err_minus),
        err_plus=float(err_plus),
        ml_index=ml_idx,
        lags=lags,
        likelihood=like_prob,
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
    if not (0.0 < threshold < 1.0):
        raise ValueError("threshold must lie strictly in (0, 1).")

    o1 = np.argsort(t1_a)
    o2 = np.argsort(t2_a)
    t1_s, y1_s = t1_a[o1], y1_a[o1]
    t2_s, y2_s = t2_a[o2], y2_a[o2]
    if np.any(np.diff(t1_s) <= 0.0) or np.any(np.diff(t2_s) <= 0.0):
        raise ValueError("Light curve timestamps must be strictly increasing for ICCF.")

    def _pearson(a: np.ndarray, b: np.ndarray) -> float:
        if len(a) < 3:
            return np.nan
        da = a - np.mean(a)
        db = b - np.mean(b)
        denom = float(np.sqrt(np.dot(da, da) * np.dot(db, db)))
        if denom <= 0.0:
            return np.nan
        return float(np.clip(np.dot(da, db) / denom, -1.0, 1.0))

    r_out = np.full(len(lag_a), np.nan, dtype=float)
    for idx, tau in enumerate(lag_a):
        t1_shifted = t1_s + tau
        m1 = (t1_shifted >= t2_s[0]) & (t1_shifted <= t2_s[-1])
        r12 = (
            _pearson(y1_s[m1], np.interp(t1_shifted[m1], t2_s, y2_s)) if np.sum(m1) >= 3 else np.nan
        )

        t2_shifted = t2_s - tau
        m2 = (t2_shifted >= t1_s[0]) & (t2_shifted <= t1_s[-1])
        r21 = (
            _pearson(np.interp(t2_shifted[m2], t1_s, y1_s), y2_s[m2]) if np.sum(m2) >= 3 else np.nan
        )

        if np.isfinite(r12) and np.isfinite(r21):
            r_out[idx] = 0.5 * (r12 + r21)
        elif np.isfinite(r12):
            r_out[idx] = r12
        elif np.isfinite(r21):
            r_out[idx] = r21

    finite = np.isfinite(r_out)
    if not np.any(finite):
        raise ValueError("ICCF produced no finite correlations over the requested lags.")

    peak_idx = int(np.nanargmax(r_out))
    peak_lag = float(lag_a[peak_idx])
    peak_r = float(r_out[peak_idx])
    cut = threshold * peak_r

    # Contiguous region around peak_idx above threshold * peak_r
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
    )
