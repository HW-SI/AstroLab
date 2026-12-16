"""Relativistic pair-proton jet plasma thermodynamics and particle energy budgets.

General-purpose thermodynamic primitives for magnetically accelerated and
mass-loaded relativistic jets containing thermal or non-thermal leptons
(electrons and positrons) and cold or non-thermal protons:

- Exact Maxwell-Juttner mean Lorentz factor via overflow-safe scaled modified
  Bessel functions (`scipy.special.kve`), continuous from the non-relativistic
  `1 + 1.5 * theta` limit to the ultra-relativistic `3 * theta` limit.
- Hard-cutoff and exponential-cutoff power-law particle mean Lorentz factors
  and energy moments (reusing `astrolab.cr_kinematics.power_law_mean` for the
  hard-cutoff limit, with an adaptive peak-tracking Gauss-Legendre integrator
  for exponential cutoffs).
- Composition-dependent specific enthalpy `h(eta_e, <eps_e>, <eps_p>)`,
  hot vs. cold magnetization (`sigma` vs. `sigma_c`), and explicit
  multiplicative (`gamma * (1 + sigma) * (1 + h)`) vs. additive
  (`gamma * (sigma + h + 1)`) relativistic Bernoulli energy-flux invariants.
- Self-consistent non-thermal proton energy density `U_p`, power-law
  normalization `K_p`, number- and energy-conserving proton solver
  `solve_consistent_proton_powerlaw`, critical proton-acceleration enthalpy
  `h_crit`, normalized proton enthalpy `(h - h_crit) / mu`, physical lab-frame
  proton enthalpy flux fraction `gamma * (h - h_crit) / mu`, and lateral-escape
  maximum particle Lorentz factor `eps_max`.

Unit conventions
----------------
All dimensional inputs and outputs use CGS units (`cm`, `s`, `g`, `erg`, `G`,
`cm^-3`, `erg cm^-3`, `erg s^-1`) unless explicitly suffixed (for example
`te_kev` in keV or `m_bh_msun` in solar masses). Lorentz factors `eps`,
dimensionless temperatures `theta = k_B T / (m_e c^2)`, pair-to-proton number
ratio `eta_e = n_e / n_p`, magnetization `sigma`, specific enthalpy `h`, and
adiabatic indices `gamma_e`, `gamma_p` are dimensionless.

Failure boundaries
------------------
Non-finite, non-positive densities, fields, temperatures, or masses raise
`ValueError`. By default, `eta_e >= 1` is enforced for charge neutrality
(`n_p = n_e / eta_e`); callers reproducing plots that extend below unity must
opt in explicitly via `allow_subunity_eta=True`. Exponential-cutoff power-law
integrals are validated for spectral indices `p in [-20, 50]`.

References
----------
- Kantzas, Markoff, Lucchini, Ceccobello & Chatterjee (2023), MNRAS 520, 6017
- Falcke & Biermann (1995), A&A 293, 665
- Nokhrina et al. (2015), MNRAS 447, 2726
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy import constants as const
from astropy import units as u
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.special import kve

from astrolab.cr_kinematics import power_law_mean

FloatArray = NDArray[np.float64]

__all__ = [
    "C_CGS",
    "G_CGS",
    "M_SUN_CGS",
    "M_E_CGS",
    "M_P_CGS",
    "MP_ME_RATIO",
    "E_CHARGE_ESU",
    "SIGMA_T_CGS",
    "ME_C2_ERG",
    "MP_C2_ERG",
    "ME_C2_KEV",
    "KEV_TO_ERG",
    "ConsistentProtonSolution",
    "gravitational_radius_cm",
    "eddington_luminosity_erg_s",
    "maxwell_juttner_mean_lorentz",
    "power_law_mean_lorentz",
    "mass_density_from_lepton_density",
    "specific_enthalpy",
    "hot_magnetization",
    "cold_magnetization",
    "bernoulli_mu",
    "critical_proton_enthalpy",
    "proton_energy_density",
    "proton_power_fraction",
    "proton_enthalpy_flux_fraction",
    "proton_powerlaw_integral",
    "proton_powerlaw_number_integral",
    "proton_powerlaw_normalization",
    "solve_consistent_proton_powerlaw",
    "lateral_escape_max_lorentz",
]

C_CGS: float = float(const.c.to_value(u.cm / u.s))
G_CGS: float = float(const.G.to_value(u.cm**3 / (u.g * u.s**2)))
M_SUN_CGS: float = float(const.M_sun.to_value(u.g))
M_E_CGS: float = float(const.m_e.to_value(u.g))
M_P_CGS: float = float(const.m_p.to_value(u.g))
MP_ME_RATIO: float = M_P_CGS / M_E_CGS
E_CHARGE_ESU: float = float(const.e.esu.value)
SIGMA_T_CGS: float = float(const.sigma_T.to_value(u.cm**2))
ME_C2_ERG: float = M_E_CGS * C_CGS**2
MP_C2_ERG: float = M_P_CGS * C_CGS**2
KEV_TO_ERG: float = float((1.0 * u.keV).to_value(u.erg))
ME_C2_KEV: float = ME_C2_ERG / KEV_TO_ERG


@dataclass(frozen=True)
class ConsistentProtonSolution:
    """Result of joint number- and kinetic-energy-conserving proton normalization.

    Attributes:
        feasible: True if both `0 <= n_p_nt <= max_nt_fraction * n_p_total` and
            exact kinetic energy density `u_p` are satisfied.
        k_p: Normalization `K_p` in `dn_p/deps = K_p eps^-p exp(-eps / eps_max)` (cm^-3).
        eps_min: Solved minimum proton Lorentz factor (`>= eps_min_floor`).
        n_p_nt: Non-thermal proton number density (cm^-3).
        n_p_cold: Remaining cold target proton density `n_p_total - n_p_nt` (cm^-3).
        nt_fraction: Accelerated fraction `n_p_nt / n_p_total`.
        mean_kinetic_eps: Mean kinetic Lorentz factor `<eps - 1>` of accelerated protons.
    """

    feasible: bool
    k_p: float
    eps_min: float
    n_p_nt: float
    n_p_cold: float
    nt_fraction: float
    mean_kinetic_eps: float


def _as_positive(name: str, value: ArrayLike) -> tuple[FloatArray, bool]:
    arr = np.asarray(value, dtype=np.float64)
    if np.any(~np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must be finite and strictly positive.")
    return arr, arr.ndim == 0


def _as_non_negative(name: str, value: ArrayLike) -> tuple[FloatArray, bool]:
    arr = np.asarray(value, dtype=np.float64)
    if np.any(~np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError(f"{name} must be finite and non-negative.")
    return arr, arr.ndim == 0


def _as_ge_one(name: str, value: ArrayLike) -> tuple[FloatArray, bool]:
    arr = np.asarray(value, dtype=np.float64)
    if np.any(~np.isfinite(arr)) or np.any(arr < 1.0):
        raise ValueError(f"{name} must be finite and >= 1.")
    return arr, arr.ndim == 0


def _as_eta(eta_e: ArrayLike, *, allow_subunity_eta: bool = False) -> tuple[FloatArray, bool]:
    arr = np.asarray(eta_e, dtype=np.float64)
    if np.any(~np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("eta_e must be finite and strictly positive.")
    if not allow_subunity_eta and np.any(arr < 1.0):
        raise ValueError(
            "eta_e < 1 violates charge neutrality (n_p = n_e / eta_e > n_e); "
            "pass allow_subunity_eta=True only when reproducing unphysical parameter sweeps."
        )
    return arr, arr.ndim == 0


def gravitational_radius_cm(m_bh_msun: float) -> float:
    """Gravitational radius `r_g = G M_BH / c^2` in cm.

    Args:
        m_bh_msun: Black-hole mass in solar masses (`> 0`).

    Returns:
        Gravitational radius in cm.
    """
    m_arr, _ = _as_positive("m_bh_msun", m_bh_msun)
    return float(G_CGS * float(m_arr) * M_SUN_CGS / C_CGS**2)


def eddington_luminosity_erg_s(m_bh_msun: float) -> float:
    """Pure-hydrogen Eddington luminosity `L_Edd = 4 pi G M_BH m_p c / sigma_T` in erg/s.

    Args:
        m_bh_msun: Black-hole mass in solar masses (`> 0`).

    Returns:
        Eddington luminosity in erg/s.
    """
    m_arr, _ = _as_positive("m_bh_msun", m_bh_msun)
    return float(4.0 * np.pi * G_CGS * float(m_arr) * M_SUN_CGS * M_P_CGS * C_CGS / SIGMA_T_CGS)


def maxwell_juttner_mean_lorentz(theta: ArrayLike) -> float | FloatArray:
    """Exact mean Lorentz factor `<gamma>` of a relativistic Maxwell-Juttner gas.

    Evaluates `<gamma> = K_1(1/theta) / K_2(1/theta) + 3 * theta` using the
    exponentially scaled modified Bessel functions `scipy.special.kve` so that
    large `1/theta` never overflows or underflows. For `theta < 1e-4`, uses the
    exact asymptotic expansion `1 + (3/2) theta + (15/8) theta^2 - (15/8) theta^3`.

    Args:
        theta: Dimensionless temperature `k_B T / (m c^2)` (`> 0`).

    Returns:
        Mean particle Lorentz factor `<gamma> > 1` (scalar if scalar input).
    """
    th, is_scalar = _as_positive("theta", theta)
    th_1d = np.atleast_1d(th)
    out = np.empty_like(th_1d)
    low = th_1d < 1.0e-4
    if np.any(low):
        t = th_1d[low]
        out[low] = 1.0 + 1.5 * t + 1.875 * t**2 - 1.875 * t**3
    high = ~low
    if np.any(high):
        t = th_1d[high]
        inv_t = 1.0 / t
        out[high] = kve(1.0, inv_t) / kve(2.0, inv_t) + 3.0 * t
    res = out.reshape(th.shape)
    return float(res) if is_scalar else res


def _exp_cutoff_pl_moment(
    p: float,
    eps_min: float,
    eps_max: float,
    power_shift: float,
    *,
    kinetic_minus_one: bool = False,
    n_quad: int = 128,
) -> float:
    """Evaluate `int_{eps_min}^{inf} w(eps) eps^-p exp(-eps / eps_max) d eps`.

    Here `w(eps) = eps - 1` when `kinetic_minus_one=True` (avoiding catastrophic
    cancellation when integrating kinetic energy near `eps -> 1`), or
    `w(eps) = eps^power_shift` otherwise. Uses piecewise log-space Gauss-Legendre
    quadrature with an adaptive upper limit that tracks the Gamma-integrand peak
    `(1 - p + power_shift) * eps_max` plus at least 45 cutoff scales so the
    exponential tail error stays below `1e-15` for all `p in [-20, 50]`.
    """
    if not (-20.0 <= p <= 50.0):
        raise ValueError("Exponential-cutoff power-law index p must lie in [-20, 50].")
    eff_shift = 1.0 if kinetic_minus_one else power_shift
    alpha = 1.0 - p + eff_shift  # exponent of eps in log-u integrand (incl. d eps = eps du)
    # Peak of eps^alpha exp(-eps / eps_max) sits at max(eps_min, alpha * eps_max).
    peak = max(eps_min, max(alpha, 0.0) * eps_max)
    tail_scales = 45.0 + 3.0 * max(alpha, 0.0) + 12.0 * np.sqrt(max(alpha, 0.0) + 1.0)
    upper = max(peak + tail_scales * eps_max, eps_min + 45.0 * eps_max)
    if upper <= eps_min:
        return 0.0

    candidates = [
        0.1 * eps_max,
        eps_max,
        0.5 * peak,
        peak,
        2.0 * peak,
        5.0 * eps_max,
        15.0 * eps_max,
    ]
    breaks = sorted({eps_min, upper, *(b for b in candidates if eps_min < b < upper)})
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    total = 0.0
    for a, b in zip(breaks[:-1], breaks[1:]):
        la, lb = np.log(a), np.log(b)
        half = 0.5 * (lb - la)
        mid = 0.5 * (lb + la)
        u_grid = mid + half * nodes
        eps = np.exp(u_grid)
        if kinetic_minus_one:
            # Cancellation-free (eps - 1) = expm1(u_grid) for eps >= 1
            log_w = np.log(np.maximum(np.expm1(u_grid), 1.0e-300))
            log_f = (1.0 - p) * u_grid + log_w - eps / eps_max
        else:
            log_f = alpha * u_grid - eps / eps_max
        shift = float(np.max(log_f))
        if np.isfinite(shift):
            total += float(half * np.exp(shift) * np.sum(weights * np.exp(log_f - shift)))
    return total


def power_law_mean_lorentz(
    p: float,
    eps_min: float,
    eps_max: float,
    *,
    cutoff: str = "hard",
    n_quad: int = 128,
) -> float:
    """Mean Lorentz factor `<eps>` of a non-thermal power-law distribution.

    Supports both:
    - `cutoff="hard"`: truncated power law `dn/deps ~ eps^-p` on `[eps_min, eps_max]`,
      evaluated analytically via `astrolab.cr_kinematics.power_law_mean`.
    - `cutoff="exponential"`: exponentially cut-off power law
      `dn/deps ~ eps^-p exp(-eps / eps_max)` integrated over `[eps_min, inf)`
      for `p in [-20, 50]`.

    Args:
        p: Power-law spectral index (`dn/deps ~ eps^-p`).
        eps_min: Minimum Lorentz factor (`>= 1`).
        eps_max: Maximum or exponential-cutoff Lorentz factor (`> eps_min`).
        cutoff: Cutoff prescription, `"hard"` or `"exponential"`.
        n_quad: Gauss-Legendre order per sub-interval for `"exponential"`.

    Returns:
        Mean Lorentz factor `<eps>`.
    """
    p_val = float(p)
    if not np.isfinite(p_val):
        raise ValueError("p must be finite.")
    lo = float(_as_ge_one("eps_min", eps_min)[0])
    hi = float(_as_positive("eps_max", eps_max)[0])
    if hi <= lo:
        raise ValueError("eps_max must exceed eps_min.")
    if cutoff == "hard":
        return float(power_law_mean(lo, hi, p_val))
    if cutoff == "exponential":
        num = _exp_cutoff_pl_moment(p_val, lo, hi, power_shift=1.0, n_quad=n_quad)
        den = _exp_cutoff_pl_moment(p_val, lo, hi, power_shift=0.0, n_quad=n_quad)
        if den <= 0.0 or not np.isfinite(num / den):
            raise ValueError("Degenerate normalization in exponential power-law mean.")
        return float(num / den)
    raise ValueError("cutoff must be 'hard' or 'exponential'.")


def mass_density_from_lepton_density(
    n_e: ArrayLike,
    eta_e: ArrayLike,
    *,
    allow_subunity_eta: bool = False,
) -> float | FloatArray:
    """Mass density `rho = n_p m_p + n_e m_e = n_e (m_p / eta_e + m_e)` in g/cm^3.

    Args:
        n_e: Lepton (electron + positron) number density in cm^-3 (`> 0`).
        eta_e: Pair-to-proton number ratio `n_e / n_p`.
        allow_subunity_eta: Permit `0 < eta_e < 1` for unphysical sweeps.

    Returns:
        Rest-mass density `rho` in g/cm^3.
    """
    ne_arr, s_ne = _as_positive("n_e", n_e)
    eta_arr, s_eta = _as_eta(eta_e, allow_subunity_eta=allow_subunity_eta)
    rho = ne_arr * (M_P_CGS / eta_arr + M_E_CGS)
    return float(rho) if (s_ne and s_eta) else np.asarray(rho, dtype=np.float64)


def specific_enthalpy(
    eta_e: ArrayLike,
    eps_e_mean: ArrayLike,
    eps_p_mean: ArrayLike = 1.0,
    *,
    gamma_e: float = 4.0 / 3.0,
    gamma_p: float = 5.0 / 3.0,
    allow_subunity_eta: bool = False,
) -> float | FloatArray:
    """Dimensionless gas specific enthalpy `h = (Gamma_e U_e + Gamma_p U_p) / (rho c^2)`.

    Implements Eq. (17) / `eq: h specific enthalpy versus eta` of Kantzas et al. (2023):

        h = [Gamma_e (<eps_e> - 1) + Gamma_p (<eps_p> - 1) * (m_p/m_e) / eta_e]
            / [1 + (m_p/m_e) / eta_e]

    Args:
        eta_e: Pair-to-proton ratio `n_e / n_p` (`>= 1` by default).
        eps_e_mean: Mean lepton Lorentz factor `<eps_e>` (`>= 1`).
        eps_p_mean: Mean proton Lorentz factor `<eps_p>` (`>= 1`; `1.0` for cold protons).
        gamma_e: Lepton adiabatic index (default `4/3`).
        gamma_p: Proton adiabatic index (default `5/3`).
        allow_subunity_eta: Permit `0 < eta_e < 1` for unphysical sweeps.

    Returns:
        Dimensionless specific enthalpy `h >= 0`.
    """
    eta_arr, s_eta = _as_eta(eta_e, allow_subunity_eta=allow_subunity_eta)
    ge_arr, s_ge = _as_ge_one("eps_e_mean", eps_e_mean)
    gp_arr, s_gp = _as_ge_one("eps_p_mean", eps_p_mean)
    ge_ad = float(_as_positive("gamma_e", gamma_e)[0])
    gp_ad = float(_as_positive("gamma_p", gamma_p)[0])
    if ge_ad <= 1.0 or gp_ad <= 1.0:
        raise ValueError("Adiabatic indices gamma_e and gamma_p must exceed 1.")
    mass_ratio = MP_ME_RATIO / eta_arr
    num = ge_ad * (ge_arr - 1.0) + gp_ad * (gp_arr - 1.0) * mass_ratio
    h = num / (1.0 + mass_ratio)
    return float(h) if (s_eta and s_ge and s_gp) else np.asarray(h, dtype=np.float64)


def cold_magnetization(b_field: ArrayLike, rho: ArrayLike) -> float | FloatArray:
    """Cold plasma magnetization `sigma_c = B^2 / (4 pi rho c^2)`.

    Args:
        b_field: Comoving magnetic field strength in G (`>= 0`).
        rho: Rest-mass density in g/cm^3 (`> 0`).

    Returns:
        Dimensionless cold magnetization `sigma_c >= 0`.
    """
    b_arr, s_b = _as_non_negative("b_field", b_field)
    rho_arr, s_r = _as_positive("rho", rho)
    sig_c = b_arr**2 / (4.0 * np.pi * rho_arr * C_CGS**2)
    return float(sig_c) if (s_b and s_r) else np.asarray(sig_c, dtype=np.float64)


def hot_magnetization(b_field: ArrayLike, rho: ArrayLike, h: ArrayLike) -> float | FloatArray:
    """Hot plasma magnetization `sigma = B^2 / [4 pi rho c^2 (1 + h)]`.

    Args:
        b_field: Comoving magnetic field strength in G (`>= 0`).
        rho: Rest-mass density in g/cm^3 (`> 0`).
        h: Dimensionless specific enthalpy (`>= 0`).

    Returns:
        Dimensionless hot magnetization `sigma >= 0`.
    """
    b_arr, s_b = _as_non_negative("b_field", b_field)
    rho_arr, s_r = _as_positive("rho", rho)
    h_arr, s_h = _as_non_negative("h", h)
    sig = b_arr**2 / (4.0 * np.pi * rho_arr * C_CGS**2 * (1.0 + h_arr))
    return float(sig) if (s_b and s_r and s_h) else np.asarray(sig, dtype=np.float64)


def bernoulli_mu(
    gamma: ArrayLike,
    sigma: ArrayLike,
    h: ArrayLike,
    *,
    convention: str = "multiplicative",
) -> float | FloatArray:
    """Normalized relativistic Bernoulli energy-to-mass flux ratio `mu`.

    Supports both algebraically equivalent conventions when `sigma_c = (1 + h) sigma`:
    - `convention="multiplicative"`: `mu = gamma * (1 + sigma) * (1 + h)` for
      hot magnetization `sigma = B^2 / [4 pi rho c^2 (1 + h)]`.
    - `convention="additive"`: `mu = gamma * (sigma + h + 1)` for cold
      magnetization `sigma_c = B^2 / (4 pi rho c^2)`.

    Args:
        gamma: Bulk jet Lorentz factor (`>= 1`).
        sigma: Magnetization parameter (`>= 0`).
        h: Specific enthalpy (`>= 0`).
        convention: `"multiplicative"` or `"additive"`.

    Returns:
        Normalized total energy flux `mu`.
    """
    g_arr, s_g = _as_ge_one("gamma", gamma)
    sig_arr, s_s = _as_non_negative("sigma", sigma)
    h_arr, s_h = _as_non_negative("h", h)
    if convention == "multiplicative":
        mu = g_arr * (1.0 + sig_arr) * (1.0 + h_arr)
    elif convention == "additive":
        mu = g_arr * (sig_arr + h_arr + 1.0)
    else:
        raise ValueError("convention must be 'multiplicative' or 'additive'.")
    return float(mu) if (s_g and s_s and s_h) else np.asarray(mu, dtype=np.float64)


def critical_proton_enthalpy(
    eta_e: ArrayLike,
    eps_e_mean: ArrayLike,
    *,
    gamma_e: float = 4.0 / 3.0,
    allow_subunity_eta: bool = False,
) -> float | FloatArray:
    """Critical specific enthalpy `h_crit` required for non-thermal proton acceleration.

    Above `h > h_crit`, the gas specific enthalpy exceeds the leptonic enthalpy
    contribution, leaving positive energy `U_p > 0` available for protons:

        h_crit = Gamma_e (<eps_e> - 1) / [1 + (m_p / m_e) / eta_e].

    Args:
        eta_e: Pair-to-proton ratio `n_e / n_p` (`>= 1` by default).
        eps_e_mean: Mean lepton Lorentz factor `<eps_e>` (`>= 1`).
        gamma_e: Lepton adiabatic index (default `4/3`).
        allow_subunity_eta: Permit `0 < eta_e < 1` if explicitly requested.

    Returns:
        Critical specific enthalpy `h_crit >= 0`.
    """
    eta_arr, s_eta = _as_eta(eta_e, allow_subunity_eta=allow_subunity_eta)
    ge_arr, s_ge = _as_ge_one("eps_e_mean", eps_e_mean)
    ge_ad = float(_as_positive("gamma_e", gamma_e)[0])
    if ge_ad <= 1.0:
        raise ValueError("gamma_e must exceed 1.")
    h_crit = ge_ad * (ge_arr - 1.0) / (1.0 + MP_ME_RATIO / eta_arr)
    return float(h_crit) if (s_eta and s_ge) else np.asarray(h_crit, dtype=np.float64)


def proton_energy_density(
    h: ArrayLike,
    rho: ArrayLike,
    u_e: ArrayLike,
    *,
    gamma_e: float = 4.0 / 3.0,
    gamma_p: float = 5.0 / 3.0,
    floor_zero: bool = True,
) -> float | FloatArray:
    """Proton internal energy density `U_p = (h rho c^2 - Gamma_e U_e) / Gamma_p`.

    Args:
        h: Total gas specific enthalpy (`>= 0`).
        rho: Rest-mass density in g/cm^3 (`> 0`).
        u_e: Lepton internal energy density in erg/cm^3 (`>= 0`).
        gamma_e: Lepton adiabatic index (default `4/3`).
        gamma_p: Proton adiabatic index (default `5/3`).
        floor_zero: If True (default), return `0.0` where `h rho c^2 <= Gamma_e U_e`
            (below the `h_crit` threshold). If False, return the signed deficit.

    Returns:
        Non-thermal proton energy density `U_p` in erg/cm^3.
    """
    h_arr, s_h = _as_non_negative("h", h)
    rho_arr, s_r = _as_positive("rho", rho)
    ue_arr, s_u = _as_non_negative("u_e", u_e)
    ge_ad = float(_as_positive("gamma_e", gamma_e)[0])
    gp_ad = float(_as_positive("gamma_p", gamma_p)[0])
    if ge_ad <= 1.0 or gp_ad <= 1.0:
        raise ValueError("Adiabatic indices gamma_e and gamma_p must exceed 1.")
    u_p = (h_arr * rho_arr * C_CGS**2 - ge_ad * ue_arr) / gp_ad
    if floor_zero:
        u_p = np.maximum(u_p, 0.0)
    return float(u_p) if (s_h and s_r and s_u) else np.asarray(u_p, dtype=np.float64)


def proton_power_fraction(
    h: ArrayLike,
    eta_e: ArrayLike,
    eps_e_mean: ArrayLike,
    mu: ArrayLike,
    *,
    gamma_e: float = 4.0 / 3.0,
    enforce_bernoulli: bool = False,
    allow_subunity_eta: bool = False,
) -> float | FloatArray:
    """Normalized proton specific enthalpy `(Gamma_p U_p / (rho c^2)) / mu`.

    Matches the quantity plotted in Figs. 10 and E1 of Kantzas et al. (2023):

        (Gamma_p U_p / (rho c^2)) / mu = max(0, h - h_crit) / mu.

    Note that this quantity is the comoving proton specific enthalpy divided by
    the lab-frame Bernoulli invariant `mu`; the physical lab-frame proton
    enthalpy flux fraction is larger by `gamma` and is provided by
    `proton_enthalpy_flux_fraction`.

    Args:
        h: Total gas specific enthalpy (`>= 0`).
        eta_e: Pair-to-proton ratio `n_e / n_p`.
        eps_e_mean: Mean lepton Lorentz factor `<eps_e>` (`>= 1`).
        mu: Normalized total jet energy flux (`> 0`).
        gamma_e: Lepton adiabatic index (default `4/3`).
        enforce_bernoulli: If True, validate Bernoulli admissibility `mu >= 1 + h`
            (since `gamma >= 1` and `sigma >= 0`), guaranteeing values `< 1`.
        allow_subunity_eta: Permit `0 < eta_e < 1` if explicitly requested.

    Returns:
        Dimensionless normalized proton specific enthalpy `>= 0`.
    """
    h_arr, s_h = _as_non_negative("h", h)
    mu_arr, s_m = _as_positive("mu", mu)
    if enforce_bernoulli and np.any(mu_arr < 1.0 + h_arr - 1.0e-12):
        raise ValueError("Bernoulli admissibility requires mu >= 1 + h (gamma >= 1, sigma >= 0).")
    h_crit = critical_proton_enthalpy(
        eta_e, eps_e_mean, gamma_e=gamma_e, allow_subunity_eta=allow_subunity_eta
    )
    hc_arr = np.asarray(h_crit, dtype=np.float64)
    frac = np.maximum(h_arr - hc_arr, 0.0) / mu_arr
    is_scalar = s_h and s_m and hc_arr.ndim == 0
    return float(frac) if is_scalar else np.asarray(frac, dtype=np.float64)


def proton_enthalpy_flux_fraction(
    h: ArrayLike,
    eta_e: ArrayLike,
    eps_e_mean: ArrayLike,
    gamma: ArrayLike,
    sigma: ArrayLike,
    *,
    gamma_e: float = 4.0 / 3.0,
    convention: str = "additive",
    allow_subunity_eta: bool = False,
) -> float | FloatArray:
    """Physical lab-frame proton enthalpy flux fraction `gamma * max(0, h - h_crit) / mu`.

    Because `mu = gamma * (sigma + h + 1)` (additive) or `gamma * (1 + sigma) * (1 + h)`
    (multiplicative) satisfies `mu > gamma * h` whenever `gamma >= 1, sigma >= 0`,
    this physical energy-flux fraction is strictly bounded in `[0, 1)`.

    Args:
        h: Total gas specific enthalpy (`>= 0`).
        eta_e: Pair-to-proton ratio `n_e / n_p`.
        eps_e_mean: Mean lepton Lorentz factor `<eps_e>` (`>= 1`).
        gamma: Bulk Lorentz factor (`>= 1`).
        sigma: Magnetization (`>= 0`).
        gamma_e: Lepton adiabatic index (default `4/3`).
        convention: Bernoulli convention (`"additive"` or `"multiplicative"`).
        allow_subunity_eta: Permit `0 < eta_e < 1` if explicitly requested.

    Returns:
        Lab-frame proton enthalpy flux fraction strictly in `[0, 1)`.
    """
    h_arr, s_h = _as_non_negative("h", h)
    g_arr, s_g = _as_ge_one("gamma", gamma)
    mu_val = np.asarray(bernoulli_mu(g_arr, sigma, h_arr, convention=convention), dtype=np.float64)
    hc_arr = np.asarray(
        critical_proton_enthalpy(
            eta_e, eps_e_mean, gamma_e=gamma_e, allow_subunity_eta=allow_subunity_eta
        ),
        dtype=np.float64,
    )
    frac = g_arr * np.maximum(h_arr - hc_arr, 0.0) / mu_val
    is_scalar = s_h and s_g and mu_val.ndim == 0 and hc_arr.ndim == 0
    return float(frac) if is_scalar else np.asarray(frac, dtype=np.float64)


def proton_powerlaw_number_integral(
    p: float,
    eps_min: float,
    eps_max: float,
    *,
    cutoff: str = "exponential",
    n_quad: int = 128,
) -> float:
    """Dimensionless number-density integral `int eps^-p * cutoff(eps) d eps`.

    Args:
        p: Proton spectral index (`dn_p/deps ~ eps^-p`).
        eps_min: Minimum proton Lorentz factor (`>= 1`).
        eps_max: Cutoff or maximum proton Lorentz factor (`> eps_min`).
        cutoff: `"exponential"` (default) or `"hard"`.
        n_quad: Quadrature order per sub-interval for `"exponential"`.

    Returns:
        Dimensionless number integral `> 0`.
    """
    p_val = float(p)
    if not np.isfinite(p_val):
        raise ValueError("p must be finite.")
    lo = float(_as_ge_one("eps_min", eps_min)[0])
    hi = float(_as_positive("eps_max", eps_max)[0])
    if hi <= lo:
        raise ValueError("eps_max must exceed eps_min.")
    if cutoff == "exponential":
        return float(_exp_cutoff_pl_moment(p_val, lo, hi, power_shift=0.0, n_quad=n_quad))
    if cutoff == "hard":
        log_r = np.log(hi / lo)
        g = 1.0 - p_val
        if abs(g * log_r) < 1.0e-12:
            return float(lo**g * log_r)
        return float(lo**g * np.expm1(g * log_r) / g)
    raise ValueError("cutoff must be 'exponential' or 'hard'.")


def proton_powerlaw_integral(
    p: float,
    eps_min: float,
    eps_max: float,
    *,
    cutoff: str = "exponential",
    kinetic: bool = False,
    n_quad: int = 128,
) -> float:
    """Dimensionless energy-density integral for a power-law proton spectrum.

    Computes `I = int eps^-p * w(eps) * cutoff(eps) d eps`, where `w(eps) = eps`
    when `kinetic=False` (matching Eq. `K_p` in Kantzas et al. 2023) or
    `w(eps) = eps - 1` when `kinetic=True` (cancellation-free kinetic energy
    density using `expm1(ln eps)`).

    Args:
        p: Proton spectral index (`dn_p/deps ~ eps^-p`).
        eps_min: Minimum proton Lorentz factor (`>= 1`).
        eps_max: Cutoff or maximum proton Lorentz factor (`> eps_min`).
        cutoff: `"exponential"` (default, integrated over `[eps_min, inf)`) or
            `"hard"` (integrated over `[eps_min, eps_max]`).
        kinetic: If True, integrate `(eps - 1)` instead of `eps`.
        n_quad: Quadrature order per sub-interval for `"exponential"`.

    Returns:
        Dimensionless integral value `> 0`.
    """
    p_val = float(p)
    if not np.isfinite(p_val):
        raise ValueError("p must be finite.")
    lo = float(_as_ge_one("eps_min", eps_min)[0])
    hi = float(_as_positive("eps_max", eps_max)[0])
    if hi <= lo:
        raise ValueError("eps_max must exceed eps_min.")
    if cutoff == "exponential":
        if kinetic:
            return float(
                _exp_cutoff_pl_moment(
                    p_val, lo, hi, power_shift=1.0, kinetic_minus_one=True, n_quad=n_quad
                )
            )
        return float(_exp_cutoff_pl_moment(p_val, lo, hi, power_shift=1.0, n_quad=n_quad))
    if cutoff == "hard":
        mean = power_law_mean(lo, hi, p_val)
        i_num = proton_powerlaw_number_integral(p_val, lo, hi, cutoff="hard")
        return float(i_num * (mean - 1.0 if kinetic else mean))
    raise ValueError("cutoff must be 'exponential' or 'hard'.")


def proton_powerlaw_normalization(
    u_p: ArrayLike,
    p: float,
    eps_min: float,
    eps_max: float,
    *,
    cutoff: str = "exponential",
    kinetic: bool = False,
    n_quad: int = 128,
) -> float | FloatArray:
    """Normalization `K_p` of `dn_p/deps = K_p eps^-p exp(-eps / eps_max)` in cm^-3.

    Solves `K_p = U_p / (m_p c^2 * I)`, where `I` is returned by
    `proton_powerlaw_integral`.

    Args:
        u_p: Non-thermal proton energy density in erg/cm^3 (`>= 0`).
        p: Proton power-law spectral index.
        eps_min: Minimum proton Lorentz factor (`>= 1`).
        eps_max: Cutoff proton Lorentz factor (`> eps_min`).
        cutoff: `"exponential"` (default) or `"hard"`.
        kinetic: If True, normalize against kinetic energy `(eps - 1) m_p c^2`.
        n_quad: Quadrature order per sub-interval.

    Returns:
        Proton spectrum normalization `K_p` in cm^-3.
    """
    up_arr, is_scalar = _as_non_negative("u_p", u_p)
    integral = proton_powerlaw_integral(
        p, eps_min, eps_max, cutoff=cutoff, kinetic=kinetic, n_quad=n_quad
    )
    k_p = up_arr / (MP_C2_ERG * integral)
    return float(k_p) if is_scalar else np.asarray(k_p, dtype=np.float64)


def solve_consistent_proton_powerlaw(
    u_p: float,
    n_p_total: float,
    p: float,
    eps_max: float,
    *,
    eps_min_floor: float = 1.0,
    max_nt_fraction: float = 0.5,
    n_quad: int = 128,
) -> ConsistentProtonSolution:
    """Jointly solve for `K_p` and `eps_min` conserving both proton number and kinetic energy.

    Given available non-thermal proton kinetic energy density `u_p` and total local
    proton density `n_p_total`, constructs an exponentially cut-off power law
    `dn_p/deps = K_p eps^-p exp(-eps / eps_max)` on `[eps_min, inf)` satisfying:
    1. Exact kinetic internal energy `K_p m_p c^2 int (eps - 1) eps^-p e^(-eps/eps_max) deps = u_p`.
    2. Particle number admissibility `0 <= n_p_nt <= max_nt_fraction * n_p_total`,
       leaving `n_p_cold = n_p_total - n_p_nt >= (1 - max_nt_fraction) * n_p_total`
       cold target protons available for `pp` collisions.

    If accelerating at `eps_min = eps_min_floor` already satisfies
    `n_p_nt <= max_nt_fraction * n_p_total`, `eps_min` stays at `eps_min_floor`.
    Otherwise, raises `eps_min` monotonically via `scipy.optimize.brentq` so the
    allowed fraction `max_nt_fraction * n_p_total` absorbs `u_p` exactly. If even
    `eps_min -> 0.99 * eps_max` cannot absorb `u_p` within `max_nt_fraction * n_p_total`,
    returns `feasible=False` without silently violating conservation.

    Args:
        u_p: Target non-thermal proton kinetic energy density in erg/cm^3 (`>= 0`).
        n_p_total: Total local proton number density in cm^-3 (`> 0`).
        p: Proton spectral index (`dn_p/deps ~ eps^-p`).
        eps_max: Exponential cutoff Lorentz factor (`> eps_min_floor`).
        eps_min_floor: Lower bound on injection Lorentz factor (`>= 1.0`).
        max_nt_fraction: Maximum fraction of local protons accelerated (`0 < f <= 1`).
        n_quad: Quadrature order per sub-interval.

    Returns:
        `ConsistentProtonSolution` with exact number and energy accounting.
    """
    up_val = float(_as_non_negative("u_p", u_p)[0])
    np_val = float(_as_positive("n_p_total", n_p_total)[0])
    lo = float(_as_ge_one("eps_min_floor", eps_min_floor)[0])
    hi = float(_as_positive("eps_max", eps_max)[0])
    fmax = float(_as_positive("max_nt_fraction", max_nt_fraction)[0])
    if fmax > 1.0:
        raise ValueError("max_nt_fraction must lie in (0, 1].")
    if hi <= lo:
        raise ValueError("eps_max must exceed eps_min_floor.")

    if up_val == 0.0:
        return ConsistentProtonSolution(
            feasible=True,
            k_p=0.0,
            eps_min=lo,
            n_p_nt=0.0,
            n_p_cold=np_val,
            nt_fraction=0.0,
            mean_kinetic_eps=0.0,
        )

    def _mean_kin(emin: float) -> tuple[float, float, float]:
        i_kin = proton_powerlaw_integral(
            p, emin, hi, cutoff="exponential", kinetic=True, n_quad=n_quad
        )
        i_num = proton_powerlaw_number_integral(p, emin, hi, cutoff="exponential", n_quad=n_quad)
        return i_kin / i_num, i_kin, i_num

    mk_lo, ik_lo, in_lo = _mean_kin(lo)
    n_nt_lo = up_val / (MP_C2_ERG * mk_lo)
    n_cap = fmax * np_val
    if n_nt_lo <= n_cap:
        k_p = up_val / (MP_C2_ERG * ik_lo)
        return ConsistentProtonSolution(
            feasible=True,
            k_p=float(k_p),
            eps_min=lo,
            n_p_nt=float(n_nt_lo),
            n_p_cold=float(np_val - n_nt_lo),
            nt_fraction=float(n_nt_lo / np_val),
            mean_kinetic_eps=float(mk_lo),
        )

    # Need higher mean kinetic energy <eps - 1>_req = u_p / (n_cap * m_p c^2)
    req_mk = up_val / (n_cap * MP_C2_ERG)
    hi_search = lo + 0.99 * (hi - lo)
    if not (lo < hi_search < hi):
        return ConsistentProtonSolution(
            feasible=False,
            k_p=0.0,
            eps_min=lo,
            n_p_nt=0.0,
            n_p_cold=np_val,
            nt_fraction=0.0,
            mean_kinetic_eps=float(mk_lo),
        )
    mk_hi, _, _ = _mean_kin(hi_search)
    if req_mk > mk_hi:
        return ConsistentProtonSolution(
            feasible=False,
            k_p=0.0,
            eps_min=hi_search,
            n_p_nt=0.0,
            n_p_cold=np_val,
            nt_fraction=0.0,
            mean_kinetic_eps=float(mk_hi),
        )

    # Monotone root in log(eps_min) for rapid, high-precision convergence
    def _residual(log_emin: float) -> float:
        mk, _, _ = _mean_kin(float(np.exp(log_emin)))
        return mk - req_mk

    log_sol = float(brentq(_residual, np.log(lo), np.log(hi_search), xtol=1.0e-12, rtol=1.0e-12))
    emin_sol = float(np.exp(log_sol))
    mk_sol, ik_sol, in_sol = _mean_kin(emin_sol)
    k_p = up_val / (MP_C2_ERG * ik_sol)
    n_nt = k_p * in_sol
    return ConsistentProtonSolution(
        feasible=True,
        k_p=float(k_p),
        eps_min=emin_sol,
        n_p_nt=float(n_nt),
        n_p_cold=float(max(np_val - n_nt, 0.0)),
        nt_fraction=float(n_nt / np_val),
        mean_kinetic_eps=float(mk_sol),
    )


def lateral_escape_max_lorentz(
    b_field: ArrayLike,
    radius_cm: ArrayLike,
    *,
    f_sc: float = 0.1,
    mass_g: float = M_P_CGS,
) -> float | FloatArray:
    """Maximum Lorentz factor set by balancing acceleration and lateral escape.

    Equates `t_acc = 4 eps m c^2 / (3 f_sc e c B)` to `t_esc = r / c`, yielding:

        eps_max = (3 / 4) * f_sc * e * B * r / (m c^2).

    Args:
        b_field: Comoving magnetic field strength in G (`> 0`).
        radius_cm: Jet cross-sectional radius in cm (`> 0`).
        f_sc: Dimensionless acceleration efficiency (`0 < f_sc <= 1`).
        mass_g: Particle mass in grams (defaults to proton mass `M_P_CGS`).

    Returns:
        Maximum Lorentz factor `eps_max` (not artificially clipped at 1).
    """
    b_arr, s_b = _as_positive("b_field", b_field)
    r_arr, s_r = _as_positive("radius_cm", radius_cm)
    f_val = float(_as_positive("f_sc", f_sc)[0])
    if f_val > 1.0:
        raise ValueError("f_sc must satisfy 0 < f_sc <= 1.")
    m_val = float(_as_positive("mass_g", mass_g)[0])
    eps_max = 0.75 * f_val * E_CHARGE_ESU * b_arr * r_arr / (m_val * C_CGS**2)
    return float(eps_max) if (s_b and s_r) else np.asarray(eps_max, dtype=np.float64)
