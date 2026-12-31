"""Photohadronic (p-gamma) interaction rates, meson synchrotron cooling, and neutrino emission.

Provides self-consistent, single-zone photomeson production and secondary pion/muon radiative
cooling primitives for magnetized relativistic sources (AGN coronae, jets, GRBs):

- General isotropic target-field photomeson loss rate t_pg^-1(E_p) (Atoyan & Dermer 2003
  two-zone Delta-resonance + multi-pion inelasticity-weighted cross section).
- Bethe-Heitler pair-production proton cooling rate t_BH^-1(E_p) (Chodorowski, Zdziarski &
  Sikora 1992 parameterization).
- Exact relativistic synchrotron cooling timescales for protons, charged pions, and muons,
  and decay-vs-synchrotron survival fractions producing high-energy neutrino cutoffs.
- Source-frame all-flavor differential neutrino luminosity dN_nu/(dt dE_nu) and Earth-frame
  muon-neutrino number flux Phi_{nu_mu + nubar_mu}(E_obs) with explicit (1 + z)^2 / (4 pi d_L^2)
  redshift transport and 1:1:1 flavor mixing.

Units and conventions
---------------------
- Gaussian cgs throughout (erg, cm, s, G).
- `e_p_erg`, `e_nu_erg`, `eps_erg` are TOTAL particle energies in erg.
- Source-frame differential emission rates are `dN/(dt dE)` in `erg^-1 s^-1`.
- Earth-frame differential fluxes are `dN/(dt dA dE)` in `erg^-1 cm^-2 s^-1` (or explicitly
  converted to `TeV^-1 cm^-2 s^-1` when named `_tev`).
"""

from __future__ import annotations

import math

import astropy.constants as const
import numpy as np
from numpy.typing import ArrayLike, NDArray

from astrolab.coronal_reconnection import M_P_ERG
from astrolab.leptonic_radiation import C_CGS, M_E_ERG, SIGMA_T_CM2

FloatArray = NDArray[np.float64]

MEV_TO_ERG: float = 1.602176634e-6
GEV_TO_ERG: float = 1.602176634e-3
TEV_TO_ERG: float = 1.602176634

# Charged pion & muon rest energies (PDG 2024) and proper lifetimes
M_PI_ERG: float = 139.57039 * MEV_TO_ERG
M_MU_ERG: float = 105.6583755 * MEV_TO_ERG
TAU_PI_S: float = 2.6033e-8
TAU_MU_S: float = 2.1969811e-6

# Photomeson threshold & two-band Atoyan & Dermer (2003) / Mucke et al. (2000) cross-section
# weighted by mean inelasticity (sigma * kappa_pg) in the proton rest frame (erg)
EPS_PG_TH_ERG: float = 145.0 * MEV_TO_ERG
EPS_PG_DELTA_LO_ERG: float = 200.0 * MEV_TO_ERG
EPS_PG_DELTA_HI_ERG: float = 500.0 * MEV_TO_ERG
SIGMA_KAPPA_DELTA_CM2: float = 68.0e-30  # ~340 ub * 0.2 inelasticity across Delta(1232)
SIGMA_KAPPA_MULTI_CM2: float = 72.0e-30  # ~120 ub * 0.6 inelasticity in multi-pion continuum
EPS_PG_MAX_ERG: float = 1.0e5 * MEV_TO_ERG

# Fine-structure constant and classical electron radius for Bethe-Heitler cooling
ALPHA_FS: float = float(const.alpha.value)
R_E_CM: float = math.sqrt(3.0 * SIGMA_T_CM2 / (8.0 * math.pi))


def _positive(name: str, value: ArrayLike) -> FloatArray:
    arr = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must be finite and positive.")
    return arr


def particle_synchrotron_timescale(
    energy_erg: ArrayLike, b_gauss: ArrayLike, mass_erg: float
) -> FloatArray:
    """Relativistic synchrotron cooling time t_syn = E / |dE/dt| [s] for unit charge particle.

    t_syn = 6 pi (m c^2)^4 / (sigma_T (m_e c^2)^2 c B^2 E).
    """
    e = _positive("energy_erg", energy_erg)
    b = _positive("b_gauss", b_gauss)
    if mass_erg <= 0.0:
        raise ValueError("mass_erg must be positive.")
    pref = 6.0 * math.pi * mass_erg**4 / (SIGMA_T_CM2 * M_E_ERG**2 * C_CGS)
    return pref / (b**2 * e)


def particle_decay_timescale(
    energy_erg: ArrayLike, mass_erg: float, tau_proper_s: float
) -> FloatArray:
    """Lab-frame relativistic decay time t_dec = (E / (m c^2)) * tau_0 [s]."""
    e = _positive("energy_erg", energy_erg)
    if mass_erg <= 0.0 or tau_proper_s <= 0.0:
        raise ValueError("mass_erg and tau_proper_s must be positive.")
    return (e / mass_erg) * tau_proper_s


def critical_meson_synchrotron_energy(
    b_gauss: ArrayLike, mass_erg: float, tau_proper_s: float
) -> FloatArray:
    """Critical energy E_syn [erg] where t_syn(E_syn) == t_dec(E_syn); scales as B^-1."""
    b = _positive("b_gauss", b_gauss)
    pref = math.sqrt(
        6.0 * math.pi * mass_erg**5 / (SIGMA_T_CM2 * M_E_ERG**2 * C_CGS * tau_proper_s)
    )
    return pref / b


def meson_cooling_factor(
    energy_erg: ArrayLike,
    b_gauss: ArrayLike,
    mass_erg: float,
    tau_proper_s: float,
    mode: str = "branching",
) -> FloatArray:
    """Decay-before-synchrotron-cooling survival factor in (0, 1].

    Parameters
    ----------
    mode : {"branching", "exp_survival"}
        - "branching": steady-state branching ratio 1 / (1 + t_dec / t_syn) = 1 / (1 + (E/E_syn)^2).
        - "exp_survival": 1 - exp(-t_syn / t_dec) (Kashti & Waxman 2005 single-particle limit).
    """
    e = _positive("energy_erg", energy_erg)
    e_crit = critical_meson_synchrotron_energy(b_gauss, mass_erg, tau_proper_s)
    ratio_sq = (e / e_crit) ** 2
    if mode == "branching":
        return 1.0 / (1.0 + ratio_sq)
    if mode == "exp_survival":
        return -np.expm1(-1.0 / np.maximum(ratio_sq, 1e-300))
    raise ValueError(f"Unknown meson cooling mode: {mode!r}")


def neutrino_meson_cooling_suppression(
    e_nu_erg: ArrayLike, b_gauss: ArrayLike, mode: str = "branching"
) -> FloatArray:
    """All-flavor neutrino suppression from charged pion & muon synchrotron cooling.

    In pi^+- -> mu^+- + nu_mu followed by mu^+- -> e^+- + nu_e + nu_mu (3 neutrinos total):
      - 1/3 comes directly from pion decay (E_pi ~ 4 E_nu), suppressed by f_pi(4 E_nu);
      - 2/3 comes from muon decay (E_mu ~ 3 E_nu), suppressed by f_pi(4 E_nu) * f_mu(3 E_nu).
    """
    e_nu = _positive("e_nu_erg", e_nu_erg)
    f_pi = meson_cooling_factor(4.0 * e_nu, b_gauss, M_PI_ERG, TAU_PI_S, mode=mode)
    f_mu = meson_cooling_factor(3.0 * e_nu, b_gauss, M_MU_ERG, TAU_MU_S, mode=mode)
    return f_pi * (1.0 + 2.0 * f_mu) / 3.0


def _sigma_kappa_pg(eps_bar_erg: FloatArray) -> FloatArray:
    """Inelasticity-weighted p-gamma cross section sigma(eps_bar)*kappa(eps_bar) [cm^2]."""
    out = np.zeros_like(eps_bar_erg, dtype=float)
    # Smooth turn-on from 145 MeV threshold to Delta(1232) band [200, 500] MeV
    ramp = (eps_bar_erg >= EPS_PG_TH_ERG) & (eps_bar_erg < EPS_PG_DELTA_LO_ERG)
    out[ramp] = (
        SIGMA_KAPPA_DELTA_CM2
        * (eps_bar_erg[ramp] - EPS_PG_TH_ERG)
        / (EPS_PG_DELTA_LO_ERG - EPS_PG_TH_ERG)
    )
    delta = (eps_bar_erg >= EPS_PG_DELTA_LO_ERG) & (eps_bar_erg < EPS_PG_DELTA_HI_ERG)
    out[delta] = SIGMA_KAPPA_DELTA_CM2
    multi = eps_bar_erg >= EPS_PG_DELTA_HI_ERG
    out[multi] = SIGMA_KAPPA_MULTI_CM2
    return out


def photomeson_loss_rate(
    e_p_erg: ArrayLike,
    eps_target_erg: ArrayLike,
    n_target_per_cm3_erg: ArrayLike,
    n_bar: int = 160,
) -> FloatArray:
    """Isotropic photomeson proton energy-loss rate t_pg^-1(E_p) [s^-1].

    Evaluates:
        t_pg^-1(gamma_p) = (c / (2 gamma_p^2)) int_{eps_th}^inf d(eps_bar)
                           sigma(eps_bar) kappa(eps_bar) eps_bar
                           int_{eps_bar/(2 gamma_p)}^inf d(eps) n(eps) / eps^2.
    """
    e_p = _positive("e_p_erg", e_p_erg)
    eps = _positive("eps_target_erg", eps_target_erg)
    n_ph = np.asarray(n_target_per_cm3_erg, dtype=float)
    if eps.ndim != 1 or n_ph.shape != eps.shape:
        raise ValueError(
            "eps_target_erg and n_target_per_cm3_erg must be 1D arrays of equal shape."
        )
    if np.any(n_ph < 0.0) or not np.all(np.isfinite(n_ph)):
        raise ValueError("n_target_per_cm3_erg must be finite and non-negative.")

    # Cumulative integral I(eps_min) = int_{eps_min}^{eps_max} n(eps)/eps^2 d(eps)
    integrand = n_ph / eps**2
    trap_seg = 0.5 * (integrand[:-1] + integrand[1:]) * np.diff(eps)
    cum_from_top = np.empty_like(eps)
    cum_from_top[-1] = 0.0
    cum_from_top[:-1] = np.cumsum(trap_seg[::-1])[::-1]

    # Integration grid in proton-rest-frame photon energy eps_bar
    eps_bar_max = max(EPS_PG_MAX_ERG, float(2.0 * np.max(e_p / M_P_ERG) * eps[-1]))
    eps_bar = np.geomspace(EPS_PG_TH_ERG, eps_bar_max, n_bar)
    sk_weight = _sigma_kappa_pg(eps_bar) * eps_bar

    gamma_p = e_p / M_P_ERG
    flat_gamma = np.atleast_1d(gamma_p)
    eps_min_mat = eps_bar[None, :] / (2.0 * flat_gamma[:, None])
    # Interpolate I(eps_min): constant below eps[0], zero above eps[-1]
    inner = np.interp(eps_min_mat, eps, cum_from_top, left=cum_from_top[0], right=0.0)
    outer = np.trapezoid(sk_weight[None, :] * inner, eps_bar, axis=1)
    rate = (C_CGS / (2.0 * flat_gamma**2)) * outer
    return rate.reshape(np.shape(e_p))


def _phi_bh_chodorowski(k: FloatArray) -> FloatArray:
    """Chodorowski, Zdziarski & Sikora (1992, ApJ 400, 181) Eq. 3.12 dimensionless BH function."""
    out = np.zeros_like(k, dtype=float)
    low = (k > 2.0) & (k < 25.0)
    if np.any(low):
        t = k[low] - 2.0
        out[low] = (
            (math.pi / 12.0)
            * t**4
            / (1.0 + 0.8048 * t + 0.1459 * t**2 + 1.137e-3 * t**3 - 3.879e-6 * t**4)
        )
    high = k >= 25.0
    if np.any(high):
        kh = k[high]
        lnk = np.log(kh)
        num = kh * (-86.07 + 50.96 * lnk - 14.45 * lnk**2 + (8.0 / 3.0) * lnk**3)
        den = 1.0 - (2.910 / kh + 78.35 / kh**2 + 1837.0 / kh**3)
        out[high] = np.maximum(num / den, 0.0)
    return out


def bethe_heitler_loss_rate(
    e_p_erg: ArrayLike,
    eps_target_erg: ArrayLike,
    n_target_per_cm3_erg: ArrayLike,
    n_k: int = 160,
) -> FloatArray:
    """Isotropic Bethe-Heitler (p + gamma -> p + e+ e-) proton energy-loss rate t_BH^-1 [s^-1].

    Uses Chodorowski, Zdziarski & Sikora (1992) Eq. 2.2 / 3.12:
        t_BH^-1(gamma_p) = (alpha r_e^2 c m_e / (m_p gamma_p^2))
                           * int_2^inf dk [phi_BH(k) / k^2] * int_{k m_e c^2/(2 gamma_p)}^inf
                             n(eps) / eps^2 d(eps)  (Wait: exact form uses integral over eps).
    Exact standard formula (Chodorowski+1992 Eq. 2.4):
        t_BH^-1(gamma_p) = (alpha r_e^2 c m_e c^2 / (m_p c^2 gamma_p^2)) * (m_e c^2)
                           * int_0^inf d(eps) n(eps) / eps^2 * phi_BH(2 gamma_p eps / (m_e c^2))
    Wait: phi_BH(k) = int_2^k (k' ...), so the single integral over target photons IS exact!
    """
    e_p = _positive("e_p_erg", e_p_erg)
    eps = _positive("eps_target_erg", eps_target_erg)
    n_ph = np.asarray(n_target_per_cm3_erg, dtype=float)
    if eps.ndim != 1 or n_ph.shape != eps.shape:
        raise ValueError(
            "eps_target_erg and n_target_per_cm3_erg must be 1D arrays of equal shape."
        )

    gamma_p = np.atleast_1d(e_p / M_P_ERG)
    # Dimensionless target photon energy x = eps / (m_e c^2), k = 2 gamma_p x
    x_grid = eps / M_E_ERG
    # Chodorowski+1992 Eq. 2.4 (n(x) dx = n(eps) d(eps), x = eps/(m_e c^2)):
    # t_BH^-1 = (alpha r_e^2 c / (2 gamma_p^2))(m_e/m_p) * int dx [n(x)/x^2] phi(2 gamma_p x)
    #         = (alpha r_e^2 c / (2 gamma_p^2))(m_e/m_p)(m_e c^2)^2 int d(eps) [n/eps^2] phi(k).
    k_mat = 2.0 * gamma_p[:, None] * x_grid[None, :]
    phi_mat = _phi_bh_chodorowski(k_mat)
    pref = 0.5 * ALPHA_FS * R_E_CM**2 * C_CGS * (M_E_ERG / M_P_ERG) * (M_E_ERG**2)
    integrand = phi_mat * (n_ph / eps**2)[None, :]
    rate = (pref / gamma_p**2) * np.trapezoid(integrand, eps, axis=1)
    return rate.reshape(np.shape(e_p))


def photomeson_efficiency(
    rate_pg: ArrayLike,
    t_esc_s: float,
    rate_bh: ArrayLike | None = None,
    rate_syn_p: ArrayLike | None = None,
    mode: str = "competing",
) -> FloatArray:
    """Fraction f_pg(E_p) in [0, 1] of injected proton power channeled into photomeson losses.

    Parameters
    ----------
    mode : {"competing", "karavola_analytic"}
        - "competing": t_pg^-1 / (t_pg^-1 + t_BH^-1 + t_p,syn^-1 + t_esc^-1).
        - "karavola_analytic": min(1, t_pg^-1 * t_esc).
    """
    r_pg = np.asarray(rate_pg, dtype=float)
    if t_esc_s <= 0.0:
        raise ValueError("t_esc_s must be positive.")
    if mode == "karavola_analytic":
        return np.minimum(1.0, r_pg * t_esc_s)
    if mode == "competing":
        total = r_pg + (1.0 / t_esc_s)
        if rate_bh is not None:
            total = total + np.asarray(rate_bh, dtype=float)
        if rate_syn_p is not None:
            total = total + np.asarray(rate_syn_p, dtype=float)
        return np.where(total > 0.0, r_pg / total, 0.0)
    raise ValueError(f"Unknown efficiency mode: {mode!r}")


def coronal_all_flavor_neutrino_rate(
    e_nu_erg: ArrayLike,
    q_p_at_20enu: ArrayLike,
    f_pg_at_20enu: ArrayLike,
    b_gauss: float | None = None,
    meson_cooling: bool = True,
    cooling_mode: str = "branching",
    neutrino_energy_fraction: float = 0.375,
    ep_per_enu: float = 20.0,
) -> FloatArray:
    """Source-frame all-flavor differential neutrino emission rate dN_nu/(dt dE_nu) [erg^-1 s^-1].

    Uses the standard delta-function p-gamma energy mapping E_p = ep_per_enu * E_nu:
        E_nu^2 dN_nu/(dt dE_nu) = (3/8) * f_pg(E_p) * [E_p^2 q_p(E_p)] * S_meson(E_nu, B),
    so that without meson cooling:
        int E_nu (dN_nu/(dt dE_nu)) dE_nu = (3/8) int f_pg(E_p) E_p q_p(E_p) dE_p <= (3/8) L_p.
    """
    e_nu = _positive("e_nu_erg", e_nu_erg)
    q_p = np.asarray(q_p_at_20enu, dtype=float)
    f_pg = np.asarray(f_pg_at_20enu, dtype=float)
    # E_nu^2 dN/dE_nu = (3/8) f_pg E_p^2 q_p => dN/dE_nu = (3/8) * ep_per_enu^2 * f_pg * q_p
    rate = neutrino_energy_fraction * (ep_per_enu**2) * f_pg * q_p
    if meson_cooling:
        if b_gauss is None:
            raise ValueError("b_gauss must be provided when meson_cooling=True.")
        rate = rate * neutrino_meson_cooling_suppression(e_nu, b_gauss, mode=cooling_mode)
    return rate


def source_rate_to_earth_flux(
    e_obs_erg: ArrayLike,
    e_src_grid_erg: ArrayLike,
    rate_src_per_erg_s: ArrayLike,
    d_l_cm: float,
    redshift: float,
    flavor_fraction: float = 1.0 / 3.0,
) -> FloatArray:
    """Convert source-frame dN/(dt dE_src) [erg^-1 s^-1] to Earth-frame dN/(dt dA dE_obs).

    Applies exact cosmological number-flux transport:
        Phi(E_obs) = flavor_fraction * (1+z)^2 / (4 pi d_L^2) * dN/(dt dE_src)|_{(1+z)E_obs},
    preserving bolometric energy flux int E_obs Phi dE_obs = flavor_fraction * L / (4 pi d_L^2).
    """
    e_obs = _positive("e_obs_erg", e_obs_erg)
    e_src = _positive("e_src_grid_erg", e_src_grid_erg)
    r_src = np.asarray(rate_src_per_erg_s, dtype=float)
    if d_l_cm <= 0.0 or redshift < 0.0:
        raise ValueError("Require d_l_cm > 0 and redshift >= 0.")
    e_eval = (1.0 + redshift) * e_obs
    # Log-log interpolation where positive, linear fallback where zero
    log_e_src = np.log(e_src)
    log_e_eval = np.log(e_eval)
    pos = r_src > 0.0
    if np.count_nonzero(pos) >= 2:
        interp_rate = np.zeros_like(e_eval, dtype=float)
        in_range = (e_eval >= e_src[pos][0]) & (e_eval <= e_src[pos][-1])
        interp_rate[in_range] = np.exp(
            np.interp(log_e_eval[in_range], log_e_src[pos], np.log(r_src[pos]))
        )
    else:
        interp_rate = np.interp(e_eval, e_src, r_src, left=0.0, right=0.0)
    geom = flavor_fraction * (1.0 + redshift) ** 2 / (4.0 * math.pi * d_l_cm**2)
    return geom * interp_rate
