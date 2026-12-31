"""Reconnection-powered black-hole coronae: geometry, fields, proton injection, calorimetry.

Implements the magnetospheric-reconnection corona of Karavola et al. (2025, arXiv:2410.12638,
Sect. 2-3) as used by Sanchez Zaballa et al. (2026, arXiv:2612.39446, Eqs. 1-3):

    B       = [L_X / (eta_X c beta_rec R^2)]^(1/2),       R = R_tilde G M / c^2
    L_p     = (eta_p / eta_X) L_X,                        L_nu,max = (3/8) L_p
    q(E_p)  ~ E_p^-1 (E_p <= E_br),  E_p^-s_p (E_p > E_br),   E_br = sigma_p m_p c^2

Units and conventions
---------------------
- Gaussian cgs throughout (erg, cm, s, G); names ending in `_gev` / `_kev` are explicit exceptions.
- `E_p = gamma_p m_p c^2` is the TOTAL proton energy, and `q(E) = dN/(dt dE)` [erg^-1 s^-1].
- `L_X` is the broadband 0.1-100 keV luminosity unless a band is named, and `lambda_x_edd` is
  `L_X / L_Edd` with that broadband luminosity (not the bolometric or 2-10 keV Eddington ratio).
- The target X-ray energy density is `u_X = density_factor * L_X / (R^2 c)`. `density_factor = 1`
  is the convention implied by Karavola et al. Eq. 3.3 and hence by their calorimetric limit; a
  free-streaming shell would have 1/(4 pi), so photohadronic optical depths carry this O(10)
  geometric freedom.
"""

from __future__ import annotations

import math

import astropy.constants as const
import numpy as np
from numpy.typing import ArrayLike, NDArray

from astrolab.leptonic_radiation import C_CGS, KEV_TO_ERG, M_E_ERG, SIGMA_T_CM2

FloatArray = NDArray[np.float64]

M_P_ERG: float = float((const.m_p * const.c**2).cgs.value)
G_M_SUN_CGS: float = float((const.G * const.M_sun).cgs.value)
L_EDD_PER_MSUN: float = 1.26e38  # erg s^-1 per solar mass (BASS DR2 convention)

SIGMA_PG_EFF_CM2: float = 70.0e-30  # effective (inelasticity-weighted) p-gamma cross section
EPS_THRESHOLD_MEC2: float = 390.0  # p-gamma threshold in the proton rest frame / (m_e c^2)


def _positive(name: str, value: ArrayLike) -> FloatArray:
    arr = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must be finite and positive.")
    return arr


def _log_power_integral(lo: ArrayLike, hi: ArrayLike, index: float) -> FloatArray:
    """int_lo^hi x^index dx, continuous through index = -1."""
    lo_arr, hi_arr = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    k = index + 1.0
    log_ratio = np.log(hi_arr / lo_arr)
    if abs(k) < 1e-12:
        return log_ratio
    return lo_arr**k * np.expm1(k * log_ratio) / k


def gravitational_radius_cm(m_bh_msun: ArrayLike) -> FloatArray:
    """r_g = G M / c^2 in cm."""
    return G_M_SUN_CGS * _positive("m_bh_msun", m_bh_msun) / C_CGS**2


def eddington_luminosity(m_bh_msun: ArrayLike) -> FloatArray:
    """L_Edd = 1.26e38 (M / M_sun) erg s^-1."""
    return L_EDD_PER_MSUN * _positive("m_bh_msun", m_bh_msun)


def band_luminosity_ratio(
    broad_kev: tuple[float, float] = (0.1, 100.0),
    narrow_kev: tuple[float, float] = (2.0, 10.0),
    photon_index: float = 2.0,
) -> float:
    """L(broad) / L(narrow) for dN/dE ~ E^-photon_index; ln(1000)/ln(5) = 4.29203 by default."""
    index = 1.0 - photon_index
    broad = _log_power_integral(broad_kev[0], broad_kev[1], index)
    return float(broad / _log_power_integral(narrow_kev[0], narrow_kev[1], index))


def reconnection_magnetic_field(
    l_x: ArrayLike, radius_cm: ArrayLike, eta_x: float = 0.5, beta_rec: float = 0.1
) -> FloatArray:
    """Upstream reconnecting field B = [L_X / (eta_X c beta_rec R^2)]^(1/2) in G."""
    l_arr, r_arr = _positive("l_x", l_x), _positive("radius_cm", radius_cm)
    return np.sqrt(l_arr / (eta_x * C_CGS * beta_rec)) / r_arr


def xray_compactness(l_x: ArrayLike, radius_cm: ArrayLike) -> FloatArray:
    """Dimensionless compactness l_X = sigma_T L_X / (4 pi R m_e c^3)."""
    l_arr, r_arr = _positive("l_x", l_x), _positive("radius_cm", radius_cm)
    return SIGMA_T_CM2 * l_arr / (4.0 * np.pi * r_arr * M_E_ERG * C_CGS)


def powerlaw_photon_density(
    energy_erg: ArrayLike,
    l_x: float,
    radius_cm: float,
    photon_index: float = 2.0,
    band_kev: tuple[float, float] = (0.1, 100.0),
    density_factor: float = 1.0,
) -> FloatArray:
    """Coronal X-ray photon density n_X(E) [cm^-3 erg^-1], zero outside `band_kev`.

    Normalised so that int E n_X dE = density_factor * L_X / (R^2 c) over the band.
    """
    energy = _positive("energy_erg", energy_erg)
    lo, hi = band_kev[0] * KEV_TO_ERG, band_kev[1] * KEV_TO_ERG
    u_x = density_factor * l_x / (radius_cm**2 * C_CGS)
    norm = u_x / float(_log_power_integral(lo, hi, 1.0 - photon_index))
    inside = (energy >= lo * (1.0 - 1e-12)) & (energy <= hi * (1.0 + 1e-12))
    return np.where(inside, norm * energy**-photon_index, 0.0)


def broken_powerlaw_injection(
    energy_erg: ArrayLike,
    l_p: float,
    e_break_erg: float,
    s_p: float,
    e_max_erg: float,
    e_min_erg: float = M_P_ERG,
) -> FloatArray:
    """Reconnection proton injection q(E) = dN/(dt dE) [erg^-1 s^-1].

    q ~ E^-1 on [e_min, e_break] and E^-s_p on (e_break, e_max], continuous at the break, zero
    outside, and normalised analytically so that int E q dE = l_p exactly.
    """
    if not 0.0 < e_min_erg < e_break_erg < e_max_erg:
        raise ValueError("Require 0 < e_min_erg < e_break_erg < e_max_erg.")
    energy = _positive("energy_erg", energy_erg)
    below = e_break_erg * (e_break_erg - e_min_erg)
    above = e_break_erg**2 * float(_log_power_integral(1.0, e_max_erg / e_break_erg, 1.0 - s_p))
    x = energy / e_break_erg
    shape = np.where(x <= 1.0, 1.0 / x, x**-s_p)
    inside = (energy >= e_min_erg * (1.0 - 1e-12)) & (energy <= e_max_erg * (1.0 + 1e-12))
    return np.where(inside, l_p * shape / (below + above), 0.0)


def threshold_proton_energy_erg(eps_min_kev: float = 0.1) -> float:
    """E_p,* = eps_r m_p m_e c^4 / (2 eps_X,min): threshold on the softest photons (~930 TeV)."""
    return EPS_THRESHOLD_MEC2 * M_P_ERG * M_E_ERG / (2.0 * eps_min_kev * KEV_TO_ERG)


def karavola_optical_depth(
    e_p_erg: ArrayLike, l_x: ArrayLike, radius_cm: ArrayLike, eps_min_kev: float = 0.1
) -> FloatArray:
    """Analytic p-gamma depth t_pg^-1 R / c for s_X = 2 (Karavola et al. 2025, Eq. 3.3)."""
    e_eff = np.minimum(_positive("e_p_erg", e_p_erg), threshold_proton_energy_erg(eps_min_kev))
    compact = _positive("l_x", l_x) / (_positive("radius_cm", radius_cm) * M_E_ERG * C_CGS)
    prefactor = 4.0 * SIGMA_PG_EFF_CM2 / (9.0 * math.log(10.0) * EPS_THRESHOLD_MEC2)
    return prefactor * compact * e_eff / M_P_ERG


def critical_eddington_ratio(
    sigma_p: ArrayLike, coefficient: float = 2800.0, floor: float = 2.8e-3
) -> FloatArray:
    """lambda_Edd,crit = max(2800 / sigma_p, 2.8e-3) as adopted by arXiv:2612.39446 (4.4.1)."""
    return np.maximum(coefficient / _positive("sigma_p", sigma_p), floor)


def critical_eddington_ratio_karavola(
    sigma_p: ArrayLike, r_tilde: float = 3.0, eps_min_kev: float = 0.1
) -> FloatArray:
    """Unrounded Karavola et al. Eq. 3.7: lambda_X,Edd at which Eq. 3.3 equals 1 at the peak."""
    e_break = _positive("sigma_p", sigma_p) * M_P_ERG
    depth_at_eddington = karavola_optical_depth(
        e_break, L_EDD_PER_MSUN, r_tilde * gravitational_radius_cm(1.0), eps_min_kev
    )
    return 1.0 / depth_at_eddington


def log10_minimum_calorimetric_sigma(
    lambda_x_edd: ArrayLike, coefficient: float = 2800.0, floor: float = 2.8e-3
) -> FloatArray:
    """log10 of the smallest sigma_p with lambda_x_edd >= lambda_crit; +inf below the floor."""
    lam = _positive("lambda_x_edd", lambda_x_edd)
    return np.where(lam >= floor, np.log10(coefficient / lam), np.inf)


def maximum_muon_neutrino_flux(
    l_x: ArrayLike, d_l_cm: ArrayLike, eta_ratio: float = 0.2
) -> FloatArray:
    """F_numu,max = (1/3) (3/8) (eta_p/eta_X) L_X / (4 pi d_L^2) in erg cm^-2 s^-1."""
    l_nu_max = 0.375 * eta_ratio * _positive("l_x", l_x)
    return l_nu_max / (3.0 * 4.0 * np.pi * _positive("d_l_cm", d_l_cm) ** 2)
