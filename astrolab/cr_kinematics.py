"""Relativistic cosmic-ray nuclear kinematics and source-spectrum primitives.

Conventions (apply to every public function in this module):

* ``p`` is the momentum **per nucleon** in GeV/c; a nucleus of mass number ``A``
  carries total momentum ``A p``.
* Every nucleon is given the same rest energy ``m_n c^2`` (default: proton mass);
  nuclear binding energy is ignored, so ``E_tot = A sqrt(p^2 + m_n^2)`` and the
  kinetic energy per nucleus is ``T = A T_n``.
* Energies are in GeV, rigidities in GV, and ``c = 1`` in these numerical units.
* Differential densities are per unit momentum per nucleon, ``dN/dp``
  [(GeV/c)^-1], or per unit energy per nucleus, ``dN/dE`` [GeV^-1].
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

M_PROTON_GEV = 0.93827208816
"""Proton rest energy m_p c^2 in GeV (CODATA 2018)."""
GEV_TO_ERG = 1.602176634e-3
"""1 GeV in erg (exact SI definition of the electronvolt)."""
C_CGS = 2.99792458e10
"""Speed of light in cm s^-1 (exact)."""
KPC_TO_CM = 3.085677581491367e21
"""1 kpc in cm (IAU 2015 parsec)."""
MB_TO_CM2 = 1.0e-27
"""1 millibarn in cm^2."""
SECONDS_PER_MYR = 3.15576e13
"""1 Myr (Julian years) in seconds."""

FloatArray = NDArray[np.float64]


def _positive(name: str, value: ArrayLike) -> FloatArray:
    """Return ``value`` as float64 after checking it is finite and strictly positive."""
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must be finite and strictly positive.")
    return arr


def _non_negative(name: str, value: ArrayLike) -> FloatArray:
    """Return ``value`` as float64 after checking it is finite and non-negative."""
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError(f"{name} must be finite and non-negative.")
    return arr


def kinetic_energy_per_nucleon(p_gev_c: ArrayLike, m_n_gev: float = M_PROTON_GEV) -> FloatArray:
    """Kinetic energy per nucleon ``T_n = sqrt(p^2 + m^2) - m`` [GeV].

    Evaluated as ``p^2 / (sqrt(p^2 + m^2) + m)`` to avoid cancellation at ``p << m``.
    """
    p = _non_negative("p_gev_c", p_gev_c)
    m = float(_positive("m_n_gev", m_n_gev))
    return p * p / (np.sqrt(p * p + m * m) + m)


def total_energy_nucleus(
    p_gev_c: ArrayLike, mass_number: float, m_n_gev: float = M_PROTON_GEV
) -> FloatArray:
    """Total energy of a nucleus ``E_tot = A sqrt(p^2 + m_n^2)`` [GeV]."""
    p = _non_negative("p_gev_c", p_gev_c)
    a = float(_positive("mass_number", mass_number))
    m = float(_positive("m_n_gev", m_n_gev))
    return a * np.sqrt(p * p + m * m)


def momentum_per_nucleon_from_kinetic(
    t_n_gev: ArrayLike, m_n_gev: float = M_PROTON_GEV
) -> FloatArray:
    """Momentum per nucleon ``p = sqrt(T_n (T_n + 2 m))`` [GeV/c] from ``T_n`` [GeV]."""
    t = _non_negative("t_n_gev", t_n_gev)
    m = float(_positive("m_n_gev", m_n_gev))
    return np.sqrt(t * (t + 2.0 * m))


def momentum_per_nucleon_from_total_energy(
    e_tot_gev: ArrayLike, mass_number: float, m_n_gev: float = M_PROTON_GEV
) -> FloatArray:
    """Momentum per nucleon [GeV/c] from the total energy of a nucleus [GeV].

    Raises ``ValueError`` if ``E_tot < A m_n`` (below the rest energy).
    """
    e = _positive("e_tot_gev", e_tot_gev)
    a = float(_positive("mass_number", mass_number))
    m = float(_positive("m_n_gev", m_n_gev))
    e_n = e / a
    if np.any(e_n < m):
        raise ValueError("e_tot_gev must be at least the rest energy A * m_n_gev.")
    return np.sqrt((e_n - m) * (e_n + m))


def rigidity_gv(p_gev_c: ArrayLike, mass_number: float, charge: float) -> FloatArray:
    """Magnetic rigidity ``rho = A p c / (Z e)`` [GV] of a fully ionized nucleus."""
    p = _non_negative("p_gev_c", p_gev_c)
    a = float(_positive("mass_number", mass_number))
    z = float(_positive("charge", charge))
    return a * p / z


def beta_from_momentum(p_gev_c: ArrayLike, m_n_gev: float = M_PROTON_GEV) -> FloatArray:
    """Velocity ``beta = v / c = p / sqrt(p^2 + m^2)``, shared by all nucleons of a nucleus."""
    p = _non_negative("p_gev_c", p_gev_c)
    m = float(_positive("m_n_gev", m_n_gev))
    return p / np.sqrt(p * p + m * m)


def convert_density_dp_to_de(
    n_p: ArrayLike,
    p_gev_c: ArrayLike,
    mass_number: float,
    m_n_gev: float = M_PROTON_GEV,
) -> FloatArray:
    """Convert ``dN/dp`` [per GeV/c per nucleon] into ``dN/dE`` [per GeV per nucleus].

    Both total and kinetic energy per nucleus satisfy ``dE/dp = A beta`` (c = 1), so
    ``dN/dE = (dN/dp) / (A beta)``.  ``n_p`` may carry extra leading axes as long as its
    last axis broadcasts against ``p_gev_c``.
    """
    n = _non_negative("n_p", n_p)
    p = _positive("p_gev_c", p_gev_c)
    a = float(_positive("mass_number", mass_number))
    return n / (a * beta_from_momentum(p, m_n_gev))


def rigidity_cutoff_power_law(
    p_gev_c: ArrayLike,
    mass_number: float,
    charge: float,
    index: float,
    p_max_proton_gev_c: float,
) -> FloatArray:
    """Unnormalized injection shape ``(A p)^-q exp[-A p / (Z p_max)]`` per unit ``p``.

    ``p_max_proton_gev_c`` is the cutoff momentum of a single proton, so the cutoff of a
    nucleus sits at the common rigidity ``p_max / e``.  Evaluated in log space so that the
    exponential tail underflows cleanly to zero instead of producing ``0 * inf``.
    """
    p = _positive("p_gev_c", p_gev_c)
    a = float(_positive("mass_number", mass_number))
    z = float(_positive("charge", charge))
    q = float(np.asarray(index, dtype=np.float64))
    if not np.isfinite(q):
        raise ValueError("index must be finite.")
    p_max = float(_positive("p_max_proton_gev_c", p_max_proton_gev_c))
    total_p = a * p
    return np.exp(-q * np.log(total_p) - total_p / (z * p_max))


def _power_integral(x_min: float, x_max: float, exponent: float) -> float:
    """``int_{x_min}^{x_max} x^(-exponent) dx``, continuous through ``exponent = 1``."""
    log_ratio = np.log(x_max / x_min)
    g = 1.0 - exponent
    if abs(g * log_ratio) < 1e-12:
        return float(x_min**g * log_ratio)
    return float(x_min**g * np.expm1(g * log_ratio) / g)


def power_law_mean(x_min: float, x_max: float, alpha: float) -> float:
    """Mean ``<x>`` of a truncated power law ``phi(x) ~ x^-alpha`` on ``[x_min, x_max]``.

    Analytic for every finite ``alpha``.  The logarithmic limits (``alpha = 1`` in the
    denominator, ``alpha = 2`` in the numerator, where the integral is ``ln(x_max/x_min)``)
    are handled by one ``expm1`` expression that is continuous through them.  Units follow
    ``x``.
    """
    lo = float(_positive("x_min", x_min))
    hi = float(_positive("x_max", x_max))
    a = float(alpha)
    if not hi > lo:
        raise ValueError("x_max must exceed x_min.")
    if not np.isfinite(a):
        raise ValueError("alpha must be finite.")
    return _power_integral(lo, hi, a - 1.0) / _power_integral(lo, hi, a)
