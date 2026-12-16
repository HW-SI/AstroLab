"""Relativistic jet axial kinematics and GRMHD-calibrated baryonic mass loading.

General-purpose 1D axial solver for magnetized black-hole jets with finite
specific enthalpy and external wind mass entrainment:

- Parabolic-to-conical jet geometry (`gamma(z)`, opening angle `theta = 0.15/gamma`,
  cross-sectional radius `r(z)`, particle conservation `n(z)`, mass density `rho(z)`).
- Steady-state magnetically accelerated jet solver enforcing exact
  multiplicative Bernoulli conservation `mu = gamma * (1 + sigma) * (1 + h)`,
  including fixed-point resolution of the post-acceleration `(sigma, gamma, r)`
  coupling (`B ~ z^-1`, `sigma ~ rho^-1 (1+h)^-1 z^-2`).
- GRMHD-calibrated baryonic mass-loading parameterization based on model B10
  of Chatterjee et al. (2019) and Kantzas et al. (2023): polynomial profiles
  for `sigma`, `gamma`, `h`, and `mu` across the entrainment zone
  `z_diss -> z_load_end = 100 z_diss`, density enhancement `f_rho = 10`,
  post-loading constant-`mu` re-acceleration, grid-independent continuous
  Appendix C artificial mass-loss guard (`constrain_h`), and the Discussion
  magnetic-to-particle heating parameterization (`f_heat`).

Unit conventions
----------------
Axial distances `z_rg` and radii `r_rg` are expressed in gravitational radii
`r_g = G M_BH / c^2`; physical CGS quantities (`r_cm`, `n_e_cm3`, `n_p_cm3`,
`rho_g_cm3`, `b_g`) are computed when `m_bh_msun` and `l_jet_erg_s` are
supplied. Dimensionless energy flux components (`gamma`, `sigma`, `h`, `mu`)
are frame-normalized scalars along the jet axis.

Failure boundaries
------------------
Grid points must be strictly positive, finite, and increasing with `z_rg[0] >= z0_rg`.
All scalar parameters are validated for finiteness and physical domain (`gamma0 > 1`
for finite mass flux, `0 < theta < pi / 2`, `z_acc_rg > z0_rg`,
`z_load_end_rg > z_diss_rg > z0_rg`, `gamma_acc >= gamma0`, `f_rho >= 1`, and
`0 <= f_heat < 1`). The raw B10 polynomials are calibrated on
`x = log10(z / z_diss) in [0, 2]` and exhibit a documented discontinuity at
`x = 2` when joined directly to the raw `x > 2` linear log-fits; callers choose
explicitly between `continuous_post_loading=True` (`C^0` value-matched power-law
continuation, matching Figs. 6 and 9) and `continuous_post_loading=False`
(raw B10 fits, matching the printed equations). Because B10 prescribes `rho`,
`sigma`, `gamma`, and `h` empirically without a closed external-wind energy
equation, `MassLoadedJetProfile` reports `mass_flux_ratio = f_rho(z)` and
`energy_flux_ratio = f_rho(z) * mu(z) / mu_0` explicitly.

References
----------
- Kantzas, Markoff, Lucchini, Ceccobello & Chatterjee (2023), MNRAS 520, 6017
- Chatterjee, Liska, Tchekhovskoy & Markoff (2019), MNRAS 490, 2200
- Lucchini et al. (2019), MNRAS 482, 4798; Lucchini et al. (2022), MNRAS 517, 5853
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from astrolab.jet_synchrotron import beta_from_gamma
from astrolab.jet_thermodynamics import (
    C_CGS,
    M_E_CGS,
    M_P_CGS,
    bernoulli_mu,
    gravitational_radius_cm,
    mass_density_from_lepton_density,
)

FloatArray = NDArray[np.float64]

__all__ = [
    "GAMMA_SOUND_REL",
    "SteadyJetProfile",
    "MassLoadedJetProfile",
    "steady_jet_lorentz_pre_acc",
    "jet_opening_angle",
    "jet_radius_rg",
    "base_lepton_density",
    "solve_steady_jet_profile",
    "b10_polynomial_profiles",
    "b10_post_loading_extrapolation",
    "b10_mu_polynomial",
    "b10_mu_running_min",
    "mass_loading_density_boost",
    "solve_mass_loaded_jet_profile",
]

# Relativistic sound speed beta_s = 0.43 -> gamma_0 = (1 - 0.43^2)^(-1/2)
GAMMA_SOUND_REL: float = float(1.0 / np.sqrt(1.0 - 0.43**2))

# GRMHD model B10 polynomial coefficients (highest power first for np.polyval)
# Eqs. (20)-(22) and Eq. (C1) of Kantzas et al. (2023), domain x = log10(z / z_diss) in [0, 2]
_B10_LOG10_SIGMA_COEFFS = np.array([0.621, -3.005, 4.599, -2.502, 0.242, 0.563])
_B10_LOG10_GAMMA_COEFFS = np.array([-0.276, 1.412, -2.207, 0.853, 0.257, -0.075, 0.394])
_B10_LOG10_H_COEFFS = np.array([0.467, -1.903, 1.100, 2.482, -1.171, -1.826])
_B10_LOG10_MU_COEFFS = np.array([0.2231, -0.7242, 0.4546, 0.104, -0.09267, 1.031])

# Exact real stationary points of _B10_LOG10_MU_COEFFS inside (0, 2)
_MU_DERIV_ROOTS = np.roots(np.polyder(_B10_LOG10_MU_COEFFS))
_B10_MU_CRIT_X: FloatArray = np.sort(
    np.real(
        _MU_DERIV_ROOTS[
            (np.abs(np.imag(_MU_DERIV_ROOTS)) < 1.0e-10)
            & (np.real(_MU_DERIV_ROOTS) > 0.0)
            & (np.real(_MU_DERIV_ROOTS) < 2.0)
        ]
    )
).astype(np.float64)
_B10_MU_CRIT_VAL: FloatArray = np.polyval(_B10_LOG10_MU_COEFFS, _B10_MU_CRIT_X).astype(np.float64)

# Post-loading linear log-fits for x > 2 (Eqs. 23-24 of Kantzas et al. 2023)
_B10_POST_SIGMA_SLOPE: float = -0.097
_B10_POST_SIGMA_INTERCEPT: float = -0.178
_B10_POST_H_SLOPE: float = -0.245
_B10_POST_H_INTERCEPT: float = -0.576


@dataclass(frozen=True)
class SteadyJetProfile:
    """Axial profile of a steady-state magnetically accelerated jet.

    Attributes:
        z_rg: Axial grid in gravitational radii `r_g`.
        gamma: Bulk Lorentz factor along the jet.
        beta: Bulk speed `v / c`.
        theta_rad: Half-opening angle `theta = coeff / gamma` in radians.
        r_rg: Cross-sectional radius in `r_g`.
        sigma: Hot magnetization `B^2 / [4 pi rho c^2 (1 + h)]`.
        h: Specific enthalpy along the jet.
        mu: Conserved multiplicative Bernoulli invariant `gamma (1 + sigma) (1 + h)`.
        rho_over_rho0: Normalized mass density `rho(z) / rho_0`.
        n_e_cm3: Lepton number density in cm^-3 (if `m_bh_msun` & `l_jet_erg_s` given).
        n_p_cm3: Proton number density in cm^-3 (if physical normalization given).
        rho_g_cm3: Rest-mass density in g/cm^3 (if physical normalization given).
        b_g: Comoving magnetic field in G (if physical normalization given).
        r_cm: Cross-sectional radius in cm (if physical normalization given).
    """

    z_rg: FloatArray
    gamma: FloatArray
    beta: FloatArray
    theta_rad: FloatArray
    r_rg: FloatArray
    sigma: FloatArray
    h: FloatArray
    mu: FloatArray
    rho_over_rho0: FloatArray
    n_e_cm3: FloatArray | None = None
    n_p_cm3: FloatArray | None = None
    rho_g_cm3: FloatArray | None = None
    b_g: FloatArray | None = None
    r_cm: FloatArray | None = None


@dataclass(frozen=True)
class MassLoadedJetProfile:
    """Axial profile of a GRMHD-calibrated mass-loaded relativistic jet.

    Attributes:
        z_rg: Axial grid in gravitational radii `r_g`.
        gamma: Bulk Lorentz factor along the jet.
        beta: Bulk speed `v / c`.
        theta_rad: Half-opening angle `theta = coeff / gamma` in radians.
        r_rg: Cross-sectional radius in `r_g`.
        sigma: Cold magnetization parameter in the additive Bernoulli convention.
        h: Specific enthalpy along the jet.
        mu: Additive Bernoulli energy flux `gamma * (sigma + h + 1)`.
        eta_e: Local pair-to-proton number ratio `n_e(z) / n_p(z)`.
        density_boost: Mass-loading density enhancement factor `1 -> f_rho`.
        mass_flux_ratio: Cumulative rest-mass flux ratio `Mdot(z) / Mdot_0 = density_boost`.
        energy_flux_ratio: Implied total energy flux ratio `L(z) / L_0 = f_rho(z) * mu(z) / mu_0`.
        rho_over_rho0: Normalized mass density `rho(z) / rho_0` (including entrainment).
        rho_no_loading_over_rho0: Baseline non-loaded `rho(z) / rho_0` on the same grid.
        constrained_mask: Boolean mask where Appendix C `constrain_h` modified `h`.
        n_e_cm3: Lepton number density in cm^-3 (if physical normalization given).
        n_p_cm3: Proton number density in cm^-3 (if physical normalization given).
        rho_g_cm3: Rest-mass density in g/cm^3 (if physical normalization given).
        b_g: Comoving magnetic field in G (if physical normalization given).
        r_cm: Cross-sectional radius in cm (if physical normalization given).
    """

    z_rg: FloatArray
    gamma: FloatArray
    beta: FloatArray
    theta_rad: FloatArray
    r_rg: FloatArray
    sigma: FloatArray
    h: FloatArray
    mu: FloatArray
    eta_e: FloatArray
    density_boost: FloatArray
    mass_flux_ratio: FloatArray
    energy_flux_ratio: FloatArray
    rho_over_rho0: FloatArray
    rho_no_loading_over_rho0: FloatArray
    constrained_mask: NDArray[np.bool_]
    n_e_cm3: FloatArray | None = None
    n_p_cm3: FloatArray | None = None
    rho_g_cm3: FloatArray | None = None
    b_g: FloatArray | None = None
    r_cm: FloatArray | None = None


def _require_finite_scalar(name: str, val: float) -> float:
    f = float(val)
    if not np.isfinite(f):
        raise ValueError(f"{name} must be finite.")
    return f


def _validate_z_grid(z_rg: ArrayLike, z0_rg: float) -> FloatArray:
    _require_finite_scalar("z0_rg", z0_rg)
    z = np.asarray(z_rg, dtype=np.float64)
    if z.ndim != 1 or z.size == 0:
        raise ValueError("z_rg must be a non-empty 1D array.")
    if np.any(~np.isfinite(z)) or np.any(z <= 0.0):
        raise ValueError("z_rg values must be finite and strictly positive.")
    if z.size > 1 and np.any(np.diff(z) <= 0.0):
        raise ValueError("z_rg must be strictly increasing.")
    if z[0] < z0_rg * (1.0 - 1.0e-12):
        raise ValueError("z_rg must satisfy z_rg[0] >= z0_rg.")
    return z


def steady_jet_lorentz_pre_acc(
    z_rg: ArrayLike,
    *,
    z0_rg: float = 6.0,
    z_acc_rg: float = 1000.0,
    gamma0: float = GAMMA_SOUND_REL,
    gamma_acc: float = 3.0,
) -> float | FloatArray:
    """Parabolic-zone bulk Lorentz factor `gamma(z <= z_acc) ~ z^(1/2)`.

    Implements Eq. (1) of Kantzas et al. (2023):

        gamma(z) = gamma_0 + (gamma_acc - gamma_0) * (z^0.5 - z_0^0.5)
                   / (z_acc^0.5 - z_0^0.5).

    Args:
        z_rg: Axial distance(s) in `r_g` (`z0_rg <= z <= z_acc_rg`).
        z0_rg: Jet-base distance in `r_g` (`> 0`).
        z_acc_rg: Acceleration-region distance in `r_g` (`> z0_rg`).
        gamma0: Base bulk Lorentz factor (`>= 1`).
        gamma_acc: Bulk Lorentz factor at `z_acc_rg` (`>= gamma0`).

    Returns:
        Bulk Lorentz factor(s).
    """
    z0 = _require_finite_scalar("z0_rg", z0_rg)
    za = _require_finite_scalar("z_acc_rg", z_acc_rg)
    g0 = _require_finite_scalar("gamma0", gamma0)
    ga = _require_finite_scalar("gamma_acc", gamma_acc)
    z = np.asarray(z_rg, dtype=np.float64)
    is_scalar = z.ndim == 0
    if np.any(~np.isfinite(z)) or np.any(z <= 0.0):
        raise ValueError("z_rg must be finite and positive.")
    if z0 <= 0.0 or za <= z0:
        raise ValueError("Require 0 < z0_rg < z_acc_rg.")
    if g0 < 1.0 or ga < g0:
        raise ValueError("Require 1 <= gamma0 <= gamma_acc.")
    if np.any(z < z0 * (1.0 - 1.0e-12)) or np.any(z > za * (1.0 + 1.0e-12)):
        raise ValueError("z_rg must lie within [z0_rg, z_acc_rg] for pre-acc formula.")
    frac = (np.sqrt(z) - np.sqrt(z0)) / (np.sqrt(za) - np.sqrt(z0))
    gamma = g0 + (ga - g0) * frac
    return float(gamma) if is_scalar else np.asarray(gamma, dtype=np.float64)


def jet_opening_angle(gamma: ArrayLike, *, coeff: float = 0.15) -> float | FloatArray:
    """MOJAVE-calibrated jet half-opening angle `theta = coeff / gamma` in radians.

    Validates `0 < theta < pi / 2` so the cross-sectional cone remains forward-directed
    with `tan(theta) > 0`.

    Args:
        gamma: Bulk Lorentz factor (`>= 1`).
        coeff: Proportionality constant (default `0.15`).

    Returns:
        Half-opening angle in radians (`0 < theta < pi / 2`).
    """
    c_val = _require_finite_scalar("coeff", coeff)
    g = np.asarray(gamma, dtype=np.float64)
    if np.any(~np.isfinite(g)) or np.any(g < 1.0):
        raise ValueError("gamma must be finite and >= 1.")
    if c_val <= 0.0:
        raise ValueError("coeff must be finite and positive.")
    theta = c_val / g
    if np.any(theta >= 0.5 * np.pi - 1.0e-6):
        raise ValueError("Opening angle theta = coeff / gamma must be strictly less than pi / 2.")
    return float(theta) if g.ndim == 0 else np.asarray(theta, dtype=np.float64)


def jet_radius_rg(
    z_rg: ArrayLike,
    gamma: ArrayLike,
    *,
    z0_rg: float = 6.0,
    r0_rg: float = 10.0,
    coeff: float = 0.15,
) -> float | FloatArray:
    """Jet cross-sectional radius `r(z) = r_0 + (z - z_0) * tan(coeff / gamma)` in `r_g`.

    Args:
        z_rg: Axial distance(s) in `r_g` (`>= z0_rg`).
        gamma: Bulk Lorentz factor(s) (`>= 1`).
        z0_rg: Jet base axial distance in `r_g`.
        r0_rg: Jet base radius in `r_g` (`> 0`).
        coeff: Opening-angle proportionality constant (`0.15`).

    Returns:
        Cross-sectional radius in `r_g`.
    """
    z0 = _require_finite_scalar("z0_rg", z0_rg)
    r0 = _require_finite_scalar("r0_rg", r0_rg)
    z = np.asarray(z_rg, dtype=np.float64)
    g = np.asarray(gamma, dtype=np.float64)
    if np.any(~np.isfinite(z)):
        raise ValueError("z_rg must be finite.")
    if r0 <= 0.0 or z0 <= 0.0:
        raise ValueError("r0_rg and z0_rg must be positive.")
    if np.any(z < z0 * (1.0 - 1.0e-12)):
        raise ValueError("z_rg must satisfy z_rg >= z0_rg.")
    theta = jet_opening_angle(g, coeff=coeff)
    r = r0 + np.maximum(z - z0, 0.0) * np.tan(theta)
    return float(r) if (z.ndim == 0 and g.ndim == 0) else np.asarray(r, dtype=np.float64)


def base_lepton_density(
    l_jet_erg_s: float,
    r0_cm: float,
    gamma0: float,
    sigma0: float,
    eta_e: float,
    *,
    h0: float = 0.0,
    convention: str = "cold_base",
) -> float:
    """Lepton number density `n_0` at the jet base from injected twin-jet power `L_jet`.

    Implements Eq. (5) & Eq. (13) of Kantzas et al. (2023):

        L_jet = 2 * beta_0 * gamma_0 * c * pi * r_0^2 * omega_0

    where:
    - `convention="cold_base"`: `omega_0 = rho_0 c^2 (1 + sigma_0)` (exact Eq. 13).
    - `convention="multiplicative"`: `omega_0 = rho_0 c^2 (1 + sigma_0) (1 + h_0)`.
    - `convention="additive"`: `omega_0 = rho_0 c^2 (sigma_0 + h_0 + 1)`.

    Note that Kantzas et al. (2023) Eq. (5) uses a single power of `gamma_0`
    (comoving enthalpy flux convention) rather than the lab-frame `gamma_0^2`.

    Args:
        l_jet_erg_s: Injected twin-jet power in erg/s (`> 0`).
        r0_cm: Jet base cross-sectional radius in cm (`> 0`).
        gamma0: Bulk Lorentz factor at the jet base (`> 1`).
        sigma0: Magnetization at the jet base (`>= 0`).
        eta_e: Pair-to-proton ratio at the jet base (`>= 1`).
        h0: Specific enthalpy at the jet base (`>= 0`).
        convention: Enthalpy factor convention (`"cold_base"`, `"multiplicative"`,
            or `"additive"`).

    Returns:
        Base lepton number density `n_0` in cm^-3.
    """
    lj = _require_finite_scalar("l_jet_erg_s", l_jet_erg_s)
    r0 = _require_finite_scalar("r0_cm", r0_cm)
    g0 = _require_finite_scalar("gamma0", gamma0)
    s0 = _require_finite_scalar("sigma0", sigma0)
    eta = _require_finite_scalar("eta_e", eta_e)
    h_base = _require_finite_scalar("h0", h0)
    if lj <= 0.0 or r0 <= 0.0 or g0 <= 1.0 or s0 < 0.0 or h_base < 0.0:
        raise ValueError("Invalid jet base parameters for base_lepton_density.")
    if eta < 1.0:
        raise ValueError("eta_e must be >= 1 for charge neutrality.")
    beta0 = float(beta_from_gamma(g0))
    mass_per_lepton = M_P_CGS / eta + M_E_CGS
    if convention == "cold_base":
        enthalpy_factor = 1.0 + s0
    elif convention == "multiplicative":
        enthalpy_factor = (1.0 + s0) * (1.0 + h_base)
    elif convention == "additive":
        enthalpy_factor = s0 + h_base + 1.0
    else:
        raise ValueError("convention must be 'cold_base', 'multiplicative', or 'additive'.")
    denom = 2.0 * beta0 * g0 * C_CGS * np.pi * r0**2 * mass_per_lepton * C_CGS**2 * enthalpy_factor
    return float(lj / denom)


def solve_steady_jet_profile(
    z_rg: ArrayLike,
    *,
    z0_rg: float = 6.0,
    z_acc_rg: float = 1000.0,
    r0_rg: float = 5.0,
    gamma0: float = GAMMA_SOUND_REL,
    gamma_acc: float = 3.0,
    sigma_acc: float = 0.1,
    h0: float = 0.0,
    h_acc: float = 0.0,
    h_post_acc: ArrayLike | None = None,
    opening_coeff: float = 0.15,
    m_bh_msun: float | None = None,
    l_jet_erg_s: float | None = None,
    eta_e: float = 1.0,
    max_iter: int = 80,
    tol: float = 1.0e-12,
) -> SteadyJetProfile:
    """Solve the steady-state magnetized jet profile with finite specific enthalpy.

    Enforces exact multiplicative Bernoulli conservation
    `mu = gamma * (1 + sigma) * (1 + h)` across all `z`:
    - For `z <= z_acc`: `gamma(z)` follows Eq. (1), `h(z) = h0`, and
      `sigma(z) = mu / [gamma(z) * (1 + h0)] - 1`.
    - For `z > z_acc`: `B(z) = B_acc (z / z_acc)^(-1)` implies
      `sigma(z) = sigma_acc * [rho_acc (1 + h_acc)] / [rho(z) (1 + h(z))] * (z / z_acc)^(-2)`
      coupled with `gamma(z) = mu / [(1 + sigma(z)) (1 + h(z))]` and
      `rho(z) ~ (gamma * beta * r^2)^(-1)`. Solved via fixed-point iteration to
      relative accuracy `tol`.

    Args:
        z_rg: Strictly increasing 1D axial grid in `r_g` (`z_rg[0] >= z0_rg`).
        z0_rg: Jet base distance in `r_g`.
        z_acc_rg: Acceleration-region distance in `r_g`.
        r0_rg: Jet base radius in `r_g`.
        gamma0: Bulk Lorentz factor at `z0_rg` (`> 1`).
        gamma_acc: Bulk Lorentz factor at `z_acc_rg` (`>= gamma0`).
        sigma_acc: Hot magnetization at `z_acc_rg` (`>= 0`).
        h0: Pre-acceleration specific enthalpy (`>= 0`).
        h_acc: Specific enthalpy at `z_acc_rg` (`>= 0`).
        h_post_acc: Optional 1D array of `h(z)` values on the `z > z_acc_rg`
            subset (allows reproducing slight downstream enthalpy drift).
        opening_coeff: Opening-angle constant `theta * gamma` (default `0.15`).
        m_bh_msun: Optional BH mass in solar masses for CGS dimensional outputs.
        l_jet_erg_s: Optional twin-jet power in erg/s for CGS dimensional outputs.
        eta_e: Constant pair-to-proton ratio (`>= 1`, used for CGS densities).
        max_iter: Maximum fixed-point iterations for `z > z_acc_rg`.
        tol: Convergence tolerance on `gamma` and `sigma`.

    Returns:
        `SteadyJetProfile` containing all dimensionless and optional CGS arrays.
    """
    z0 = _require_finite_scalar("z0_rg", z0_rg)
    za = _require_finite_scalar("z_acc_rg", z_acc_rg)
    r0 = _require_finite_scalar("r0_rg", r0_rg)
    g0 = _require_finite_scalar("gamma0", gamma0)
    ga = _require_finite_scalar("gamma_acc", gamma_acc)
    sa = _require_finite_scalar("sigma_acc", sigma_acc)
    h_base = _require_finite_scalar("h0", h0)
    h_a = _require_finite_scalar("h_acc", h_acc)
    _require_finite_scalar("opening_coeff", opening_coeff)
    _require_finite_scalar("eta_e", eta_e)

    z = _validate_z_grid(z_rg, z0)
    if za <= z0 or r0 <= 0.0:
        raise ValueError("Require 0 < z0_rg < z_acc_rg and r0_rg > 0.")
    if g0 <= 1.0 or ga < g0 or sa < 0.0 or h_base < 0.0 or h_a < 0.0 or eta_e < 1.0:
        raise ValueError("Invalid steady-jet boundary parameters.")

    mu_const = float(bernoulli_mu(ga, sa, h_a, convention="multiplicative"))
    sigma0_req = mu_const / (g0 * (1.0 + h_base)) - 1.0
    if sigma0_req < 0.0:
        raise ValueError(
            "Inconsistent boundary values: mu = gamma_acc*(1+sigma_acc)*(1+h_acc) "
            "is smaller than gamma0*(1+h0), implying negative sigma_0."
        )

    pre = z <= za
    post = ~pre

    gamma = np.empty_like(z)
    sigma = np.empty_like(z)
    h = np.empty_like(z)

    if np.any(pre):
        gamma[pre] = steady_jet_lorentz_pre_acc(
            z[pre], z0_rg=z0, z_acc_rg=za, gamma0=g0, gamma_acc=ga
        )
        h[pre] = h_base
        sigma[pre] = mu_const / (gamma[pre] * (1.0 + h[pre])) - 1.0
        if np.any(sigma[pre] < -1.0e-12):
            raise ValueError("Negative magnetization encountered before z_acc.")
        sigma[pre] = np.maximum(sigma[pre], 0.0)

    # Exact reference state at z = z_acc
    beta0 = float(beta_from_gamma(g0))
    beta_acc = float(beta_from_gamma(ga))
    r_acc = float(jet_radius_rg(za, ga, z0_rg=z0, r0_rg=r0, coeff=opening_coeff))
    rho_acc_rel = (g0 * beta0 * r0**2) / (ga * beta_acc * r_acc**2)

    if np.any(post):
        z_p = z[post]
        if h_post_acc is None:
            h_p = np.full_like(z_p, h_a)
        else:
            h_p = np.asarray(h_post_acc, dtype=np.float64)
            if h_p.shape != z_p.shape or np.any(~np.isfinite(h_p)) or np.any(h_p < 0.0):
                raise ValueError("h_post_acc must match z[z > z_acc_rg] and be >= 0.")
        h[post] = h_p
        g_p = np.full_like(z_p, ga)
        s_p = np.full_like(z_p, sa)
        converged = False
        for _ in range(max_iter):
            b_p = np.asarray(beta_from_gamma(g_p), dtype=np.float64)
            r_p = np.asarray(
                jet_radius_rg(z_p, g_p, z0_rg=z0, r0_rg=r0, coeff=opening_coeff),
                dtype=np.float64,
            )
            rho_p_rel = (g0 * beta0 * r0**2) / (g_p * b_p * r_p**2)
            s_new = (
                sa * (rho_acc_rel * (1.0 + h_a)) / (rho_p_rel * (1.0 + h_p)) * (z_p / za) ** (-2.0)
            )
            g_new = mu_const / ((1.0 + s_new) * (1.0 + h_p))
            if np.any(g_new <= 1.0):
                raise ValueError(
                    "Post-acceleration enthalpy exceeds Bernoulli budget (gamma <= 1)."
                )
            err = float(
                max(
                    np.max(np.abs(g_new - g_p) / g_p),
                    np.max(np.abs(s_new - s_p) / np.maximum(s_p, 1.0e-30)),
                )
            )
            g_p, s_p = g_new, s_new
            if err < tol:
                converged = True
                break
        if not converged:
            raise RuntimeError(
                "Post-acceleration Bernoulli fixed-point iteration did not converge."
            )
        gamma[post] = g_p
        sigma[post] = s_p

    beta = np.asarray(beta_from_gamma(gamma), dtype=np.float64)
    theta = np.asarray(jet_opening_angle(gamma, coeff=opening_coeff), dtype=np.float64)
    r_rg = np.asarray(
        jet_radius_rg(z, gamma, z0_rg=z0, r0_rg=r0, coeff=opening_coeff),
        dtype=np.float64,
    )
    rho_rel = (g0 * beta0 * r0**2) / (gamma * beta * r_rg**2)
    mu = np.asarray(bernoulli_mu(gamma, sigma, h, convention="multiplicative"), dtype=np.float64)

    n_e_cm3 = n_p_cm3 = rho_g_cm3 = b_g = r_cm = None
    if m_bh_msun is not None and l_jet_erg_s is not None:
        rg_cm = gravitational_radius_cm(m_bh_msun)
        r0_cm = r0 * rg_cm
        r_cm = r_rg * rg_cm
        n0 = base_lepton_density(
            l_jet_erg_s,
            r0_cm,
            g0,
            sigma0_req,
            eta_e,
            h0=h_base,
            convention="multiplicative",
        )
        n_e_cm3 = n0 * rho_rel
        n_p_cm3 = n_e_cm3 / eta_e
        rho_g_cm3 = np.asarray(mass_density_from_lepton_density(n_e_cm3, eta_e), dtype=np.float64)
        b_g = np.sqrt(4.0 * np.pi * rho_g_cm3 * C_CGS**2 * (1.0 + h) * sigma)

    return SteadyJetProfile(
        z_rg=z,
        gamma=gamma,
        beta=beta,
        theta_rad=theta,
        r_rg=r_rg,
        sigma=sigma,
        h=h,
        mu=mu,
        rho_over_rho0=rho_rel,
        n_e_cm3=n_e_cm3,
        n_p_cm3=n_p_cm3,
        rho_g_cm3=rho_g_cm3,
        b_g=b_g,
        r_cm=r_cm,
    )


def b10_polynomial_profiles(x: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Raw GRMHD B10 polynomial profiles `(sigma, gamma, h)` on `x = log10(z / z_diss)`.

    Implements Eqs. (20)-(22) of Kantzas et al. (2023). Note that Eq. (22) in
    the published text prints an inverted domain typo
    `1 <= x <= log10(z_diss / z_load_end)`; the physical calibration domain is
    `0 <= x <= 2`.

    Args:
        x: Dimensionless log-distance `log10(z / z_diss)` in `[0, 2]`.

    Returns:
        Tuple `(sigma, gamma, h)` as float64 arrays.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if np.any(~np.isfinite(x_arr)) or np.any(x_arr < -1.0e-12) or np.any(x_arr > 2.0 + 1.0e-12):
        raise ValueError("B10 polynomials are calibrated on x = log10(z / z_diss) in [0, 2].")
    sig = 10.0 ** np.polyval(_B10_LOG10_SIGMA_COEFFS, x_arr)
    gam = 10.0 ** np.polyval(_B10_LOG10_GAMMA_COEFFS, x_arr)
    h = 10.0 ** np.polyval(_B10_LOG10_H_COEFFS, x_arr)
    return (
        np.asarray(sig, dtype=np.float64),
        np.asarray(gam, dtype=np.float64),
        np.asarray(h, dtype=np.float64),
    )


def b10_mu_polynomial(x: ArrayLike) -> FloatArray:
    """Raw GRMHD B10 normalized energy-flux polynomial `mu(x)` from Appendix C.

    Implements Eq. (C1) of Kantzas et al. (2023) on `x = log10(z / z_diss) in [0, 2]`.

    Args:
        x: Dimensionless log-distance `log10(z / z_diss)` in `[0, 2]`.

    Returns:
        Array of `mu_B10(x)`.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if np.any(~np.isfinite(x_arr)) or np.any(x_arr < -1.0e-12) or np.any(x_arr > 2.0 + 1.0e-12):
        raise ValueError("B10 mu polynomial is calibrated on x in [0, 2].")
    return np.asarray(10.0 ** np.polyval(_B10_LOG10_MU_COEFFS, x_arr), dtype=np.float64)


def b10_mu_running_min(x: ArrayLike) -> FloatArray:
    """Exact grid-independent continuous running minimum of Eq. (C1) `mu_B10` on `[0, x]`.

    Evaluates `min_{t in [0, x]} mu_B10(t)` analytically using `t = 0`, `t = x`,
    and the real stationary points of the degree-5 `log10(mu_B10)` polynomial
    inside `(0, x)` (`x_crit ~ 0.2413, 0.6924, 1.9220`). Guarantees exact
    monotonicity and complete independence from the caller's sampling grid.

    Args:
        x: Dimensionless log-distance `log10(z / z_diss)` in `[0, 2]`.

    Returns:
        Continuous non-increasing envelope `min_{t in [0, x]} mu_B10(t)`.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if np.any(~np.isfinite(x_arr)) or np.any(x_arr < -1.0e-12) or np.any(x_arr > 2.0 + 1.0e-12):
        raise ValueError("b10_mu_running_min is defined on x in [0, 2].")
    p0 = float(np.polyval(_B10_LOG10_MU_COEFFS, 0.0))
    px = np.polyval(_B10_LOG10_MU_COEFFS, x_arr)
    pmin = np.minimum(p0, px)
    for rx, rv in zip(_B10_MU_CRIT_X, _B10_MU_CRIT_VAL):
        pmin = np.where(x_arr >= rx, np.minimum(pmin, rv), pmin)
    return np.asarray(10.0**pmin, dtype=np.float64)


def b10_post_loading_extrapolation(x: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Raw post-loading power-law fits `(sigma, h)` for `x = log10(z / z_diss) >= 2`.

    Implements Eqs. (23)-(24) of Kantzas et al. (2023):
    `log10(sigma) = -0.097 * x - 0.178`, `log10(h) = -0.245 * x - 0.576`.

    Args:
        x: Dimensionless log-distance `log10(z / z_diss)` (`>= 2`).

    Returns:
        Tuple `(sigma, h)` as float64 arrays.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if np.any(~np.isfinite(x_arr)) or np.any(x_arr < 2.0 - 1.0e-12):
        raise ValueError("Post-loading fits apply for x = log10(z / z_diss) >= 2.")
    sig = 10.0 ** (_B10_POST_SIGMA_SLOPE * x_arr + _B10_POST_SIGMA_INTERCEPT)
    h = 10.0 ** (_B10_POST_H_SLOPE * x_arr + _B10_POST_H_INTERCEPT)
    return np.asarray(sig, dtype=np.float64), np.asarray(h, dtype=np.float64)


def mass_loading_density_boost(
    z_rg: ArrayLike,
    *,
    z_diss_rg: float = 100.0,
    z_load_end_rg: float = 10000.0,
    f_rho: float = 10.0,
) -> FloatArray:
    """Smooth log-linear baryonic mass-density enhancement factor `1 -> f_rho`.

    Equals `1.0` for `z <= z_diss_rg`, rises as a power law
    `(z / z_diss_rg)^[log(f_rho) / log(z_load_end_rg / z_diss_rg)]` across
    `[z_diss_rg, z_load_end_rg]`, and saturates at `f_rho` for `z >= z_load_end_rg`.

    Args:
        z_rg: Axial distance(s) in `r_g` (`> 0`).
        z_diss_rg: Mass-loading onset distance in `r_g`.
        z_load_end_rg: Mass-loading end distance in `r_g` (`> z_diss_rg`).
        f_rho: Net mass-density increase factor (`>= 1`, default `10.0`).

    Returns:
        Dimensionless density enhancement factor array `>= 1`.
    """
    zd = _require_finite_scalar("z_diss_rg", z_diss_rg)
    ze = _require_finite_scalar("z_load_end_rg", z_load_end_rg)
    fr = _require_finite_scalar("f_rho", f_rho)
    z = np.asarray(z_rg, dtype=np.float64)
    if np.any(~np.isfinite(z)) or np.any(z <= 0.0):
        raise ValueError("z_rg must be finite and strictly positive.")
    if zd <= 0.0 or ze <= zd:
        raise ValueError("Require 0 < z_diss_rg < z_load_end_rg.")
    if fr < 1.0:
        raise ValueError("f_rho must be finite and >= 1.")
    alpha = np.log(fr) / np.log(ze / zd)
    boost = np.ones_like(z)
    mid = (z > zd) & (z < ze)
    boost[mid] = (z[mid] / zd) ** alpha
    boost[z >= ze] = fr
    return np.asarray(boost, dtype=np.float64)


def solve_mass_loaded_jet_profile(
    z_rg: ArrayLike,
    *,
    z0_rg: float = 6.0,
    z_diss_rg: float = 100.0,
    z_load_end_rg: float = 10000.0,
    r0_rg: float = 10.0,
    gamma0: float = GAMMA_SOUND_REL,
    gamma_acc: float = 3.0,
    sigma0: float = 40.0,
    h0: float = 1.0e-3,
    eta_e0: float = 1.0,
    f_rho: float = 10.0,
    constrain_h: bool = False,
    f_heat: float = 0.0,
    continuous_post_loading: bool = True,
    floor_h_at_h0: bool = True,
    opening_coeff: float = 0.15,
    m_bh_msun: float | None = None,
    l_jet_erg_s: float | None = None,
) -> MassLoadedJetProfile:
    """Solve the GRMHD-calibrated mass-loaded jet profile (Kantzas et al. 2023 Sec. 4).

    Uses the additive Bernoulli convention `mu = gamma * (sigma + h + 1)`
    consistent with Eq. (25) and Appendix C:
    1. **Pre-loading (`z <= z_diss`)**: `gamma` accelerates from `gamma0` to
       `gamma_acc` following `z^(1/2)`, `h = h0`, `mu = mu_0 = gamma0*(sigma0 + h0 + 1)`
       is conserved, and `sigma(z) = mu_0 / gamma(z) - h0 - 1`.
    2. **Mass-loading (`z_diss < z <= z_load_end`)**: B10 polynomial shapes are
       rescaled to match `(gamma_acc, sigma_diss, h0)` at `z_diss`, with
       optional `h >= h0` floor (`floor_h_at_h0=True`, matching Figs. 5, 6, 9).
       When `constrain_h=True` (Appendix C), `mu(z)` follows the exact
       grid-independent continuous running minimum `b10_mu_running_min(x)` and
       `h` is inverted via `h = max(sigma / 100, mu / gamma - sigma - 1)`; where
       the `sigma / 100` floor binds, `gamma` is reduced to `mu / (sigma + h + 1)`
       so `mu(z)` remains strictly non-increasing and grid-independent.
    3. **Post-loading (`z > z_load_end`)**: `mu` is held constant at
       `mu(z_load_end)`, `sigma` and `h` decay with slopes `-0.097` and
       `-0.245` (`C^0` value-matched at `z_load_end` when
       `continuous_post_loading=True`, or rescaled to the raw B10 `x > 2` fits
       when `continuous_post_loading=False`), and `gamma = mu / (sigma + h + 1)`.
    4. **Optional magnetic heating (`f_heat > 0`, Discussion Fig. 9)**: For
       `z >= z_diss`, transfers `delta = f_heat * sigma * tanh^2((z - z_diss) / z_diss)`
       from `sigma` into `h`, preserving `sigma + h`, `mu`, and `gamma` exactly.

    Args:
        z_rg: Strictly increasing 1D axial grid in `r_g` (`z_rg[0] >= z0_rg`).
        z0_rg: Jet base distance in `r_g`.
        z_diss_rg: Mass-loading onset distance in `r_g`.
        z_load_end_rg: Mass-loading end distance in `r_g` (`> z_diss_rg`).
        r0_rg: Jet base radius in `r_g`.
        gamma0: Bulk Lorentz factor at `z0_rg` (`> 1`).
        gamma_acc: Bulk Lorentz factor at `z_diss_rg` (`>= gamma0`).
        sigma0: Cold magnetization at `z0_rg`.
        h0: Base specific enthalpy (`>= 0`).
        eta_e0: Initial pair-to-proton ratio at `z0_rg` (`>= 1`).
        f_rho: Net mass-density increase factor across loading (`>= 1`).
        constrain_h: Enable grid-independent Appendix C artificial mass-loss guard.
        f_heat: Fraction of magnetic energy transferred to `h` (`0 <= f_heat < 1`).
        continuous_post_loading: `C^0` value-match `sigma, h` at `z_load_end_rg`.
        floor_h_at_h0: Prevent the B10 `h` polynomial dip below `h0` near `x ~ 0`.
        opening_coeff: Opening-angle constant `theta * gamma`.
        m_bh_msun: Optional BH mass in solar masses for CGS dimensional outputs.
        l_jet_erg_s: Optional twin-jet power in erg/s for CGS dimensional outputs.

    Returns:
        `MassLoadedJetProfile` containing all dimensionless and optional CGS arrays.
    """
    z0 = _require_finite_scalar("z0_rg", z0_rg)
    zd = _require_finite_scalar("z_diss_rg", z_diss_rg)
    ze = _require_finite_scalar("z_load_end_rg", z_load_end_rg)
    r0 = _require_finite_scalar("r0_rg", r0_rg)
    g0 = _require_finite_scalar("gamma0", gamma0)
    ga = _require_finite_scalar("gamma_acc", gamma_acc)
    s0 = _require_finite_scalar("sigma0", sigma0)
    h_base = _require_finite_scalar("h0", h0)
    eta0 = _require_finite_scalar("eta_e0", eta_e0)
    fr = _require_finite_scalar("f_rho", f_rho)
    fh = _require_finite_scalar("f_heat", f_heat)
    _require_finite_scalar("opening_coeff", opening_coeff)

    z = _validate_z_grid(z_rg, z0)
    if zd <= z0 or ze <= zd or r0 <= 0.0:
        raise ValueError("Require 0 < z0_rg < z_diss_rg < z_load_end_rg and r0_rg > 0.")
    if g0 <= 1.0 or ga < g0 or s0 < 0.0 or h_base < 0.0 or eta0 < 1.0:
        raise ValueError("Invalid initial conditions for mass-loaded jet.")
    if not (0.0 <= fh < 1.0):
        raise ValueError("f_heat must satisfy 0 <= f_heat < 1.")

    mu0 = float(bernoulli_mu(g0, s0, h_base, convention="additive"))
    sigma_diss = mu0 / ga - h_base - 1.0
    if sigma_diss <= 0.0:
        raise ValueError(
            "Initial sigma0 is too low to accelerate to gamma_acc while conserving mu0."
        )

    # B10 reference normalization at x = 0 and x = 2
    sig_b0, gam_b0, h_b0 = b10_polynomial_profiles(np.array([0.0]))
    sig_b2, gam_b2, h_b2 = b10_polynomial_profiles(np.array([2.0]))
    mu_b0 = float(b10_mu_polynomial(np.array([0.0]))[0])
    sig_b0, gam_b0, h_b0 = float(sig_b0[0]), float(gam_b0[0]), float(h_b0[0])
    sig_b2, gam_b2, h_b2 = float(sig_b2[0]), float(gam_b2[0]), float(h_b2[0])

    # End-of-loading reference values (x = 2), sharing the exact continuous running min
    sigma_end = sigma_diss * (sig_b2 / sig_b0)
    gamma_end = ga * (gam_b2 / gam_b0)
    h_end_raw = h_base * (h_b2 / h_b0)
    if floor_h_at_h0:
        h_end_raw = max(h_base, h_end_raw)
    if constrain_h:
        mu_b2_env = float(b10_mu_running_min(np.array([2.0]))[0])
        mu_end = mu0 * (mu_b2_env / mu_b0)
        h_inv_end = mu_end / gamma_end - sigma_end - 1.0
        h_floor_end = sigma_end / 100.0
        if h_inv_end < h_floor_end:
            h_end = h_floor_end
            gamma_end = mu_end / (sigma_end + h_end + 1.0)
        else:
            h_end = h_inv_end
        if gamma_end <= 1.0:
            raise ValueError("constrain_h end-of-loading state yields unphysical gamma <= 1.")
        mu_end = float(bernoulli_mu(gamma_end, sigma_end, h_end, convention="additive"))
    else:
        h_end = h_end_raw
        mu_end = float(bernoulli_mu(gamma_end, sigma_end, h_end, convention="additive"))

    pre = z <= zd
    mid = (z > zd) & (z <= ze)
    post = z > ze

    gamma = np.empty_like(z)
    sigma = np.empty_like(z)
    h = np.empty_like(z)
    constrained = np.zeros(z.shape, dtype=bool)

    if np.any(pre):
        gamma[pre] = steady_jet_lorentz_pre_acc(
            z[pre], z0_rg=z0, z_acc_rg=zd, gamma0=g0, gamma_acc=ga
        )
        h[pre] = h_base
        sigma[pre] = mu0 / gamma[pre] - h_base - 1.0

    if np.any(mid):
        # Map z in (z_diss, z_load_end] linearly in log10 onto B10 domain x in (0, 2]
        x_mid = 2.0 * np.log10(z[mid] / zd) / np.log10(ze / zd)
        s_b, g_b, h_b = b10_polynomial_profiles(x_mid)
        sigma[mid] = sigma_diss * (s_b / sig_b0)
        g_mid = ga * (g_b / gam_b0)
        h_scaled = h_base * (h_b / h_b0)
        if floor_h_at_h0:
            h_scaled = np.maximum(h_base, h_scaled)
        if constrain_h:
            mu_env = b10_mu_running_min(x_mid)
            mu_target = mu0 * (mu_env / mu_b0)
            h_inv = mu_target / g_mid - sigma[mid] - 1.0
            h_floor = sigma[mid] / 100.0
            floored = h_inv < h_floor
            h_new = np.where(floored, h_floor, h_inv)
            g_new = np.where(floored, mu_target / (sigma[mid] + h_new + 1.0), g_mid)
            if np.any(g_new <= 1.0):
                raise ValueError("constrain_h target mu_target cannot be satisfied with gamma > 1.")
            constrained[mid] = (
                np.abs(h_new - h_scaled) > 1.0e-12 * np.maximum(h_scaled, 1.0)
            ) | floored
            gamma[mid] = g_new
            h[mid] = h_new
        else:
            gamma[mid] = g_mid
            h[mid] = h_scaled

    if np.any(post):
        z_p = z[post]
        if continuous_post_loading:
            sigma[post] = sigma_end * (z_p / ze) ** _B10_POST_SIGMA_SLOPE
            h_p = h_end * (z_p / ze) ** _B10_POST_H_SLOPE
        else:
            x_p = 2.0 + np.log10(z_p / ze)
            s_post_b, h_post_b = b10_post_loading_extrapolation(x_p)
            sigma[post] = sigma_diss * (s_post_b / sig_b0)
            h_p = h_base * (h_post_b / h_b0)
        if constrain_h:
            h_p = np.maximum(h_p, sigma[post] / 100.0)
        h[post] = h_p
        gamma[post] = mu_end / (sigma[post] + h[post] + 1.0)
        if np.any(gamma[post] <= 1.0):
            raise ValueError("Post-loading state yields unphysical gamma <= 1.")

    # Apply Discussion f_heat dissipation ramp for z >= z_diss (conserves sigma + h, mu, gamma)
    if fh > 0.0:
        active = z >= zd
        ramp = np.tanh((z[active] - zd) / zd) ** 2
        delta = fh * sigma[active] * ramp
        sigma[active] = sigma[active] - delta
        h[active] = h[active] + delta

    mu = np.asarray(bernoulli_mu(gamma, sigma, h, convention="additive"), dtype=np.float64)
    beta = np.asarray(beta_from_gamma(gamma), dtype=np.float64)
    theta = np.asarray(jet_opening_angle(gamma, coeff=opening_coeff), dtype=np.float64)
    r_rg = np.asarray(
        jet_radius_rg(z, gamma, z0_rg=z0, r0_rg=r0, coeff=opening_coeff),
        dtype=np.float64,
    )

    beta0 = float(beta_from_gamma(g0))
    rho_no_load = (g0 * beta0 * r0**2) / (gamma * beta * r_rg**2)
    boost = mass_loading_density_boost(z, z_diss_rg=zd, z_load_end_rg=ze, f_rho=fr)
    rho_rel = rho_no_load * boost

    # Composition shift from neutral e-p disc-wind entrainment
    added_mass_per_init_p = (boost - 1.0) * (M_P_CGS + eta0 * M_E_CGS)
    added_ep_per_init_p = added_mass_per_init_p / (M_P_CGS + M_E_CGS)
    eta_e = (eta0 + added_ep_per_init_p) / (1.0 + added_ep_per_init_p)

    # Explicit cumulative mass-flux and implied energy-flux ratios relative to jet base
    mass_flux_ratio = boost.copy()
    energy_flux_ratio = boost * (mu / mu0)

    n_e_cm3 = n_p_cm3 = rho_g_cm3 = b_g = r_cm = None
    if m_bh_msun is not None and l_jet_erg_s is not None:
        rg_cm = gravitational_radius_cm(m_bh_msun)
        r0_cm = r0 * rg_cm
        r_cm = r_rg * rg_cm
        n0 = base_lepton_density(l_jet_erg_s, r0_cm, g0, s0, eta0, h0=h_base, convention="additive")
        rho0 = float(mass_density_from_lepton_density(n0, eta0))
        rho_g_cm3 = rho0 * rho_rel
        n_p_cm3 = rho_g_cm3 / (M_P_CGS + eta_e * M_E_CGS)
        n_e_cm3 = eta_e * n_p_cm3
        b_g = np.sqrt(4.0 * np.pi * rho_g_cm3 * C_CGS**2 * sigma)

    return MassLoadedJetProfile(
        z_rg=z,
        gamma=gamma,
        beta=beta,
        theta_rad=theta,
        r_rg=r_rg,
        sigma=sigma,
        h=h,
        mu=mu,
        eta_e=eta_e,
        density_boost=boost,
        mass_flux_ratio=mass_flux_ratio,
        energy_flux_ratio=energy_flux_ratio,
        rho_over_rho0=rho_rel,
        rho_no_loading_over_rho0=rho_no_load,
        constrained_mask=constrained,
        n_e_cm3=n_e_cm3,
        n_p_cm3=n_p_cm3,
        rho_g_cm3=rho_g_cm3,
        b_g=b_g,
        r_cm=r_cm,
    )
