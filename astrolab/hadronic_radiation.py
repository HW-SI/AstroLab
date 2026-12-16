"""Hadronic proton-spectrum convolution and gamma-ray spectral diagnostics.

Provides high-accuracy piecewise Gauss-Legendre integration of arbitrary non-thermal
proton distributions against hadronic `pp -> gamma` differential cross-section kernels
(Kafexhiu et al. 2014, Phys. Rev. D 90, 123014, Sec. V, Eqs. 25-29), reusing relativistic
kinematics and unit conversions from `astrolab.cr_kinematics`.

Units and conventions:
    * Energies (`E_gamma`, `T_p`, `p_p`) in GeV (natural units `c = 1` for kinematics).
    * Differential cross-section kernels `dsigma_fn(T_p, E_gamma)` in `mb GeV^-1`.
    * Target hydrogen density `hydrogen_density_cm3` in `cm^-3`.
    * Proton intensity `J(T_p)` in `cm^-2 s^-1 sr^-1 GeV^-1` -> volumetric gamma-ray
      emissivity `Phi_gamma(E_gamma) = 4 pi n_H integral (d sigma / d E_gamma) J(T_p) dT_p`
      in `cm^-3 s^-1 GeV^-1` (converted from mb to cm^2 via `MB_TO_CM2 = 1e-27`).
    * Proton number density `N_p(T_p) = dn_p / dT_p` in `cm^-3 GeV^-1` -> linked via
      `J(T_p) = (beta_p c / 4 pi) N_p(T_p)`.
    * Proton momentum intensity `J_p(p_p)` in `cm^-2 s^-1 sr^-1 (GeV/c)^-1` -> converted
      to kinetic-energy intensity via exact Jacobian `dp_p / dT_p = 1 / beta_p`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from astrolab.cr_kinematics import (
    C_CGS,
    M_PROTON_GEV,
    MB_TO_CM2,
    beta_from_momentum,
    momentum_per_nucleon_from_kinetic,
)
from astrolab.hadronic_pp import (
    M_PI0_GEV,
    PP_BREAKPOINTS_GEV,
    pp_gamma_energy_bounds,
    pp_inelastic_cross_section,
    pp_pion_max_energy,
    pp_pion_threshold,
)
from astrolab.two_body_decay import minimum_parent_energy_two_photon

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class SpectrumMoments:
    """Integrated photon-number and energy moments for a fixed proton kinetic energy `T_p`.

    Attributes:
        m0_mb: Photon-number integral `int (d sigma / d E_gamma) dE_gamma` [mb].
        m1_mb_gev: Photon-energy integral `int E_gamma (d sigma / d E_gamma) dE_gamma` [mb GeV].
        r_number: Photon-number ratio `M_0 / (2 sigma_pi)` (`1.0` for exact `pi0 -> 2 gamma`).
        k_gamma: Effective photon inelasticity `M_1 / (T_p * sigma_inel)`.
    """

    m0_mb: FloatArray
    m1_mb_gev: FloatArray
    r_number: FloatArray
    k_gamma: FloatArray


def _positive_scalar(name: str, value: float) -> float:
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return val


def _positive_array(name: str, value: ArrayLike) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must be finite and strictly positive.")
    return arr


def min_proton_kinetic_energy_for_gamma(
    egamma_gev: ArrayLike,
    *,
    proton_mass_gev: float = M_PROTON_GEV,
    pion_mass_gev: float = M_PI0_GEV,
) -> FloatArray:
    """Return exact minimum proton kinetic energy `T_p^min(E_gamma)` [GeV].

    Inverts `E_pi^{max,LAB}(T_p) = Y_gamma(E_gamma)` to full float64 precision. For photons
    inside the threshold laboratory window `[E_gamma^min(T_th), E_gamma^max(T_th)]`
    (`Y_gamma <= E_pi^{max,LAB}(T_th)`), returns `T_p^th` exactly.
    """
    mp = _positive_scalar("proton_mass_gev", proton_mass_gev)
    mpi = _positive_scalar("pion_mass_gev", pion_mass_gev)
    eg_in = _positive_array("egamma_gev", egamma_gev)
    orig_shape = eg_in.shape
    eg = np.atleast_1d(eg_in).ravel()

    t_th = pp_pion_threshold(proton_mass_gev=mp, pion_mass_gev=mpi)
    y_th = float(pp_pion_max_energy(np.array([t_th]), proton_mass_gev=mp, pion_mass_gev=mpi)[0])
    y_req = minimum_parent_energy_two_photon(eg, mpi)

    out = np.full_like(eg, t_th, dtype=np.float64)
    need = y_req > y_th
    if not np.any(need):
        return out.reshape(orig_shape)

    y_t = y_req[need]
    if not np.all(np.isfinite(y_t)) or np.any(y_t > 1.0e140):
        raise ValueError(
            "egamma_gev produces an extreme Y_gamma beyond overflow-safe float64 inversion bounds."
        )
    # Exact bracket: E_pi^{max,LAB}(T_p) < T_p + m_pi for all T_p > T_th
    lo = np.full_like(y_t, t_th)
    hi = np.maximum(y_t + 2.0 * mp, 2.0 * t_th)
    for _ in range(120):
        f_hi = pp_pion_max_energy(hi, proton_mass_gev=mp, pion_mass_gev=mpi) - y_t
        if not np.all(np.isfinite(f_hi)):
            raise ValueError("Overflow while bracketing minimum proton kinetic energy.")
        if np.all(f_hi >= 0.0):
            break
        hi = np.where(f_hi < 0.0, hi * 2.0, hi)
    else:
        raise ValueError("Failed to bracket minimum proton kinetic energy within 120 doublings.")

    # Vectorized bisection (60 steps -> relative accuracy ~ 1e-17)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        f_mid = pp_pion_max_energy(mid, proton_mass_gev=mp, pion_mass_gev=mpi) - y_t
        lo = np.where(f_mid < 0.0, mid, lo)
        hi = np.where(f_mid >= 0.0, mid, hi)

    out[need] = 0.5 * (lo + hi)
    return out.reshape(orig_shape)


def piecewise_log_quadrature_nodes(
    t_min_gev: float,
    t_max_gev: float,
    *,
    breakpoints: Sequence[float] = PP_BREAKPOINTS_GEV,
    n_per_segment: int = 64,
) -> tuple[FloatArray, FloatArray]:
    """Build piecewise Gauss-Legendre quadrature nodes and weights in `ln(T_p)`.

    Splits `[t_min_gev, t_max_gev]` at every breakpoint strictly inside `(t_min_gev, t_max_gev)`
    so that piecewise-smooth kernels are integrated to spectral accuracy on each sub-interval
    without Gibbs ringing across discontinuities.

    Returns:
        Tuple `(tp_nodes, dt_weights)` such that `integral_{t_min}^{t_max} g(T_p) dT_p`
        is approximated by `np.sum(g(tp_nodes) * dt_weights)`.
    """
    lo = _positive_scalar("t_min_gev", t_min_gev)
    hi = _positive_scalar("t_max_gev", t_max_gev)
    if hi <= lo:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    n_seg = int(n_per_segment)
    if n_seg < 4:
        raise ValueError("n_per_segment must be at least 4.")

    inner = sorted({float(b) for b in breakpoints if lo < float(b) < hi})
    edges = [lo, *inner, hi]

    gl_x, gl_w = np.polynomial.legendre.leggauss(n_seg)
    all_t: list[FloatArray] = []
    all_w: list[FloatArray] = []
    for a, b in zip(edges[:-1], edges[1:]):
        la, lb = np.log(a), np.log(b)
        half = 0.5 * (lb - la)
        mid = 0.5 * (lb + la)
        ln_t = mid + half * gl_x
        t_seg = np.exp(ln_t)
        # dT = T * d(ln T)
        w_seg = t_seg * (half * gl_w)
        all_t.append(t_seg)
        all_w.append(w_seg)
    return np.concatenate(all_t), np.concatenate(all_w)


def gamma_emissivity_from_intensity(
    egamma_gev: ArrayLike,
    intensity_fn: Callable[[FloatArray], FloatArray],
    *,
    hydrogen_density_cm3: float,
    dsigma_fn: Callable[[FloatArray, FloatArray], FloatArray],
    tp_min_gev: float | None = None,
    tp_max_gev: float = 1.0e5,
    breakpoints: Sequence[float] = PP_BREAKPOINTS_GEV,
    n_per_segment: int = 64,
    enhancement_fn: Callable[[FloatArray], FloatArray] | None = None,
    prefactor_override: float | None = None,
    proton_mass_gev: float = M_PROTON_GEV,
    pion_mass_gev: float = M_PI0_GEV,
) -> FloatArray:
    """Compute volumetric gamma-ray emissivity `Phi_gamma(E_gamma)` from proton intensity `J(T_p)`.

    Evaluates Kafexhiu et al. (2014) Eq. (25):
    `Phi_gamma(E_gamma) = 4 pi n_H * 1e-27 * int epsilon(T_p) * dsigma/dE_gamma * J(T_p) dT_p`.

    Integrates over each photon energy's kinematic support
    `[max(T_p^min(E_gamma), tp_min_gev), tp_max_gev]` using piecewise Gauss-Legendre
    quadrature split at `breakpoints`, avoiding inaccuracy near the kinematic edge.

    Args:
        egamma_gev: Photon energies `E_gamma > 0` in GeV.
        intensity_fn: Callable mapping `T_p` [GeV] -> proton differential intensity `J(T_p)`
            in `cm^-2 s^-1 sr^-1 GeV^-1` (or arbitrary units if `prefactor_override` is used).
        hydrogen_density_cm3: Target hydrogen density `n_H` in `cm^-3`.
        dsigma_fn: Callable `(tp_gev, egamma_gev) -> d sigma / d E_gamma` in `mb GeV^-1`.
        tp_min_gev: Optional lower cutoff on proton kinetic energy [GeV] (default: `T_p^th`).
        tp_max_gev: Upper proton kinetic energy integration limit [GeV] (default `1e5`).
        breakpoints: Proton energy breakpoints [GeV] at which quadrature is split.
        n_per_segment: Gauss-Legendre nodes per sub-interval (default `64`).
        enhancement_fn: Optional callable `T_p -> epsilon(T_p)` multiplying `dsigma_fn`.
        prefactor_override: Optional scalar replacing `4 * pi * n_H * MB_TO_CM2` (e.g., `1.0`
            when reproducing normalized dimensionless SED shapes where `4 pi n_H A 1e-27 = 1`).
        proton_mass_gev: Proton rest mass in GeV.
        pion_mass_gev: Neutral pion rest mass in GeV.

    Returns:
        Volumetric gamma-ray emissivity `Phi_gamma(E_gamma)` in `cm^-3 s^-1 GeV^-1`
        (matching the shape of `egamma_gev`).
    """
    n_h = _positive_scalar("hydrogen_density_cm3", hydrogen_density_cm3)
    mp = _positive_scalar("proton_mass_gev", proton_mass_gev)
    mpi = _positive_scalar("pion_mass_gev", pion_mass_gev)
    t_th = pp_pion_threshold(proton_mass_gev=mp, pion_mass_gev=mpi)
    if tp_min_gev is None:
        t_lo_global = t_th
    else:
        t_min_f = float(tp_min_gev)
        if not np.isfinite(t_min_f) or t_min_f < 0.0:
            raise ValueError("tp_min_gev must be finite and non-negative when provided.")
        t_lo_global = max(t_th, t_min_f)
    t_hi = _positive_scalar("tp_max_gev", tp_max_gev)
    if t_hi <= t_lo_global:
        raise ValueError("tp_max_gev must exceed the effective lower proton energy limit.")

    prefactor = (
        float(prefactor_override)
        if prefactor_override is not None
        else 4.0 * np.pi * n_h * MB_TO_CM2
    )
    if not np.isfinite(prefactor) or prefactor <= 0.0:
        raise ValueError("Effective prefactor must be finite and strictly positive.")

    eg_in = _positive_array("egamma_gev", egamma_gev)
    orig_shape = eg_in.shape
    eg = np.atleast_1d(eg_in).ravel()

    t_kin_min = min_proton_kinetic_energy_for_gamma(eg, proton_mass_gev=mp, pion_mass_gev=mpi)
    out = np.zeros_like(eg, dtype=np.float64)

    for idx, (e_val, t_k) in enumerate(zip(eg, t_kin_min)):
        t_start = max(t_lo_global, float(t_k))
        if t_start >= t_hi:
            continue
        tp_nodes, dt_w = piecewise_log_quadrature_nodes(
            t_start, t_hi, breakpoints=breakpoints, n_per_segment=n_per_segment
        )
        if tp_nodes.size == 0:
            continue
        j_vals = np.asarray(intensity_fn(tp_nodes), dtype=np.float64)
        ds_vals = np.asarray(dsigma_fn(tp_nodes, np.full_like(tp_nodes, e_val)), dtype=np.float64)
        if enhancement_fn is not None:
            enh = np.asarray(enhancement_fn(tp_nodes), dtype=np.float64)
            ds_vals = ds_vals * enh
        integrand = ds_vals * j_vals
        if not np.all(np.isfinite(integrand)):
            raise ValueError(f"Non-finite integrand encountered at E_gamma = {e_val} GeV.")
        out[idx] = prefactor * float(np.dot(integrand, dt_w))

    return out.reshape(orig_shape)


def gamma_emissivity_from_momentum_intensity(
    egamma_gev: ArrayLike,
    momentum_intensity_fn: Callable[[FloatArray], FloatArray],
    *,
    hydrogen_density_cm3: float,
    dsigma_fn: Callable[[FloatArray, FloatArray], FloatArray],
    tp_min_gev: float | None = None,
    tp_max_gev: float = 1.0e5,
    breakpoints: Sequence[float] = PP_BREAKPOINTS_GEV,
    n_per_segment: int = 64,
    enhancement_fn: Callable[[FloatArray], FloatArray] | None = None,
    prefactor_override: float | None = None,
    include_jacobian: bool = True,
    proton_mass_gev: float = M_PROTON_GEV,
    pion_mass_gev: float = M_PI0_GEV,
) -> FloatArray:
    """Compute gamma-ray emissivity from a proton momentum intensity `J_p(p_p)` (Eqs. 25-26).

    Applies the exact relativistic Jacobian `J(T_p) = J_p(p_p(T_p)) * (dp_p / dT_p)`
    where `dp_p / dT_p = 1 / beta_p` (computed via `astrolab.cr_kinematics`). Setting
    `include_jacobian=False` is provided strictly for diagnostic sensitivity checks.
    """
    mp = _positive_scalar("proton_mass_gev", proton_mass_gev)

    def _intensity_t(tp: FloatArray) -> FloatArray:
        p = momentum_per_nucleon_from_kinetic(tp, m_n_gev=mp)
        j_p = np.asarray(momentum_intensity_fn(p), dtype=np.float64)
        if not include_jacobian:
            return j_p
        beta = beta_from_momentum(p, m_n_gev=mp)
        return j_p / beta

    return gamma_emissivity_from_intensity(
        egamma_gev,
        _intensity_t,
        hydrogen_density_cm3=hydrogen_density_cm3,
        dsigma_fn=dsigma_fn,
        tp_min_gev=tp_min_gev,
        tp_max_gev=tp_max_gev,
        breakpoints=breakpoints,
        n_per_segment=n_per_segment,
        enhancement_fn=enhancement_fn,
        prefactor_override=prefactor_override,
        proton_mass_gev=mp,
        pion_mass_gev=pion_mass_gev,
    )


def gamma_emissivity_from_density(
    egamma_gev: ArrayLike,
    density_fn: Callable[[FloatArray], FloatArray],
    *,
    hydrogen_density_cm3: float,
    dsigma_fn: Callable[[FloatArray, FloatArray], FloatArray],
    tp_min_gev: float | None = None,
    tp_max_gev: float = 1.0e5,
    breakpoints: Sequence[float] = PP_BREAKPOINTS_GEV,
    n_per_segment: int = 64,
    enhancement_fn: Callable[[FloatArray], FloatArray] | None = None,
    proton_mass_gev: float = M_PROTON_GEV,
    pion_mass_gev: float = M_PI0_GEV,
) -> FloatArray:
    """Compute volumetric gamma-ray emissivity `q_gamma(E_gamma)` from proton density `dn_p / dT_p`.

    Uses `J(T_p) = (beta_p * c / 4 pi) * N_p(T_p)`, giving
    `q_gamma(E_gamma) = n_H * c * 1e-27 * integral beta_p(T_p) N_p(T_p) (d sigma / d E_gamma) dT_p`
    in `cm^-3 s^-1 GeV^-1` (when `N_p` is in `cm^-3 GeV^-1`).
    """
    mp = _positive_scalar("proton_mass_gev", proton_mass_gev)

    def _intensity_from_density(tp: FloatArray) -> FloatArray:
        p = momentum_per_nucleon_from_kinetic(tp, m_n_gev=mp)
        beta = beta_from_momentum(p, m_n_gev=mp)
        n_t = np.asarray(density_fn(tp), dtype=np.float64)
        return (beta * C_CGS / (4.0 * np.pi)) * n_t

    return gamma_emissivity_from_intensity(
        egamma_gev,
        _intensity_from_density,
        hydrogen_density_cm3=hydrogen_density_cm3,
        dsigma_fn=dsigma_fn,
        tp_min_gev=tp_min_gev,
        tp_max_gev=tp_max_gev,
        breakpoints=breakpoints,
        n_per_segment=n_per_segment,
        enhancement_fn=enhancement_fn,
        proton_mass_gev=mp,
        pion_mass_gev=pion_mass_gev,
    )


def gamma_emissivity_delta_approx(
    egamma_gev: ArrayLike,
    intensity_fn: Callable[[FloatArray], FloatArray],
    *,
    hydrogen_density_cm3: float,
    k_pi: float = 0.17,
    tp_min_gev: float | None = None,
    tp_max_gev: float = 1.0e5,
    n_quad: int = 128,
    enhancement_fn: Callable[[FloatArray], FloatArray] | None = None,
    prefactor_override: float | None = None,
    proton_mass_gev: float = M_PROTON_GEV,
    pion_mass_gev: float = M_PI0_GEV,
) -> FloatArray:
    """Compute exact singularity-free delta-approximation gamma-ray emissivity (Eqs. 25, 29).

    Under `d sigma_pi / d E_pi = sigma_inel(T_p) * delta(E_pi - K_pi T_p)`, the kinematic
    support requires `K_pi T_p >= Y_gamma(E_gamma)` with an integrable inverse-square-root
    singularity `1 / sqrt((K_pi T_p)^2 - m_pi^2)` at `T_p = m_pi / K_pi` (reached when
    `E_gamma = m_pi / 2`). Substituting `K_pi T_p = m_pi cosh(u)` yields
    `dT_p / sqrt((K_pi T_p)^2 - m_pi^2) = du / K_pi`, removing the singularity identically:

        Phi_{gamma,delta}(E_gamma) = prefactor * (2 / K_pi) * integral_{u_min}^{u_max}
            epsilon(T_p(u)) * sigma_inel(T_p(u)) * J(T_p(u)) du

    where `u_min = max(|ln(2 E_gamma / m_pi)|, arccosh(K_pi * tp_min / m_pi))` and
    `u_max = arccosh(K_pi * tp_max / m_pi)`.

    Args:
        egamma_gev: Photon energies `E_gamma > 0` in GeV.
        intensity_fn: Callable mapping `T_p` [GeV] -> proton kinetic-energy intensity `J(T_p)`.
        hydrogen_density_cm3: Target hydrogen density `n_H` in `cm^-3`.
        k_pi: Neutral pion energy fraction `K_pi` (default `0.17`).
        tp_min_gev: Optional lower proton kinetic energy bound in GeV.
        tp_max_gev: Upper proton kinetic energy bound in GeV (default `1e5`).
        n_quad: Gauss-Legendre nodes per photon energy in `u` (default `128`).
        enhancement_fn: Optional callable `T_p -> epsilon(T_p)` multiplying `sigma_inel`.
        prefactor_override: Optional scalar replacing `4 * pi * n_H * MB_TO_CM2`.
        proton_mass_gev: Proton rest mass in GeV.
        pion_mass_gev: Neutral pion rest mass in GeV.

    Returns:
        Volumetric delta-approximation gamma-ray emissivity matching `egamma_gev.shape`.
    """
    n_h = _positive_scalar("hydrogen_density_cm3", hydrogen_density_cm3)
    k = _positive_scalar("k_pi", k_pi)
    mp = _positive_scalar("proton_mass_gev", proton_mass_gev)
    mpi = _positive_scalar("pion_mass_gev", pion_mass_gev)
    t_hi = _positive_scalar("tp_max_gev", tp_max_gev)
    if int(n_quad) < 16:
        raise ValueError("n_quad must be at least 16.")

    t_th_delta = mpi / k
    if tp_min_gev is None:
        t_lo_global = t_th_delta
    else:
        t_min_f = float(tp_min_gev)
        if not np.isfinite(t_min_f) or t_min_f < 0.0:
            raise ValueError("tp_min_gev must be finite and non-negative when provided.")
        t_lo_global = max(t_th_delta, t_min_f)

    if t_hi <= t_lo_global:
        raise ValueError(
            "tp_max_gev must exceed the effective delta-approximation threshold m_pi / k_pi."
        )

    prefactor = (
        float(prefactor_override)
        if prefactor_override is not None
        else 4.0 * np.pi * n_h * MB_TO_CM2
    )
    if not np.isfinite(prefactor) or prefactor <= 0.0:
        raise ValueError("Effective prefactor must be finite and strictly positive.")

    eg_in = _positive_array("egamma_gev", egamma_gev)
    orig_shape = eg_in.shape
    eg = np.atleast_1d(eg_in).ravel()

    # Exact arccosh(Y_gamma / m_pi) = |ln(2 E_gamma / m_pi)|
    u_kin = np.abs(np.log((2.0 * eg) / mpi))
    x_lo = max((k * t_lo_global) / mpi - 1.0, 0.0)
    u_lo_global = float(np.log1p(x_lo + np.sqrt(x_lo * (x_lo + 2.0))))
    x_hi = (k * t_hi) / mpi - 1.0
    u_max = float(np.log1p(x_hi + np.sqrt(x_hi * (x_hi + 2.0))))

    u_min = np.maximum(u_kin, u_lo_global)
    out = np.zeros_like(eg, dtype=np.float64)
    active = u_min < u_max
    if not np.any(active):
        return out.reshape(orig_shape)

    gl_x, gl_w = np.polynomial.legendre.leggauss(int(n_quad))
    u_a = u_min[active]
    half = 0.5 * (u_max - u_a)[:, None]
    mid = 0.5 * (u_max + u_a)[:, None]
    u_grid = mid + half * gl_x[None, :]
    tp_grid = (mpi / k) * np.cosh(u_grid)

    sig_in = pp_inelastic_cross_section(tp_grid, proton_mass_gev=mp, pion_mass_gev=mpi)
    j_vals = np.asarray(intensity_fn(tp_grid), dtype=np.float64)
    integrand = sig_in * j_vals
    if enhancement_fn is not None:
        integrand = integrand * np.asarray(enhancement_fn(tp_grid), dtype=np.float64)
    if not np.all(np.isfinite(integrand)):
        raise ValueError("Non-finite integrand encountered in delta-approximation emissivity.")

    integrals = np.sum(integrand * gl_w[None, :], axis=1) * half[:, 0]
    out[active] = prefactor * (2.0 / k) * integrals
    return out.reshape(orig_shape)


def secondary_spectrum_moments(
    tp_gev: ArrayLike,
    dsigma_fn: Callable[[FloatArray, FloatArray], FloatArray],
    sigma_pi_fn: Callable[[FloatArray], FloatArray],
    sigma_inel_fn: Callable[[FloatArray], FloatArray],
    *,
    n_quad: int = 128,
    proton_mass_gev: float = M_PROTON_GEV,
    pion_mass_gev: float = M_PI0_GEV,
) -> SpectrumMoments:
    """Compute photon-number and energy moments `(M_0, M_1, R_N, K_gamma)` at fixed `T_p`.

    Integrates over `[E_gamma^min(T_p), E_gamma^max(T_p)]` in `ln(E_gamma)` split cleanly
    at the symmetry peak `E_gamma = m_pi / 2` (handling the non-differentiable cusp when
    `alpha = 0.5`).
    """
    mp = _positive_scalar("proton_mass_gev", proton_mass_gev)
    mpi = _positive_scalar("pion_mass_gev", pion_mass_gev)
    n_q = int(n_quad)
    if n_q < 16:
        raise ValueError("n_quad must be at least 16.")

    tp_in = _positive_array("tp_gev", tp_gev)
    orig_shape = tp_in.shape
    tp = np.atleast_1d(tp_in).ravel()

    e_min, e_max = pp_gamma_energy_bounds(tp, proton_mass_gev=mp, pion_mass_gev=mpi)
    sig_pi = np.asarray(sigma_pi_fn(tp), dtype=np.float64)
    sig_in = np.asarray(sigma_inel_fn(tp), dtype=np.float64)

    gl_x, gl_w = np.polynomial.legendre.leggauss(n_q)
    half_m = 0.5 * mpi
    ln_mid = float(np.log(half_m))

    m0 = np.zeros_like(tp, dtype=np.float64)
    m1 = np.zeros_like(tp, dtype=np.float64)

    for i, (t_val, lo, hi) in enumerate(zip(tp, e_min, e_max)):
        if hi <= lo or lo <= 0.0:
            continue
        # Two log-symmetric sub-intervals: [E_min, m_pi/2] and [m_pi/2, E_max]
        ln_lo, ln_hi = float(np.log(lo)), float(np.log(hi))
        total_m0 = 0.0
        total_m1 = 0.0
        for a, b in ((ln_lo, ln_mid), (ln_mid, ln_hi)):
            half = 0.5 * (b - a)
            mid = 0.5 * (b + a)
            eg_seg = np.exp(mid + half * gl_x)
            de_w = eg_seg * (half * gl_w)
            ds = np.asarray(dsigma_fn(np.full_like(eg_seg, t_val), eg_seg), dtype=np.float64)
            total_m0 += float(np.dot(ds, de_w))
            total_m1 += float(np.dot(ds * eg_seg, de_w))
        m0[i] = total_m0
        m1[i] = total_m1

    r_num = np.zeros_like(tp, dtype=np.float64)
    np.divide(m0, 2.0 * sig_pi, out=r_num, where=sig_pi > 0.0)
    k_gam = np.zeros_like(tp, dtype=np.float64)
    denom_k = tp * sig_in
    np.divide(m1, denom_k, out=k_gam, where=denom_k > 0.0)
    return SpectrumMoments(
        m0_mb=m0.reshape(orig_shape),
        m1_mb_gev=m1.reshape(orig_shape),
        r_number=r_num.reshape(orig_shape),
        k_gamma=k_gam.reshape(orig_shape),
    )
