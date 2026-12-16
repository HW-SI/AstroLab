"""Fixed-target pp -> pi0 -> gamma cross-sections and differential spectra.

Implements the complete Kafexhiu, Aharonian, Taylor & Vila (2014, Phys. Rev. D 90,
123014, arXiv:1406.7369v2) parametrization from the kinematic threshold
`T_p^th = 2 m_pi + m_pi^2 / (2 m_p) ~ 0.2797 GeV` to PeV energies across all four
high-energy hadronic interaction models: Geant4 4.10.0 (`"geant4"`), Pythia 8.18
(`"pythia8"`), SIBYLL 2.1 (`"sibyll"`), and QGSJET-I (`"qgsjet"`).

Units and conventions:
    * Natural units `hbar = c = k_B = 1`.
    * Energies (`T_p`, `E_gamma`, masses) in GeV; cross-sections in millibarns (mb);
      differential cross-sections `d sigma / d E_gamma` in `mb GeV^-1`.
    * All logarithms in Eqs. (1) and (12) are natural logarithms (`ln`).
    * Default `boundary_convention="prd"` assigns `T_p = 1 GeV` in Table V to Geant4
      (`1 <= T_p <= 4 GeV`), matching Eq. (12) and Fig. 10 of PRD 90, 123014;
      `boundary_convention="arxiv"` preserves arXiv v2 Table V (`T_p^th <= T_p <= 1 GeV`).
    * Geant4 native range ends at `T_p = 1e5 GeV`; evaluating `"geant4"` above `1e5 GeV`
      requires explicit `allow_extrapolation=True`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from astrolab.cr_kinematics import M_PROTON_GEV
from astrolab.two_body_decay import (
    excess_minimum_parent_energy,
    two_photon_energy_bounds,
)

FloatArray = NDArray[np.float64]

M_PI0_GEV: float = 0.1349768
"""Neutral pion rest mass `m_pi0` in GeV (PDG)."""

M_ETA_GEV: float = 0.547862
"""Eta meson rest mass `m_eta` in GeV (PDG, reference constant)."""

PP_MODEL_NAMES: tuple[str, ...] = ("geant4", "pythia8", "sibyll", "qgsjet")
"""Supported high-energy hadronic interaction models in Kafexhiu et al. (2014)."""

PP_BREAKPOINTS_GEV: tuple[float, ...] = (0.56, 1.0, 2.0, 4.0, 5.0, 20.0, 50.0, 100.0)
"""All piecewise proton kinetic energy breakpoints [GeV] across the parametrization."""

_SIGMA0_1PI_MB: float = 7.66e-3
_M_RES_GEV: float = 1.1883
_GAMMA_RES_GEV: float = 0.2264
_B0_LOW_ENERGY: float = 5.9
_GEANT4_MAX_NATIVE_GEV: float = 1.0e5


@dataclass(frozen=True)
class _MultiplicityParams:
    t_tran_gev: float
    a1: float
    a2: float
    a3: float
    a4: float
    a5: float


@dataclass(frozen=True)
class _PeakParams:
    b1: float
    b2: float
    b3: float


@dataclass(frozen=True)
class _HighEnergyShapeParams:
    lam: float
    alpha: float
    beta: float
    gamma: float


# Table IV (draft.tex lines 322-331)
_MULT_TABLE: dict[str, _MultiplicityParams] = {
    "geant4": _MultiplicityParams(1.0e5, 0.728, 0.596, 0.491, 0.2503, 0.117),
    "pythia8": _MultiplicityParams(50.0, 0.652, 0.0016, 0.488, 0.1928, 0.483),
    "sibyll": _MultiplicityParams(100.0, 5.436, 0.254, 0.072, 0.075, 0.166),
    "qgsjet": _MultiplicityParams(100.0, 0.908, 0.0009, 6.089, 0.176, 0.448),
}

# Table VII (draft.tex lines 527-538)
_PEAK_G4_MID = _PeakParams(9.53, 0.52, 0.054)
_PEAK_TABLE: dict[str, _PeakParams] = {
    "geant4": _PeakParams(9.13, 0.35, 9.7e-3),
    "pythia8": _PeakParams(9.06, 0.3795, 0.01105),
    "sibyll": _PeakParams(10.77, 0.412, 0.01264),
    "qgsjet": _PeakParams(13.16, 0.4419, 0.01439),
}

# Table V high-energy rows (draft.tex lines 414-423)
_SHAPE_HE_TABLE: dict[str, _HighEnergyShapeParams] = {
    "geant4": _HighEnergyShapeParams(3.00, 0.5, 4.9, 1.0),
    "pythia8": _HighEnergyShapeParams(3.50, 0.5, 4.0, 1.0),
    "sibyll": _HighEnergyShapeParams(3.55, 0.5, 3.6, 1.0),
    "qgsjet": _HighEnergyShapeParams(3.55, 0.5, 4.5, 1.0),
}


def _validate_model(model: str) -> str:
    key = model.strip().lower()
    if key not in PP_MODEL_NAMES:
        raise ValueError(f"Unknown hadronic model {model!r}; expected one of {PP_MODEL_NAMES}.")
    return key


def _validate_boundary(boundary_convention: str) -> str:
    key = boundary_convention.strip().lower()
    if key not in ("prd", "arxiv"):
        raise ValueError("boundary_convention must be 'prd' or 'arxiv'.")
    return key


def _positive_scalar(name: str, value: float) -> float:
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return val


def _non_negative_array(name: str, value: ArrayLike) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError(f"{name} must be finite and non-negative.")
    return arr


def _positive_array(name: str, value: ArrayLike) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must be finite and strictly positive.")
    return arr


def _check_geant4_range(tp: FloatArray, model: str, allow_extrapolation: bool) -> None:
    if model == "geant4" and not allow_extrapolation and np.any(tp > _GEANT4_MAX_NATIVE_GEV):
        raise ValueError(
            "Geant4 native parametrization is valid up to T_p = 1e5 GeV; pass "
            "allow_extrapolation=True to extrapolate above 1e5 GeV explicitly."
        )


def pp_pion_threshold(
    *,
    proton_mass_gev: float = M_PROTON_GEV,
    pion_mass_gev: float = M_PI0_GEV,
) -> float:
    """Return fixed-target `pp -> pp pi0` threshold kinetic energy `T_p^th` [GeV].

    Computed analytically from masses as `T_p^th = 2 m_pi + m_pi^2 / (2 m_p)`
    (`0.2796622638130566 GeV` for CODATA/PDG default masses).
    """
    mp = _positive_scalar("proton_mass_gev", proton_mass_gev)
    mpi = _positive_scalar("pion_mass_gev", pion_mass_gev)
    return 2.0 * mpi + (mpi * mpi) / (2.0 * mp)


def pp_cm_energy_squared(
    tp_gev: ArrayLike,
    *,
    proton_mass_gev: float = M_PROTON_GEV,
) -> FloatArray:
    """Return fixed-target Mandelstam `s = 2 m_p (T_p + 2 m_p)` [GeV^2]."""
    mp = _positive_scalar("proton_mass_gev", proton_mass_gev)
    tp = _non_negative_array("tp_gev", tp_gev)
    return 2.0 * mp * (tp + 2.0 * mp)


def pp_pion_max_cm_momentum(
    tp_gev: ArrayLike,
    *,
    proton_mass_gev: float = M_PROTON_GEV,
    pion_mass_gev: float = M_PI0_GEV,
) -> FloatArray:
    """Return maximum CM pion momentum `P_pi^{*,max}` [GeV/c] without threshold cancellation.

    Uses the exact factorization `D = 2 m_p (T_p - T_p^th)` so that
    `P_pi^{*,max} = sqrt(D * (D + 8 m_p m_pi)) / (2 sqrt(s))`, returning `0` for
    `T_p <= T_p^th`.
    """
    mp = _positive_scalar("proton_mass_gev", proton_mass_gev)
    mpi = _positive_scalar("pion_mass_gev", pion_mass_gev)
    tp = _non_negative_array("tp_gev", tp_gev)
    t_th = pp_pion_threshold(proton_mass_gev=mp, pion_mass_gev=mpi)

    out = np.zeros_like(tp, dtype=np.float64)
    above = tp > t_th
    if np.any(above):
        tp_a = tp[above]
        s = 2.0 * mp * (tp_a + 2.0 * mp)
        d = 2.0 * mp * (tp_a - t_th)
        # Compute sqrt(d) * sqrt(d + 8 mp mpi) to prevent overflow at extreme T_p
        out[above] = (np.sqrt(d) * np.sqrt(d + 8.0 * mp * mpi)) / (2.0 * np.sqrt(s))
    return out


def pp_pion_max_energy(
    tp_gev: ArrayLike,
    *,
    proton_mass_gev: float = M_PROTON_GEV,
    pion_mass_gev: float = M_PI0_GEV,
) -> FloatArray:
    """Return maximum laboratory total neutral pion energy `E_pi^{max,LAB}` [GeV] (Eq. 10).

    Returns `0.0` for `T_p < T_p^th` and the exact boosted rest-frame energy
    `gamma_CM * m_pi` at `T_p == T_p^th`.
    """
    mp = _positive_scalar("proton_mass_gev", proton_mass_gev)
    mpi = _positive_scalar("pion_mass_gev", pion_mass_gev)
    tp = _non_negative_array("tp_gev", tp_gev)
    t_th = pp_pion_threshold(proton_mass_gev=mp, pion_mass_gev=mpi)

    out = np.zeros_like(tp, dtype=np.float64)
    active = tp >= t_th
    if np.any(active):
        tp_a = tp[active]
        s = 2.0 * mp * (tp_a + 2.0 * mp)
        sqrt_s = np.sqrt(s)
        e_pi_cm = (s - 4.0 * mp * mp + mpi * mpi) / (2.0 * sqrt_s)
        p_pi_cm = pp_pion_max_cm_momentum(tp_a, proton_mass_gev=mp, pion_mass_gev=mpi)
        gamma_cm = (tp_a + 2.0 * mp) / sqrt_s
        beta_cm = np.sqrt(tp_a / (tp_a + 2.0 * mp))
        out[active] = gamma_cm * (e_pi_cm + beta_cm * p_pi_cm)
    return out


def pp_gamma_energy_bounds(
    tp_gev: ArrayLike,
    *,
    proton_mass_gev: float = M_PROTON_GEV,
    pion_mass_gev: float = M_PI0_GEV,
) -> tuple[FloatArray, FloatArray]:
    """Return kinematic `(E_gamma^min, E_gamma^max)` [GeV] for `pp -> pi0 -> 2 gamma` (Eq. 10).

    Returns `(0.0, 0.0)` for `T_p < T_p^th`. Above threshold, satisfies
    `E_gamma^min * E_gamma^max == m_pi^2 / 4` and `E_gamma^min + E_gamma^max == E_pi^{max,LAB}`.
    """
    mp = _positive_scalar("proton_mass_gev", proton_mass_gev)
    mpi = _positive_scalar("pion_mass_gev", pion_mass_gev)
    tp = _non_negative_array("tp_gev", tp_gev)
    t_th = pp_pion_threshold(proton_mass_gev=mp, pion_mass_gev=mpi)

    e_min = np.zeros_like(tp, dtype=np.float64)
    e_max = np.zeros_like(tp, dtype=np.float64)
    active = tp >= t_th
    if np.any(active):
        epi_max = pp_pion_max_energy(tp[active], proton_mass_gev=mp, pion_mass_gev=mpi)
        lo, hi = two_photon_energy_bounds(epi_max, mpi)
        e_min[active] = lo
        e_max[active] = hi
    return e_min, e_max


def pp_inelastic_cross_section(
    tp_gev: ArrayLike,
    *,
    proton_mass_gev: float = M_PROTON_GEV,
    pion_mass_gev: float = M_PI0_GEV,
) -> FloatArray:
    """Return total `pp` inelastic cross-section `sigma_inel(T_p)` [mb] (Eq. 1).

    Evaluates `[30.7 - 0.96 ln(T_p/T_th) + 0.18 ln^2(T_p/T_th)] * [1 - (T_th/T_p)^1.9]^3`
    using `-expm1(-1.9 * log1p((T_p - T_th) / T_th))` to avoid threshold cancellation.
    Returns `0.0` for `T_p <= T_p^th`.
    """
    mp = _positive_scalar("proton_mass_gev", proton_mass_gev)
    mpi = _positive_scalar("pion_mass_gev", pion_mass_gev)
    tp = _non_negative_array("tp_gev", tp_gev)
    t_th = pp_pion_threshold(proton_mass_gev=mp, pion_mass_gev=mpi)

    out = np.zeros_like(tp, dtype=np.float64)
    above = tp > t_th
    if np.any(above):
        tp_a = tp[above]
        log_r = np.log1p((tp_a - t_th) / t_th)
        poly = 30.7 - 0.96 * log_r + 0.18 * (log_r * log_r)
        thresh = -np.expm1(-1.9 * log_r)
        out[above] = poly * (thresh * thresh * thresh)
    return out


def pp_single_pi0_cross_section(
    tp_gev: ArrayLike,
    *,
    proton_mass_gev: float = M_PROTON_GEV,
    pion_mass_gev: float = M_PI0_GEV,
) -> FloatArray:
    """Return exclusive single-pion cross-section `sigma_{1pi}(T_p)` [mb] (Eqs. 2-4).

    Implements `sigma_0 * eta^1.95 * (1 + eta + eta^5) * [f_BW(sqrt(s))]^1.86` with
    `sigma_0 = 7.66e-3 mb`, `M_res = 1.1883 GeV`, `Gamma_res = 0.2264 GeV`.
    Returns `0.0` for `T_p <= T_p^th`.
    """
    mp = _positive_scalar("proton_mass_gev", proton_mass_gev)
    mpi = _positive_scalar("pion_mass_gev", pion_mass_gev)
    tp = _non_negative_array("tp_gev", tp_gev)
    t_th = pp_pion_threshold(proton_mass_gev=mp, pion_mass_gev=mpi)

    out = np.zeros_like(tp, dtype=np.float64)
    above = tp > t_th
    if np.any(above):
        tp_a = tp[above]
        s = 2.0 * mp * (tp_a + 2.0 * mp)
        sqrt_s = np.sqrt(s)
        eta = pp_pion_max_cm_momentum(tp_a, proton_mass_gev=mp, pion_mass_gev=mpi) / mpi

        m2 = _M_RES_GEV * _M_RES_GEV
        g2 = _GAMMA_RES_GEV * _GAMMA_RES_GEV
        gamma_bw = np.sqrt(m2 * (m2 + g2))
        k_bw = (
            np.sqrt(8.0) * _M_RES_GEV * _GAMMA_RES_GEV * gamma_bw / (np.pi * np.sqrt(m2 + gamma_bw))
        )
        diff_sq = (sqrt_s - mp) ** 2 - m2
        f_bw = (mp * k_bw) / (diff_sq * diff_sq + m2 * g2)
        out[above] = _SIGMA0_1PI_MB * (eta**1.95) * (1.0 + eta + eta**5) * (f_bw**1.86)
    return out


def pp_two_pi0_cross_section(tp_gev: ArrayLike) -> FloatArray:
    """Return inclusive two-pion channel cross-section `sigma_{2pi}(T_p)` [mb] (Eq. 5).

    Already includes the neutral-pion multiplicity weight `2 sigma(pp -> pp 2pi0) +
    sigma(pp -> {pn, D} pi+ pi0)`. Evaluates `5.7 / (1 + exp(-9.3 * (T_p - 1.4)))` for
    `T_p >= 0.56 GeV` and `0.0` below `0.56 GeV`.
    """
    tp = _non_negative_array("tp_gev", tp_gev)
    out = np.zeros_like(tp, dtype=np.float64)
    active = tp >= 0.56
    if np.any(active):
        out[active] = 5.7 / (1.0 + np.exp(-9.3 * (tp[active] - 1.4)))
    return out


def pp_exclusive_two_pion_fit(tp_gev: ArrayLike, channel: str) -> FloatArray:
    """Return Fig. 3 caption double-logistic fit for exclusive two-pion channels [mb].

    Args:
        tp_gev: Proton kinetic energy in GeV.
        channel: Either `"pp2pi0"` (`pp -> pp 2pi0`) or `"x_pip_pi0"`
            (`pp -> {pn, D} pi+ pi0`).

    Returns:
        Exclusive channel cross-section fit in mb (`0.0` below `0.56 GeV`). Note that the
        `"x_pip_pi0"` fit has a small negative second term (`a_2 = -0.0075 mb`) and should
        not be used below the experimental data coverage (`~0.73 GeV`) as a physical rate.
    """
    tp = _non_negative_array("tp_gev", tp_gev)
    key = channel.strip().lower()
    if key == "pp2pi0":
        params = ((0.88, 15.0, 1.46), (0.023, 15.0, 0.95))
    elif key == "x_pip_pi0":
        params = ((3.8, 9.6, 1.35), (-0.0075, 2.0, 0.8))
    else:
        raise ValueError("channel must be 'pp2pi0' or 'x_pip_pi0'.")
    out = np.zeros_like(tp, dtype=np.float64)
    active = tp >= 0.56
    if np.any(active):
        t_a = tp[active]
        val = np.zeros_like(t_a)
        for a_i, b_i, c_i in params:
            val += a_i / (1.0 + np.exp(-b_i * (t_a - c_i)))
        out[active] = val
    return out


def _eval_mult_eq7(tp: FloatArray, params: _MultiplicityParams, mp: float) -> FloatArray:
    xi = (tp - 3.0) / mp
    if np.any(xi <= 0.0):
        raise ValueError("Eq. (7) multiplicity requires T_p > 3 GeV.")
    return (
        params.a1
        * (xi**params.a4)
        * (1.0 + np.exp(-params.a2 * (xi**params.a5)))
        * (-np.expm1(-params.a3 * (xi**0.25)))
    )


def neutral_pion_multiplicity(
    tp_gev: ArrayLike,
    *,
    model: str = "geant4",
    native_branch: bool = False,
    allow_extrapolation: bool = False,
    proton_mass_gev: float = M_PROTON_GEV,
    pion_mass_gev: float = M_PI0_GEV,
) -> FloatArray:
    """Return average neutral pion multiplicity `<n_pi0>(T_p)` (Eqs. 6-7, Table IV).

    Args:
        tp_gev: Proton kinetic energy in GeV.
        model: High-energy model (`"geant4"`, `"pythia8"`, `"sibyll"`, `"qgsjet"`).
        native_branch: If `False` (default), evaluates the composite prescription
            (Geant4 Eq. 6 on `[1, 5) GeV`, Geant4 Eq. 7 on `[5, T_tran] GeV`, and the
            selected `model` Eq. 7 for `T_p > T_tran`; `0` below `1 GeV`). If `True`,
            evaluates `model`'s native generator branch directly on its own valid range
            (`T_p >= 1` for Geant4, `T_p >= 50` for Pythia 8, `T_p >= 100` for SIBYLL/QGSJET).
        allow_extrapolation: Allow `"geant4"` evaluation above `1e5 GeV`.
        proton_mass_gev: Proton mass in GeV.
        pion_mass_gev: Neutral pion mass in GeV.

    Returns:
        Dimensionless average neutral pion multiplicity `<n_pi0>`.
    """
    mkey = _validate_model(model)
    mp = _positive_scalar("proton_mass_gev", proton_mass_gev)
    mpi = _positive_scalar("pion_mass_gev", pion_mass_gev)
    tp = _non_negative_array("tp_gev", tp_gev)
    _check_geant4_range(tp, mkey, allow_extrapolation)
    t_th = pp_pion_threshold(proton_mass_gev=mp, pion_mass_gev=mpi)

    out = np.zeros_like(tp, dtype=np.float64)
    g4_params = _MULT_TABLE["geant4"]
    m_params = _MULT_TABLE[mkey]

    if native_branch and mkey != "geant4":
        mask = tp >= m_params.t_tran_gev
        if np.any(mask):
            out[mask] = _eval_mult_eq7(tp[mask], m_params, mp)
        return out

    # Geant4 low-mid quadratic Eq. (6): 1 <= T_p < 5 GeV
    mask_mid = (tp >= 1.0) & (tp < 5.0)
    if np.any(mask_mid):
        qp = (tp[mask_mid] - t_th) / mp
        out[mask_mid] = -6.0e-3 + 0.237 * qp - 0.023 * (qp * qp)

    if mkey == "geant4":
        mask_hi = tp >= 5.0
        if np.any(mask_hi):
            out[mask_hi] = _eval_mult_eq7(tp[mask_hi], g4_params, mp)
    else:
        mask_g4_hi = (tp >= 5.0) & (tp <= m_params.t_tran_gev)
        if np.any(mask_g4_hi):
            out[mask_g4_hi] = _eval_mult_eq7(tp[mask_g4_hi], g4_params, mp)
        mask_he = tp > m_params.t_tran_gev
        if np.any(mask_he):
            out[mask_he] = _eval_mult_eq7(tp[mask_he], m_params, mp)

    return out


def inclusive_neutral_pion_cross_section(
    tp_gev: ArrayLike,
    *,
    model: str = "geant4",
    allow_extrapolation: bool = False,
    proton_mass_gev: float = M_PROTON_GEV,
    pion_mass_gev: float = M_PI0_GEV,
) -> FloatArray:
    """Return inclusive `pi0` production cross-section `sigma_pi(T_p)` [mb] (Sec. II.B.4).

    Combines `sigma_{1pi} + sigma_{2pi}` on `[T_p^th, 2) GeV` with
    `sigma_inel(T_p) * <n_pi0>(T_p)` for `T_p >= 2 GeV`.
    """
    mkey = _validate_model(model)
    mp = _positive_scalar("proton_mass_gev", proton_mass_gev)
    mpi = _positive_scalar("pion_mass_gev", pion_mass_gev)
    tp = _non_negative_array("tp_gev", tp_gev)
    _check_geant4_range(tp, mkey, allow_extrapolation)
    t_th = pp_pion_threshold(proton_mass_gev=mp, pion_mass_gev=mpi)

    out = np.zeros_like(tp, dtype=np.float64)
    low = (tp >= t_th) & (tp < 2.0)
    if np.any(low):
        t_low = tp[low]
        out[low] = pp_single_pi0_cross_section(
            t_low, proton_mass_gev=mp, pion_mass_gev=mpi
        ) + pp_two_pi0_cross_section(t_low)

    high = tp >= 2.0
    if np.any(high):
        t_hi = tp[high]
        sig_in = pp_inelastic_cross_section(t_hi, proton_mass_gev=mp, pion_mass_gev=mpi)
        mult = neutral_pion_multiplicity(
            t_hi,
            model=mkey,
            native_branch=False,
            allow_extrapolation=allow_extrapolation,
            proton_mass_gev=mp,
            pion_mass_gev=mpi,
        )
        out[high] = sig_in * mult
    return out


def _eval_peak_high(
    tp: FloatArray, sig_pi: FloatArray, params: _PeakParams, mp: float
) -> FloatArray:
    theta_p = tp / mp
    log_theta = np.log(theta_p)
    return (
        params.b1
        * (theta_p ** (-params.b2))
        * np.exp(params.b3 * (log_theta * log_theta))
        * (sig_pi / mp)
    )


def pp_gamma_peak(
    tp_gev: ArrayLike,
    *,
    model: str = "geant4",
    native_branch: bool = False,
    allow_extrapolation: bool = False,
    proton_mass_gev: float = M_PROTON_GEV,
    pion_mass_gev: float = M_PI0_GEV,
) -> FloatArray:
    """Return peak gamma-ray differential cross-section `A_max(T_p)` [mb GeV^-1] (Eq. 12).

    Uses `b_0 * sigma_pi / E_pi^{max,LAB}` for `T_p^th <= T_p < 1 GeV` (`b_0 = 5.9`) and
    `b_1 * theta_p^{-b_2} * exp(b_3 ln^2(theta_p)) * sigma_pi / m_p` for `T_p >= 1 GeV`
    with Table VII coefficients. When `native_branch=True`, evaluates `sigma_pi` via
    `sigma_inel * <n_pi0>_native` and uses the selected model's own Table VII coefficients
    starting at `T_tran` (for Figs. 9 and 11 comparisons).
    """
    mkey = _validate_model(model)
    mp = _positive_scalar("proton_mass_gev", proton_mass_gev)
    mpi = _positive_scalar("pion_mass_gev", pion_mass_gev)
    tp = _non_negative_array("tp_gev", tp_gev)
    _check_geant4_range(tp, mkey, allow_extrapolation)
    t_th = pp_pion_threshold(proton_mass_gev=mp, pion_mass_gev=mpi)

    out = np.zeros_like(tp, dtype=np.float64)
    if native_branch:
        sig_in = pp_inelastic_cross_section(tp, proton_mass_gev=mp, pion_mass_gev=mpi)
        mult = neutral_pion_multiplicity(
            tp,
            model=mkey,
            native_branch=True,
            allow_extrapolation=allow_extrapolation,
            proton_mass_gev=mp,
            pion_mass_gev=mpi,
        )
        sig_pi = sig_in * mult
        if mkey == "geant4":
            m1 = (tp >= 1.0) & (tp < 5.0)
            if np.any(m1):
                out[m1] = _eval_peak_high(tp[m1], sig_pi[m1], _PEAK_G4_MID, mp)
            m2 = tp >= 5.0
            if np.any(m2):
                out[m2] = _eval_peak_high(tp[m2], sig_pi[m2], _PEAK_TABLE["geant4"], mp)
        else:
            t_tran = _MULT_TABLE[mkey].t_tran_gev
            m_he = tp >= t_tran
            if np.any(m_he):
                out[m_he] = _eval_peak_high(tp[m_he], sig_pi[m_he], _PEAK_TABLE[mkey], mp)
        return out

    sig_pi = inclusive_neutral_pion_cross_section(
        tp,
        model=mkey,
        allow_extrapolation=allow_extrapolation,
        proton_mass_gev=mp,
        pion_mass_gev=mpi,
    )
    low = (tp > t_th) & (tp < 1.0)
    if np.any(low):
        epi_max = pp_pion_max_energy(tp[low], proton_mass_gev=mp, pion_mass_gev=mpi)
        out[low] = _B0_LOW_ENERGY * sig_pi[low] / epi_max

    g4_mid = (tp >= 1.0) & (tp < 5.0)
    if np.any(g4_mid):
        out[g4_mid] = _eval_peak_high(tp[g4_mid], sig_pi[g4_mid], _PEAK_G4_MID, mp)

    if mkey == "geant4":
        g4_hi = tp >= 5.0
        if np.any(g4_hi):
            out[g4_hi] = _eval_peak_high(tp[g4_hi], sig_pi[g4_hi], _PEAK_TABLE["geant4"], mp)
    else:
        t_tran = _MULT_TABLE[mkey].t_tran_gev
        g4_hi = (tp >= 5.0) & (tp <= t_tran)
        if np.any(g4_hi):
            out[g4_hi] = _eval_peak_high(tp[g4_hi], sig_pi[g4_hi], _PEAK_TABLE["geant4"], mp)
        he = tp > t_tran
        if np.any(he):
            out[he] = _eval_peak_high(tp[he], sig_pi[he], _PEAK_TABLE[mkey], mp)
    return out


def pp_gamma_shape_params(
    tp_gev: ArrayLike,
    *,
    model: str = "geant4",
    boundary_convention: str = "prd",
    native_branch: bool = False,
    allow_extrapolation: bool = False,
    proton_mass_gev: float = M_PROTON_GEV,
    pion_mass_gev: float = M_PI0_GEV,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return `(lambda, alpha, beta, gamma)` shape parameters from Table V & Eqs. (14)-(15).

    For `T_p` in the low-energy experimental region (`gamma == 0`), `lambda` is returned
    as `1.0` (unused because the denominator `(1 + X / C)^0 == 1`). When `native_branch=True`,
    Geant4 is restricted to `T_p >= 1 GeV`, and Pythia 8 / SIBYLL / QGSJET use `>= T_tran`
    (the single-generator panel comparison convention for Figs. 4, 9, and 11).
    """
    mkey = _validate_model(model)
    bconv = _validate_boundary(boundary_convention)
    mp = _positive_scalar("proton_mass_gev", proton_mass_gev)
    mpi = _positive_scalar("pion_mass_gev", pion_mass_gev)
    tp = _non_negative_array("tp_gev", tp_gev)
    _check_geant4_range(tp, mkey, allow_extrapolation)
    t_th = pp_pion_threshold(proton_mass_gev=mp, pion_mass_gev=mpi)

    lam = np.ones_like(tp, dtype=np.float64)
    alpha = np.ones_like(tp, dtype=np.float64)
    beta = np.zeros_like(tp, dtype=np.float64)
    gamma = np.zeros_like(tp, dtype=np.float64)

    if native_branch and mkey != "geant4":
        he_p = _SHAPE_HE_TABLE[mkey]
        t_tran = _MULT_TABLE[mkey].t_tran_gev
        mask = tp >= t_tran
        lam[mask] = he_p.lam
        alpha[mask] = he_p.alpha
        beta[mask] = he_p.beta
        gamma[mask] = he_p.gamma
        return lam, alpha, beta, gamma

    if native_branch and mkey == "geant4":
        m_low = np.zeros_like(tp, dtype=bool)
        m_g4_1 = (tp >= 1.0) & (tp <= 4.0)
    elif bconv == "prd":
        m_low = (tp >= t_th) & (tp < 1.0)
        m_g4_1 = (tp >= 1.0) & (tp <= 4.0)
    else:
        m_low = (tp >= t_th) & (tp <= 1.0)
        m_g4_1 = (tp > 1.0) & (tp <= 4.0)

    if np.any(m_low):
        theta_p = tp[m_low] / mp
        beta[m_low] = 3.29 - 0.2 * (theta_p ** (-1.5))
        alpha[m_low] = 1.0
        gamma[m_low] = 0.0
        lam[m_low] = 1.0

    def _mu(t_arr: FloatArray) -> FloatArray:
        q = np.maximum((t_arr - 1.0) / mp, 0.0)
        return 1.25 * (q**1.25) * np.exp(-1.25 * q)

    if np.any(m_g4_1):
        mu_v = _mu(tp[m_g4_1])
        lam[m_g4_1] = 3.00
        alpha[m_g4_1] = 1.0
        beta[m_g4_1] = mu_v + 2.45
        gamma[m_g4_1] = mu_v + 1.45

    m_g4_2 = (tp > 4.0) & (tp <= 20.0)
    if np.any(m_g4_2):
        mu_v = _mu(tp[m_g4_2])
        lam[m_g4_2] = 3.00
        alpha[m_g4_2] = 1.0
        beta[m_g4_2] = 1.5 * mu_v + 4.95
        gamma[m_g4_2] = mu_v + 1.50

    if mkey == "pythia8":
        m_g4_3 = (tp > 20.0) & (tp <= 50.0)
        m_he = tp > 50.0
    else:
        m_g4_3 = (tp > 20.0) & (tp <= 100.0)
        m_he = tp > 100.0

    if np.any(m_g4_3):
        lam[m_g4_3] = 3.00
        alpha[m_g4_3] = 0.5
        beta[m_g4_3] = 4.2
        gamma[m_g4_3] = 1.0

    if np.any(m_he):
        he_p = _SHAPE_HE_TABLE[mkey]
        lam[m_he] = he_p.lam
        alpha[m_he] = he_p.alpha
        beta[m_he] = he_p.beta
        gamma[m_he] = he_p.gamma

    return lam, alpha, beta, gamma


def pp_gamma_shape(
    tp_gev: ArrayLike,
    egamma_gev: ArrayLike,
    *,
    model: str = "geant4",
    boundary_convention: str = "prd",
    native_branch: bool = False,
    allow_extrapolation: bool = False,
    proton_mass_gev: float = M_PROTON_GEV,
    pion_mass_gev: float = M_PI0_GEV,
) -> FloatArray:
    """Return dimensionless spectral shape `F(T_p, E_gamma)` in `[0, 1]` (Eqs. 9, 11, Table V).

    Inputs `tp_gev` and `egamma_gev` broadcast via standard NumPy rules. Strictly `0.0`
    outside `(E_gamma^min, E_gamma^max)` and strictly `1.0` at `E_gamma == m_pi / 2`.
    """
    mkey = _validate_model(model)
    bconv = _validate_boundary(boundary_convention)
    mp = _positive_scalar("proton_mass_gev", proton_mass_gev)
    mpi = _positive_scalar("pion_mass_gev", pion_mass_gev)
    tp = _non_negative_array("tp_gev", tp_gev)
    eg = _positive_array("egamma_gev", egamma_gev)
    _check_geant4_range(tp, mkey, allow_extrapolation)

    tp_b, eg_b = np.broadcast_arrays(tp, eg)
    t_th = pp_pion_threshold(proton_mass_gev=mp, pion_mass_gev=mpi)

    out = np.zeros_like(tp_b, dtype=np.float64)
    e_min, e_max = pp_gamma_energy_bounds(tp_b, proton_mass_gev=mp, pion_mass_gev=mpi)
    if native_branch:
        t_floor = 1.0 if mkey == "geant4" else _MULT_TABLE[mkey].t_tran_gev
        valid = (tp_b >= t_floor) & (eg_b > e_min) & (eg_b < e_max)
    else:
        valid = (tp_b > t_th) & (eg_b > e_min) & (eg_b < e_max)

    if not np.any(valid):
        return out

    tp_v = tp_b[valid]
    eg_v = eg_b[valid]
    epi_max = pp_pion_max_energy(tp_v, proton_mass_gev=mp, pion_mass_gev=mpi)
    y_excess = excess_minimum_parent_energy(eg_v, mpi)
    denom_x = epi_max - mpi
    x_g = y_excess / denom_x

    # Guard tiny float64 overshoot <= 1e-13 right at endpoints while keeping real errors explicit
    tiny_over = (x_g > 1.0) & (x_g <= 1.0 + 1.0e-12)
    x_g = np.where(tiny_over, 1.0, x_g)
    strictly_in = (x_g >= 0.0) & (x_g < 1.0)

    vals = np.zeros_like(x_g, dtype=np.float64)
    if np.any(strictly_in):
        tp_s = tp_v[strictly_in]
        x_s = x_g[strictly_in]
        epi_s = epi_max[strictly_in]
        lam, alpha, beta, gamma = pp_gamma_shape_params(
            tp_s,
            model=mkey,
            boundary_convention=bconv,
            native_branch=native_branch,
            allow_extrapolation=allow_extrapolation,
            proton_mass_gev=mp,
            pion_mass_gev=mpi,
        )
        # Stable 1 - X^alpha: exact 1.0 at X == 0, -expm1(alpha * ln X) for X > 0
        one_minus_xa = np.ones_like(x_s)
        pos_x = x_s > 0.0
        one_minus_xa[pos_x] = -np.expm1(alpha[pos_x] * np.log(x_s[pos_x]))
        numer = one_minus_xa**beta

        c_val = (lam * mpi) / epi_s
        denom = np.where(gamma == 0.0, 1.0, (1.0 + x_s / c_val) ** gamma)
        vals[strictly_in] = numer / denom

    out[valid] = vals
    return out


def pp_gamma_differential_cross_section(
    tp_gev: ArrayLike,
    egamma_gev: ArrayLike,
    *,
    model: str = "geant4",
    boundary_convention: str = "prd",
    native_branch: bool = False,
    allow_extrapolation: bool = False,
    proton_mass_gev: float = M_PROTON_GEV,
    pion_mass_gev: float = M_PI0_GEV,
) -> FloatArray:
    """Return `d sigma_gamma / d E_gamma (T_p, E_gamma) = A_max(T_p) F(T_p, E_gamma)` [mb GeV^-1].

    Implements Kafexhiu et al. (2014) Eq. (8). Inputs `tp_gev` and `egamma_gev` broadcast
    via standard NumPy rules (e.g. `tp_gev[:, None]` against `egamma_gev[None, :]`).
    """
    mkey = _validate_model(model)
    bconv = _validate_boundary(boundary_convention)
    mp = _positive_scalar("proton_mass_gev", proton_mass_gev)
    mpi = _positive_scalar("pion_mass_gev", pion_mass_gev)
    tp = _non_negative_array("tp_gev", tp_gev)
    eg = _positive_array("egamma_gev", egamma_gev)
    _check_geant4_range(tp, mkey, allow_extrapolation)

    a_max = pp_gamma_peak(
        tp,
        model=mkey,
        native_branch=native_branch,
        allow_extrapolation=allow_extrapolation,
        proton_mass_gev=mp,
        pion_mass_gev=mpi,
    )
    f_shape = pp_gamma_shape(
        tp,
        eg,
        model=mkey,
        boundary_convention=bconv,
        native_branch=native_branch,
        allow_extrapolation=allow_extrapolation,
        proton_mass_gev=mp,
        pion_mass_gev=mpi,
    )
    return a_max * f_shape


def pp_delta_approx_differential_cross_section(
    tp_gev: ArrayLike,
    egamma_gev: ArrayLike,
    *,
    k_pi: float = 0.17,
    proton_mass_gev: float = M_PROTON_GEV,
    pion_mass_gev: float = M_PI0_GEV,
) -> FloatArray:
    """Return delta-function approximation `d sigma_gamma / d E_gamma` [mb GeV^-1] (Eq. 29).

    Assumes `d sigma_pi / d E_pi = sigma_inel(T_p) * delta(E_pi - K_pi T_p)` (default
    `K_pi = 0.17`) followed by isotropic `pi0 -> 2 gamma` decay Eq. (13), producing a
    top-hat of height `2 * sigma_inel(T_p) / sqrt((K_pi T_p)^2 - m_pi^2)` for
    `Y_gamma <= K_pi T_p` (requiring `T_p > m_pi / K_pi ~ 0.794 GeV`).
    """
    k = _positive_scalar("k_pi", k_pi)
    mp = _positive_scalar("proton_mass_gev", proton_mass_gev)
    mpi = _positive_scalar("pion_mass_gev", pion_mass_gev)
    tp = _non_negative_array("tp_gev", tp_gev)
    eg = _positive_array("egamma_gev", egamma_gev)

    tp_b, eg_b = np.broadcast_arrays(tp, eg)
    e_pi = k * tp_b
    y_excess = excess_minimum_parent_energy(eg_b, mpi)
    valid = (e_pi > mpi) & (y_excess <= (e_pi - mpi))
    out = np.zeros_like(tp_b, dtype=np.float64)
    if np.any(valid):
        tp_v = tp_b[valid]
        epi_v = e_pi[valid]
        sig_in = pp_inelastic_cross_section(tp_v, proton_mass_gev=mp, pion_mass_gev=mpi)
        p_pi = np.sqrt((epi_v - mpi) * (epi_v + mpi))
        out[valid] = (2.0 * sig_in) / p_pi
    return out
