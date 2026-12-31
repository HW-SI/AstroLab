"""Magnetized turbulent AGN corona plasma, stochastic Fokker-Planck & emission.

Implements the Murase, Kimura & Meszaros (2020) / Murase et al. (2026) / Wei et al.
(2026) magnetically powered turbulent AGN corona model:

- Explicit Schwarzschild radius ``R_S = 2 r_g`` (note: Karavola et al. 2025
  dimensionless radius satisfies ``R_tilde_Karavola = 2 * R_cal_Wei``).
- Eddington-ratio-dependent coronal compactness ``R_cal(lambda_Edd)`` (power-law
  and step-function prescriptions, clamped to ``[3, 30]``).
- Empirical coronal X-ray parameters ``(Gamma_X, eps_{X,cut}, k_B T_e, tau_T)``
  and combined thermal Comptonized X-ray + multi-temperature optical/UV disk
  target photon field.
- Virial two-temperature plasma closure ``U_B = P_th / beta``, proton
  magnetization ``sigma_p = (3 R_cal beta)^-1``, relativistic Alfven velocity
  ``V_A``, infall and dissipation timescales, and magnetic luminosity ``L_B``.
- Conservative Chang-Cooper (1970) steady-state Fokker-Planck solver in
  ``y = ln(eps_p)`` with strict positivity and exact discrete particle
  conservation, coupled to ``astrolab.photomeson`` (p-gamma, Bethe-Heitler,
  pion/muon synchrotron cooling) and ``astrolab.hadronic_pp`` (inelastic pp).

Scope boundary
--------------
Returns source-frame all-flavor hadronic neutrino SEDs ``eps_nu L_{eps_nu}``
and thermal Comptonized coronal X-ray SEDs ``eps_gamma L_{eps_gamma}^{(th)}``.
Primary nonthermal electron/positron injection and full electromagnetic
pair cascades (``AMES`` escaping 1-100 MeV gamma rays) are not modeled here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import solve_banded

from astrolab.coronal_reconnection import gravitational_radius_cm
from astrolab.hadronic_pp import M_PROTON_GEV, pp_inelastic_cross_section
from astrolab.photomeson import (
    C_CGS,
    GEV_TO_ERG,
    M_E_ERG,
    M_P_ERG,
    SIGMA_T_CM2,
    bethe_heitler_loss_rate,
    neutrino_meson_cooling_suppression,
    photomeson_loss_rate,
)

FloatArray = NDArray[np.float64]

E_CHARGE_ESU: float = 4.80320425e-10
KEV_TO_ERG: float = 1.602176634e-9
KEV_TO_GEV: float = 1.0e-6
L_EDD_PER_MSUN_ERG_S: float = 1.26e38
SIGMA_SB_CGS: float = 5.670374419e-5
K_B_ERG_K: float = 1.380649e-16
MB_TO_CM2: float = 1.0e-27


@dataclass(frozen=True)
class TurbulentCoronaState:
    """Physical state of a magnetically powered turbulent AGN corona."""

    l_x_erg_s: float
    l_bol_erg_s: float
    lambda_edd: float
    m_bh_msun: float
    r_s_cm: float
    r_cal: float
    r_cor_cm: float
    h_cm: float
    volume_cm3: float
    gamma_x: float
    eps_x_cut_kev: float
    kt_e_kev: float
    tau_t: float
    n_p_cm3: float
    kt_p_erg: float
    p_th_erg_cm3: float
    b_gauss: float
    sigma_p: float
    v_a_cm_s: float
    v_fall_cm_s: float
    t_fall_s: float
    t_diss_s: float
    l_b_erg_s: float
    l_b_nr_erg_s: float


@dataclass(frozen=True)
class TurbulentCoronaSpectrum:
    """Standardized source-frame multimessenger spectrum & proton diagnostics."""

    state: TurbulentCoronaState
    eps_p_gev: FloatArray  # proton energy grid [GeV]
    u_p_cm3: FloatArray  # steady-state dn_p / d ln(eps_p) [cm^-3]
    t_acc_s: FloatArray
    t_cool_s: FloatArray
    t_esc_s: FloatArray
    eps_nu_gev: FloatArray  # source-frame neutrino grid [GeV]
    nu_sed_erg_s: FloatArray  # all-flavor eps_nu L_{eps_nu} [erg s^-1]
    eps_gamma_gev: FloatArray  # source-frame thermal X-ray grid [GeV]
    thermal_xray_sed_erg_s: FloatArray  # thermal eps_gamma L_{eps_gamma} [erg s^-1]
    p_cr_over_p_th: float
    xi_cr_x: float
    eps_nu_peak_gev: float
    l_nu_1_100_tev_erg_s: float


def schwarzschild_radius_cm(m_bh_msun: ArrayLike) -> FloatArray:
    """Schwarzschild radius ``R_S = 2 G M_BH / c^2 = 2 r_g`` [cm]."""
    return 2.0 * np.asarray(gravitational_radius_cm(m_bh_msun), dtype=np.float64)


def coronal_radius_powerlaw(
    lambda_edd: ArrayLike,
    *,
    r_ref: float = 3.0,
    lambda_ref: float = 0.46,
    slope: float = -0.42,
    r_bounds: tuple[float, float] = (3.0, 30.0),
) -> FloatArray:
    """Power-law coronal compactness ``R_cal = R_cor / R_S`` (Wei+2026 Eq. 15)."""
    lam = np.asarray(lambda_edd, dtype=np.float64)
    val = r_ref * np.power(lam / lambda_ref, slope)
    return np.clip(val, r_bounds[0], r_bounds[1])


def coronal_radius_step(
    lambda_edd: ArrayLike,
    *,
    lambda_break: float = 0.4,
    r_low: float = 30.0,
    r_high: float = 3.0,
) -> FloatArray:
    """Step-function coronal compactness ``R_cal = R_cor / R_S`` (Wei+2026 Eq. 16)."""
    lam = np.asarray(lambda_edd, dtype=np.float64)
    return np.where(lam < lambda_break, r_low, r_high).astype(np.float64)


def coronal_xray_parameters(lambda_edd: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Empirical coronal ``(Gamma_X, eps_{X,cut} [keV], tau_T)`` (Murase+2026 Eqs. 3-6)."""
    lam = np.asarray(lambda_edd, dtype=np.float64)
    log_lam = np.log10(lam)
    gamma_x = 0.167 * log_lam + 2.0
    eps_x_cut_kev = np.maximum(-74.0 * log_lam + 150.0, 20.0)
    kt_e_kev = 0.5 * eps_x_cut_kev
    tau_t = np.power(10.0, (2.16 - gamma_x) / 1.06) * np.power(kt_e_kev, -0.3)
    return (
        np.asarray(gamma_x, dtype=np.float64),
        np.asarray(eps_x_cut_kev, dtype=np.float64),
        np.asarray(tau_t, dtype=np.float64),
    )


def build_turbulent_corona_state(
    l_x_erg_s: float,
    lambda_edd: float,
    *,
    k_x: float,
    r_cal: float,
    alpha: float = 0.1,
    beta: float = 1.0,
    zeta_e: float = 1.0,
) -> TurbulentCoronaState:
    """Construct physical plasma and magnetic state of an AGN corona."""
    if l_x_erg_s <= 0.0 or lambda_edd <= 0.0 or k_x <= 0.0 or r_cal <= 0.0 or beta <= 0.0:
        raise ValueError("l_x_erg_s, lambda_edd, k_x, r_cal, and beta must be positive.")

    l_bol = k_x * l_x_erg_s
    m_bh_msun = l_bol / (L_EDD_PER_MSUN_ERG_S * lambda_edd)
    r_s = float(schwarzschild_radius_cm(m_bh_msun))
    r_cor = r_cal * r_s
    h_cm = r_cor / float(np.sqrt(3.0))
    volume = 2.0 * np.pi * (r_cor**2) * h_cm

    gx_arr, ecut_arr, tau_arr = coronal_xray_parameters(lambda_edd)
    gamma_x, eps_x_cut_kev, tau_t = float(gx_arr), float(ecut_arr), float(tau_arr)
    kt_e_kev = 0.5 * eps_x_cut_kev

    n_p = tau_t / (zeta_e * SIGMA_T_CM2 * h_cm)
    kt_p_erg = M_P_ERG / (6.0 * r_cal)
    p_th = n_p * kt_p_erg
    b_gauss = float(np.sqrt(8.0 * np.pi * p_th / beta))
    u_b = (b_gauss**2) / (8.0 * np.pi)
    sigma_p = (b_gauss**2) / (4.0 * np.pi * n_p * (M_P_ERG + zeta_e * M_E_ERG))
    v_a = C_CGS * float(np.sqrt(sigma_p / (1.0 + sigma_p)))
    v_k = C_CGS / float(np.sqrt(2.0 * r_cal))
    v_fall = alpha * v_k
    t_fall = r_cor / v_fall
    t_diss = h_cm / v_a

    l_b = volume * u_b / t_diss
    l_edd_m = L_EDD_PER_MSUN_ERG_S * m_bh_msun
    l_b_nr = (1.0 / 6.0) * tau_t * (1.0 / zeta_e) * (r_cal ** (-0.5)) * (beta ** (-1.5)) * l_edd_m

    return TurbulentCoronaState(
        l_x_erg_s=float(l_x_erg_s),
        l_bol_erg_s=float(l_bol),
        lambda_edd=float(lambda_edd),
        m_bh_msun=float(m_bh_msun),
        r_s_cm=r_s,
        r_cal=float(r_cal),
        r_cor_cm=r_cor,
        h_cm=h_cm,
        volume_cm3=volume,
        gamma_x=gamma_x,
        eps_x_cut_kev=eps_x_cut_kev,
        kt_e_kev=kt_e_kev,
        tau_t=tau_t,
        n_p_cm3=n_p,
        kt_p_erg=kt_p_erg,
        p_th_erg_cm3=p_th,
        b_gauss=b_gauss,
        sigma_p=sigma_p,
        v_a_cm_s=v_a,
        v_fall_cm_s=v_fall,
        t_fall_s=t_fall,
        t_diss_s=t_diss,
        l_b_erg_s=l_b,
        l_b_nr_erg_s=l_b_nr,
    )


def coronal_target_photon_field(
    state: TurbulentCoronaState,
    eps_gamma_erg: ArrayLike,
    *,
    eta_rad: float = 0.1,
    eps_x_min_kev: float = 0.1,
    f_disk_gt_2ev: float = 0.50,
) -> tuple[FloatArray, FloatArray]:
    """Combined coronal X-ray + optical/UV disk target field ``dn/dE`` [cm^-3 erg^-1].

    Also returns the thermal Comptonized X-ray spectral luminosity
    ``eps L_eps^{(th)}`` [erg s^-1] normalized to ``state.l_x_erg_s`` on 2-10 keV.
    Follows Murase et al. (2026) Eqs. (7)-(8):

    - The Comptonized X-ray spectrum rolls off exponentially below
      ``max(eps_disk_cut, eps_x_min_kev)`` so it does not double-count the
      optical/UV disk template at 2-100 eV.
    - The disk luminosity above 2 eV is parameterized as
      ``L_disk(>2 eV) = f_disk_gt_2ev * max(L_bol - L_cor, 0)`` (default
      ``0.50``, excluding dust-torus IR below 2 eV so ``L_disk + L_cor < L_bol``),
      with multi-temperature blackbody cutoff ``eps_disk_cut = 2.8 k_B T_disk``.
      This analytical disk template replaces the tabulated Ho (2008) optical/UV
      SED switch near ``lambda_Edd = 0.1`` used in ``AMES``.
    """
    eg = np.asarray(eps_gamma_erg, dtype=np.float64)
    ecut_erg = state.eps_x_cut_kev * KEV_TO_ERG

    # Disk blackbody cutoff energy (Murase+2026 Eq. 7, inner edge 3 R_S)
    t_disk_k = 0.49 * np.power(
        state.l_bol_erg_s / (144.0 * np.pi * SIGMA_SB_CGS * eta_rad * state.r_s_cm**2), 0.25
    )
    e_disk_cut = max(2.8 * K_B_ERG_K * t_disk_k, 1.0e-12)
    e_x_lo = max(e_disk_cut, eps_x_min_kev * KEV_TO_ERG)

    e_2_10 = np.geomspace(2.0 * KEV_TO_ERG, 10.0 * KEV_TO_ERG, 48)
    raw_2_10 = (
        np.power(e_2_10, 1.0 - state.gamma_x)
        * np.exp(-e_2_10 / ecut_erg)
        * np.exp(-e_x_lo / e_2_10)
    )
    norm_x = state.l_x_erg_s / float(np.trapezoid(raw_2_10, e_2_10))
    l_eps_x = (
        norm_x * np.power(eg, 1.0 - state.gamma_x) * np.exp(-eg / ecut_erg) * np.exp(-e_x_lo / eg)
    )

    l_cor = float(np.trapezoid(l_eps_x, eg))
    l_disk = max(state.l_bol_erg_s - l_cor, 0.0)

    # Photons above 2 eV carry f_disk_gt_2ev of the non-coronal bolometric luminosity
    # (excluding dust-torus IR below 2 eV, per Murase+2026 Sec. 2.1: L_disk + L_cor < L_bol).
    mask_uv = eg >= 2.0e-3 * KEV_TO_ERG  # >= 2 eV
    raw_disk = np.where(mask_uv, np.power(eg, 1.0 / 3.0) * np.exp(-eg / e_disk_cut), 0.0)
    disk_int = float(np.trapezoid(raw_disk, eg))
    l_eps_disk = (f_disk_gt_2ev * l_disk / max(disk_int, 1.0e-300)) * raw_disk

    # Energy density U = (1 + tau_T)(L_disk + L_cor) / (2 pi R_cor^2 c)
    geom = 2.0 * np.pi * (state.r_cor_cm**2) * C_CGS
    dn_de = (1.0 + state.tau_t) * (l_eps_x + l_eps_disk) / (eg * geom)
    thermal_xray_sed = eg * l_eps_x
    return np.asarray(dn_de, dtype=np.float64), np.asarray(thermal_xray_sed, dtype=np.float64)


def thermal_xray_sed_grid(
    log_lx_grid: ArrayLike,
    log_lambda_grid: ArrayLike,
    eps_gamma_gev: ArrayLike,
    *,
    eps_x_min_kev: float = 0.1,
) -> FloatArray:
    """Evaluate exact unclipped thermal Comptonized X-ray SEDs on full ``(x, u)`` grid.

    Returns ``eps L_eps^{(th)}`` [erg s^-1] with shape ``(N_x, N_u, N_gamma)``,
    normalized to intrinsic ``L_X = 10^x`` on 2-10 keV for every ``(L_X, lambda_Edd)``
    point without boundary clamping.
    """
    xg = np.asarray(log_lx_grid, dtype=np.float64)
    ug = np.asarray(log_lambda_grid, dtype=np.float64)
    eg_erg = np.asarray(eps_gamma_gev, dtype=np.float64) * GEV_TO_ERG

    lx_arr = np.power(10.0, xg)
    lam_arr = np.power(10.0, ug)
    gx_arr, ecut_kev_arr, _ = coronal_xray_parameters(lam_arr)
    e_2_10 = np.geomspace(2.0 * KEV_TO_ERG, 10.0 * KEV_TO_ERG, 48)
    e_x_lo = eps_x_min_kev * KEV_TO_ERG

    unit_sed = np.empty((ug.size, eg_erg.size), dtype=np.float64)
    for iu in range(ug.size):
        gx = float(gx_arr[iu])
        ecut = float(ecut_kev_arr[iu]) * KEV_TO_ERG
        raw_2_10 = np.power(e_2_10, 1.0 - gx) * np.exp(-e_2_10 / ecut) * np.exp(-e_x_lo / e_2_10)
        norm_unit = 1.0 / float(np.trapezoid(raw_2_10, e_2_10))
        l_eps_unit = (
            norm_unit
            * np.power(eg_erg, 1.0 - gx)
            * np.exp(-eg_erg / ecut)
            * np.exp(-e_x_lo / eg_erg)
        )
        unit_sed[iu] = eg_erg * l_eps_unit

    return np.asarray(lx_arr[:, None, None] * unit_sed[None, :, :], dtype=np.float64)


def stochastic_acceleration_timescale(
    eps_p_erg: ArrayLike,
    state: TurbulentCoronaState,
    *,
    q: float,
    eta_tur: float,
) -> FloatArray:
    """Turbulent stochastic acceleration time ``t_acc(eps_p)`` [s] (Murase+2026 Eq. 16)."""
    ep = np.asarray(eps_p_erg, dtype=np.float64)
    r_l = ep / (E_CHARGE_ESU * state.b_gauss)
    return (
        eta_tur
        * ((C_CGS / state.v_a_cm_s) ** 2)
        * (state.h_cm / C_CGS)
        * np.power(r_l / state.h_cm, 2.0 - q)
    )


def spatial_diffusion_timescale(
    eps_p_erg: ArrayLike,
    state: TurbulentCoronaState,
    *,
    q: float,
    eta_tur: float,
) -> FloatArray:
    """Spatial diffusive escape time ``t_diff = H^2 / D_R`` [s] (Murase+2026 Eq. 19)."""
    ep = np.asarray(eps_p_erg, dtype=np.float64)
    r_l = ep / (E_CHARGE_ESU * state.b_gauss)
    l_coh = state.h_cm / 6.0
    if abs(q - 5.0 / 3.0) < 0.05:
        eta_r = 16.0 / eta_tur
        d_r = (C_CGS * state.h_cm / eta_r) * np.power(r_l / l_coh, 2.0 - q)
    else:
        eta_r = 98.0
        q_prime = np.where(r_l <= l_coh, 1.5, 0.0)
        d_r = (C_CGS * state.h_cm / eta_r) * np.power(r_l / l_coh, 2.0 - q_prime)
    return (state.h_cm**2) / d_r


def solve_chang_cooper_steady_state(
    y_grid: ArrayLike,
    rate_acc_s: ArrayLike,
    rate_cool_s: ArrayLike,
    rate_esc_s: ArrayLike,
    q_inj_y: ArrayLike,
) -> FloatArray:
    """Solve steady-state Fokker-Planck equation via conservative Chang-Cooper scheme.

    Solves for ``u(y) = eps * n_eps = dn/d(ln eps)`` on a uniform grid ``y = ln(eps)``:

        ``d/dy [ A(y) du/dy + (r_cool(y) - 3 A(y)) u ] - r_esc(y) u + q_inj_y = 0``

    with zero-flux boundaries ``J_{-1/2} = J_{N-1/2} = 0``, where
    ``A(y) = D_eps / eps^2 = t_acc^-1``. Guarantees strict non-negativity
    (M-matrix structure) and exact discrete particle balance
    ``sum_i (r_esc[i] * u[i]) dy = sum_i q_inj_y[i] dy``.
    """
    y = np.asarray(y_grid, dtype=np.float64)
    a_arr = np.asarray(rate_acc_s, dtype=np.float64)
    r_cool = np.asarray(rate_cool_s, dtype=np.float64)
    r_esc = np.asarray(rate_esc_s, dtype=np.float64)
    rhs = np.asarray(q_inj_y, dtype=np.float64)

    n = y.size
    dy = float(y[1] - y[0])
    if not np.allclose(np.diff(y), dy, rtol=1e-6):
        raise ValueError("y_grid must be uniformly spaced.")

    b_drift = r_cool - 3.0 * a_arr
    a_h = 0.5 * (a_arr[:-1] + a_arr[1:])
    b_h = 0.5 * (b_drift[:-1] + b_drift[1:])

    w = (b_h * dy) / np.maximum(a_h, 1.0e-300)
    delta = np.where(
        np.abs(w) < 1.0e-4,
        0.5 - w / 12.0 + (w**3) / 720.0,
        np.where(
            w > 50.0,
            1.0 / w,
            np.where(
                w < -50.0,
                1.0 + 1.0 / w,
                1.0 / w - 1.0 / np.expm1(np.clip(w, -50.0, 50.0)),
            ),
        ),
    )

    c_plus = a_h / dy + b_h * (1.0 - delta)
    c_minus = a_h / dy - b_h * delta

    ab = np.zeros((3, n), dtype=np.float64)
    ab[1, :] = r_esc.copy()
    ab[1, :-1] += c_minus / dy
    ab[1, 1:] += c_plus / dy
    ab[0, 1:] = -c_plus / dy
    ab[2, :-1] = -c_minus / dy

    u_sol = np.asarray(solve_banded((1, 1), ab, rhs), dtype=np.float64)
    u_peak = float(np.max(u_sol)) if u_sol.size > 0 else 0.0
    u_min = float(np.min(u_sol)) if u_sol.size > 0 else 0.0
    if u_peak > 0.0 and u_min < -1.0e-10 * u_peak:
        raise RuntimeError(
            f"Chang-Cooper solve produced negative instability: "
            f"min={u_min:.3e}, max={u_peak:.3e}."
        )
    # Zero only sub-roundoff floating-point dust (|u| <= 1e-10 * peak) after instability check
    return np.where(u_sol < 0.0, 0.0, u_sol)


def compute_turbulent_corona_spectrum(
    l_x_erg_s: float,
    lambda_edd: float,
    *,
    k_x: float,
    r_cal: float,
    q: float,
    eta_tur: float,
    f_inj_1tev: float,
    alpha: float = 0.1,
    beta: float = 1.0,
    eps_inj_gev: float = 1.0e3,
    n_p_grid: int = 109,
    n_gamma_grid: int = 140,
    n_pg_quad: int = 64,
    eps_x_min_kev: float = 0.1,
    f_disk_gt_2ev: float = 0.50,
    include_pgamma: bool = True,
    include_pp: bool = True,
    include_meson_cooling: bool = True,
) -> TurbulentCoronaSpectrum:
    """Compute steady-state proton distribution, all-flavor neutrino & thermal X-ray SEDs."""
    state = build_turbulent_corona_state(
        l_x_erg_s, lambda_edd, k_x=k_x, r_cal=r_cal, alpha=alpha, beta=beta
    )

    eps_g_gev = np.geomspace(2.0e-9, 1.0e-2, n_gamma_grid)  # 2 eV to 10 MeV
    eps_g_erg = eps_g_gev * GEV_TO_ERG
    dn_de_erg, thermal_xray_sed = coronal_target_photon_field(
        state, eps_g_erg, eps_x_min_kev=eps_x_min_kev, f_disk_gt_2ev=f_disk_gt_2ev
    )

    eps_p_gev = np.geomspace(1.0, 1.0e9, n_p_grid)
    eps_p_erg = eps_p_gev * GEV_TO_ERG
    y = np.log(eps_p_gev)
    dy = float(y[1] - y[0])

    t_acc = stochastic_acceleration_timescale(eps_p_erg, state, q=q, eta_tur=eta_tur)
    t_diff = spatial_diffusion_timescale(eps_p_erg, state, q=q, eta_tur=eta_tur)
    r_esc = (1.0 / state.t_fall_s) + (1.0 / t_diff)

    r_pg = (
        photomeson_loss_rate(eps_p_erg, eps_g_erg, dn_de_erg, n_bar=n_pg_quad)
        if include_pgamma
        else np.zeros_like(eps_p_erg)
    )
    r_bh = (
        bethe_heitler_loss_rate(eps_p_erg, eps_g_erg, dn_de_erg, n_k=n_pg_quad)
        if include_pgamma
        else np.zeros_like(eps_p_erg)
    )
    tp_gev = np.maximum(eps_p_gev - M_PROTON_GEV, 0.0)
    r_pp = (
        0.5 * state.n_p_cm3 * C_CGS * (pp_inelastic_cross_section(tp_gev) * MB_TO_CM2)
        if include_pp
        else np.zeros_like(eps_p_erg)
    )
    r_syn = (
        (4.0 / 3.0)
        * SIGMA_T_CM2
        * C_CGS
        * ((M_E_ERG / M_P_ERG) ** 2)
        * ((state.b_gauss**2) / (8.0 * np.pi))
        * (eps_p_erg / (M_P_ERG**2))
    )
    r_cool = r_pg + r_bh + r_pp + r_syn

    # Exact two-point conservative seed deposition at eps_inj_gev:
    # conserves BOTH particle rate Ndot_inj = f_inj*L_X/eps_inj AND energy rate f_inj*L_X.
    eps_inj_erg = eps_inj_gev * GEV_TO_ERG
    ndot_inj = f_inj_1tev * state.l_x_erg_s / eps_inj_erg
    q_y = np.zeros(n_p_grid, dtype=np.float64)
    k_hi = int(np.searchsorted(eps_p_gev, eps_inj_gev, side="right"))
    if k_hi <= 0:
        q_y[0] = (ndot_inj / state.volume_cm3) / dy
    elif k_hi >= n_p_grid:
        q_y[-1] = (ndot_inj / state.volume_cm3) / dy
    else:
        k_lo = k_hi - 1
        w_hi = (eps_inj_gev - eps_p_gev[k_lo]) / (eps_p_gev[k_hi] - eps_p_gev[k_lo])
        w_lo = 1.0 - w_hi
        q_y[k_lo] = w_lo * (ndot_inj / state.volume_cm3) / dy
        q_y[k_hi] = w_hi * (ndot_inj / state.volume_cm3) / dy

    u_p = solve_chang_cooper_steady_state(y, 1.0 / t_acc, r_cool, r_esc, q_y)

    p_cr = (1.0 / 3.0) * float(np.trapezoid(u_p * eps_p_erg, y))
    p_cr_over_p_th = p_cr / state.p_th_erg_cm3
    l_cr = state.volume_cm3 * float(np.trapezoid(u_p * eps_p_erg * (r_cool + r_esc), y))
    xi_cr_x = l_cr / state.l_x_erg_s

    # All-flavor neutrino SED: E_nu ~ 0.05 E_p with pion/muon synchrotron cooling.
    # Fractions of energy-loss rates (r_pg and r_pp ALREADY include inelasticity kappa):
    # - p-gamma: 1/2 charged-pion channel x 3/4 neutrino share = 3/8
    # - pp: 2/3 charged-pion channel x 3/4 neutrino share = 1/2
    eps_nu_gev = 0.05 * eps_p_gev
    eps_nu_erg = eps_nu_gev * GEV_TO_ERG
    f_mes = (
        neutrino_meson_cooling_suppression(eps_nu_erg, state.b_gauss, mode="branching")
        if include_meson_cooling
        else np.ones_like(eps_nu_erg)
    )
    nu_sed = state.volume_cm3 * u_p * eps_p_erg * (0.375 * r_pg + 0.5 * r_pp) * f_mes

    # Diagnostics
    eps_nu_peak_gev = float(eps_nu_gev[int(np.argmax(nu_sed))]) if np.max(nu_sed) > 0.0 else 0.0
    in_1_100 = (eps_nu_gev >= 1.0e3) & (eps_nu_gev <= 1.0e5)
    l_nu_1_100 = (
        float(np.trapezoid(nu_sed[in_1_100], np.log(eps_nu_gev[in_1_100])))
        if int(np.sum(in_1_100)) >= 2
        else 0.0
    )

    return TurbulentCoronaSpectrum(
        state=state,
        eps_p_gev=eps_p_gev,
        u_p_cm3=u_p,
        t_acc_s=t_acc,
        t_cool_s=1.0 / np.maximum(r_cool, 1.0e-300),
        t_esc_s=1.0 / np.maximum(r_esc, 1.0e-300),
        eps_nu_gev=eps_nu_gev,
        nu_sed_erg_s=nu_sed,
        eps_gamma_gev=eps_g_gev,
        thermal_xray_sed_erg_s=thermal_xray_sed,
        p_cr_over_p_th=p_cr_over_p_th,
        xi_cr_x=xi_cr_x,
        eps_nu_peak_gev=eps_nu_peak_gev,
        l_nu_1_100_tev_erg_s=l_nu_1_100,
    )
