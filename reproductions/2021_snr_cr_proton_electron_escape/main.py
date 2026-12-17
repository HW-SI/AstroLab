"""Cold-run reproduction of Cristofari, Blasi & Caprioli (2021), A&A 650, A62.

Computes time-dependent supernova remnant (SNR) shock dynamics (Type Ia, II,
and II*), cosmic-ray-driven magnetic field amplification (Bell non-resonant,
Amato-Blasi resonant, Morlino-Caprioli modified resonant, and hybrid PIC),
time-dependent DSA proton and electron spectra with exact characteristic
downstream adiabatic + synchrotron/IC cooling, upstream escape, local slopes
q(p), and proton-electron spectral slope differences Delta q(p).

Strictly cold: never reads reference/ or outputs/.

Usage:
    python reproductions/2021_snr_cr_proton_electron_escape/main.py --scale test
    python reproductions/2021_snr_cr_proton_electron_escape/main.py --scale default
    python reproductions/2021_snr_cr_proton_electron_escape/main.py --scale paper
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import astropy.constants as const
import numpy as np
from scipy import optimize

from astrolab import cr_kinematics as crk
from astrolab import diffusive_shock_acceleration as dsa
from astrolab import leptonic_radiation as lr
from astrolab import momentum_characteristics as mc
from astrolab import spherical_blast_wave as sbw
from astrolab._io import add_output_argument, output_directory

# Physical constants in Gaussian cgs units.
C_CGS: float = lr.C_CGS
M_P_G: float = dsa.M_P_G
M_E_G: float = dsa.M_E_G
M_SUN_G: float = float(const.M_sun.cgs.value)
PC_TO_CM: float = lr.PC_TO_CM
YR_TO_S: float = lr.YR_TO_S
KYR_TO_S: float = 1.0e3 * YR_TO_S
K_B_ERG_K: float = lr.K_B_ERG_K
P_UNIT_MPC: float = M_P_G * C_CGS  # 1 m_p c in g cm s^-1

# Ambient medium & radiation constants (Sec. 2 & Sec. 4).
MEAN_MASS_FACTOR: float = 1.27  # m = 1.27 m_p (Sec. 4)
MEAN_PARTICLE_MASS_G: float = MEAN_MASS_FACTOR * M_P_G
T_CMB_K: float = 2.7255
U_CMB_ERG_CM3: float = lr.A_RAD_CGS * (T_CMB_K**4)
B0_ISM_G: float = 3.0e-6  # Unperturbed ISM field B_0 = 3 uG
XI_CR_STD: float = 0.1  # Acceleration efficiency xi_CR = 0.1
CHI_INJ_STD: float = 3.0  # Minimum momentum p_min = chi * m_p * v_sh
COMPRESSION_STD: float = 4.0  # Strong shock gas compression ratio r = 4
GAMMA_AD_STD: float = 5.0 / 3.0  # Monatomic adiabatic index
K_EP_STD: float = 1.0e-4  # Reference electron-to-proton ratio (in 1e-4 .. 1e-2)

# Pre-registered computation scales.
SCALES: dict[str, dict[str, int]] = {
    "test": {"n_t": 240, "n_p": 160, "n_r_csm": 320},
    "default": {"n_t": 800, "n_p": 360, "n_r_csm": 800},
    "paper": {"n_t": 2400, "n_p": 720, "n_r_csm": 1600},
}


def compute_local_slope(
    p_mc: np.ndarray,
    n_spec: np.ndarray,
    *,
    h_dex: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute local momentum-space slope `q(p) = -d ln N / d ln p` and validity mask.

    When `h_dex` is `None`, evaluates the centered logarithmic derivative on
    positive values. When `h_dex > 0`, evaluates the backward finite difference
    `4 - [log10(p^4 N(p)) - log10(p^4 N(p * 10^-h))] / h` matching the paper's
    plotting diagnostic (`h = 0.1` for protons, `h = 0.2` for electrons).

    Returns:
        Tuple `(slope, valid)` where `slope` is finite (`0.0` where `valid` is
        `False`) and `valid` marks momenta with resolvable positive spectrum support.
    """
    log_p = np.log10(p_mc)
    pos = n_spec > 1.0e-300
    slope = np.zeros_like(p_mc, dtype=np.float64)
    valid = np.zeros(p_mc.shape, dtype=bool)
    if np.count_nonzero(pos) < 3:
        return slope, valid

    lp = log_p[pos]
    ly = np.log10(np.maximum(n_spec[pos], 1.0e-300))
    if h_dex is None:
        slope[pos] = -np.gradient(ly, lp)
        valid[pos] = np.isfinite(slope[pos])
    else:
        y4 = 4.0 * lp + ly
        lp_shift = lp - h_dex
        in_range = lp_shift >= lp[0]
        if np.any(in_range):
            y4_shift = np.interp(lp_shift[in_range], lp, y4)
            q_sub = 4.0 - (y4[in_range] - y4_shift) / h_dex
            idx_pos = np.where(pos)[0]
            idx_ok = idx_pos[in_range]
            fin = np.isfinite(q_sub)
            slope[idx_ok[fin]] = q_sub[fin]
            valid[idx_ok[fin]] = True
    return slope, valid


def compute_vink_magnetic_field_benchmark() -> dict[str, np.ndarray | float]:
    """Compute Fig. 1 downstream magnetization `B_2^2 / (8 pi rho)` vs. `v_sh`."""
    v_km_s = np.geomspace(1.0e3, 5.0e4, 120)
    v_cm_s = v_km_s * 1.0e5
    rho_ism = 1.0 * MEAN_PARTICLE_MASS_G
    r_ref = 3.0 * PC_TO_CM  # Representative young-SNR radius for self-consistent exact I(X)

    # 1. Fixed-I effective curves implied by Fig. 1 vector extraction (I=14 for a=4, I=20/3 for 4.3)
    _, b2_b4_fig1 = dsa.bell_amplified_field(
        rho_ism, v_cm_s, xi_cr=XI_CR_STD, alpha=4.0, i_alpha=14.0, chi=CHI_INJ_STD
    )
    _, b2_b43_fig1 = dsa.bell_amplified_field(
        rho_ism, v_cm_s, xi_cr=XI_CR_STD, alpha=4.3, i_alpha=20.0 / 3.0, chi=CHI_INJ_STD
    )

    # 2. Exact self-consistent I(alpha; x_min, X(v_sh)) curves using Eq. (1) and Eq. (12)
    b2_b4_exact = np.empty_like(v_cm_s)
    b2_b43_exact = np.empty_like(v_cm_s)
    i4_exact = np.empty_like(v_cm_s)
    i43_exact = np.empty_like(v_cm_s)
    for idx, vv in enumerate(v_cm_s):
        x_min = CHI_INJ_STD * vv / C_CGS
        p4 = dsa.bell_max_momentum(r_ref, vv, rho_ism, xi_cr=XI_CR_STD, alpha=4.0, chi=CHI_INJ_STD)
        i4 = dsa.pressure_integral(4.0, x_min, p4 / P_UNIT_MPC)
        i4_exact[idx] = i4
        _, b2_4 = dsa.bell_amplified_field(
            rho_ism, vv, xi_cr=XI_CR_STD, alpha=4.0, i_alpha=i4, chi=CHI_INJ_STD
        )
        b2_b4_exact[idx] = float(b2_4)

        p43 = dsa.bell_max_momentum(r_ref, vv, rho_ism, xi_cr=XI_CR_STD, alpha=4.3, chi=CHI_INJ_STD)
        i43 = dsa.pressure_integral(4.3, x_min, p43 / P_UNIT_MPC)
        i43_exact[idx] = i43
        _, b2_43 = dsa.bell_amplified_field(
            rho_ism, vv, xi_cr=XI_CR_STD, alpha=4.3, i_alpha=i43, chi=CHI_INJ_STD
        )
        b2_b43_exact[idx] = float(b2_43)

    # 3. Modified resonant (Eq. 10), resonant (Eq. 9), and hybrid PIC (Eq. 11)
    _, b2_mod = dsa.resonant_amplified_field(
        rho_ism, v_cm_s, xi_cr=XI_CR_STD, b0_g=B0_ISM_G, modified=True
    )
    _, b2_res_3ug = dsa.resonant_amplified_field(
        rho_ism, v_cm_s, xi_cr=XI_CR_STD, b0_g=B0_ISM_G, modified=False
    )
    b0_fig1_res = 4.564277e5 * math.sqrt(4.0 * math.pi * rho_ism)
    _, b2_res_fig1 = dsa.resonant_amplified_field(
        rho_ism, v_cm_s, xi_cr=XI_CR_STD, b0_g=b0_fig1_res, modified=False
    )
    # Hybrid kinetic PIC scaling Eq. (11): B_1^2 / B_0^2 = 3 M_A xi_CR, B_2 = r_B B_1
    v_a0_3ug = B0_ISM_G / math.sqrt(4.0 * math.pi * rho_ism)
    b1_pic = np.maximum(B0_ISM_G * np.sqrt(3.0 * (v_cm_s / v_a0_3ug) * XI_CR_STD), B0_ISM_G)
    b2_pic = dsa.magnetic_compression_factor(COMPRESSION_STD) * b1_pic

    # Audit Eq. (13) 4x printing discrepancy against Eq. (12) at v = 3000 km/s
    v_chk = 3.0e8
    x_min_chk = CHI_INJ_STD * v_chk / C_CGS
    p_chk = dsa.bell_max_momentum(
        r_ref, v_chk, rho_ism, xi_cr=XI_CR_STD, alpha=4.0, chi=CHI_INJ_STD
    )
    x_chk = p_chk / P_UNIT_MPC
    i_chk = dsa.pressure_integral(4.0, x_min_chk, x_chk)
    b1_chk, _ = dsa.bell_amplified_field(
        rho_ism, v_chk, xi_cr=XI_CR_STD, alpha=4.0, i_alpha=i_chk, chi=CHI_INJ_STD
    )
    b1_c = float(b1_chk)
    omega_c = dsa.E_CHARGE_ESU * b1_c / (M_P_G * C_CGS)
    v_a_amp = b1_c / math.sqrt(4.0 * math.pi * rho_ism)
    eq13_printed_rhs = 0.4 * (omega_c * r_ref / C_CGS) * (v_a_amp / v_chk)
    eq13_ratio_printed_to_eq12 = eq13_printed_rhs / x_chk

    q_factor = 1.0 / (8.0 * math.pi * rho_ism)
    return {
        "vink_v_km_s": v_km_s,
        "vink_q2_bell4_fig1": (b2_b4_fig1**2) * q_factor,
        "vink_q2_bell43_fig1": (b2_b43_fig1**2) * q_factor,
        "vink_q2_bell4_exact": (b2_b4_exact**2) * q_factor,
        "vink_q2_bell43_exact": (b2_b43_exact**2) * q_factor,
        "vink_q2_modified": (b2_mod**2) * q_factor,
        "vink_q2_resonant_3ug": (b2_res_3ug**2) * q_factor,
        "vink_q2_resonant_fig1": (b2_res_fig1**2) * q_factor,
        "vink_q2_hybrid_pic": (b2_pic**2) * q_factor,
        "vink_i4_exact": i4_exact,
        "vink_i43_exact": i43_exact,
        "vink_eq13_ratio": eq13_ratio_printed_to_eq12,
    }


def build_type_ia_trajectory(
    n_t: int,
    *,
    t_start_yr: float = 10.0,
    t_end_kyr: float | None = None,
) -> dict[str, np.ndarray | float]:
    """Build Type Ia SNR shock trajectory via corrected Truelove-McKee Eq. (23)."""
    e_sn = 1.0e51
    m_ej = 1.0 * M_SUN_G
    n0 = 1.0
    rho0 = n0 * MEAN_PARTICLE_MASS_G
    r0_cm, tc_s = sbw.truelove_mckee_scales(e_sn, m_ej, rho0)

    # Solve self-consistent radiative onset t_rad = t_cool(v_sh(t_rad))
    def _rad_res(ln_t: float) -> float:
        t_val = math.exp(ln_t)
        _, v_val = sbw.truelove_mckee_transition(t_val, r_char_cm=r0_cm, t_char_s=tc_s)
        t_c = float(sbw.radiative_cooling_time(float(v_val), n0))
        return math.log(t_val / t_c)

    ln_trad = optimize.brentq(_rad_res, math.log(100.0 * YR_TO_S), math.log(200.0 * KYR_TO_S))
    t_rad_s = math.exp(ln_trad)

    t_end_s = t_rad_s if t_end_kyr is None else t_end_kyr * KYR_TO_S
    t_s = np.geomspace(t_start_yr * YR_TO_S, t_end_s, n_t)
    r_cm, v_cm_s = sbw.truelove_mckee_transition(t_s, r_char_cm=r0_cm, t_char_s=tc_s)
    rho_arr = np.full_like(t_s, rho0)

    return {
        "t_s": t_s,
        "r_cm": r_cm,
        "v_cm_s": v_cm_s,
        "rho_g_cm3": rho_arr,
        "r0_cm": r0_cm,
        "tc_s": tc_s,
        "t_rad_s": t_rad_s,
    }


def build_core_collapse_trajectory(
    sn_type: str,
    n_t: int,
    n_r_csm: int,
    *,
    t_start_yr: float = 10.0,
    cap_wind_lifetime_yr: float | None = 1.0e5,
) -> dict[str, np.ndarray | float]:
    """Build Type II or Type II* trajectory through 3-zone CSM via thin-shell Eq. (24-25)."""
    if sn_type == "II":
        e_sn = 1.0e51
        m_ej = 5.0 * M_SUN_G
        mdot = 1.0e-5 * M_SUN_G / YR_TO_S
        u_w = 1.0e6
    elif sn_type == "IIstar":
        e_sn = 5.0e51
        m_ej = 1.0 * M_SUN_G
        mdot = 1.0e-4 * M_SUN_G / YR_TO_S
        u_w = 1.0e6
    else:
        raise ValueError(f"Unknown core-collapse type {sn_type!r}.")

    # Standard progenitor bubble parameters (Sec. 4: Weaver+77 / Longair 94)
    n0 = 1.0
    l36 = 1.0
    t_myr = 1.0
    t_b_k = 1.0e6
    n_b = 0.01 * ((l36**6) * (n0**19) * (t_myr ** (-22.0))) ** (1.0 / 35.0)
    rho_b = n_b * MEAN_PARTICLE_MASS_G
    rho_ism = n0 * MEAN_PARTICLE_MASS_G

    r1_pressure = math.sqrt(mdot * u_w / (4.0 * math.pi * K_B_ERG_K * n_b * t_b_k))
    r1_cm = r1_pressure
    if cap_wind_lifetime_yr is not None:
        r1_cm = min(r1_pressure, u_w * cap_wind_lifetime_yr * YR_TO_S)
    rb_cm = 27.0 * ((l36 / (MEAN_MASS_FACTOR * n0)) ** 0.2) * (t_myr**0.6) * PC_TO_CM

    def _rho_fn(r: np.ndarray) -> np.ndarray:
        return sbw.piecewise_csm_density(
            r,
            mdot_g_s=mdot,
            u_wind_cm_s=u_w,
            r_wind_cm=r1_cm,
            rho_bubble_g_cm3=rho_b,
            r_bubble_cm=rb_cm,
            rho_ism_g_cm3=rho_ism,
        )

    # Dense radial grid with boundary-layer clustering across the r_b ISM wall deceleration zone
    r_base = np.geomspace(1.0e-3 * PC_TO_CM, 65.0 * PC_TO_CM, n_r_csm)
    dr_wall = np.geomspace(1.0e-5 * rb_cm, 0.40 * rb_cm, max(80, n_r_csm // 4))
    r_extra = np.concatenate(
        [
            np.array([0.9999 * r1_cm, 1.0001 * r1_cm, 0.99999 * rb_cm]),
            rb_cm + dr_wall,
        ]
    )
    r_grid = np.unique(np.concatenate([r_base, r_extra]))
    m_grid = sbw.swept_mass(r_grid, _rho_fn, m_ej_g=m_ej, breakpoints_cm=(r1_cm, rb_cm))
    v_grid = sbw.thin_shell_velocity(r_grid, m_grid, e_sn_erg=e_sn, gamma_ad=GAMMA_AD_STD)
    t_grid = sbw.shock_age(r_grid, v_grid)
    rho_grid = _rho_fn(r_grid)
    n_grid = rho_grid / MEAN_PARTICLE_MASS_G

    # Determine radiative onset in the outer ISM (where shock decelerates below radiative cooling)
    t_cool_grid = sbw.radiative_cooling_time(v_grid, n_grid)
    in_ism = r_grid >= rb_cm
    rad_candidates = np.where(in_ism & (t_grid >= t_cool_grid))[0]
    if rad_candidates.size > 0:
        idx_rad = int(rad_candidates[0])
        if idx_rad > 0 and in_ism[idx_rad - 1]:
            f0 = math.log(t_grid[idx_rad - 1] / t_cool_grid[idx_rad - 1])
            f1 = math.log(t_grid[idx_rad] / t_cool_grid[idx_rad])
            frac = -f0 / (f1 - f0) if f1 != f0 else 0.0
            t_rad_s = math.exp(
                (1.0 - frac) * math.log(t_grid[idx_rad - 1]) + frac * math.log(t_grid[idx_rad])
            )
        else:
            t_rad_s = float(t_grid[idx_rad])
    else:
        t_rad_s = float(min(t_grid[-1], 60.0 * KYR_TO_S))

    t_lo_s = max(t_start_yr * YR_TO_S, float(t_grid[0]) * 1.01)
    # Piecewise-smooth time grid with boundary-layer clustering immediately after t(r_b)
    # so the rapid ISM wall deceleration and cooling-cutoff cliff converge across scales.
    log_r = np.log(r_grid)
    log_t = np.log(t_grid)
    t_r1 = math.exp(float(np.interp(math.log(r1_cm), log_r, log_t)))
    t_rb = math.exp(float(np.interp(math.log(rb_cm), log_r, log_t)))
    t_parts: list[np.ndarray] = []
    if t_lo_s * 1.01 < t_r1 < t_rb * 0.99:
        t_parts.append(np.geomspace(t_lo_s, 0.9999 * t_r1, max(40, n_t // 5)))
        t_parts.append(np.geomspace(1.0001 * t_r1, 0.99999 * t_rb, max(60, n_t // 3)))
    else:
        t_parts.append(np.geomspace(t_lo_s, 0.99999 * t_rb, max(80, n_t // 2)))
    if t_rad_s > t_rb * 1.0001:
        dt_wall = np.geomspace(1.0e-5 * t_rb, t_rad_s - t_rb, max(120, n_t // 2))
        t_parts.append(t_rb + dt_wall)
    else:
        t_parts.append(np.array([t_rad_s]))
    t_s = np.unique(np.concatenate(t_parts))
    r_cm = np.exp(np.interp(np.log(t_s), log_t, log_r))
    v_cm_s = np.exp(np.interp(np.log(t_s), log_t, np.log(v_grid)))
    rho_arr = _rho_fn(r_cm)

    return {
        "t_s": t_s,
        "r_cm": r_cm,
        "v_cm_s": v_cm_s,
        "rho_g_cm3": rho_arr,
        "r1_cm": r1_cm,
        "r1_pressure_cm": r1_pressure,
        "rb_cm": rb_cm,
        "n_b_cm3": n_b,
        "t_rad_s": t_rad_s,
        "wind_mass_msun": (mdot / u_w) * r1_cm / M_SUN_G,
    }


def evaluate_snr_spectra(
    traj: dict[str, np.ndarray | float],
    p_mc: np.ndarray,
    *,
    alpha: float,
    b_model: str = "bell",
    field_history: str = "current",
    floor_compressed: bool = True,
    cap_pe_at_pp: bool = True,
) -> dict[str, np.ndarray | float]:
    """Compute cumulative proton and electron spectra for one SNR trajectory & B-field model."""
    t_s = np.asarray(traj["t_s"], dtype=np.float64)
    r_cm = np.asarray(traj["r_cm"], dtype=np.float64)
    v_cm_s = np.asarray(traj["v_cm_s"], dtype=np.float64)
    rho = np.asarray(traj["rho_g_cm3"], dtype=np.float64)
    n_t = t_s.size
    p_cgs = p_mc * P_UNIT_MPC

    # 1. Instantaneous p_max,p(t), pressure integral I(t), normalization A(t), and B1(t), B2(t)
    p_max_p = np.empty(n_t, dtype=np.float64)
    i_alpha_t = np.empty(n_t, dtype=np.float64)
    norm_a_t = np.empty(n_t, dtype=np.float64)
    p_inj_t = CHI_INJ_STD * M_P_G * v_cm_s

    for i in range(n_t):
        pm_p = dsa.bell_max_momentum(
            float(r_cm[i]),
            float(v_cm_s[i]),
            float(rho[i]),
            xi_cr=XI_CR_STD,
            alpha=alpha,
            chi=CHI_INJ_STD,
        )
        p_max_p[i] = pm_p
        x_min = float(p_inj_t[i]) / P_UNIT_MPC
        x_max = max(pm_p / P_UNIT_MPC, x_min * 1.01)
        a_val, i_val = dsa.pressure_normalization(
            XI_CR_STD,
            float(rho[i]),
            float(v_cm_s[i]),
            alpha=alpha,
            x_min=x_min,
            x_max=x_max,
        )
        # Convert f(p) = A_mc (p / m_p c)^(-alpha) into A_inj (p / p_inj)^(-alpha)
        # so free_escape_spectrum(p, p_inj, p_max, norm_a=A_inj) matches Eq. (1) exactly.
        norm_a_t[i] = a_val * (x_min ** (-alpha))
        i_alpha_t[i] = i_val

    # Magnetic field prescription
    b1_bell, b2_bell = dsa.bell_amplified_field(
        rho,
        v_cm_s,
        xi_cr=XI_CR_STD,
        alpha=alpha,
        i_alpha=i_alpha_t,
        chi=CHI_INJ_STD,
        compression_ratio=COMPRESSION_STD,
        b0_g=B0_ISM_G,
        floor_compressed=floor_compressed,
    )
    if b_model == "bell":
        b1_t, b2_t = b1_bell, b2_bell
    elif b_model == "modified_resonant":
        b1_t, b2_t = dsa.resonant_amplified_field(
            rho,
            v_cm_s,
            xi_cr=XI_CR_STD,
            b0_g=B0_ISM_G,
            compression_ratio=COMPRESSION_STD,
            modified=True,
            floor_compressed=floor_compressed,
        )
    elif b_model == "bell_plus_resonant":
        b1_res, b2_res = dsa.resonant_amplified_field(
            rho,
            v_cm_s,
            xi_cr=XI_CR_STD,
            b0_g=B0_ISM_G,
            compression_ratio=COMPRESSION_STD,
            modified=False,
            floor_compressed=floor_compressed,
        )
        b1_t = np.maximum(b1_bell, b1_res)
        b2_t = np.maximum(b2_bell, b2_res)
    else:
        raise ValueError(f"Unknown b_model {b_model!r}.")

    # 2. Instantaneous electron maximum momentum p_max,e(t) and regime
    p_max_e = np.empty(n_t, dtype=np.float64)
    e_radiative_limited = np.zeros(n_t, dtype=bool)
    for i in range(n_t):
        pm_e, regime = dsa.radiative_max_electron_momentum(
            float(v_cm_s[i]),
            float(b1_t[i]),
            float(b2_t[i]),
            float(t_s[i]),
            compression_ratio=COMPRESSION_STD,
            u_ph_erg_cm3=U_CMB_ERG_CM3,
            p_max_proton_cgs=float(p_max_p[i]) if cap_pe_at_pp else None,
        )
        p_max_e[i] = pm_e
        e_radiative_limited[i] = regime == "radiative"

    # 3. Adiabatic factor L(T, t) and cumulative radiative cooling integral J(t -> T)
    # Downstream density scales adiabatically as rho_down ~ (rho * v_sh^2)^(1/gamma)
    p_ram = rho * v_cm_s * v_cm_s
    l_ref = np.power(p_ram, 1.0 / (3.0 * GAMMA_AD_STD))
    l_to_end = l_ref[-1] / l_ref
    b_syn_t = mc.synchrotron_ic_loss_coeff(b2_t, u_ph_erg_cm3=0.0, particle_mass_g=M_E_G)
    b_ic_val = float(
        mc.synchrotron_ic_loss_coeff(0.0, u_ph_erg_cm3=U_CMB_ERG_CM3, particle_mass_g=M_E_G)
    )
    j_e_to_end = mc.separable_cooling_integral(
        t_s, l_ref, b_syn_t, b_ic_time=b_ic_val, field_history=field_history
    )
    j_p_to_end = np.zeros_like(t_s)

    # Advection volume weight W(t) = 4 pi R_sh^2 v_sh / r
    w_t = (4.0 * math.pi / COMPRESSION_STD) * (r_cm * r_cm) * v_cm_s

    # Trapezoidal time weights for N_acc and N_esc
    dt = np.diff(t_s)
    tw = np.zeros_like(t_s)
    tw[0] = 0.5 * dt[0]
    tw[-1] = 0.5 * dt[-1]
    if n_t > 2:
        tw[1:-1] = 0.5 * (dt[:-1] + dt[1:])

    # 4. Accumulate N_acc (no-loss baseline) and N_esc (upstream escape)
    n_p_acc = np.zeros_like(p_cgs)
    n_p_esc = np.zeros_like(p_cgs)
    n_e_acc = np.zeros_like(p_cgs)
    n_e_esc = np.zeros_like(p_cgs)

    for i in range(n_t):
        wt = float(tw[i] * w_t[i])
        fp = dsa.free_escape_spectrum(
            p_cgs, float(p_inj_t[i]), float(p_max_p[i]), alpha=alpha, norm_a=float(norm_a_t[i])
        )
        fe = dsa.radiative_cutoff_electron_spectrum(p_cgs, fp, float(p_max_e[i]), k_ep=K_EP_STD)
        gp = dsa.escape_kernel(p_cgs, float(p_max_p[i]))
        n_p_acc += wt * fp
        n_p_esc += wt * fp * gp
        n_e_acc += wt * fe
        # Upstream electron escape operates only when acceleration is not cooling-limited
        if not e_radiative_limited[i]:
            n_e_esc += wt * fe * gp

    # 5. Accumulate N_loss via exact characteristic inverse map & phase-space Jacobian
    def _eval_fp(idx: int, p_in: np.ndarray) -> np.ndarray:
        return dsa.free_escape_spectrum(
            p_in,
            float(p_inj_t[idx]),
            float(p_max_p[idx]),
            alpha=alpha,
            norm_a=float(norm_a_t[idx]),
        )

    def _eval_fe(idx: int, p_in: np.ndarray) -> np.ndarray:
        fp_in = _eval_fp(idx, p_in)
        return dsa.radiative_cutoff_electron_spectrum(
            p_in, fp_in, float(p_max_e[idx]), k_ep=K_EP_STD
        )

    n_p_loss = mc.accumulate_cooled_spectrum(
        t_s, w_t, p_cgs, l_to_end, j_p_to_end, _eval_fp, p_min_init_cgs=p_inj_t
    )
    n_e_loss = mc.accumulate_cooled_spectrum(
        t_s, w_t, p_cgs, l_to_end, j_e_to_end, _eval_fe, p_min_init_cgs=p_inj_t
    )

    n_p_tot = n_p_loss + n_p_esc
    n_e_tot = n_e_loss + n_e_esc

    # Local slopes q(p) with explicit validity masks (no silent NaN->0 ambiguity)
    q_p_tot, q_p_tot_ok = compute_local_slope(p_mc, n_p_tot, h_dex=0.1)
    q_p_acc, _ = compute_local_slope(p_mc, n_p_acc, h_dex=0.1)
    q_p_loss, _ = compute_local_slope(p_mc, n_p_loss, h_dex=0.1)
    q_p_esc, _ = compute_local_slope(p_mc, n_p_esc, h_dex=0.1)

    q_e_tot, q_e_tot_ok = compute_local_slope(p_mc, n_e_tot, h_dex=0.2)
    q_e_acc, _ = compute_local_slope(p_mc, n_e_acc, h_dex=0.2)
    q_e_loss, _ = compute_local_slope(p_mc, n_e_loss, h_dex=0.2)
    q_e_esc, _ = compute_local_slope(p_mc, n_e_esc, h_dex=0.2)

    # Consistent same-h slope difference Delta q = q_e - q_p with explicit validity mask
    q_p_for_diff, q_p_diff_ok = compute_local_slope(p_mc, n_p_tot, h_dex=0.2)
    delta_q_valid = q_e_tot_ok & q_p_diff_ok
    delta_q = np.where(delta_q_valid, q_e_tot - q_p_for_diff, 0.0)

    # Convert spectra to p^4 N(p) (energy-weighted units proportional to Figs. 2-3)
    p4_factor = np.power(p_cgs, 4.0)
    return {
        "p_max_p_mc": p_max_p / P_UNIT_MPC,
        "p_max_e_mc": p_max_e / P_UNIT_MPC,
        "b1_g": b1_t,
        "b2_g": b2_t,
        "l_to_end": l_to_end,
        "j_e_to_end": j_e_to_end,
        "e_rad_limited_frac": float(np.mean(e_radiative_limited)),
        "p4_n_p_acc": p4_factor * n_p_acc,
        "p4_n_p_loss": p4_factor * n_p_loss,
        "p4_n_p_esc": p4_factor * n_p_esc,
        "p4_n_p_tot": p4_factor * n_p_tot,
        "p4_n_e_acc": p4_factor * n_e_acc,
        "p4_n_e_loss": p4_factor * n_e_loss,
        "p4_n_e_esc": p4_factor * n_e_esc,
        "p4_n_e_tot": p4_factor * n_e_tot,
        "q_p_acc": q_p_acc,
        "q_p_loss": q_p_loss,
        "q_p_esc": q_p_esc,
        "q_p_tot": q_p_tot,
        "q_p_tot_valid": q_p_tot_ok.astype(np.float64),
        "q_e_acc": q_e_acc,
        "q_e_loss": q_e_loss,
        "q_e_esc": q_e_esc,
        "q_e_tot": q_e_tot,
        "q_e_tot_valid": q_e_tot_ok.astype(np.float64),
        "delta_q": delta_q,
        "delta_q_valid": delta_q_valid.astype(np.float64),
    }


def compute_particle_conservation_audit(traj: dict[str, np.ndarray | float]) -> dict[str, float]:
    """Audit exact downstream particle-number conservation with explicit grid outflow accounting."""
    t_s = np.asarray(traj["t_s"], dtype=np.float64)
    r_cm = np.asarray(traj["r_cm"], dtype=np.float64)
    v_cm_s = np.asarray(traj["v_cm_s"], dtype=np.float64)
    rho = np.asarray(traj["rho_g_cm3"], dtype=np.float64)

    p_ram = rho * v_cm_s * v_cm_s
    l_ref = np.power(p_ram, 1.0 / (3.0 * GAMMA_AD_STD))
    l_to_end = l_ref[-1] / l_ref
    w_t = (4.0 * math.pi / COMPRESSION_STD) * (r_cm * r_cm) * v_cm_s
    b_syn = mc.synchrotron_ic_loss_coeff(np.full_like(t_s, 3.0e-5), u_ph_erg_cm3=0.0)
    b_ic = float(mc.synchrotron_ic_loss_coeff(0.0, u_ph_erg_cm3=U_CMB_ERG_CM3))
    j_rad = mc.separable_cooling_integral(
        t_s, l_ref, b_syn, b_ic_time=b_ic, field_history="current"
    )

    # Smooth normalized probe distribution supported inside [1, 1e6] m_p c
    p_grid = np.geomspace(0.5, 1.0e6, 500) * P_UNIT_MPC
    p_peak = 3.0e2 * P_UNIT_MPC
    sig = 0.8

    def _probe_f(idx: int, p_in: np.ndarray) -> np.ndarray:
        del idx
        ln_r = np.log(p_in / p_peak)
        return np.exp(-0.5 * (ln_r / sig) ** 2) / (4.0 * math.pi * (p_in**3))

    n_ad = mc.accumulate_cooled_spectrum(t_s, w_t, p_grid, l_to_end, np.zeros_like(t_s), _probe_f)
    n_rad = mc.accumulate_cooled_spectrum(t_s, w_t, p_grid, l_to_end, j_rad, _probe_f)

    # Exact injected count + explicit outflow below p_grid[0] or above p_grid[-1]
    n_per_vol = float(np.trapezoid(4.0 * math.pi * p_grid * p_grid * _probe_f(0, p_grid), p_grid))
    n_inj_tot = float(np.trapezoid(w_t, t_s)) * n_per_vol
    n_ad_in = float(np.trapezoid(4.0 * math.pi * p_grid * p_grid * n_ad, p_grid))
    n_rad_in = float(np.trapezoid(4.0 * math.pi * p_grid * p_grid * n_rad, p_grid))

    # Outflow accounting for particles mapped below p_grid[0]
    p_lo = float(p_grid[0])
    dt = np.diff(t_s)
    tw = np.zeros_like(t_s)
    tw[0] = 0.5 * dt[0]
    tw[-1] = 0.5 * dt[-1]
    tw[1:-1] = 0.5 * (dt[:-1] + dt[1:])

    outflow_ad = 0.0
    outflow_rad = 0.0
    for i in range(t_s.size):
        wt = float(tw[i] * w_t[i])
        p_cut_ad = p_lo / float(l_to_end[i])
        if p_cut_ad > p_lo:
            sub = np.geomspace(p_lo * 1e-2, p_cut_ad, 64)
            outflow_ad += wt * float(
                np.trapezoid(4.0 * math.pi * sub * sub * _probe_f(i, sub), sub)
            )
        denom_rad = float(l_to_end[i] - j_rad[i] * p_lo)
        if denom_rad > 0.0:
            p_cut_rad = p_lo / denom_rad
            if p_cut_rad > p_lo:
                sub = np.geomspace(p_lo * 1e-2, p_cut_rad, 64)
                outflow_rad += wt * float(
                    np.trapezoid(4.0 * math.pi * sub * sub * _probe_f(i, sub), sub)
                )

    # Second conservation test with significant (~40%) radiative outflow below truncated p_lo
    p_lo_cut = 1.8e2 * P_UNIT_MPC
    p_grid_cut = np.geomspace(p_lo_cut, 1.0e6 * P_UNIT_MPC, 400)
    n_rad_cut = mc.accumulate_cooled_spectrum(t_s, w_t, p_grid_cut, l_to_end, j_rad, _probe_f)
    n_rad_cut_in = float(
        np.trapezoid(4.0 * math.pi * p_grid_cut * p_grid_cut * n_rad_cut, p_grid_cut)
    )
    n_inj_analytic = float(np.trapezoid(w_t, t_s)) * math.sqrt(2.0 * math.pi) * sig
    outflow_sig = 0.0
    for i in range(t_s.size):
        wt = float(tw[i] * w_t[i])
        denom_s = float(l_to_end[i] - j_rad[i] * p_lo_cut)
        if denom_s <= 0.0:
            frac_below = 1.0
        else:
            p_c_s = p_lo_cut / denom_s
            frac_below = 0.5 * (1.0 + math.erf(math.log(p_c_s / p_peak) / (math.sqrt(2.0) * sig)))
        outflow_sig += wt * math.sqrt(2.0 * math.pi) * sig * frac_below

    return {
        "cons_n_inj_total": n_inj_tot,
        "cons_rel_err_adiabatic": abs((n_ad_in + outflow_ad) - n_inj_tot) / n_inj_tot,
        "cons_rel_err_radiative": abs((n_rad_in + outflow_rad) - n_inj_tot) / n_inj_tot,
        "cons_outflow_frac_ad": outflow_ad / n_inj_tot,
        "cons_outflow_frac_rad": outflow_rad / n_inj_tot,
        "cons_sig_outflow_frac": outflow_sig / n_inj_analytic,
        "cons_sig_outflow_rel_err": abs((n_rad_cut_in + outflow_sig) - n_inj_analytic)
        / n_inj_analytic,
    }


def run_reproduction(scale: str, out_dir: Path) -> dict[str, float]:
    """Execute the full cold reproduction and write results.npz and summary.json."""
    t0 = time.perf_counter()
    cfg = SCALES[scale]
    n_t = cfg["n_t"]
    n_p = cfg["n_p"]
    n_r_csm = cfg["n_r_csm"]

    # Common dimensionless momentum grid p / (m_p c) spanning 3 to 4e7
    # (starting at 3 ensures h=0.2 dex backward slopes are strictly valid for all p >= 6.31)
    p_mc = np.geomspace(3.0, 4.0e7, n_p)
    # Use cr_kinematics to compute exact corresponding proton kinetic energy T_p (GeV)
    t_p_gev = crk.kinetic_energy_per_nucleon(p_mc * crk.M_PROTON_GEV)

    # 1. Fig. 1 Vink magnetic-field benchmark
    vink = compute_vink_magnetic_field_benchmark()

    # 2. SNR trajectories: Type Ia (20 kyr canonical + self-consistent t_rad + 80 kyr), II, II*
    traj_ia_20 = build_type_ia_trajectory(n_t, t_end_kyr=20.0)
    traj_ia_rad = build_type_ia_trajectory(n_t, t_end_kyr=None)
    traj_ia_80 = build_type_ia_trajectory(n_t, t_end_kyr=80.0)
    traj_ii = build_core_collapse_trajectory("II", n_t, n_r_csm)
    traj_iistar = build_core_collapse_trajectory("IIstar", n_t, n_r_csm)

    payload: dict[str, np.ndarray | float] = {
        "p_mc": p_mc,
        "t_p_gev": t_p_gev,
        "scale_n_t": float(n_t),
        "scale_n_p": float(n_p),
        **vink,
    }

    for tag, tr in [
        ("ia", traj_ia_20),
        ("ia_rad", traj_ia_rad),
        ("ia_80", traj_ia_80),
        ("ii", traj_ii),
        ("iistar", traj_iistar),
    ]:
        payload[f"traj_{tag}_t_yr"] = np.asarray(tr["t_s"]) / YR_TO_S
        payload[f"traj_{tag}_r_pc"] = np.asarray(tr["r_cm"]) / PC_TO_CM
        payload[f"traj_{tag}_v_km_s"] = np.asarray(tr["v_cm_s"]) / 1.0e5
        payload[f"traj_{tag}_rho"] = np.asarray(tr["rho_g_cm3"])
        payload[f"traj_{tag}_t_rad_kyr"] = float(tr["t_rad_s"]) / KYR_TO_S

    payload["ia_r0_pc"] = float(traj_ia_20["r0_cm"]) / PC_TO_CM
    payload["ia_tc_yr"] = float(traj_ia_20["tc_s"]) / YR_TO_S
    payload["ii_r1_pc"] = float(traj_ii["r1_cm"]) / PC_TO_CM
    payload["ii_rb_pc"] = float(traj_ii["rb_cm"]) / PC_TO_CM
    payload["iistar_r1_pc"] = float(traj_iistar["r1_cm"]) / PC_TO_CM
    payload["iistar_r1_pressure_pc"] = float(traj_iistar["r1_pressure_cm"]) / PC_TO_CM
    payload["iistar_wind_mass_msun"] = float(traj_iistar["wind_mass_msun"])

    # 3. Figs. 2, 3 & 4: All 3 SN types x alpha=(4.0, 4.3) x b_model=(bell, modified_resonant)
    trajs_main = {"ia": traj_ia_20, "ii": traj_ii, "iistar": traj_iistar}
    for sn_tag, tr in trajs_main.items():
        for alpha_tag, alpha_val in [("40", 4.0), ("43", 4.3)]:
            for bm_tag, bm_name in [("bell", "bell"), ("mod", "modified_resonant")]:
                res = evaluate_snr_spectra(tr, p_mc, alpha=alpha_val, b_model=bm_name)
                prefix = f"{sn_tag}_a{alpha_tag}_{bm_tag}"
                for k, v in res.items():
                    payload[f"{prefix}_{k}"] = v

    # 4. Fig. 5: Type Ia (alpha=4.3) late-time sensitivity (20 kyr vs 80 kyr) x 3 B models
    res_f5_20_br = evaluate_snr_spectra(traj_ia_20, p_mc, alpha=4.3, b_model="bell_plus_resonant")
    res_f5_80_bell = evaluate_snr_spectra(traj_ia_80, p_mc, alpha=4.3, b_model="bell")
    res_f5_80_mod = evaluate_snr_spectra(traj_ia_80, p_mc, alpha=4.3, b_model="modified_resonant")
    res_f5_80_br = evaluate_snr_spectra(traj_ia_80, p_mc, alpha=4.3, b_model="bell_plus_resonant")
    for tag, res in [
        ("fig5_20_bell_res", res_f5_20_br),
        ("fig5_80_bell", res_f5_80_bell),
        ("fig5_80_mod", res_f5_80_mod),
        ("fig5_80_bell_res", res_f5_80_br),
    ]:
        for k in (
            "p4_n_e_tot",
            "p4_n_e_loss",
            "q_e_tot",
            "q_e_tot_valid",
            "delta_q",
            "delta_q_valid",
            "b2_g",
        ):
            payload[f"{tag}_{k}"] = res[k]

    # 5. Pre-registered physical sensitivity branches on Type Ia (alpha=4.0 & 4.3):
    #    - self-consistent t_rad=16.465 kyr vs 20 kyr
    #    - flux_freezing & frozen_injection downstream B-field cooling histories
    #    - uncompressed ambient floor (B2 >= B0) vs compressed floor (B2 >= sqrt(11) B0)
    #    - uncapped electron p_max,e (without cap_pe_at_pp)
    #    - continuous logarithmic derivative vs finite-difference h=0.1 dex slope
    res_ia_rad_40 = evaluate_snr_spectra(traj_ia_rad, p_mc, alpha=4.0, b_model="bell")
    res_ia_ff_mod = evaluate_snr_spectra(
        traj_ia_20, p_mc, alpha=4.0, b_model="modified_resonant", field_history="flux_freezing"
    )
    res_ia_fi_mod = evaluate_snr_spectra(
        traj_ia_20, p_mc, alpha=4.0, b_model="modified_resonant", field_history="frozen_injection"
    )
    res_ia_uncomp = evaluate_snr_spectra(
        traj_ia_20, p_mc, alpha=4.0, b_model="bell", floor_compressed=False
    )
    res_ia_uncap_pe = evaluate_snr_spectra(
        traj_ia_20, p_mc, alpha=4.0, b_model="bell", cap_pe_at_pp=False
    )
    q_ia_cont, _ = compute_local_slope(
        p_mc, payload["ia_a40_bell_p4_n_p_tot"] / np.power(p_mc * P_UNIT_MPC, 4.0), h_dex=None
    )
    payload["sens_ia_rad_a40_p4_n_p_tot"] = res_ia_rad_40["p4_n_p_tot"]
    payload["sens_ia_ff_mod_a40_p4_n_e_tot"] = res_ia_ff_mod["p4_n_e_tot"]
    payload["sens_ia_ff_mod_a40_delta_q"] = res_ia_ff_mod["delta_q"]
    payload["sens_ia_fi_mod_a40_p4_n_e_tot"] = res_ia_fi_mod["p4_n_e_tot"]
    payload["sens_ia_fi_mod_a40_delta_q"] = res_ia_fi_mod["delta_q"]
    payload["sens_ia_fi_mod_a40_delta_q_valid"] = res_ia_fi_mod["delta_q_valid"]
    payload["sens_ia_uncomp_bell_a40_delta_q"] = res_ia_uncomp["delta_q"]
    payload["sens_ia_uncap_pe_bell_a40_delta_q"] = res_ia_uncap_pe["delta_q"]
    payload["sens_ia_a40_bell_q_p_tot_cont"] = q_ia_cont

    # 6. Built-in cross-type grid convergence check: coarse (n_t//2, n_p//2, n_r//2)
    #    across all 3 SN types (Ia, II, II*) and both spectral indices (alpha=4.0, 4.3).
    p_mc_coarse = np.geomspace(3.0, 4.0e7, max(80, n_p // 2))
    n_tc = max(120, n_t // 2)
    n_rc = max(160, n_r_csm // 2)
    payload["conv_p_mc_coarse"] = p_mc_coarse
    coarse_trajs = {
        "ia": build_type_ia_trajectory(n_tc, t_end_kyr=20.0),
        "ii": build_core_collapse_trajectory("II", n_tc, n_rc),
        "iistar": build_core_collapse_trajectory("IIstar", n_tc, n_rc),
    }
    for sn_c, tr_c in coarse_trajs.items():
        for atag_c, aval_c in [("40", 4.0), ("43", 4.3)]:
            rc_b = evaluate_snr_spectra(tr_c, p_mc_coarse, alpha=aval_c, b_model="bell")
            rc_m = evaluate_snr_spectra(
                tr_c, p_mc_coarse, alpha=aval_c, b_model="modified_resonant"
            )
            payload[f"conv_{sn_c}_a{atag_c}_bell_p4_n_p_tot"] = rc_b["p4_n_p_tot"]
            payload[f"conv_{sn_c}_a{atag_c}_mod_p4_n_e_tot"] = rc_m["p4_n_e_tot"]
            payload[f"conv_{sn_c}_a{atag_c}_mod_delta_q"] = rc_m["delta_q"]

    # 7. Exact downstream particle-number conservation audit (probe + production spectrum)
    cons = compute_particle_conservation_audit(traj_ia_20)
    # Real production Type Ia (alpha=4.0, Bell) proton spectrum particle-number conservation
    p_cgs_prod = p_mc * P_UNIT_MPC
    n_p_acc_prod = np.asarray(payload["ia_a40_bell_p4_n_p_acc"], dtype=np.float64) / np.power(
        p_cgs_prod, 4.0
    )
    n_p_loss_prod = np.asarray(payload["ia_a40_bell_p4_n_p_loss"], dtype=np.float64) / np.power(
        p_cgs_prod, 4.0
    )
    ln_p_prod = np.log(p_cgs_prod)
    n_prod_inj = float(np.trapezoid(4.0 * math.pi * (p_cgs_prod**3) * n_p_acc_prod, ln_p_prod))
    n_prod_ret = float(np.trapezoid(4.0 * math.pi * (p_cgs_prod**3) * n_p_loss_prod, ln_p_prod))
    t_s_ia = np.asarray(traj_ia_20["t_s"], dtype=np.float64)
    r_cm_ia = np.asarray(traj_ia_20["r_cm"], dtype=np.float64)
    v_cm_ia = np.asarray(traj_ia_20["v_cm_s"], dtype=np.float64)
    rho_ia = np.asarray(traj_ia_20["rho_g_cm3"], dtype=np.float64)
    w_t_ia = (4.0 * math.pi / COMPRESSION_STD) * (r_cm_ia * r_cm_ia) * v_cm_ia
    dt_ia = np.diff(t_s_ia)
    tw_ia = np.zeros_like(t_s_ia)
    tw_ia[0] = 0.5 * dt_ia[0]
    tw_ia[-1] = 0.5 * dt_ia[-1]
    tw_ia[1:-1] = 0.5 * (dt_ia[:-1] + dt_ia[1:])
    l_ia = np.asarray(payload["ia_a40_bell_l_to_end"], dtype=np.float64)
    pmp_ia = np.asarray(payload["ia_a40_bell_p_max_p_mc"], dtype=np.float64) * P_UNIT_MPC
    p_lo_prod = float(p_cgs_prod[0])
    outflow_prod = 0.0
    for i in range(t_s_ia.size):
        p_cut = p_lo_prod / float(l_ia[i])
        if p_cut > p_lo_prod:
            x_min_i = CHI_INJ_STD * float(v_cm_ia[i]) / C_CGS
            norm_a_i, _ = dsa.pressure_normalization(
                XI_CR_STD,
                float(rho_ia[i]),
                float(v_cm_ia[i]),
                alpha=4.0,
                x_min=x_min_i,
                x_max=float(pmp_ia[i]) / P_UNIT_MPC,
            )
            sub_p = np.geomspace(p_lo_prod, p_cut, 64)
            fp_sub = dsa.free_escape_spectrum(
                sub_p,
                x_min_i * P_UNIT_MPC,
                float(pmp_ia[i]),
                alpha=4.0,
                norm_a=norm_a_i * (x_min_i ** (-4.0)),
            )
            outflow_prod += float(tw_ia[i] * w_t_ia[i]) * float(
                np.trapezoid(4.0 * math.pi * (sub_p**3) * fp_sub, np.log(sub_p))
            )
    cons["cons_prod_p_outflow_frac"] = outflow_prod / n_prod_inj
    cons["cons_prod_p_rel_err"] = abs((n_prod_ret + outflow_prod) - n_prod_inj) / n_prod_inj
    payload.update(cons)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "results.npz", **payload)

    def _dq_at(key: str, p_val: float = 100.0) -> float:
        return float(np.interp(math.log10(p_val), np.log10(p_mc), payload[key]))

    def _ratio_loss_acc(sn: str, atag: str, p_val: float = 100.0) -> float:
        l_v = float(
            np.interp(math.log10(p_val), np.log10(p_mc), payload[f"{sn}_a{atag}_bell_p4_n_p_loss"])
        )
        a_v = float(
            np.interp(math.log10(p_val), np.log10(p_mc), payload[f"{sn}_a{atag}_bell_p4_n_p_acc"])
        )
        return l_v / max(a_v, 1e-300)

    elapsed = time.perf_counter() - t0
    summary = {
        "scale": scale,
        "elapsed_s": round(elapsed, 3),
        "n_t": n_t,
        "n_p": n_p,
        "ia_r0_pc": float(payload["ia_r0_pc"]),
        "ia_tc_yr": float(payload["ia_tc_yr"]),
        "ia_t_rad_kyr": float(payload["traj_ia_t_rad_kyr"]),
        "ii_t_rad_kyr": float(payload["traj_ii_t_rad_kyr"]),
        "iistar_t_rad_kyr": float(payload["traj_iistar_t_rad_kyr"]),
        "vink_eq13_ratio": float(payload["vink_eq13_ratio"]),
        "ia_a40_pmax_p_peak_tev": float(np.max(payload["ia_a40_bell_p_max_p_mc"])) * 0.938272e-3,
        "ii_a40_pmax_p_peak_tev": float(np.max(payload["ii_a40_bell_p_max_p_mc"])) * 0.938272e-3,
        "iistar_a40_pmax_p_peak_tev": float(np.max(payload["iistar_a40_bell_p_max_p_mc"]))
        * 0.938272e-3,
        "ia_a40_loss_over_acc_100": _ratio_loss_acc("ia", "40"),
        "ia_a43_loss_over_acc_100": _ratio_loss_acc("ia", "43"),
        "dq100_ia_a40_bell": _dq_at("ia_a40_bell_delta_q"),
        "dq100_ia_a40_mod": _dq_at("ia_a40_mod_delta_q"),
        "dq100_ia_a40_mod_frozen": _dq_at("sens_ia_fi_mod_a40_delta_q"),
        "dq100_ia_a43_bell": _dq_at("ia_a43_bell_delta_q"),
        "dq100_ia_a43_mod": _dq_at("ia_a43_mod_delta_q"),
        "dq100_ii_a40_bell": _dq_at("ii_a40_bell_delta_q"),
        "dq100_ii_a40_mod": _dq_at("ii_a40_mod_delta_q"),
        "dq100_iistar_a40_bell": _dq_at("iistar_a40_bell_delta_q"),
        "dq100_iistar_a40_mod": _dq_at("iistar_a40_mod_delta_q"),
        "cons_rel_err_adiabatic": float(cons["cons_rel_err_adiabatic"]),
        "cons_rel_err_radiative": float(cons["cons_rel_err_radiative"]),
        "cons_sig_outflow_frac": float(cons["cons_sig_outflow_frac"]),
        "cons_sig_outflow_rel_err": float(cons["cons_sig_outflow_rel_err"]),
        "cons_prod_p_outflow_frac": float(cons["cons_prod_p_outflow_frac"]),
        "cons_prod_p_rel_err": float(cons["cons_prod_p_rel_err"]),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scale",
        choices=("test", "default", "paper"),
        default="default",
        help="Computation scale (test / default / paper).",
    )
    add_output_argument(parser)
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out, scale=args.scale)
    summary = run_reproduction(args.scale, out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
