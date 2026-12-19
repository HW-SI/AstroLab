"""Reproduce Roy (2026), arXiv:2612.28952: TeV inverse-Compton emission from Galactic bubbles.

Cold first-principles (Gaussian cgs) calculation of

  1. the shock energetics and the seven timescales of Fig. 1 with the cooling-break and
     maximum electron energies (exact roots and the discrete 700-point grid markers);
  2. the bubble volume-averaged IC spectrum of Fig. 2 for four diffusion models in two
     branches: the prose model (E_max = 20 TeV) and the model recovered from the published
     curves (E_max = 40 TeV, no advective escape, d^2 Omega = pi R^2), plus the advective
     escape sensitivity;
  3. a Klein-Nishina audit: full Blumenthal-Gould kernel and exact KN cooling, sharp versus
     exponential injection cutoff;
  4. the rim thickness and limb boost of Fig. 3 for interior [R - l, R] and straddling
     [R - l_in, R + l_out] shells, and the leaky-box energy budget.

Conventions: E_e is the total electron energy, N(E) = dN/dE is volume integrated [erg^-1],
Q(E) = K E^-p [s^-1 erg^-1], and I_E = E_gamma^2 dN/dE_gamma [GeV cm^-2 s^-1 sr^-1].

Run:  ./.conda/bin/python reproductions/2026_galactic_bubbles_tev_emission/main.py [--scale test]
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
from astropy import constants as const
from scipy.optimize import brentq

from astrolab import leptonic_radiation as lr
from astrolab._io import add_output_argument, output_directory
from astrolab.diffusive_shock_acceleration import bohm_acceleration_time
from astrolab.leaky_box import (
    finite_age_escape_spectrum,
    finite_age_storage_power,
    leaky_box_energy_budget,
    power_law_diffusion_escape_time,
)
from astrolab.shock_rim import cooling_limited_rim_width
from astrolab.spherical_projection import uniform_shell_limb_boost, uniform_shell_path_length

SCALES = {
    "test": {"n_e": 192, "n_seed": 64, "n_rim": 200},
    "default": {"n_e": 512, "n_seed": 128, "n_rim": 400},
    "paper": {"n_e": 1024, "n_seed": 256, "n_rim": 800},
}

GEV, TEV = lr.GEV_TO_ERG, lr.TEV_TO_ERG
KPC, MYR = 1.0e3 * lr.PC_TO_CM, 1.0e6 * lr.YR_TO_S

# Shock and injection parameters (Roy 2026, Sects. 2-3; Churazov et al. 2026).
R_SHOCK = 7.0 * KPC
V_SHOCK = 7.0e7  # cm s^-1
B_FIELD = 2.8e-6  # G
U_CMB = 0.26 * lr.EV_TO_ERG  # erg cm^-3
T_CMB = 2.7255  # K
T_AGE = 7.0 * MYR
COMPRESSION = 4.0
P_INJ = 2.2
E_MIN = 0.1 * GEV
L_INJ = 1.0e39  # erg s^-1
E_MAX_PROSE = 20.0 * TEV  # stated in the text
E_MAX_FIG2 = 40.0 * TEV  # recovered from the published Fig. 2 curves
# Mean CMB photon energy 2.70 k_B T ~ 6.34e-4 eV; this value reproduces the Thomson top axes
# of Figs. 1 and 3 (E_gamma / GeV = 3.2373e-6 (E_e / GeV)^2).
EPS_THOMSON = 6.34e-4 * lr.EV_TO_ERG

U_B = B_FIELD**2 / (8.0 * np.pi)
_LOSS = 4.0 * lr.SIGMA_T_CM2 * lr.C_CGS / (3.0 * lr.M_E_ERG**2)
B0 = _LOSS * (U_B + U_CMB)  # erg^-1 s^-1, b(E) = B0 E^2 (synchrotron + Thomson IC)
B0_IC = _LOSS * U_CMB
D_BOHM_1GEV = GEV * lr.C_CGS / (3.0 * lr.E_CHARGE_ESU * B_FIELD)  # eta = 1, cm^2 s^-1
AREA = np.pi * R_SHOCK**2  # d^2 Omega of the projected bubble, cm^2

# (key, D at 1 GeV [cm^2 s^-1], energy index delta)
MODELS = (
    ("bohm", D_BOHM_1GEV, 1.0),
    ("d3e28", 3.0e28, 1.0 / 3.0),
    ("d3e29", 3.0e29, 1.0 / 3.0),
    ("d1e30", 1.0e30, 1.0 / 3.0),
)
T_ADV = {"r_over_vsh": R_SHOCK / V_SHOCK, "4r_over_vsh": 4.0 * R_SHOCK / V_SHOCK, "t_age": T_AGE}
E_GAMMA_GEV = np.geomspace(0.1, 1.0e4, 151)
BENCH_GEV = np.array([0.1, 1.0, 10.0, 100.0, 500.0, 1000.0, 1220.0, 2000.0, 4000.0])
N_RIM = 400
D_LIMB, D_M31 = 10.0 * KPC, 780.0 * KPC
# CTAO 68% containment radii quoted by Roy (2026): 0.1 deg at 100 GeV, 0.02-0.03 deg above 1 TeV.
CTAO_PSF_DEG = {"100gev": 0.1, "tev_best": 0.02, "tev_worst": 0.03}


def log_weights(grid: np.ndarray) -> np.ndarray:
    """Trapezoidal quadrature weights in ln(grid)."""
    dln = np.diff(np.log(grid))
    weights = np.zeros_like(grid)
    weights[:-1] += 0.5 * dln
    weights[1:] += 0.5 * dln
    return weights


def diffusion_coefficient(energy_erg: np.ndarray, model: tuple) -> np.ndarray:
    """D(E) = D0 (E / GeV)^delta in cm^2 s^-1."""
    return model[1] * np.power(np.asarray(energy_erg, dtype=float) / GEV, model[2])


def diffusion_time_1gev(model: tuple) -> float:
    """Diffusive escape time R^2 / (4 D) at 1 GeV in s."""
    return float(power_law_diffusion_escape_time(GEV, R_SHOCK, model[1], GEV, model[2]))


def injection_norm(e_max_erg: float) -> float:
    """K of Q = K E^-p with int_{E_min}^{E_max} E Q dE = L_inj (Roy 2026, Sect. 3)."""
    slope = 2.0 - P_INJ
    return L_INJ * slope / (e_max_erg**slope - E_MIN**slope)


def electron_spectrum(
    energy_erg: np.ndarray,
    model: tuple | None,
    e_max_erg: float,
    t_adv_s: float = np.inf,
) -> np.ndarray:
    """Finite-age N(E) [erg^-1] with Thomson cooling and escape (`model=None`: no diffusion)."""
    norm = injection_norm(e_max_erg)
    escape = {} if model is None else {"t_diff0_s": diffusion_time_1gev(model), "delta": model[2]}
    return finite_age_escape_spectrum(
        energy_erg,
        lambda e: norm * np.power(e, -P_INJ),
        B0,
        T_AGE,
        e_max_erg,
        t_adv_s=t_adv_s,
        e0_erg=GEV,
        **escape,
    )


def thomson_electron_energy(e_gamma_erg: np.ndarray) -> np.ndarray:
    """Electron energy radiating at E_gamma = (4/3) gamma^2 eps_0 (Thomson mapping)."""
    return lr.M_E_ERG * np.sqrt(0.75 * np.asarray(e_gamma_erg, dtype=float) / EPS_THOMSON)


def thomson_delta_sed(
    e_gamma_gev: np.ndarray,
    model: tuple | None,
    e_max_erg: float,
    t_adv_s: float = np.inf,
) -> np.ndarray:
    """I_E = b_IC E_e^3 N(E_e) / (8 pi d^2 Omega) in GeV cm^-2 s^-1 sr^-1 (Thomson delta)."""
    e_e = thomson_electron_energy(np.asarray(e_gamma_gev, dtype=float) * GEV)
    n_e = electron_spectrum(e_e, model, e_max_erg, t_adv_s)
    return B0_IC * e_e**3 * n_e / (8.0 * np.pi * AREA) / GEV


def seed_field(n_seed: int) -> tuple[np.ndarray, np.ndarray]:
    """CMB seed grid [erg] and n(eps) [cm^-3 erg^-1], normalised to U_CMB = 0.26 eV cm^-3."""
    kt = lr.K_B_ERG_K * T_CMB
    eps = np.geomspace(1.0e-2 * kt, 40.0 * kt, n_seed)
    return eps, lr.blackbody_photon_density(eps, T_CMB, U_CMB)


def kn_cooling(energy_erg: np.ndarray, seed: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Synchrotron + exact KN IC loss rate [erg s^-1] and the ratio b_IC,KN / b_IC,Thomson."""
    b_ic = lr.ic_loss_rate(energy_erg, *seed)
    b_tot = lr.synchrotron_loss_rate(energy_erg, B_FIELD) + b_ic
    return b_tot, b_ic / (B0_IC * energy_erg**2)


def kernel_sed(e_gamma_gev: np.ndarray, e_grid: np.ndarray, n_e: np.ndarray, seed: tuple):
    """I_E from the full KN kernel: k^2 int N(E) R_IC(k, E) dE / (4 pi d^2 Omega)."""
    k_erg = np.asarray(e_gamma_gev, dtype=float) * GEV
    kernel = lr.ic_photon_kernel(k_erg, e_grid, *seed)
    emission = kernel @ (log_weights(e_grid) * e_grid * n_e)  # photons s^-1 erg^-1
    return k_erg**2 * emission / (4.0 * np.pi * AREA) / GEV


def acceleration_time(energy_erg: np.ndarray) -> np.ndarray:
    """Bohm DSA acceleration time in s (B_1 = B_2 = B, r = 4, eta = 1)."""
    momentum = np.asarray(energy_erg, dtype=float) / lr.C_CGS
    return bohm_acceleration_time(
        momentum, V_SHOCK, B_FIELD, B_FIELD, compression_ratio=COMPRESSION
    )


def thomson_maximum_energy() -> float:
    """Loss-limited E_max = m_e c v_sh [9 e B / (80 sigma_T (U_B + U_rad) eta)]^(1/2) in erg."""
    ratio = 9.0 * lr.E_CHARGE_ESU * B_FIELD / (80.0 * lr.SIGMA_T_CM2 * (U_B + U_CMB))
    return lr.M_E_ERG * (V_SHOCK / lr.C_CGS) * math.sqrt(ratio)


def kn_maximum_energy(seed: tuple) -> float:
    """Root of t_acc = E / (b_syn + b_IC,KN) in erg."""

    def residual(ln_e: float) -> float:
        energy = np.array([math.exp(ln_e)])
        return float(np.log(acceleration_time(energy) * kn_cooling(energy, seed)[0] / energy)[0])

    return math.exp(brentq(residual, math.log(TEV), math.log(100.0 * TEV), xtol=1e-12))


def timescales(seed: tuple) -> tuple[dict, dict]:
    """Fig. 1: seven timescales, exact characteristic energies, and discrete grid markers."""
    energy = np.logspace(0.0, 7.0, 700) * GEV  # the grid recovered from Roy's vertical markers
    t_acc = acceleration_time(energy)
    t_cool = 1.0 / (B0 * energy)
    t_diff = np.array(
        [power_law_diffusion_escape_time(energy, R_SHOCK, m[1], GEV, m[2]) for m in MODELS]
    )
    e_br, e_max = 1.0 / (B0 * T_AGE), thomson_maximum_energy()
    probe = np.array([1.0, 10.0, 20.0, 40.0]) * TEV
    i_br = int(np.argmin(np.abs(np.log(t_cool / T_AGE))))
    i_max = int(np.argmin(np.abs(np.log(t_acc / t_cool))))
    rho = 3.0e-4 * float(const.m_p.cgs.value)  # n = 3e-4 cm^-3 (Roy footnote 1)
    u_b_scaling = 0.1 * 1.0e41 / (R_SHOCK**2 * V_SHOCK)  # zeta_B L_K / (R^2 v_sh)
    arrays = {
        "fig1_e_gev": energy / GEV,
        "fig1_t_acc_myr": t_acc / MYR,
        "fig1_t_cool_myr": t_cool / MYR,
        "fig1_t_cool_ic_myr": 1.0 / (B0_IC * energy) / MYR,
        "fig1_t_cool_kn_myr": energy / kn_cooling(energy, seed)[0] / MYR,
        "fig1_t_diff_myr": t_diff / MYR,
    }
    summary = {
        "energetics": {
            "u_b_ev_cm3": U_B / lr.EV_TO_ERG,
            "u_total_ev_cm3": (U_B + U_CMB) / lr.EV_TO_ERG,
            "b0_gev_s": B0 * GEV,
            "b0_erg_s": B0,
            "f_ic": U_CMB / (U_B + U_CMB),
            "d_bohm_1gev_cm2_s": D_BOHM_1GEV,
            "t_cool_20tev_myr": 1.0 / (B0 * E_MAX_PROSE) / MYR,
            "r_over_vsh_myr": R_SHOCK / V_SHOCK / MYR,
            "u_b_scaling_ev_cm3": u_b_scaling / lr.EV_TO_ERG,
            "b_scaling_microgauss": 1.0e6 * math.sqrt(8.0 * np.pi * u_b_scaling),
            "l_k_estimate_erg_s": rho * V_SHOCK**2 * R_SHOCK**3 / T_AGE,
            # Churazov et al. (2026) best-fit energy injection: continuous wind 6e41 erg/s over
            # 7.5 Myr versus a 0.5 Myr outburst of 6e42 erg/s; Roy adopts L_K = 1e41 erg/s.
            "churazov_wind_energy_erg": 6.0e41 * 7.5 * MYR,
            "churazov_outburst_energy_erg": 6.0e42 * 0.5 * MYR,
            "roy_kinetic_energy_erg": 1.0e41 * T_AGE,
            "xi_e_for_churazov_wind": L_INJ / 6.0e41,
        },
        "timescales_at_1gev_myr": {
            "t_acc": float(t_acc[0] / MYR),
            "t_cool": float(t_cool[0] / MYR),
            "t_cool_ic": 1.0 / (B0_IC * GEV) / MYR,
            "t_age": T_AGE / MYR,
            **{f"t_diff_{m[0]}": float(t_diff[i, 0] / MYR) for i, m in enumerate(MODELS)},
        },
        "characteristic_energies": {
            "e_br_gev": e_br / GEV,
            "e_max_thomson_tev": e_max / TEV,
            "e_max_kn_tev": kn_maximum_energy(seed) / TEV,
            "grid_e_br_gev": float(energy[i_br] / GEV),
            "grid_e_max_tev": float(energy[i_max] / TEV),
            "grid_indices": [i_br, i_max],
            "e_age_limited_pev": float(T_AGE * energy[0] / t_acc[0] / (1.0e3 * TEV)),
            "e_escape_limited_pev": float(
                energy[0] * math.sqrt(t_diff[0, 0] / t_acc[0]) / (1.0e3 * TEV)
            ),
            "kn_probe_tev": (probe / TEV).tolist(),
            "kn_loss_ratio": kn_cooling(probe, seed)[1].tolist(),
            "kn_parameter_20tev": 4.0 * E_MAX_PROSE * EPS_THOMSON / lr.M_E_ERG**2,
        },
        "thomson_mapping": {
            "eps0_ev": EPS_THOMSON / lr.EV_TO_ERG,
            "mean_blackbody_photon_ev": 2.701178 * lr.K_B_ERG_K * T_CMB / lr.EV_TO_ERG,
            "e_gamma_gev_per_e_gev2": 4.0 * EPS_THOMSON * GEV / (3.0 * lr.M_E_ERG**2),
            "cutoff_prose_tev": 4.0 * EPS_THOMSON * E_MAX_PROSE**2 / (3.0 * lr.M_E_ERG**2) / TEV,
            "cutoff_fig2_tev": 4.0 * EPS_THOMSON * E_MAX_FIG2**2 / (3.0 * lr.M_E_ERG**2) / TEV,
        },
    }
    return arrays, summary


def thomson_branches() -> tuple[dict, dict]:
    """Fig. 2: Thomson delta-approximation SEDs for the prose and reconstructed branches."""
    branches = {"prose": E_MAX_PROSE, "fig2": E_MAX_FIG2}
    arrays = {"e_gamma_gev": E_GAMMA_GEV, "bench_gev": BENCH_GEV}
    bench: dict = {}
    for name, e_max in branches.items():
        arrays[f"sed_{name}"] = np.array([thomson_delta_sed(E_GAMMA_GEV, m, e_max) for m in MODELS])
        bench[name] = {m[0]: thomson_delta_sed(BENCH_GEV, m, e_max).tolist() for m in MODELS}
    arrays["sed_fig2_advection"] = np.array(
        [[thomson_delta_sed(E_GAMMA_GEV, m, E_MAX_FIG2, t) for m in MODELS] for t in T_ADV.values()]
    )
    arrays["sed_prose_advection"] = np.array(
        [
            [thomson_delta_sed(E_GAMMA_GEV, m, E_MAX_PROSE, t) for m in MODELS]
            for t in T_ADV.values()
        ]
    )
    fig2 = np.array([bench["fig2"][m[0]] for m in MODELS])
    spread = 1.0 - fig2.min(axis=0) / fig2.max(axis=0)
    summary = {
        "sed_benchmarks_gev_cm2_s_sr": bench,
        "advection_times_myr": {key: val / MYR for key, val in T_ADV.items()},
        "fig2_model_spread": {
            "100gev": float(spread[BENCH_GEV == 100.0][0]),
            "1tev": float(spread[BENCH_GEV == 1000.0][0]),
        },
    }
    return arrays, summary


def kn_audit(n_e: int, seed: tuple) -> tuple[dict, dict]:
    """Klein-Nishina kernel/cooling and injection-cutoff audit without escape."""
    arrays: dict = {}
    bench: dict = {}

    def store(key: str, grid: np.ndarray, spectrum: np.ndarray) -> None:
        arrays[f"sed_{key}"] = kernel_sed(E_GAMMA_GEV, grid, spectrum, seed)
        bench[key] = kernel_sed(BENCH_GEV, grid, spectrum, seed).tolist()

    for tag, e_max in (("20tev", E_MAX_PROSE), ("40tev", E_MAX_FIG2)):
        grid = np.geomspace(E_MIN, e_max, n_e)
        b_kn, ratio = kn_cooling(grid, seed)
        n_thomson = electron_spectrum(grid, None, e_max)
        n_kn = lr.finite_age_one_zone_spectrum(
            grid, injection_norm(e_max) * grid**-P_INJ, b_kn, T_AGE
        )
        arrays[f"sed_delta_{tag}"] = thomson_delta_sed(E_GAMMA_GEV, None, e_max)
        bench[f"delta_{tag}"] = thomson_delta_sed(BENCH_GEV, None, e_max).tolist()
        store(f"kernel_thomson_cooling_{tag}", grid, n_thomson)
        store(f"kernel_kn_cooling_{tag}", grid, n_kn)
        arrays[f"kn_e_gev_{tag}"] = grid / GEV
        arrays[f"kn_n_thomson_{tag}"] = n_thomson * GEV  # GeV^-1
        arrays[f"kn_n_kn_{tag}"] = n_kn * GEV
        arrays[f"kn_loss_ratio_{tag}"] = ratio

    # Loss-limited DSA turnover: Q = K E^-p exp(-E / E_cut) with the same L_inj above E_min.
    grid = np.geomspace(E_MIN, 20.0 * E_MAX_PROSE, n_e)
    q_exp = lr.cutoff_power_law_injection(grid, P_INJ, E_MAX_PROSE, L_INJ, E_MIN)
    n_exp = lr.finite_age_one_zone_spectrum(grid, q_exp, kn_cooling(grid, seed)[0], T_AGE)
    store("kernel_kn_cooling_exp_cutoff", grid, n_exp)
    arrays["kn_e_gev_exp_cutoff"] = grid / GEV
    arrays["kn_n_exp_cutoff"] = n_exp * GEV
    return arrays, {
        "kn_benchmarks_gev_cm2_s_sr": bench,
        "kn_exp_cutoff_tev": float(E_MAX_PROSE / TEV),
    }


def rim_audit(n_rim: int = N_RIM) -> tuple[dict, dict]:
    """Fig. 3: transport lengths, limb boosts, angular widths, and shell brightness profiles."""
    energy = np.geomspace(GEV, E_MAX_PROSE, n_rim)
    rims = [
        cooling_limited_rim_width(
            diffusion_coefficient(energy, model),
            V_SHOCK,
            1.0 / (B0 * energy),
            T_AGE,
            R_SHOCK,
            compression_ratio=COMPRESSION,
            distance_cm=D_LIMB,
        )
        for model in MODELS
    ]
    pc = lr.PC_TO_CM
    fine = np.geomspace(1.0e-5, 0.3, 120)
    # Include the exact inner-edge tangent cusps b = r_in / R of every 20 TeV shell
    cusps = []
    for rim in rims:
        l_in_top, l_tot_top = float(rim.l_in_cm[-1]), float(rim.l_total_cm[-1])
        cusps.append(max(1.0 - l_tot_top / R_SHOCK, 0.0))
        cusps.append(max(1.0 - l_in_top / R_SHOCK, 0.0))
    b_over_r = np.unique(
        np.concatenate([np.linspace(0.0, 1.3, 261), 1.0 - fine, 1.0 + fine, np.array(cusps)])
    )
    profiles = {"interior": [], "straddling": []}
    at_top: dict = {}
    for model, rim in zip(MODELS, rims):
        l_in, l_out, l_tot = (float(x[-1]) for x in (rim.l_in_cm, rim.l_out_cm, rim.l_total_cm))
        shells = {
            "interior": (max(R_SHOCK - l_tot, 0.0), R_SHOCK),
            "straddling": (max(R_SHOCK - l_in, 0.0), R_SHOCK + l_out),
        }
        for name, (r_in, r_out) in shells.items():
            volume = 4.0 * np.pi * (r_out**3 - r_in**3) / 3.0
            path = uniform_shell_path_length(b_over_r * R_SHOCK, r_in, r_out)
            profiles[name].append(AREA * path / volume)  # I(b) / I_ref, I_ref = L / (4 pi^2 R^2)
        r_in_str, r_out_str = shells["straddling"]
        f_enclosed = 1.0 - (max(r_out_str**2 - R_SHOCK**2, 0.0) ** 1.5) / (
            r_out_str**3 - r_in_str**3
        )
        at_top[model[0]] = {
            "l_in_pc": l_in / pc,
            "l_out_pc": l_out / pc,
            "l_total_pc": l_tot / pc,
            "boost_interior": float(rim.boost_interior[-1]),
            "boost_straddling": float(rim.boost_straddling[-1]),
            "boost_straddling_aperture": float(rim.boost_straddling_aperture[-1]),
            "boost_straddling_full_disk": float(rim.boost_straddling_full_disk[-1]),
            "enclosed_fraction_r": float(f_enclosed),
            "peak_b_over_r_interior": float(shells["interior"][0] / R_SHOCK),
            "peak_b_over_r_straddling": float(shells["straddling"][0] / R_SHOCK),
            "boost_thin_shell": math.sqrt(R_SHOCK / (2.0 * l_tot)),
            "boost_formula": float(uniform_shell_limb_boost(shells["interior"][0], R_SHOCK)),
            "theta_10kpc_deg": float(rim.angular_width_deg[-1]),
            "theta_m31_deg": math.degrees(math.atan2(l_tot, D_M31)),
            "below_1kpc": bool(l_tot < KPC),
        }
    # Rim intensity B x I_E at 0.5 and 1 TeV (Roy quotes 5e-7 to 1e-6 GeV cm^-2 s^-1 sr^-1).
    e_gamma = np.array([500.0, 1000.0])
    e_e = thomson_electron_energy(e_gamma * GEV)
    rim_intensity: dict = {}
    for model in MODELS:
        boost = cooling_limited_rim_width(
            diffusion_coefficient(e_e, model), V_SHOCK, 1.0 / (B0 * e_e), T_AGE, R_SHOCK
        ).boost_interior
        rim_intensity[model[0]] = {
            "boost": boost.tolist(),
            "prose": (boost * thomson_delta_sed(e_gamma, model, E_MAX_PROSE)).tolist(),
            "fig2": (boost * thomson_delta_sed(e_gamma, model, E_MAX_FIG2)).tolist(),
        }
    arrays = {
        "rim_e_gev": energy / GEV,
        "rim_l_in_pc": np.array([r.l_in_cm for r in rims]) / pc,
        "rim_l_out_pc": np.array([r.l_out_cm for r in rims]) / pc,
        "rim_l_total_pc": np.array([r.l_total_cm for r in rims]) / pc,
        "rim_boost_interior": np.array([r.boost_interior for r in rims]),
        "rim_boost_straddling": np.array([r.boost_straddling for r in rims]),
        "rim_boost_straddling_aperture": np.array([r.boost_straddling_aperture for r in rims]),
        "rim_boost_straddling_full_disk": np.array([r.boost_straddling_full_disk for r in rims]),
        "rim_theta_10kpc_deg": np.array([r.angular_width_deg for r in rims]),
        "shell_b_over_r": b_over_r,
        "shell_profile_interior": np.array(profiles["interior"]),
        "shell_profile_straddling": np.array(profiles["straddling"]),
    }
    summary = {
        "rim_at_20tev": at_top,
        "rim_intensity_gev_cm2_s_sr": {"e_gamma_gev": e_gamma.tolist(), **rim_intensity},
        "ctao": {
            "psf_deg": CTAO_PSF_DEG,
            "prose_theta_10kpc_deg": {
                "bohm_20pc": math.degrees(math.atan2(20.0 * pc, D_LIMB)),
                "galactic_0p6kpc": math.degrees(math.atan2(0.6 * KPC, D_LIMB)),
            },
            "bubble_theta_m31_deg": math.degrees(math.atan2(R_SHOCK, D_M31)),
        },
    }
    return arrays, summary


def energy_budgets(n_e: int) -> dict:
    """Leaky-box power budget (fractions of the injected power) for both branches."""
    out: dict = {}
    for name, e_max in (("prose", E_MAX_PROSE), ("fig2", E_MAX_FIG2)):
        grid = np.geomspace(E_MIN, e_max, n_e)
        norm = injection_norm(e_max)
        out[name] = {}
        for model in MODELS:
            t_diff0 = diffusion_time_1gev(model)
            storage = finite_age_storage_power(
                lambda e: norm * np.power(e, -P_INJ),
                B0,
                T_AGE,
                E_MIN,
                e_max,
                t_diff0_s=t_diff0,
                e0_erg=GEV,
                delta=model[2],
                n_panels=4,
            )
            budget = leaky_box_energy_budget(
                grid,
                electron_spectrum(grid, model, e_max),
                norm * grid**-P_INJ,
                B0 * grid**2,
                power_law_diffusion_escape_time(grid, R_SHOCK, model[1], GEV, model[2]),
                storage_power_erg_s=storage,
            )
            injected = budget.injected_erg_s
            out[name][model[0]] = {
                "injected_erg_s": injected,
                "radiated": budget.radiated_erg_s / injected,
                "ic_radiated": budget.radiated_erg_s * (B0_IC / B0) / injected,
                "escaped": budget.escaped_erg_s / injected,
                "boundary": budget.boundary_erg_s / injected,
                "storage": budget.storage_erg_s / injected,
                "closure": budget.closure,
            }
    return {"energy_budget": out}


def run(cfg: dict[str, int]) -> tuple[dict, dict]:
    """Run every stage at the given grid sizes and return (arrays, summary)."""
    seed = seed_field(cfg["n_seed"])
    arrays: dict = {}
    summary: dict = {}
    for part_arrays, part_summary in (
        timescales(seed),
        thomson_branches(),
        kn_audit(cfg["n_e"], seed),
        rim_audit(cfg["n_rim"]),
        ({}, energy_budgets(cfg["n_e"])),
    ):
        arrays.update(part_arrays)
        summary.update(part_summary)
    return arrays, summary


def main() -> None:
    """Parse the CLI, run the selected scale, and save summary.json and results.npz."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scale", choices=sorted(SCALES), default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)

    start = time.perf_counter()
    arrays, summary = run(SCALES[args.scale])
    summary["scale"] = args.scale
    summary["grid"] = SCALES[args.scale]
    summary["model_keys"] = [m[0] for m in MODELS]
    summary["compute_runtime_s"] = round(time.perf_counter() - start, 2)
    np.savez_compressed(out / "results.npz", **arrays)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    energies = summary["characteristic_energies"]
    print(f"[{args.scale}] compute {summary['compute_runtime_s']:.2f} s")
    print(
        f"  E_br = {energies['e_br_gev']:.2f} GeV (grid {energies['grid_e_br_gev']:.2f}), "
        f"E_max = {energies['e_max_thomson_tev']:.2f} TeV (grid "
        f"{energies['grid_e_max_tev']:.2f}), KN {energies['e_max_kn_tev']:.2f} TeV"
    )
    for key, rim in summary["rim_at_20tev"].items():
        print(
            f"  {key}: l = {rim['l_total_pc']:.2f} pc, B = {rim['boost_interior']:.2f} "
            f"(straddling {rim['boost_straddling']:.2f})"
        )
    closure = max(abs(v["closure"]) for b in summary["energy_budget"].values() for v in b.values())
    print(f"  max energy-budget closure error = {closure:.2e}")
    print(f"Outputs written to {out}")


if __name__ == "__main__":
    main()
