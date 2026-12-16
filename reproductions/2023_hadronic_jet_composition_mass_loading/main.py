"""Cold reproduction of Kantzas et al. (2023): composition & mass-loading in hadronic jets.

Paper:
    D. Kantzas, S. Markoff, M. Lucchini, C. Ceccobello & K. Chatterjee (2023),
    "Exploring the role of composition and mass-loading on the properties of
    hadronic jets", MNRAS 520(4), 6017-6039
    (DOI: 10.1093/mnras/stad521, arXiv:2301.06382v1).

Inputs / Outputs:
    * Strictly cold executable: reads NO files from `reference/` or external caches.
    * Writes compact numerical arrays to `<out>/results.npz` and diagnostics to
      `<out>/summary.json` (default `--scale default` writes to `outputs/`;
      non-default scales are isolated via `astrolab._io`).

Command:
    python reproductions/2023_hadronic_jet_composition_mass_loading/main.py --scale default

Physics & Reusable Toolkits:
    * Relativistic pair-proton plasma thermodynamics (`astrolab.jet_thermodynamics`):
      Maxwell-Juttner & power-law moments, specific enthalpy `h(eta_e, <eps_e>, <eps_p>)`,
      hot vs. cold magnetization, multiplicative vs. additive Bernoulli invariant `mu`,
      critical proton-acceleration enthalpy `h_crit`, joint number- and kinetic-energy-
      conserving proton solver `solve_consistent_proton_powerlaw`, and lateral-escape
      maximum Lorentz factor `eps_p,max`.
    * Axial jet kinematics & GRMHD-calibrated mass loading (`astrolab.jet_mass_loading`):
      parabolic-to-conical steady Bernoulli solver, B10 polynomials & post-loading
      continuation, `f_rho = 10` entrainment density boost, grid-independent Appendix C
      `constrain_h` artificial mass-loss guard, and Discussion `f_heat` dissipation ramp.
    * Clean-room multi-zone lepto-hadronic SED scaling check directly reusing
      `astrolab.leptonic_radiation`, `astrolab.jet_synchrotron`, `astrolab.hadronic_pp`,
      `astrolab.hadronic_radiation`, and `astrolab.cr_kinematics` with stationary
      continuous-jet Doppler boosting (`delta^3 V_lab`) and per-zone particle-number
      and enthalpy-budget conservation.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
from astropy import constants as const
from astropy import units as u
from scipy.optimize import brentq

from astrolab._io import DEFAULT_DIRS, add_output_argument, output_directory
from astrolab.cr_kinematics import GEV_TO_ERG, M_PROTON_GEV
from astrolab.hadronic_pp import pp_gamma_differential_cross_section
from astrolab.hadronic_radiation import gamma_emissivity_from_intensity
from astrolab.jet_mass_loading import (
    GAMMA_SOUND_REL,
    b10_mu_polynomial,
    b10_polynomial_profiles,
    b10_post_loading_extrapolation,
    solve_mass_loaded_jet_profile,
    solve_steady_jet_profile,
)
from astrolab.jet_synchrotron import E_CHARGE_ESU, KPC_TO_CM, doppler_factor
from astrolab.jet_thermodynamics import (
    C_CGS,
    ME_C2_ERG,
    ME_C2_KEV,
    SIGMA_T_CGS,
    bernoulli_mu,
    critical_proton_enthalpy,
    eddington_luminosity_erg_s,
    gravitational_radius_cm,
    lateral_escape_max_lorentz,
    maxwell_juttner_mean_lorentz,
    power_law_mean_lorentz,
    proton_energy_density,
    proton_power_fraction,
    solve_consistent_proton_powerlaw,
    specific_enthalpy,
)
from astrolab.leptonic_radiation import synchrotron_kernel_isotropic

H_PLANCK_CGS: float = float(const.h.to_value(u.erg * u.s))

SCALES: dict[str, dict[str, int]] = {
    "test": {
        "n_eta": 50,
        "n_z": 120,
        "n_h": 120,
        "n_sed_base": 4,
        "n_sed_mid": 8,
        "n_sed_out": 6,
        "n_nu_syn": 65,
        "n_e_gamma": 28,
        "n_gamma_e": 120,
    },
    "default": {
        "n_eta": 50,
        "n_z": 240,
        "n_h": 240,
        "n_sed_base": 6,
        "n_sed_mid": 14,
        "n_sed_out": 8,
        "n_nu_syn": 95,
        "n_e_gamma": 38,
        "n_gamma_e": 180,
    },
    "paper": {
        "n_eta": 50,
        "n_z": 320,
        "n_h": 300,
        "n_sed_base": 8,
        "n_sed_mid": 20,
        "n_sed_out": 10,
        "n_nu_syn": 110,
        "n_e_gamma": 44,
        "n_gamma_e": 220,
    },
}


def _fixed_sed_zone_grid(
    n_base: int, n_mid: int, n_out: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fixed physical zone edges on [6, 1e6] r_g with exact breaks at 100 and 1e4 r_g."""
    e_base = np.geomspace(6.0, 100.0, n_base + 1)
    e_mid = np.geomspace(100.0, 1.0e4, n_mid + 1)
    e_out = np.geomspace(1.0e4, 1.0e6, n_out + 1)
    z_edges = np.concatenate([e_base[:-1], e_mid[:-1], e_out])
    z_centers = np.sqrt(z_edges[:-1] * z_edges[1:])
    dz_rg = np.diff(z_edges)
    return z_edges, z_centers, dz_rg


def _clean_room_multizone_sed(
    z_rg: np.ndarray,
    dz_rg: np.ndarray,
    r_cm: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    b_g: np.ndarray,
    n_e_cm3: np.ndarray,
    n_p_cm3: np.ndarray,
    rho_g_cm3: np.ndarray,
    h_prof: np.ndarray,
    *,
    z_diss_rg: float,
    rg_cm: float,
    te_kev: float,
    p_index: float,
    f_pl: float,
    f_sc: float,
    inclination_rad: float,
    dist_kpc: float,
    nu_syn_hz: np.ndarray,
    e_gamma_gev: np.ndarray,
    n_gamma_e: int,
    max_nt_proton_frac: float = 0.5,
) -> dict[str, np.ndarray]:
    """Compute optically thin clean-room multi-zone primary synchrotron + pp gamma-ray SEDs.

    Enforces:
    1. Stationary continuous-jet Lorentz transformation (`nu F_nu = delta^3 * V_lab *
       nu' q'_{nu'} / (4 pi d^2)` with lab-frame cylindrical slice `V_lab = pi r^2 dz_lab`).
    2. Shifted-exponent Maxwell-Juttner thermal base electrons and enthalpy-budget-
       admissible non-thermal fraction `f_pl_eff <= f_pl` so `Gamma_e U_e <= h rho c^2`
       in every zone.
    3. Joint particle-number- and kinetic-energy-conserving non-thermal proton spectrum
       via `solve_consistent_proton_powerlaw` (`0 <= n_p,NT <= max_nt_proton_frac * n_p`),
       using the remaining cold proton population `n_p_cold = n_p - n_p,NT` as `pp` targets.
    """
    theta_e = te_kev / ME_C2_KEV
    ge_thermal_mean = float(maxwell_juttner_mean_lorentz(theta_e))
    dist_cm = dist_kpc * KPC_TO_CM
    inv_4pi_d2 = 1.0 / (4.0 * np.pi * dist_cm**2)
    dz_cm = dz_rg * rg_cm

    delta = np.asarray(doppler_factor(beta, inclination_rad), dtype=np.float64)
    nu_fnu_syn_base = np.zeros_like(nu_syn_hz)
    nu_fnu_syn_outer = np.zeros_like(nu_syn_hz)
    nu_fnu_pp = np.zeros_like(e_gamma_gev)
    l_syn_lab_zones = np.zeros_like(z_rg)
    log_nu_syn = np.log(nu_syn_hz)

    u_e_arr = np.zeros_like(z_rg)
    u_p_arr = np.zeros_like(z_rg)
    u_p_signed_arr = np.zeros_like(z_rg)
    k_p_arr = np.zeros_like(z_rg)
    n_p_nt_arr = np.zeros_like(z_rg)
    n_p_cold_arr = np.copy(n_p_cm3)
    eps_p_min_arr = np.ones_like(z_rg)
    eps_p_max_arr = np.zeros_like(z_rg)
    f_pl_eff_arr = np.zeros_like(z_rg)
    feasible_arr = np.ones(z_rg.shape, dtype=np.int8)

    def dsigma_pp(tp_gev: np.ndarray, eg_gev: np.ndarray) -> np.ndarray:
        return pp_gamma_differential_cross_section(
            tp_gev, eg_gev, model="pythia8", allow_extrapolation=True
        )

    for i in range(z_rg.size):
        b_i = float(b_g[i])
        r_i = float(r_cm[i])
        ne_i = float(n_e_cm3[i])
        np_i = float(n_p_cm3[i])
        rho_i = float(rho_g_cm3[i])
        h_i = float(h_prof[i])
        d_i = float(delta[i])
        # Stationary lab-frame slice volume V_lab = pi * r^2 * dz_lab
        vol_lab = np.pi * r_i**2 * float(dz_cm[i])

        # Comoving photon energies corresponding to observer nu_syn_hz
        e_phot_prime = H_PLANCK_CGS * nu_syn_hz / d_i

        # Physical electron ceiling without artificial upward clamping
        eps_e_esc = float(
            lateral_escape_max_lorentz(b_i, r_i, f_sc=f_sc, mass_g=ME_C2_ERG / C_CGS**2)
        )
        gamma_cool = float(np.sqrt(4.5 * np.pi * E_CHARGE_ESU * f_sc / (SIGMA_T_CGS * b_i)))
        eps_e_max_phys = min(eps_e_esc, gamma_cool, 2.0e6)
        eps_e_min = max(1.5, theta_e)
        # Shifted-exponent Maxwell-Juttner distribution with enthalpy-limited thermal
        # electron temperature theta_loc whenever local enthalpy budget per lepton
        # falls below the base thermal value, enforcing Gamma_e * U_e <= h * rho * c^2.
        u_e_budget = (h_i * rho_i * C_CGS**2) / (4.0 / 3.0)
        mean_kin_budget = u_e_budget / (ne_i * ME_C2_ERG)
        theta_loc = theta_e
        if ge_thermal_mean - 1.0 > mean_kin_budget:
            if mean_kin_budget <= 1.0e-8:
                theta_loc = 1.0e-8
            else:
                theta_loc = float(
                    brentq(
                        lambda th: float(maxwell_juttner_mean_lorentz(th)) - 1.0 - mean_kin_budget,
                        1.0e-8,
                        theta_e,
                        xtol=1.0e-12,
                        rtol=1.0e-12,
                    )
                )

        ge_top = max(45.0 * theta_loc, 10.0, 5.0 * eps_e_max_phys)
        ge_th_end = min(ge_top, 1.0 + 20.0 * theta_loc)
        n_th = max(40, n_gamma_e // 2)
        n_tail = max(40, n_gamma_e - n_th)
        ge_th_grid = 1.0 + np.geomspace(1.0e-5 * min(1.0, theta_loc), ge_th_end - 1.0, n_th)
        if ge_top > ge_th_end * 1.01:
            ge_tail_grid = np.geomspace(ge_th_end, ge_top, n_tail + 1)[1:]
            ge_grid = np.concatenate([ge_th_grid, ge_tail_grid])
        else:
            ge_grid = ge_th_grid
        e_grid = ge_grid * ME_C2_ERG

        log_mj = (
            np.log(ge_grid)
            + 0.5 * np.log(np.maximum(ge_grid**2 - 1.0, 1.0e-300))
            - (ge_grid - ge_grid[0]) / theta_loc
        )
        mj_raw = np.exp(log_mj - float(np.max(log_mj)))
        mj_norm = float(np.trapezoid(mj_raw, ge_grid))
        if mj_norm <= 0.0 or not np.isfinite(mj_norm):
            raise RuntimeError(
                f"Maxwell-Juttner normalization failed at zone {i} (theta={theta_loc})."
            )
        dn_dge_th_unit = mj_raw / mj_norm
        u_e_th_unit = float(np.trapezoid((ge_grid - 1.0) * dn_dge_th_unit, ge_grid) * ME_C2_ERG)
        u_e_th = ne_i * u_e_th_unit

        f_eff = 0.0
        if z_rg[i] >= z_diss_rg and eps_e_max_phys > eps_e_min * 1.05:
            pl_raw = np.where(
                ge_grid >= eps_e_min,
                ge_grid ** (-p_index) * np.exp(-ge_grid / eps_e_max_phys),
                0.0,
            )
            pl_norm = float(np.trapezoid(pl_raw, ge_grid))
            if pl_norm > 0.0:
                dn_dge_pl_unit = pl_raw / pl_norm
                u_e_pl_unit = float(
                    np.trapezoid((ge_grid - 1.0) * dn_dge_pl_unit, ge_grid) * ME_C2_ERG
                )
                # Cap f_pl_eff so Gamma_e * U_e never exceeds h * rho * c^2
                if u_e_pl_unit > u_e_th_unit:
                    surplus = max(0.0, u_e_budget - u_e_th)
                    f_max_budget = surplus / (ne_i * (u_e_pl_unit - u_e_th_unit))
                    f_eff = min(f_pl, max(0.0, f_max_budget))
                else:
                    f_eff = f_pl if u_e_th <= u_e_budget else 0.0
                dn_dge = ne_i * ((1.0 - f_eff) * dn_dge_th_unit + f_eff * dn_dge_pl_unit)
            else:
                dn_dge = ne_i * dn_dge_th_unit
        else:
            dn_dge = ne_i * dn_dge_th_unit
        f_pl_eff_arr[i] = f_eff

        # Actual lepton kinetic energy density in zone i
        u_e_i = float(np.trapezoid((ge_grid - 1.0) * dn_dge, ge_grid) * ME_C2_ERG)
        u_e_arr[i] = u_e_i

        # Stationary continuous-jet synchrotron flux: delta^3 * V_lab * E'^2 j_E' / (4 pi d^2)
        dn_de = dn_dge / ME_C2_ERG
        kernel = synchrotron_kernel_isotropic(e_phot_prime, e_grid, b_i)
        j_e_prime = np.trapezoid(kernel * dn_de[None, :], e_grid, axis=1)
        nu_fnu_zone = (d_i**3) * vol_lab * (e_phot_prime**2 * j_e_prime) * inv_4pi_d2
        # Angle-integrated one-sided lab-frame power: (4 pi d^2 gamma / delta^3) int nu F_nu d ln nu
        g_i = float(gamma[i])
        l_syn_lab_zones[i] = (4.0 * np.pi * dist_cm**2 * g_i / (d_i**3)) * float(
            np.trapezoid(nu_fnu_zone, log_nu_syn)
        )
        if z_rg[i] < z_diss_rg:
            nu_fnu_syn_base += nu_fnu_zone
        else:
            nu_fnu_syn_outer += nu_fnu_zone

        # Hadronic pp -> pi0 -> 2 gamma above z_diss with joint number & energy conservation
        if z_rg[i] >= z_diss_rg:
            eps_p_max = float(lateral_escape_max_lorentz(b_i, r_i, f_sc=f_sc))
            eps_p_max_arr[i] = eps_p_max
            u_p_signed = float(proton_energy_density(h_i, rho_i, u_e_i, floor_zero=False))
            u_p_signed_arr[i] = u_p_signed
            u_p_i = max(0.0, u_p_signed)
            u_p_arr[i] = u_p_i
            if u_p_i > 0.0 and eps_p_max > 2.0:
                sol = solve_consistent_proton_powerlaw(
                    u_p_i,
                    np_i,
                    p=p_index,
                    eps_max=eps_p_max,
                    eps_min_floor=1.0,
                    max_nt_fraction=max_nt_proton_frac,
                )
                feasible_arr[i] = 1 if sol.feasible else 0
                k_p_arr[i] = sol.k_p
                eps_p_min_arr[i] = sol.eps_min
                n_p_nt_arr[i] = sol.n_p_nt
                n_p_cold_arr[i] = sol.n_p_cold
                if sol.feasible and sol.k_p > 0.0 and sol.n_p_cold > 0.0:
                    e_gam_prime = e_gamma_gev / d_i
                    tp_min_gev = max(0.0, (sol.eps_min - 1.0) * M_PROTON_GEV)
                    tp_max_gev = min(50.0 * eps_p_max * M_PROTON_GEV, 1.0e8)

                    def proton_intensity_fn(
                        tp_gev: np.ndarray,
                        kp: float = sol.k_p,
                        epmin: float = sol.eps_min,
                        epmax: float = eps_p_max,
                    ) -> np.ndarray:
                        eps_p = 1.0 + tp_gev / M_PROTON_GEV
                        beta_p = np.sqrt(np.maximum(1.0 - 1.0 / eps_p**2, 0.0))
                        dn_dtp = np.where(
                            eps_p >= epmin,
                            (kp / M_PROTON_GEV) * eps_p ** (-p_index) * np.exp(-eps_p / epmax),
                            0.0,
                        )
                        return (beta_p * C_CGS / (4.0 * np.pi)) * dn_dtp

                    q_gam_prime = gamma_emissivity_from_intensity(
                        e_gam_prime,
                        proton_intensity_fn,
                        hydrogen_density_cm3=sol.n_p_cold,
                        dsigma_fn=dsigma_pp,
                        tp_min_gev=tp_min_gev if tp_min_gev > 0.0 else None,
                        tp_max_gev=tp_max_gev,
                        n_per_segment=18,
                    )
                    e2_q_erg = (e_gam_prime**2 * q_gam_prime) * GEV_TO_ERG
                    nu_fnu_pp += (d_i**3) * vol_lab * e2_q_erg * inv_4pi_d2

    return {
        "nu_fnu_syn_base": nu_fnu_syn_base,
        "nu_fnu_syn_outer": nu_fnu_syn_outer,
        "nu_fnu_pp": nu_fnu_pp,
        "l_syn_lab_zones": l_syn_lab_zones,
        "l_syn_lab_total": np.array(float(np.sum(l_syn_lab_zones)), dtype=np.float64),
        "rho": rho_g_cm3,
        "n_e": n_e_cm3,
        "n_p": n_p_cm3,
        "h": h_prof,
        "u_e": u_e_arr,
        "u_p": u_p_arr,
        "u_p_signed": u_p_signed_arr,
        "k_p": k_p_arr,
        "n_p_nt": n_p_nt_arr,
        "n_p_cold": n_p_cold_arr,
        "eps_p_min": eps_p_min_arr,
        "eps_p_max": eps_p_max_arr,
        "f_pl_eff": f_pl_eff_arr,
        "feasible": feasible_arr,
        "ge_thermal_mean": np.array(ge_thermal_mean),
    }


def _resolve_output_dir(scale: str, output_dir: pathlib.Path | None) -> pathlib.Path:
    script_dir = pathlib.Path(__file__).resolve().parent
    protected = (script_dir / "outputs").resolve()
    target = (
        (script_dir / DEFAULT_DIRS.get(scale, f"{scale}_output")).resolve()
        if output_dir is None
        else output_dir.resolve()
    )
    if scale != "default" and (target == protected or protected in target.parents):
        raise ValueError(
            f"Non-default scale {scale!r} must not write inside protected directory '{protected}'."
        )
    target.mkdir(parents=True, exist_ok=True)
    return target


def run(scale: str = "default", output_dir: pathlib.Path | None = None) -> dict[str, object]:
    """Execute the strictly cold Kantzas et al. (2023) reproduction."""
    if scale not in SCALES:
        raise ValueError(f"Unknown scale {scale!r}; expected one of {sorted(SCALES)}.")
    cfg = SCALES[scale]
    t0 = time.perf_counter()

    out_dir = _resolve_output_dir(scale, output_dir)

    # ------------------------------------------------------------------
    # 1. Specific enthalpy h(eta_e) across Fig. 1 (p=2.2) & Fig. A1 (p=1.7)
    # ------------------------------------------------------------------
    eta_grid = np.geomspace(1.0e-1, 1.0e7, cfg["n_eta"])
    eps_e_max_grid = np.geomspace(1.0e2, 1.0e7, 40)

    panel_specs = [
        ("fig1a_p2.2_gemin1.5_gpav1", 2.2, 1.5, 1.0, 1.0),
        ("fig1b_p2.2_gemin10_gpav1", 2.2, 10.0, 1.0, 1.0),
        ("fig1c_p2.2_gemin1.5_gpav5", 2.2, 1.5, 1.0, 1.0e7),
        ("fig1e_p2.2_gemin1.5_gpav56", 2.2, 1.5, 10.0, 1.0e7),
        ("figa1a_p1.7_gemin1.5_gpav1", 1.7, 1.5, 1.0, 1.0),
        ("figa1f_p1.7_gemin10_gpav1448", 1.7, 10.0, 10.0, 1.0e7),
    ]
    arrays: dict[str, np.ndarray] = {
        "eta_grid": eta_grid,
        "eps_e_max_grid": eps_e_max_grid,
    }
    for pid, p_idx, ge_min, gp_min, gp_max in panel_specs:
        gp_mean = (
            1.0 if gp_max == 1.0 else power_law_mean_lorentz(p_idx, gp_min, gp_max, cutoff="hard")
        )
        ge_means = np.array(
            [
                power_law_mean_lorentz(p_idx, ge_min, float(em), cutoff="hard")
                for em in eps_e_max_grid
            ],
            dtype=np.float64,
        )
        h_mat = np.array(
            [
                specific_enthalpy(eta_grid, float(gm), gp_mean, allow_subunity_eta=True)
                for gm in ge_means
            ],
            dtype=np.float64,
        )
        arrays[f"{pid}_ge_means"] = ge_means
        arrays[f"{pid}_gp_mean"] = np.array(gp_mean, dtype=np.float64)
        arrays[f"{pid}_h"] = h_mat

    # Counterfactuals for Fig. 1c caption's stated eps_p_max = 100 (hard & exponential)
    gp_mean_caption100_hard = power_law_mean_lorentz(2.2, 1.0, 100.0, cutoff="hard")
    gp_mean_caption100_exp = power_law_mean_lorentz(2.2, 1.0, 100.0, cutoff="exponential")
    arrays["fig1c_caption100_gp_mean_hard"] = np.array(gp_mean_caption100_hard)
    arrays["fig1c_caption100_gp_mean_exp"] = np.array(gp_mean_caption100_exp)
    arrays["fig1c_caption100_h_c0"] = np.asarray(
        specific_enthalpy(
            eta_grid,
            float(arrays["fig1c_p2.2_gemin1.5_gpav5_ge_means"][0]),
            gp_mean_caption100_hard,
            allow_subunity_eta=True,
        ),
        dtype=np.float64,
    )
    arrays["fig1c_caption100_exp_h_c0"] = np.asarray(
        specific_enthalpy(
            eta_grid,
            float(arrays["fig1c_p2.2_gemin1.5_gpav5_ge_means"][0]),
            gp_mean_caption100_exp,
            allow_subunity_eta=True,
        ),
        dtype=np.float64,
    )

    # ------------------------------------------------------------------
    # 2. Steady-state magnetized jet Bernoulli evolution (Fig. 2 & Fig. B4)
    # ------------------------------------------------------------------
    z_steady = np.geomspace(6.0, 1.0e8, cfg["n_z"])
    z_b4 = np.geomspace(6.0, 1.0e8, 80)
    arrays["z_steady"] = z_steady
    arrays["z_b4"] = z_b4

    ge_base_fig2 = float(maxwell_juttner_mean_lorentz(500.0 / ME_C2_KEV))
    fig2_cases = [
        ("fig2a_eta1_lep", 1.0, 6.0, 1.0),
        ("fig2b_eta1e4_lep", 1.0e4, 6.0, 1.0),
        ("fig2c_eta1_had", 1.0, 6.0, 4.0),
        ("fig2d_eta1e4_had", 1.0e4, 6.0, 4.0),
    ]
    for cid, eta_v, ge_v, gp_v in fig2_cases:
        h0_v = float(specific_enthalpy(eta_v, ge_base_fig2, 1.0))
        h_acc_v = float(specific_enthalpy(eta_v, ge_v, gp_v))
        prof = solve_steady_jet_profile(
            z_steady,
            z0_rg=6.0,
            z_acc_rg=1000.0,
            r0_rg=5.0,
            gamma0=GAMMA_SOUND_REL,
            gamma_acc=3.0,
            sigma_acc=0.1,
            h0=h0_v,
            h_acc=h_acc_v,
        )
        arrays[f"{cid}_gamma"] = prof.gamma
        arrays[f"{cid}_sigma"] = prof.sigma
        arrays[f"{cid}_h"] = prof.h
        arrays[f"{cid}_mu"] = prof.mu

    ge_b4_base = float(maxwell_juttner_mean_lorentz(2500.0 / ME_C2_KEV))
    h0_b4 = float(specific_enthalpy(1.0e4, ge_b4_base, 1.0))
    h_acc_b4 = float(specific_enthalpy(1.0e4, 32.0, 4.0))
    prof_b4 = solve_steady_jet_profile(
        z_b4,
        z0_rg=6.0,
        z_acc_rg=1000.0,
        r0_rg=5.0,
        gamma0=GAMMA_SOUND_REL,
        gamma_acc=3.0,
        sigma_acc=0.1,
        h0=h0_b4,
        h_acc=h_acc_b4,
    )
    arrays["b4_gamma"] = prof_b4.gamma
    arrays["b4_sigma"] = prof_b4.sigma
    arrays["b4_h"] = prof_b4.h
    arrays["b4_mu"] = prof_b4.mu
    arrays["b4_mu_additive"] = np.asarray(
        bernoulli_mu(prof_b4.gamma, prof_b4.sigma, prof_b4.h, convention="additive"),
        dtype=np.float64,
    )

    # ------------------------------------------------------------------
    # 3. Mass-loaded jets (Figs. 4, 5, 6, 9 & Appendix C)
    # ------------------------------------------------------------------
    z_ml = np.geomspace(6.0, 1.0e8, cfg["n_z"])
    arrays["z_ml"] = z_ml

    x_b10 = np.linspace(0.0, 2.0, 201)
    sig_b10, gam_b10, h_b10 = b10_polynomial_profiles(x_b10)
    mu_b10_poly = b10_mu_polynomial(x_b10)
    mu_b10_add = np.asarray(bernoulli_mu(gam_b10, sig_b10, h_b10, convention="additive"))
    mu_b10_mult = np.asarray(bernoulli_mu(gam_b10, sig_b10, h_b10, convention="multiplicative"))
    x_post = np.linspace(2.0, 6.0, 101)
    sig_post_raw, h_post_raw = b10_post_loading_extrapolation(x_post)
    arrays.update(
        {
            "x_b10": x_b10,
            "sig_b10": sig_b10,
            "gam_b10": gam_b10,
            "h_b10": h_b10,
            "mu_b10_poly": mu_b10_poly,
            "mu_b10_add": mu_b10_add,
            "mu_b10_mult": mu_b10_mult,
            "x_post": x_post,
            "sig_post_raw": sig_post_raw,
            "h_post_raw": h_post_raw,
        }
    )

    ge_200 = float(maxwell_juttner_mean_lorentz(200.0 / ME_C2_KEV))
    h0_200_eta1 = float(specific_enthalpy(1.0, ge_200, 1.0))
    h0_200_eta1e4 = float(specific_enthalpy(1.0e4, ge_200, 1.0))

    ml_eta1 = solve_mass_loaded_jet_profile(
        z_ml,
        z0_rg=6.0,
        z_diss_rg=100.0,
        z_load_end_rg=1.0e4,
        r0_rg=10.0,
        gamma_acc=3.0,
        sigma0=40.0,
        h0=h0_200_eta1,
        eta_e0=1.0,
        f_rho=10.0,
    )
    ml_eta1e4 = solve_mass_loaded_jet_profile(
        z_ml,
        z0_rg=6.0,
        z_diss_rg=100.0,
        z_load_end_rg=1.0e4,
        r0_rg=10.0,
        gamma_acc=3.0,
        sigma0=40.0,
        h0=h0_200_eta1e4,
        eta_e0=1.0e4,
        f_rho=10.0,
    )
    ml_b10_fid = solve_mass_loaded_jet_profile(
        z_ml,
        z0_rg=6.0,
        z_diss_rg=100.0,
        z_load_end_rg=1.0e4,
        r0_rg=10.0,
        gamma_acc=2.5,
        sigma0=10.0,
        h0=float(h_b10[0]),
        eta_e0=1.0,
        f_rho=10.0,
        continuous_post_loading=False,
    )
    for prefix, pr in (
        ("ml_eta1", ml_eta1),
        ("ml_eta1e4", ml_eta1e4),
        ("ml_b10_fid", ml_b10_fid),
    ):
        arrays[f"{prefix}_gamma"] = pr.gamma
        arrays[f"{prefix}_sigma"] = pr.sigma
        arrays[f"{prefix}_h"] = pr.h
        arrays[f"{prefix}_mu"] = pr.mu
        arrays[f"{prefix}_eta_e"] = pr.eta_e
        arrays[f"{prefix}_rho_rel"] = pr.rho_over_rho0
        arrays[f"{prefix}_rho_noload_rel"] = pr.rho_no_loading_over_rho0
        arrays[f"{prefix}_boost"] = pr.density_boost
        arrays[f"{prefix}_mass_flux_ratio"] = pr.mass_flux_ratio
        arrays[f"{prefix}_energy_flux_ratio"] = pr.energy_flux_ratio

    appc_specs = [
        ("appc_gacc3", 100.0, 5.0, 3.0, 1.0e4),
        ("appc_gacc10", 20.0, 10.0, 10.0, 1.0e4),
    ]
    for cid, te_v, s0_v, gacc_v, eta_v in appc_specs:
        h0_c = float(
            specific_enthalpy(eta_v, float(maxwell_juttner_mean_lorentz(te_v / ME_C2_KEV)), 1.0)
        )
        p_raw = solve_mass_loaded_jet_profile(
            z_ml, sigma0=s0_v, gamma_acc=gacc_v, h0=h0_c, eta_e0=eta_v, constrain_h=False
        )
        p_grd = solve_mass_loaded_jet_profile(
            z_ml, sigma0=s0_v, gamma_acc=gacc_v, h0=h0_c, eta_e0=eta_v, constrain_h=True
        )
        for tag, pr in (("raw", p_raw), ("grd", p_grd)):
            arrays[f"{cid}_{tag}_gamma"] = pr.gamma
            arrays[f"{cid}_{tag}_sigma"] = pr.sigma
            arrays[f"{cid}_{tag}_h"] = pr.h
            arrays[f"{cid}_{tag}_mu"] = pr.mu

    f_heat_values = np.array([0.0, 0.05, 0.25, 0.50], dtype=np.float64)
    h0_500_eta10 = float(
        specific_enthalpy(10.0, float(maxwell_juttner_mean_lorentz(500.0 / ME_C2_KEV)), 1.0)
    )
    arrays["f_heat_values"] = f_heat_values
    fheat_sigma, fheat_h, fheat_gamma, fheat_mu = [], [], [], []
    for fh in f_heat_values:
        pf = solve_mass_loaded_jet_profile(
            z_ml, sigma0=30.0, gamma_acc=2.5, h0=h0_500_eta10, eta_e0=10.0, f_heat=float(fh)
        )
        fheat_sigma.append(pf.sigma)
        fheat_h.append(pf.h)
        fheat_gamma.append(pf.gamma)
        fheat_mu.append(pf.mu)
    arrays["fheat_sigma"] = np.asarray(fheat_sigma)
    arrays["fheat_h"] = np.asarray(fheat_h)
    arrays["fheat_gamma"] = np.asarray(fheat_gamma)
    arrays["fheat_mu"] = np.asarray(fheat_mu)

    # ------------------------------------------------------------------
    # 4. Proton energy crisis & critical enthalpy (Fig. 10 & Fig. E1)
    # ------------------------------------------------------------------
    h_crisis_grid = np.geomspace(1.0e-3, 10.0, cfg["n_h"])
    eps_e_crisis_grid = np.linspace(1.0, 20.0, 20)
    eta_crisis_values = np.array([1.0, 10.0, 100.0], dtype=np.float64)
    mu_crisis_ref = 20.0
    arrays["h_crisis_grid"] = h_crisis_grid
    arrays["eps_e_crisis_grid"] = eps_e_crisis_grid
    arrays["eta_crisis_values"] = eta_crisis_values
    arrays["mu_crisis_ref"] = np.array(mu_crisis_ref)

    pfrac_cube = np.zeros(
        (eta_crisis_values.size, eps_e_crisis_grid.size, h_crisis_grid.size), dtype=np.float64
    )
    hcrit_mat = np.zeros((eta_crisis_values.size, eps_e_crisis_grid.size), dtype=np.float64)
    for i_eta, eta_v in enumerate(eta_crisis_values):
        for i_ge, ge_v in enumerate(eps_e_crisis_grid):
            hcrit_mat[i_eta, i_ge] = float(critical_proton_enthalpy(float(eta_v), float(ge_v)))
            pfrac_cube[i_eta, i_ge, :] = proton_power_fraction(
                h_crisis_grid, float(eta_v), float(ge_v), mu_crisis_ref, enforce_bernoulli=True
            )
    arrays["proton_power_fraction"] = pfrac_cube
    arrays["h_crit_matrix"] = hcrit_mat

    # ------------------------------------------------------------------
    # 5. Clean-room multi-zone lepto-hadronic SED scaling check
    # ------------------------------------------------------------------
    m_bh = 10.0
    dist_kpc = 3.0
    l_jet = 1.0e-3 * eddington_luminosity_erg_s(m_bh)
    rg_cm = gravitational_radius_cm(m_bh)
    z_sed_edges, z_sed, dz_sed = _fixed_sed_zone_grid(
        cfg["n_sed_base"], cfg["n_sed_mid"], cfg["n_sed_out"]
    )
    nu_syn_hz = np.geomspace(1.0e9, 1.0e24, cfg["n_nu_syn"])
    # Include exact 1 TeV (1e3 GeV) and 10 TeV (1e4 GeV) nodes on the gamma-ray grid
    e_gamma_gev = np.unique(
        np.concatenate([np.geomspace(0.1, 1.0e5, cfg["n_e_gamma"]), [1.0e2, 1.0e3, 1.0e4]])
    )
    incl_rad = np.deg2rad(45.0)
    arrays["z_sed_edges"] = z_sed_edges
    arrays["z_sed"] = z_sed
    arrays["dz_sed"] = dz_sed
    arrays["nu_syn_hz"] = nu_syn_hz
    arrays["e_gamma_gev"] = e_gamma_gev

    # Compare 6 scenarios: steady vs mass-loaded (unguarded & symmetric Appendix C guarded)
    sed_profiles = {
        "sed_steady_eta1": solve_steady_jet_profile(
            z_sed,
            z0_rg=6.0,
            z_acc_rg=100.0,
            r0_rg=10.0,
            gamma_acc=3.0,
            sigma_acc=0.1,
            h0=h0_200_eta1,
            h_acc=float(specific_enthalpy(1.0, 5.0, 4.0)),
            m_bh_msun=m_bh,
            l_jet_erg_s=l_jet,
            eta_e=1.0,
        ),
        "sed_steady_eta1e4": solve_steady_jet_profile(
            z_sed,
            z0_rg=6.0,
            z_acc_rg=100.0,
            r0_rg=10.0,
            gamma_acc=3.0,
            sigma_acc=0.1,
            h0=h0_200_eta1e4,
            h_acc=float(specific_enthalpy(1.0e4, 5.0, 4.0)),
            m_bh_msun=m_bh,
            l_jet_erg_s=l_jet,
            eta_e=1.0e4,
        ),
        "sed_ml_eta1": solve_mass_loaded_jet_profile(
            z_sed,
            z0_rg=6.0,
            z_diss_rg=100.0,
            z_load_end_rg=1.0e4,
            r0_rg=10.0,
            gamma_acc=3.0,
            sigma0=40.0,
            h0=h0_200_eta1,
            eta_e0=1.0,
            f_rho=10.0,
            constrain_h=False,
            m_bh_msun=m_bh,
            l_jet_erg_s=l_jet,
        ),
        "sed_ml_eta1_guarded": solve_mass_loaded_jet_profile(
            z_sed,
            z0_rg=6.0,
            z_diss_rg=100.0,
            z_load_end_rg=1.0e4,
            r0_rg=10.0,
            gamma_acc=3.0,
            sigma0=40.0,
            h0=h0_200_eta1,
            eta_e0=1.0,
            f_rho=10.0,
            constrain_h=True,
            m_bh_msun=m_bh,
            l_jet_erg_s=l_jet,
        ),
        "sed_ml_eta1e4": solve_mass_loaded_jet_profile(
            z_sed,
            z0_rg=6.0,
            z_diss_rg=100.0,
            z_load_end_rg=1.0e4,
            r0_rg=10.0,
            gamma_acc=3.0,
            sigma0=40.0,
            h0=h0_200_eta1e4,
            eta_e0=1.0e4,
            f_rho=10.0,
            constrain_h=False,
            m_bh_msun=m_bh,
            l_jet_erg_s=l_jet,
        ),
        "sed_ml_eta1e4_guarded": solve_mass_loaded_jet_profile(
            z_sed,
            z0_rg=6.0,
            z_diss_rg=100.0,
            z_load_end_rg=1.0e4,
            r0_rg=10.0,
            gamma_acc=3.0,
            sigma0=40.0,
            h0=h0_200_eta1e4,
            eta_e0=1.0e4,
            f_rho=10.0,
            constrain_h=True,
            m_bh_msun=m_bh,
            l_jet_erg_s=l_jet,
        ),
    }

    # One-sided lab-frame base power under single-gamma0 twin-jet base_lepton_density convention
    l_base_one_sided_lab = 0.5 * GAMMA_SOUND_REL * l_jet
    arrays["l_base_one_sided_lab"] = np.array(l_base_one_sided_lab, dtype=np.float64)

    for sid, pr in sed_profiles.items():
        assert pr.r_cm is not None
        assert pr.b_g is not None
        assert pr.n_e_cm3 is not None
        assert pr.n_p_cm3 is not None
        assert pr.rho_g_cm3 is not None
        sed = _clean_room_multizone_sed(
            z_sed,
            dz_sed,
            pr.r_cm,
            pr.gamma,
            pr.beta,
            pr.b_g,
            pr.n_e_cm3,
            pr.n_p_cm3,
            pr.rho_g_cm3,
            pr.h,
            z_diss_rg=100.0,
            rg_cm=rg_cm,
            te_kev=200.0,
            p_index=2.2,
            f_pl=0.1,
            f_sc=0.1,
            inclination_rad=incl_rad,
            dist_kpc=dist_kpc,
            nu_syn_hz=nu_syn_hz,
            e_gamma_gev=e_gamma_gev,
            n_gamma_e=cfg["n_gamma_e"],
        )
        for key, val in sed.items():
            arrays[f"{sid}_{key}"] = val
        if hasattr(pr, "energy_flux_ratio"):
            arrays[f"{sid}_energy_flux_ratio"] = pr.energy_flux_ratio

    npz_path = out_dir / "results.npz"
    np.savez_compressed(npz_path, **arrays)

    idx_1tev = int(np.argmin(np.abs(e_gamma_gev - 1.0e3)))
    idx_10tev = int(np.argmin(np.abs(e_gamma_gev - 1.0e4)))
    elapsed_s = time.perf_counter() - t0
    summary = {
        "paper": "Kantzas et al. (2023), MNRAS 520(4), 6017-6039",
        "arxiv": "2301.06382v1",
        "scale": scale,
        "elapsed_s": round(elapsed_s, 3),
        "b4_mu_cold": float(prof_b4.mu[0]),
        "b10_x2_sigma_jump_rel": float((sig_post_raw[0] - sig_b10[-1]) / sig_b10[-1]),
        "b10_x2_h_jump_rel": float((h_post_raw[0] - h_b10[-1]) / h_b10[-1]),
        "appc_gacc3_raw_mu_ratio": float(
            np.max(arrays["appc_gacc3_raw_mu"]) / arrays["appc_gacc3_raw_mu"][0]
        ),
        "appc_gacc3_grd_mu_ratio": float(
            np.max(arrays["appc_gacc3_grd_mu"]) / arrays["appc_gacc3_grd_mu"][0]
        ),
        "ml_eta1_energy_flux_end": float(ml_eta1.energy_flux_ratio[-1]),
        "ml_eta1e4_energy_flux_end": float(ml_eta1e4.energy_flux_ratio[-1]),
        "sed_ml_eta1e4_guarded_energy_flux_end": float(
            arrays["sed_ml_eta1e4_guarded_energy_flux_ratio"][-1]
        ),
        "sed_pp_1tev_ml_eta1e4": float(arrays["sed_ml_eta1e4_nu_fnu_pp"][idx_1tev]),
        "sed_pp_1tev_ml_eta1e4_guarded": float(arrays["sed_ml_eta1e4_guarded_nu_fnu_pp"][idx_1tev]),
        "sed_pp_1tev_ml_eta1": float(arrays["sed_ml_eta1_nu_fnu_pp"][idx_1tev]),
        "sed_pp_1tev_ml_eta1_guarded": float(arrays["sed_ml_eta1_guarded_nu_fnu_pp"][idx_1tev]),
        "sed_pp_10tev_ml_eta1e4": float(arrays["sed_ml_eta1e4_nu_fnu_pp"][idx_10tev]),
        "sed_pp_10tev_ml_eta1": float(arrays["sed_ml_eta1_nu_fnu_pp"][idx_10tev]),
        "sed_pp_10tev_ml_eta1e4_guarded": float(
            arrays["sed_ml_eta1e4_guarded_nu_fnu_pp"][idx_10tev]
        ),
        "sed_pp_10tev_ml_eta1_guarded": float(arrays["sed_ml_eta1_guarded_nu_fnu_pp"][idx_10tev]),
        "sed_pp_1tev_steady_eta1": float(arrays["sed_steady_eta1_nu_fnu_pp"][idx_1tev]),
        "sed_pp_1tev_steady_eta1e4": float(arrays["sed_steady_eta1e4_nu_fnu_pp"][idx_1tev]),
        "sed_l_syn_over_l_base": {
            sid: float(arrays[f"{sid}_l_syn_lab_total"]) / l_base_one_sided_lab
            for sid in sed_profiles
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Cold reproduction of Kantzas et al. (2023).")
    parser.add_argument("--scale", choices=sorted(SCALES), default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out, scale=args.scale)
    summary = run(scale=args.scale, output_dir=out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
