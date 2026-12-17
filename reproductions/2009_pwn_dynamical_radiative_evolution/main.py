"""Cold-run coupled dynamical-radiative PWN-in-SNR reproduction (Gelfand, Slane & Zhang 2009).

Reproduces the four-phase evolution of a pulsar wind nebula inside a non-radiative
supernova remnant (ApJ 703, 2051; arXiv:0904.4053) strictly from first principles
without reading `outputs/` or `reference/`.

Computes:
- Thermodynamically consistent `isotropic` magnetic-pressure baseline (`P_B = B^2 / 24 pi`)
  with exact global energy/momentum conservation ledgers;
- Paper Eq. (12) `paper` fidelity branch (`P_B = B^2 / 8 pi`) quantifying the exact
  factor-of-three magnetic-work discrepancy;
- Full multi-band synchrotron (isotropic & monochromatic comparison) + CMB Klein-Nishina
  IC SEDs, 7-band light curves, spectral indices, Crab-age (950 yr) diagnostics,
  Chevalier (2005) minimum-energy bias, and magnetized Rayleigh-Taylor diagnostics;
- Uncooled early Chevalier (1992) expansion test and built-in grid-convergence check.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import astropy.constants as const
import numpy as np
from numpy.typing import NDArray

from astrolab import leptonic_bubble as lb
from astrolab import snr_interior as snri
from astrolab import thin_shell_bubble as tsb
from astrolab._io import add_output_argument, output_directory

FloatArray = NDArray[np.float64]

# Physical conversion constants (Gaussian CGS).
M_SUN_G: float = float(const.M_sun.cgs.value)
PC_TO_CM: float = float(const.pc.cgs.value)
YR_TO_S: float = snri.YR_TO_S
H_ERG_S: float = lb.H_PLANCK_ERG_S
C_CGS: float = lb.C_CGS
KEV_TO_ERG: float = lb.KEV_TO_ERG
EV_TO_ERG: float = lb.EV_TO_ERG
GEV_TO_ERG: float = 1.0e6 * KEV_TO_ERG
TEV_TO_ERG: float = 1.0e9 * KEV_TO_ERG

# Table 2 baseline trial model parameters (Gelfand, Slane & Zhang 2009).
E_SN_ERG: float = 1.0e51
M_EJ_G: float = 8.0 * M_SUN_G
N_ISM_CM3: float = 0.1
RHO_ISM_G_CM3: float = N_ISM_CM3 * snri.M_P_G
BRAKING_INDEX: float = 3.0
TAU_SD_S: float = 500.0 * YR_TO_S
EDOT0_ERG_S: float = 1.0e40
V_PSR_CM_S: float = 120.0e5  # 120 km s^-1
ETA_E: float = 0.999
ETA_B: float = 0.001
E_E_MIN_ERG: float = 511.0 * KEV_TO_ERG
E_E_MAX_ERG: float = 500.0 * TEV_TO_ERG
GAMMA_E: float = 1.6
T_CMB_K: float = 2.7255

# Pre-registered computation scales.
SCALES: dict[str, dict[str, int]] = {
    "test": {"n_steps": 1200, "n_e": 160, "n_sed": 32, "n_nu": 180},
    "default": {"n_steps": 2000, "n_e": 180, "n_sed": 64, "n_nu": 200},
    "paper": {"n_steps": 5000, "n_e": 280, "n_sed": 96, "n_nu": 260},
}


def _build_time_grid(t_start_yr: float, t_end_yr: float, n_steps: int) -> FloatArray:
    """Build hybrid log + reverberation-resolved time grid from `t_start_yr` to `t_end_yr`."""
    # ~35% log-spaced points over [0.5, 4000] yr and ~65% dense points over [4000, t_end] yr
    # so rapid early synchrotron cooling AND sharp reverse-shock bounces are well resolved.
    n_early = max(120, int(round(0.35 * n_steps)))
    n_late = max(200, n_steps - n_early + 1)
    t_early = np.geomspace(t_start_yr, 4000.0, n_early, endpoint=False)
    t_late = np.linspace(4000.0, t_end_yr, n_late)
    t_yr = np.concatenate([t_early, t_late])
    # Ensure exact 950 yr Crab benchmark epoch is included cleanly
    if not np.any(np.isclose(t_yr, 950.0, rtol=1e-4)):
        t_yr = np.sort(np.append(t_yr, 950.0))
    return t_yr * YR_TO_S


def simulate_pwn_evolution(
    n_steps: int,
    n_e: int,
    *,
    closure: str = "isotropic",
    mass_flux_mode: str = "relative",
    post_col_mass_flux_mode: str | None = None,
    sed_indices: list[int] | None = None,
    t_start_yr: float = 0.5,
    cfl_dyn: float = 0.015,
) -> dict[str, object]:
    """Run full coupled dynamical-radiative PWN-in-SNR evolution from `t_start_yr` to `t_rad`."""
    t_rad_s = snri.blondin_radiative_time(E_SN_ERG, RHO_ISM_G_CM3)
    t_rad_yr = t_rad_s / YR_TO_S
    t_s = _build_time_grid(t_start_yr, t_rad_yr, n_steps)
    n_t = t_s.size

    # Log-spaced diagnostic/SED electron energy grid [1 eV, 2000 TeV] + exact KN table
    e_edges, e_centers = lb.build_log_energy_bins(1.0 * EV_TO_ERG, 2000.0 * TEV_TO_ERG, n_e)
    # Dedicated cohort-coalescing grid scaling 1-to-1 with n_e over [0.05 E_min, 1.1 E_max]
    # gives ~1.5x finer bin resolution across the synchrotron-emitting range with zero cap.
    cohort_edges, _ = lb.build_log_energy_bins(0.05 * E_E_MIN_ERG, 1.1 * E_E_MAX_ERG, n_e)
    p_ic_grid, f_kn_grid = lb.kn_ic_suppression_factor(e_centers, t_rad_k=T_CMB_K)
    ln_e_ic_grid = np.log(e_centers)
    b_ic_grid = p_ic_grid / (e_centers * e_centers)

    # Initial conditions at t_0 (Appendix B exact analytic energy + Chevalier early radius)
    t0 = float(t_s[0])
    r0_arr, v0_arr = tsb.chevalier_early_pwn_radius(t0, E_SN_ERG, M_EJ_G, EDOT0_ERG_S)
    r_cur = float(r0_arr)
    v_cur = float(v0_arr)
    m_cur = float(snri.ejecta_core_envelope_enclosed_mass(r_cur, t0, E_SN_ERG, M_EJ_G))
    e_init = tsb.initial_adiabatic_bubble_energy(t0, EDOT0_ERG_S, TAU_SD_S, BRAKING_INDEX)
    e_b_cur = ETA_B * e_init
    pkt_e, pkt_n, n_init_e = lb.power_law_injection_packets(
        E_E_MIN_ERG, E_E_MAX_ERG, GAMMA_E, n_e, total_energy_erg=ETA_E * e_init
    )
    e_e_cur = float(np.sum(pkt_n * pkt_e))

    # Allocate output time series
    r_snr_arr = np.empty(n_t, dtype=np.float64)
    r_rs_arr = np.empty(n_t, dtype=np.float64)
    r_pwn_arr = np.empty(n_t, dtype=np.float64)
    r_psr_arr = np.empty(n_t, dtype=np.float64)
    r_ts_arr = np.zeros(n_t, dtype=np.float64)
    v_pwn_arr = np.empty(n_t, dtype=np.float64)
    v_ext_arr = np.empty(n_t, dtype=np.float64)
    m_sw_arr = np.empty(n_t, dtype=np.float64)
    p_pwn_arr = np.empty(n_t, dtype=np.float64)
    p_snr_arr = np.empty(n_t, dtype=np.float64)
    e_e_arr = np.empty(n_t, dtype=np.float64)
    e_b_arr = np.empty(n_t, dtype=np.float64)
    b_g_arr = np.empty(n_t, dtype=np.float64)
    sigma_arr = np.empty(n_t, dtype=np.float64)
    l_psr_arr = np.empty(n_t, dtype=np.float64)
    l_syn_arr = np.zeros(n_t, dtype=np.float64)
    l_ic_arr = np.zeros(n_t, dtype=np.float64)
    l_ad_arr = np.zeros(n_t, dtype=np.float64)
    psr_in_arr = np.ones(n_t, dtype=np.float64)
    a_pwn_arr = np.zeros(n_t, dtype=np.float64)

    # Initial snapshot
    st0 = snri.snr_ambient_state(r_cur, t0, E_SN_ERG, M_EJ_G, RHO_ISM_G_CM3, shocked_override=False)
    vol0 = (4.0 * math.pi / 3.0) * (r_cur**3)
    p_b0 = float(tsb.bubble_magnetic_pressure(e_b_cur, r_cur, closure=closure))
    p_tot0 = e_e_cur / (3.0 * vol0) + p_b0
    b0 = float(tsb.bubble_magnetic_field(e_b_cur, r_cur))
    edot0_loc = float(tsb.pulsar_spindown_luminosity(t0, EDOT0_ERG_S, TAU_SD_S, BRAKING_INDEX))

    r_snr_arr[0] = float(st0["r_snr_cm"])
    r_rs_arr[0] = float(st0["r_rs_cm"])
    r_pwn_arr[0] = r_cur
    r_psr_arr[0] = V_PSR_CM_S * t0
    r_ts_arr[0] = float(tsb.termination_shock_radius(edot0_loc, p_tot0))
    v_pwn_arr[0] = v_cur
    v_ext_arr[0] = float(st0["v_cm_s"])
    m_sw_arr[0] = m_cur
    p_pwn_arr[0] = p_tot0
    p_snr_arr[0] = float(st0["p_dyn_cm2"])
    e_e_arr[0] = e_e_cur
    e_b_arr[0] = e_b_cur
    b_g_arr[0] = b0
    sigma_arr[0] = e_b_cur / max(e_e_cur, 1e-300)
    l_psr_arr[0] = edot0_loc
    l_syn_arr[0] = float(np.sum(pkt_n * lb.SYN_COEFF_PER_G2 * (b0**2) * (pkt_e**2)))
    l_ic_arr[0] = float(
        np.sum(pkt_n * (pkt_e**2) * np.interp(np.log(pkt_e), ln_e_ic_grid, b_ic_grid))
    )
    l_ad_arr[0] = (e_e_cur + e_b_cur) * (v_cur / r_cur)

    # Conservation accumulators
    e_inj_cum = 0.0
    e_rad_syn_cum = 0.0
    e_rad_ic_cum = 0.0
    w_ad_e_cum = 0.0
    w_ad_b_cum = 0.0
    w_pdv_tot_cum = 0.0
    e_below_cum = 0.0
    n_below_cum = 0.0
    mom_impulse_cum = 0.0
    mom_init = m_cur * v_cur

    collided = False
    t_col_yr = float("nan")
    t_strip1_yr = float("nan")
    t_reenter_yr = float("nan")
    t_strip2_yr = float("nan")
    prev_psr_in = True

    # Track exact substep-resolved first-compression extrema in [10, 35] kyr so sharp
    # bounce peaks are never aliased by macro-step output sampling.
    r_min1_cm = float("inf")
    t_comp1_sub_yr = float("nan")
    b_max1_g = 0.0
    p_max1_sub = 0.0

    sed_set = set(sed_indices or [])
    saved_spectra: dict[int, FloatArray] = {}
    if 0 in sed_set:
        n_b0, n_o0, e_o0 = lb.project_packets_to_bins(pkt_e, pkt_n, e_edges)
        saved_spectra[0] = n_b0
        n_below_cum += n_o0
        e_below_cum += abs(e_o0)

    l_ic_prev = float(l_ic_arr[0])

    for i in range(1, n_t):
        t_prev = float(t_s[i - 1])
        t_now = float(t_s[i])
        dt_macro = t_now - t_prev

        # Adaptive dynamical sub-stepping inside [t_prev, t_now] so violent reverse-shock
        # compression bounces (R / |v| ~ 10-40 yr) are always resolved smoothly with R > 0.
        t_sub = t_prev
        e_rad_syn_macro = 0.0
        e_rad_ic_macro = 0.0
        w_ad_macro = 0.0
        v_start_macro = v_cur
        edot_now = 0.0
        psr_in = prev_psr_in
        buf_e = np.empty(0, dtype=np.float64)
        buf_n = np.empty(0, dtype=np.float64)
        has_buf = False
        last_e = np.empty(0, dtype=np.float64)
        last_n = np.empty(0, dtype=np.float64)
        has_last = False

        while t_sub < t_now - 1.0e-9 * dt_macro:
            rem = t_now - t_sub
            # Estimate current total acceleration (pressure + mass-loading) & radiative cooling
            vol_est = (4.0 * math.pi / 3.0) * (r_cur**3)
            p_b_est = float(tsb.bubble_magnetic_pressure(e_b_cur, r_cur, closure=closure))
            p_in_est = e_e_cur / (3.0 * vol_est) + p_b_est
            st_est = snri.snr_ambient_state(
                r_cur,
                t_sub,
                E_SN_ERG,
                M_EJ_G,
                RHO_ISM_G_CM3,
                shocked_override=True if collided else None,
            )
            cur_flux_mode = (
                post_col_mass_flux_mode
                if (collided and post_col_mass_flux_mode is not None)
                else mass_flux_mode
            )
            a_cur = tsb.thin_shell_acceleration(
                r_cur,
                v_cur,
                m_cur,
                p_in_est,
                float(st_est["rho_g_cm3"]),
                float(st_est["v_cm_s"]),
                float(st_est["p_dyn_cm2"]),
                mass_flux_mode=cur_flux_mode,
            )

            b_cur_est = float(tsb.bubble_magnetic_field(e_b_cur, r_cur))
            l_rad_est = (
                float(np.sum(pkt_n * lb.SYN_COEFF_PER_G2 * (b_cur_est**2) * (pkt_e**2))) + l_ic_prev
            )
            if has_buf:
                l_rad_est += float(
                    np.sum(buf_n * lb.SYN_COEFF_PER_G2 * (b_cur_est**2) * (buf_e**2))
                )
            if has_last:
                l_rad_est += float(
                    np.sum(last_n * lb.SYN_COEFF_PER_G2 * (b_cur_est**2) * (last_e**2))
                )

            edot_est = (
                float(tsb.pulsar_spindown_luminosity(t_sub, EDOT0_ERG_S, TAU_SD_S, BRAKING_INDEX))
                if ((not collided) or (V_PSR_CM_S * t_sub <= r_cur))
                else 0.0
            )
            # Net radiative drain limits step size during compression; continuous injection
            # integrates fast early cooling analytically when injection balances losses.
            net_drain = max(l_rad_est - edot_est, 0.0) if not collided else l_rad_est

            dt_vel = cfl_dyn * r_cur / max(abs(v_cur), 1.0e-30)
            dt_acc = math.sqrt(2.0 * cfl_dyn * r_cur / max(abs(a_cur), 1.0e-30))
            dt_rad = (3.0 * cfl_dyn) * max(e_e_cur, 1.0e-30) / max(net_drain, 1.0e-30)
            dt_lim = min(rem, dt_vel, dt_acc, dt_rad)
            # Event localization near reverse-shock collision (R_pwn -> R_rs discontinuity)
            if not collided:
                r_rs_est = float(st_est["r_rs_cm"])
                if r_cur >= 0.94 * r_rs_est:
                    dt_shock = max(
                        0.25 * abs(r_rs_est - r_cur) / max(abs(v_cur), 1.0e-30), 1.0 * YR_TO_S
                    )
                    dt_lim = min(dt_lim, dt_shock)
            # Equal-width substep partitioning avoids tiny final remainder stubs before snapshots
            dt_lim = max(dt_lim, min(rem, 1.0e-5 * dt_macro))
            n_rem = max(1, int(math.ceil(rem / dt_lim - 1.0e-9)))
            dt = rem / float(n_rem)
            t_next = t_now if n_rem == 1 else (t_sub + dt)
            dt = t_next - t_sub
            t_mid = 0.5 * (t_sub + t_next)
            r_psr_mid = V_PSR_CM_S * t_mid

            # 2nd-order predictor to midpoint (r_mid, v_mid) including mass-loading deceleration
            r_mid = max(r_cur + 0.5 * v_cur * dt, 0.5 * r_cur)
            v_mid = v_cur + 0.5 * a_cur * dt

            # Ambient SNR state at midpoint; reverse-shock collision latches once R_pwn >= R_rs
            st = snri.snr_ambient_state(
                r_mid,
                t_mid,
                E_SN_ERG,
                M_EJ_G,
                RHO_ISM_G_CM3,
                shocked_override=True if collided else None,
            )
            if not collided and bool(st["shocked"]):
                collided = True
                t_col_yr = t_mid / YR_TO_S

            rho_ext = float(st["rho_g_cm3"])
            v_ext = float(st["v_cm_s"])
            p_ext = float(st["p_dyn_cm2"])

            # Pulsar stripping & re-entry after reverse-shock collision
            psr_in = (not collided) or (r_psr_mid <= r_mid)
            if collided:
                if prev_psr_in and not psr_in:
                    if math.isnan(t_strip1_yr):
                        t_strip1_yr = t_mid / YR_TO_S
                    elif not math.isnan(t_reenter_yr) and math.isnan(t_strip2_yr):
                        t_strip2_yr = t_mid / YR_TO_S
                elif (not prev_psr_in) and psr_in and math.isnan(t_reenter_yr):
                    t_reenter_yr = t_mid / YR_TO_S
            prev_psr_in = psr_in

            # Pulsar energy injection over [t_sub, t_next]
            if psr_in:
                de_inj = tsb.pulsar_spindown_energy_integral(
                    t_sub, t_next, EDOT0_ERG_S, TAU_SD_S, BRAKING_INDEX
                )
                edot_now = float(
                    tsb.pulsar_spindown_luminosity(t_next, EDOT0_ERG_S, TAU_SD_S, BRAKING_INDEX)
                )
            else:
                de_inj = 0.0
                edot_now = 0.0
            e_inj_cum += de_inj

            # Predicted midpoint PWN pressure (adiabatic + half injection - half radiative cooling)
            vol_old = (4.0 * math.pi / 3.0) * (r_cur**3)
            vol_mid = (4.0 * math.pi / 3.0) * (r_mid**3)
            l_half_pred = r_cur / r_mid
            e_e_mid_pred = max(
                e_e_cur * l_half_pred + 0.5 * ETA_E * de_inj - 0.5 * l_rad_est * dt,
                0.1 * e_e_cur * l_half_pred,
            )
            e_b_mid_pred, _ = tsb.advance_flux_conserving_magnetic_energy(
                e_b_cur, 0.5 * ETA_B * de_inj, r_cur, r_mid
            )
            p_in_mid = e_e_mid_pred / (3.0 * vol_mid) + float(
                tsb.bubble_magnetic_pressure(e_b_mid_pred, r_mid, closure=closure)
            )
            p_in = p_in_est

            active_flux_mode = (
                post_col_mass_flux_mode
                if (collided and post_col_mass_flux_mode is not None)
                else mass_flux_mode
            )
            r_new, v_new, m_new, dm_sw, f_dp = tsb.thin_shell_midpoint_step(
                r_cur,
                v_cur,
                m_cur,
                r_mid,
                v_mid,
                p_in_mid,
                rho_ext,
                v_ext,
                p_ext,
                dt,
                mass_flux_mode=active_flux_mode,
            )
            mom_impulse_cum += f_dp * dt + dm_sw * v_ext
            vol_new = (4.0 * math.pi / 3.0) * (r_new**3)

            # Second-order flux-conserving magnetic energy update for d(R E_B)/dt = Q_B R
            b_old = float(tsb.bubble_magnetic_field(e_b_cur, r_cur))
            e_b_new, w_ad_b_step = tsb.advance_flux_conserving_magnetic_energy(
                e_b_cur, ETA_B * de_inj, r_cur, r_new
            )
            b_new = float(tsb.bubble_magnetic_field(e_b_new, r_new))
            b_mid = 0.5 * (b_old + b_new)
            w_ad_b_cum += w_ad_b_step

            # Zero-diffusion Lagrangian characteristic evolution of existing packets
            e_step = lb.evolve_lagrangian_packets(
                pkt_e,
                pkt_n,
                r_cur,
                r_new,
                b_mid,
                dt,
                ln_e_ic_grid=ln_e_ic_grid,
                b_ic_grid=b_ic_grid,
            )
            pkt_e = e_step["pkt_e_erg"]
            e_e_new = float(e_step["e_tot_erg"])
            e_rad_syn_step = float(e_step["e_rad_syn_erg"])
            e_rad_ic_step = float(e_step["e_rad_ic_erg"])
            w_ad_e_step = float(e_step["e_ad_work_erg"])

            if has_buf:
                b_step = lb.evolve_lagrangian_packets(
                    buf_e,
                    buf_n,
                    r_cur,
                    r_new,
                    b_mid,
                    dt,
                    ln_e_ic_grid=ln_e_ic_grid,
                    b_ic_grid=b_ic_grid,
                )
                buf_e = b_step["pkt_e_erg"]
                e_e_new += float(b_step["e_tot_erg"])
                e_rad_syn_step += float(b_step["e_rad_syn_erg"])
                e_rad_ic_step += float(b_step["e_rad_ic_erg"])
                w_ad_e_step += float(b_step["e_ad_work_erg"])

            if has_last:
                l_step_ev = lb.evolve_lagrangian_packets(
                    last_e,
                    last_n,
                    r_cur,
                    r_new,
                    b_mid,
                    dt,
                    ln_e_ic_grid=ln_e_ic_grid,
                    b_ic_grid=b_ic_grid,
                )
                last_e_cooled = l_step_ev["pkt_e_erg"]
                e_e_new += float(l_step_ev["e_tot_erg"])
                e_rad_syn_step += float(l_step_ev["e_rad_syn_erg"])
                e_rad_ic_step += float(l_step_ev["e_rad_ic_erg"])
                w_ad_e_step += float(l_step_ev["e_ad_work_erg"])
                # Merge the now-cooled previous substep cohort into the cooled buffer via toolkit
                if not has_buf:
                    buf_e = last_e_cooled.copy()
                    buf_n = last_n.copy()
                    has_buf = True
                else:
                    buf_e, buf_n, n_lo_m, e_lo_m, n_hi_m, e_hi_m = lb.coalesce_lagrangian_packets(
                        np.concatenate([buf_e, last_e_cooled]),
                        np.concatenate([buf_n, last_n]),
                        cohort_edges,
                    )
                    n_below_cum += n_lo_m + n_hi_m
                    e_below_cum += abs(e_lo_m) + abs(e_hi_m)
                has_last = False

            # Exact support-aligned continuous-injection cooled cohort over [t_sub, t_next],
            # kept unmerged in (last_e, last_n) so fresh fast-cooling particles up to 500 TeV
            # are never smeared by averaging with cooled earlier substeps.
            if de_inj > 0.0:
                inj_step = lb.continuous_injection_cooled_bins(
                    cohort_edges,
                    ETA_E * de_inj,
                    E_E_MIN_ERG,
                    E_E_MAX_ERG,
                    GAMMA_E,
                    r_cur,
                    r_new,
                    b_mid,
                    dt,
                    ln_e_ic_grid=ln_e_ic_grid,
                    b_ic_grid=b_ic_grid,
                )
                nz_inj = inj_step["pkt_n"] > 0.0
                last_e = inj_step["pkt_e_erg"][nz_inj]
                last_n = inj_step["pkt_n"][nz_inj]
                has_last = last_e.size > 0
                e_e_new += float(inj_step["e_tot_erg"])
                e_rad_syn_step += float(inj_step["e_rad_syn_erg"])
                e_rad_ic_step += float(inj_step["e_rad_ic_erg"])
                w_ad_e_step += float(inj_step["e_ad_work_erg"])
                n_below_cum += float(inj_step["n_below_grid"]) + float(inj_step["n_above_grid"])
                e_below_cum += abs(float(inj_step["e_below_grid_erg"])) + abs(
                    float(inj_step["e_above_grid_erg"])
                )

            e_rad_syn_cum += e_rad_syn_step
            e_rad_ic_cum += e_rad_ic_step
            w_ad_e_cum += w_ad_e_step

            e_rad_syn_macro += e_rad_syn_step
            e_rad_ic_macro += e_rad_ic_step
            w_ad_macro += w_ad_e_step + w_ad_b_step
            l_ic_prev = e_rad_ic_step / dt

            # Track actual mechanical P_pwn dV work done on the shell (midpoint pressure)
            p_b_new = float(tsb.bubble_magnetic_pressure(e_b_new, r_new, closure=closure))
            p_new = e_e_new / (3.0 * vol_new) + p_b_new
            w_pdv_tot_cum += 0.5 * (p_in + p_new) * (vol_new - vol_old)

            t_next_yr = t_next / YR_TO_S
            if 10000.0 <= t_next_yr <= 35000.0:
                if r_new < r_min1_cm:
                    r_min1_cm = r_new
                    t_comp1_sub_yr = t_next_yr
                if b_new > b_max1_g:
                    b_max1_g = b_new
                if p_new > p_max1_sub:
                    p_max1_sub = p_new

            r_cur, v_cur, m_cur = r_new, v_new, m_new
            e_e_cur, e_b_cur = e_e_new, e_b_new
            t_sub = t_next

        # Snapshot projection BEFORE coalescing buf+last so the fresh fast-cooling tail up to
        # E_max = 500 TeV is captured with zero averaging bias, then append 1 cohort per step.
        if i in sed_set:
            parts_e = [pkt_e]
            parts_n = [pkt_n]
            if has_buf:
                parts_e.append(buf_e)
                parts_n.append(buf_n)
            if has_last:
                parts_e.append(last_e)
                parts_n.append(last_n)
            n_bk, n_ok, e_ok = lb.project_packets_to_bins(
                np.concatenate(parts_e), np.concatenate(parts_n), e_edges
            )
            saved_spectra[i] = n_bk
            n_below_cum += n_ok
            e_below_cum += abs(e_ok)

        if has_buf and has_last:
            merged_e, merged_n, n_lo_c, e_lo_c, n_hi_c, e_hi_c = lb.coalesce_lagrangian_packets(
                np.concatenate([buf_e, last_e]),
                np.concatenate([buf_n, last_n]),
                cohort_edges,
            )
            n_below_cum += n_lo_c + n_hi_c
            e_below_cum += abs(e_lo_c) + abs(e_hi_c)
            pkt_e = np.concatenate([pkt_e, merged_e])
            pkt_n = np.concatenate([pkt_n, merged_n])
        elif has_buf:
            pkt_e = np.concatenate([pkt_e, buf_e])
            pkt_n = np.concatenate([pkt_n, buf_n])
        elif has_last:
            pkt_e = np.concatenate([pkt_e, last_e])
            pkt_n = np.concatenate([pkt_n, last_n])

        # Record state at t_now
        vol_now = (4.0 * math.pi / 3.0) * (r_cur**3)
        p_b_now = float(tsb.bubble_magnetic_pressure(e_b_cur, r_cur, closure=closure))
        p_now = e_e_cur / (3.0 * vol_now) + p_b_now
        b_now = float(tsb.bubble_magnetic_field(e_b_cur, r_cur))
        r_psr_now = V_PSR_CM_S * t_now
        st_now = snri.snr_ambient_state(
            r_cur, t_now, E_SN_ERG, M_EJ_G, RHO_ISM_G_CM3, shocked_override=collided
        )
        r_snr_arr[i] = float(st_now["r_snr_cm"])
        r_rs_arr[i] = float(st_now["r_rs_cm"])
        r_pwn_arr[i] = r_cur
        r_psr_arr[i] = r_psr_now
        r_ts_arr[i] = float(tsb.termination_shock_radius(edot_now, p_now)) if psr_in else 0.0
        v_pwn_arr[i] = v_cur
        v_ext_arr[i] = float(st_now["v_cm_s"])
        m_sw_arr[i] = m_cur
        p_pwn_arr[i] = p_now
        p_snr_arr[i] = float(st_now["p_dyn_cm2"])
        e_e_arr[i] = e_e_cur
        e_b_arr[i] = e_b_cur
        b_g_arr[i] = b_now
        sigma_arr[i] = e_b_cur / max(e_e_cur, 1e-300)
        l_psr_arr[i] = edot_now
        l_syn_arr[i] = e_rad_syn_macro / dt_macro
        l_ic_arr[i] = e_rad_ic_macro / dt_macro
        l_ad_arr[i] = w_ad_macro / dt_macro
        psr_in_arr[i] = 1.0 if psr_in else 0.0
        a_pwn_arr[i] = (v_cur - v_start_macro) / dt_macro

    # Phase milestones: substep-resolved first compression minimum & re-expansion maximum
    t_yr = t_s / YR_TO_S
    post_col = t_yr > (t_col_yr if math.isfinite(t_col_yr) else 4500.0)
    idx_post = np.where(post_col)[0]
    t_comp1_yr = float(t_comp1_sub_yr)
    r_min1_pc = float(r_min1_cm / PC_TO_CM)
    b_max1_ug = float(b_max1_g * 1.0e6)
    p_max1 = float(p_max1_sub)

    # Re-expansion peak occurs after t_comp1_yr
    win_re = (t_yr > t_comp1_yr + 2000.0) & (t_yr <= 80000.0)
    idx_re = int(np.where(win_re)[0][int(np.argmax(r_pwn_arr[win_re]))])
    t_reexp_yr = float(t_yr[idx_re])
    r_reexp_pc = float(r_pwn_arr[idx_re] / PC_TO_CM)

    # Energy & momentum conservation ledgers (Lagrangian pool loses zero particles/energy)
    e_final = float(e_e_arr[-1] + e_b_arr[-1])
    e_start = float(e_e_arr[0] + e_b_arr[0])
    # Internal energy accounting: dE = E_inj - (W_ad_e + W_ad_b) - E_rad_syn - E_rad_ic
    e_int_resid = abs(
        (e_final - e_start) - (e_inj_cum - w_ad_e_cum - w_ad_b_cum - e_rad_syn_cum - e_rad_ic_cum)
    ) / max(e_inj_cum, 1e-30)
    # Thermodynamic mechanical work accounting: dE = E_inj - W_PdV - E_rad_syn - E_rad_ic
    e_mech_resid = abs(
        (e_final - e_start) - (e_inj_cum - w_pdv_tot_cum - e_rad_syn_cum - e_rad_ic_cum)
    ) / max(e_inj_cum, 1e-30)
    # Momentum integral conservation
    mom_final = float(m_sw_arr[-1] * v_pwn_arr[-1])
    mom_scale = float(np.max(m_sw_arr * np.abs(v_pwn_arr)))
    mom_resid = abs((mom_final - mom_init) - mom_impulse_cum) / max(mom_scale, 1e-30)

    # Rayleigh-Taylor diagnostics along the trajectory
    rho_sw = tsb.rt_shell_density(m_sw_arr, r_pwn_arr, shell_thickness_frac=1.0 / 24.0)
    vol_arr = (4.0 * math.pi / 3.0) * np.power(r_pwn_arr, 3.0)
    rho_pwn_eff = (e_e_arr + e_b_arr) / (vol_arr * (C_CGS * C_CGS))
    k_crit = tsb.rt_critical_wavenumber(a_pwn_arr, rho_sw, rho_pwn_eff, b_g_arr)
    # Minimum unstable angular scale theta_crit = (2 pi / k_crit) / R_pwn (in degrees)
    theta_crit_deg = np.where(
        k_crit > 0.0, np.degrees((2.0 * math.pi / np.maximum(k_crit, 1e-300)) / r_pwn_arr), 0.0
    )
    theta_max_deg = 2.0 * theta_crit_deg
    h_rt_cm = tsb.rt_penetration_depth(t_s, a_pwn_arr, atwood=1.0, alpha_b=0.061)

    return {
        "t_s": t_s,
        "t_yr": t_yr,
        "t_rad_yr": float(t_rad_yr),
        "e_edges_erg": e_edges,
        "e_centers_erg": e_centers,
        "p_ic_grid": p_ic_grid,
        "f_kn_grid": f_kn_grid,
        "r_snr_pc": r_snr_arr / PC_TO_CM,
        "r_rs_pc": r_rs_arr / PC_TO_CM,
        "r_pwn_pc": r_pwn_arr / PC_TO_CM,
        "r_psr_pc": r_psr_arr / PC_TO_CM,
        "r_ts_pc": r_ts_arr / PC_TO_CM,
        "v_pwn_km_s": v_pwn_arr / 1.0e5,
        "v_ext_km_s": v_ext_arr / 1.0e5,
        "m_sw_msun": m_sw_arr / M_SUN_G,
        "p_pwn": p_pwn_arr,
        "p_snr": p_snr_arr,
        "e_pwn_e": e_e_arr,
        "e_pwn_b": e_b_arr,
        "b_pwn_ug": b_g_arr * 1.0e6,
        "sigma": sigma_arr,
        "l_psr": l_psr_arr,
        "l_syn": l_syn_arr,
        "l_ic": l_ic_arr,
        "l_ad": l_ad_arr,
        "psr_in": psr_in_arr,
        "a_pwn": a_pwn_arr,
        "theta_crit_deg": theta_crit_deg,
        "theta_max_deg": theta_max_deg,
        "h_rt_pc": h_rt_cm / PC_TO_CM,
        "t_col_yr": float(t_col_yr),
        "t_comp1_yr": float(t_comp1_yr),
        "r_min1_pc": float(r_min1_pc),
        "b_max1_ug": float(b_max1_ug),
        "p_max1": float(p_max1),
        "t_reexp_yr": float(t_reexp_yr),
        "r_reexp_pc": float(r_reexp_pc),
        "t_strip1_yr": float(t_strip1_yr) if math.isfinite(t_strip1_yr) else 0.0,
        "t_reenter_yr": float(t_reenter_yr) if math.isfinite(t_reenter_yr) else 0.0,
        "t_strip2_yr": float(t_strip2_yr) if math.isfinite(t_strip2_yr) else 0.0,
        "n_init_e": float(n_init_e),
        "e_int_resid": float(e_int_resid),
        "e_mech_resid": float(e_mech_resid),
        "mom_resid": float(mom_resid),
        "e_below_frac": float(abs(e_below_cum) / max(e_inj_cum, 1e-30)),
        "n_below_tot": float(n_below_cum),
        "e_inj_cum": float(e_inj_cum),
        "w_ad_e_cum": float(w_ad_e_cum),
        "w_ad_b_cum": float(w_ad_b_cum),
        "w_pdv_tot_cum": float(w_pdv_tot_cum),
        "e_rad_syn_cum": float(e_rad_syn_cum),
        "e_rad_ic_cum": float(e_rad_ic_cum),
        "mom_init": float(mom_init),
        "mom_impulse_cum": float(mom_impulse_cum),
        "saved_spectra": saved_spectra,
        "idx_post_count": int(idx_post.size),
    }


def compute_uncooled_chevalier_check() -> dict[str, float]:
    """Run pure adiabatic constant-Edot early expansion to verify R ~ t^(6/5) (V04)."""
    t0 = 1.0 * YR_TO_S
    r0_a, v0_a = tsb.chevalier_early_pwn_radius(t0, E_SN_ERG, M_EJ_G, EDOT0_ERG_S)
    r_c, v_c = float(r0_a), float(v0_a)
    m_c = float(snri.ejecta_core_envelope_enclosed_mass(r_c, t0, E_SN_ERG, M_EJ_G))
    e_c = (5.0 / 11.0) * EDOT0_ERG_S * t0
    t_g = np.geomspace(t0, 200.0 * YR_TO_S, 1000)
    r_h = np.empty_like(t_g)
    r_h[0] = r_c
    for i in range(1, t_g.size):
        dt = float(t_g[i] - t_g[i - 1])
        tm = 0.5 * float(t_g[i] + t_g[i - 1])
        rho_e = float(snri.ejecta_core_envelope_density(r_c, tm, E_SN_ERG, M_EJ_G))
        v_e = r_c / tm
        vol = (4.0 * math.pi / 3.0) * (r_c**3)
        r_n, v_n, m_n, _, _ = tsb.thin_shell_step(
            r_c, v_c, m_c, e_c / (3.0 * vol), rho_e, v_e, 0.0, dt
        )
        e_c = e_c * (r_c / r_n) + EDOT0_ERG_S * dt
        r_c, v_c, m_c = r_n, v_n, m_n
        r_h[i] = r_c
    slope = math.log(r_h[-1] / r_h[350]) / math.log(t_g[-1] / t_g[350])
    r_ch, _ = tsb.chevalier_early_pwn_radius(float(t_g[-1]), E_SN_ERG, M_EJ_G, EDOT0_ERG_S)
    return {
        "uncooled_slope": float(slope),
        "uncooled_amp_rel_err": float(abs(r_h[-1] - float(r_ch)) / float(r_ch)),
    }


def run_reproduction(scale: str, out_dir: Path) -> dict[str, float | str]:
    """Execute the full cold reproduction and write `results.npz` and `summary.json`."""
    t0 = time.perf_counter()
    cfg = SCALES[scale]
    n_steps = cfg["n_steps"]
    n_e = cfg["n_e"]
    n_sed = cfg["n_sed"]
    n_nu = cfg["n_nu"]

    # Determine SED snapshot indices spanning early (10..4500 yr) and late (4500..98000 yr) phases
    t_rad_yr = snri.blondin_radiative_time(E_SN_ERG, RHO_ISM_G_CM3) / YR_TO_S
    t_tmp = _build_time_grid(0.5, t_rad_yr, n_steps) / YR_TO_S
    target_ages_early = np.geomspace(10.0, 4400.0, n_sed // 2)
    target_ages_late = np.geomspace(4600.0, 0.99 * t_rad_yr, n_sed - n_sed // 2)
    target_ages = np.unique(
        np.concatenate([target_ages_early, target_ages_late, np.array([950.0])])
    )
    sed_idx = sorted({int(np.argmin(np.abs(t_tmp - age))) for age in target_ages})

    # 1. Primary thermodynamically & hydrodynamically consistent `isotropic` baseline
    #    (P_B = B^2 / 24 pi, moving-medium relative mass accretion everywhere).
    cfl_main = 0.008 if scale in ("test", "default") else 0.005
    iso = simulate_pwn_evolution(
        n_steps,
        n_e,
        closure="isotropic",
        mass_flux_mode="relative",
        post_col_mass_flux_mode="relative",
        sed_indices=sed_idx,
        cfl_dyn=cfl_main,
    )

    # 2. Paper Eq. (12) + post-collision Step 4 Eq. (29) `paper` fidelity branch
    #    (P_B = B^2 / 8 pi, stationary shell mass sweep after reverse-shock collision).
    pap = simulate_pwn_evolution(
        n_steps,
        n_e,
        closure="full_magnetic",
        mass_flux_mode="relative",
        post_col_mass_flux_mode="stationary",
        sed_indices=sed_idx,
        cfl_dyn=cfl_main,
    )

    # 2b. Cross-ablation branches completing the 2x2 causal matrix ({24pi, 8pi} x {rel, stat})
    cross_8pi_rel = simulate_pwn_evolution(
        n_steps,
        n_e,
        closure="full_magnetic",
        mass_flux_mode="relative",
        post_col_mass_flux_mode="relative",
        sed_indices=None,
        cfl_dyn=cfl_main,
    )
    cross_24pi_stat = simulate_pwn_evolution(
        n_steps,
        n_e,
        closure="isotropic",
        mass_flux_mode="relative",
        post_col_mass_flux_mode="stationary",
        sed_indices=None,
        cfl_dyn=cfl_main,
    )

    # 3. Built-in coarse convergence check (half steps, half energy bins, 2x Courant limit)
    coarse = simulate_pwn_evolution(
        max(250, n_steps // 2),
        max(60, n_e // 2),
        closure="isotropic",
        mass_flux_mode="relative",
        post_col_mass_flux_mode="relative",
        sed_indices=None,
        cfl_dyn=2.0 * cfl_main,
    )

    # 4. Uncooled constant-power early expansion limit check
    uncooled = compute_uncooled_chevalier_check()

    # 5. Multi-epoch broadband SEDs, 7-band luminosities, spectral indices & Chevalier bias
    nu_grid = np.geomspace(1.0e7, 5.0e28, n_nu)  # 10 MHz to ~200 TeV
    e_edges = iso["e_edges_erg"]
    e_centers = iso["e_centers_erg"]
    saved = iso["saved_spectra"]
    n_snaps = len(sed_idx)

    sed_t_yr = np.empty(n_snaps, dtype=np.float64)
    sed_n_e = np.empty((n_snaps, e_centers.size), dtype=np.float64)
    sed_syn = np.empty((n_snaps, n_nu), dtype=np.float64)
    sed_ic = np.empty((n_snaps, n_nu), dtype=np.float64)
    sed_syn_mono = np.empty((n_snaps, n_nu), dtype=np.float64)
    paper_sed_syn = np.empty((n_snaps, n_nu), dtype=np.float64)
    paper_sed_ic = np.empty((n_snaps, n_nu), dtype=np.float64)

    band_defs = {
        "radio": (1.0e7, 1.0e11),
        "mid_ir": (C_CGS / 160.0e-4, C_CGS / 3.6e-4),
        "nir_opt": (C_CGS / 2.35e-4, C_CGS / 354.3e-7),
        "soft_xray": (0.5 * KEV_TO_ERG / H_ERG_S, 10.0 * KEV_TO_ERG / H_ERG_S),
        "hard_xray": (15.0 * KEV_TO_ERG / H_ERG_S, 1.0e4 * KEV_TO_ERG / H_ERG_S),
        "gev": (1.0e4 * KEV_TO_ERG / H_ERG_S, 100.0 * GEV_TO_ERG / H_ERG_S),
        "tev": (50.0 * GEV_TO_ERG / H_ERG_S, 50.0 * TEV_TO_ERG / H_ERG_S),
    }
    band_lums = {k: np.empty(n_snaps, dtype=np.float64) for k in band_defs}
    paper_band_lums = {k: np.empty(n_snaps, dtype=np.float64) for k in band_defs}
    alpha_radio = np.zeros(n_snaps, dtype=np.float64)
    gamma_05_10 = np.zeros(n_snaps, dtype=np.float64)
    gamma_2_10 = np.zeros(n_snaps, dtype=np.float64)
    e_min_chev = np.zeros(n_snaps, dtype=np.float64)
    b_min_chev_ug = np.zeros(n_snaps, dtype=np.float64)

    nu_radio_fit = np.array([1.4e9, 4.8e9, 8.5e9])
    nu_x05_fit = np.geomspace(0.5 * KEV_TO_ERG / H_ERG_S, 10.0 * KEV_TO_ERG / H_ERG_S, 8)
    nu_x2_fit = np.geomspace(2.0 * KEV_TO_ERG / H_ERG_S, 10.0 * KEV_TO_ERG / H_ERG_S, 6)
    saved_pap = pap["saved_spectra"]

    for k, idx in enumerate(sed_idx):
        sed_t_yr[k] = float(iso["t_yr"][idx])
        counts_k = saved[idx]
        sed_n_e[k] = counts_k
        b_g = float(iso["b_pwn_ug"][idx]) * 1.0e-6
        syn_k, ic_k, tot_k = lb.bubble_broadband_sed(
            e_edges, counts_k, b_g, nu_grid, t_rad_k=T_CMB_K, synchrotron_kernel="isotropic"
        )
        syn_m, _, _ = lb.bubble_broadband_sed(
            e_edges, counts_k, b_g, nu_grid, t_rad_k=T_CMB_K, synchrotron_kernel="monochromatic"
        )
        sed_syn[k] = syn_k
        sed_ic[k] = ic_k
        sed_syn_mono[k] = syn_m

        # Also evaluate paper fidelity branch SEDs & 7-band luminosities for late-phase comparison
        b_g_p = float(pap["b_pwn_ug"][idx]) * 1.0e-6
        syn_p, ic_p, tot_p = lb.bubble_broadband_sed(
            e_edges, saved_pap[idx], b_g_p, nu_grid, t_rad_k=T_CMB_K, synchrotron_kernel="isotropic"
        )
        paper_sed_syn[k] = syn_p
        paper_sed_ic[k] = ic_p

        for bname, (nlo, nhi) in band_defs.items():
            band_lums[bname][k] = lb.band_luminosity(nu_grid, tot_k, nlo, nhi)
            paper_band_lums[bname][k] = lb.band_luminosity(nu_grid, tot_p, nlo, nhi)

        a_r, int_r = lb.power_law_spectral_index(nu_grid, tot_k, nu_radio_fit)
        a_x05, int_x05 = lb.power_law_spectral_index(nu_grid, tot_k, nu_x05_fit)
        a_x2, _ = lb.power_law_spectral_index(nu_grid, tot_k, nu_x2_fit)
        alpha_radio[k] = a_r if math.isfinite(a_r) else 0.0
        gamma_05_10[k] = (1.0 - a_x05) if math.isfinite(a_x05) else 0.0
        gamma_2_10[k] = (1.0 - a_x2) if math.isfinite(a_x2) else 0.0

        # Chevalier (2005) Eq. (46) exact minimum-energy estimate strictly inside p1 < 2 < p2
        # (alpha_low > -0.5 > alpha_high); epochs outside domain remain 0.0 (no silent clamping).
        if math.isfinite(a_r) and math.isfinite(a_x05) and (a_r > -0.5) and (a_x05 < -0.5):
            log_nu_b = (int_x05 - int_r) / (a_r - a_x05)
            if 9.0 <= log_nu_b <= 19.0:
                nu_b = 10.0**log_nu_b
                l_nu_b = 10.0 ** (a_r * log_nu_b + int_r)
                r_k = float(iso["r_pwn_pc"][idx]) * PC_TO_CM
                em_k, bm_k = lb.chevalier_minimum_energy(
                    r_k, nu_b, l_nu_b, alpha_low=a_r, alpha_high=a_x05
                )
                e_min_chev[k] = em_k
                b_min_chev_ug[k] = bm_k * 1.0e6

    # Sub-relativistic (E < m_e c^2) particle number & energy fraction diagnostics across snapshots
    sub_mask = e_centers < lb.M_E_C2_ERG
    n_tot_snaps = np.maximum(np.sum(sed_n_e, axis=1), 1.0e-300)
    e_tot_snaps = np.maximum(np.sum(sed_n_e * e_centers[None, :], axis=1), 1.0e-300)
    subrel_num_frac_max = float(np.max(np.sum(sed_n_e[:, sub_mask], axis=1) / n_tot_snaps))
    subrel_energy_frac_max = float(
        np.max(np.sum(sed_n_e[:, sub_mask] * e_centers[None, sub_mask], axis=1) / e_tot_snaps)
    )

    # Extract exact Crab-age (950 yr) snapshot metrics for Table 3 comparison
    k_crab = int(np.argmin(np.abs(sed_t_yr - 950.0)))
    idx_crab = sed_idx[k_crab]

    # Sedov-Taylor profile sample for V03 verification & plotting
    xi_st = np.linspace(0.0, 1.0, 401)
    st_rho, st_v, st_p = snri.sedov_taylor_profile(xi_st, gamma_ad=5.0 / 3.0)
    st_xi0_5 = snri.sedov_taylor_energy_constant(5.0 / 3.0)

    payload: dict[str, np.ndarray | float] = {
        "scale_n_steps": float(n_steps),
        "scale_n_e": float(n_e),
        "scale_n_sed": float(n_sed),
        "scale_n_nu": float(n_nu),
        "t_rad_yr": float(iso["t_rad_yr"]),
        "st_xi": xi_st,
        "st_rho": st_rho,
        "st_v": st_v,
        "st_p": st_p,
        "st_xi0_5": float(st_xi0_5),
        "e_edges_erg": e_edges,
        "e_centers_erg": e_centers,
        "f_kn_grid": iso["f_kn_grid"],
        "nu_grid_hz": nu_grid,
        "sed_t_yr": sed_t_yr,
        "sed_n_e": sed_n_e,
        "sed_syn": sed_syn,
        "sed_ic": sed_ic,
        "sed_syn_mono": sed_syn_mono,
        "paper_sed_syn": paper_sed_syn,
        "paper_sed_ic": paper_sed_ic,
        "alpha_radio": alpha_radio,
        "gamma_05_10": gamma_05_10,
        "gamma_2_10": gamma_2_10,
        "e_min_chev": e_min_chev,
        "b_min_chev_ug": b_min_chev_ug,
        "subrel_num_frac_max": float(subrel_num_frac_max),
        "subrel_energy_frac_max": float(subrel_energy_frac_max),
        "uncooled_slope": float(uncooled["uncooled_slope"]),
        "uncooled_amp_rel_err": float(uncooled["uncooled_amp_rel_err"]),
    }
    for bname, barr in band_lums.items():
        payload[f"lum_{bname}"] = barr
        payload[f"paper_lum_{bname}"] = paper_band_lums[bname]

    ts_keys = (
        "t_yr",
        "r_snr_pc",
        "r_rs_pc",
        "r_pwn_pc",
        "r_psr_pc",
        "r_ts_pc",
        "v_pwn_km_s",
        "v_ext_km_s",
        "m_sw_msun",
        "p_pwn",
        "p_snr",
        "e_pwn_e",
        "e_pwn_b",
        "b_pwn_ug",
        "sigma",
        "l_psr",
        "l_syn",
        "l_ic",
        "l_ad",
        "psr_in",
        "theta_crit_deg",
        "theta_max_deg",
        "h_rt_pc",
    )
    scalar_keys = (
        "t_col_yr",
        "t_comp1_yr",
        "r_min1_pc",
        "b_max1_ug",
        "p_max1",
        "t_reexp_yr",
        "r_reexp_pc",
        "t_strip1_yr",
        "t_reenter_yr",
        "t_strip2_yr",
        "e_int_resid",
        "e_mech_resid",
        "mom_resid",
        "n_init_e",
        "e_below_frac",
        "n_below_tot",
        "e_inj_cum",
        "w_ad_e_cum",
        "w_ad_b_cum",
        "w_pdv_tot_cum",
        "e_rad_syn_cum",
        "e_rad_ic_cum",
        "mom_init",
        "mom_impulse_cum",
    )
    for pref, res in [("iso", iso), ("paper", pap)]:
        for k in ts_keys:
            payload[f"{pref}_{k}"] = res[k]
        for k in scalar_keys:
            payload[f"{pref}_{k}"] = float(res[k])

    for pref, res in [("cross_8pi_rel", cross_8pi_rel), ("cross_24pi_stat", cross_24pi_stat)]:
        payload[f"{pref}_m_sw_10kyr"] = float(np.interp(10000.0, res["t_yr"], res["m_sw_msun"]))
        for k in ("t_comp1_yr", "r_min1_pc", "b_max1_ug", "p_max1", "e_mech_resid"):
            payload[f"{pref}_{k}"] = float(res[k])

    for k in (
        "t_col_yr",
        "t_comp1_yr",
        "r_min1_pc",
        "b_max1_ug",
        "p_max1",
        "t_reexp_yr",
        "r_reexp_pc",
    ):
        payload[f"coarse_{k}"] = float(coarse[k])

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "results.npz", **payload)

    elapsed = time.perf_counter() - t0
    summary: dict[str, float | str] = {
        "scale": scale,
        "elapsed_s": round(elapsed, 3),
        "n_steps": n_steps,
        "n_e": n_e,
        "t_rad_yr": float(iso["t_rad_yr"]),
        "iso_t_col_yr": float(iso["t_col_yr"]),
        "iso_t_comp1_yr": float(iso["t_comp1_yr"]),
        "iso_r_min1_pc": float(iso["r_min1_pc"]),
        "iso_b_max1_ug": float(iso["b_max1_ug"]),
        "iso_p_max1": float(iso["p_max1"]),
        "iso_t_reexp_yr": float(iso["t_reexp_yr"]),
        "iso_r_reexp_pc": float(iso["r_reexp_pc"]),
        "iso_t_strip1_yr": float(iso["t_strip1_yr"]),
        "iso_t_reenter_yr": float(iso["t_reenter_yr"]),
        "iso_t_strip2_yr": float(iso["t_strip2_yr"]),
        "paper_t_comp1_yr": float(pap["t_comp1_yr"]),
        "paper_r_min1_pc": float(pap["r_min1_pc"]),
        "paper_b_max1_ug": float(pap["b_max1_ug"]),
        "paper_p_max1": float(pap["p_max1"]),
        "paper_t_reexp_yr": float(pap["t_reexp_yr"]),
        "paper_r_reexp_pc": float(pap["r_reexp_pc"]),
        "paper_t_strip1_yr": float(pap["t_strip1_yr"]),
        "paper_t_reenter_yr": float(pap["t_reenter_yr"]),
        "paper_t_strip2_yr": float(pap["t_strip2_yr"]),
        "cross_8pi_rel_t_comp1_yr": float(cross_8pi_rel["t_comp1_yr"]),
        "cross_8pi_rel_r_min1_pc": float(cross_8pi_rel["r_min1_pc"]),
        "cross_8pi_rel_b_max1_ug": float(cross_8pi_rel["b_max1_ug"]),
        "cross_24pi_stat_t_comp1_yr": float(cross_24pi_stat["t_comp1_yr"]),
        "cross_24pi_stat_r_min1_pc": float(cross_24pi_stat["r_min1_pc"]),
        "cross_24pi_stat_b_max1_ug": float(cross_24pi_stat["b_max1_ug"]),
        "iso_e_int_resid": float(iso["e_int_resid"]),
        "iso_e_mech_resid": float(iso["e_mech_resid"]),
        "paper_e_mech_resid": float(pap["e_mech_resid"]),
        "iso_mom_resid": float(iso["mom_resid"]),
        "crab_r_pwn_pc": float(iso["r_pwn_pc"][idx_crab]),
        "crab_r_ts_pc": float(iso["r_ts_pc"][idx_crab]),
        "crab_v_pwn_km_s": float(iso["v_pwn_km_s"][idx_crab]),
        "crab_l_radio_erg_s": float(band_lums["radio"][k_crab]),
        "crab_alpha_radio": float(alpha_radio[k_crab]),
        "crab_l_soft_xray_erg_s": float(band_lums["soft_xray"][k_crab]),
        "crab_gamma_05_10": float(gamma_05_10[k_crab]),
        "crab_l_tev_erg_s": float(band_lums["tev"][k_crab]),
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
