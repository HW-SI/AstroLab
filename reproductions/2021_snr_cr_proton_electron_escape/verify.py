"""Independent verification suite (V01-V10) for Cristofari, Blasi & Caprioli (2021).

Independently checks all 10 physical, mathematical, conservation, convergence,
and lossless reference-benchmark criteria on `outputs/results.npz` and
`outputs/summary.json`, writing `outputs/verification.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import astropy.constants as const
import numpy as np
from scipy import integrate, special

from astrolab import diffusive_shock_acceleration as dsa
from astrolab import leptonic_radiation as lr
from astrolab import momentum_characteristics as mc
from astrolab import spherical_blast_wave as sbw

SCRIPT_DIR = Path(__file__).resolve().parent
REF_DIR = SCRIPT_DIR / "reference"

C_CGS = dsa.C_CGS
M_P_G = dsa.M_P_G
M_SUN_G = float(const.M_sun.cgs.value)
PC_TO_CM = float(const.pc.cgs.value)
YR_TO_S = 365.25 * 86400.0
KYR_TO_S = 1.0e3 * YR_TO_S
P_UNIT_MPC = M_P_G * C_CGS
MEAN_MASS_G = 1.27 * M_P_G
U_CMB_ERG_CM3 = float(lr.A_RAD_CGS * (2.7255**4))

SCALE_DIMS: dict[str, tuple[int, int]] = {
    "test": (240, 160),
    "default": (800, 360),
    "paper": (2400, 720),
}


def _load_grouped_csv(
    path: Path, key_cols: tuple[str, ...], x_col: str, y_col: str
) -> dict[tuple[str, ...], tuple[np.ndarray, np.ndarray]]:
    grouped: dict[tuple[str, ...], list[tuple[float, float]]] = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = tuple(row[c] for c in key_cols)
            grouped[key].append((float(row[x_col]), float(row[y_col])))
    out: dict[tuple[str, ...], tuple[np.ndarray, np.ndarray]] = {}
    for k, pts in grouped.items():
        pts.sort(key=lambda pair: pair[0])
        out[k] = (
            np.array([p[0] for p in pts], dtype=np.float64),
            np.array([p[1] for p in pts], dtype=np.float64),
        )
    return out


def _independent_local_slope(
    p_mc: np.ndarray, p4_n: np.ndarray, h_dex: float
) -> tuple[np.ndarray, np.ndarray]:
    """Recompute finite-difference local slope q(p) = -d ln N / d ln p independently."""
    p_cgs = p_mc * P_UNIT_MPC
    n_p = p4_n / np.power(p_cgs, 4.0)
    log_p = np.log10(p_mc)
    p_lo = p_mc * (10.0 ** (-h_dex))
    valid = np.zeros_like(p_mc, dtype=bool)
    q = np.zeros_like(p_mc, dtype=np.float64)
    pos = n_p > 0.0
    if not np.any(pos):
        return q, valid
    p_min_pos = float(p_mc[pos][0])
    p_max_pos = float(p_mc[pos][-1])
    log_n = np.full_like(n_p, np.nan)
    log_n[pos] = np.log10(n_p[pos])
    log_p_pos = log_p[pos]
    log_n_pos = log_n[pos]
    idx_hi = np.searchsorted(p_mc, p_lo)
    cand = pos & (p_lo >= p_min_pos) & (p_mc <= p_max_pos) & (idx_hi > 0) & (idx_hi < p_mc.size)
    if not np.any(cand):
        return q, valid
    cand_idx = np.where(cand)[0]
    hi_ok = pos[idx_hi[cand_idx] - 1] & pos[idx_hi[cand_idx]]
    sel = cand_idx[hi_ok]
    if sel.size == 0:
        return q, valid
    ln_lo = np.interp(np.log10(p_lo[sel]), log_p_pos, log_n_pos)
    vals = -(log_n[sel] - ln_lo) / h_dex
    fin = np.isfinite(vals)
    sel = sel[fin]
    q[sel] = vals[fin]
    valid[sel] = True
    return q, valid


def _expected_npz_schema() -> dict[str, str]:
    """Complete exact schema mapping every required key to its shape/domain category."""
    schema: dict[str, str] = {
        "p_mc": "p_grid",
        "t_p_gev": "p_pos",
        "conv_p_mc_coarse": "p_coarse_grid",
        "scale_n_t": "scalar_pos",
        "scale_n_p": "scalar_pos",
        "vink_v_km_s": "vink_pos",
        "vink_q2_bell4_fig1": "vink_pos",
        "vink_q2_bell4_exact": "vink_pos",
        "vink_q2_bell43_fig1": "vink_pos",
        "vink_q2_bell43_exact": "vink_pos",
        "vink_q2_modified": "vink_pos",
        "vink_q2_resonant_fig1": "vink_pos",
        "vink_q2_resonant_3ug": "vink_pos",
        "vink_q2_hybrid_pic": "vink_pos",
        "vink_i4_exact": "vink_pos",
        "vink_i43_exact": "vink_pos",
        "vink_eq13_ratio": "scalar_pos",
        "ia_r0_pc": "scalar_pos",
        "ia_tc_yr": "scalar_pos",
        "ii_r1_pc": "scalar_pos",
        "ii_rb_pc": "scalar_pos",
        "iistar_r1_pc": "scalar_pos",
        "iistar_r1_pressure_pc": "scalar_pos",
        "iistar_wind_mass_msun": "scalar_pos",
        "cons_n_inj_total": "scalar_pos",
        "cons_rel_err_adiabatic": "scalar_nonneg",
        "cons_rel_err_radiative": "scalar_nonneg",
        "cons_outflow_frac_ad": "scalar_unit",
        "cons_outflow_frac_rad": "scalar_unit",
        "cons_sig_outflow_frac": "scalar_unit",
        "cons_sig_outflow_rel_err": "scalar_nonneg",
        "cons_prod_p_outflow_frac": "scalar_unit",
        "cons_prod_p_rel_err": "scalar_nonneg",
        "sens_ia_rad_a40_p4_n_p_tot": "p_nonneg",
        "sens_ia_ff_mod_a40_p4_n_e_tot": "p_nonneg",
        "sens_ia_ff_mod_a40_delta_q": "p_any",
        "sens_ia_fi_mod_a40_p4_n_e_tot": "p_nonneg",
        "sens_ia_fi_mod_a40_delta_q": "p_any",
        "sens_ia_fi_mod_a40_delta_q_valid": "p_mask",
        "sens_ia_uncomp_bell_a40_delta_q": "p_any",
        "sens_ia_uncap_pe_bell_a40_delta_q": "p_any",
        "sens_ia_a40_bell_q_p_tot_cont": "p_any",
    }
    for tag in ("ia", "ia_rad", "ia_80", "ii", "iistar"):
        for fld in ("t_yr", "r_pc", "v_km_s", "rho"):
            schema[f"traj_{tag}_{fld}"] = f"traj_pos:{tag}"
        schema[f"traj_{tag}_t_rad_kyr"] = "scalar_pos"
    for sn in ("ia", "ii", "iistar"):
        for atag in ("40", "43"):
            for bm in ("bell", "mod"):
                pref = f"{sn}_a{atag}_{bm}"
                for fld in ("p_max_p_mc", "p_max_e_mc", "b1_g", "b2_g", "l_to_end"):
                    schema[f"{pref}_{fld}"] = f"traj_pos:{sn}"
                schema[f"{pref}_j_e_to_end"] = f"traj_nonneg:{sn}"
                schema[f"{pref}_e_rad_limited_frac"] = "scalar_unit"
                for sp in ("p", "e"):
                    for comp in ("acc", "loss", "esc", "tot"):
                        schema[f"{pref}_p4_n_{sp}_{comp}"] = "p_nonneg"
                        schema[f"{pref}_q_{sp}_{comp}"] = "p_any"
                    schema[f"{pref}_q_{sp}_tot_valid"] = "p_mask"
                schema[f"{pref}_delta_q"] = "p_any"
                schema[f"{pref}_delta_q_valid"] = "p_mask"
    for tag, tr_tag in [
        ("fig5_20_bell_res", "ia"),
        ("fig5_80_bell", "ia_80"),
        ("fig5_80_mod", "ia_80"),
        ("fig5_80_bell_res", "ia_80"),
    ]:
        schema[f"{tag}_p4_n_e_tot"] = "p_nonneg"
        schema[f"{tag}_p4_n_e_loss"] = "p_nonneg"
        schema[f"{tag}_q_e_tot"] = "p_any"
        schema[f"{tag}_q_e_tot_valid"] = "p_mask"
        schema[f"{tag}_delta_q"] = "p_any"
        schema[f"{tag}_delta_q_valid"] = "p_mask"
        schema[f"{tag}_b2_g"] = f"traj_pos:{tr_tag}"
    for sn in ("ia", "ii", "iistar"):
        for atag in ("40", "43"):
            schema[f"conv_{sn}_a{atag}_bell_p4_n_p_tot"] = "p_coarse_nonneg"
            schema[f"conv_{sn}_a{atag}_mod_p4_n_e_tot"] = "p_coarse_nonneg"
            schema[f"conv_{sn}_a{atag}_mod_delta_q"] = "p_coarse_any"
    return schema


def run_verification(out_dir: Path) -> dict[str, object]:
    """Run universal finite/schema gate and V01-V10 checks on `out_dir/results.npz`."""
    t0 = time.perf_counter()
    npz_path = out_dir / "results.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing {npz_path}")

    data = np.load(npz_path)
    keys = set(data.files)
    schema = _expected_npz_schema()
    req_keys = set(schema.keys())
    missing_keys = sorted(req_keys - keys)
    extra_keys = sorted(keys - req_keys)

    nonfinite: list[str] = []
    for k in sorted(keys):
        arr = np.asarray(data[k])
        if not np.issubdtype(arr.dtype, np.number) or not np.all(
            np.isfinite(arr.astype(np.float64))
        ):
            nonfinite.append(k)

    shape_errors: list[str] = []
    domain_errors: list[str] = []
    if not missing_keys and not extra_keys and not nonfinite:
        p_mc = np.asarray(data["p_mc"], dtype=np.float64)
        p_c = np.asarray(data["conv_p_mc_coarse"], dtype=np.float64)
        v_vk = np.asarray(data["vink_v_km_s"], dtype=np.float64)
        s_nt_arr = np.asarray(data["scale_n_t"], dtype=np.float64)
        s_np_arr = np.asarray(data["scale_n_p"], dtype=np.float64)
        n_t_nom = -1
        n_p_nom = -1
        if s_nt_arr.ndim != 0:
            shape_errors.append("scale_n_t")
        else:
            val_nt = float(s_nt_arr)
            if val_nt <= 0.0 or val_nt != round(val_nt):
                domain_errors.append("scale_n_t")
            else:
                n_t_nom = int(round(val_nt))
        if s_np_arr.ndim != 0:
            shape_errors.append("scale_n_p")
        else:
            val_np = float(s_np_arr)
            if val_np <= 0.0 or val_np != round(val_np):
                domain_errors.append("scale_n_p")
            else:
                n_p_nom = int(round(val_np))

        if (
            p_mc.ndim != 1
            or p_mc.size != n_p_nom
            or bool(np.any(p_mc <= 0.0))
            or not bool(np.all(np.diff(p_mc) > 0.0))
        ):
            shape_errors.append("p_mc")
        if (
            p_c.ndim != 1
            or p_c.size < 40
            or bool(np.any(p_c <= 0.0))
            or not bool(np.all(np.diff(p_c) > 0.0))
        ):
            shape_errors.append("conv_p_mc_coarse")
        if (
            v_vk.ndim != 1
            or v_vk.size < 50
            or bool(np.any(v_vk <= 0.0))
            or not bool(np.all(np.diff(v_vk) > 0.0))
        ):
            shape_errors.append("vink_v_km_s")

        traj_shapes: dict[str, tuple[int, ...]] = {}
        for tr_tag in ("ia", "ia_rad", "ia_80", "ii", "iistar"):
            t_arr = np.asarray(data[f"traj_{tr_tag}_t_yr"], dtype=np.float64)
            traj_shapes[tr_tag] = t_arr.shape
            min_len = max(1, n_t_nom) if tr_tag.startswith("ia") else max(60, n_t_nom // 2)
            if (
                t_arr.ndim != 1
                or t_arr.size < min_len
                or bool(np.any(t_arr <= 0.0))
                or not bool(np.all(np.diff(t_arr) > 0.0))
            ):
                shape_errors.append(f"traj_{tr_tag}_t_yr")

        for k, kind in schema.items():
            arr = np.asarray(data[k], dtype=np.float64)
            if kind == "p_grid":
                continue
            if kind == "p_coarse_grid":
                continue
            if kind == "p_pos":
                if arr.shape != p_mc.shape:
                    shape_errors.append(k)
                elif bool(np.any(arr <= 0.0)):
                    domain_errors.append(k)
            elif kind == "p_nonneg":
                if arr.shape != p_mc.shape:
                    shape_errors.append(k)
                elif bool(np.any(arr < 0.0)):
                    domain_errors.append(k)
            elif kind == "p_any":
                if arr.shape != p_mc.shape:
                    shape_errors.append(k)
            elif kind == "p_mask":
                if arr.shape != p_mc.shape:
                    shape_errors.append(k)
                elif not bool(np.all((arr == 0.0) | (arr == 1.0))):
                    domain_errors.append(k)
            elif kind == "p_coarse_nonneg":
                if arr.shape != p_c.shape:
                    shape_errors.append(k)
                elif bool(np.any(arr < 0.0)):
                    domain_errors.append(k)
            elif kind == "p_coarse_any":
                if arr.shape != p_c.shape:
                    shape_errors.append(k)
            elif kind == "vink_pos":
                if arr.shape != v_vk.shape:
                    shape_errors.append(k)
                elif bool(np.any(arr <= 0.0)):
                    domain_errors.append(k)
            elif kind.startswith("traj_pos:"):
                tr_tag = kind.split(":", 1)[1]
                if arr.shape != traj_shapes[tr_tag]:
                    shape_errors.append(k)
                elif bool(np.any(arr <= 0.0)):
                    domain_errors.append(k)
            elif kind.startswith("traj_nonneg:"):
                tr_tag = kind.split(":", 1)[1]
                if arr.shape != traj_shapes[tr_tag]:
                    shape_errors.append(k)
                elif bool(np.any(arr < 0.0)):
                    domain_errors.append(k)
            elif kind == "scalar_pos":
                if arr.ndim != 0:
                    shape_errors.append(k)
                elif float(arr) <= 0.0:
                    domain_errors.append(k)
            elif kind == "scalar_nonneg":
                if arr.ndim != 0:
                    shape_errors.append(k)
                elif float(arr) < 0.0:
                    domain_errors.append(k)
            elif kind == "scalar_unit":
                if arr.ndim != 0:
                    shape_errors.append(k)
                elif not (0.0 <= float(arr) <= 1.0):
                    domain_errors.append(k)

    gate_ok = (
        not missing_keys
        and not extra_keys
        and not nonfinite
        and not shape_errors
        and not domain_errors
    )
    if gate_ok:
        gate_msg = f"All {len(keys)} arrays strictly finite with exact schema, shapes & domains."
    else:
        gate_msg = (
            f"Gate failed: missing={missing_keys[:5]}, extra={extra_keys[:5]}, "
            f"nonfinite={nonfinite[:5]}, shape={shape_errors[:5]}, domain={domain_errors[:5]}"
        )

    checks: list[dict[str, object]] = []

    def _record(cid: str, name: str, ok: bool, detail: str) -> None:
        checks.append({"id": cid, "name": name, "ok": bool(ok and gate_ok), "detail": detail})

    if not gate_ok:
        for cid, name in [
            ("V01", "Corrected Type Ia Truelove-McKee kinematics & radiative onset"),
            ("V02", "Thin-shell self-similar limits & Type II/II* CSM dynamics"),
            ("V03", "CR pressure normalization Eq. (1) & I(4.3) upper bound audit"),
            ("V04", "Magnetic field amplification scalings, Eq. (13) 4x & Fig. 1 match"),
            ("V05", "Implicit Bell p_max,p root & electron radiative balance"),
            ("V06", "Exact characteristic map & Jacobian vs independent DOP853 ODE"),
            ("V07", "Downstream particle-number conservation & adiabatic loss ratio"),
            ("V08", "Upstream escape identity, 12-branch closure & full slope audit"),
            ("V09", "Cross-type grid convergence, Bell vs modified ordering & Fig. 5 cooling"),
            ("V10", "Lossless Fig. 2-5 reference alignment & strict summary.json audit"),
        ]:
            _record(cid, name, False, gate_msg)
        result = {
            "ok": False,
            "passed": 0,
            "total": len(checks),
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "finite_gate": gate_msg,
            "checks": checks,
        }
        (out_dir / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
        return result

    p_mc = np.asarray(data["p_mc"], dtype=np.float64)

    # ---- V01: Corrected Type Ia Truelove-McKee kinematics & exact log-derivative identity ----
    r0_exp, tc_exp = sbw.truelove_mckee_scales(1.0e51, 1.0 * M_SUN_G, MEAN_MASS_G)
    rel_r0 = abs(float(data["ia_r0_pc"]) - r0_exp / PC_TO_CM) / (r0_exp / PC_TO_CM)
    rel_tc = abs(float(data["ia_tc_yr"]) - tc_exp / YR_TO_S) / (tc_exp / YR_TO_S)

    t_ia_s = np.asarray(data["traj_ia_t_yr"], dtype=np.float64) * YR_TO_S
    r_ia_cm = np.asarray(data["traj_ia_r_pc"], dtype=np.float64) * PC_TO_CM
    v_ia_cms = np.asarray(data["traj_ia_v_km_s"], dtype=np.float64) * 1.0e5
    dlnr_dlnt = np.gradient(np.log(r_ia_cm), np.log(t_ia_s), edge_order=2)
    dr_dt_num = dlnr_dlnt * (r_ia_cm / t_ia_s)
    rel_deriv = float(np.median(np.abs(dr_dt_num[4:-4] - v_ia_cms[4:-4]) / v_ia_cms[4:-4]))
    t_asym = np.array([1.0e-5 * tc_exp, 2.0e-5 * tc_exp, 1.0e5 * tc_exp, 2.0e5 * tc_exp])
    r_asym, _ = sbw.truelove_mckee_transition(t_asym, r_char_cm=r0_exp, t_char_s=tc_exp)
    slope_fe = math.log(r_asym[1] / r_asym[0]) / math.log(2.0)
    slope_st = math.log(r_asym[3] / r_asym[2]) / math.log(2.0)
    t_rad_ia = float(data["traj_ia_t_rad_kyr"])
    _, v_at_trad = sbw.truelove_mckee_transition(
        t_rad_ia * KYR_TO_S, r_char_cm=r0_exp, t_char_s=tc_exp
    )
    t_cool_at_trad = float(sbw.radiative_cooling_time(float(v_at_trad), 1.0)) / KYR_TO_S
    rel_trad = abs(t_rad_ia - t_cool_at_trad) / t_cool_at_trad

    v01_ok = (
        rel_r0 < 1e-10
        and rel_tc < 1e-10
        and rel_deriv < 1e-5
        and abs(slope_fe - 4.0 / 7.0) < 1e-4
        and abs(slope_st - 2.0 / 5.0) < 1e-4
        and rel_trad < 1e-6
        and 15.0 < t_rad_ia < 18.0
        and bool(np.all(np.diff(t_ia_s) > 0.0))
        and bool(np.all(np.diff(r_ia_cm) > 0.0))
    )
    _record(
        "V01",
        "Corrected Type Ia Truelove-McKee kinematics & radiative onset",
        v01_ok,
        f"R0={data['ia_r0_pc']:.4f} pc, tc={data['ia_tc_yr']:.2f} yr, t_rad={t_rad_ia:.3f} kyr "
        f"(bal={rel_trad:.2e}), deriv_err={rel_deriv:.2e}, slopes=({slope_fe:.4f},{slope_st:.4f})",
    )

    # ---- V02: Thin-shell self-similar limits & core-collapse CSM trajectories ----
    r_test = np.geomspace(0.1 * PC_TO_CM, 20.0 * PC_TO_CM, 220)
    m_uni = sbw.swept_mass(r_test, lambda r: np.full_like(r, 1.0e-24), m_ej_g=0.0)
    v_uni = sbw.thin_shell_velocity(r_test, m_uni, e_sn_erg=1.0e51)
    t_uni = sbw.shock_age(r_test, v_uni)
    exp_uni = math.log(r_test[-1] / r_test[-25]) / math.log(t_uni[-1] / t_uni[-25])

    m_wnd = sbw.swept_mass(r_test, lambda r: 1.0e14 / (r * r), m_ej_g=0.0)
    v_wnd = sbw.thin_shell_velocity(r_test, m_wnd, e_sn_erg=1.0e51)
    t_wnd = sbw.shock_age(r_test, v_wnd)
    exp_wnd = math.log(r_test[-1] / r_test[-25]) / math.log(t_wnd[-1] / t_wnd[-25])

    cc_ok = True
    for tag in ("ii", "iistar"):
        t_c = np.asarray(data[f"traj_{tag}_t_yr"], dtype=np.float64)
        r_c = np.asarray(data[f"traj_{tag}_r_pc"], dtype=np.float64)
        v_c = np.asarray(data[f"traj_{tag}_v_km_s"], dtype=np.float64)
        rho_c = np.asarray(data[f"traj_{tag}_rho"], dtype=np.float64)
        if not (
            t_c.shape == r_c.shape == v_c.shape == rho_c.shape
            and bool(np.all(np.diff(t_c) > 0.0))
            and bool(np.all(np.diff(r_c) > 0.0))
            and bool(np.all(v_c > 0.0))
            and bool(np.all(rho_c > 0.0))
            and float(r_c[-1]) > 15.0
        ):
            cc_ok = False
    v02_ok = (
        abs(exp_uni - 0.4) < 3e-3
        and abs(exp_wnd - 2.0 / 3.0) < 3e-3
        and cc_ok
        and 1.0 < float(data["iistar_wind_mass_msun"]) < 20.0
    )
    _record(
        "V02",
        "Thin-shell self-similar limits & Type II/II* CSM dynamics",
        v02_ok,
        f"uniform_exp={exp_uni:.4f} (0.4000), wind_exp={exp_wnd:.4f} (0.6667), "
        f"II_Rmax={data['traj_ii_r_pc'][-1]:.1f} pc, "
        f"II*_Mwind={data['iistar_wind_mass_msun']:.1f} Msun",
    )

    # ---- V03: CR pressure normalization Eq. (1) & I(4.3) exact asymptotic bound ----
    x_min_t, x_max_t = 3.0e-2, 1.0e5
    i4_got = dsa.pressure_integral(4.0, x_min_t, x_max_t)
    i4_exact = math.asinh(x_max_t) - math.asinh(x_min_t)
    rel_i4 = abs(i4_got - i4_exact) / i4_exact
    i43_bound = 0.5 * float(special.beta(0.35, 0.15))

    norm_a_chk, _ = dsa.pressure_normalization(
        0.1, MEAN_MASS_G, 3.0e8, alpha=4.3, x_min=x_min_t, x_max=x_max_t
    )
    p_quad, _ = integrate.quad(
        lambda u: (4.0 * math.pi / 3.0)
        * ((math.exp(u) * P_UNIT_MPC) ** 4)
        * (C_CGS * math.exp(u) / math.hypot(1.0, math.exp(u)))
        * norm_a_chk
        * (math.exp(u) ** (-4.3)),
        math.log(x_min_t),
        math.log(x_max_t),
        epsabs=0.0,
        epsrel=1e-12,
    )
    rel_pcr = abs(p_quad - 0.1 * MEAN_MASS_G * (3.0e8**2)) / (0.1 * MEAN_MASS_G * (3.0e8**2))
    i43_stored = np.asarray(data["vink_i43_exact"], dtype=np.float64)
    v03_ok = (
        rel_i4 < 1e-12
        and rel_pcr < 1e-9
        and bool(np.all((i43_stored > 0.0) & (i43_stored < i43_bound)))
    )
    _record(
        "V03",
        "CR pressure normalization Eq. (1) & I(4.3) upper bound audit",
        v03_ok,
        f"rel_I4={rel_i4:.2e}, rel_Pcr={rel_pcr:.2e}, max_stored_I43={np.max(i43_stored):.4f} "
        f"< bound={i43_bound:.4f}",
    )

    # ---- V04: Magnetic field scalings, compression, Eq. (13) 4x audit & Fig. 1 match ----
    v_vk = np.asarray(data["vink_v_km_s"], dtype=np.float64)
    ref_vink = _load_grouped_csv(
        REF_DIR / "fig1_vink_models.csv", ("model",), "v_sh_km_s", "b2_over_8pi_rho_erg_g"
    )
    vink_pairs = [
        ("bell_alpha_4.0", "vink_q2_bell4_fig1", 3.0),
        ("bell_alpha_4.3", "vink_q2_bell43_fig1", 2.7),
        ("modified_resonant", "vink_q2_modified", 2.0),
        ("resonant", "vink_q2_resonant_fig1", 1.0),
    ]
    max_slope_err = 0.0
    max_fig1_err = 0.0
    for ref_key, npz_key, exp_slope in vink_pairs:
        q_mod = np.asarray(data[npz_key], dtype=np.float64)
        slope_got = math.log10(q_mod[-1] / q_mod[0]) / math.log10(v_vk[-1] / v_vk[0])
        max_slope_err = max(max_slope_err, abs(slope_got - exp_slope))
        rx, ry = ref_vink[(ref_key,)]
        mod_at = np.power(10.0, np.interp(np.log10(rx), np.log10(v_vk), np.log10(q_mod)))
        max_fig1_err = max(max_fig1_err, float(np.max(np.abs(mod_at / ry - 1.0))))
    # Hybrid-PIC Eq. (11) scaling: (B1/B0)^2 ~ 3 M_A xi_cr => B2^2/(8 pi rho) ~ v_sh^1
    q_pic = np.asarray(data["vink_q2_hybrid_pic"], dtype=np.float64)
    slope_pic = math.log10(q_pic[-1] / q_pic[0]) / math.log10(v_vk[-1] / v_vk[0])
    max_slope_err = max(max_slope_err, abs(slope_pic - 1.0))

    max_comp_err = 0.0
    for sn in ("ia", "ii", "iistar"):
        for atag in ("40", "43"):
            for bm in ("bell", "mod"):
                b1 = np.asarray(data[f"{sn}_a{atag}_{bm}_b1_g"], dtype=np.float64)
                b2 = np.asarray(data[f"{sn}_a{atag}_{bm}_b2_g"], dtype=np.float64)
                max_comp_err = max(
                    max_comp_err, float(np.max(np.abs((b2 / b1) / math.sqrt(11.0) - 1.0)))
                )
    eq13_err = abs(float(data["vink_eq13_ratio"]) - 4.0) / 4.0
    v04_ok = (
        max_slope_err < 1e-6 and max_fig1_err < 1e-2 and max_comp_err < 1e-12 and eq13_err < 1e-10
    )
    _record(
        "V04",
        "Magnetic field amplification scalings, Eq. (13) 4x & Fig. 1 match",
        v04_ok,
        f"slope_err={max_slope_err:.2e}, fig1_max_err={max_fig1_err:.2e}, "
        f"B2/B1_err={max_comp_err:.2e}, eq13_ratio={data['vink_eq13_ratio']:.6f}",
    )

    # ---- V05: Implicit Bell p_max,p root & exact electron radiative-balance check ----
    max_eq12_res = 0.0
    pe_bounds_ok = True
    for sn in ("ia", "ii", "iistar"):
        r_cm = np.asarray(data[f"traj_{sn}_r_pc"], dtype=np.float64) * PC_TO_CM
        v_cms = np.asarray(data[f"traj_{sn}_v_km_s"], dtype=np.float64) * 1.0e5
        rho_s = np.asarray(data[f"traj_{sn}_rho"], dtype=np.float64)
        for atag in ("40", "43"):
            for bm in ("bell", "mod"):
                pmp = np.asarray(data[f"{sn}_a{atag}_{bm}_p_max_p_mc"], dtype=np.float64)
                pme = np.asarray(data[f"{sn}_a{atag}_{bm}_p_max_e_mc"], dtype=np.float64)
                if not (bool(np.all(pme <= pmp * (1.0 + 1e-12))) and bool(np.all(pme > 0.0))):
                    pe_bounds_ok = False
        pmp40 = np.asarray(data[f"{sn}_a40_bell_p_max_p_mc"], dtype=np.float64)
        for idx in np.linspace(0, r_cm.size - 1, 5, dtype=int):
            x_v = float(pmp40[idx])
            x_min_i = 3.0 * float(v_cms[idx]) / C_CGS
            i_v = dsa.pressure_integral(4.0, x_min_i, x_v)
            rhs = (
                (3.0 * dsa.E_CHARGE_ESU * float(r_cm[idx]) / (10.0 * M_P_G * C_CGS**2))
                * (math.sqrt(4.0 * math.pi * float(rho_s[idx])) / C_CGS)
                * (0.1 * float(v_cms[idx]) ** 2 / i_v)
            )
            max_eq12_res = max(max_eq12_res, abs(x_v - rhs) / max(rhs, 1e-30))

    b1_ia = np.asarray(data["ia_a40_bell_b1_g"], dtype=np.float64)
    b2_ia = np.asarray(data["ia_a40_bell_b2_g"], dtype=np.float64)
    pme_ia = np.asarray(data["ia_a40_bell_p_max_e_mc"], dtype=np.float64) * P_UNIT_MPC
    idx0 = 10
    t_acc0 = float(
        dsa.bohm_acceleration_time(pme_ia[idx0], v_ia_cms[idx0], b1_ia[idx0], b2_ia[idx0])
    )
    w1, w2 = 1.0 / b1_ia[idx0], 4.0 / b2_ia[idx0]
    b_r1 = float(mc.synchrotron_ic_loss_coeff(b1_ia[idx0], u_ph_erg_cm3=U_CMB_ERG_CM3))
    b_r2 = float(mc.synchrotron_ic_loss_coeff(b2_ia[idx0], u_ph_erg_cm3=U_CMB_ERG_CM3))
    t_loss0 = 1.0 / (((w1 * b_r1 + w2 * b_r2) / (w1 + w2)) * pme_ia[idx0])
    rel_ebal = abs(t_acc0 - t_loss0) / t_loss0
    rad_frac_ia = float(data["ia_a40_bell_e_rad_limited_frac"])
    v05_ok = max_eq12_res < 1e-10 and pe_bounds_ok and rel_ebal < 1e-8 and 0.05 < rad_frac_ia < 1.0
    _record(
        "V05",
        "Implicit Bell p_max,p root & electron radiative balance",
        v05_ok,
        f"eq12_res={max_eq12_res:.2e}, e_bal_err={rel_ebal:.2e}, "
        f"ia_rad_frac={rad_frac_ia:.3f}, "
        f"II*_peak={np.max(data['iistar_a40_bell_p_max_p_mc'])*0.938272e-3:.0f} TeV",
    )

    # ---- V06: Exact characteristic cooling map & Jacobian vs independent DOP853 ODE ----
    t_ode_0, t_ode_1 = 1.0e10, 4.0e11
    t_dense = np.geomspace(t_ode_0, t_ode_1, 60000)
    l_ref_d = np.power(t_dense / t_ode_0, -0.35)
    b_d = 1.5e-4 * np.power(t_dense / t_ode_0, -0.8)
    b_syn_d = mc.synchrotron_ic_loss_coeff(b_d, 0.0)
    b_ic_d = float(mc.synchrotron_ic_loss_coeff(0.0, U_CMB_ERG_CM3))
    max_ode_p_err = 0.0
    max_ode_jac_err = 0.0
    p0_probe = 2.0e-11
    for hist in ("current", "flux_freezing", "frozen_injection"):
        j_d = mc.separable_cooling_integral(
            t_dense, l_ref_d, b_syn_d, b_ic_time=b_ic_d, field_history=hist
        )
        l_end = float(l_ref_d[-1] / l_ref_d[0])
        j0 = float(j_d[0])

        def _ode_rhs(s: float, y: np.ndarray, h_mode: str = hist) -> np.ndarray:
            p_v, s_v = y[0], y[1]
            dlnl = -0.35 / s
            l_st = (s / t_ode_0) ** (-0.35)
            if h_mode == "current":
                b_loc = 1.5e-4 * (s / t_ode_0) ** (-0.8)
            elif h_mode == "flux_freezing":
                b_loc = 1.5e-4 * (l_st**2)
            else:
                b_loc = 1.5e-4
            b_tot = float(mc.synchrotron_ic_loss_coeff(b_loc, U_CMB_ERG_CM3))
            return np.array([p_v * dlnl - b_tot * p_v * p_v, (dlnl - 2.0 * b_tot * p_v) * s_v])

        sol = integrate.solve_ivp(
            _ode_rhs,
            (t_ode_0, t_ode_1),
            np.array([p0_probe, 1.0]),
            method="DOP853",
            rtol=1e-12,
            atol=1e-25,
        )
        p_an = float(mc.linear_quadratic_loss_map(p0_probe, l_end, j0))
        _, jac_an, valid_an = mc.inverse_momentum_jacobian(p_an, l_end, j0)
        if not bool(valid_an):
            max_ode_p_err = 1.0
        max_ode_p_err = max(max_ode_p_err, abs(p_an - float(sol.y[0, -1])) / float(sol.y[0, -1]))
        max_ode_jac_err = max(
            max_ode_jac_err,
            abs(float(jac_an) - 1.0 / float(sol.y[1, -1])) / (1.0 / float(sol.y[1, -1])),
        )

    l_ia = np.asarray(data["ia_a40_bell_l_to_end"], dtype=np.float64)
    j_ia = np.asarray(data["ia_a40_bell_j_e_to_end"], dtype=np.float64)
    stored_lj_ok = (
        abs(float(l_ia[-1]) - 1.0) < 1e-12
        and abs(float(j_ia[-1])) < 1e-30
        and bool(np.all(np.diff(j_ia) <= 0.0))
        and float(j_ia[0]) > 0.0
    )
    v06_ok = max_ode_p_err < 1e-9 and max_ode_jac_err < 1e-9 and stored_lj_ok
    _record(
        "V06",
        "Exact characteristic map & Jacobian vs independent DOP853 ODE",
        v06_ok,
        f"ode_p_err={max_ode_p_err:.2e}, ode_jac_err={max_ode_jac_err:.2e}, "
        f"stored_LJ_ok={stored_lj_ok}",
    )

    # ---- V07: Downstream particle-number conservation (probe + production spectrum) ----
    err_ad = float(data["cons_rel_err_adiabatic"])
    err_rad = float(data["cons_rel_err_radiative"])
    sig_frac = float(data["cons_sig_outflow_frac"])
    sig_err = float(data["cons_sig_outflow_rel_err"])
    prod_frac = float(data["cons_prod_p_outflow_frac"])
    prod_err = float(data["cons_prod_p_rel_err"])
    n_inj_c = float(data["cons_n_inj_total"])
    r_la_40 = float(
        np.interp(math.log10(100.0), np.log10(p_mc), data["ia_a40_bell_p4_n_p_loss"])
        / np.interp(math.log10(100.0), np.log10(p_mc), data["ia_a40_bell_p4_n_p_acc"])
    )
    r_la_43 = float(
        np.interp(math.log10(100.0), np.log10(p_mc), data["ia_a43_bell_p4_n_p_loss"])
        / np.interp(math.log10(100.0), np.log10(p_mc), data["ia_a43_bell_p4_n_p_acc"])
    )
    v07_ok = (
        n_inj_c > 0.0
        and 0.0 <= err_ad < 1e-6
        and 0.0 <= err_rad < 1e-6
        and 0.20 < sig_frac < 0.90
        and 0.0 <= sig_err < 1e-3
        and 0.20 < prod_frac < 0.90
        and 0.0 <= prod_err < 2e-3
        and 0.45 < r_la_40 < 0.65
        and 0.35 < r_la_43 < 0.55
        and r_la_43 < r_la_40
    )
    _record(
        "V07",
        "Downstream particle-number conservation & adiabatic loss ratio",
        v07_ok,
        f"probe=(ad:{err_ad:.2e}, rad:{err_rad:.2e}, sig_out={sig_frac:.2f}:{sig_err:.2e}), "
        f"prod_p=(out={prod_frac:.2f}:{prod_err:.2e}), "
        f"N_loss/N_acc(100)=(a4:{r_la_40:.3f}, a4.3:{r_la_43:.3f})",
    )

    # ---- V08: Upstream escape identity, 12-branch closure & full independent slope audit ----
    max_add_err = 0.0
    max_slope_rec_err = 0.0
    all_branches_ok = True
    for sn in ("ia", "ii", "iistar"):
        for atag in ("40", "43"):
            for bm in ("bell", "mod"):
                pref = f"{sn}_a{atag}_{bm}"
                for sp, h_sp in [("p", 0.1), ("e", 0.2)]:
                    acc = np.asarray(data[f"{pref}_p4_n_{sp}_acc"], dtype=np.float64)
                    tot = np.asarray(data[f"{pref}_p4_n_{sp}_tot"], dtype=np.float64)
                    los = np.asarray(data[f"{pref}_p4_n_{sp}_loss"], dtype=np.float64)
                    esc = np.asarray(data[f"{pref}_p4_n_{sp}_esc"], dtype=np.float64)
                    if float(np.max(acc)) <= 0.0 or float(np.max(tot)) <= 0.0:
                        all_branches_ok = False
                    denom = np.maximum(tot, 1e-300)
                    pos_m = tot > 1e-20 * float(np.max(tot))
                    if np.any(pos_m):
                        max_add_err = max(
                            max_add_err,
                            float(
                                np.max(
                                    np.abs(tot[pos_m] - (los[pos_m] + esc[pos_m])) / denom[pos_m]
                                )
                            ),
                        )
                    # Independent slope recomputation on ALL four components (acc/loss/esc/tot)
                    for comp, comp_arr in [
                        ("acc", acc),
                        ("loss", los),
                        ("esc", esc),
                        ("tot", tot),
                    ]:
                        q_stored = np.asarray(data[f"{pref}_q_{sp}_{comp}"], dtype=np.float64)
                        q_exp, v_exp = _independent_local_slope(p_mc, comp_arr, h_sp)
                        if comp == "tot":
                            q_mask = np.asarray(data[f"{pref}_q_{sp}_tot_valid"], dtype=np.float64)
                            if not bool(np.array_equal(q_mask > 0.5, v_exp)) or not np.any(v_exp):
                                all_branches_ok = False
                        max_slope_rec_err = max(
                            max_slope_rec_err, float(np.max(np.abs(q_stored - q_exp)))
                        )

                # Independent Delta q = q_e(h=0.2) - q_p(h=0.2) recomputation
                qp2, vp2 = _independent_local_slope(
                    p_mc, np.asarray(data[f"{pref}_p4_n_p_tot"], dtype=np.float64), 0.2
                )
                qe2, ve2 = _independent_local_slope(
                    p_mc, np.asarray(data[f"{pref}_p4_n_e_tot"], dtype=np.float64), 0.2
                )
                dq_valid_exp = vp2 & ve2
                dq_exp = np.where(dq_valid_exp, qe2 - qp2, 0.0)
                dq_stored = np.asarray(data[f"{pref}_delta_q"], dtype=np.float64)
                dq_mask = np.asarray(data[f"{pref}_delta_q_valid"], dtype=np.float64) > 0.5
                if not bool(np.array_equal(dq_mask, dq_valid_exp)) or not np.any(dq_valid_exp):
                    all_branches_ok = False
                else:
                    max_slope_rec_err = max(
                        max_slope_rec_err, float(np.max(np.abs(dq_stored - dq_exp)))
                    )

    # Audit Fig. 5 stored loss <= tot, q_e_tot, q_e_tot_valid, delta_q, delta_q_valid
    for f5_tag in ("fig5_20_bell_res", "fig5_80_bell", "fig5_80_mod", "fig5_80_bell_res"):
        f5_tot = np.asarray(data[f"{f5_tag}_p4_n_e_tot"], dtype=np.float64)
        f5_los = np.asarray(data[f"{f5_tag}_p4_n_e_loss"], dtype=np.float64)
        if float(np.max(f5_tot)) <= 0.0 or bool(np.any(f5_los > f5_tot * (1.0 + 1e-12) + 1e-300)):
            all_branches_ok = False
        q_f5_exp, v_f5_exp = _independent_local_slope(p_mc, f5_tot, 0.2)
        q_f5_st = np.asarray(data[f"{f5_tag}_q_e_tot"], dtype=np.float64)
        v_f5_st = np.asarray(data[f"{f5_tag}_q_e_tot_valid"], dtype=np.float64) > 0.5
        dq_f5_st = np.asarray(data[f"{f5_tag}_delta_q"], dtype=np.float64)
        dq_f5_v = np.asarray(data[f"{f5_tag}_delta_q_valid"], dtype=np.float64) > 0.5
        if (
            not bool(np.array_equal(v_f5_st, v_f5_exp))
            or not np.any(v_f5_exp)
            or not np.any(dq_f5_v)
            or bool(np.any(dq_f5_v & (~v_f5_exp)))
            or float(np.max(np.abs(dq_f5_st[dq_f5_v]))) < 0.05
        ):
            all_branches_ok = False
        else:
            max_slope_rec_err = max(max_slope_rec_err, float(np.max(np.abs(q_f5_st - q_f5_exp))))

    # Audit sensitivity frozen-injection delta_q & validity mask directly against stored spectra
    qp_ia_mod, vp_ia_mod = _independent_local_slope(
        p_mc, np.asarray(data["ia_a40_mod_p4_n_p_tot"], dtype=np.float64), 0.2
    )
    qe_fi, ve_fi = _independent_local_slope(
        p_mc, np.asarray(data["sens_ia_fi_mod_a40_p4_n_e_tot"], dtype=np.float64), 0.2
    )
    dq_fi_v_exp = vp_ia_mod & ve_fi
    dq_fi_exp = np.where(dq_fi_v_exp, qe_fi - qp_ia_mod, 0.0)
    dq_fi_st = np.asarray(data["sens_ia_fi_mod_a40_delta_q"], dtype=np.float64)
    dq_fi_v_st = np.asarray(data["sens_ia_fi_mod_a40_delta_q_valid"], dtype=np.float64) > 0.5
    if not bool(np.array_equal(dq_fi_v_st, dq_fi_v_exp)) or not np.any(dq_fi_v_exp):
        all_branches_ok = False
    else:
        max_slope_rec_err = max(max_slope_rec_err, float(np.max(np.abs(dq_fi_st - dq_fi_exp))))

    # Exact Caprioli+2009 escape identity: -d/d(ln p)[p^alpha N_acc] == alpha * p^alpha N_esc
    n_acc_40 = np.asarray(data["ia_a40_bell_p4_n_p_acc"], dtype=np.float64)
    n_esc_40 = np.asarray(data["ia_a40_bell_p4_n_p_esc"], dtype=np.float64)
    ln_p = np.log(p_mc)
    lhs_id = -np.gradient(n_acc_40, ln_p, edge_order=2)
    rhs_id = 4.0 * n_esc_40
    esc_band = (p_mc >= 3.0e3) & (p_mc <= 1.0e5) & (rhs_id > 1e-6 * float(np.max(rhs_id)))
    if not np.any(esc_band):
        rel_esc_id = 1.0
    else:
        rel_esc_id = float(
            np.median(np.abs(lhs_id[esc_band] - rhs_id[esc_band]) / rhs_id[esc_band])
        )

    # Lossless vector PDF closure N_tot = N_loss + N_esc on Fig. 2 Ia alpha=4.0
    ref2 = _load_grouped_csv(
        REF_DIR / "fig2_protons_spectra.csv",
        ("sn_type", "alpha", "panel", "component"),
        "p_mc",
        "y_val",
    )
    tx, ty = ref2[("Ia", "4.0", "spectrum", "tot")]
    lx, ly = ref2[("Ia", "4.0", "spectrum", "loss")]
    ex, ey = ref2[("Ia", "4.0", "spectrum", "esc")]
    ov = (tx >= max(lx[0], ex[0])) & (tx <= min(lx[-1], ex[-1]))
    sum_ref = np.power(10.0, np.interp(np.log10(tx[ov]), np.log10(lx), np.log10(ly))) + np.power(
        10.0, np.interp(np.log10(tx[ov]), np.log10(ex), np.log10(ey))
    )
    ref_tot_err = float(np.median(np.abs(ty[ov] - sum_ref) / sum_ref))

    v08_ok = (
        all_branches_ok
        and max_add_err < 1e-12
        and max_slope_rec_err < 1e-9
        and rel_esc_id < 1e-2
        and ref_tot_err < 1e-2
    )
    _record(
        "V08",
        "Upstream escape identity, 12-branch closure & full slope audit",
        v08_ok,
        f"add_err={max_add_err:.2e}, slope_rec={max_slope_rec_err:.2e}, "
        f"escape_id_med={rel_esc_id:.3e}, ref_tot_err={ref_tot_err:.3e}",
    )

    # ---- V09: Dense 500-node cross-type (Ia/II/II* x alpha=4.0,4.3) grid convergence ----
    p_c = np.asarray(data["conv_p_mc_coarse"], dtype=np.float64)
    p_chk_p = np.geomspace(30.0, 1.0e4, 500)
    p_smooth = np.geomspace(30.0, 300.0, 500)
    p_cutoff = np.geomspace(30.0, 500.0, 500)
    conv_p_max = 0.0
    conv_e_smooth = 0.0
    conv_dq_smooth = 0.0
    conv_e_cut = 0.0
    conv_dq_cut = 0.0
    for sn in ("ia", "ii", "iistar"):
        for atag in ("40", "43"):
            yc_p = np.asarray(data[f"conv_{sn}_a{atag}_bell_p4_n_p_tot"], dtype=np.float64)
            yf_p = np.asarray(data[f"{sn}_a{atag}_bell_p4_n_p_tot"], dtype=np.float64)
            yc_pi = np.power(
                10.0,
                np.interp(np.log10(p_chk_p), np.log10(p_c), np.log10(np.maximum(yc_p, 1e-300))),
            )
            yf_pi = np.power(
                10.0,
                np.interp(np.log10(p_chk_p), np.log10(p_mc), np.log10(np.maximum(yf_p, 1e-300))),
            )
            conv_p_max = max(conv_p_max, float(np.max(np.abs(yc_pi - yf_pi) / yf_pi)))

            yc_e = np.asarray(data[f"conv_{sn}_a{atag}_mod_p4_n_e_tot"], dtype=np.float64)
            yf_e = np.asarray(data[f"{sn}_a{atag}_mod_p4_n_e_tot"], dtype=np.float64)
            dq_c = np.asarray(data[f"conv_{sn}_a{atag}_mod_delta_q"], dtype=np.float64)
            dq_f = np.asarray(data[f"{sn}_a{atag}_mod_delta_q"], dtype=np.float64)

            # Smooth band [30, 300] m_p c (strictly below II* 489 m_p c cooling cliff)
            yc_es = np.power(
                10.0,
                np.interp(np.log10(p_smooth), np.log10(p_c), np.log10(np.maximum(yc_e, 1e-300))),
            )
            yf_es = np.power(
                10.0,
                np.interp(np.log10(p_smooth), np.log10(p_mc), np.log10(np.maximum(yf_e, 1e-300))),
            )
            conv_e_smooth = max(conv_e_smooth, float(np.max(np.abs(yc_es - yf_es) / yf_es)))
            conv_dq_smooth = max(
                conv_dq_smooth,
                float(
                    np.max(
                        np.abs(
                            np.interp(np.log10(p_smooth), np.log10(p_c), dq_c)
                            - np.interp(np.log10(p_smooth), np.log10(p_mc), dq_f)
                        )
                    )
                ),
            )

            # Cutoff band [30, 500] m_p c (reported transparently alongside smooth band)
            yc_ec = np.power(
                10.0,
                np.interp(np.log10(p_cutoff), np.log10(p_c), np.log10(np.maximum(yc_e, 1e-300))),
            )
            yf_ec = np.power(
                10.0,
                np.interp(np.log10(p_cutoff), np.log10(p_mc), np.log10(np.maximum(yf_e, 1e-300))),
            )
            conv_e_cut = max(conv_e_cut, float(np.max(np.abs(yc_ec - yf_ec) / yf_ec)))
            conv_dq_cut = max(
                conv_dq_cut,
                float(
                    np.max(
                        np.abs(
                            np.interp(np.log10(p_cutoff), np.log10(p_c), dq_c)
                            - np.interp(np.log10(p_cutoff), np.log10(p_mc), dq_f)
                        )
                    )
                ),
            )

    dq100_ia_bell = float(np.interp(math.log10(100.0), np.log10(p_mc), data["ia_a40_bell_delta_q"]))
    dq100_ia_mod = float(np.interp(math.log10(100.0), np.log10(p_mc), data["ia_a40_mod_delta_q"]))
    dq100_ia43_bell = float(
        np.interp(math.log10(100.0), np.log10(p_mc), data["ia_a43_bell_delta_q"])
    )
    dq100_ia43_mod = float(np.interp(math.log10(100.0), np.log10(p_mc), data["ia_a43_mod_delta_q"]))

    # Fig. 5 late-time 80 kyr vs 20 kyr: stronger model suppression at 300 m_p c (~281 GeV)
    def _shape_ratio(arr_key: str, p_eval: float = 300.0) -> float:
        arr = np.asarray(data[arr_key], dtype=np.float64)
        v_lo = float(np.interp(math.log10(30.0), np.log10(p_mc), arr))
        v_hi = float(np.interp(math.log10(p_eval), np.log10(p_mc), arr))
        return v_hi / max(v_lo, 1e-300)

    f5_20_bell = _shape_ratio("ia_a43_bell_p4_n_e_tot", 300.0)
    f5_80_bell = _shape_ratio("fig5_80_bell_p4_n_e_tot", 300.0)
    f5_20_mod = _shape_ratio("ia_a43_mod_p4_n_e_tot", 300.0)
    f5_80_mod = _shape_ratio("fig5_80_mod_p4_n_e_tot", 300.0)
    f5_20_br = _shape_ratio("fig5_20_bell_res_p4_n_e_tot", 300.0)
    f5_80_br = _shape_ratio("fig5_80_bell_res_p4_n_e_tot", 300.0)

    fig5_cooling_ok = (
        f5_80_bell < f5_20_bell
        and f5_80_br < f5_20_br
        and f5_80_mod < f5_20_mod
        and f5_20_mod < f5_20_br < f5_20_bell
        and f5_80_mod < f5_80_br < f5_80_bell
        and float(np.max(data["sens_ia_ff_mod_a40_p4_n_e_tot"])) > 0.0
        and float(np.max(data["sens_ia_fi_mod_a40_p4_n_e_tot"])) > 0.0
        and float(np.max(data["sens_ia_rad_a40_p4_n_p_tot"])) > 0.0
    )
    # Enforce pre-registered < 2% / < 0.02 strictly across smooth band [30, 300] (all 6 branches)
    v09_ok = (
        conv_p_max < 2e-2
        and conv_e_smooth < 2e-2
        and conv_dq_smooth < 2e-2
        and dq100_ia_mod > dq100_ia_bell + 0.05
        and dq100_ia43_mod > dq100_ia43_bell + 0.05
        and fig5_cooling_ok
    )
    _record(
        "V09",
        "Cross-type grid convergence, Bell vs modified ordering & Fig. 5 cooling",
        v09_ok,
        f"smooth_6br=(p:{conv_p_max:.2e}, e:{conv_e_smooth:.2e}, dq:{conv_dq_smooth:.2e}), "
        f"cutoff_500=(e:{conv_e_cut:.2e}, dq:{conv_dq_cut:.2e}), "
        f"Ia_dq100=(Bell:{dq100_ia_bell:.4f}, Mod:{dq100_ia_mod:.4f})",
    )

    # ---- V10: Lossless Fig. 2-5 reference alignment & strict summary.json audit ----
    ref3 = _load_grouped_csv(
        REF_DIR / "fig3_electrons_spectra.csv",
        ("sn_type", "alpha", "panel", "component"),
        "p_mc",
        "y_val",
    )
    ref4 = _load_grouped_csv(
        REF_DIR / "fig4_slope_difference.csv",
        ("sn_type", "alpha", "model"),
        "p_mc",
        "delta_q",
    )
    ref5 = _load_grouped_csv(
        REF_DIR / "fig5_electrons_late_time.csv",
        ("duration_kyr", "model", "panel"),
        "p_mc",
        "y_val",
    )

    max_p_unif_dex = 0.0
    max_p_raw_dex = 0.0
    max_e_mid_dex = 0.0
    max_fig4_bell_err = 0.0
    fig4_peak_ord_ok = True
    dq100_ord_pass = 0
    x_mid = np.geomspace(30.0, 1000.0, 50)
    for sn_csv, sn_npz in [("Ia", "ia"), ("II", "ii"), ("IIstar", "iistar")]:
        for a_csv, a_npz in [("4.0", "40"), ("4.3", "43")]:
            # Fig. 2 protons: uniform 60-node log-p grid across [30, 0.7 p_ref,max] + raw vertices
            rx, ry = ref2[(sn_csv, a_csv, "spectrum", "tot")]
            mod_p = np.asarray(data[f"{sn_npz}_a{a_npz}_bell_p4_n_p_tot"], dtype=np.float64)
            m50 = float(
                np.interp(math.log10(50.0), np.log10(p_mc), np.log10(np.maximum(mod_p, 1e-300)))
            )
            r50 = float(np.interp(math.log10(50.0), np.log10(rx), np.log10(ry)))
            sc = 10.0 ** (r50 - m50)
            x_unif = np.geomspace(max(30.0, float(rx[0])), 0.7 * float(rx[-1]), 60)
            r_unif = np.power(10.0, np.interp(np.log10(x_unif), np.log10(rx), np.log10(ry)))
            m_unif = np.power(
                10.0,
                np.interp(
                    np.log10(x_unif), np.log10(p_mc), np.log10(np.maximum(mod_p * sc, 1e-300))
                ),
            )
            max_p_unif_dex = max(
                max_p_unif_dex, float(np.median(np.abs(np.log10(m_unif / r_unif))))
            )
            m_raw = np.power(
                10.0,
                np.interp(np.log10(rx), np.log10(p_mc), np.log10(np.maximum(mod_p * sc, 1e-300))),
            )
            max_p_raw_dex = max(max_p_raw_dex, float(np.median(np.abs(np.log10(m_raw / ry)))))

            # Fig. 3 electrons [30, 1000] m_p c median dex
            ex_r, ey_r = ref3[(sn_csv, a_csv, "spectrum", "tot")]
            mod_e = np.asarray(data[f"{sn_npz}_a{a_npz}_bell_p4_n_e_tot"], dtype=np.float64)
            em50 = float(
                np.interp(math.log10(50.0), np.log10(p_mc), np.log10(np.maximum(mod_e, 1e-300)))
            )
            er50 = float(np.interp(math.log10(50.0), np.log10(ex_r), np.log10(ey_r)))
            esc_s = 10.0 ** (er50 - em50)
            r_mid = np.power(10.0, np.interp(np.log10(x_mid), np.log10(ex_r), np.log10(ey_r)))
            m_mid = np.power(
                10.0,
                np.interp(
                    np.log10(x_mid), np.log10(p_mc), np.log10(np.maximum(mod_e * esc_s, 1e-300))
                ),
            )
            max_e_mid_dex = max(max_e_mid_dex, float(np.median(np.abs(np.log10(m_mid / r_mid)))))

            # Fig. 4 slope difference: audit BOTH pre-registered Delta q(100) AND [30, 2000] peak
            r4_bx, r4_by = ref4[(sn_csv, a_csv, "bell")]
            r4_mx, r4_my = ref4[(sn_csv, a_csv, "modified_resonant")]
            dq_b_ref = float(np.interp(math.log10(100.0), np.log10(r4_bx), r4_by))
            dq_b_mod = float(
                np.interp(
                    math.log10(100.0), np.log10(p_mc), data[f"{sn_npz}_a{a_npz}_bell_delta_q"]
                )
            )
            dq_m_mod = float(
                np.interp(math.log10(100.0), np.log10(p_mc), data[f"{sn_npz}_a{a_npz}_mod_delta_q"])
            )
            max_fig4_bell_err = max(max_fig4_bell_err, abs(dq_b_mod - dq_b_ref))
            if dq_m_mod > dq_b_mod:
                dq100_ord_pass += 1

            p_b4 = (p_mc >= 30.0) & (p_mc <= 2000.0)
            m_b_sel = p_b4 & (data[f"{sn_npz}_a{a_npz}_bell_delta_q_valid"] > 0.5)
            m_m_sel = p_b4 & (data[f"{sn_npz}_a{a_npz}_mod_delta_q_valid"] > 0.5)
            r_b_sel = (r4_bx >= 30.0) & (r4_bx <= 2000.0)
            r_m_sel = (r4_mx >= 30.0) & (r4_mx <= 2000.0)
            if not (np.any(m_b_sel) and np.any(m_m_sel) and np.any(r_b_sel) and np.any(r_m_sel)):
                fig4_peak_ord_ok = False
            else:
                mb_pk = float(np.max(data[f"{sn_npz}_a{a_npz}_bell_delta_q"][m_b_sel]))
                mm_pk = float(np.max(data[f"{sn_npz}_a{a_npz}_mod_delta_q"][m_m_sel]))
                rb_pk = float(np.max(r4_by[r_b_sel]))
                rm_pk = float(np.max(r4_my[r_m_sel]))
                if not (rm_pk > rb_pk and mm_pk > mb_pk):
                    fig4_peak_ord_ok = False

    # Fig. 5 late-time electron spectra on [30, 200] m_p c under BOTH normalizations:
    # 1) shape_only (per-model 50 m_p c alignment)  2) shared_bell (matching Fig. 4d plot)
    f5_pairs = [
        ("20", "bell", "ia_a43_bell_p4_n_e_tot"),
        ("20", "bell_plus_resonant", "fig5_20_bell_res_p4_n_e_tot"),
        ("20", "modified_resonant", "ia_a43_mod_p4_n_e_tot"),
        ("80", "bell", "fig5_80_bell_p4_n_e_tot"),
        ("80", "bell_plus_resonant", "fig5_80_bell_res_p4_n_e_tot"),
        ("80", "modified_resonant", "fig5_80_mod_p4_n_e_tot"),
    ]
    x_f5 = np.geomspace(30.0, 200.0, 40)
    shared_scales: dict[str, float] = {}
    for dur, bell_k in [("20", "ia_a43_bell_p4_n_e_tot"), ("80", "fig5_80_bell_p4_n_e_tot")]:
        rx_b, ry_b = ref5[(dur, "bell", "spectrum")]
        m50_b = float(
            np.interp(
                math.log10(50.0),
                np.log10(p_mc),
                np.log10(np.maximum(np.asarray(data[bell_k], dtype=np.float64), 1e-300)),
            )
        )
        r50_b = float(np.interp(math.log10(50.0), np.log10(rx_b), np.log10(ry_b)))
        shared_scales[dur] = 10.0 ** (r50_b - m50_b)

    max_f5_shape_bell = 0.0
    max_f5_shape_all = 0.0
    max_f5_shared_br = 0.0
    max_f5_shared_mod = 0.0
    for dur, bm_csv, npz_k in f5_pairs:
        rx, ry = ref5[(dur, bm_csv, "spectrum")]
        mod_f5 = np.asarray(data[npz_k], dtype=np.float64)
        m50 = float(
            np.interp(math.log10(50.0), np.log10(p_mc), np.log10(np.maximum(mod_f5, 1e-300)))
        )
        r50 = float(np.interp(math.log10(50.0), np.log10(rx), np.log10(ry)))
        sc_ind = 10.0 ** (r50 - m50)
        sc_sh = shared_scales[dur]
        x_ov = x_f5[(x_f5 >= float(rx[0])) & (x_f5 <= float(rx[-1]))]
        r_ov = np.power(10.0, np.interp(np.log10(x_ov), np.log10(rx), np.log10(ry)))
        m_ind = np.power(
            10.0,
            np.interp(
                np.log10(x_ov), np.log10(p_mc), np.log10(np.maximum(mod_f5 * sc_ind, 1e-300))
            ),
        )
        m_sh = np.power(
            10.0,
            np.interp(np.log10(x_ov), np.log10(p_mc), np.log10(np.maximum(mod_f5 * sc_sh, 1e-300))),
        )
        med_ind = float(np.median(np.abs(np.log10(m_ind / r_ov))))
        med_sh = float(np.median(np.abs(np.log10(m_sh / r_ov))))
        max_f5_shape_all = max(max_f5_shape_all, med_ind)
        if bm_csv == "bell":
            max_f5_shape_bell = max(max_f5_shape_bell, med_ind)
        elif bm_csv == "bell_plus_resonant":
            max_f5_shared_br = max(max_f5_shared_br, med_sh)
        else:
            max_f5_shared_mod = max(max_f5_shared_mod, med_sh)

    # Strict summary.json validation: exact types, scale <-> (n_t, n_p) binding, all 28 numeric keys
    summary_path = out_dir / "summary.json"
    summary_ok = summary_path.exists()
    if summary_ok:
        try:
            summ = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summ = None
        if not isinstance(summ, dict):
            summary_ok = False
        else:
            if type(summ.get("scale")) is not str or summ["scale"] not in SCALE_DIMS:
                summary_ok = False
            if summary_ok:
                el = summ.get("elapsed_s")
                if type(el) not in (int, float) or not math.isfinite(float(el)) or float(el) <= 0.0:
                    summary_ok = False
            if summary_ok:
                exp_nt, exp_np = SCALE_DIMS[summ["scale"]]
                if (
                    int(round(float(data["scale_n_t"]))) != exp_nt
                    or int(round(float(data["scale_n_p"]))) != exp_np
                ):
                    summary_ok = False

            def _interp100(key: str) -> float:
                return float(np.interp(math.log10(100.0), np.log10(p_mc), data[key]))

            expected_summ = [
                ("n_t", float(data["scale_n_t"])),
                ("n_p", float(data["scale_n_p"])),
                ("ia_r0_pc", float(data["ia_r0_pc"])),
                ("ia_tc_yr", float(data["ia_tc_yr"])),
                ("ia_t_rad_kyr", float(data["traj_ia_t_rad_kyr"])),
                ("ii_t_rad_kyr", float(data["traj_ii_t_rad_kyr"])),
                ("iistar_t_rad_kyr", float(data["traj_iistar_t_rad_kyr"])),
                ("vink_eq13_ratio", float(data["vink_eq13_ratio"])),
                (
                    "ia_a40_pmax_p_peak_tev",
                    float(np.max(data["ia_a40_bell_p_max_p_mc"])) * 0.938272e-3,
                ),
                (
                    "ii_a40_pmax_p_peak_tev",
                    float(np.max(data["ii_a40_bell_p_max_p_mc"])) * 0.938272e-3,
                ),
                (
                    "iistar_a40_pmax_p_peak_tev",
                    float(np.max(data["iistar_a40_bell_p_max_p_mc"])) * 0.938272e-3,
                ),
                ("ia_a40_loss_over_acc_100", r_la_40),
                ("ia_a43_loss_over_acc_100", r_la_43),
                ("dq100_ia_a40_bell", _interp100("ia_a40_bell_delta_q")),
                ("dq100_ia_a40_mod", _interp100("ia_a40_mod_delta_q")),
                ("dq100_ia_a40_mod_frozen", _interp100("sens_ia_fi_mod_a40_delta_q")),
                ("dq100_ia_a43_bell", _interp100("ia_a43_bell_delta_q")),
                ("dq100_ia_a43_mod", _interp100("ia_a43_mod_delta_q")),
                ("dq100_ii_a40_bell", _interp100("ii_a40_bell_delta_q")),
                ("dq100_ii_a40_mod", _interp100("ii_a40_mod_delta_q")),
                ("dq100_iistar_a40_bell", _interp100("iistar_a40_bell_delta_q")),
                ("dq100_iistar_a40_mod", _interp100("iistar_a40_mod_delta_q")),
                ("cons_rel_err_adiabatic", err_ad),
                ("cons_rel_err_radiative", err_rad),
                ("cons_sig_outflow_frac", sig_frac),
                ("cons_sig_outflow_rel_err", sig_err),
                ("cons_prod_p_outflow_frac", prod_frac),
                ("cons_prod_p_rel_err", prod_err),
            ]
            if summary_ok:
                exp_keys = {"scale", "elapsed_s"} | {k for k, _ in expected_summ}
                if set(summ.keys()) != exp_keys:
                    summary_ok = False
                else:
                    for skey, exp_v in expected_summ:
                        raw_v = summ[skey]
                        if type(raw_v) not in (int, float):
                            summary_ok = False
                            break
                        got_v = float(raw_v)
                        if not math.isfinite(got_v) or not (
                            abs(got_v - exp_v) <= 1e-10 * max(1.0, abs(exp_v))
                        ):
                            summary_ok = False
                            break
                        if skey.startswith("cons_") and got_v < 0.0:
                            summary_ok = False
                            break

    v10_ok = (
        max_p_unif_dex < 0.05
        and max_e_mid_dex < 0.05
        and max_fig4_bell_err < 0.03
        and fig4_peak_ord_ok
        and dq100_ord_pass >= 5
        and max_f5_shape_bell < 0.05
        and max_f5_shape_all < 0.08
        and max_f5_shared_br < 0.05
        and max_f5_shared_mod < 0.25
        and summary_ok
    )
    _record(
        "V10",
        "Lossless Fig. 2-5 reference alignment & strict summary.json audit",
        v10_ok,
        f"fig2_p={max_p_unif_dex:.4f} (raw={max_p_raw_dex:.4f}), fig3_e={max_e_mid_dex:.4f}, "
        f"fig4=(bell100_err:{max_fig4_bell_err:.4f}, dq100_ord:{dq100_ord_pass}/6, "
        f"pk_ord:{fig4_peak_ord_ok}), fig5_shape=(bell:{max_f5_shape_bell:.4f}, "
        f"all:{max_f5_shape_all:.4f}), fig5_shared=(br:{max_f5_shared_br:.4f}, "
        f"mod:{max_f5_shared_mod:.4f}), summ_ok={summary_ok}",
    )

    n_passed = sum(1 for c in checks if c["ok"])
    n_total = len(checks)
    result = {
        "ok": bool(gate_ok and n_passed == n_total),
        "passed": n_passed,
        "total": n_total,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "finite_gate": gate_msg,
        "checks": checks,
    }
    (out_dir / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=SCRIPT_DIR / "outputs",
        help="Directory containing results.npz (default: outputs/).",
    )
    args = parser.parse_args()
    res = run_verification(args.out.resolve())
    print(json.dumps(res, indent=2))
    if not res["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
