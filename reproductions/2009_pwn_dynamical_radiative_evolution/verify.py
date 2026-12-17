"""Independent physical & numerical verification for Gelfand, Slane & Zhang (2009).

Enforces a strict universal schema, real-dtype, finiteness, strict-integer,
positivity, and binary-mask gate on `results.npz` before running 10 pre-registered
independent physical, reconstruction, conservation, benchmark, and convergence checks
(V01-V10) plus a strict `summary.json` schema and cross-check audit.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.integrate import quad, simpson

from astrolab import leptonic_bubble as lb
from astrolab import snr_interior as snri
from astrolab import thin_shell_bubble as tsb
from astrolab._io import add_output_argument, output_directory

REPRO_DIR = Path(__file__).resolve().parent
REF_DIR = REPRO_DIR / "reference"

# Canonical Table 2 baseline parameters (independent of main.py).
M_SUN_G = 1.988409870698051e33
PC_TO_CM = 3.085677581491367e18
YR_TO_S = snri.YR_TO_S
H_ERG_S = lb.H_PLANCK_ERG_S
C_CGS = lb.C_CGS
KEV_TO_ERG = lb.KEV_TO_ERG
GEV_TO_ERG = 1.0e6 * KEV_TO_ERG
TEV_TO_ERG = 1.0e9 * KEV_TO_ERG
E_SN_ERG = 1.0e51
M_EJ_G = 8.0 * M_SUN_G
N_ISM_CM3 = 0.1
RHO_ISM_G_CM3 = N_ISM_CM3 * snri.M_P_G
BRAKING_INDEX = 3.0
TAU_SD_S = 500.0 * YR_TO_S
EDOT0_ERG_S = 1.0e40
ETA_E = 0.999
ETA_B = 0.001
E_E_MIN_ERG = 511.0 * KEV_TO_ERG
E_E_MAX_ERG = 500.0 * TEV_TO_ERG
GAMMA_E = 1.6
T_CMB_K = 2.7255

SCALES: dict[str, dict[str, int]] = {
    "test": {"n_steps": 1200, "n_e": 160, "n_sed": 32, "n_nu": 180},
    "default": {"n_steps": 2000, "n_e": 180, "n_sed": 64, "n_nu": 200},
    "paper": {"n_steps": 5000, "n_e": 280, "n_sed": 96, "n_nu": 260},
}

BAND_DEFS = {
    "radio": (1.0e7, 1.0e11),
    "mid_ir": (C_CGS / 160.0e-4, C_CGS / 3.6e-4),
    "nir_opt": (C_CGS / 2.35e-4, C_CGS / 354.3e-7),
    "soft_xray": (0.5 * KEV_TO_ERG / H_ERG_S, 10.0 * KEV_TO_ERG / H_ERG_S),
    "hard_xray": (15.0 * KEV_TO_ERG / H_ERG_S, 1.0e4 * KEV_TO_ERG / H_ERG_S),
    "gev": (1.0e4 * KEV_TO_ERG / H_ERG_S, 100.0 * GEV_TO_ERG / H_ERG_S),
    "tev": (50.0 * GEV_TO_ERG / H_ERG_S, 50.0 * TEV_TO_ERG / H_ERG_S),
}
BAND_NAMES = tuple(BAND_DEFS.keys())

TS_KEYS = (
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

SCALAR_KEYS = (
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

CROSS_KEYS = ("m_sw_10kyr", "t_comp1_yr", "r_min1_pc", "b_max1_ug", "p_max1", "e_mech_resid")

COARSE_KEYS = (
    "t_col_yr",
    "t_comp1_yr",
    "r_min1_pc",
    "b_max1_ug",
    "p_max1",
    "t_reexp_yr",
    "r_reexp_pc",
)

BASE_KEYS = {
    "scale_n_steps",
    "scale_n_e",
    "scale_n_sed",
    "scale_n_nu",
    "t_rad_yr",
    "st_xi",
    "st_rho",
    "st_v",
    "st_p",
    "st_xi0_5",
    "e_edges_erg",
    "e_centers_erg",
    "f_kn_grid",
    "nu_grid_hz",
    "sed_t_yr",
    "sed_n_e",
    "sed_syn",
    "sed_ic",
    "sed_syn_mono",
    "paper_sed_syn",
    "paper_sed_ic",
    "alpha_radio",
    "gamma_05_10",
    "gamma_2_10",
    "e_min_chev",
    "b_min_chev_ug",
    "subrel_num_frac_max",
    "subrel_energy_frac_max",
    "uncooled_slope",
    "uncooled_amp_rel_err",
}

EXPECTED_KEYS: set[str] = (
    BASE_KEYS
    | {f"lum_{b}" for b in BAND_NAMES}
    | {f"paper_lum_{b}" for b in BAND_NAMES}
    | {f"{p}_{k}" for p in ("iso", "paper") for k in TS_KEYS}
    | {f"{p}_{k}" for p in ("iso", "paper") for k in SCALAR_KEYS}
    | {f"{c}_{k}" for c in ("cross_8pi_rel", "cross_24pi_stat") for k in CROSS_KEYS}
    | {f"coarse_{k}" for k in COARSE_KEYS}
)

NONNEG_TS_KEYS = (
    "r_snr_pc",
    "r_rs_pc",
    "r_pwn_pc",
    "r_psr_pc",
    "r_ts_pc",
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
    "theta_crit_deg",
    "theta_max_deg",
    "h_rt_pc",
)

STRICT_POS_SCALAR_KEYS = (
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
    "e_inj_cum",
    "e_rad_syn_cum",
    "e_rad_ic_cum",
    "mom_init",
    "n_init_e",
)

NONNEG_RESID_SCALARS = (
    "e_int_resid",
    "e_mech_resid",
    "mom_resid",
    "n_init_e",
    "e_below_frac",
    "n_below_tot",
)


def _is_real_numeric_array(arr: np.ndarray) -> bool:
    return bool(np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer))


def _load_ref_curve(
    filename: str, value_col: str, *, curve: str | None = None
) -> tuple[np.ndarray, np.ndarray]:
    with (REF_DIR / filename).open("r", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if curve is not None:
        rows = [r for r in rows if r["curve"] == curve]
    ts = np.array([float(r["time_yr"]) for r in rows], dtype=np.float64)
    vs = np.array([float(r[value_col]) for r in rows], dtype=np.float64)
    return ts, vs


def _check_positive_int_scalar(d: np.lib.npyio.NpzFile, key: str) -> tuple[bool, int, str]:
    arr = np.asarray(d[key])
    if arr.ndim != 0 or arr.size != 1 or not _is_real_numeric_array(arr):
        return False, 0, f"{key} must be a 0-D real numeric scalar (got {arr.dtype}, {arr.shape})"
    val = float(arr)
    if not math.isfinite(val) or val < 1.0 or val != math.floor(val):
        return False, 0, f"{key} must be an exact positive integer (got {val!r})"
    return True, int(val), ""


def _validate_schema_and_domains(d: np.lib.npyio.NpzFile) -> tuple[bool, str, dict[str, int]]:
    """Universal gate: exact key set, real dtypes, shapes, finiteness, positivity, domains."""
    actual_keys = set(d.files)
    if actual_keys != EXPECTED_KEYS:
        missing = sorted(EXPECTED_KEYS - actual_keys)
        extra = sorted(actual_keys - EXPECTED_KEYS)
        return False, f"key mismatch (missing={missing[:5]}, extra={extra[:5]})", {}

    # 1. All arrays real numeric & finite (rejects bool, complex, object, str before isfinite)
    for k in sorted(EXPECTED_KEYS):
        try:
            arr = np.asarray(d[k])
        except Exception as exc:
            return False, f"{k} unreadable: {exc}", {}
        if not _is_real_numeric_array(arr):
            return False, f"{k} has forbidden dtype {arr.dtype}", {}
        if not np.all(np.isfinite(arr)):
            return False, f"{k} contains NaN or Inf", {}

    # 2. Exact positive integer scale scalars BEFORE casting
    dims: dict[str, int] = {}
    for sk in ("scale_n_steps", "scale_n_e", "scale_n_sed", "scale_n_nu"):
        ok, val, msg = _check_positive_int_scalar(d, sk)
        if not ok:
            return False, msg, {}
        dims[sk] = val

    n_e = dims["scale_n_e"]
    n_nu = dims["scale_n_nu"]

    # 3. 0-D scalar shapes
    scalar_0d = (
        [
            "t_rad_yr",
            "st_xi0_5",
            "uncooled_slope",
            "uncooled_amp_rel_err",
            "subrel_num_frac_max",
            "subrel_energy_frac_max",
        ]
        + [f"{p}_{k}" for p in ("iso", "paper") for k in SCALAR_KEYS]
        + [f"{c}_{k}" for c in ("cross_8pi_rel", "cross_24pi_stat") for k in CROSS_KEYS]
        + [f"coarse_{k}" for k in COARSE_KEYS]
    )
    for k in scalar_0d:
        if np.asarray(d[k]).ndim != 0:
            return False, f"{k} must be 0-D scalar (got shape={np.asarray(d[k]).shape})", {}

    # 4. Grid shapes & strict monotonicity / positivity (atol=0.0 on energy center check!)
    t_iso = np.asarray(d["iso_t_yr"], dtype=np.float64)
    t_pap = np.asarray(d["paper_t_yr"], dtype=np.float64)
    if t_iso.ndim != 1 or t_iso.size < 20 or t_pap.shape != t_iso.shape:
        return False, f"invalid time grid shapes ({t_iso.shape}, {t_pap.shape})", {}
    n_t = int(t_iso.size)
    if np.any(t_iso <= 0.0) or np.any(np.diff(t_iso) <= 0.0):
        return False, "iso_t_yr must be strictly positive and strictly increasing", {}
    if not np.allclose(t_iso, t_pap, rtol=1e-12, atol=0.0):
        return False, "paper_t_yr must match iso_t_yr", {}

    for p in ("iso", "paper"):
        for k in TS_KEYS:
            if np.asarray(d[f"{p}_{k}"]).shape != (n_t,):
                return False, f"{p}_{k} shape mismatch (expected {(n_t,)})", {}

    e_edges = np.asarray(d["e_edges_erg"], dtype=np.float64)
    e_centers = np.asarray(d["e_centers_erg"], dtype=np.float64)
    f_kn = np.asarray(d["f_kn_grid"], dtype=np.float64)
    nu_grid = np.asarray(d["nu_grid_hz"], dtype=np.float64)
    sed_t = np.asarray(d["sed_t_yr"], dtype=np.float64)
    if e_edges.shape != (n_e + 1,) or e_centers.shape != (n_e,) or f_kn.shape != (n_e,):
        return False, "electron energy grid shape mismatch", {}
    if np.any(e_edges <= 0.0) or np.any(np.diff(e_edges) <= 0.0) or np.any(e_centers <= 0.0):
        return False, "e_edges_erg and e_centers_erg must be strictly positive and increasing", {}
    if not np.allclose(e_centers, np.sqrt(e_edges[:-1] * e_edges[1:]), rtol=1e-12, atol=0.0):
        return False, "e_centers_erg inconsistent with e_edges_erg", {}
    if nu_grid.shape != (n_nu,) or np.any(nu_grid <= 0.0) or np.any(np.diff(nu_grid) <= 0.0):
        return False, "nu_grid_hz invalid or non-monotonic", {}
    if sed_t.ndim != 1 or sed_t.size < 4 or np.any(sed_t <= 0.0) or np.any(np.diff(sed_t) <= 0.0):
        return False, "sed_t_yr invalid or non-monotonic", {}
    n_sed_exp = dims["scale_n_sed"]
    n_snaps = int(sed_t.size)
    # Rebuild exact expected snapshot epochs from t_iso & scale_n_sed (catches any deletion!)
    t_rad_est = float(d["t_rad_yr"])
    target_ages_early = np.geomspace(10.0, 4400.0, n_sed_exp // 2)
    target_ages_late = np.geomspace(4600.0, 0.99 * t_rad_est, n_sed_exp - n_sed_exp // 2)
    target_ages_exp = np.unique(
        np.concatenate([target_ages_early, target_ages_late, np.array([950.0])])
    )
    exp_idx = sorted({int(np.argmin(np.abs(t_iso - age))) for age in target_ages_exp})
    exp_sed_t = t_iso[exp_idx]
    if n_snaps != exp_sed_t.size or not np.allclose(sed_t, exp_sed_t, rtol=1e-9, atol=0.0):
        return (
            False,
            f"sed_t_yr does not match expected {exp_sed_t.size}-epoch grid (got {n_snaps})",
            {},
        )
    dims["n_t"] = n_t
    dims["n_snaps"] = n_snaps

    # SED & band shapes
    if np.asarray(d["sed_n_e"]).shape != (n_snaps, n_e):
        return False, "sed_n_e shape mismatch", {}
    for sk in ("sed_syn", "sed_ic", "sed_syn_mono", "paper_sed_syn", "paper_sed_ic"):
        if np.asarray(d[sk]).shape != (n_snaps, n_nu):
            return False, f"{sk} shape mismatch", {}
    for bk in ("alpha_radio", "gamma_05_10", "gamma_2_10", "e_min_chev", "b_min_chev_ug"):
        if np.asarray(d[bk]).shape != (n_snaps,):
            return False, f"{bk} shape mismatch", {}
    for b in BAND_NAMES:
        for pref in ("lum_", "paper_lum_"):
            if np.asarray(d[f"{pref}{b}"]).shape != (n_snaps,):
                return False, f"{pref}{b} shape mismatch", {}

    # Sedov-Taylor profile arrays
    st_xi = np.asarray(d["st_xi"], dtype=np.float64)
    if st_xi.ndim != 1 or st_xi.size < 50 or np.any(np.diff(st_xi) <= 0.0):
        return False, "st_xi invalid", {}
    if abs(float(st_xi[0])) > 1e-12 or abs(float(st_xi[-1]) - 1.0) > 1e-12:
        return False, "st_xi must span [0, 1]", {}
    for sk in ("st_rho", "st_v", "st_p"):
        arr = np.asarray(d[sk], dtype=np.float64)
        if arr.shape != st_xi.shape or np.any(arr < 0.0):
            return False, f"{sk} shape or sign violation", {}

    # 5. Positivity, non-negativity, and binary mask checks
    for p in ("iso", "paper"):
        for k in NONNEG_TS_KEYS:
            if np.any(np.asarray(d[f"{p}_{k}"], dtype=np.float64) < 0.0):
                return False, f"{p}_{k} contains negative values", {}
        for k in STRICT_POS_SCALAR_KEYS:
            if float(d[f"{p}_{k}"]) <= 0.0:
                return False, f"{p}_{k} must be strictly positive (got {float(d[f'{p}_{k}'])})", {}
        for k in NONNEG_RESID_SCALARS:
            if float(d[f"{p}_{k}"]) < 0.0:
                return False, f"{p}_{k} is negative ({float(d[f'{p}_{k}'])})", {}
        for k in ("r_snr_pc", "r_pwn_pc", "m_sw_msun", "p_pwn", "e_pwn_e", "e_pwn_b", "b_pwn_ug"):
            if np.any(np.asarray(d[f"{p}_{k}"], dtype=np.float64) <= 0.0):
                return False, f"{p}_{k} must be strictly positive", {}
        mask_arr = np.asarray(d[f"{p}_psr_in"], dtype=np.float64)
        if not np.all((mask_arr == 0.0) | (mask_arr == 1.0)):
            return False, f"{p}_psr_in must be binary {{0, 1}}", {}

    for c in ("cross_8pi_rel", "cross_24pi_stat"):
        for k in ("m_sw_10kyr", "t_comp1_yr", "r_min1_pc", "b_max1_ug", "p_max1"):
            if float(d[f"{c}_{k}"]) <= 0.0:
                return False, f"{c}_{k} must be strictly positive", {}
        if float(d[f"{c}_e_mech_resid"]) < 0.0:
            return False, f"{c}_e_mech_resid must be non-negative", {}

    for k in (
        "sed_n_e",
        "sed_syn",
        "sed_ic",
        "sed_syn_mono",
        "paper_sed_syn",
        "paper_sed_ic",
        "e_min_chev",
        "b_min_chev_ug",
    ):
        if np.any(np.asarray(d[k], dtype=np.float64) < 0.0):
            return False, f"{k} contains negative values", {}
    for b in BAND_NAMES:
        for pref in ("lum_", "paper_lum_"):
            if np.any(np.asarray(d[f"{pref}{b}"], dtype=np.float64) < 0.0):
                return False, f"{pref}{b} contains negative values", {}

    if float(d["uncooled_amp_rel_err"]) < 0.0 or float(d["t_rad_yr"]) <= 0.0:
        return False, "uncooled_amp_rel_err or t_rad_yr out of domain", {}
    if float(d["st_xi0_5"]) <= 0.0:
        return False, "st_xi0_5 must be positive", {}
    if not (0.0 <= float(d["subrel_num_frac_max"]) <= 1.0):
        return False, "subrel_num_frac_max out of [0, 1]", {}
    if not (0.0 <= float(d["subrel_energy_frac_max"]) <= 1.0):
        return False, "subrel_energy_frac_max out of [0, 1]", {}
    if np.any(f_kn <= 0.0) or np.any(f_kn > 1.0 + 1e-12):
        return False, "f_kn_grid must lie in (0, 1]", {}
    for k in COARSE_KEYS:
        if float(d[f"coarse_{k}"]) <= 0.0:
            return False, f"coarse_{k} must be strictly positive", {}

    return True, "all schema, real-dtype, shape, positivity, and domain invariants satisfied", dims


def _write_fail_report(out_dir: Path, t0: float, msg: str) -> None:
    (out_dir / "verification.json").write_text(
        json.dumps(
            {
                "ok": False,
                "passed": 0,
                "total": 10,
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "finite_gate": msg,
                "checks": [],
            },
            indent=2,
        )
        + "\n"
    )


def run_verification(out_dir: Path) -> bool:
    t0 = time.perf_counter()
    npz_path = out_dir / "results.npz"
    summary_path = out_dir / "summary.json"
    if not npz_path.exists() or not summary_path.exists():
        msg = f"Missing required output files in {out_dir}"
        print(f"[FAIL] {msg}")
        if out_dir.exists():
            _write_fail_report(out_dir, t0, msg)
        return False

    try:
        d = np.load(npz_path, allow_pickle=False)
    except Exception as exc:
        msg = f"results.npz load failed (pickle/corrupt): {exc}"
        print(f"[FAIL] GATE: {msg}")
        _write_fail_report(out_dir, t0, msg)
        return False

    if not isinstance(d, np.lib.npyio.NpzFile):
        msg = f"results.npz must be an NPZ archive (got {type(d).__name__})"
        print(f"[FAIL] GATE: {msg}")
        _write_fail_report(out_dir, t0, msg)
        return False

    results: list[tuple[str, bool, str]] = []
    ok_gate, gate_msg, dims = _validate_schema_and_domains(d)
    if not ok_gate:
        print(f"[FAIL] GATE: {gate_msg}")
        _write_fail_report(out_dir, t0, gate_msg)
        return False

    # V01: Homologous n=9 core-envelope ejecta exact mass & kinetic energy integrals (< 1e-10)
    t_test = 100.0 * YR_TO_S
    v_t = snri.ejecta_transition_velocity(E_SN_ERG, M_EJ_G, outer_index=9.0)
    r_t = v_t * t_test
    m_core, _ = quad(
        lambda x: 4.0
        * math.pi
        * (r_t**3)
        * (x**2)
        * float(snri.ejecta_core_envelope_density(x * r_t, t_test, E_SN_ERG, M_EJ_G)),
        0.0,
        1.0,
        epsrel=1e-12,
    )
    m_env, _ = quad(
        lambda x: 4.0
        * math.pi
        * (r_t**3)
        * (x**2)
        * float(snri.ejecta_core_envelope_density(x * r_t, t_test, E_SN_ERG, M_EJ_G)),
        1.0,
        np.inf,
        epsrel=1e-12,
    )
    e_core, _ = quad(
        lambda x: 2.0
        * math.pi
        * (r_t**3)
        * (v_t**2)
        * (x**4)
        * float(snri.ejecta_core_envelope_density(x * r_t, t_test, E_SN_ERG, M_EJ_G)),
        0.0,
        1.0,
        epsrel=1e-12,
    )
    e_env, _ = quad(
        lambda x: 2.0
        * math.pi
        * (r_t**3)
        * (v_t**2)
        * (x**4)
        * float(snri.ejecta_core_envelope_density(x * r_t, t_test, E_SN_ERG, M_EJ_G)),
        1.0,
        np.inf,
        epsrel=1e-12,
    )
    m_err = abs((m_core + m_env) - M_EJ_G) / M_EJ_G
    e_err = abs((e_core + e_env) - E_SN_ERG) / E_SN_ERG
    v01_ok = m_err < 1.0e-10 and e_err < 1.0e-10
    results.append(
        ("V01", v01_ok, f"n=9 ejecta exact integrals: mass_err={m_err:.2e}, energy_err={e_err:.2e}")
    )

    # V02: Truelove-McKee (1999) dual-shock transition continuity (< 1%) + Blondin t_rad
    _, t_ch = snri.tm99_scales(E_SN_ERG, M_EJ_G, RHO_ISM_G_CM3)
    t_core = 0.25 * t_ch
    t_st = 0.52 * t_ch
    _, _, r_rs_m, _ = snri.tm99_shock_state(t_core * (1.0 - 1e-6), E_SN_ERG, M_EJ_G, RHO_ISM_G_CM3)
    _, _, r_rs_p, _ = snri.tm99_shock_state(t_core * (1.0 + 1e-6), E_SN_ERG, M_EJ_G, RHO_ISM_G_CM3)
    rs_jump = abs(float(r_rs_p) - float(r_rs_m)) / float(r_rs_m)
    r_s_m, v_s_m, _, _ = snri.tm99_shock_state(t_st * (1.0 - 1e-6), E_SN_ERG, M_EJ_G, RHO_ISM_G_CM3)
    r_s_p, v_s_p, _, _ = snri.tm99_shock_state(t_st * (1.0 + 1e-6), E_SN_ERG, M_EJ_G, RHO_ISM_G_CM3)
    r_st_jump = abs(float(r_s_p) - float(r_s_m)) / float(r_s_m)
    v_st_jump = abs(float(v_s_p) - float(v_s_m)) / float(v_s_m)
    t_rad_ref = snri.blondin_radiative_time(E_SN_ERG, RHO_ISM_G_CM3) / YR_TO_S
    t_rad_err = abs(float(d["t_rad_yr"]) - t_rad_ref) / t_rad_ref
    v02_ok = (
        rs_jump < 0.01
        and r_st_jump < 1.0e-5
        and v_st_jump < 0.01
        and t_rad_err < 1.0e-10
        and abs(t_rad_ref - 98131.8) / 98131.8 < 1.0e-3
    )
    results.append(
        (
            "V02",
            v02_ok,
            f"TM99 jumps: R_rs={rs_jump:.3%}, R_snr={r_st_jump:.2e}, v_snr={v_st_jump:.3%}, "
            f"t_rad={float(d['t_rad_yr']):.1f} yr",
        )
    )

    # V03: Sedov-Taylor self-similar interior (pre-registered < 1e-5 mass/energy via Simpson)
    st_xi = np.asarray(d["st_xi"], dtype=np.float64)
    st_rho = np.asarray(d["st_rho"], dtype=np.float64)
    st_v = np.asarray(d["st_v"], dtype=np.float64)
    st_p = np.asarray(d["st_p"], dtype=np.float64)
    xi0_5 = float(d["st_xi0_5"])
    rh_err = max(
        abs(st_rho[-1] - 4.0) / 4.0,
        abs(st_v[-1] - 0.75) / 0.75,
        abs(st_p[-1] - 0.75) / 0.75,
    )
    mass_int = 3.0 * float(simpson(st_rho * (st_xi**2), x=st_xi))
    g_ad = 5.0 / 3.0
    i_tot = float(
        simpson(
            4.0 * math.pi * (st_p / (g_ad - 1.0) + 0.5 * st_rho * (st_v**2)) * (st_xi**2),
            x=st_xi,
        )
    )
    e_st_err = abs((4.0 / 25.0) * xi0_5 * i_tot - 1.0)
    tp_s, ps_r = _load_ref_curve("fig3_pressures.csv", "pressure_dyn_cm2", curve="P_snr")
    t_chk = 5500.0
    p_snr_ref = float(np.interp(t_chk, tp_s, ps_r)) if tp_s.size >= 2 else 0.0
    p_snr_mod = float(np.interp(t_chk, d["iso_t_yr"], d["iso_p_snr"]))
    p_col_err = abs(p_snr_mod - p_snr_ref) / p_snr_ref if p_snr_ref > 0.0 else float("inf")
    v03_ok = (
        rh_err < 1.0e-10 and abs(mass_int - 1.0) < 1.0e-5 and e_st_err < 1.0e-5 and p_col_err < 0.10
    )
    results.append(
        (
            "V03",
            v03_ok,
            f"Sedov-Taylor: RH_err={rh_err:.2e}, mass_err={abs(mass_int - 1.0):.2e}, "
            f"E_err={e_st_err:.2e}, P_snr(5.5kyr) err={p_col_err:.2%}",
        )
    )

    # V04: Uncooled Chevalier early limit + exact Appendix B Eqs. (B3-B4) integral (< 1e-12)
    slope = float(d["uncooled_slope"])
    amp_err = float(d["uncooled_amp_rel_err"])
    x_b = 0.2
    t_b = x_b * TAU_SD_S
    e_appb = tsb.initial_adiabatic_bubble_energy(t_b, EDOT0_ERG_S, TAU_SD_S, BRAKING_INDEX)
    y_b = (BRAKING_INDEX + 1.0) / (BRAKING_INDEX - 1.0)
    eps_exact, _ = quad(lambda s: x_b * s * ((1.0 + x_b * s) ** (-y_b)), 0.0, 1.0, epsrel=1e-13)
    appb_err = abs(e_appb - EDOT0_ERG_S * TAU_SD_S * eps_exact) / (
        EDOT0_ERG_S * TAU_SD_S * eps_exact
    )
    v04_ok = abs(slope - 1.2) < 0.01 and amp_err < 0.03 and appb_err < 1.0e-12
    results.append(
        (
            "V04",
            v04_ok,
            f"Chevalier early limit: slope={slope:.5f}, amp_err={amp_err:.3%}, "
            f"AppB integral={appb_err:.2e}",
        )
    )

    # V05: Pre-collision exact core mass (< 1e-3 pre-registered) & Fig. 5 collision/plateau match
    t_iso = np.asarray(d["iso_t_yr"], dtype=np.float64)
    r_iso = np.asarray(d["iso_r_pwn_pc"], dtype=np.float64)
    m_iso = np.asarray(d["iso_m_sw_msun"], dtype=np.float64)
    t_col = float(d["iso_t_col_yr"])
    pre_mask = (t_iso >= 10.0) & (t_iso <= 0.90 * t_col)
    if np.any(pre_mask):
        m_exact_pre = np.array(
            [
                float(
                    snri.ejecta_core_envelope_enclosed_mass(
                        r_iso[i] * PC_TO_CM, t_iso[i] * YR_TO_S, E_SN_ERG, M_EJ_G
                    )
                )
                / M_SUN_G
                for i in np.where(pre_mask)[0]
            ]
        )
        core_mass_err = float(np.max(np.abs(m_iso[pre_mask] - m_exact_pre) / m_exact_pre))
    else:
        core_mass_err = float("inf")
    tm5, mm5 = _load_ref_curve("fig5_mswpwn.csv", "m_sw_msun")
    m_col_ref = float(np.interp(4142.7, tm5, mm5)) if tm5.size >= 2 else 0.0
    m_col_mod = float(np.interp(4142.7, t_iso, m_iso))
    m_col_err = abs(m_col_mod - m_col_ref) / m_col_ref if m_col_ref > 0.0 else float("inf")
    m_plat_ref = float(np.interp(10000.0, tm5, mm5)) if tm5.size >= 2 else 0.0
    m_plat_pap = float(np.interp(10000.0, d["paper_t_yr"], d["paper_m_sw_msun"]))
    m_plat_err = abs(m_plat_pap - m_plat_ref) / m_plat_ref if m_plat_ref > 0.0 else float("inf")
    # Swept shell mass must be monotonically non-decreasing and bounded by total ejecta (8 Msun)
    m_mono_ok = True
    for pref in ("iso", "paper"):
        msw_a = np.asarray(d[f"{pref}_m_sw_msun"], dtype=np.float64)
        if np.any(np.diff(msw_a) < -1.0e-10) or float(np.max(msw_a)) > 8.0:
            m_mono_ok = False
    v05_ok = core_mass_err < 1.0e-3 and m_col_err < 0.10 and m_plat_err < 0.10 and m_mono_ok
    results.append(
        (
            "V05",
            v05_ok,
            f"Swept mass: pre-col exact err={core_mass_err:.2e}, col(4.1kyr) err={m_col_err:.2%}, "
            f"paper plateau(10kyr)={m_plat_pap:.2f} vs {m_plat_ref:.2f} Msun ({m_plat_err:.2%}), "
            f"mono<=8Msun={m_mono_ok}",
        )
    )

    # V06: Independent momentum reconstruction, ALL-phase dR/dt == v_pwn (no self-masking!), & r_ts
    mom_ok = True
    kin_errs = []
    rts_errs = []
    mom_rebuilt = {}
    for pref in ("iso", "paper"):
        m_g = np.asarray(d[f"{pref}_m_sw_msun"], dtype=np.float64) * M_SUN_G
        v_c = np.asarray(d[f"{pref}_v_pwn_km_s"], dtype=np.float64) * 1.0e5
        r_c = np.asarray(d[f"{pref}_r_pwn_pc"], dtype=np.float64) * PC_TO_CM
        t_y = np.asarray(d[f"{pref}_t_yr"], dtype=np.float64)
        t_c = t_y * YR_TO_S
        mom_final = float(m_g[-1] * v_c[-1])
        mom_scale = float(np.max(m_g * np.abs(v_c)))
        if mom_scale <= 0.0:
            mom_ok = False
            mom_rebuilt[pref] = float("inf")
            continue
        rebuilt = (
            abs((mom_final - float(d[f"{pref}_mom_init"])) - float(d[f"{pref}_mom_impulse_cum"]))
            / mom_scale
        )
        mom_rebuilt[pref] = rebuilt
        if abs(rebuilt - float(d[f"{pref}_mom_resid"])) > 1.0e-10 or rebuilt >= 5.0e-3:
            mom_ok = False
        # Independent dR/dt == 0.5*(v_i + v_{i-1}) using symmetric denominator max(|dR/dt|, |v|, v0)
        # so zeroing v_pwn over ANY compression/re-expansion interval can never hide from the check!
        dr_dt = np.diff(r_c) / np.diff(t_c)
        v_mid_arr = 0.5 * (v_c[:-1] + v_c[1:])
        t_mid_y = 0.5 * (t_y[:-1] + t_y[1:])
        denom_v = np.maximum(np.maximum(np.abs(dr_dt), np.abs(v_mid_arr)), 5.0e6)
        rel_v_all = np.abs(dr_dt - v_mid_arr) / denom_v
        # Reject any contiguous run of > 4 steps with > 15% error anywhere in [50, 95000] yr
        in_span = (t_mid_y >= 50.0) & (t_mid_y <= 95000.0)
        bad_v = (rel_v_all > 0.15) & in_span
        run_len = 0
        max_run = 0
        for bv in bad_v:
            run_len = (run_len + 1) if bv else 0
            if run_len > max_run:
                max_run = run_len
        if max_run > 4:
            mom_ok = False
        phase_windows = (
            (50.0, 4000.0),
            (6000.0, 25000.0),
            (25000.0, 60000.0),
            (60000.0, 95000.0),
        )
        for t_lo, t_hi in phase_windows:
            pm = (t_mid_y >= t_lo) & (t_mid_y <= t_hi)
            if int(np.sum(pm)) < 5:
                mom_ok = False
                continue
            p95_err = float(np.percentile(rel_v_all[pm], 95))
            kin_errs.append(p95_err)
            if p95_err > 0.05:
                mom_ok = False
        # Independent r_ts check across ALL valid psr_in epochs away from stripping transitions
        # (covers 10 yr..t_strip1 including 12.5-16 kyr, plus full re-entry window!)
        psr_in_a = np.asarray(d[f"{pref}_psr_in"], dtype=np.float64)
        l_psr_a = np.asarray(d[f"{pref}_l_psr"], dtype=np.float64)
        p_pwn_a = np.asarray(d[f"{pref}_p_pwn"], dtype=np.float64)
        r_ts_a = np.asarray(d[f"{pref}_r_ts_pc"], dtype=np.float64)
        tc_v6 = float(d[f"{pref}_t_col_yr"])
        rp_v6 = np.asarray(d[f"{pref}_r_pwn_pc"], dtype=np.float64)
        rs_v6 = np.asarray(d[f"{pref}_r_psr_pc"], dtype=np.float64)
        deep_in_v6 = (t_y >= 10.0) & (
            (t_y < 0.95 * tc_v6) | ((t_y > 1.05 * tc_v6) & (rs_v6 < 0.95 * rp_v6))
        )
        in_m = deep_in_v6 & (psr_in_a > 0.5) & (l_psr_a > 0.0)
        if int(np.sum(in_m)) < 20:
            mom_ok = False
        else:
            r_ts_exp = np.sqrt(l_psr_a[in_m] / (4.0 * math.pi * C_CGS * p_pwn_a[in_m])) / PC_TO_CM
            r_ts_err = float(np.max(np.abs(r_ts_a[in_m] - r_ts_exp) / r_ts_exp))
            rts_errs.append(r_ts_err)
            if r_ts_err > 0.03:
                mom_ok = False
        out_m = psr_in_a < 0.5
        if np.any(out_m) and float(np.max(r_ts_a[out_m])) > 0.0:
            mom_ok = False
    v06_ok = mom_ok
    results.append(
        (
            "V06",
            v06_ok,
            f"Momentum rebuilt: iso={mom_rebuilt.get('iso', float('inf')):.2e}, "
            f"paper={mom_rebuilt.get('paper', float('inf')):.2e}, "
            f"all-phase dR/dt p95={max(kin_errs) if kin_errs else float('inf'):.2%}, "
            f"r_ts max={max(rts_errs) if rts_errs else float('inf'):.2%}",
        )
    )

    # V07: Independent B/sigma/P_iso/P_paper, ALL power channel re-integrals + point checks, & RT
    eos_max_err = 0.0
    ledger_match_err = 0.0
    power_int_err = 0.0
    rt_ok = True
    for pref, closure_fac in (("iso", 1.0 / 3.0), ("paper", 1.0)):
        t_y_p = np.asarray(d[f"{pref}_t_yr"], dtype=np.float64)
        t_s_p = t_y_p * YR_TO_S
        dt_p = np.diff(t_s_p)
        r_c = np.asarray(d[f"{pref}_r_pwn_pc"], dtype=np.float64) * PC_TO_CM
        vol = (4.0 * math.pi / 3.0) * (r_c**3)
        ee = np.asarray(d[f"{pref}_e_pwn_e"], dtype=np.float64)
        eb = np.asarray(d[f"{pref}_e_pwn_b"], dtype=np.float64)
        b_rec = np.sqrt(8.0 * math.pi * eb / vol) * 1.0e6
        sig_rec = eb / ee
        p_rec = ee / (3.0 * vol) + closure_fac * (eb / vol)
        eos_max_err = max(
            eos_max_err,
            float(np.max(np.abs(b_rec - d[f"{pref}_b_pwn_ug"]) / b_rec)),
            float(np.max(np.abs(sig_rec - d[f"{pref}_sigma"]) / sig_rec)),
            float(np.max(np.abs(p_rec - d[f"{pref}_p_pwn"]) / p_rec)),
        )
        # Re-integrate ALL instantaneous power arrays (l_psr, l_syn, l_ic, l_ad) against ledgers
        e_inj = float(d[f"{pref}_e_inj_cum"])
        l_psr_a = np.asarray(d[f"{pref}_l_psr"], dtype=np.float64)
        l_syn_a = np.asarray(d[f"{pref}_l_syn"], dtype=np.float64)
        l_ic_a = np.asarray(d[f"{pref}_l_ic"], dtype=np.float64)
        l_ad_a = np.asarray(d[f"{pref}_l_ad"], dtype=np.float64)
        l_psr_int = float(np.sum(l_psr_a[1:] * dt_p))
        l_syn_int = float(np.sum(l_syn_a[1:] * dt_p))
        l_ic_int = float(np.sum(l_ic_a[1:] * dt_p))
        l_ad_int = float(np.sum(l_ad_a[1:] * dt_p))
        e_syn_c = float(d[f"{pref}_e_rad_syn_cum"])
        e_ic_c = float(d[f"{pref}_e_rad_ic_cum"])
        w_ad_c = float(d[f"{pref}_w_ad_e_cum"]) + float(d[f"{pref}_w_ad_b_cum"])
        edot_p = tsb.pulsar_spindown_luminosity(t_s_p, EDOT0_ERG_S, TAU_SD_S, BRAKING_INDEX)
        e_inj_ref = float(np.trapezoid(edot_p * d[f"{pref}_psr_in"], t_s_p))
        # Pointwise l_psr check across ALL epochs (including post-reentry > 30 kyr!)
        tc_p = float(d[f"{pref}_t_col_yr"])
        rp_p = np.asarray(d[f"{pref}_r_pwn_pc"], dtype=np.float64)
        rs_p = np.asarray(d[f"{pref}_r_psr_pc"], dtype=np.float64)
        deep_in_p = (t_y_p >= 10.0) & (
            (t_y_p < 0.95 * tc_p) | ((t_y_p > 1.05 * tc_p) & (rs_p < 0.95 * rp_p))
        )
        deep_out_p = (t_y_p > 1.05 * tc_p) & (rs_p > 1.05 * rp_p)
        l_psr_pt_err = (
            float(np.max(np.abs(l_psr_a[deep_in_p] - edot_p[deep_in_p]) / edot_p[deep_in_p]))
            if np.any(deep_in_p)
            else float("inf")
        )
        if np.any(deep_out_p) and float(np.max(l_psr_a[deep_out_p])) > 0.0:
            l_psr_pt_err = float("inf")
        if not bool(np.all(l_syn_a[1:] > 0.0)) or not bool(np.all(l_ic_a[1:] > 0.0)):
            power_int_err = float("inf")
        power_int_err = max(
            power_int_err,
            l_psr_pt_err,
            abs(l_psr_int - e_inj) / e_inj,
            abs(e_inj_ref - e_inj) / e_inj,
            abs(l_syn_int - e_syn_c) / e_syn_c,
            abs(l_ic_int - e_ic_c) / e_ic_c,
            abs(l_ad_int - w_ad_c) / max(abs(w_ad_c), 1.0e30),
        )
        # Independent RT penetration depth check across ALL 3 independent growth phases:
        # early expansion (1-4 kyr), 1st bounce/re-expansion (12-30 kyr), and 2nd bounce (30-95 kyr)
        v_p_cm_s = np.asarray(d[f"{pref}_v_pwn_km_s"], dtype=np.float64) * 1.0e5
        a_rec = np.gradient(v_p_cm_s, t_s_p)
        h_rt_rec = tsb.rt_penetration_depth(t_s_p, a_rec, atwood=1.0, alpha_b=0.061) / PC_TO_CM
        h_rt_sav = np.asarray(d[f"{pref}_h_rt_pc"], dtype=np.float64)
        for w_rt, min_h, tol_h in (
            ((t_y_p >= 1000.0) & (t_y_p <= 4000.0), 0.05, 0.05),
            ((t_y_p >= 12000.0) & (t_y_p <= 30000.0), 0.20, 0.15),
            ((t_y_p >= 30000.0) & (t_y_p <= 98000.0), 0.10, 0.25),
        ):
            if not np.any(w_rt) or float(np.max(h_rt_sav[w_rt])) < min_h:
                rt_ok = False
            else:
                rt_rel = abs(float(np.max(h_rt_rec[w_rt])) - float(np.max(h_rt_sav[w_rt]))) / (
                    max(float(np.max(h_rt_rec[w_rt])), 1.0e-12)
                )
                if rt_rel > tol_h:
                    rt_ok = False

        # Recompute energy residuals directly from raw cumulative budget scalars
        de_tot = float((ee[-1] + eb[-1]) - (ee[0] + eb[0]))
        e_int_rec = abs(de_tot - (e_inj - w_ad_c - e_syn_c - e_ic_c)) / e_inj
        e_mech_rec = (
            abs(de_tot - (e_inj - float(d[f"{pref}_w_pdv_tot_cum"]) - e_syn_c - e_ic_c)) / e_inj
        )
        ledger_match_err = max(
            ledger_match_err,
            abs(e_int_rec - float(d[f"{pref}_e_int_resid"])),
            abs(e_mech_rec - float(d[f"{pref}_e_mech_resid"])),
        )

    iso_e_int = float(d["iso_e_int_resid"])
    iso_e_mech = float(d["iso_e_mech_resid"])
    pap_e_int = float(d["paper_e_int_resid"])
    pap_e_mech = float(d["paper_e_mech_resid"])
    c8r_mech = float(d["cross_8pi_rel_e_mech_resid"])
    c24s_mech = float(d["cross_24pi_stat_e_mech_resid"])
    v07_ok = (
        eos_max_err < 1.0e-11
        and ledger_match_err < 1.0e-11
        and power_int_err < 0.02
        and rt_ok
        and iso_e_int < 1.0e-4
        and pap_e_int < 1.0e-4
        and iso_e_mech < 1.0e-2
        and c24s_mech < 1.0e-2
        and 2.0 * iso_e_mech < pap_e_mech < 0.02
        and 3.0 * iso_e_mech < c8r_mech < 0.02
        and pap_e_mech > 3.0 * c24s_mech
    )
    results.append(
        (
            "V07",
            v07_ok,
            f"EOS={eos_max_err:.1e}, pwr_int={power_int_err:.2%}, RT={rt_ok}, "
            f"iso_int={iso_e_int:.1e}, iso_mech={iso_e_mech:.2e}, "
            f"8pi/24pi=(main {pap_e_mech / max(iso_e_mech, 1e-30):.1f}x, "
            f"rel {c8r_mech / max(iso_e_mech, 1e-30):.1f}x, "
            f"stat {pap_e_mech / max(c24s_mech, 1e-30):.1f}x)",
        )
    )

    # V08: Independent BG KN oracle, exact 0th-moment particle number conservation (R2-H2),
    # ALL 7 bands on BOTH iso & paper, spectral indices, and multi-epoch bolometric closure (R2-H3)
    n0_inj, _ = lb.power_law_injection_norm(EDOT0_ERG_S, E_E_MIN_ERG, E_E_MAX_ERG, GAMMA_E)
    e_check_inj, _ = quad(
        lambda u: n0_inj * math.exp((2.0 - GAMMA_E) * u),
        math.log(E_E_MIN_ERG),
        math.log(E_E_MAX_ERG),
        epsrel=1e-13,
    )
    inj_err = abs(e_check_inj - EDOT0_ERG_S) / EDOT0_ERG_S
    e_centers = np.asarray(d["e_centers_erg"], dtype=np.float64)
    f_kn = np.asarray(d["f_kn_grid"], dtype=np.float64)

    # Standalone Blumenthal & Gould (1970) Eq. (2.48) KN oracle (zero production toolkit calls!)
    k_b_cgs = 1.380649e-16
    m_e_c2_cgs = 9.1093837015e-28 * (C_CGS**2)
    u_cmb_bb = (8.0 * (math.pi**5) / 15.0) * ((k_b_cgs * T_CMB_K) ** 4) / ((H_ERG_S * C_CGS) ** 3)
    q_gl_x, q_gl_w = np.polynomial.legendre.leggauss(48)
    q_pts = 0.5 * (1.0 + q_gl_x)
    q_wts = 0.5 * q_gl_w
    x_bb = np.geomspace(1.0e-3, 30.0, 96)
    eps_bb = x_bb * k_b_cgs * T_CMB_K
    n_bb = (8.0 * math.pi / ((H_ERG_S * C_CGS) ** 3)) * (eps_bb * eps_bb) / np.expm1(x_bb)
    kn_oracle_err = 0.0
    for e_anc in (1.0 * GEV_TO_ERG, 1.0e4 * GEV_TO_ERG, 5.0e5 * GEV_TO_ERG):
        idx_a = int(np.argmin(np.abs(e_centers - e_anc)))
        gam_e = float(e_centers[idx_a]) / m_e_c2_cgs
        gam_eps = (4.0 * eps_bb[:, None] * gam_e) / m_e_c2_cgs
        gq = gam_eps * q_pts[None, :]
        f_bg = (
            2.0 * q_pts[None, :] * np.log(q_pts[None, :])
            + (1.0 + 2.0 * q_pts[None, :]) * (1.0 - q_pts[None, :])
            + 0.5 * (gq * gq) * (1.0 - q_pts[None, :]) / (1.0 + gq)
        )
        inner = np.sum((q_pts[None, :] * f_bg / ((1.0 + gq) ** 3)) * q_wts[None, :], axis=1)
        f_kn_oracle = (9.0 / u_cmb_bb) * float(np.trapezoid(eps_bb * n_bb * inner, eps_bb))
        kn_oracle_err = max(kn_oracle_err, abs(float(f_kn[idx_a]) - f_kn_oracle))
    rel_kn = f_kn[e_centers >= 100.0e3 * KEV_TO_ERG]
    kn_mono = rel_kn.size >= 5 and bool(np.all(np.diff(rel_kn) <= 1.0e-5))

    # Pure adiabatic conservation check via toolkit
    pkt_e0 = np.geomspace(1.0e-5, 1.0e2, 40)
    pkt_n0 = np.ones_like(pkt_e0) * 1.0e40
    ad_out = lb.evolve_lagrangian_packets(pkt_e0, pkt_n0, 1.0e18, 2.0e18, 0.0, 1.0e9)
    ad_err = abs(float(ad_out["e_tot_erg"]) - 0.5 * float(np.sum(pkt_n0 * pkt_e0))) / (
        0.5 * float(np.sum(pkt_n0 * pkt_e0))
    )

    sed_t = np.asarray(d["sed_t_yr"], dtype=np.float64)
    nu_grid = np.asarray(d["nu_grid_hz"], dtype=np.float64)
    sed_n_e = np.asarray(d["sed_n_e"], dtype=np.float64)
    sed_syn = np.asarray(d["sed_syn"], dtype=np.float64)
    sed_ic = np.asarray(d["sed_ic"], dtype=np.float64)
    sed_mono = np.asarray(d["sed_syn_mono"], dtype=np.float64)
    pap_syn = np.asarray(d["paper_sed_syn"], dtype=np.float64)
    pap_ic = np.asarray(d["paper_sed_ic"], dtype=np.float64)

    # Independent 0th-moment particle number conservation check at 10, 90, 950, 4400 yr (R2-H2)
    n_per_erg_exact = (
        ((2.0 - GAMMA_E) / (GAMMA_E - 1.0))
        * (E_E_MIN_ERG ** (1.0 - GAMMA_E) - E_E_MAX_ERG ** (1.0 - GAMMA_E))
        / (E_E_MAX_ERG ** (2.0 - GAMMA_E) - E_E_MIN_ERG ** (2.0 - GAMMA_E))
    )
    t0_s = float(t_iso[0]) * YR_TO_S
    e_init_ref = tsb.initial_adiabatic_bubble_energy(t0_s, EDOT0_ERG_S, TAU_SD_S, BRAKING_INDEX)
    n_init_exact = ETA_E * e_init_ref * n_per_erg_exact
    num_cons_err = max(
        abs(float(d["iso_n_init_e"]) - n_init_exact) / n_init_exact,
        abs(float(d["paper_n_init_e"]) - n_init_exact) / n_init_exact,
    )
    for tq in (10.0, 90.0, 950.0, 4400.0):
        k = int(np.argmin(np.abs(sed_t - tq)))
        tk_s = float(sed_t[k]) * YR_TO_S
        e_inj_tk = tsb.pulsar_spindown_energy_integral(
            t0_s, tk_s, EDOT0_ERG_S, TAU_SD_S, BRAKING_INDEX
        )
        n_exp_k = n_init_exact + ETA_E * e_inj_tk * n_per_erg_exact
        n_got_k = float(np.sum(sed_n_e[k]))
        num_cons_err = max(num_cons_err, abs(n_got_k - n_exp_k) / n_exp_k)

    # Independent sub-relativistic (E < m_e c^2) fraction recomputation across ALL snapshots
    sub_mask_v = e_centers < m_e_c2_cgs
    n_tot_v = np.maximum(np.sum(sed_n_e, axis=1), 1.0e-300)
    e_tot_v = np.maximum(np.sum(sed_n_e * e_centers[None, :], axis=1), 1.0e-300)
    sub_n_rec = float(np.max(np.sum(sed_n_e[:, sub_mask_v], axis=1) / n_tot_v))
    sub_e_rec = float(
        np.max(np.sum(sed_n_e[:, sub_mask_v] * e_centers[None, sub_mask_v], axis=1) / e_tot_v)
    )
    subrel_err = max(
        abs(sub_n_rec - float(d["subrel_num_frac_max"])),
        abs(sub_e_rec - float(d["subrel_energy_frac_max"])),
    )

    # Independent Eq. (20) monochromatic synchrotron reconstruction across ALL snapshots!
    e_edges_v = np.asarray(d["e_edges_erg"], dtype=np.float64)
    m_e_g_cgs = 9.1093837015e-28
    e_esu_cgs = 4.803204712570263e-10
    sig_t_cgs = 6.6524587321e-25
    syn_pref = (4.0 / 3.0) * sig_t_cgs * C_CGS / (8.0 * math.pi * (m_e_c2_cgs**2))
    nu_crit_pref = (
        (3.0 * e_esu_cgs) / (4.0 * math.pi * (m_e_g_cgs**3) * (C_CGS**5)) * math.sqrt(2.0 / 3.0)
    )
    mono_rec_err = 0.0
    rel_e_v = e_centers >= m_e_c2_cgs
    for k in range(sed_t.size):
        idx_k = int(np.argmin(np.abs(t_iso - sed_t[k])))
        b_k = float(d["iso_b_pwn_ug"][idx_k]) * 1.0e-6
        nu_ed_k = nu_crit_pref * b_k * (e_edges_v**2)
        dln_nu_k = np.log(nu_ed_k[1:] / nu_ed_k[:-1])
        bin_pw_k = np.where(rel_e_v, sed_n_e[k], 0.0) * syn_pref * (b_k**2) * (e_centers**2)
        nu_lnu_bin_k = bin_pw_k / dln_nu_k
        ix_k = np.searchsorted(nu_ed_k, nu_grid, side="right") - 1
        in_b_k = (ix_k >= 0) & (ix_k < e_centers.size)
        mono_exp_k = np.zeros_like(nu_grid)
        mono_exp_k[in_b_k] = nu_lnu_bin_k[ix_k[in_b_k]]
        scale_m = max(float(np.max(mono_exp_k)), 1.0e20)
        mono_rec_err = max(mono_rec_err, float(np.max(np.abs(sed_mono[k] - mono_exp_k))) / scale_m)

    # Full 7-band reconstruction on BOTH iso & paper + ALL spectral indices + sed_n_e energy moments
    nu_radio_fit = np.array([1.4e9, 4.8e9, 8.5e9])
    nu_x05_fit = np.geomspace(0.5 * KEV_TO_ERG / H_ERG_S, 10.0 * KEV_TO_ERG / H_ERG_S, 8)
    nu_x2_fit = np.geomspace(2.0 * KEV_TO_ERG / H_ERG_S, 10.0 * KEV_TO_ERG / H_ERG_S, 6)
    moment_err = 0.0
    band_err = 0.0
    idx_err = 0.0
    for k in range(sed_t.size):
        idx_k = int(np.argmin(np.abs(t_iso - sed_t[k])))
        e_mom = float(np.sum(sed_n_e[k] * e_centers))
        e_ref_k = float(d["iso_e_pwn_e"][idx_k])
        moment_err = max(moment_err, abs(e_mom - e_ref_k) / e_ref_k)
        tot_k = sed_syn[k] + sed_ic[k]
        tot_p = pap_syn[k] + pap_ic[k]
        for bname in BAND_NAMES:
            nlo, nhi = BAND_DEFS[bname]
            l_rec = lb.band_luminosity(nu_grid, tot_k, nlo, nhi)
            l_sav = float(d[f"lum_{bname}"][k])
            band_err = max(band_err, abs(l_rec - l_sav) / max(l_rec, 1.0e20))
            lp_rec = lb.band_luminosity(nu_grid, tot_p, nlo, nhi)
            lp_sav = float(d[f"paper_lum_{bname}"][k])
            band_err = max(band_err, abs(lp_rec - lp_sav) / max(lp_rec, 1.0e20))
        # Standalone spectral-index recomputation via np.polyfit on tot_k
        for s_nu, key_s, is_gamma in (
            (nu_radio_fit, "alpha_radio", False),
            (nu_x05_fit, "gamma_05_10", True),
            (nu_x2_fit, "gamma_2_10", True),
        ):
            l_nu_s = np.interp(np.log(s_nu), np.log(nu_grid), tot_k / nu_grid)
            if np.all(l_nu_s > 0.0):
                slp = float(np.polyfit(np.log10(s_nu), np.log10(l_nu_s), 1)[0])
                exp_idx = (1.0 - slp) if is_gamma else slp
            else:
                exp_idx = 0.0
            idx_err = max(idx_err, abs(exp_idx - float(d[key_s][k])))

    # Multi-epoch bolometric SED closure on BOTH iso & paper (10, 90, 950, 4400 yr)
    bol_syn_max = 0.0
    bol_mono_max = 0.0
    bol_ic_max = 0.0
    for tq in (10.0, 90.0, 950.0, 4400.0):
        k = int(np.argmin(np.abs(sed_t - tq)))
        idx_k = int(np.argmin(np.abs(t_iso - sed_t[k])))
        l_syn_b = lb.band_luminosity(nu_grid, sed_syn[k], float(nu_grid[0]), float(nu_grid[-1]))
        l_mono_b = lb.band_luminosity(nu_grid, sed_mono[k], float(nu_grid[0]), float(nu_grid[-1]))
        l_ic_b = lb.band_luminosity(nu_grid, sed_ic[k], float(nu_grid[0]), float(nu_grid[-1]))
        lp_syn_b = lb.band_luminosity(nu_grid, pap_syn[k], float(nu_grid[0]), float(nu_grid[-1]))
        lp_ic_b = lb.band_luminosity(nu_grid, pap_ic[k], float(nu_grid[0]), float(nu_grid[-1]))
        l_syn_ref = float(d["iso_l_syn"][idx_k])
        l_ic_ref = float(d["iso_l_ic"][idx_k])
        lp_syn_ref = float(d["paper_l_syn"][idx_k])
        lp_ic_ref = float(d["paper_l_ic"][idx_k])
        bol_syn_max = max(
            bol_syn_max,
            abs(l_syn_b - l_syn_ref) / max(l_syn_ref, 1.0e20),
            abs(lp_syn_b - lp_syn_ref) / max(lp_syn_ref, 1.0e20),
        )
        bol_mono_max = max(bol_mono_max, abs(l_mono_b - l_syn_ref) / max(l_syn_ref, 1.0e20))
        bol_ic_max = max(
            bol_ic_max,
            abs(l_ic_b - l_ic_ref) / max(l_ic_ref, 1.0e20),
            abs(lp_ic_b - lp_ic_ref) / max(lp_ic_ref, 1.0e20),
        )

    # Late-phase bolometric SED closure (35 kyr re-expansion, 75 kyr late phase) on BOTH branches
    # so scaling down late l_syn or l_ic (> 25 kyr) cannot hide behind the dominant early integral!
    late_bol_err = 0.0
    for tq_l in (35000.0, 75000.0):
        k_l = int(np.argmin(np.abs(sed_t - tq_l)))
        idx_l = int(np.argmin(np.abs(t_iso - sed_t[k_l])))
        ls_iso = lb.band_luminosity(nu_grid, sed_syn[k_l], float(nu_grid[0]), float(nu_grid[-1]))
        ls_pap = lb.band_luminosity(nu_grid, pap_syn[k_l], float(nu_grid[0]), float(nu_grid[-1]))
        li_iso = lb.band_luminosity(nu_grid, sed_ic[k_l], float(nu_grid[0]), float(nu_grid[-1]))
        li_pap = lb.band_luminosity(nu_grid, pap_ic[k_l], float(nu_grid[0]), float(nu_grid[-1]))
        for l_sed_v, l_ref_v in (
            (ls_iso, float(d["iso_l_syn"][idx_l])),
            (ls_pap, float(d["paper_l_syn"][idx_l])),
            (li_iso, float(d["iso_l_ic"][idx_l])),
            (li_pap, float(d["paper_l_ic"][idx_l])),
        ):
            late_bol_err = max(late_bol_err, abs(l_sed_v - l_ref_v) / max(l_sed_v, l_ref_v, 1.0e20))

    paper_radio_pos = bool(np.all(np.asarray(d["paper_lum_radio"], dtype=np.float64) > 0.0))
    v08_ok = (
        inj_err < 1.0e-12
        and kn_oracle_err < 1.0e-2
        and kn_mono
        and ad_err < 1.0e-12
        and num_cons_err < 1.0e-6
        and subrel_err < 1.0e-11
        and mono_rec_err < 1.0e-5
        and moment_err < 1.0e-4
        and band_err < 1.0e-10
        and idx_err < 1.0e-10
        and bol_syn_max < 0.05
        and bol_mono_max < 0.08
        and bol_ic_max < 0.10
        and late_bol_err < 0.20
        and paper_radio_pos
        and float(d["iso_e_below_frac"]) < 1.0e-3
        and float(d["paper_e_below_frac"]) < 1.0e-3
    )
    results.append(
        (
            "V08",
            v08_ok,
            f"Lepton/SED: inj={inj_err:.1e}, BG_KN={kn_oracle_err:.2e}, N_cons={num_cons_err:.2e}, "
            f"E_mom={moment_err:.1e}, 7band={band_err:.1e}, idx={idx_err:.1e}, "
            f"bol=(syn {bol_syn_max:.2%}, mono {bol_mono_max:.2%}, IC {bol_ic_max:.2%})",
        )
    )

    # V09: 4-phase milestones vs digitized Figs. 2/3/8 (including P_max < 25%!), independent
    # psr_in & extrema consistency, exact Chevalier (2005) Eq. (46) check & 2x2 causal ordering
    tr2, rr2 = _load_ref_curve("fig2_radii.csv", "radius_pc", curve="R_pwn")
    tb8, bb8 = _load_ref_curve("fig8_bpwn.csv", "b_pwn_ug")
    tp3, pp3 = _load_ref_curve("fig3_pressures.csv", "pressure_dyn_cm2", curve="P_pwn")
    w_ref_c = (tr2 >= 15000.0) & (tr2 <= 25000.0)
    w_ref_re = (tr2 >= 30000.0) & (tr2 <= 70000.0)
    w_ref_b = (tb8 >= 15000.0) & (tb8 <= 25000.0)
    w_ref_p = (tp3 >= 15000.0) & (tp3 <= 25000.0)
    if not (np.any(w_ref_c) and np.any(w_ref_re) and np.any(w_ref_b) and np.any(w_ref_p)):
        results.append(("V09", False, "empty reference comparison window"))
        v09_ok = False
    else:
        idx_ref_c = int(np.where(w_ref_c)[0][int(np.argmin(rr2[w_ref_c]))])
        t_comp_ref = float(tr2[idx_ref_c])
        r_min_ref = float(rr2[idx_ref_c])
        r_re_ref = float(np.max(rr2[w_ref_re]))
        b_max_ref = float(np.max(bb8[w_ref_b]))
        p_max_ref = float(np.max(pp3[w_ref_p]))

        t_col_err = abs(float(d["iso_t_col_yr"]) - 4500.0) / 4500.0
        t_comp_err = abs(float(d["paper_t_comp1_yr"]) - t_comp_ref) / t_comp_ref
        r_min_err = abs(float(d["paper_r_min1_pc"]) - r_min_ref) / r_min_ref
        b_max_err = abs(float(d["paper_b_max1_ug"]) - b_max_ref) / b_max_ref
        p_max_err = abs(float(d["paper_p_max1"]) - p_max_ref) / p_max_ref
        r_re_err = abs(float(d["paper_r_reexp_pc"]) - r_re_ref) / r_re_ref

        # Independent consistency between scalar extrema & time-series arrays + psr_in mask (R2-M1)
        ts_consistency_ok = True
        for pref in ("iso", "paper"):
            tt = np.asarray(d[f"{pref}_t_yr"], dtype=np.float64)
            w_c1 = (tt >= 10000.0) & (tt <= 35000.0)
            if not np.any(w_c1):
                ts_consistency_ok = False
                continue
            p_arr_max = float(np.max(d[f"{pref}_p_pwn"][w_c1]))
            b_arr_max = float(np.max(d[f"{pref}_b_pwn_ug"][w_c1]))
            r_arr_min = float(np.min(d[f"{pref}_r_pwn_pc"][w_c1]))
            if not (0.99 * p_arr_max <= float(d[f"{pref}_p_max1"]) <= 1.25 * p_arr_max):
                ts_consistency_ok = False
            if not (0.99 * b_arr_max <= float(d[f"{pref}_b_max1_ug"]) <= 1.25 * b_arr_max):
                ts_consistency_ok = False
            if not (0.80 * r_arr_min <= float(d[f"{pref}_r_min1_pc"]) <= 1.01 * r_arr_min):
                ts_consistency_ok = False
            # Verify psr_in mask matches geometry away from transition points (> 5% margin)
            tc = float(d[f"{pref}_t_col_yr"])
            rp = np.asarray(d[f"{pref}_r_pwn_pc"], dtype=np.float64)
            rs = np.asarray(d[f"{pref}_r_psr_pc"], dtype=np.float64)
            pm = np.asarray(d[f"{pref}_psr_in"], dtype=np.float64)
            deep_in = (tt < 0.95 * tc) | ((tt > 1.05 * tc) & (rs < 0.95 * rp))
            deep_out = (tt > 1.05 * tc) & (rs > 1.05 * rp)
            if not (np.all(pm[deep_in] == 1.0) and np.all(pm[deep_out] == 0.0)):
                ts_consistency_ok = False

        def _ordered_events(pref: str) -> bool:
            vals = [
                float(d[f"{pref}_t_col_yr"]),
                float(d[f"{pref}_t_strip1_yr"]),
                float(d[f"{pref}_t_comp1_yr"]),
                float(d[f"{pref}_t_reenter_yr"]),
                float(d[f"{pref}_t_reexp_yr"]),
                float(d[f"{pref}_t_strip2_yr"]),
                float(d["t_rad_yr"]),
            ]
            return all(vals[j] > 0.0 for j in range(len(vals))) and all(
                vals[j] < vals[j + 1] for j in range(len(vals) - 1)
            )

        seq_ok = _ordered_events("iso") and _ordered_events("paper")

        # Standalone Chevalier (2005) Eq. (46) oracle across ALL snapshots (R3-H1 + R3-M2 safe!)
        s_rad = np.array([1.4e9, 4.8e9, 8.5e9])
        s_x05 = np.geomspace(0.5 * KEV_TO_ERG / H_ERG_S, 10.0 * KEV_TO_ERG / H_ERG_S, 8)
        chev_e_err = 0.0
        chev_b_err = 0.0
        chev_all_ok = True
        k_crab = int(np.argmin(np.abs(sed_t - 950.0)))
        idx_crab = int(np.argmin(np.abs(t_iso - sed_t[k_crab])))
        crab_valid_chev = False
        for k_c in range(sed_t.size):
            tot_c = sed_syn[k_c] + sed_ic[k_c]
            l_rad_s = np.interp(np.log(s_rad), np.log(nu_grid), tot_c / nu_grid)
            l_x05_s = np.interp(np.log(s_x05), np.log(nu_grid), tot_c / nu_grid)
            em_exp = 0.0
            bm_exp_ug = 0.0
            if np.all(l_rad_s > 0.0) and np.all(l_x05_s > 0.0):
                a_r, int_r = np.polyfit(np.log10(s_rad), np.log10(l_rad_s), 1)
                a_x, int_x = np.polyfit(np.log10(s_x05), np.log10(l_x05_s), 1)
                if (
                    math.isfinite(float(a_r))
                    and math.isfinite(float(a_x))
                    and math.isfinite(float(int_r))
                    and math.isfinite(float(int_x))
                    and float(a_r) > -0.5
                    and float(a_x) < -0.5
                ):
                    log_nb = float((int_x - int_r) / (a_r - a_x))
                    if 9.0 <= log_nb <= 19.0:
                        p1_c = 1.0 - 2.0 * float(a_r)
                        p2_c = 1.0 - 2.0 * float(a_x)
                        nu_b_c = 10.0**log_nb
                        l_nb_c = 10.0 ** (float(a_r) * log_nb + float(int_r))
                        idx_k_c = int(np.argmin(np.abs(t_iso - sed_t[k_c])))
                        r_k_cm = float(d["iso_r_pwn_pc"][idx_k_c]) * PC_TO_CM
                        em_exp = (
                            1.0e7
                            * ((1.0 / (2.0 - p1_c) + 1.0 / (p2_c - 2.0)) ** (4.0 / 7.0))
                            * (nu_b_c ** (2.0 / 7.0))
                            * (r_k_cm ** (9.0 / 7.0))
                            * (l_nb_c ** (4.0 / 7.0))
                        )
                        bm_exp_ug = (
                            math.sqrt(
                                (24.0 * math.pi / 7.0)
                                * em_exp
                                / ((4.0 * math.pi / 3.0) * r_k_cm**3)
                            )
                            * 1.0e6
                        )
                        if k_c == k_crab:
                            crab_valid_chev = True
            sav_em = float(d["e_min_chev"][k_c])
            sav_bm = float(d["b_min_chev_ug"][k_c])
            if em_exp == 0.0:
                if sav_em != 0.0 or sav_bm != 0.0:
                    chev_all_ok = False
            else:
                chev_e_err = max(chev_e_err, abs(sav_em - em_exp) / em_exp)
                chev_b_err = max(chev_b_err, abs(sav_bm - bm_exp_ug) / bm_exp_ug)
        b_true_crab = float(d["iso_b_pwn_ug"][idx_crab])
        chev_ok = (
            chev_all_ok
            and crab_valid_chev
            and chev_e_err < 1.0e-10
            and chev_b_err < 1.0e-10
            and float(d["b_min_chev_ug"][k_crab]) > b_true_crab
        )
        # Complete 2x2 causal ablation checks (mass, timing, compression radius, & fixed-flux mech)
        m_iso_10 = float(np.interp(10000.0, t_iso, d["iso_m_sw_msun"]))
        m_pap_10 = float(np.interp(10000.0, d["paper_t_yr"], d["paper_m_sw_msun"]))
        m_8r_10 = float(d["cross_8pi_rel_m_sw_10kyr"])
        m_24s_10 = float(d["cross_24pi_stat_m_sw_10kyr"])
        ablation_ok = (
            abs(m_8r_10 - m_iso_10) / m_iso_10 < 0.05
            and abs(m_24s_10 - m_pap_10) / m_pap_10 < 0.05
            and m_pap_10 > m_iso_10 + 0.5
            and m_24s_10 > m_8r_10 + 0.5
            and abs(float(d["cross_8pi_rel_t_comp1_yr"]) - float(d["iso_t_comp1_yr"]))
            / float(d["iso_t_comp1_yr"])
            < 0.05
            and abs(float(d["cross_24pi_stat_t_comp1_yr"]) - float(d["paper_t_comp1_yr"]))
            / float(d["paper_t_comp1_yr"])
            < 0.05
            and float(d["iso_r_min1_pc"])
            < float(d["cross_8pi_rel_r_min1_pc"])
            < float(d["cross_24pi_stat_r_min1_pc"])
            < float(d["paper_r_min1_pc"])
        )

        v09_ok = (
            t_col_err < 0.05
            and t_comp_err < 0.10
            and r_min_err < 0.25
            and b_max_err < 0.25
            and p_max_err < 0.25
            and r_re_err < 0.15
            and seq_ok
            and ts_consistency_ok
            and chev_ok
            and ablation_ok
        )
        results.append(
            (
                "V09",
                v09_ok,
                f"4-phase milestones: t_col={t_col_err:.2%}, t_c1={t_comp_err:.2%}, "
                f"R_min={r_min_err:.2%}, B_max={b_max_err:.2%}, P_max={p_max_err:.2%}, "
                f"R_re={r_re_err:.2%}, Chev46 err={max(chev_e_err, chev_b_err):.1e}, "
                f"2x2={ablation_ok}",
            )
        )

    # V10: Grid convergence (coarse vs fine) + strict summary.json exact-type & cross-check
    time_conv = max(
        abs(float(d[f"iso_{k}"]) - float(d[f"coarse_{k}"])) / float(d[f"iso_{k}"])
        for k in ("t_col_yr", "t_comp1_yr", "t_reexp_yr")
    )
    peak_conv = max(
        abs(float(d[f"iso_{k}"]) - float(d[f"coarse_{k}"])) / float(d[f"iso_{k}"])
        for k in ("r_min1_pc", "b_max1_ug", "p_max1", "r_reexp_pc")
    )
    conv_ok = time_conv < 0.02 and peak_conv < 0.05

    sum_ok = True
    sum_msg = "ok"
    try:
        summary = json.loads(summary_path.read_text())
    except Exception as exc:
        summary = None
        sum_ok = False
        sum_msg = f"parse error: {exc}"

    if sum_ok and not isinstance(summary, dict):
        sum_ok = False
        sum_msg = "summary.json root must be a JSON object"

    if sum_ok:
        scale_val = summary.get("scale")
        if type(scale_val) is not str or scale_val not in SCALES:
            sum_ok = False
            sum_msg = f"invalid summary scale {scale_val!r}"
        else:
            exp_cfg = SCALES[scale_val]
            if (
                dims["scale_n_steps"] != exp_cfg["n_steps"]
                or dims["scale_n_e"] != exp_cfg["n_e"]
                or dims["scale_n_sed"] != exp_cfg["n_sed"]
                or dims["scale_n_nu"] != exp_cfg["n_nu"]
            ):
                sum_ok = False
                sum_msg = "summary scale does not match results.npz scale_* dimensions"
            if (
                type(summary.get("n_steps")) is not int
                or summary["n_steps"] != exp_cfg["n_steps"]
                or type(summary.get("n_e")) is not int
                or summary["n_e"] != exp_cfg["n_e"]
            ):
                sum_ok = False
                sum_msg = "summary n_steps/n_e mismatch"
            el = summary.get("elapsed_s")
            try:
                el_f = float(el) if type(el) in (int, float) else float("nan")
            except (TypeError, ValueError, OverflowError):
                el_f = float("nan")
            if not math.isfinite(el_f) or el_f <= 0.0:
                sum_ok = False
                sum_msg = f"invalid elapsed_s {el!r}"

        if sum_ok:
            k_crab = int(np.argmin(np.abs(sed_t - 950.0)))
            idx_crab = int(np.argmin(np.abs(t_iso - sed_t[k_crab])))
            expected_summary_fields: dict[str, float] = {
                "t_rad_yr": float(d["t_rad_yr"]),
                "iso_t_col_yr": float(d["iso_t_col_yr"]),
                "iso_t_comp1_yr": float(d["iso_t_comp1_yr"]),
                "iso_r_min1_pc": float(d["iso_r_min1_pc"]),
                "iso_b_max1_ug": float(d["iso_b_max1_ug"]),
                "iso_p_max1": float(d["iso_p_max1"]),
                "iso_t_reexp_yr": float(d["iso_t_reexp_yr"]),
                "iso_r_reexp_pc": float(d["iso_r_reexp_pc"]),
                "iso_t_strip1_yr": float(d["iso_t_strip1_yr"]),
                "iso_t_reenter_yr": float(d["iso_t_reenter_yr"]),
                "iso_t_strip2_yr": float(d["iso_t_strip2_yr"]),
                "paper_t_comp1_yr": float(d["paper_t_comp1_yr"]),
                "paper_r_min1_pc": float(d["paper_r_min1_pc"]),
                "paper_b_max1_ug": float(d["paper_b_max1_ug"]),
                "paper_p_max1": float(d["paper_p_max1"]),
                "paper_t_reexp_yr": float(d["paper_t_reexp_yr"]),
                "paper_r_reexp_pc": float(d["paper_r_reexp_pc"]),
                "paper_t_strip1_yr": float(d["paper_t_strip1_yr"]),
                "paper_t_reenter_yr": float(d["paper_t_reenter_yr"]),
                "paper_t_strip2_yr": float(d["paper_t_strip2_yr"]),
                "cross_8pi_rel_t_comp1_yr": float(d["cross_8pi_rel_t_comp1_yr"]),
                "cross_8pi_rel_r_min1_pc": float(d["cross_8pi_rel_r_min1_pc"]),
                "cross_8pi_rel_b_max1_ug": float(d["cross_8pi_rel_b_max1_ug"]),
                "cross_24pi_stat_t_comp1_yr": float(d["cross_24pi_stat_t_comp1_yr"]),
                "cross_24pi_stat_r_min1_pc": float(d["cross_24pi_stat_r_min1_pc"]),
                "cross_24pi_stat_b_max1_ug": float(d["cross_24pi_stat_b_max1_ug"]),
                "iso_e_int_resid": float(d["iso_e_int_resid"]),
                "iso_e_mech_resid": float(d["iso_e_mech_resid"]),
                "paper_e_mech_resid": float(d["paper_e_mech_resid"]),
                "iso_mom_resid": float(d["iso_mom_resid"]),
                "crab_r_pwn_pc": float(d["iso_r_pwn_pc"][idx_crab]),
                "crab_r_ts_pc": float(d["iso_r_ts_pc"][idx_crab]),
                "crab_v_pwn_km_s": float(d["iso_v_pwn_km_s"][idx_crab]),
                "crab_l_radio_erg_s": float(d["lum_radio"][k_crab]),
                "crab_alpha_radio": float(d["alpha_radio"][k_crab]),
                "crab_l_soft_xray_erg_s": float(d["lum_soft_xray"][k_crab]),
                "crab_gamma_05_10": float(d["gamma_05_10"][k_crab]),
                "crab_l_tev_erg_s": float(d["lum_tev"][k_crab]),
            }
            nonneg_sum_keys = {
                "iso_e_int_resid",
                "iso_e_mech_resid",
                "paper_e_mech_resid",
                "iso_mom_resid",
            }
            expected_all_keys = {"scale", "elapsed_s", "n_steps", "n_e"} | set(
                expected_summary_fields
            )
            if set(summary.keys()) != expected_all_keys:
                sum_ok = False
                sum_msg = "summary.json key set mismatch"
            else:
                for sk, exp_v in expected_summary_fields.items():
                    sv = summary[sk]
                    try:
                        sv_f = float(sv) if type(sv) in (int, float) else float("nan")
                    except (TypeError, ValueError, OverflowError):
                        sv_f = float("nan")
                    if not math.isfinite(sv_f):
                        sum_ok = False
                        sum_msg = f"summary[{sk}] non-numeric/non-finite"
                        break
                    if sk in nonneg_sum_keys and sv_f < 0.0:
                        sum_ok = False
                        sum_msg = f"summary[{sk}] negative ({sv_f})"
                        break
                    if not math.isclose(sv_f, exp_v, rel_tol=1e-9, abs_tol=1e-14):
                        sum_ok = False
                        sum_msg = f"summary[{sk}]={sv_f} != npz {exp_v}"
                        break

    v10_ok = conv_ok and sum_ok
    results.append(
        (
            "V10",
            v10_ok,
            f"Convergence: time_max={time_conv:.2%}, peak_max={peak_conv:.2%}; summary={sum_msg}",
        )
    )

    check_names = {
        "V01": "Core-envelope n=9 ejecta exact mass & kinetic-energy integrals",
        "V02": "Truelove-McKee (1999) shock continuity & Blondin radiative onset",
        "V03": "Sedov-Taylor interior jumps, Simpson conservation (<1e-5) & collision P_snr",
        "V04": "Uncooled Chevalier early t^(6/5) limit & Appendix B Eqs. (B3-B4) integral",
        "V05": "Pre-collision core swept mass (<1e-3) & Fig. 5 post-collision plateau",
        "V06": "Reconstructed thin-shell momentum integral & kinematic dR/dt == v_pwn",
        "V07": "Reconstructed B/sigma/P EOS, raw energy ledger & paper Eq. (12) work defect",
        "V08": "Injection norm, 3-anchor BG KN oracle, 0th-moment N & 7-band bolometric SEDs",
        "V09": "4-phase milestones (incl. P_max), psr_in, Chevalier Eq. (46) & 2x2 causal order",
        "V10": "Coarse/fine grid convergence & strict summary.json schema cross-check",
    }
    checks_json = []
    all_pass = True
    for code, passed, detail in results:
        tag = "PASS" if passed else "FAIL"
        print(f"[{tag}] {code}: {detail}")
        checks_json.append(
            {
                "id": code,
                "name": check_names[code],
                "ok": bool(passed),
                "detail": detail,
            }
        )
        if not passed:
            all_pass = False

    n_passed = sum(1 for c in checks_json if c["ok"])
    report = {
        "ok": bool(all_pass),
        "passed": n_passed,
        "total": len(checks_json),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "finite_gate": gate_msg,
        "checks": checks_json,
    }
    (out_dir / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    return all_pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out)
    ok = run_verification(out_dir)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
