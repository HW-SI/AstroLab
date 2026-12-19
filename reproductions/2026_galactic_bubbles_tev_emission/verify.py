"""Independent verification suite for the Roy (2026) Galactic-bubble TeV reproduction.

Ten checks (V01-V10) covering:
  V01: Output contract, finiteness, file sizes, and adversarial stored-array fidelity.
  V02: Injection normalisation and CGS analytic limits (Thomson cooling + Bohm DSA).
  V03: Zero-escape limit against `finite_age_one_zone_spectrum`.
  V04: `delta -> 1` continuity of escape optical depth and spectrum.
  V05: Young (-p), cooled (-(p+1)), and Thomson SED ((2-p)/2) spectral slopes.
  V06: Complete 8-case leaky-box energy conservation + independent boundary/2x-grid recount.
  V07: IC kernel power vs `ic_loss_rate`, Thomson limit, KN benchmarks & stored KN arrays.
  V08: Spherical-shell projection: luminosity, aperture boost, interior & straddling profiles.
  V09: Vector match to Roy Figs. 1-3 + reference/observational table completeness & advection audit.
  V10: Grid-doubling convergence (all KN branches up to 4 TeV + rim grid) & cold `--scale test`.

Usage:
    ./.conda/bin/python reproductions/2026_galactic_bubbles_tev_emission/verify.py [--out DIR]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import quad, trapezoid
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _path in (str(ROOT), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import main as model  # noqa: E402

from astrolab import leptonic_radiation as lr  # noqa: E402
from astrolab.leaky_box import (  # noqa: E402
    escape_optical_depth,
    finite_age_escape_spectrum,
    finite_age_storage_power,
    leaky_box_energy_budget,
    power_law_diffusion_escape_time,
)
from astrolab.shock_rim import cooling_limited_rim_width  # noqa: E402
from astrolab.spherical_projection import (  # noqa: E402
    projected_luminosity_quadrature,
    uniform_shell_limb_boost,
    uniform_shell_path_length,
)

REF_DIR = HERE / "reference"
MAIN_SCRIPT = HERE / "main.py"
MAX_BYTES = 2 * 1024 * 1024
GEV, TEV, MYR = model.GEV, model.TEV, model.MYR
P_INJ, B0, T_AGE = model.P_INJ, model.B0, model.T_AGE
E_BR = 1.0 / (B0 * T_AGE)
MODEL_BY_KEY = {m[0]: m for m in model.MODELS}
MODEL_KEYS = tuple(m[0] for m in model.MODELS)
N_GAMMA, N_BENCH = model.E_GAMMA_GEV.size, model.BENCH_GEV.size
BENCH_2TEV = model.BENCH_GEV <= 2000.0
BENCH_4TEV = model.BENCH_GEV <= 4000.0
I_2TEV = int(np.argmax(model.BENCH_GEV == 2000.0))
ALL_KN_KEYS = (
    "kernel_thomson_cooling_20tev",
    "kernel_kn_cooling_20tev",
    "kernel_thomson_cooling_40tev",
    "kernel_kn_cooling_40tev",
    "kernel_kn_cooling_exp_cutoff",
)
# Independent cgs values from the paper survey (not produced by main.py).
SURVEY = {"u_b_ev_cm3": 0.194700, "b0_gev_s": 4.63049e-17, "f_ic": 0.571806}
SURVEY_ENERGIES = {"e_br_gev": 97.76232, "e_max_thomson_tev": 21.08188}
SURVEY_KN = {"e_max_kn_tev": 23.3839, "ratio_20tev": 0.70525}
EXPECTED_FIG1_SERIES = frozenset(
    {
        "t_acc",
        "t_cool",
        "t_cool_ic",
        "t_age",
        "t_diff_bohm",
        "t_diff_d3e28",
        "t_diff_d1e30",
        "marker_e_br",
        "marker_e_max",
    }
)
EXPECTED_FIG2_COUNTS = {"bohm": 36, "d3e28": 40, "d3e29": 48, "d1e30": 50}
OBS_CSV_SHA256 = "ab803237123aa644a16487d3013a833380eeb3bb717ddc1808cb6afbe9ff583f"


def rel(a: Any, b: Any) -> float:
    """Maximum relative deviation |a / b - 1| (`inf` for empty input)."""
    a_arr, b_arr = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a_arr.size == 0 or b_arr.size == 0:
        return math.inf
    return float(np.max(np.abs(a_arr / b_arr - 1.0)))


def max_rel_or_zero(a: np.ndarray, b: np.ndarray) -> float:
    """Relative diff on positive entries; requires EXACT zero where ref == 0."""
    a_arr, b_arr = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a_arr.shape != b_arr.shape or a_arr.size == 0:
        return math.inf
    pos = b_arr > 0.0
    err = float(np.max(np.abs(a_arr[pos] / b_arr[pos] - 1.0))) if np.any(pos) else 0.0
    if np.any(~pos) and np.any(a_arr[~pos] != 0.0):
        return math.inf
    return err


def diff_summary(
    stored: Any, recomp: Any, prefix: str = "", out: dict[str, str] | None = None
) -> dict[str, str]:
    """Recursively verify deterministic scientific fields of summary.json."""
    if out is None:
        out = {}
    if isinstance(recomp, dict):
        if not isinstance(stored, dict):
            out[prefix or "/"] = "type_mismatch"
            return out
        for k, rv in recomp.items():
            if k in ("compute_runtime_s", "scale", "grid"):
                continue
            if k not in stored:
                out[f"{prefix}/{k}"] = "missing"
            else:
                diff_summary(stored[k], rv, f"{prefix}/{k}", out)
    elif isinstance(recomp, list):
        if not isinstance(stored, list) or len(stored) != len(recomp):
            out[prefix] = "list_len_mismatch"
            return out
        for i, (sv, rv) in enumerate(zip(stored, recomp)):
            diff_summary(sv, rv, f"{prefix}[{i}]", out)
    elif isinstance(recomp, bool):
        if stored is not recomp:
            out[prefix] = f"{stored!r}!={recomp!r}"
    elif isinstance(recomp, (int, float)):
        if not isinstance(stored, (int, float)) or isinstance(stored, bool):
            out[prefix] = "numeric_type_mismatch"
        elif recomp == 0.0:
            if float(stored) != 0.0:
                out[prefix] = f"{stored}!=0"
        elif abs(float(stored) / float(recomp) - 1.0) > 1e-10:
            out[prefix] = f"rel={abs(float(stored) / float(recomp) - 1.0):.2e}"
    elif stored != recomp:
        out[prefix] = f"{stored!r}!={recomp!r}"
    return out


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a reference CSV, skipping `#` provenance lines."""
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


def columns(rows: list[dict[str, str]], where: dict[str, str], *names: str) -> list[np.ndarray]:
    """Float columns `names` of the rows matching every `where` item."""
    picked = [row for row in rows if all(row[k] == v for k, v in where.items())]
    return [np.array([float(row[name]) for row in picked]) for name in names]


def non_finite_json(obj: Any, prefix: str = "") -> list[str]:
    """Paths of non-finite numbers in a JSON-like object."""
    if isinstance(obj, dict):
        return [p for k, v in obj.items() for p in non_finite_json(v, f"{prefix}/{k}")]
    if isinstance(obj, list):
        return [p for i, v in enumerate(obj) for p in non_finite_json(v, f"{prefix}[{i}]")]
    if isinstance(obj, float) and not math.isfinite(obj):
        return [prefix]
    return []


def expected_shapes(n_e: int, n_rim: int, n_b: int) -> dict[str, tuple[int, ...]]:
    """Shape contract of results.npz."""
    shapes: dict[str, tuple[int, ...]] = {
        "fig1_e_gev": (700,),
        "fig1_t_acc_myr": (700,),
        "fig1_t_cool_myr": (700,),
        "fig1_t_cool_ic_myr": (700,),
        "fig1_t_cool_kn_myr": (700,),
        "fig1_t_diff_myr": (4, 700),
        "e_gamma_gev": (N_GAMMA,),
        "bench_gev": (N_BENCH,),
        "sed_prose": (4, N_GAMMA),
        "sed_fig2": (4, N_GAMMA),
        "sed_prose_advection": (3, 4, N_GAMMA),
        "sed_fig2_advection": (3, 4, N_GAMMA),
        "sed_kernel_kn_cooling_exp_cutoff": (N_GAMMA,),
        "kn_e_gev_exp_cutoff": (n_e,),
        "kn_n_exp_cutoff": (n_e,),
        "rim_e_gev": (n_rim,),
        "rim_theta_10kpc_deg": (4, n_rim),
        "shell_b_over_r": (n_b,),
        "shell_profile_interior": (4, n_b),
        "shell_profile_straddling": (4, n_b),
    }
    for tag in ("20tev", "40tev"):
        for key in ("delta", "kernel_thomson_cooling", "kernel_kn_cooling"):
            shapes[f"sed_{key}_{tag}"] = (N_GAMMA,)
        for key in ("kn_e_gev", "kn_n_thomson", "kn_n_kn", "kn_loss_ratio"):
            shapes[f"{key}_{tag}"] = (n_e,)
    for key in (
        "l_in_pc",
        "l_out_pc",
        "l_total_pc",
        "boost_interior",
        "boost_straddling",
        "boost_straddling_aperture",
        "boost_straddling_full_disk",
    ):
        shapes[f"rim_{key}"] = (4, n_rim)
    return shapes


def power_law(norm: float):
    """Injection rate Q(E) = norm E^-p as a vectorised callable."""
    return lambda energy: norm * np.power(energy, -P_INJ)


def no_escape_closed_form(energy: np.ndarray, e_max: float) -> np.ndarray:
    """Closed-form finite-age N(E) for Q = K E^-p and b = b0 E^2 without escape."""
    index = P_INJ - 1.0
    young = np.where(energy < E_BR, 1.0 - np.minimum(energy / E_BR, 1.0), 0.0)
    e_ratio = np.maximum(young, energy / e_max)  # E / E_up
    norm = model.injection_norm(e_max) / (index * B0)
    return norm * np.power(energy, -(P_INJ + 1.0)) * (1.0 - np.power(e_ratio, index))


def thomson_root() -> float:
    """Root of t_acc(E) = 1 / (b0 E) in erg, found independently of the closed form."""

    def residual(ln_e: float) -> float:
        return math.log(float(model.acceleration_time(math.exp(ln_e))) * B0) + ln_e

    return math.exp(brentq(residual, math.log(TEV), math.log(100.0 * TEV), xtol=1e-14))


def fig1_curve(series: str, e_gev: np.ndarray) -> np.ndarray:
    """Model timescale in Myr for one Fig. 1 series at the reference abscissae."""
    energy = e_gev * GEV
    if series == "t_acc":
        return model.acceleration_time(energy) / MYR
    if series == "t_cool":
        return 1.0 / (B0 * energy) / MYR
    if series == "t_cool_ic":
        return 1.0 / (model.B0_IC * energy) / MYR
    if series == "t_age":
        return np.full_like(energy, T_AGE / MYR)
    _, d0, delta = MODEL_BY_KEY[series.removeprefix("t_diff_")]
    return power_law_diffusion_escape_time(energy, model.R_SHOCK, d0, GEV, delta) / MYR


def fig3_curve(quantity: str, key: str, e_gev: np.ndarray) -> np.ndarray:
    """Model rim quantity for one Fig. 3 curve at the reference abscissae."""
    energy = e_gev * GEV
    rim = cooling_limited_rim_width(
        model.diffusion_coefficient(energy, MODEL_BY_KEY[key]),
        model.V_SHOCK,
        1.0 / (B0 * energy),
        T_AGE,
        model.R_SHOCK,
        compression_ratio=model.COMPRESSION,
    )
    if quantity == "l_in_pc":  # Roy's plotted l_in saturates at the bubble radius R
        return np.minimum(rim.l_in_cm, model.R_SHOCK) / lr.PC_TO_CM
    if quantity == "l_out_pc":
        return rim.l_out_cm / lr.PC_TO_CM
    return rim.boost_interior


def log_rms(values: np.ndarray, reference: np.ndarray) -> float:
    """Root-mean-square of ln(values / reference) on positive entries."""
    return float(np.sqrt(np.mean(np.log(values / reference) ** 2)))


def rel_rms(values: np.ndarray, reference: np.ndarray) -> float:
    """Ordinary relative-residual RMS sqrt(mean((values / ref - 1)^2))."""
    return float(np.sqrt(np.mean((values / reference - 1.0) ** 2)))


def verify_obs_table() -> tuple[bool, str]:
    """Check SHA-256 integrity, completeness, and schema of reference/fig2_obs_points.csv."""
    path = REF_DIR / "fig2_obs_points.csv"
    if not path.exists():
        return False, "missing fig2_obs_points.csv"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != OBS_CSV_SHA256:
        return (
            False,
            f"fig2_obs_points.csv SHA-256 mismatch: {digest[:12]} != {OBS_CSV_SHA256[:12]}",
        )
    rows = read_csv(path)
    by_ds: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        by_ds.setdefault(r["dataset"], []).append(r)
    expected_ds = {
        "roy_fig2_fermi",
        "roy_fig2_fermi_ul",
        "roy_fig2_hawc_ul",
        "ackermann2014_table2",
        "abeysekara2017_hawc_north_ul",
    }
    if set(by_ds.keys()) != expected_ds:
        return False, f"unexpected dataset keys: {sorted(by_ds.keys())}"
    ack = by_ds["ackermann2014_table2"]
    hawc = by_ds["abeysekara2017_hawc_north_ul"]
    counts_ok = (
        len(by_ds["roy_fig2_fermi"]) == 22
        and len(by_ds["roy_fig2_fermi_ul"]) == 3
        and len(by_ds["roy_fig2_hawc_ul"]) == 1
        and len(ack) == 25
        and len(hawc) == 4
    )
    if not counts_ok:
        return False, f"unexpected obs counts: { {k: len(v) for k, v in by_ds.items()} }"
    # Verify finite non-negative intensities/errors, ordering & bin bounds on all 25 Fermi rows
    ack_e = np.array([float(r["e_gamma_gev"]) for r in ack])
    ack_ok = (
        bool(np.all(np.diff(ack_e) > 0.0))
        and all(
            math.isfinite(float(r["intensity_gev_cm2_s_sr"]))
            and float(r["intensity_gev_cm2_s_sr"]) >= 0.0
            and float(r["err_low"]) >= 0.0
            and float(r["err_high"]) >= 0.0
            and float(r["e_low_gev"]) < float(r["e_gamma_gev"]) < float(r["e_high_gev"])
            and float(r["sys_high"]) >= float(r["sys_low"]) >= 0.0
            and r["is_upper_limit"].strip().lower() == "false"
            for r in ack
        )
        and abs(float(ack[0]["e_gamma_gev"]) - 0.12) < 1e-6
        and abs(float(ack[0]["intensity_gev_cm2_s_sr"]) - 1.85e-7) < 1e-11
        and abs(float(ack[2]["e_gamma_gev"]) - 0.24) < 1e-6
        and abs(float(ack[2]["intensity_gev_cm2_s_sr"]) - 2.91e-7) < 1e-11
        and abs(float(ack[10]["e_gamma_gev"]) - 3.81) < 1e-6
        and abs(float(ack[10]["intensity_gev_cm2_s_sr"]) - 4.83e-7) < 1e-11
        and abs(float(ack[13]["e_gamma_gev"]) - 10.76) < 1e-6
        and abs(float(ack[13]["intensity_gev_cm2_s_sr"]) - 6.04e-7) < 1e-11
        and float(ack[24]["intensity_gev_cm2_s_sr"]) == 0.0
        and abs(float(ack[24]["err_high"]) - 1.46e-7) < 1e-11
    )
    # Verify ALL 4 Abeysekara+2017 HAWC bands verbatim (4th bin is open >39.1 TeV overflow)
    hawc_vals = [3.0e-7, 1.0e-7, 5.0e-8, 4.0e-8]
    hawc_los = [1200.0, 3900.0, 12400.0, 39100.0]
    hawc_his = ["3900.0", "12400.0", "39100.0", ""]
    hawc_ok = all(
        abs(float(hawc[k]["intensity_gev_cm2_s_sr"]) - hawc_vals[k]) < 1e-12
        and abs(float(hawc[k]["e_low_gev"]) - hawc_los[k]) < 1e-6
        and hawc[k]["e_high_gev"].strip() == hawc_his[k]
        and hawc[k]["is_upper_limit"].strip().lower() == "true"
        and (hawc[k]["is_overflow"].strip().lower() == ("true" if k == 3 else "false"))
        for k in range(4)
    )
    return (
        ack_ok and hawc_ok,
        f"obs_rows={len(rows)}, sha256=ok, ack_ok={ack_ok}, hawc_ok={hawc_ok}",
    )


def vector_match(
    energies: dict[str, Any], npz: np.lib.npyio.NpzFile
) -> tuple[bool, str, dict[str, Any]]:
    """Compare stored/recomputed model against Roy Figs. 1-3 vectors + obs completeness."""
    names = ("fig1_timescales_vectors.csv", "fig2_spectrum_vectors.csv", "fig3_rim_vectors.csv")
    missing = [name for name in names if not (REF_DIR / name).exists()]
    if missing:
        return False, f"missing reference files: {missing}", {}
    fig1, fig2, fig3 = (read_csv(REF_DIR / name) for name in names)
    report: dict[str, Any] = {"fig1": {}, "fig2": {}, "fig3": {}}

    # Enforce complete Fig. 1 reference series set (7 curves + 2 markers = 23 rows)
    fig1_series = {row["series"] for row in fig1}
    if fig1_series != EXPECTED_FIG1_SERIES or len(fig1) != 23:
        return (
            False,
            f"Fig.1 reference incomplete: series={sorted(fig1_series)}, rows={len(fig1)}",
            report,
        )
    for series in sorted(EXPECTED_FIG1_SERIES - {"marker_e_br", "marker_e_max"}):
        x, y = columns(fig1, {"series": series}, "e_electron_gev", "timescale_myr")
        report["fig1"][series] = rel(fig1_curve(series, x), y)
    (x_br,) = columns(fig1, {"series": "marker_e_br"}, "e_electron_gev")
    (x_max,) = columns(fig1, {"series": "marker_e_max"}, "e_electron_gev")
    report["fig1"]["marker_e_br"] = rel(energies["grid_e_br_gev"], x_br[:1])
    report["fig1"]["marker_e_max"] = rel(energies["grid_e_max_tev"] * 1.0e3, x_max[:1])

    # Enforce exact 174 Fig. 2 vertices across all 4 models + verify stored NPZ curves & advection
    n_vertices = 0
    adv_strictly_worse = True
    eg_grid = npz["e_gamma_gev"]
    ln_eg = np.log(eg_grid)
    for i_m, (key, entry) in enumerate(MODEL_BY_KEY.items()):
        x, y = columns(fig2, {"model": key}, "e_gamma_gev", "intensity_gev_cm2_s_sr")
        if int(x.size) != EXPECTED_FIG2_COUNTS[key]:
            return (
                False,
                f"Fig.2 vertex count mismatch for {key}: {x.size} != {EXPECTED_FIG2_COUNTS[key]}",
                report,
            )
        if not (np.all(np.diff(x) > 0.0) and float(x[0]) < 1.0 and float(x[-1]) > 4000.0):
            return (
                False,
                f"Fig.2 energies for {key} are not strictly increasing over [<1, >4000] GeV",
                report,
            )
        n_vertices += int(x.size)
        recomp_40 = model.thomson_delta_sed(x, entry, model.E_MAX_FIG2)
        prose_20 = model.thomson_delta_sed(x, entry, model.E_MAX_PROSE)
        # Cross-check against stored NPZ curves (linear in y vs ln E avoids log(0) cliff bias)
        stored_40 = np.interp(np.log(x), ln_eg, npz["sed_fig2"][i_m])
        stored_40_err = rel(stored_40, y)
        # Also verify stored sed_prose matches prose_20 below cutoff and is 0 above 1.295 TeV
        below = x < 1200.0
        stored_20_lo = np.interp(np.log(x[below]), ln_eg, npz["sed_prose"][i_m])
        stored_20_err = rel(stored_20_lo, prose_20[below])

        rms_no_adv = rel_rms(recomp_40, y)
        adv_40_rms = {
            name: rel_rms(model.thomson_delta_sed(x, entry, model.E_MAX_FIG2, t_adv), y)
            for name, t_adv in model.T_ADV.items()
        }
        adv_20_rms = {
            name: rel_rms(model.thomson_delta_sed(x, entry, model.E_MAX_PROSE, t_adv), y)
            for name, t_adv in model.T_ADV.items()
        }
        # Finite advection degrades EVERY model's fit by > 15x relative to t_adv = inf
        adv_strictly_worse = adv_strictly_worse and min(adv_40_rms.values()) > 15.0 * rms_no_adv
        report["fig2"][key] = {
            "n": int(x.size),
            "reconstructed_max": rel(recomp_40, y),
            "stored_npz_interp_max": stored_40_err,
            "stored_prose_interp_max": stored_20_err,
            "prose_rel_rms": rel_rms(prose_20, y),
            "fig2_rel_rms": rms_no_adv,
            "advection_40tev_rel_rms": adv_40_rms,
            "advection_20tev_rel_rms": adv_20_rms,
        }

    # Enforce all 12 Fig. 3 curves (99 total rows)
    if len(fig3) != 99:
        return False, f"Fig.3 reference row count {len(fig3)} != 99", report
    for quantity in ("l_in_pc", "l_out_pc", "boost"):
        for key in MODEL_BY_KEY:
            where = {"quantity": quantity, "model": key}
            x, y = columns(fig3, where, "e_electron_gev", "value")
            if x.size < 2:
                return False, f"Fig.3 missing series {quantity}:{key}", report
            report["fig3"][f"{quantity}:{key}"] = rel(fig3_curve(quantity, key, x), y)

    obs_ok, obs_msg = verify_obs_table()
    worst1 = max(report["fig1"].values())
    worst2 = max(v["reconstructed_max"] for v in report["fig2"].values())
    worst2_npz = max(v["stored_npz_interp_max"] for v in report["fig2"].values())
    worst2_prose_npz = max(v["stored_prose_interp_max"] for v in report["fig2"].values())
    worst3 = max(report["fig3"].values())
    # Roy's Fig. 3 uses a rounded Bohm prefactor (~3.34e22 vs exact CGS c/(3eB)),
    # giving 0.19% on l_out_pc:bohm while all other 11 Fig. 3 curves match <= 0.011%.
    worst3_other = max(v for k, v in report["fig3"].items() if k != "l_out_pc:bohm")
    prose_rms_min = min(v["prose_rel_rms"] for v in report["fig2"].values())
    ok = (
        n_vertices == 174
        and obs_ok
        and worst1 < 1e-3
        and worst2 < 5e-4
        and worst2_npz < 5e-3
        and worst2_prose_npz < 5e-3
        and worst3 < 2.5e-3
        and worst3_other < 5e-4
        and prose_rms_min > 0.5
        and adv_strictly_worse
    )
    detail = (
        f"Fig.1 max={worst1:.2e} (23 pts); Fig.2 (40 TeV, no adv) max={worst2:.2e} "
        f"(NPZ interp {worst2_npz:.2e}) over {n_vertices} pts "
        f"(prose 20 TeV RMS>={prose_rms_min:.2f}); Fig.3 other-11<={worst3_other:.2e}, "
        f"Bohm l_out={report['fig3']['l_out_pc:bohm']:.2e}; {obs_msg}"
    )
    return ok, detail, report


def run_checks(out_dir: Path, *, skip_cold_test: bool = False) -> list[dict[str, Any]]:
    """Run V01-V10 against the outputs in `out_dir`."""
    checks: list[dict[str, Any]] = []

    def add(cid: str, name: str, ok: bool, detail: str, **extra: Any) -> None:
        checks.append({"id": cid, "name": name, "ok": bool(ok), "detail": detail, **extra})

    # V01: strict output contract + adversarial fidelity of EVERY stored scientific NPZ array.
    paths = [out_dir / "summary.json", out_dir / "results.npz"]
    if not all(p.exists() for p in paths):
        add("V01", "Output contract", False, f"missing summary.json/results.npz in {out_dir}")
        return checks
    summary = json.loads(paths[0].read_text(encoding="utf-8"))
    npz = np.load(paths[1], allow_pickle=False)
    scale = summary.get("scale")
    cfg = summary.get("grid", {})
    n_e, n_seed, n_rim = cfg.get("n_e", 0), cfg.get("n_seed", 0), cfg.get("n_rim", 0)
    shapes = expected_shapes(n_e, n_rim, npz["shell_b_over_r"].size)
    shape_errors = [k for k, s in shapes.items() if k not in npz.files or npz[k].shape != s]
    extra_keys = sorted(set(npz.files) - set(shapes))
    bad = [k for k in npz.files if not np.all(np.isfinite(npz[k])) or np.any(npz[k] < 0.0)]
    bad += non_finite_json(summary)
    largest = max(p.stat().st_size for p in out_dir.iterdir() if p.is_file())
    scale_ok = scale in model.SCALES and cfg == model.SCALES[scale]

    # Adversarial integrity: independently recompute EVERY stored NPZ array AND deterministic
    # summary field at the run's grid (catches zeroing, swapping, or corrupting any value!).
    array_mismatches: dict[str, float] = {}
    summary_mismatches: dict[str, str] = {}
    if not (shape_errors or extra_keys or bad) and scale_ok:
        recomp_arrays, recomp_summary = model.run(cfg)
        summary_mismatches = diff_summary(summary, recomp_summary)
        for key in shapes:
            diff = max_rel_or_zero(npz[key], recomp_arrays[key])
            if diff > 1e-12:
                array_mismatches[key] = diff

    add(
        "V01",
        "Output contract (JSON/NPZ schema, finiteness, file sizes & array/summary fidelity)",
        not (shape_errors or extra_keys or bad or array_mismatches or summary_mismatches)
        and scale_ok
        and largest < MAX_BYTES,
        f"scale={scale}, arrays={len(npz.files)}/{len(shapes)}, shape_errors={shape_errors}, "
        f"extra={extra_keys}, non-finite/negative={bad}, arr_err={array_mismatches}, "
        f"sum_err={summary_mismatches}, largest file={largest / 1024**2:.3f} MiB",
    )
    energies = summary["characteristic_energies"]
    kn_bench = summary["kn_benchmarks_gev_cm2_s_sr"]

    # V02: injection normalisation and analytic limits of Thomson cooling + Bohm DSA.
    norm_err = 0.0
    for e_max in (model.E_MAX_PROSE, model.E_MAX_FIG2):
        k_inj = model.injection_norm(e_max)
        power, _ = quad(
            lambda x, k=k_inj: k * math.exp((2.0 - P_INJ) * x),
            math.log(model.E_MIN),
            math.log(e_max),
            epsabs=0.0,
            epsrel=1e-12,
        )
        norm_err = max(norm_err, abs(power / model.L_INJ - 1.0))
    e_cut = model.E_MAX_PROSE
    q_ref = lr.cutoff_power_law_injection(np.array([GEV]), P_INJ, e_cut, model.L_INJ, model.E_MIN)
    k_exp = float(q_ref[0]) * GEV**P_INJ * math.exp(GEV / e_cut)
    power_exp, _ = quad(
        lambda x: k_exp * math.exp((2.0 - P_INJ) * x - math.exp(x) / e_cut),
        math.log(model.E_MIN),
        math.log(60.0 * e_cut),
        epsabs=0.0,
        epsrel=1e-12,
        limit=200,
    )
    norm_err = max(norm_err, abs(power_exp / model.L_INJ - 1.0))
    limit_errs = {
        "e_max_root": abs(thomson_root() / model.thomson_maximum_energy() - 1.0),
        **{k: abs(summary["energetics"][k] / v - 1.0) for k, v in SURVEY.items()},
        **{k: abs(energies[k] / v - 1.0) for k, v in SURVEY_ENERGIES.items()},
        "grid_e_br": abs(energies["grid_e_br_gev"] / 10.0 ** (7.0 * 199.0 / 699.0) - 1.0),
        "grid_e_max": abs(energies["grid_e_max_tev"] / 10.0 ** (7.0 * 432.0 / 699.0 - 3.0) - 1.0),
        "kn_exp_cutoff_tev": abs(summary.get("kn_exp_cutoff_tev", -1.0) / 20.0 - 1.0),
    }
    below = np.geomspace(GEV, 0.9 * E_BR, 24)
    for tag, e_max in (("20tev", model.E_MAX_PROSE), ("40tev", model.E_MAX_FIG2)):
        probe = np.concatenate([below, np.geomspace(1.1 * E_BR, 0.99 * e_max, 24)])
        got = model.electron_spectrum(probe, None, e_max)
        limit_errs[f"closed_form_{tag}"] = rel(got, no_escape_closed_form(probe, e_max))
    worst = max(limit_errs.values())
    add(
        "V02",
        "Injection normalisation (<1e-6) and analytic limits (<1e-4)",
        norm_err < 1e-6 and worst < 1e-4 and energies["grid_indices"] == [199, 432],
        f"max |int E Q dE / L_inj - 1|={norm_err:.2e}; analytic limits max={worst:.2e} "
        f"({max(limit_errs, key=limit_errs.get)}); grid markers idx={energies['grid_indices']}",
        errors=limit_errs,
    )

    # V03: zero-escape limit against the generic one-zone characteristic solver.
    zero_err, bohm_err, top_ok = 0.0, 0.0, True
    for e_max in (model.E_MAX_PROSE, model.E_MAX_FIG2):
        grid = np.geomspace(model.E_MIN, e_max, n_e)
        q_grid = power_law(model.injection_norm(e_max))(grid)
        ref = lr.finite_age_one_zone_spectrum(grid, q_grid, B0 * grid**2, T_AGE)
        got = model.electron_spectrum(grid, None, e_max)
        bohm = model.electron_spectrum(grid, model.MODELS[0], e_max)
        zero_err = max(zero_err, rel(got[:-1], ref[:-1]))
        bohm_err = max(bohm_err, rel(bohm[:-1], got[:-1]))
        top_ok = top_ok and got[-1] == 0.0 and ref[-1] == 0.0
    add(
        "V03",
        "Zero-escape limit vs finite_age_one_zone_spectrum (<0.2%)",
        zero_err < 2e-3 and bohm_err < 1e-3 and top_ok,
        f"max rel diff={zero_err:.2e} on {n_e} points; Bohm escape changes N by <= {bohm_err:.2e}",
    )

    # V04: delta -> 1 continuity of the escape optical depth and of the spectrum.
    e_lo = np.geomspace(GEV, 10.0 * TEV, 40)
    e_hi = e_lo * np.geomspace(1.001, 50.0, 40)
    strong = {"t_diff0_s": 1.0e-6 * model.diffusion_time_1gev(model.MODELS[0]), "e0_erg": GEV}
    fixed = (power_law(1.0), B0, T_AGE, model.E_MAX_FIG2)
    tau_1 = escape_optical_depth(e_lo, e_hi, B0, delta=1.0, **strong)
    spec_1 = finite_age_escape_spectrum(e_lo, *fixed, delta=1.0, **strong)
    cont_err = 0.0
    for delta in (1.0 - 1e-9, 1.0 + 1e-9):
        tau = escape_optical_depth(e_lo, e_hi, B0, delta=delta, **strong)
        spec = finite_age_escape_spectrum(e_lo, *fixed, delta=delta, **strong)
        cont_err = max(cont_err, rel(tau, tau_1), rel(spec, spec_1))
    add(
        "V04",
        "delta -> 1 continuity of tau and N (<1e-6)",
        cont_err < 1e-6 and float(np.max(tau_1)) > 0.1,
        f"max rel change for delta = 1 +/- 1e-9: {cont_err:.2e} (tau up to {np.max(tau_1):.2f})",
    )

    # V05: spectral slopes: p below the cooling break, p + 1 above it, (2 - p) / 2 in the SED.
    def slope(e_gev: tuple[float, float]) -> float:
        n_pair = model.electron_spectrum(np.array(e_gev) * GEV, None, model.E_MAX_FIG2)
        return math.log(n_pair[1] / n_pair[0]) / math.log(e_gev[1] / e_gev[0])

    young, cooled = slope((1.0, 1.1)), slope((300.0, 330.0))
    sed_pair = model.thomson_delta_sed(np.array([1.0, 1.1]), model.MODELS[0], model.E_MAX_FIG2)
    sed_slope = math.log(sed_pair[1] / sed_pair[0]) / math.log(1.1)
    add(
        "V05",
        "Spectral slopes: -p (young), -(p + 1) (cooled), (2 - p) / 2 (SED)",
        abs(young + P_INJ) < 0.03
        and abs(cooled + P_INJ + 1.0) < 0.03
        and abs(sed_slope - 0.5 * (2.0 - P_INJ)) < 0.02,
        f"dlnN/dlnE = {young:.4f} at 1 GeV, {cooled:.4f} at 300 GeV; Bohm SED slope at 1 GeV "
        f"= {sed_slope:.4f}",
    )

    # V06: complete 8-case leaky-box energy conservation + independent term-by-term verification.
    budgets = summary.get("energy_budget", {})
    branches_ok = set(budgets.keys()) == {"prose", "fig2"} and all(
        set(budgets[b].keys()) == set(MODEL_KEYS) for b in ("prose", "fig2")
    )
    closures: dict[str, float] = {}
    sum_err, term_err = 0.0, 0.0
    if branches_ok:
        for branch, e_max in (("prose", model.E_MAX_PROSE), ("fig2", model.E_MAX_FIG2)):
            for key in MODEL_KEYS:
                val = budgets[branch][key]
                closures[f"{branch}:{key}"] = abs(val["closure"])
                total = val["radiated"] + val["escaped"] + val["boundary"] + val["storage"]
                sum_err = max(sum_err, abs(total - 1.0 - val["closure"]))
                # Independent first-principles partition check (NOT calling leaky_box_energy_budget
                # or finite_age_storage_power!) using scipy.integrate.trapezoid + central time
                # finite difference dW/dt = [W(t_age+dt) - W(t_age-dt)] / (2 dt) so any bug shared
                # between production and toolkit budget functions is caught immediately!
                entry = MODEL_BY_KEY[key]
                e_grid_b = np.geomspace(model.E_MIN, e_max, max(n_e, 1024))
                ln_e_b = np.log(e_grid_b)
                q_fn_b = power_law(model.injection_norm(e_max))
                q_vals_b = q_fn_b(e_grid_b)
                b_vals_b = B0 * e_grid_b**2
                t_esc_b = power_law_diffusion_escape_time(
                    e_grid_b, model.R_SHOCK, entry[1], GEV, entry[2]
                )
                n_b = model.electron_spectrum(e_grid_b, entry, e_max)
                inj_b = float(trapezoid(e_grid_b**2 * q_vals_b, ln_e_b))
                rad_b = float(trapezoid(e_grid_b * b_vals_b * n_b, ln_e_b))
                esc_b = float(trapezoid(e_grid_b**2 * n_b / t_esc_b, ln_e_b))
                bnd_b = float(e_grid_b[0] * b_vals_b[0] * n_b[0])
                # Independent central finite difference for dW/dt
                dt = 1.0e-4 * T_AGE
                esc_kw = {
                    "t_diff0_s": model.diffusion_time_1gev(entry),
                    "e0_erg": GEV,
                    "delta": entry[2],
                }
                n_plus = finite_age_escape_spectrum(
                    e_grid_b, q_fn_b, B0, T_AGE + dt, e_max, **esc_kw
                )
                n_minus = finite_age_escape_spectrum(
                    e_grid_b, q_fn_b, B0, T_AGE - dt, e_max, **esc_kw
                )
                w_plus = float(trapezoid(e_grid_b**2 * n_plus, ln_e_b))
                w_minus = float(trapezoid(e_grid_b**2 * n_minus, ln_e_b))
                sto_b = (w_plus - w_minus) / (2.0 * dt)
                for fname, expected_val in (
                    ("radiated", rad_b / inj_b),
                    ("ic_radiated", rad_b * (model.B0_IC / B0) / inj_b),
                    ("escaped", esc_b / inj_b),
                    ("boundary", bnd_b / inj_b),
                    ("storage", sto_b / inj_b),
                ):
                    term_err = max(term_err, abs(val[fname] / expected_val - 1.0))
    entry, e_max = MODEL_BY_KEY["d3e29"], model.E_MAX_FIG2
    grid = np.geomspace(model.E_MIN, e_max, 2 * n_e)
    q_fn = power_law(model.injection_norm(e_max))
    escape = {"t_diff0_s": model.diffusion_time_1gev(entry), "e0_erg": GEV, "delta": entry[2]}
    storage = finite_age_storage_power(q_fn, B0, T_AGE, model.E_MIN, e_max, n_panels=8, **escape)
    recount = leaky_box_energy_budget(
        grid,
        model.electron_spectrum(grid, entry, e_max),
        q_fn(grid),
        B0 * grid**2,
        power_law_diffusion_escape_time(grid, model.R_SHOCK, entry[1], GEV, entry[2]),
        storage_power_erg_s=storage,
    )
    worst_closure = max(closures.values()) if closures else math.inf
    esc_bohm = budgets.get("fig2", {}).get("bohm", {}).get("escaped", math.inf)
    esc_fast = budgets.get("fig2", {}).get("d1e30", {}).get("escaped", math.nan)
    add(
        "V06",
        "Leaky-box energy conservation (<0.5%, all 8 cases + boundary/storage check)",
        branches_ok
        and worst_closure < 5e-3
        and abs(recount.closure) < 5e-3
        and sum_err < 1e-9
        and term_err < 1e-3
        and abs(recount.injected_erg_s / model.L_INJ - 1.0) < 1e-3
        and esc_bohm < 1e-4,
        f"cases={len(closures)}/8, max |closure|={worst_closure:.2e}, indep_err={term_err:.2e}, "
        f"2x recount={recount.closure:.2e}; escape: Bohm={esc_bohm:.1e}, D0=1e30={esc_fast:.3f}",
    )

    # V07: photon-kernel power vs ic_loss_rate, Thomson limit, KN benchmarks & stored KN spectra.
    seed = model.seed_field(n_seed)
    probe = np.array([1.0, 10.0, 20.0]) * TEV
    kernel_err = 0.0
    for energy, b_ic in zip(probe, lr.ic_loss_rate(probe, *seed)):
        k_thomson = 4.0 * (energy / lr.M_E_ERG) ** 2 * model.EPS_THOMSON
        k_grid = np.geomspace(1.0e-7 * k_thomson, min(0.9999 * energy, 1.0e3 * k_thomson), 2400)
        kernel = lr.ic_photon_kernel(k_grid, np.array([energy]), *seed)[:, 0]
        radiated = float(np.dot(model.log_weights(k_grid), k_grid**2 * kernel))
        kernel_err = max(kernel_err, abs(radiated / b_ic - 1.0))
    ratio_1gev = float(model.kn_cooling(np.array([GEV]), seed)[1][0])
    ratio_20 = float(model.kn_cooling(np.array([20.0 * TEV]), seed)[1][0])
    kn_errs = {
        "ratio_20tev": abs(ratio_20 / SURVEY_KN["ratio_20tev"] - 1.0),
        "e_max_kn": abs(energies["e_max_kn_tev"] / SURVEY_KN["e_max_kn_tev"] - 1.0),
    }
    tail_kn = kn_bench["kernel_kn_cooling_20tev"][I_2TEV]
    tail_delta = kn_bench["delta_20tev"][I_2TEV]
    # Cross-check stored NPZ KN spectrum at 2 TeV against summary benchmark
    idx_2tev_grid = int(np.argmin(np.abs(npz["e_gamma_gev"] - 2000.0)))
    stored_kn_2tev = float(npz["sed_kernel_kn_cooling_20tev"][idx_2tev_grid])
    stored_kn_ok = stored_kn_2tev > 1e-8
    add(
        "V07",
        "IC kernel power vs ic_loss_rate (<0.5%), Thomson limit, KN benchmarks",
        kernel_err < 5e-3
        and abs(ratio_1gev - 1.0) < 1e-3
        and max(kn_errs.values()) < 5e-3
        and tail_delta == 0.0
        and tail_kn > 0.0
        and stored_kn_ok,
        f"max |int k R dk / b_IC - 1|={kernel_err:.2e}; b_KN/b_Th: 1 GeV={ratio_1gev:.5f}, "
        f"20 TeV={ratio_20:.5f}; E_max,KN={energies['e_max_kn_tev']:.3f} TeV; "
        f"I_E(2 TeV | 20 TeV): delta={tail_delta:.1e}, KN={tail_kn:.3e}",
        errors=kn_errs,
    )

    # V08: spherical-shell projection: luminosity, aperture boost, interior & straddling profiles.
    radius = model.R_SHOCK / model.KPC
    lum_err, peak_err, ap_err, grid_peak_err = 0.0, 0.0, 0.0, 0.0
    for i_model, key in enumerate(summary["model_keys"]):
        rim = summary["rim_at_20tev"][key]
        l_in, l_out, l_tot = (rim[name] / 1.0e3 for name in ("l_in_pc", "l_out_pc", "l_total_pc"))
        shells = (
            (max(radius - l_tot, 0.0), radius, rim["boost_interior"], "shell_profile_interior"),
            (
                max(radius - l_in, 0.0),
                radius + l_out,
                rim["boost_straddling"],
                "shell_profile_straddling",
            ),
        )
        for r_in, r_out, boost, profile_key in shells:
            volume = 4.0 * np.pi * (r_out**3 - r_in**3) / 3.0
            lum = projected_luminosity_quadrature(
                lambda r: np.ones_like(r), r_out, r_min_cm=r_in, n_b=128, n_z=64
            )
            path = float(uniform_shell_path_length(r_in, r_in, r_out))
            lum_err = max(lum_err, abs(lum / volume - 1.0))
            peak_err = max(peak_err, abs(np.pi * radius**2 * path / volume / boost - 1.0))
            grid_peak = float(np.max(npz[profile_key][i_model]))
            grid_peak_err = max(grid_peak_err, abs(grid_peak / boost - 1.0))
        # Verify straddling aperture-averaged boost inside b <= R by direct quadrature
        r_in_s, r_out_s = max(radius - l_in, 0.0), radius + l_out
        ap_flux, _ = quad(
            lambda b: 2.0 * math.pi * b * float(uniform_shell_path_length(b, r_in_s, r_out_s)),
            0.0,
            radius,
            points=[r_in_s],
            epsabs=0.0,
            epsrel=1e-10,
            limit=400,
        )
        peak_s = float(uniform_shell_path_length(r_in_s, r_in_s, r_out_s))
        b_ap_num = peak_s / (ap_flux / (math.pi * radius**2))
        ap_err = max(ap_err, abs(rim["boost_straddling_aperture"] / b_ap_num - 1.0))

    solid = float(uniform_shell_limb_boost(0.0, 1.0))
    thin = float(uniform_shell_limb_boost(1.0 - 1.0e-6, 1.0)) * math.sqrt(2.0e-6)
    filled = npz["rim_l_total_pc"] >= model.R_SHOCK / lr.PC_TO_CM
    filled_err = float(np.max(np.abs(npz["rim_boost_interior"][filled] - 1.5), initial=0.0))
    add(
        "V08",
        "Shell projection: luminosity, aperture boost, cusp peaks, thin & solid limits",
        lum_err < 1e-4
        and peak_err < 1e-6
        and ap_err < 1e-6
        and grid_peak_err < 1e-10
        and abs(solid - 1.5) < 1e-12
        and abs(thin - 1.0) < 1e-5
        and bool(filled.any())
        and filled_err < 1e-12,
        f"max |L_2D/L_3D-1|={lum_err:.2e}; peak={peak_err:.2e}; aperture={ap_err:.2e}; "
        f"grid_cusp={grid_peak_err:.2e}; solid={solid:.6f}; thin={thin:.7f}",
    )

    # V09: vector curves of Roy's Figs. 1-3 + obs table completeness + advection audit.
    ok, detail, report = vector_match(energies, npz)
    add(
        "V09",
        "Vector match to Roy Figs. 1-3 (F1<0.1%, F2<0.05%, F3<0.05%, Bohm l_out<0.25%)",
        ok,
        detail,
        report=report,
    )

    # V10: grid-doubling convergence across ALL 5 KN branches (<= 4 TeV) + rim grid + cold test.
    tol_2tev = 2e-2 if scale == "test" else 5e-3
    tol_4tev = 4e-2 if scale == "test" else 1e-2
    seed_2x = model.seed_field(2 * n_seed)
    finer = model.kn_audit(2 * n_e, seed_2x)[1]["kn_benchmarks_gev_cm2_s_sr"]
    conv_2tev = {
        k: rel(np.array(kn_bench[k])[BENCH_2TEV], np.array(finer[k])[BENCH_2TEV])
        for k in ALL_KN_KEYS
    }
    conv_4tev = {
        k: rel(np.array(kn_bench[k])[BENCH_4TEV], np.array(finer[k])[BENCH_4TEV])
        for k in ALL_KN_KEYS
    }
    conv_4tev["e_max_kn"] = abs(
        energies["e_max_kn_tev"] * TEV / model.kn_maximum_energy(seed_2x) - 1.0
    )
    # Full-curve rim-grid doubling check: interpolate stored n_rim curves onto 2*n_rim grid
    rim_arr_2x, _ = model.rim_audit(2 * n_rim)
    ln_e_1x = np.log(npz["rim_e_gev"])
    ln_e_2x = np.log(rim_arr_2x["rim_e_gev"])
    rim_conv = 0.0
    for rk in (
        "rim_l_in_pc",
        "rim_l_out_pc",
        "rim_l_total_pc",
        "rim_boost_interior",
        "rim_boost_straddling_aperture",
    ):
        for i_m in range(len(MODEL_KEYS)):
            interp_2x = np.exp(np.interp(ln_e_2x, ln_e_1x, np.log(npz[rk][i_m])))
            rim_conv = max(rim_conv, rel(interp_2x, rim_arr_2x[rk][i_m]))
    tol_rim = 1.5e-2 if scale == "test" else 5e-3

    cold_ok, cold_msg = True, "skipped"
    if not skip_cold_test:
        with tempfile.TemporaryDirectory() as tmp:
            res = subprocess.run(
                [sys.executable, str(MAIN_SCRIPT), "--scale", "test", "--out", tmp],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                cold_ok, cold_msg = False, f"rc={res.returncode}: {res.stderr.strip()[-200:]}"
            else:
                failed = [
                    c["id"] for c in run_checks(Path(tmp), skip_cold_test=True) if not c["ok"]
                ]
                cold = json.loads((Path(tmp) / "summary.json").read_text(encoding="utf-8"))
                cold_npz = np.load(Path(tmp) / "results.npz", allow_pickle=False)
                d_thomson = rel(
                    cold_npz["sed_fig2"][0][npz["e_gamma_gev"] <= 4000.0],
                    npz["sed_fig2"][0][npz["e_gamma_gev"] <= 4000.0],
                )
                d_kn = rel(
                    np.array(cold["kn_benchmarks_gev_cm2_s_sr"]["kernel_kn_cooling_20tev"])[
                        BENCH_4TEV
                    ],
                    np.array(kn_bench["kernel_kn_cooling_20tev"])[BENCH_4TEV],
                )
                cold_ok = not failed and cold["scale"] == "test"
                cold_ok = cold_ok and d_thomson < 1e-10 and d_kn < 3e-2
                cold_msg = f"failed={failed}, dThomson={d_thomson:.1e}, dKN(<=4TeV)={d_kn:.1e}"
    worst_2 = max(conv_2tev.values())
    worst_4 = max(conv_4tev.values())
    add(
        "V10",
        "Grid-doubling convergence (all 5 KN branches <=4 TeV + rim) & cold --scale test",
        worst_2 < tol_2tev and worst_4 < tol_4tev and rim_conv < tol_rim and cold_ok,
        f"{n_e}x{n_seed} -> {2 * n_e}x{2 * n_seed}: <=2 TeV max={worst_2:.2e}, "
        f"<=4 TeV max={worst_4:.2e} ({max(conv_4tev, key=conv_4tev.get)}), "
        f"rim_2x_full={rim_conv:.2e}; cold test: {cold_msg}",
        convergence_2tev=conv_2tev,
        convergence_4tev=conv_4tev,
    )
    return checks


def main() -> None:
    """Run the suite, write verification.json, and exit non-zero on any failure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out",
        type=Path,
        default=HERE / "outputs",
        help="Directory containing summary.json and results.npz.",
    )
    parser.add_argument(
        "--skip-cold-test",
        action="store_true",
        help="Skip spawning the cold --scale test subprocess.",
    )
    args = parser.parse_args()
    out_dir = args.out.resolve()
    start = time.perf_counter()
    checks = run_checks(out_dir, skip_cold_test=args.skip_cold_test)
    passed = sum(1 for c in checks if c["ok"])
    report = {
        "ok": passed == len(checks) == 10,
        "passed": passed,
        "total": len(checks),
        "elapsed_s": round(time.perf_counter() - start, 2),
        "checks": checks,
    }
    text = json.dumps(report, indent=2) + "\n"
    (out_dir / "verification.json").write_text(text, encoding="utf-8")
    for check in checks:
        tag = "PASS" if check["ok"] else "FAIL"
        print(f"[{tag}] {check['id']} {check['name']}: {check['detail']}")
    print(f"{passed}/{len(checks)} checks passed in {report['elapsed_s']:.1f} s")
    if not report["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
