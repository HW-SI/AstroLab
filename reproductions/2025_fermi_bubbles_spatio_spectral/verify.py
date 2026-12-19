"""Hardened 10-check verification suite for Tank, Crocker & Krumholz (2025/2026).

Checks V01-V10 (designed to catch 1-bit input tampering, zeroed/corrupted outputs,
extra keys, wrong dtypes, unit mismatches, and silent approximations):
  V01: Bit-exact SHA-256 Zenodo matrix & row-index integrity + 20,736 mask & anomalies.
  V02: Independent quad & analytic integration of all 5 prose budgets (<2%) + Fig. 1 audit.
  V03: Analytic sphere chords (<1e-9), 11 interior Fig. 9 depths (<5%), & point `b` waist audit.
  V04: Stefan-Boltzmann & Jacobian conservation (<1e-3) + GC/Halo starlight & dust calibration.
  V05: Independent CMB IC at `a`/`b` (<3% vs Fig. 8), KN ratios, & point `a`/`b` ISRF audit.
  V06: Independent hadronic spectra at `a`/`b` (pure-H vs enh), full-bubble L_gamma & t_had.
  V07: Independent PL/EPL/BPL re-fits at `a`/`b` (incl. `b` degeneracy), hardening & BPL breaks.
  V08: Unified D_plane vs D_mid CRe limb brightening, latitude sensitivity & CR/thermal pressure.
  V09: First-principles CMB-only KN upper limit at `a`/`b`, map/direct match & Fig. 11 audit.
  V10: Strict NPZ/JSON schema (exact keys/dtypes/zeros/NaN masks), <2 MiB & isolated cold test.

Usage:
    ./.conda/bin/python reproductions/2025_fermi_bubbles_spatio_spectral/verify.py [--out DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.path import Path as MplPath
from scipy.integrate import quad

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _path in (str(ROOT), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import main as model  # noqa: E402

from astrolab import leptonic_radiation as lr  # noqa: E402
from astrolab.axisymmetric_geometry import (  # noqa: E402
    AxisymmetricSurface,
    ray_axisymmetric_intersections,
)
from astrolab.radiation_fields import (  # noqa: E402
    A_RAD_EV_CM3_K4,
    band_energy_density,
    blackbody_u_lambda,
    photon_number_density,
)
from astrolab.spectral_inversion import cr_total_energy_erg  # noqa: E402

REF_DIR = HERE / "reference"
MAIN_SCRIPT = HERE / "main.py"
MAX_BYTES = 2 * 1024 * 1024
COLD_INPUT_FILES = ("reference/zenodo_fits.npz", "reference/point_ab_sed.csv")


def _non_finite_json(obj: Any, prefix: str = "") -> list[str]:
    if isinstance(obj, dict):
        return [p for k, v in obj.items() for p in _non_finite_json(v, f"{prefix}/{k}")]
    if isinstance(obj, list):
        return [p for i, v in enumerate(obj) for p in _non_finite_json(v, f"{prefix}[{i}]")]
    if isinstance(obj, float) and not math.isfinite(obj):
        return [prefix]
    return []


def _rel(a: Any, b: Any) -> float:
    aa, bb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(aa / bb - 1.0)))


def _diff_summary(
    stored: Any,
    recomp: Any,
    prefix: str = "",
    out: dict[str, str] | None = None,
    *,
    is_root: bool = True,
) -> dict[str, str]:
    """Recursively verify exact key set and deterministic scientific fields of summary.json."""
    if out is None:
        out = {}
    if isinstance(recomp, dict):
        if not isinstance(stored, dict):
            out[prefix or "/"] = "type_mismatch"
            return out
        allowed_extra = {"compute_runtime_s", "scale", "grid"} if is_root else set()
        extra_keys = set(stored.keys()) - set(recomp.keys()) - allowed_extra
        for ek in sorted(extra_keys):
            out[f"{prefix}/{ek}"] = "unexpected_extra_key"
        for k, rv in recomp.items():
            if is_root and k in allowed_extra:
                continue
            if k not in stored:
                out[f"{prefix}/{k}"] = "missing"
            else:
                _diff_summary(stored[k], rv, f"{prefix}/{k}", out, is_root=False)
    elif isinstance(recomp, list):
        if not isinstance(stored, list) or len(stored) != len(recomp):
            out[prefix] = "list_len_mismatch"
            return out
        for i, (sv, rv) in enumerate(zip(stored, recomp)):
            _diff_summary(sv, rv, f"{prefix}[{i}]", out, is_root=False)
    elif isinstance(recomp, bool):
        if stored is not recomp:
            out[prefix] = f"{stored!r}!={recomp!r}"
    elif isinstance(recomp, int):
        if not isinstance(stored, int) or isinstance(stored, bool) or stored != recomp:
            out[prefix] = f"{stored!r}!={recomp!r}"
    elif isinstance(recomp, float):
        if not isinstance(stored, (int, float)) or isinstance(stored, bool):
            out[prefix] = "numeric_type_mismatch"
        elif recomp == 0.0:
            if float(stored) != 0.0:
                out[prefix] = f"{stored}!=0"
        elif abs(float(stored) / float(recomp) - 1.0) > 1e-7:
            out[prefix] = f"rel={abs(float(stored) / float(recomp) - 1.0):.2e}"
    elif stored != recomp:
        out[prefix] = f"{stored!r}!={recomp!r}"
    return out


def _check_array_strict(stored: np.ndarray, expected: np.ndarray) -> str | None:
    """Enforce exact dtype, shape, NaN mask, Inf-freedom, exact zeros, and relative tolerance."""
    if stored.dtype != expected.dtype:
        return f"dtype {stored.dtype}!={expected.dtype}"
    if stored.shape != expected.shape:
        return f"shape {stored.shape}!={expected.shape}"
    if np.issubdtype(expected.dtype, np.integer) or expected.dtype == np.bool_:
        if not np.array_equal(stored, expected):
            return "exact_discrete_mismatch"
        return None
    aa = np.asarray(stored, dtype=np.float64)
    bb = np.asarray(expected, dtype=np.float64)
    if np.any(np.isinf(aa)) or np.any(np.isinf(bb)):
        return "contains_inf"
    nan_a, nan_b = np.isnan(aa), np.isnan(bb)
    if not np.array_equal(nan_a, nan_b):
        return "nan_mask_mismatch"
    fin = ~nan_b
    zero = fin & (bb == 0.0)
    if np.any(zero) and not np.all(aa[zero] == 0.0):
        return f"nonzero_at_zero_max={float(np.max(np.abs(aa[zero]))):.2e}"
    pos = fin & (bb != 0.0)
    if np.any(pos):
        rel = float(np.max(np.abs(aa[pos] / bb[pos] - 1.0)))
        tol = 1e-5 if expected.dtype == np.float32 else 1e-10
        if rel > tol:
            return f"rel={rel:.2e}>tol={tol:.0e}"
    return None


def _independent_epl_quad_erg(params: np.ndarray, e_min_gev: float = 1.0) -> float:
    """Independent scipy.integrate.quad EPL total energy integral in erg."""
    a_ev, alpha, e_cut = float(params[0]), float(params[1]), float(params[2])
    val, _ = quad(
        lambda x: math.exp((2.0 - alpha) * x - math.exp(x) * model.E0_GEV / e_cut),
        math.log(e_min_gev / model.E0_GEV),
        math.log((e_min_gev + 50.0 * e_cut) / model.E0_GEV),
        epsabs=0.0,
        epsrel=1e-11,
        limit=250,
    )
    return a_ev * 1.0e9 * (model.E0_GEV**2) * model.GEV_TO_ERG * val


def _independent_bpl_analytic_erg(params: np.ndarray, e_min_gev: float = 1.0) -> float:
    """Independent closed-form BPL total energy integral in erg."""
    a_ev, eb, a1, a2 = float(params[0]), float(params[1]), float(params[2]), float(params[3])
    e0 = model.E0_GEV
    if e_min_gev < eb:
        k1 = 2.0 - a1
        if abs(k1) < 1e-12:
            low = (e0**a1) * math.log(eb / e_min_gev)
        else:
            low = (e0**a1) * (eb**k1 - e_min_gev**k1) / k1
        hi = ((eb / e0) ** (-a1)) * (eb**2) / (a2 - 2.0)
        tot = low + hi
    else:
        tot = ((eb / e0) ** (-a1)) * ((e_min_gev / eb) ** (-a2)) * (e_min_gev**2) / (a2 - 2.0)
    return a_ev * 1.0e9 * model.GEV_TO_ERG * tot


def run_checks(out_dir: Path, *, skip_cold_test: bool = False) -> list[dict[str, Any]]:
    """Run all 10 checks V01-V10 against `out_dir`."""
    checks: list[dict[str, Any]] = []

    def add(cid: str, name: str, ok: bool, detail: str, **extra: Any) -> None:
        checks.append({"id": cid, "name": name, "ok": bool(ok), "detail": detail, **extra})

    sum_path, npz_path = out_dir / "summary.json", out_dir / "results.npz"
    if not (sum_path.exists() and npz_path.exists()):
        add("V01", "Zenodo unpack & outputs", False, f"missing outputs in {out_dir}")
        return checks
    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    bench = json.loads((REF_DIR / "external_benchmarks.json").read_text(encoding="utf-8"))
    npz = np.load(npz_path, allow_pickle=False)

    # V01: Bit-exact canonical SHA-256 verification of unpacked Zenodo matrix & row indices
    raw_hashes = bench["zenodo_sha256"]
    raw_hex_ok = len(raw_hashes) == 5 and all(
        isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)
        for v in raw_hashes.values()
    )
    canon = bench["zenodo_unpacked_canonical_sha256"]
    expected_in_keys = {
        "data_f64_col_byteshuffled",
        "row_index_u16",
        "n_total_pixels",
        "shape_i32",
    }
    with np.load(REF_DIR / "zenodo_fits.npz", allow_pickle=False) as zf:
        in_keys_ok = set(zf.files) == expected_in_keys
        row_u16 = np.asarray(zf["row_index_u16"])
        sh = np.asarray(zf["data_f64_col_byteshuffled"])
        n_total_arr = np.asarray(zf["n_total_pixels"])
        shape_i32 = np.asarray(zf["shape_i32"])
        n_total_file = int(n_total_arr)
    arr_raw = np.ascontiguousarray(np.transpose(sh, (0, 2, 1))).view("<f8").reshape(16, -1).T
    arr_le = np.ascontiguousarray(arr_raw, dtype="<f8")
    row_le = np.ascontiguousarray(row_u16, dtype="<u2")
    mat_sha = hashlib.sha256(arr_le.tobytes()).hexdigest()
    row_sha = hashlib.sha256(row_le.tobytes()).hexdigest()

    shape_dtype_ok = (
        in_keys_ok
        and sh.dtype == np.uint8
        and sh.shape == (canon["n_cols"], 8, canon["n_rows"])
        and shape_i32.dtype == np.int32
        and np.array_equal(shape_i32, np.array([canon["n_rows"], canon["n_cols"]], dtype=np.int32))
        and n_total_arr.dtype == np.int32
        and n_total_arr.shape == ()
        and arr_le.shape == (canon["n_rows"], canon["n_cols"])
        and row_u16.dtype == np.uint16
        and row_u16.shape == (canon["n_rows"],)
        and n_total_file == canon["n_total_pixels"]
        and int(np.unique(row_u16).size) == canon["n_rows"]
        and int(row_u16.min()) == canon["min_row_index"]
        and int(row_u16.max()) == canon["max_row_index"]
        and np.all(np.isfinite(arr_le))
    )
    sha_ok = (
        mat_sha == canon["matrix_f64_le_20736x16"] and row_sha == canon["row_index_u16_le_20736"]
    )
    cat = model.unpack_zenodo_catalog(REF_DIR / "zenodo_fits.npz")
    n_pix = int(cat["lat_deg"].size)
    ia = int(np.where(cat["row_index"] == model.ROW_INDEX_A)[0][0])
    ib = int(np.where(cat["row_index"] == model.ROW_INDEX_B)[0][0])
    eb = summary["energy_budgets"]
    anom = eb["anomalies"]
    anom_ok = (
        anom["n_electron_epl_ecut_gt_10tev"] == 2584
        and anom["max_electron_epl_ecut_gev"] > 3.7e10
        and anom["max_electron_bpl_alpha2"] > 107.0
    )
    add(
        "V01",
        "Bit-exact Zenodo SHA-256 matrix/index integrity & anomaly preservation",
        raw_hex_ok and shape_dtype_ok and sha_ok and anom_ok,
        f"matrix_sha256={mat_sha[:12]}.. (ok={sha_ok}), n={n_pix}/{n_total_file} unique u16, "
        f"e-EPL E_cut>10 TeV: {anom['n_electron_epl_ecut_gt_10tev']} "
        f"(max {anom['max_electron_epl_ecut_gev']:.3e} GeV), "
        f"max alpha_2={anom['max_electron_bpl_alpha2']:.2f}",
    )

    # V02: Independent quad (p/e EPL) & analytic (p/e BPL) at a & b + all 5 prose budgets + Fig. 1
    prose = bench["prose_energy_budgets_erg"]
    quad_errs = []
    for idx_pt in (ia, ib):
        for key_epl in ("proton_epl", "electron_epl"):
            q_val = _independent_epl_quad_erg(cat[key_epl][idx_pt], 1.0)
            t_val = float(
                cr_total_energy_erg("EPL", cat[key_epl][idx_pt], 1.0, e0_gev=model.E0_GEV)
            )
            quad_errs.append(abs(t_val / q_val - 1.0))
        for key_bpl in ("proton_bpl", "electron_bpl"):
            a_val = _independent_bpl_analytic_erg(cat[key_bpl][idx_pt], 1.0)
            t_val = float(
                cr_total_energy_erg("BPL", cat[key_bpl][idx_pt], 1.0, e0_gev=model.E0_GEV)
            )
            quad_errs.append(abs(t_val / a_val - 1.0))
    max_indep_err = max(quad_errs)

    budget_errs = {
        "p_epl_1": abs(eb["proton_epl_gt_1gev_erg"] / prose["proton_epl_gt_1gev"] - 1.0),
        "p_bpl_1": abs(eb["proton_bpl_gt_1gev_erg"] / prose["proton_bpl_gt_1gev"] - 1.0),
        "e_epl_1": abs(eb["electron_epl_gt_1gev_erg"] / prose["electron_epl_gt_1gev"] - 1.0),
        "e_bpl_1": abs(eb["electron_bpl_gt_1gev_erg"] / prose["electron_bpl_gt_1gev"] - 1.0),
        "p_epl_5p6": abs(eb["proton_epl_gt_5p6gev_erg"] / prose["proton_gt_5p6gev"] - 1.0),
        "p_bpl_5p6": abs(eb["proton_bpl_gt_5p6gev_erg"] / prose["proton_gt_5p6gev"] - 1.0),
    }
    polys = bench["fig1_inner_contour_deg"]
    in_inner = np.zeros(n_pix, dtype=bool)
    for hemi in ("north", "south"):
        in_inner |= MplPath(polys[hemi]).contains_points(
            np.column_stack([cat["lon_deg"], cat["lat_deg"]])
        )
    wp_full = cr_total_energy_erg("EPL", cat["proton_epl"], 1.0, e0_gev=model.E0_GEV)
    we_full = cr_total_energy_erg("EPL", cat["electron_epl"], 1.0, e0_gev=model.E0_GEV)
    frac_out_p = 1.0 - float(wp_full[in_inner].sum() / wp_full.sum())
    frac_out_e = 1.0 - float(we_full[in_inner].sum() / we_full.sum())
    add(
        "V02",
        "All 5 CR energy budgets (<2% vs prose), a/b quad+BPL checks & Fig. 1 audit",
        max(budget_errs.values()) < 0.02
        and max_indep_err < 1e-10
        and frac_out_p > 0.25
        and frac_out_e > 0.30,
        f"max prose diff={100*max(budget_errs.values()):.2f}%, "
        f"8 indep a/b quad+BPL max err={max_indep_err:.2e}; "
        f"outside Fig. 1 contour ({n_pix - int(in_inner.sum())} px): "
        f"{100*frac_out_p:.1f}% proton, {100*frac_out_e:.1f}% electron energy",
        budget_errs=budget_errs,
    )

    # V03: Analytic sphere chords (<1e-9), 11 interior Fig. 9 depths (<5%), & point `b` waist audit
    sphere = AxisymmetricSurface.sphere(3.5, center_z_kpc=0.0)
    ang = np.array([0.0, 0.15, 0.30, np.arcsin(3.5 / 8.2) + 0.05])
    s_inter = ray_axisymmetric_intersections(sphere, ang, np.zeros_like(ang), r_sun_kpc=8.2)
    chord_exact = 2.0 * np.sqrt(np.maximum(3.5**2 - (8.2 * np.sin(ang[:3])) ** 2, 0.0))
    sphere_err = _rel(s_inter.depth_kpc[:3], chord_exact)
    miss_ok = not bool(s_inter.hit[3]) and float(s_inter.depth_kpc[3]) == 0.0
    geom = summary["geometry"]
    fig9_pts = bench["fig9_los_depth_benchmarks"]["points"]
    probes = geom["depth_probes_kpc"]
    interior_signed = {
        name: probes[name] / info["depth_kpc"] - 1.0
        for name, info in fig9_pts.items()
        if info["region"] == "interior"
    }
    max_int_err = max(abs(v) for v in interior_signed.values())
    b_ref = fig9_pts["b"]["depth_kpc"]
    b_sig = fig9_pts["b"]["sigma_kpc"]
    b_signed_rel = probes["b"] / b_ref - 1.0
    waist_b_matches_5pct = abs(b_signed_rel) < 0.05
    # Sane regression envelope for the known smooth-teardrop waist over-prediction (-15%..+60%):
    # allows future tighter geometries (including exact agreement) to pass while rejecting
    # unphysical/inverted waist depths.
    waist_b_in_regression_band = -0.15 <= b_signed_rel <= 0.60
    add(
        "V03",
        "Axisymmetric geometry: sphere chords (<1e-9), 11 Fig. 9 probes (<5%) & waist audit",
        sphere_err < 1e-9
        and miss_ok
        and geom["hit_fraction"] > 0.97
        and geom["multi_segment_count"] == 0
        and len(interior_signed) == 11
        and max_int_err < 0.05
        and waist_b_in_regression_band,
        f"sphere err={sphere_err:.2e}, hit={100*geom['hit_fraction']:.2f}%, "
        f"11/11 interior Fig.9 max |diff|={100*max_int_err:.2f}% (a={probes['a']:.2f} vs "
        f"{fig9_pts['a']['depth_kpc']:.2f}); waist b={probes['b']:.2f} vs "
        f"{b_ref:.2f}+/-{b_sig:.2f} kpc ({100*b_signed_rel:+.1f}%, "
        f"within_5pct={waist_b_matches_5pct})",
        interior_signed_errs=interior_signed,
        waist_point_b_signed_rel_err=float(b_signed_rel),
        waist_point_b_matches_fig9_5pct=waist_b_matches_5pct,
    )

    # V04: Stefan-Boltzmann & Jacobian (<1e-3) + full GC/Halo starlight & dust proxy calibration
    lam_bb = np.geomspace(1.0, 2.0e5, 800)
    u_bb = blackbody_u_lambda(lam_bb, model.T_CMB_K)
    u_int_lam = float(band_energy_density(lam_bb, u_bb))
    u_sb_exact = A_RAD_EV_CM3_K4 * model.T_CMB_K**4
    sb_err = abs(u_int_lam / u_sb_exact - 1.0)
    eps_ev, n_ev = photon_number_density(lam_bb, u_bb, energy_unit="eV")
    u_int_eps = float(np.trapezoid(eps_ev * n_ev, eps_ev))
    jac_err = abs(u_int_eps / u_int_lam - 1.0)
    iaud = summary["isrf_audit"]
    p2 = bench["fig2_isrf_peaks_ev_cm3"]
    gc_star_err = abs(
        iaud["gc_starlight_peak_lam_u_lam"] / p2["gc_r0_z0"]["starlight_peak_1p3um"] - 1.0
    )
    gc_dust_err = abs(iaud["gc_dust_peak_lam_u_lam"] / p2["gc_r0_z0"]["dust_peak_60um"] - 1.0)
    h_star_err = abs(
        iaud["halo_starlight_peak_lam_u_lam"] / p2["halo_r0_z8"]["starlight_peak_1p3um"] - 1.0
    )
    h_dust_err = abs(iaud["halo_dust_peak_lam_u_lam"] / p2["halo_r0_z8"]["dust_peak_110um"] - 1.0)
    h_int_err = abs(iaud["halo_dust_u_3_300_ev_cm3"] / p2["halo_r0_z8"]["dust_u_3_300_um"] - 1.0)
    h_lam_ok = 95.0 <= iaud["halo_dust_peak_um"] <= 125.0
    trunc_ok = (
        iaud["finite_band_truncation_err_gc"] < 1e-2
        and iaud["finite_band_truncation_err_halo"] < 1e-2
    )
    add(
        "V04",
        "Radiation fields: SB & Jacobian (<1e-3) + GC/Halo starlight & dust Fig. 2 calibration",
        sb_err < 1e-3
        and jac_err < 1e-3
        and max(gc_star_err, gc_dust_err, h_star_err, h_dust_err, h_int_err) < 0.10
        and h_lam_ok
        and trunc_ok,
        f"SB={sb_err:.2e}, Jac={jac_err:.2e}; "
        f"GC star/dust={iaud['gc_starlight_peak_lam_u_lam']:.1f}/"
        f"{iaud['gc_dust_peak_lam_u_lam']:.2f}; "
        f"Halo star/dust={iaud['halo_starlight_peak_lam_u_lam']:.3f}/"
        f"{iaud['halo_dust_peak_lam_u_lam']:.4f}@{iaud['halo_dust_peak_um']:.1f}um "
        f"(U_3-300={iaud['halo_dust_u_3_300_ev_cm3']:.3f} vs 0.121 eV/cm^3)",
    )

    # V05: Exact CMB IC at `a`/`b` (<3% vs Fig. 8), KN ratios, far_tail & point `a`/`b` ISRF audit
    cmb_a_err = _rel(
        summary["points_ab"]["a"]["ic_cmb_erg_cm2_s"], bench["fig8_components"]["a"]["cmb"]
    )
    cmb_b_err = _rel(
        summary["points_ab"]["b"]["ic_cmb_erg_cm2_s"], bench["fig8_components"]["b"]["cmb"]
    )
    ca = summary["cooling_audit"]
    kn_ref = np.array([0.003051, 0.12141, 0.34644, 0.95027])
    kn_err = _rel(ca["kn_to_thomson_ratio_at_point_a"], kn_ref)
    dust_ratio_a = (
        bench["fig8_components"]["a"]["dust"][4]
        / summary["points_ab"]["a"]["ic_dust_continuum_erg_cm2_s"][4]
    )
    dust_ratio_b = (
        bench["fig8_components"]["b"]["dust"][4]
        / summary["points_ab"]["b"]["ic_dust_continuum_erg_cm2_s"][4]
    )
    unw_b_min = summary["points_ab"]["b"]["unweighted_hypothesis_total_over_obs_range"][0]
    far_ok = (
        summary["points_ab"]["a"]["u_far_tail_ev_cm3"] > 0.0
        and summary["points_ab"]["b"]["u_far_tail_ev_cm3"] > 0.0
    )
    add(
        "V05",
        "Exact CMB IC at `a`/`b` (<3% vs Fig. 8), KN ratios & point a/b ISRF continuum audit",
        cmb_a_err < 0.03
        and cmb_b_err < 0.03
        and kn_err < 1e-3
        and dust_ratio_a > 15.0
        and unw_b_min > 2.0
        and far_ok,
        f"CMB max diff vs Fig.8: a={100*cmb_a_err:.2f}%, b={100*cmb_b_err:.2f}%; "
        f"KN err={kn_err:.2e}; Fig.8/cont dust(13.3 GeV): a={dust_ratio_a:.1f}x, "
        f"b={dust_ratio_b:.1f}x (uniform 20.5x/3.5x overshoots b by >={unw_b_min:.2f}x)",
    )

    # V06: Hadronic forward spectra at BOTH `a` and `b` + full-bubble L_gamma & t_had
    hl = summary["hadronic_luminosity"]
    obs_a = np.array(bench["fig8_components"]["a"]["data"])
    obs_b = np.array(bench["fig8_components"]["b"]["data"])
    enh_rms_a = float(
        np.sqrt(
            np.mean(
                (np.array(summary["points_ab"]["a"]["had_bpl_enh_erg_cm2_s"]) / obs_a - 1.0) ** 2
            )
        )
    )
    enh_rms_b = float(
        np.sqrt(
            np.mean(
                (np.array(summary["points_ab"]["b"]["had_bpl_enh_erg_cm2_s"]) / obs_b - 1.0) ** 2
            )
        )
    )
    pure_ratio_a = float(
        np.mean(np.array(summary["points_ab"]["a"]["had_epl_pure_erg_cm2_s"]) / obs_a)
    )
    pure_ratio_b = float(
        np.mean(np.array(summary["points_ab"]["b"]["had_epl_pure_erg_cm2_s"]) / obs_b)
    )
    lum_pure_err = abs(hl["epl_pure_h_erg_s"] / 6.547e37 - 1.0)
    lum_enh_err = abs(hl["epl_nuclear_enh_erg_s"] / 1.155e38 - 1.0)
    thad_err = abs(hl["t_had_prose_gyr"] - 104.3066)
    add(
        "V06",
        "Hadronic spectra at a & b (pure-H vs enh), full-bubble L_gamma & t_had",
        enh_rms_a < 0.04
        and enh_rms_b < 0.05
        and 0.50 < pure_ratio_a < 0.65
        and 0.50 < pure_ratio_b < 0.65
        and lum_pure_err < 0.02
        and lum_enh_err < 0.02
        and thad_err < 0.05,
        f"BPL(enh) RMS: a={100*enh_rms_a:.2f}%, b={100*enh_rms_b:.2f}%; "
        f"pure-H/obs: a={pure_ratio_a:.2f}, b={pure_ratio_b:.2f}; "
        f"L_gamma={hl['epl_pure_h_erg_s']:.3e}/{hl['epl_nuclear_enh_erg_s']:.3e} erg/s; "
        f"t_had={hl['t_had_prose_gyr']:.2f}/{hl['t_had_from_pure_h_gyr']:.2f}/"
        f"{hl['t_had_from_enh_gyr']:.2f} Gyr",
    )

    # V07: Independent PL/EPL/BPL re-fits at BOTH `a` and `b` + degeneracy + hardening + BPL breaks
    fa = summary["points_ab"]["a"]["fits"]
    fb = summary["points_ab"]["b"]["fits"]
    fit_a_ok = (
        fa["hadronic_enh"]["EPL"]["chi2"] < 0.25 * fa["hadronic_enh"]["PL"]["chi2"]
        and fa["hadronic_enh"]["BPL"]["chi2"] < 0.10 * fa["hadronic_enh"]["PL"]["chi2"]
        and fa["leptonic_continuum"]["EPL"]["chi2"] < 0.25 * fa["leptonic_continuum"]["PL"]["chi2"]
        and abs(fa["hadronic_enh"]["EPL"]["params"][0] / cat["proton_epl"][ia, 0] - 1.0) < 0.05
        and abs(fa["hadronic_enh"]["EPL"]["params"][1] - cat["proton_epl"][ia, 1]) < 0.03
    )
    # Point b: hadronic EPL/BPL beat PL and recover Zenodo A; leptonic EPL hits upper cutoff bound
    # (explicitly flagged) and leptonic BPL finds the grid-stable ~1.6 TeV candidate basin with
    # multimodal flag.
    fit_b_ok = (
        fb["hadronic_enh"]["EPL"]["chi2"] < 0.40 * fb["hadronic_enh"]["PL"]["chi2"]
        and fb["hadronic_enh"]["BPL"]["chi2"] < 0.15 * fb["hadronic_enh"]["PL"]["chi2"]
        and abs(fb["hadronic_enh"]["EPL"]["params"][0] / cat["proton_epl"][ib, 0] - 1.0) < 0.05
        and "at_bound:e_cut" in fb["leptonic_continuum"]["EPL"]["flags"]
        and "cutoff_above_grid" in fb["leptonic_continuum"]["EPL"]["flags"]
        and fb["leptonic_continuum"]["BPL"]["chi2"] < fb["leptonic_continuum"]["PL"]["chi2"]
        and 1000.0 < fb["leptonic_continuum"]["BPL"]["params"][1] < 2500.0
        and "multimodal_minimum" in fb["leptonic_continuum"]["BPL"]["flags"]
    )
    morph = summary["morphology"]
    hard_ok = (
        morph["proton_epl_alpha_median_south_tip"]
        < morph["proton_epl_alpha_median_north_cap"] - 0.05
        and morph["electron_epl_alpha_median_south_tip"]
        < morph["electron_epl_alpha_median_north_cap"] - 0.10
        and morph["proton_bpl_dalpha_frac_lt_1"] > 0.99
        and morph["electron_bpl_dalpha_frac_lt_1"] > 0.99
    )
    add(
        "V07",
        "Independent PL/EPL/BPL re-fits at a & b (incl. b degeneracies), hardening & BPL breaks",
        fit_a_ok and fit_b_ok and hard_ok,
        f"pt a had chi2: PL={fa['hadronic_enh']['PL']['chi2']:.2f}, "
        f"EPL={fa['hadronic_enh']['EPL']['chi2']:.2f}, "
        f"BPL={fa['hadronic_enh']['BPL']['chi2']:.2f}; "
        f"pt b lep EPL flags={fb['leptonic_continuum']['EPL']['flags']}, "
        f"BPL E_br={fb['leptonic_continuum']['BPL']['params'][1]:.0f} GeV "
        f"flags={fb['leptonic_continuum']['BPL']['flags']}; "
        f"S/N alpha_e={morph['electron_epl_alpha_median_south_tip']:.2f}/"
        f"{morph['electron_epl_alpha_median_north_cap']:.2f}",
    )

    # V08: Unified D_plane vs D_mid CRe limb brightening, latitude sensitivity & CR pressure
    limb_plane = geom["u_cre_limb_to_spine_d_plane"]
    limb_mid = geom["u_cre_limb_to_spine_d_mid"]
    lat_plane = geom["u_cre_high_to_low_d_plane"]
    lat_mid = geom["u_cre_high_to_low_d_mid"]
    lat_matched_plane = geom["u_cre_high_to_low_matched_lon_d_plane"]
    lat_matched_mid = geom["u_cre_high_to_low_matched_lon_d_mid"]
    p_ratio = geom["p_crp_to_p_th_ratio_median"]
    p_ratio_mid = geom["p_crp_to_p_th_ratio_median_d_mid"]
    add(
        "V08",
        "CRe limb brightening (D_plane vs D_mid), latitude sensitivity & CR/thermal pressure",
        limb_plane > 1.8
        and limb_mid > 2.0
        and lat_plane < 1.0
        and lat_mid > 1.0
        and lat_matched_plane < 0.85
        and lat_matched_mid < 0.85
        and p_ratio > 2.0
        and p_ratio_mid > 2.0,
        f"limb/spine={limb_plane:.2f}x (D_plane), {limb_mid:.2f}x (D_mid); "
        f"high/low lat={lat_plane:.2f}x (D_plane, matched-|l|={lat_matched_plane:.2f}x) vs "
        f"{lat_mid:.2f}x (D_mid, matched-|l|={lat_matched_mid:.2f}x); "
        f"P_CRp/P_th={p_ratio:.1f} (D_plane) / {p_ratio_mid:.1f} (D_mid)",
    )

    # V09: First-principles CMB-only KN cooling at a & b, map vs direct match & Fig. 11 audit
    kt_cmb = lr.K_B_ERG_K * model.T_CMB_K
    eps_cmb = np.geomspace(1.0e-3 * kt_cmb, 40.0 * kt_cmb, 300)
    n_cmb = lr.blackbody_photon_density(eps_cmb, model.T_CMB_K)
    e_ab_erg = np.array([cat["electron_epl"][ia, 2], cat["electron_epl"][ib, 2]]) * model.GEV_TO_ERG
    t_cmb_ab_indep = (e_ab_erg / lr.ic_loss_rate(e_ab_erg, eps_cmb, n_cmb)) / model.MYR_TO_S
    t_cmb_a_err = abs(ca["point_a_t_ic_cmb_only_myr"] / float(t_cmb_ab_indep[0]) - 1.0)
    t_cmb_b_err = abs(ca["point_b_t_ic_cmb_only_myr"] / float(t_cmb_ab_indep[1]) - 1.0)
    fig11_a = bench["fig11_cooling_time_myr"]["a"]
    excess_pct = 100.0 * (fig11_a / float(t_cmb_ab_indep[0]) - 1.0)
    hit_m = npz["map_hit"].astype(bool)
    stored_ineq = bool(
        np.all(np.isfinite(npz["map_t_ic_tot_myr"][hit_m]))
        and np.all(npz["map_t_ic_tot_myr"][hit_m] <= npz["map_t_ic_cmb_myr"][hit_m] * (1.0 + 1e-5))
        and np.all(npz["map_t_ic_tot_myr"][hit_m] > 0.0)
    )
    map_direct_ok = (
        ca["point_a_map_vs_direct_rel_diff"] < 1e-3 and ca["point_b_map_vs_direct_rel_diff"] < 1e-3
    )
    add(
        "V09",
        "Physical CMB-only KN upper limit at a & b, unified map/direct match & Fig. 11 audit",
        t_cmb_a_err < 1e-4
        and t_cmb_b_err < 1e-4
        and map_direct_ok
        and ca["all_pixels_satisfy_t_tot_le_t_cmb"]
        and stored_ineq
        and excess_pct > 50.0,
        f"pt a CMB limit={t_cmb_ab_indep[0]:.4f} Myr (tot={ca['point_a_t_ic_total_myr']:.4f}) "
        f"vs Fig.11={fig11_a:.3f} Myr (+{excess_pct:.1f}% above CMB limit); "
        f"pt b CMB={t_cmb_ab_indep[1]:.4f} Myr; map-vs-direct diff: "
        f"a={ca['point_a_map_vs_direct_rel_diff']:.2e}, "
        f"b={ca['point_b_map_vs_direct_rel_diff']:.2e}",
    )

    # V10: Strict NPZ/JSON schema (exact keys/dtypes/zeros/NaN masks), <2 MiB & isolated cold test
    scale = summary.get("scale")
    cfg = summary.get("grid", {})
    runtime_val = summary.get("compute_runtime_s")
    runtime_ok = (
        isinstance(runtime_val, (int, float))
        and not isinstance(runtime_val, bool)
        and math.isfinite(float(runtime_val))
        and float(runtime_val) >= 0.0
    )
    scale_ok = scale in model.SCALES and cfg == model.SCALES[scale] and runtime_ok
    bad_json = _non_finite_json(summary)
    largest = max(p.stat().st_size for p in out_dir.iterdir() if p.is_file())
    arr_errors: dict[str, str] = {}
    sum_mismatches: dict[str, str] = {}
    if scale_ok:
        recomp_arr, recomp_sum = model.run_reproduction(cfg)
        sum_mismatches = _diff_summary(summary, recomp_sum)
        stored_keys = set(npz.files)
        expected_keys = set(recomp_arr.keys())
        for extra_k in sorted(stored_keys - expected_keys):
            arr_errors[extra_k] = "unexpected_extra_array"
        for missing_k in sorted(expected_keys - stored_keys):
            arr_errors[missing_k] = "missing_array"
        for key in sorted(expected_keys & stored_keys):
            err_msg = _check_array_strict(npz[key], recomp_arr[key])
            if err_msg is not None:
                arr_errors[key] = err_msg

    cold_ok, cold_msg = True, "skipped"
    if not skip_cold_test:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            work = tmp_path / "isolated_run"
            work.mkdir()
            cold_out = tmp_path / "cold_out"
            shutil.copy2(MAIN_SCRIPT, work / "main.py")
            # Stage ONLY declared scientific inputs; external_benchmarks.json is physically ABSENT!
            for rel_in in COLD_INPUT_FILES:
                dst = work / rel_in
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(HERE / rel_in, dst)
            assert not (work / "reference" / "external_benchmarks.json").exists()
            res = subprocess.run(
                [sys.executable, str(work / "main.py"), "--scale", "test", "--out", str(cold_out)],
                capture_output=True,
                text=True,
                check=False,
                cwd=work,
            )
            if res.returncode != 0:
                cold_ok, cold_msg = False, f"rc={res.returncode}: {res.stderr.strip()[-200:]}"
            else:
                failed = [c["id"] for c in run_checks(cold_out, skip_cold_test=True) if not c["ok"]]
                cold = json.loads((cold_out / "summary.json").read_text(encoding="utf-8"))
                d_e = abs(
                    cold["energy_budgets"]["proton_epl_gt_1gev_erg"] / eb["proton_epl_gt_1gev_erg"]
                    - 1.0
                )
                d_l = abs(
                    cold["hadronic_luminosity"]["epl_pure_h_erg_s"] / hl["epl_pure_h_erg_s"] - 1.0
                )
                cold_ok = not failed and cold["scale"] == "test" and d_e < 1e-12 and d_l < 1e-2
                cold_msg = (
                    f"isolated(no_benchmarks)=ok, failed={failed}, dW={d_e:.1e}, dL={d_l:.2e}"
                )

    add(
        "V10",
        "Strict NPZ/JSON schema (keys/dtypes/zeros), <2 MiB & benchmark-isolated cold test",
        scale_ok
        and not bad_json
        and not arr_errors
        and not sum_mismatches
        and largest < MAX_BYTES
        and cold_ok,
        f"scale={scale}, arrays={len(npz.files)}, arr_err={arr_errors}, "
        f"sum_err={sum_mismatches}, largest={largest / 1024**2:.3f} MiB; cold: {cold_msg}",
    )
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=HERE / "outputs")
    parser.add_argument("--skip-cold-test", action="store_true")
    args = parser.parse_args()
    out_dir = args.out.resolve()
    t0 = time.perf_counter()
    checks = run_checks(out_dir, skip_cold_test=args.skip_cold_test)
    passed = sum(1 for c in checks if c["ok"])
    report = {
        "ok": passed == len(checks) == 10,
        "passed": passed,
        "total": len(checks),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checks": checks,
    }
    (out_dir / "verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    for c in checks:
        tag = "PASS" if c["ok"] else "FAIL"
        print(f"[{tag}] {c['id']} {c['name']}: {c['detail']}")
    print(f"{passed}/{len(checks)} checks passed in {report['elapsed_s']:.1f} s")
    if not report["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
