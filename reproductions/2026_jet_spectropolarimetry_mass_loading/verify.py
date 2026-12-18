"""Hardened independent 10-check verification suite for Hughes et al. (2026) reproduction."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import quad
from scipy.optimize import curve_fit
from scipy.special import gamma as gamma_fn
from scipy.special import gammainc
from scipy.stats import beta as beta_dist

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from astrolab.faraday_mass_loading import (  # noqa: E402
    C_CGS,
    E_CHARGE_ESU,
    K_RM_MG_PC,
    K_RM_RAD_M2_CGS,
    KPC_TO_CM,
    M_E_CGS,
    M_P_CGS,
    MJY_TO_CGS,
    accreted_mass_budget,
    compact_jet_photosphere_diameter,
    electron_acceleration_efficiency,
    faraday_mass_fraction,
    faraday_rotating_density_and_mass,
    relativistic_rotativity_ratio,
    ssa_sphere_equipartition,
    ssa_sphere_peak_tau,
    turbulent_depolarization_b_parallel,
)
from astrolab.faraday_spectropolarimetry import (  # noqa: E402
    QUComponent,
    _pack_cartesian_components,
    _unpack_cartesian_params,
    evaluate_qu_model,
    flag_stokes_rfi_channels,
    frequency_to_lambda_sq,
    gaussian_qu_log_likelihood,
    ricean_debias_linear_pol,
    rm_clean_1d,
    rm_synthesis,
    super_gaussian_containment_width,
    super_gaussian_pdf,
)
from astrolab.jet_synchrotron import equipartition_jet_base  # noqa: E402

HERE = Path(__file__).resolve().parent
REF_DIR = HERE / "reference"
MAIN_SCRIPT = HERE / "main.py"

EXPECTED_SCALES: dict[str, dict[str, int]] = {
    "test": {"n_mc": 8_000, "n_starts": 6, "n_phi": 401, "max_nfev": 1600, "seed": 202607},
    "default": {"n_mc": 40_000, "n_starts": 12, "n_phi": 801, "max_nfev": 2000, "seed": 202607},
    "paper": {"n_mc": 100_000, "n_starts": 16, "n_phi": 801, "max_nfev": 2400, "seed": 202607},
}

EPOCH_TAGS = ("20230904", "20230923", "20231006", "20231014", "20231016", "20231022")

EXPECTED_MODELS_BY_EPOCH: dict[str, set[str]] = {
    "20230904": {"S", "SS", "P"},
    "20230923": {"S", "SS", "SSS", "ST", "PP"},
    "20231006": {"S", "SSSSSS", "ST", "STT", "STTT", "PPP"},
    "20231014": {"S", "SSSS", "ST", "SSTT", "STTT", "PPPP"},
    "20231016": {"S", "SS", "ST", "PP"},
    "20231022": {"S", "SS", "P"},
}

EPOCH_FIT_BOUNDS: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "20230904": ((-150.0, 150.0), (-8.0, 2.0)),
    "20230923": ((-150.0, 150.0), (-8.0, 0.0)),
    "20231006": ((-150.0, 150.0), (-9.0, -2.0)),
    "20231014": ((-250.0, 250.0), (-9.0, 0.0)),
    "20231016": ((-150.0, 150.0), (-9.0, 0.0)),
    "20231022": ((-150.0, 150.0), (-8.0, 0.0)),
}

BURRIDGE_BETA_A = 4.71696
BURRIDGE_BETA_B = 30.00000
BURRIDGE_BETA_LOC = 2.41143
BURRIDGE_BETA_SCALE = 23.79047

MC_FIELDS = (
    "d_kpc",
    "p_idx",
    "f_mjy",
    "gmin",
    "gmax",
    "ratio_eb",
    "gamma_char",
    "b_perp_mG",
    "radius_cm",
    "diameter_cm",
    "l_cj_cm",
    "b_parallel_mG",
    "n_e_rel_cm3",
    "n_e_rot_cm3",
    "m_rot_cube_g",
    "m_rot_sph_g",
    "f_rot_cube",
    "f_rot_sph",
    "eps_k1",
    "eps_k03",
    "eps_k01",
)


def _is_strict_number(val: Any) -> bool:
    """Accept ONLY real finite numeric types (reject bool, str, complex, None, NaN, Inf)."""
    if isinstance(val, bool):
        return False
    if not isinstance(val, (int, float, np.integer, np.floating)):
        return False
    return math.isfinite(float(val))


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, bool)


def _is_strict_bool(val: Any) -> bool:
    return isinstance(val, bool)


def _fmt(val: Any, spec: str = ".2f") -> str:
    return format(float(val), spec) if _is_strict_number(val) else repr(val)


def _safe_abs_diff(a: Any, b: Any) -> float:
    if not (_is_strict_number(a) and _is_strict_number(b)):
        return float("inf")
    return abs(float(a) - float(b))


def _safe_rel_diff(a: Any, b: Any) -> float:
    if not (_is_strict_number(a) and _is_strict_number(b)):
        return float("inf")
    fb = float(b)
    if fb == 0.0:
        return float("inf") if float(a) != 0.0 else 0.0
    return abs(float(a) - fb) / abs(fb)


def _safe_max(values: list[float]) -> float:
    if not values:
        return float("inf")
    out = -float("inf")
    for v in values:
        if not math.isfinite(v):
            return float("inf")
        if v > out:
            out = v
    return out


def _check_json_finiteness_and_strings(obj: Any, prefix: str = "") -> list[str]:
    """Flag non-finite floats AND stringified NaN/Infinity traps (including +/-NaN/Inf)."""
    bad: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_check_json_finiteness_and_strings(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_check_json_finiteness_and_strings(v, f"{prefix}[{i}]"))
    elif isinstance(obj, float) and not math.isfinite(obj):
        bad.append(f"nonfinite:{prefix}")
    elif isinstance(obj, str):
        norm = obj.strip().lower().lstrip("+-")
        if norm in ("nan", "inf", "infinity"):
            bad.append(f"str_nonfinite:{prefix}")
    return bad


def _check_posterior_block(block: dict[str, Any], *, require_positive: bool = True) -> bool:
    keys = ("mode", "hdi68_lo", "hdi68_hi", "median", "q16", "q84", "q01", "q99")
    if not isinstance(block, dict):
        return False
    if not all(k in block and _is_strict_number(block[k]) for k in keys):
        return False
    vals = {k: float(block[k]) for k in keys}
    if require_positive and any(v <= 0.0 for v in vals.values()):
        return False
    return (
        vals["q01"] <= vals["q16"] <= vals["median"] <= vals["q84"] <= vals["q99"]
        and vals["hdi68_lo"] <= vals["hdi68_hi"]
    )


def _expected_npz_contract(summary: dict[str, Any]) -> dict[str, tuple[tuple[int, ...], str]]:
    """Return exact (shape, kind='float'|'int') contract for every single NPZ array."""
    cfg = summary["config"]
    n_phi = int(cfg["n_phi"])
    n_save = min(int(cfg["n_mc"]), 2_500)
    contract: dict[str, tuple[tuple[int, ...], str]] = {
        "sg_phi_demo": ((641,), "float"),
        "sg_n_values_finite": ((5,), "float"),
        "sg_pdfs_demo": ((6, 641), "float"),
        "sg_w99_demo": ((6,), "float"),
        "syn_lam2": ((250,), "float"),
        "syn_q": ((250,), "float"),
        "syn_u": ((250,), "float"),
        "syn_sig": ((250,), "float"),
        "syn_true_q": ((250,), "float"),
        "syn_true_u": ((250,), "float"),
        "syn_fit_st_q": ((250,), "float"),
        "syn_fit_st_u": ((250,), "float"),
        "syn_phi": ((n_phi,), "float"),
        "syn_fdf_dirty_abs": ((n_phi,), "float"),
        "syn_fdf_clean_abs": ((n_phi,), "float"),
        "syn_pure_t_clean_abs": ((n_phi,), "float"),
        "syn_rmsf_phi": ((2 * n_phi - 1,), "float"),
        "syn_rmsf_abs": ((2 * n_phi - 1,), "float"),
        "syn_true_fdf_t": ((n_phi,), "float"),
        "syn_rec_fdf_t": ((n_phi,), "float"),
        "scale_w99_scan": ((100,), "float"),
        "scale_center_recovery": ((100,), "float"),
        "scale_full_peak_recovery": ((100,), "float"),
        "meerkat_phi_grid": ((n_phi,), "float"),
        "beaming_rf_samples": ((n_save,), "float"),
        "beaming_imax_deg": ((n_save,), "float"),
        "beaming_ccdf_x": ((250,), "float"),
        "beaming_ccdf_ge": ((250,), "float"),
        "rot_gmin_grid": ((200,), "float"),
        "rot_alphas": ((3,), "float"),
        "rot_ratios": ((3, 200), "float"),
    }
    mk = summary.get("meerkat_epochs")
    if not isinstance(mk, dict):
        return {}
    for tag in EPOCH_TAGS:
        ep = mk.get(tag)
        if not isinstance(ep, dict) or not isinstance(ep.get("flag_stats"), dict):
            return {}
        n_tot_raw = ep["flag_stats"].get("n_total")
        n_kept_raw = ep["flag_stats"].get("n_kept")
        if not (
            _is_strict_int(n_tot_raw)
            and _is_strict_int(n_kept_raw)
            and int(n_tot_raw) > 0
            and int(n_kept_raw) > 0
        ):
            return {}
        n_tot = int(n_tot_raw)
        n_kept = int(n_kept_raw)
        for suf in (
            "lam2",
            "p_obs",
            "psi_obs",
            "sig_qu",
            "q_obs",
            "u_obs",
            "sq_obs",
            "su_obs",
            "mod_q",
            "mod_u",
        ):
            contract[f"ep_{tag}_{suf}"] = ((n_kept,), "float")
        for suf in ("fdf_dirty_abs", "fdf_clean_abs", "model_thick_fdf"):
            contract[f"ep_{tag}_{suf}"] = ((n_phi,), "float")
        contract[f"ep_{tag}_keep_mask"] = ((n_tot,), "int")
    for pref in ("mc_prose", "mc_cfg"):
        for fld in MC_FIELDS:
            contract[f"{pref}_{fld}"] = ((n_save,), "float")
    return contract


def _select_best_model_independent(
    models_out: dict[str, dict[str, Any]],
    *,
    delta_lnz_threshold: float = 10.0,
    exclude_p_family: bool = True,
) -> str | None:
    """Independent re-implementation of Occam-penalised Laplace model selection."""
    cands = [
        (spec, md)
        for spec, md in models_out.items()
        if isinstance(md, dict)
        and _is_strict_bool(md.get("success"))
        and md["success"]
        and _is_strict_int(md.get("n_params"))
        and _is_strict_number(md.get("laplace_log_evidence"))
        and (not exclude_p_family or not spec.startswith("P"))
    ]
    if not cands:
        return None
    cands.sort(key=lambda item: (int(item[1]["n_params"]), item[0].count("T"), item[0]))
    best_spec, best_md = cands[0]
    best_lnz = float(best_md["laplace_log_evidence"])
    for spec, md in cands[1:]:
        lnz = float(md["laplace_log_evidence"])
        if lnz > best_lnz + delta_lnz_threshold:
            best_spec, best_md, best_lnz = spec, md, lnz
    return best_spec


def _components_from_summary(comp_list: list[dict[str, Any]]) -> list[QUComponent]:
    out: list[QUComponent] = []
    for c in comp_list:
        out.append(
            QUComponent(
                kind=str(c["kind"]),
                p0=float(c["p0_pct"]) / 100.0,
                psi0_rad=float(np.deg2rad(float(c["psi0_deg"]))),
                phi_rm_rad_m2=float(c["phi_rad_m2"]),
                sigma_phi_rad_m2=(
                    float(c["sigma_phi_rad_m2"]) if c["sigma_phi_rad_m2"] is not None else None
                ),
                shape_n=float(c["shape_n"]) if c["shape_n"] is not None else None,
                beta=float(c["beta"]) if c["beta"] is not None else None,
            )
        )
    return out


def _coherent_thick_bin_avg(phi_grid: np.ndarray, comps: list[QUComponent]) -> np.ndarray:
    """Independently recompute exact analytical CDF bin-averaged coherent thick FDF."""
    dphi = float(phi_grid[1] - phi_grid[0])
    lo_edges = phi_grid - 0.5 * dphi
    hi_edges = phi_grid + 0.5 * dphi
    z = np.zeros(phi_grid.shape, dtype=np.complex128)

    def _cdf(x_arr: np.ndarray, phi0: float, sig: float, n_val: float) -> np.ndarray:
        dx = (x_arr - phi0) / sig
        if math.isinf(n_val) or n_val > 1.0e12:
            return np.clip(0.5 * dx, -0.5, 0.5)
        ax = np.abs(dx)
        sx = np.sign(dx)
        inv_n = 1.0 / n_val
        out = np.zeros_like(ax, dtype=float)
        nz = ax > 0.0
        if np.any(nz):
            axn = ax[nz]
            lz = np.log(0.5) + n_val * np.log(axn)
            pv = np.empty_like(axn)
            hi = lz > 600.0
            lo = lz < -36.0
            mid = ~(hi | lo)
            pv[hi] = 1.0
            if np.any(lo):
                pv[lo] = axn[lo] * (2.0 ** (-inv_n)) / float(gamma_fn(1.0 + inv_n))
            if np.any(mid):
                pv[mid] = gammainc(inv_n, np.exp(lz[mid]))
            out[nz] = 0.5 * sx[nz] * np.minimum(pv, 1.0)
        return out

    for c in comps:
        if c.kind == "T" and c.sigma_phi_rad_m2 is not None and c.shape_n is not None:
            g_bar = (
                np.maximum(
                    _cdf(hi_edges, c.phi_rm_rad_m2, c.sigma_phi_rad_m2, c.shape_n)
                    - _cdf(lo_edges, c.phi_rm_rad_m2, c.sigma_phi_rad_m2, c.shape_n),
                    0.0,
                )
                / dphi
            )
            z += c.p0 * g_bar * np.exp(2.0j * c.psi0_rad)
    return np.abs(z)


def _model_box_bounds(
    spec: str,
    phi_bounds: tuple[float, float],
    s1_phi_bounds: tuple[float, float] | None,
    *,
    max_p0: float = 0.5,
    sigma_bounds: tuple[float, float] = (0.1, 50.0),
    n_bounds: tuple[float, float] = (2.0, 50.0),
    beta_bounds: tuple[float, float] = (-5.0, 5.0),
) -> tuple[np.ndarray, np.ndarray]:
    lb: list[float] = []
    ub: list[float] = []
    if spec[0] == "P":
        lb.append(phi_bounds[0])
        ub.append(phi_bounds[1])
        for _ in spec:
            lb.extend([-max_p0, -max_p0, beta_bounds[0]])
            ub.extend([max_p0, max_p0, beta_bounds[1]])
    else:
        seen_s = False
        for ch in spec:
            lb.extend([-max_p0, -max_p0])
            ub.extend([max_p0, max_p0])
            if ch == "S" and not seen_s and s1_phi_bounds is not None:
                lb.append(s1_phi_bounds[0])
                ub.append(s1_phi_bounds[1])
                seen_s = True
            else:
                lb.append(phi_bounds[0])
                ub.append(phi_bounds[1])
            if ch == "T":
                lb.extend([math.log(sigma_bounds[0]), math.log(n_bounds[0])])
                ub.extend([math.log(sigma_bounds[1]), math.log(n_bounds[1])])
    return np.asarray(lb, dtype=float), np.asarray(ub, dtype=float)


def _independent_laplace_svd(
    lam2: np.ndarray,
    q: np.ndarray,
    u: np.ndarray,
    sq: np.ndarray,
    su: np.ndarray,
    spec: str,
    comps: list[QUComponent],
    phi_bounds: tuple[float, float],
    s1_phi_bounds: tuple[float, float] | None,
) -> tuple[float, int, int]:
    """Independently compute unit-box Laplace log-evidence via bounded 3-pt FD + SVD."""
    lb, ub = _model_box_bounds(spec, phi_bounds, s1_phi_bounds)
    span = np.maximum(ub - lb, 1.0e-12)
    theta = np.clip(_pack_cartesian_components(comps, spec, max_p0=0.5), lb, ub)
    inv_sq = 1.0 / sq
    inv_su = 1.0 / su

    def res_fn(th: np.ndarray) -> np.ndarray:
        p_m = evaluate_qu_model(lam2, _unpack_cartesian_params(th, spec, max_p0=0.5))
        return np.concatenate([(p_m.real - q) * inv_sq, (p_m.imag - u) * inv_su])

    r0 = res_fn(theta)
    jac_theta = np.empty((r0.size, theta.size), dtype=float)
    eps_rel = 1.0e-6
    for j in range(theta.size):
        h = eps_rel * max(1.0, abs(float(theta[j])))
        if theta[j] + h <= ub[j] and theta[j] - h >= lb[j]:
            tp = theta.copy()
            tm = theta.copy()
            tp[j] += h
            tm[j] -= h
            jac_theta[:, j] = (res_fn(tp) - res_fn(tm)) / (2.0 * h)
        elif theta[j] + h <= ub[j]:
            tp = theta.copy()
            tp[j] += h
            jac_theta[:, j] = (res_fn(tp) - r0) / h
        else:
            tm = theta.copy()
            tm[j] -= h
            jac_theta[:, j] = (r0 - res_fn(tm)) / h
    jac_u = jac_theta * span[None, :]
    sv = np.linalg.svd(jac_u, compute_uv=False)
    eigs_u = sv * sv
    reg_floor = 2.0 * math.pi
    n_reg = int(np.sum(eigs_u < reg_floor))
    log_det_hu = float(np.sum(np.log(np.maximum(eigs_u, reg_floor))))
    p0 = evaluate_qu_model(lam2, comps)
    log_l, _ = gaussian_qu_log_likelihood(q, u, p0.real, p0.imag, sq, su)
    ln_z = float(log_l + 0.5 * theta.size * math.log(2.0 * math.pi) - 0.5 * log_det_hu)
    u_pos = (theta - lb) / span
    n_act = int(np.sum((u_pos < 1.0e-4) | (u_pos > 1.0 - 1.0e-4)))
    return ln_z, n_reg, n_act


def _replay_ssa_mc_full(
    seed: int,
    n_mc: int,
    w99_rad_m2: float,
    flux_peak_mjy: float,
    prior_mode: str,
) -> dict[str, Any]:
    """Deterministic full-ensemble SSA MC replay closing all 18 JSON stats & 21 NPZ arrays."""
    rng = np.random.default_rng(seed)
    keys = (
        "d_kpc",
        "p_idx",
        "f_mjy",
        "gmin",
        "gmax",
        "ratio_eb",
        "b_perp_g",
        "radius_cm",
        "diameter_cm",
        "n_e_rel_cm3",
        "gamma_char",
    )
    collected: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    n_have = 0
    n_proposed = 0
    n_valid = 0
    while n_have < n_mc:
        rem = n_mc - n_have
        bs = max(n_mc, 2_000) if n_proposed == 0 else max(int(1.6 * rem), 512)
        d_b = beta_dist.rvs(
            BURRIDGE_BETA_A,
            BURRIDGE_BETA_B,
            loc=BURRIDGE_BETA_LOC,
            scale=BURRIDGE_BETA_SCALE,
            size=bs,
            random_state=rng,
        )
        p_b = rng.uniform(2.0, 3.0, size=bs)
        f_b = np.maximum(rng.normal(flux_peak_mjy, 0.03 * flux_peak_mjy, size=bs), 10.0)
        if prior_mode == "prose":
            gmin_b = 10.0 ** rng.uniform(np.log10(3.0), np.log10(30.0), size=bs)
            gmax_b = 10.0 ** rng.uniform(3.0, 5.0, size=bs)
            eb_b = 10.0 ** rng.normal(0.0, np.log10(50.0) / 3.0, size=bs)
        else:
            gmin_b = 10.0 ** rng.uniform(np.log10(3.0), np.log10(100.0), size=bs)
            gmax_b = 10.0 ** rng.uniform(3.0, 10.0, size=bs)
            eb_b = 10.0 ** rng.normal(0.0, 0.5, size=bs)
        ssa = ssa_sphere_equipartition(
            flux_mjy=f_b,
            nu_peak_hz=1.28e9,
            distance_kpc=d_b,
            p=p_b,
            gamma_min=gmin_b,
            gamma_max=gmax_b,
            equipartition_ratio=eb_b,
            tau_mode="uniform_slab",
            pitch_angle_averaged=False,
            kinetic_energy=False,
        )
        valid = ssa.asymptotic_domain_valid
        n_proposed += bs
        nv = int(np.sum(valid))
        n_valid += nv
        if nv > 0:
            collected["d_kpc"].append(d_b[valid])
            collected["p_idx"].append(p_b[valid])
            collected["f_mjy"].append(f_b[valid])
            collected["gmin"].append(gmin_b[valid])
            collected["gmax"].append(gmax_b[valid])
            collected["ratio_eb"].append(eb_b[valid])
            collected["b_perp_g"].append(ssa.b_perp_g[valid])
            collected["radius_cm"].append(ssa.radius_cm[valid])
            collected["diameter_cm"].append(ssa.diameter_cm[valid])
            collected["n_e_rel_cm3"].append(ssa.n_e_rel_cm3[valid])
            collected["gamma_char"].append(ssa.gamma_char[valid])
            n_have += nv
    cat = {k: np.concatenate(v)[:n_mc] for k, v in collected.items()}
    depol = rng.uniform(0.01, 0.10, size=n_mc)
    cos_th = rng.uniform(np.cos(np.deg2rad(80.0)), np.cos(np.deg2rad(10.0)), size=n_mc)
    _, b_par_g = turbulent_depolarization_b_parallel(cat["b_perp_g"], depol, np.arccos(cos_th))
    mc_cube = faraday_rotating_density_and_mass(
        w99_rad_m2, b_par_g, cat["diameter_cm"], geometry="cube"
    )
    mc_sph = faraday_rotating_density_and_mass(
        w99_rad_m2, b_par_g, cat["diameter_cm"], geometry="sphere"
    )
    mc_rad_cube = faraday_rotating_density_and_mass(
        w99_rad_m2, b_par_g, cat["radius_cm"], geometry="cube"
    )
    m_acc = accreted_mass_budget(cat["d_kpc"], eta_rad=0.05, t_flare_s=12.0 * 3600.0)
    f_cube = faraday_mass_fraction(mc_cube.mass_g, m_acc)
    f_sph = faraday_mass_fraction(mc_sph.mass_g, m_acc)
    f_rad_cube = faraday_mass_fraction(mc_rad_cube.mass_g, m_acc)
    # Match exact RNG draw order of main.py for l_cj_cm!
    z_ref_83 = rng.uniform(0.9e14, 1.8e14, size=n_mc)
    phi_j = np.deg2rad(rng.uniform(1.0, 10.0, size=n_mc))
    l_cj = compact_jet_photosphere_diameter(
        1.28e9, cat["d_kpc"], phi_j, z_ref_cm=z_ref_83, nu_ref_hz=8.3e9, d_ref_kpc=4.0
    )
    eps1 = electron_acceleration_efficiency(cat["n_e_rel_cm3"], mc_cube.n_e_rot_cm3, kappa_m=1.0)
    eps03 = electron_acceleration_efficiency(cat["n_e_rel_cm3"], mc_cube.n_e_rot_cm3, kappa_m=0.3)
    eps01 = electron_acceleration_efficiency(cat["n_e_rel_cm3"], mc_cube.n_e_rot_cm3, kappa_m=0.1)
    jo_r = relativistic_rotativity_ratio(cat["gmin"], 0.5 * (1.0 - cat["p_idx"]))
    rel_alone = float(np.mean(cat["n_e_rel_cm3"] >= jo_r * mc_cube.n_e_rot_cm3))
    return {
        "n_proposed": n_proposed,
        "n_valid": n_valid,
        "rel_alone_feasible_fraction": rel_alone,
        "summary_arrays": {
            "distance_kpc": cat["d_kpc"],
            "b_perp_mG": cat["b_perp_g"] * 1.0e3,
            "radius_cm": cat["radius_cm"],
            "diameter_cm": cat["diameter_cm"],
            "l_cj_cm": l_cj,
            "b_parallel_mG": b_par_g * 1.0e3,
            "n_e_rel_cm3": cat["n_e_rel_cm3"],
            "n_e_rot_diam_cm3": mc_cube.n_e_rot_cm3,
            "m_rot_diam_cube_g": mc_cube.mass_g,
            "m_rot_diam_sphere_g": mc_sph.mass_g,
            "m_rot_rad_cube_g": mc_rad_cube.mass_g,
            "m_acc_g": m_acc,
            "f_rot_diam_cube": f_cube,
            "f_rot_diam_sphere": f_sph,
            "f_rot_rad_cube": f_rad_cube,
            "eps_acc_k1": eps1,
            "eps_acc_k03": eps03,
            "eps_acc_k01": eps01,
        },
        "npz_arrays": {
            "d_kpc": cat["d_kpc"],
            "p_idx": cat["p_idx"],
            "f_mjy": cat["f_mjy"],
            "gmin": cat["gmin"],
            "gmax": cat["gmax"],
            "ratio_eb": cat["ratio_eb"],
            "gamma_char": cat["gamma_char"],
            "b_perp_mG": cat["b_perp_g"] * 1.0e3,
            "radius_cm": cat["radius_cm"],
            "diameter_cm": cat["diameter_cm"],
            "l_cj_cm": l_cj,
            "b_parallel_mG": b_par_g * 1.0e3,
            "n_e_rel_cm3": cat["n_e_rel_cm3"],
            "n_e_rot_cm3": mc_cube.n_e_rot_cm3,
            "m_rot_cube_g": mc_cube.mass_g,
            "m_rot_sph_g": mc_sph.mass_g,
            "f_rot_cube": f_cube,
            "f_rot_sph": f_sph,
            "eps_k1": eps1,
            "eps_k03": eps03,
            "eps_k01": eps01,
        },
    }


def run_checks(out_dir: Path, *, skip_cold_test: bool = False) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    def add(cid: str, name: str, ok: bool, detail: str) -> None:
        checks.append({"id": cid, "name": name, "ok": bool(ok), "detail": detail})

    # Pre-flight strict schema check BEFORE scientific math so malformed/empty/object/complex
    # JSON or NPZ files ALWAYS fail cleanly without crashing with ValueError/TypeError/IndexError.
    schema_errors: list[str] = []
    try:
        summary = json.loads((out_dir / "summary.json").read_text())
        if not isinstance(summary, dict):
            raise ValueError("summary.json root is not a dict")
    except Exception as exc:  # noqa: BLE001
        for cid in ("V01", "V02", "V03", "V04", "V05", "V06", "V07", "V08", "V09"):
            add(cid, "Aborted due to JSON preflight failure", False, f"json:{exc}")
        add(
            "V10",
            "Strict JSON/NPZ shape/dtype contract & full cold test suite",
            False,
            f"json:{exc}",
        )
        return checks

    try:
        npz = np.load(out_dir / "results.npz", allow_pickle=False)
    except Exception as exc:  # noqa: BLE001
        for cid in ("V01", "V02", "V03", "V04", "V05", "V06", "V07", "V08", "V09"):
            add(cid, "Aborted due to NPZ preflight failure", False, f"npz:{exc}")
        add(
            "V10",
            "Strict JSON/NPZ shape/dtype contract & full cold test suite",
            False,
            f"npz:{exc}",
        )
        return checks

    scale_name = summary.get("scale")
    scale_ok = (
        isinstance(scale_name, str)
        and scale_name in EXPECTED_SCALES
        and summary.get("config") == EXPECTED_SCALES[scale_name]
    )
    bad_json = _check_json_finiteness_and_strings(summary)
    contract = _expected_npz_contract(summary) if scale_ok else {}
    got_keys = set(npz.files)
    exp_keys = set(contract.keys())
    keys_ok = scale_ok and len(exp_keys) > 0 and got_keys == exp_keys
    if keys_ok:
        for k, (exp_shape, exp_kind) in contract.items():
            try:
                arr = npz[k]
            except Exception as exc:  # noqa: BLE001
                schema_errors.append(f"read:{k}:{exc}")
                continue
            if arr.shape != exp_shape or arr.size == 0:
                schema_errors.append(f"shape:{k}:{arr.shape}!={exp_shape}")
            if exp_kind == "float":
                if not np.issubdtype(arr.dtype, np.floating) or arr.dtype.itemsize < 4:
                    schema_errors.append(f"dtype:{k}:{arr.dtype}")
                elif not np.all(np.isfinite(arr)):
                    schema_errors.append(f"nonfinite:{k}")
            else:
                if not np.issubdtype(arr.dtype, np.integer):
                    schema_errors.append(f"dtype:{k}:{arr.dtype}")
    preflight_ok = scale_ok and len(bad_json) == 0 and keys_ok and len(schema_errors) == 0

    if not preflight_ok:
        for cid in ("V01", "V02", "V03", "V04", "V05", "V06", "V07", "V08", "V09"):
            add(cid, "Aborted due to schema/dtype preflight failure", False, "preflight failed")
        add(
            "V10",
            "Strict JSON/NPZ shape/dtype contract & full cold test suite",
            False,
            (
                f"preflight failed: scale_ok={scale_ok}, bad_json={bad_json[:3]}, "
                f"keys={len(got_keys)}/{len(exp_keys)}, schema_errs={schema_errors[:4]}"
            ),
        )
        return checks

    # V01: Independent quadrature of super-Gaussian PDF, containment width, & Table 1 param W99
    sg = summary["supergaussian"]
    err_n2 = (
        float(sg["fourier_n2_max_abs_err"])
        if _is_strict_number(sg["fourier_n2_max_abs_err"])
        else float("inf")
    )
    err_ninf = (
        float(sg["fourier_ninf_max_abs_err"])
        if _is_strict_number(sg["fourier_ninf_max_abs_err"])
        else float("inf")
    )
    w99_1006_t2 = float(sg["table1_param_w99"]["2023-10-06_T2"]["w99_from_table_params"])
    quad_encl, _ = quad(
        lambda x: float(super_gaussian_pdf(x, 0.0, 33.8, 4.6)),
        -0.5 * w99_1006_t2,
        0.5 * w99_1006_t2,
        limit=200,
    )
    quad_err = abs(quad_encl - 0.99)
    t1_w99 = sg["table1_param_w99"]
    w99_errs: list[float] = []
    w99_in_range = True
    for entry in t1_w99.values():
        w_exp = float(
            super_gaussian_containment_width(entry["sigma_phi"], entry["shape_n"], quantile=0.99)
        )
        w99_errs.append(_safe_abs_diff(entry["w99_from_table_params"], w_exp))
        if not (
            _is_strict_number(entry["w99_from_table_params"])
            and entry["paper_range_lo"]
            <= float(entry["w99_from_table_params"])
            <= entry["paper_range_hi"]
        ):
            w99_in_range = False
    v01_ok = (
        err_n2 < 1e-13
        and err_ninf < 1e-13
        and quad_err < 1e-10
        and len(t1_w99) == 6
        and _safe_max(w99_errs) < 1e-10
        and w99_in_range
    )
    add(
        "V01",
        "Independent super-Gaussian quadrature & Table 1 param W99",
        v01_ok,
        (
            f"N=2 err={err_n2:.1e}, N=inf err={err_ninf:.1e}, "
            f"quad(W99) err={quad_err:.1e}, 6 Table-1 param W99 in ranges={w99_in_range}"
        ),
    )

    # V02: RM synthesis Re(RMSF) beam, blind ST recovery, and S-free pure-T RM-CLEAN suppression
    syn = sg["synthetic_st"]
    fwhm_rc = float(syn["fwhm_rmsf_rc23_rad_m2"])
    fwhm_cl = float(syn["fwhm_restoring_clean_rad_m2"])
    wmax_rc = float(syn["max_scale_rc23_rad_m2"])
    s_rec, t_rec = syn["recovered_st"][0], syn["recovered_st"][1]
    s_tru, t_tru = syn["truth"][0], syn["truth"][1]
    _, syn_chi2_npz = gaussian_qu_log_likelihood(
        npz["syn_q"],
        npz["syn_u"],
        npz["syn_fit_st_q"],
        npz["syn_fit_st_u"],
        npz["syn_sig"],
        npz["syn_sig"],
    )
    syn_chi2_diff = _safe_abs_diff(syn_chi2_npz, syn["fit_st_chi2"])
    rchi2_st = (
        float(syn["fit_st_reduced_chi2"]) if _is_strict_number(syn["fit_st_reduced_chi2"]) else -1.0
    )
    pure_t_pk = (
        float(syn["rm_clean_pure_t_peak_pct"])
        if _is_strict_number(syn["rm_clean_pure_t_peak_pct"])
        else float("inf")
    )
    pure_t_npz_pk = float(100.0 * np.max(npz["syn_pure_t_clean_abs"]))
    pure_t_npz_diff = _safe_abs_diff(pure_t_npz_pk, pure_t_pk)
    v02_ok = (
        12.0 < fwhm_rc < 18.0
        and 12.0 < fwhm_cl < 20.0
        and 20.0 < wmax_rc < 30.0
        and _is_strict_bool(syn["fit_st_success"])
        and syn["fit_st_success"]
        and 0.5 < rchi2_st < 1.35
        and syn_chi2_diff < 1e-6
        and pure_t_npz_diff < 1e-10
        and _is_strict_number(syn["delta_ln_z_st_vs_s"])
        and float(syn["delta_ln_z_st_vs_s"]) > 200.0
        and _safe_abs_diff(s_rec["phi_rad_m2"], s_tru["phi_rad_m2"]) < 1.5
        and _safe_abs_diff(t_rec["phi_rad_m2"], t_tru["phi_rad_m2"]) < 3.0
        and _safe_abs_diff(t_rec["sigma_phi_rad_m2"], t_tru["sigma_phi_rad_m2"]) < 4.0
        and 0.0 < pure_t_pk < 0.15 * float(t_tru["p0_pct"])
    )
    add(
        "V02",
        "Blind ST recovery & S-free pure-T RM-CLEAN scale filtering",
        v02_ok,
        (
            f"RMSF={fwhm_rc:.1f}/clean={fwhm_cl:.1f}, ST ok={syn['fit_st_success']} "
            f"rchi2={rchi2_st:.2f} (npz diff={syn_chi2_diff:.1e}), "
            f"pure-T CLEAN={pure_t_pk:.2f}% (npz diff={pure_t_npz_diff:.1e})"
        ),
    )

    # V03: Independent raw-file Stokes I power-law fits & binary keep_mask cross-check vs. Table 1
    with (REF_DIR / "table_epochs_summary.csv").open("r", newline="") as f:
        t1_rows = list(csv.DictReader(f))
    t1_by_date: dict[str, tuple[float, float]] = {}
    for r in t1_rows:
        if r["is_ejecta"] == "false":
            date_key = r["date_utc"].split()[0].replace("-", "")
            if date_key not in t1_by_date:
                t1_by_date[date_key] = (float(r["I0_mJy"]), float(r["alpha_nu"]))

    i0_rel_diffs: list[float] = []
    alpha_abs_diffs: list[float] = []
    raw_vs_sum_diffs: list[float] = []
    mask_ok = True
    qu_raw_chain_ok = True
    rm_peak_ok = True
    raw_spectra: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    mk = summary["meerkat_epochs"]
    for tag in EPOCH_TAGS:
        raw = np.loadtxt(REF_DIR / f"meerkat_{tag}.txt", comments="#")
        freq, si, sq, su, _, di, dq, du, _ = raw.T
        keep, _ = flag_stokes_rfi_channels(freq, si, sq, su, di, dq, du)
        km_npz = npz[f"ep_{tag}_keep_mask"]
        if not (
            km_npz.shape == keep.shape
            and set(np.unique(km_npz).tolist()).issubset({0, 1})
            and int(np.sum(km_npz)) == int(mk[tag]["flag_stats"]["n_kept"])
            and np.array_equal(km_npz.astype(bool), keep)
        ):
            mask_ok = False
        popt, _ = curve_fit(
            lambda x, i0, a: i0 * (x**a),
            freq[keep] / 1.28e9,
            si[keep] * 1e3,
            p0=[float(np.median(si[keep] * 1e3)), -0.3],
            sigma=di[keep] * 1e3,
            absolute_sigma=False,
        )
        raw_vs_sum_diffs.append(_safe_rel_diff(mk[tag]["I0_mJy"], popt[0]))
        i0_ref, a_ref = t1_by_date[tag]
        i0_rel_diffs.append(_safe_rel_diff(mk[tag]["I0_mJy"], i0_ref))
        alpha_abs_diffs.append(_safe_abs_diff(mk[tag]["alpha_nu"], a_ref))

        # Reconstruct normalized QU observables directly from raw .txt + verified I_fit
        i_mod_jy = (popt[0] * 1.0e-3) * ((freq[keep] / 1.28e9) ** popt[1])
        lam2_raw = frequency_to_lambda_sq(freq[keep])
        q_raw = sq[keep] / i_mod_jy
        u_raw = su[keep] / i_mod_jy
        sq_raw = dq[keep] / i_mod_jy
        su_raw = du[keep] / i_mod_jy
        p_raw, psi_raw, sig_qu_raw = ricean_debias_linear_pol(q_raw, u_raw, sq_raw, su_raw)
        raw_spectra[tag] = (lam2_raw, q_raw, u_raw, sq_raw, su_raw)
        for npz_suf, raw_arr in (
            ("lam2", lam2_raw),
            ("q_obs", q_raw),
            ("u_obs", u_raw),
            ("sq_obs", sq_raw),
            ("su_obs", su_raw),
            ("p_obs", p_raw),
            ("psi_obs", psi_raw),
            ("sig_qu", sig_qu_raw),
        ):
            arr_npz = npz[f"ep_{tag}_{npz_suf}"]
            if arr_npz.shape != raw_arr.shape or not bool(
                np.allclose(arr_npz, raw_arr, rtol=1e-11, atol=1e-12)
            ):
                qu_raw_chain_ok = False

        # Independently replay two-tier RM synthesis & RM-CLEAN to verify spectrum, peak phi & M2
        rm_m = mk[tag]["rm_synthesis"]
        phi_mk = npz["meerkat_phi_grid"]
        rm_re = rm_synthesis(lam2_raw, q_raw, u_raw, sq_raw, su_raw, phi_mk, lambda_sq_0_m2=0.0)
        emp_re = 1.5 * rm_re.sigma_fdf
        cl_re = rm_clean_1d(
            rm_re.phi_grid_rad_m2,
            rm_re.fdf_dirty,
            rm_re.phi_rmsf_rad_m2,
            rm_re.rmsf,
            cutoff=3.0 * emp_re,
            cutoff_blind=7.0 * emp_re,
            gain=0.1,
            max_iter=2000,
        )
        pk_idx_re = int(np.argmax(np.abs(cl_re.fdf_clean)))
        pk_phi_re = float(phi_mk[pk_idx_re])
        pk_pct_re = float(100.0 * np.abs(cl_re.fdf_clean[pk_idx_re]))
        sm_re = float(cl_re.second_moment_rad2_m4)
        if not (
            bool(np.allclose(npz[f"ep_{tag}_fdf_dirty_abs"], np.abs(rm_re.fdf_dirty), atol=1e-11))
            and bool(
                np.allclose(npz[f"ep_{tag}_fdf_clean_abs"], np.abs(cl_re.fdf_clean), atol=1e-11)
            )
            and _safe_abs_diff(rm_m.get("peak_p_pct"), pk_pct_re) < 1e-10
            and _safe_abs_diff(rm_m.get("peak_phi_rad_m2"), pk_phi_re) < 1e-10
            and _safe_abs_diff(rm_m.get("clean_second_moment_rad2_m4"), sm_re) < 1e-9
        ):
            rm_peak_ok = False
    v03_ok = (
        mask_ok
        and qu_raw_chain_ok
        and rm_peak_ok
        and _safe_max(raw_vs_sum_diffs) < 1e-10
        and _safe_max(i0_rel_diffs) < 0.01
        and _safe_max(alpha_abs_diffs) < 0.015
    )
    add(
        "V03",
        "Raw-file Stokes I fits, binary masks & full QU spectrum chain (6 epochs)",
        v03_ok,
        (
            f"masks_ok={mask_ok}, qu_chain={qu_raw_chain_ok}, rm_ok={rm_peak_ok}, "
            f"max I0 rel diff={_safe_max(i0_rel_diffs):.4f}, "
            f"max alpha abs diff={_safe_max(alpha_abs_diffs):.4f}"
        ),
    )

    # V04: Exact candidate sets, raw-spectrum chi2/lnL & unit-box SVD Laplace evidence replay,
    # batch/regularization algebra, exact analytical CDF thick FDF & selection replay
    all_models_valid = True
    all_p0_bounded = True
    all_sel_replayed = True
    all_sets_exact = True
    max_chi2_recomp_diff = 0.0
    max_lnz_svd_diff = 0.0
    max_thick_fdf_diff = 0.0
    phi_grid_mk = npz["meerkat_phi_grid"]
    for tag in EPOCH_TAGS:
        ep = mk[tag]
        models_dict = ep.get("models")
        if (
            not isinstance(models_dict, dict)
            or set(models_dict.keys()) != EXPECTED_MODELS_BY_EPOCH[tag]
        ):
            all_sets_exact = False
            all_models_valid = False
            continue
        sel = str(ep["selected_model"])
        sel_p = str(ep["selected_model_including_p"])
        re_sel = _select_best_model_independent(models_dict, exclude_p_family=True)
        re_sel_p = _select_best_model_independent(models_dict, exclude_p_family=False)
        if re_sel != sel or re_sel_p != sel_p or sel not in models_dict:
            all_sel_replayed = False

        lam2_r, q_r, u_r, sq_r, su_r = raw_spectra[tag]
        n_obs_ep = 2 * lam2_r.size
        phi_b, s1_b = EPOCH_FIT_BOUNDS[tag]

        for m_name, md in models_dict.items():
            if not isinstance(md, dict):
                all_models_valid = False
                continue
            exp_npar = (
                (1 + 3 * len(m_name))
                if m_name.startswith("P")
                else (3 * m_name.count("S") + 5 * m_name.count("T"))
            )
            if not (
                _is_strict_bool(md.get("success"))
                and md["success"]
                and _is_strict_int(md.get("dof"))
                and _is_strict_int(md.get("n_params"))
                and _is_strict_int(md.get("n_active_bounds"))
                and _is_strict_int(md.get("n_regularized_eigs"))
                and int(md["n_params"]) == exp_npar
                and int(md["dof"]) == n_obs_ep - exp_npar
                and int(md["dof"]) > 0
                and 0 <= int(md["n_active_bounds"]) <= exp_npar
                and 0 <= int(md["n_regularized_eigs"]) <= exp_npar
                and _is_strict_number(md.get("chi2"))
                and _is_strict_number(md.get("best_chi2_batch1"))
                and _is_strict_number(md.get("best_chi2_batch2"))
                and _is_strict_number(md.get("chi2_batch_spread"))
                and _is_strict_number(md.get("reduced_chi2"))
                and _is_strict_number(md.get("log_likelihood"))
                and _is_strict_number(md.get("laplace_log_evidence"))
                and _is_strict_number(md.get("max_p0_pct"))
                and isinstance(md.get("components"), list)
                and len(md["components"]) == len(m_name)
            ):
                all_models_valid = False
                continue
            b1 = float(md["best_chi2_batch1"])
            b2 = float(md["best_chi2_batch2"])
            chi2_val = float(md["chi2"])
            spread_val = float(md["chi2_batch_spread"])
            if (
                b1 < chi2_val - 1e-8
                or b2 < chi2_val - 1e-8
                or abs(min(b1, b2) - chi2_val) > 1e-7
                or abs(spread_val - abs(b1 - b2)) > 1e-7
            ):
                all_models_valid = False
            if float(md["laplace_log_evidence"]) > float(md["log_likelihood"]) + 1e-9:
                all_models_valid = False
            if abs(float(md["reduced_chi2"]) - chi2_val / int(md["dof"])) > 1e-10:
                all_models_valid = False
            # Verify component kinds, physical domains, max p0 & EVERY T component's W99
            comp_p0s: list[float] = []
            kinds_ok = True
            for idx_c, comp in enumerate(md["components"]):
                if not isinstance(comp, dict) or str(comp.get("kind")) != m_name[idx_c]:
                    kinds_ok = False
                    all_models_valid = False
                    continue
                if not (
                    _is_strict_number(comp.get("p0_pct"))
                    and float(comp["p0_pct"]) > 0.0
                    and _is_strict_number(comp.get("psi0_deg"))
                    and _is_strict_number(comp.get("phi_rad_m2"))
                ):
                    all_models_valid = False
                    continue
                comp_p0s.append(float(comp["p0_pct"]))
                if comp["kind"] == "T":
                    if not (
                        _is_strict_number(comp.get("sigma_phi_rad_m2"))
                        and float(comp["sigma_phi_rad_m2"]) > 0.0
                        and _is_strict_number(comp.get("shape_n"))
                        and float(comp["shape_n"]) >= 1.0
                        and _is_strict_number(comp.get("w99_rad_m2"))
                        and float(comp["w99_rad_m2"]) > 0.0
                    ):
                        all_models_valid = False
                    else:
                        w_re = float(
                            super_gaussian_containment_width(
                                float(comp["sigma_phi_rad_m2"]),
                                float(comp["shape_n"]),
                                quantile=0.99,
                            )
                        )
                        if abs(w_re - float(comp["w99_rad_m2"])) > 1e-9:
                            all_models_valid = False
                elif comp["kind"] == "P":
                    if not _is_strict_number(comp.get("beta")):
                        all_models_valid = False
            if not kinds_ok or not comp_p0s:
                all_models_valid = False
                continue
            true_max = max(comp_p0s)
            if abs(true_max - float(md["max_p0_pct"])) > 1e-9 or true_max > 50.0 + 1e-6:
                all_p0_bounded = False
            # Independent raw-spectrum chi2, log_likelihood & unit-box SVD Laplace evidence replay!
            try:
                comps_m = _components_from_summary(md["components"])
                p_eval_m = evaluate_qu_model(lam2_r, comps_m)
                ll_m, chi2_m = gaussian_qu_log_likelihood(
                    q_r, u_r, p_eval_m.real, p_eval_m.imag, sq_r, su_r
                )
                lnz_re, n_reg_re, n_act_re = _independent_laplace_svd(
                    lam2_r,
                    q_r,
                    u_r,
                    sq_r,
                    su_r,
                    m_name,
                    comps_m,
                    phi_b,
                    None if m_name.startswith("P") else s1_b,
                )
                lnz_diff = abs(lnz_re - float(md["laplace_log_evidence"]))
                max_lnz_svd_diff = max(max_lnz_svd_diff, lnz_diff)
                if (
                    abs(chi2_m - chi2_val) > 1e-5
                    or abs(ll_m - float(md["log_likelihood"])) > 1e-5
                    or lnz_diff > 1e-2
                    or n_reg_re != int(md["n_regularized_eigs"])
                    or abs(n_act_re - int(md["n_active_bounds"])) > 1
                ):
                    all_models_valid = False
            except Exception:  # noqa: BLE001
                all_models_valid = False

        # Verify selected model NPZ arrays on raw-verified spectra & analytical CDF thick FDF
        if sel in models_dict and all_models_valid:
            sel_md = models_dict[sel]
            comps_sel = _components_from_summary(sel_md["components"])
            p_eval = evaluate_qu_model(lam2_r, comps_sel)
            mod_q_npz = npz[f"ep_{tag}_mod_q"]
            mod_u_npz = npz[f"ep_{tag}_mod_u"]
            if p_eval.shape != mod_q_npz.shape or p_eval.shape != mod_u_npz.shape:
                all_models_valid = False
            else:
                q_diff = float(np.max(np.abs(p_eval.real - mod_q_npz)))
                u_diff = float(np.max(np.abs(p_eval.imag - mod_u_npz)))
                _, chi2_npz = gaussian_qu_log_likelihood(q_r, u_r, mod_q_npz, mod_u_npz, sq_r, su_r)
                max_chi2_recomp_diff = max(
                    max_chi2_recomp_diff, _safe_abs_diff(chi2_npz, sel_md["chi2"]), q_diff, u_diff
                )
                thick_re = _coherent_thick_bin_avg(phi_grid_mk, comps_sel)
                max_thick_fdf_diff = max(
                    max_thick_fdf_diff,
                    float(np.max(np.abs(thick_re - npz[f"ep_{tag}_model_thick_fdf"]))),
                )

    ep1006 = mk["20231006"]["models"]
    ep1014 = mk["20231014"]["models"]
    sel_1006 = str(mk["20231006"]["selected_model"])
    sel_1014 = str(mk["20231014"]["selected_model"])
    if all_sets_exact and all_models_valid and sel_1006 in ep1006 and sel_1014 in ep1014:
        dlnz_1006_s6 = float(ep1006[sel_1006]["laplace_log_evidence"]) - float(
            ep1006["SSSSSS"]["laplace_log_evidence"]
        )
        dlnz_1006_p3 = float(ep1006[sel_1006]["laplace_log_evidence"]) - float(
            ep1006["PPP"]["laplace_log_evidence"]
        )
        dlnz_1006_s = float(ep1006[sel_1006]["laplace_log_evidence"]) - float(
            ep1006["S"]["laplace_log_evidence"]
        )
        dlnz_1014_s4 = float(ep1014[sel_1014]["laplace_log_evidence"]) - float(
            ep1014["SSSS"]["laplace_log_evidence"]
        )
        dlnz_1014_p4 = float(ep1014[sel_1014]["laplace_log_evidence"]) - float(
            ep1014["PPPP"]["laplace_log_evidence"]
        )
        sel1006_w99s = [
            float(c["w99_rad_m2"])
            for c in ep1006[sel_1006]["components"]
            if isinstance(c, dict)
            and c.get("kind") == "T"
            and _is_strict_number(c.get("w99_rad_m2"))
        ]
    else:
        dlnz_1006_s6 = dlnz_1006_p3 = dlnz_1006_s = dlnz_1014_s4 = dlnz_1014_p4 = -float("inf")
        sel1006_w99s = []
    w99_mc_closure = bool(sel1006_w99s) and (
        _safe_abs_diff(
            summary["analytical_benchmarks"]["w99_used_for_mc_rad_m2"], max(sel1006_w99s)
        )
        < 1e-10
    )
    sm_1006 = mk["20231006"]["rm_synthesis"]["clean_second_moment_rad2_m4"]
    sm_1022 = mk["20231022"]["rm_synthesis"]["clean_second_moment_rad2_m4"]
    v04_ok = (
        all_sets_exact
        and all_models_valid
        and all_p0_bounded
        and all_sel_replayed
        and w99_mc_closure
        and max_chi2_recomp_diff < 1e-5
        and max_lnz_svd_diff < 1e-2
        and max_thick_fdf_diff < 1e-11
        and mk["20230904"]["selected_model"] == "S"
        and sel_1006 in ("STT", "STTT")
        and sel_1014 in ("SSTT", "STTT")
        and mk["20231022"]["selected_model"] == "S"
        and dlnz_1006_s > 500.0
        and dlnz_1006_s6 > 10.0
        and dlnz_1006_p3 > 50.0
        and dlnz_1014_s4 > 100.0
        and dlnz_1014_p4 > 100.0
        and float(sm_1006) > 500.0
        and float(sm_1022) < 10.0
    )
    add(
        "V04",
        "Exact 27-model sets, SVD Laplace replay, analytical CDF FDF & selection",
        v04_ok,
        (
            f"sets={all_sets_exact}, valid={all_models_valid}, lnz_svd_err={max_lnz_svd_diff:.1e}, "
            f"fdf_err={max_thick_fdf_diff:.1e}, "
            f"10-06 {sel_1006} vs S6/P3={dlnz_1006_s6:+.1f}/{dlnz_1006_p3:+.1f}, "
            f"10-14 {sel_1014} vs S4/P4={dlnz_1014_s4:+.1f}/{dlnz_1014_p4:+.1f}"
        ),
    )

    # V05: Independent first-principles CGS Faraday constant & density/mass/accretion benchmarks
    ab = summary["analytical_benchmarks"]
    k_rm_direct = (E_CHARGE_ESU**3 / (2.0 * math.pi * M_E_CGS**2 * C_CGS**4)) * 1.0e4
    n_rot_direct = 100.0 / (k_rm_direct * 1.0e-3 * 1.0e14)
    m_cube_direct = M_P_CGS * n_rot_direct * (1.0e14**3)
    m_sph_direct = (math.pi / 6.0) * m_cube_direct
    m_acc_ref = float(accreted_mass_budget(5.5, eta_rad=0.05, t_flare_s=12.0 * 3600.0))
    v05_ok = (
        _safe_rel_diff(ab["k_rm_rad_m2_cgs"], k_rm_direct) < 1e-13
        and _safe_rel_diff(ab["k_rm_mg_pc"], K_RM_MG_PC) < 1e-13
        and abs(float(ab["k_rm_mg_pc"]) - 811.9012) < 0.01
        and _safe_rel_diff(ab["n_e_rot_ref_cm3"], n_rot_direct) < 1e-13
        and _safe_rel_diff(ab["m_rot_cube_ref_g"], m_cube_direct) < 1e-13
        and _safe_rel_diff(ab["m_rot_sphere_ref_g"], m_sph_direct) < 1e-13
        and _safe_rel_diff(ab["sphere_to_cube_ratio"], math.pi / 6.0) < 1e-13
        and _safe_rel_diff(m_acc_ref, 1.39e24) < 1e-13
    )
    add(
        "V05",
        "First-principles CGS K_RM, n_rot, M_rot (cube/sphere) & M_acc",
        v05_ok,
        (
            f"K_RM={_fmt(ab['k_rm_mg_pc'])}, n_rot={_fmt(ab['n_e_rot_ref_cm3'], '.1f')}, "
            f"M_cube={_fmt(ab['m_rot_cube_ref_g'], '.3e')} g, "
            f"sphere/cube={_fmt(ab['sphere_to_cube_ratio'], '.4f')}"
        ),
    )

    # V06: SSA slab & sphere_exact independent radiative-transfer closure + jet_synchrotron check
    eq_ssa = ssa_sphere_equipartition(
        200.0, 1.28e9, 5.5, 2.5, 10.0, 1e4, tau_mode="asymptotic", pitch_angle_averaged=True
    )
    eq_jet = equipartition_jet_base(
        200.0, 5.5, p=2.5, nu_break_hz=1.28e9, gamma_min=10.0, gamma_max=1e4, kinetic_energy=False
    )
    b_diff = _safe_rel_diff(float(eq_ssa.b_perp_g), float(eq_jet.b_eq_g))
    r_diff = _safe_rel_diff(float(eq_ssa.radius_cm), float(eq_jet.r_transverse_cm))
    t25 = float(ssa_sphere_peak_tau(2.5, tau_mode="uniform_slab"))
    tau_resid = abs(math.expm1(t25) - 1.3 * t25)
    # Independently recompute fiducial slab and exact sphere from summary's i0_used_for_mc_mJy!
    i0_fid = float(ab["i0_used_for_mc_mJy"])
    eq_slab = ssa_sphere_equipartition(i0_fid, 1.28e9, 5.5, 2.5, 10.0, 1e4, tau_mode="uniform_slab")
    eq_sph = ssa_sphere_equipartition(i0_fid, 1.28e9, 5.5, 2.5, 10.0, 1e4, tau_mode="sphere_exact")
    # Independent radiative-transfer flux closure from B, R, N0 without trusting u_e/u_b field:
    from astrolab.faraday_mass_loading import _synchrotron_rl_coefficients  # noqa: E402

    cj25, ca25 = _synchrotron_rl_coefficients(np.array(2.5), pitch_angle_averaged=False)
    b_s, r_s, n0_s, ts = (
        float(eq_sph.b_perp_g),
        float(eq_sph.radius_cm),
        float(eq_sph.n0_gamma_cm3),
        float(eq_sph.tau_peak),
    )
    j_nu = float(cj25) * n0_s * (b_s**1.75) * (1.28e9 ** (-0.75))
    a_nu = float(ca25) * n0_s * (b_s**2.25) * (1.28e9 ** (-3.25))
    tau_back = 2.0 * r_s * a_nu
    phi_ts = 1.0 - (2.0 / (ts * ts)) * (1.0 - (1.0 + ts) * math.exp(-ts))
    f_back_mjy = (math.pi * (r_s / (5.5 * KPC_TO_CM)) ** 2 * (j_nu / a_nu) * phi_ts) / MJY_TO_CGS
    rt_flux_err = abs(f_back_mjy - i0_fid) / i0_fid
    rt_tau_err = abs(tau_back - ts) / ts
    v06_ok = (
        b_diff < 1e-12
        and r_diff < 1e-12
        and _safe_abs_diff(ab["jet_synchrotron_b_rel_diff"], b_diff) < 1e-12
        and _safe_abs_diff(ab["jet_synchrotron_r_rel_diff"], r_diff) < 1e-12
        and _safe_rel_diff(ab["fiducial_slab_b_mG"], 1e3 * float(eq_slab.b_perp_g)) < 1e-12
        and _safe_rel_diff(ab["fiducial_slab_r_cm"], float(eq_slab.radius_cm)) < 1e-12
        and _safe_rel_diff(ab["fiducial_exact_sphere_b_mG"], 1e3 * b_s) < 1e-12
        and _safe_rel_diff(ab["fiducial_exact_sphere_r_cm"], r_s) < 1e-12
        and tau_resid < 1e-12
        and rt_flux_err < 1e-12
        and rt_tau_err < 1e-12
    )
    add(
        "V06",
        "Independent SSA radiative-transfer closure & jet_synchrotron check",
        v06_ok,
        (
            f"rel diff B={b_diff:.1e}, R={r_diff:.1e}, "
            f"sphere RT flux err={rt_flux_err:.1e}, tau err={rt_tau_err:.1e}"
        ),
    )

    # V07: Conditional-domain SSA MC: independent gamma_char(B_perp), M_acc, f_rot, probability
    # bounds, AND deterministic full-ensemble seeded replay across all n_mc draws!
    mp = summary["ssa_mc_prose"]
    mc = summary["ssa_mc_config"]
    n_mc_exp = int(summary["config"]["n_mc"])
    seed_cfg = int(summary["config"]["seed"])
    blocks_ok = all(
        _check_posterior_block(d.get(k), require_positive=True)
        for d in (mp, mc)
        for k in (
            "distance_kpc",
            "b_perp_mG",
            "radius_cm",
            "diameter_cm",
            "l_cj_cm",
            "b_parallel_mG",
            "n_e_rel_cm3",
            "n_e_rot_diam_cm3",
            "m_rot_diam_cube_g",
            "m_rot_diam_sphere_g",
            "m_rot_rad_cube_g",
            "m_acc_g",
            "f_rot_diam_cube",
            "f_rot_diam_sphere",
            "f_rot_rad_cube",
            "eps_acc_k1",
            "eps_acc_k03",
            "eps_acc_k01",
        )
    )
    counts_ok = True
    for d in (mp, mc):
        if not (
            _is_strict_int(d.get("n_proposed"))
            and _is_strict_int(d.get("n_valid"))
            and _is_strict_int(d.get("n_retained"))
            and _is_strict_int(d.get("n_unused_valid"))
            and _is_strict_int(d.get("n_rejected"))
            and _is_strict_number(d.get("acceptance_fraction"))
            and _is_strict_number(d.get("asymptotic_domain_valid_fraction"))
            and _is_strict_number(d.get("rel_alone_feasible_fraction"))
            and 0.0 <= float(d["rel_alone_feasible_fraction"]) <= 1.0
            and 0.0 < float(d["acceptance_fraction"]) <= 1.0
            and int(d["n_retained"]) == n_mc_exp
            and int(d["n_proposed"]) == int(d["n_valid"]) + int(d["n_rejected"])
            and int(d["n_valid"]) == int(d["n_retained"]) + int(d["n_unused_valid"])
            and int(d["n_unused_valid"]) >= 0
            and int(d["n_rejected"]) >= 0
            and abs(float(d["acceptance_fraction"]) - int(d["n_valid"]) / int(d["n_proposed"]))
            < 1e-12
            and float(d["asymptotic_domain_valid_fraction"]) == 1.0
        ):
            counts_ok = False

    w99_used = float(ab["w99_used_for_mc_rad_m2"])
    sample_id_ok = True
    full_replay_ok = True
    for pref, d_sum, p_mode, seed_off in (
        ("mc_prose", mp, "prose", 2000),
        ("mc_cfg", mc, "config", 3000),
    ):
        d_kpc_a = npz[f"{pref}_d_kpc"]
        gmin_a = npz[f"{pref}_gmin"]
        gmax_a = npz[f"{pref}_gmax"]
        gch_a = npz[f"{pref}_gamma_char"]
        b_perp_a = npz[f"{pref}_b_perp_mG"]
        b_perp_g = b_perp_a * 1.0e-3
        b_par_g = npz[f"{pref}_b_parallel_mG"] * 1.0e-3
        diam = npz[f"{pref}_diameter_cm"]
        rad = npz[f"{pref}_radius_cm"]
        n_rel = npz[f"{pref}_n_e_rel_cm3"]
        n_rot = npz[f"{pref}_n_e_rot_cm3"]
        m_cube = npz[f"{pref}_m_rot_cube_g"]
        m_sph = npz[f"{pref}_m_rot_sph_g"]
        f_cube = npz[f"{pref}_f_rot_cube"]
        f_sph = npz[f"{pref}_f_rot_sph"]
        pos_ok = bool(np.all(b_perp_a > 0.0) and np.all(n_rel > 0.0) and np.all(n_rot > 0.0))
        # Independently recompute gamma_char from each sample's B_perp (catches shuffling!)
        gch_re = np.sqrt(
            (4.0 * math.pi * M_E_CGS * C_CGS * 1.28e9)
            / np.maximum(3.0 * E_CHARGE_ESU * b_perp_g, 1.0e-30)
        )
        gch_ok = bool(np.allclose(gch_a, gch_re, rtol=1e-12))
        domain_ok = bool(np.all((gmin_a <= gch_re) & (gch_re <= gmax_a)))
        diam_ok = bool(np.allclose(diam, 2.0 * rad, rtol=1e-12))
        w_back = K_RM_RAD_M2_CGS * n_rot * b_par_g * diam
        faraday_ok = bool(np.allclose(w_back, w99_used, rtol=1e-12))
        mass_ok = bool(np.allclose(m_cube, M_P_CGS * n_rot * diam**3, rtol=1e-12)) and bool(
            np.allclose(m_sph, (math.pi / 6.0) * m_cube, rtol=1e-12)
        )
        m_acc_a = accreted_mass_budget(d_kpc_a, eta_rad=0.05, t_flare_s=12.0 * 3600.0)
        frot_ok = bool(np.allclose(f_cube, m_cube / m_acc_a, rtol=1e-12)) and bool(
            np.allclose(f_sph, m_sph / m_acc_a, rtol=1e-12)
        )
        if not (pos_ok and gch_ok and domain_ok and diam_ok and faraday_ok and mass_ok and frot_ok):
            sample_id_ok = False

        # Deterministic full-ensemble replay closing ALL 18 JSON posterior blocks AND
        # binding ALL 21 saved NPZ sample arrays [:n_save] directly to the replay!
        rep = _replay_ssa_mc_full(seed_cfg + seed_off, n_mc_exp, w99_used, i0_fid, p_mode)
        if (
            not _is_strict_int(d_sum.get("n_proposed"))
            or not _is_strict_int(d_sum.get("n_valid"))
            or not _is_strict_number(d_sum.get("rel_alone_feasible_fraction"))
            or rep["n_proposed"] != int(d_sum["n_proposed"])
            or rep["n_valid"] != int(d_sum["n_valid"])
            or abs(rep["rel_alone_feasible_fraction"] - float(d_sum["rel_alone_feasible_fraction"]))
            > 1e-12
        ):
            full_replay_ok = False
        for fld_k, arr_full in rep["summary_arrays"].items():
            q01_r, q16_r, q50_r, q84_r, q99_r = np.percentile(
                arr_full, [1.0, 16.0, 50.0, 84.0, 99.0]
            )
            blk = d_sum.get(fld_k)
            if not isinstance(blk, dict):
                full_replay_ok = False
                continue
            for q_name, q_val in (
                ("q01", q01_r),
                ("q16", q16_r),
                ("median", q50_r),
                ("q84", q84_r),
                ("q99", q99_r),
            ):
                if _safe_rel_diff(blk.get(q_name), float(q_val)) > 1e-11:
                    full_replay_ok = False
        n_save_mc = min(n_mc_exp, 2_500)
        for npz_fld, arr_full in rep["npz_arrays"].items():
            if not bool(np.allclose(npz[f"{pref}_{npz_fld}"], arr_full[:n_save_mc], rtol=1e-12)):
                sample_id_ok = False

    b_med = mp.get("b_perp_mG", {}).get("median") if isinstance(mp.get("b_perp_mG"), dict) else None
    m_med = (
        mp.get("m_rot_diam_cube_g", {}).get("median")
        if isinstance(mp.get("m_rot_diam_cube_g"), dict)
        else None
    )
    f_med = (
        mp.get("f_rot_diam_cube", {}).get("median")
        if isinstance(mp.get("f_rot_diam_cube"), dict)
        else None
    )
    f_q99 = (
        mp.get("f_rot_diam_cube", {}).get("q99")
        if isinstance(mp.get("f_rot_diam_cube"), dict)
        else None
    )
    d_med = (
        mp.get("distance_kpc", {}).get("median")
        if isinstance(mp.get("distance_kpc"), dict)
        else None
    )
    r_med = mp.get("radius_cm", {}).get("median") if isinstance(mp.get("radius_cm"), dict) else None
    v07_ok = (
        blocks_ok
        and counts_ok
        and sample_id_ok
        and full_replay_ok
        and _is_strict_number(d_med)
        and 5.0 < float(d_med) < 6.0
        and _is_strict_number(b_med)
        and 170.0 < float(b_med) < 260.0
        and _is_strict_number(r_med)
        and 1.0e14 < float(r_med) < 1.6e14
        and _is_strict_number(m_med)
        and 0.5e21 < float(m_med) < 2.5e21
        and _is_strict_number(f_med)
        and 0.3e-3 < float(f_med) < 2.5e-3
        and _is_strict_number(f_q99)
        and float(f_q99) < 8.0e-3
    )
    m_med_e21 = float(m_med) / 1e21 if _is_strict_number(m_med) else m_med
    add(
        "V07",
        "Full-40k deterministic SSA MC replay (18 stats + 21 NPZ arrays)",
        v07_ok,
        (
            f"blocks={blocks_ok}, counts={counts_ok}, samples21={sample_id_ok}, "
            f"replay18={full_replay_ok}, B={_fmt(b_med, '.0f')} mG, "
            f"M_rot={_fmt(m_med_e21)}e21 g, f_rot={_fmt(f_med, '.2e')}"
        ),
    )

    # V08: Independent Jones & O'Dell (1977) formula & per-sample eps_acc across ALL 2x3 cases
    rb = summary["rotativity_benchmarks"]
    r3_35_dir = ((1.0 - (-0.35)) / (-2.0 * (-0.35) * (1.5 - (-0.35)))) * (9.0 / math.log(3.0))
    r10_60_dir = ((1.0 - (-0.60)) / (-2.0 * (-0.60) * (1.5 - (-0.60)))) * (100.0 / math.log(10.0))
    e1 = float(mp["eps_acc_k1"]["median"])
    e03 = float(mp["eps_acc_k03"]["median"])
    e01 = float(mp["eps_acc_k01"]["median"])
    eps_npz_ok = True
    for pref in ("mc_prose", "mc_cfg"):
        n_rel = npz[f"{pref}_n_e_rel_cm3"]
        n_rot = npz[f"{pref}_n_e_rot_cm3"]
        for suffix, km in (("eps_k1", 1.0), ("eps_k03", 0.3), ("eps_k01", 0.1)):
            exp_e = n_rel / (n_rel + n_rot / km)
            if not bool(np.allclose(npz[f"{pref}_{suffix}"], exp_e, rtol=1e-12)):
                eps_npz_ok = False
    v08_ok = (
        eps_npz_ok
        and _safe_rel_diff(rb["gmin3_a035"], r3_35_dir) < 1e-13
        and _safe_rel_diff(rb["gmin10_a060"], r10_60_dir) < 1e-13
        and 5.0 < float(rb["gmin3_a060"]) < float(rb["gmin3_a035"]) < 10.0
        and 27.0 < float(rb["gmin10_a060"]) < float(rb["gmin10_a035"]) < 46.0
        and 0.0 < e01 < e03 < e1 < 1.0
        and float(mc["eps_acc_k1"]["median"]) < e1
    )
    add(
        "V08",
        "Independent Jones & O'Dell rotativity & all-kappa_M eps_acc closure",
        v08_ok,
        (
            f"eps_npz_all6={eps_npz_ok}, "
            f"rot(3)=[{_fmt(rb['gmin3_a060'])},{_fmt(rb['gmin3_a035'])}], "
            f"rot(10)=[{_fmt(rb['gmin10_a060'], '.1f')},{_fmt(rb['gmin10_a035'], '.1f')}], "
            f"eps=({e1:.2f}/{e03:.2f}/{e01:.2f})"
        ),
    )

    # V09: Approaching-receding beaming CCDF consistency & published Table D1 EVPA catalog
    bm = summary["beaming"]
    ccdf_x = npz["beaming_ccdf_x"]
    ccdf_ge = npz["beaming_ccdf_ge"]
    ccdf_mono = bool(np.all(np.diff(ccdf_ge) <= 1e-12)) and bool(
        np.all((ccdf_ge >= 0.0) & (ccdf_ge <= 1.0))
    )
    ccdf_at_2 = float(np.interp(2.0, ccdf_x, ccdf_ge))
    ccdf_at_6 = float(np.interp(6.0, ccdf_x, ccdf_ge))
    with (REF_DIR / "table_epochs_summary.csv").open("r", newline="") as f:
        fav_rows = [r for r in csv.DictReader(f) if r["favored"] == "true"]
    n_core_csv = len({float(r["mjd"]) for r in fav_rows if r["is_ejecta"] == "false"})
    n_ej_csv = len({float(r["mjd"]) for r in fav_rows if r["is_ejecta"] == "true"})
    bm_counts_ok = (
        _is_strict_int(bm.get("n_draws"))
        and _is_strict_number(bm.get("valid_fraction"))
        and 0 < int(bm["n_draws"]) <= n_mc_exp
        and 0.90 < float(bm["valid_fraction"]) <= 1.0
        and abs(float(bm["valid_fraction"]) - int(bm["n_draws"]) / n_mc_exp) < 1e-12
    )
    v09_ok = (
        ccdf_mono
        and bm_counts_ok
        and _is_strict_number(bm.get("prob_rf_ge_2"))
        and _is_strict_number(bm.get("prob_rf_ge_6"))
        and _is_strict_number(bm.get("i_max_median_deg"))
        and abs(ccdf_at_2 - float(bm["prob_rf_ge_2"])) < 1e-12
        and abs(ccdf_at_6 - float(bm["prob_rf_ge_6"])) < 1e-12
        and 0.12 < float(bm["prob_rf_ge_2"]) < 0.25
        and 0.005 < float(bm["prob_rf_ge_6"]) < 0.04
        and 40.0 < float(bm["i_max_median_deg"]) < 60.0
        and n_core_csv == 19
        and n_ej_csv == 4
    )
    p2_val = (
        100.0 * float(bm["prob_rf_ge_2"])
        if _is_strict_number(bm["prob_rf_ge_2"])
        else bm["prob_rf_ge_2"]
    )
    p6_val = (
        100.0 * float(bm["prob_rf_ge_6"])
        if _is_strict_number(bm["prob_rf_ge_6"])
        else bm["prob_rf_ge_6"]
    )
    add(
        "V09",
        "Full-MC beaming CCDF exact-node closure & Table D1 EVPA catalog",
        v09_ok,
        (
            f"P(>=2)={_fmt(p2_val, '.1f')}% (ccdf={100*ccdf_at_2:.1f}%), "
            f"P(>=6)={_fmt(p6_val, '.1f')}%, "
            f"Table D1={n_core_csv} core+{n_ej_csv} ejecta"
        ),
    )

    # V10: Strict JSON/NPZ full-contract schema/shape/dtype audit + full cold test verification
    npz_size_mb = (out_dir / "results.npz").stat().st_size / (1024.0 * 1024.0)
    size_ok = npz_size_mb < 2.0

    cold_ok = True
    cold_msg = "skipped"
    if not skip_cold_test:
        with tempfile.TemporaryDirectory() as td:
            res = subprocess.run(
                [sys.executable, str(MAIN_SCRIPT), "--scale", "test", "--out", td],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                cold_ok = False
                cold_msg = f"rc={res.returncode}: {res.stderr.strip()[:120]}"
            else:
                sub_checks = run_checks(Path(td), skip_cold_test=True)
                sub_failed = [c["id"] for c in sub_checks if not c["ok"]]
                test_sum = json.loads((Path(td) / "summary.json").read_text())
                rel_b = _safe_rel_diff(
                    test_sum["ssa_mc_prose"]["b_perp_mG"]["median"],
                    mp["b_perp_mG"]["median"],
                )
                rel_m = _safe_rel_diff(
                    test_sum["ssa_mc_prose"]["m_rot_diam_cube_g"]["median"],
                    mp["m_rot_diam_cube_g"]["median"],
                )
                cold_ok = (
                    test_sum.get("scale") == "test"
                    and len(sub_failed) == 0
                    and rel_b < 0.05
                    and rel_m < 0.12
                )
                cold_msg = f"ok (sub_fail={sub_failed}, dB={rel_b:.3f}, dM={rel_m:.3f})"

    v10_ok = preflight_ok and size_ok and cold_ok
    add(
        "V10",
        "Strict JSON/NPZ shape/dtype contract & full cold test suite",
        v10_ok,
        (
            f"scale={scale_name}({scale_ok}), bad_json={len(bad_json)}, "
            f"contract={len(got_keys)}/{len(exp_keys)} errs={len(schema_errors)}, "
            f"npz={npz_size_mb:.2f} MiB, cold={cold_msg}"
        ),
    )

    return checks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify Hughes et al. (2026) reproduction outputs."
    )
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
    t0 = time.perf_counter()
    checks = run_checks(out_dir, skip_cold_test=args.skip_cold_test)
    elapsed = time.perf_counter() - t0

    passed = sum(1 for c in checks if c["ok"])
    report = {
        "ok": passed == len(checks),
        "passed": passed,
        "total": len(checks),
        "elapsed_s": round(elapsed, 4),
        "checks": checks,
    }
    (out_dir / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    for c in checks:
        tag = "PASS" if c["ok"] else "FAIL"
        print(f"[{tag}] {c['id']}: {c['detail']}")
    if not report["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
