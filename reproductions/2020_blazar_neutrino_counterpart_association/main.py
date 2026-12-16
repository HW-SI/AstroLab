"""Clean-room reproduction of Giommi et al. (2020), MNRAS 497, 865 (arXiv:2001.09355).

Reproduces both complementary IceCube-blazar association analyses:
  - Path A (Sec. 3.1, Tables 3-4): Cross-matching 70 high-latitude IceCube tracks
    against version-locked 3HSP, 3FHL, and 4LAC catalogs with Galactic-longitude
    scrambling (preserving exact Galactic latitude b) and empirical post-trial checks.
  - Path B (Sec. 3.2-3.3, Tables 5-6, Figs. 1, 3-6): Shifted error-ellipse area and
    control-region density audit, exact Poisson-multinomial DP profile likelihood over
    multiplicity vectors (n_0, n_1, n_2, n_3, n_>=4) across scales [1.0, 1.1, 1.3, 1.5],
    one-sided vs. two-sided LBL upper limits, correlated nested-annulus trial-factor
    calibration, 3HSP redshift KS comparison, and exposure significance scaling.

Usage:
    python reproductions/2020_blazar_neutrino_counterpart_association/main.py --scale default
    python reproductions/2020_blazar_neutrino_counterpart_association/main.py --scale test
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import re
import resource
import sys
import time

import numpy as np
from scipy.special import ndtri
from scipy.stats import ks_2samp, poisson

from astrolab._io import add_output_argument, output_directory
from astrolab.catalog_association import icrs_to_galactic_deg
from astrolab.error_region_association import (
    ShiftedEllipse,
    ellipse_area_deg2,
    galactic_longitude_geometric_expectation,
    galactic_longitude_scramble_test,
    match_catalog_to_regions,
    synchronized_galactic_longitude_scramble_test,
)
from astrolab.multiplicity_likelihood import (
    expected_multiplicity_moments,
    exposure_significance_scaling,
    multiplicity_histogram,
    profile_multiplicity_likelihood,
    simulate_nested_scan_trial_factor,
)

HERE = pathlib.Path(__file__).resolve().parent
REF_DIR = HERE / "reference"

# Paper Sec. 3.2.2 control sample: 103 IBL/HBL and 103 LBL in 2573 deg^2.
CONTROL_AREA_DEG2 = 2573.0
CONTROL_N_SOURCES = 103.0
RHO_CONTROL = CONTROL_N_SOURCES / CONTROL_AREA_DEG2  # 0.04003109 deg^-2 (24.9806 deg^2/src)
RHO_PROSE_27P4 = 1.0 / 27.4  # Prose Sec. 3.2.2 quoted 1 source per 27.4 deg^2
DEFAULT_HES_RADIUS_DEG = 1.3
M87_SKY_AREA_DEG2 = 23_600.0  # -35 deg < dec < +35 deg accessible sky (Sec. 5)
SCALES = [1.0, 1.1, 1.3, 1.5]
RING_CUMULATIVE = {
    1.0: {"a"},
    1.1: {"a", "b"},
    1.3: {"a", "b", "c"},
    1.5: {"a", "b", "c", "d"},
}

# Paper Fig. 4 (counts.pdf) observed multiplicity vector at s = 1.3 (35 IBL/HBL; 17 LBL).
FIG4_IBL_HBL_1P3 = np.array([43, 20, 6, 1, 0], dtype=int)
FIG4_LBL_1P3 = np.array([56, 11, 3, 0, 0], dtype=int)

PAPER_TABLE3 = {
    "4lac_all": {"n_cat": 2794, "exp": 21.6, "obs": 26, "p": 0.20},
    "4lac_lsp": {"n_cat": 1289, "exp": 9.9, "obs": 10, "p": 0.53},
    "4lac_isp_hsp": {"n_cat": 843, "exp": 6.8, "obs": 8, "p": 0.37},
    "4lac_no_sed": {"n_cat": 662, "exp": 5.0, "obs": 8, "p": 0.13},
    "3fhl_all": {"n_cat": 1301, "exp": 9.3, "obs": 14, "p": 0.09},
    "3fhl_lsp": {"n_cat": 400, "exp": 3.1, "obs": 5, "p": 0.19},
    "3fhl_isp_hsp": {"n_cat": 901, "exp": 6.3, "obs": 9, "p": 0.18},
    "3hsp_all": {"n_cat": 2011, "exp": 15.8, "obs": 29, "p": 1e-3},
    "3hsp_gamma": {"n_cat": 1005, "exp": 7.7, "obs": 12, "p": 0.09},
}

SCALE_CONFIGS = {
    "test": {"n_scr": 500, "n_trial_mc": 500, "n_mom_mc": 2000, "n_exp_mc": 10},
    "default": {"n_scr": 10_000, "n_trial_mc": 10_000, "n_mom_mc": 20_000, "n_exp_mc": 50},
    "paper": {"n_scr": 50_000, "n_trial_mc": 50_000, "n_mom_mc": 50_000, "n_exp_mc": 150},
}


def _read_csv(name: str) -> list[dict[str, str]]:
    with (REF_DIR / name).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _json_safe(obj: object) -> object:
    """Recursively convert NumPy scalars/arrays to strict native JSON types."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _finite_or_none(val: float) -> float | None:
    """Explicitly serialize declared unbounded raw-tail sigmas (`p == 0`) as `None`."""
    f = float(val)
    return f if math.isfinite(f) else None


def _build_regions(rows: list[dict[str, str]]) -> list[ShiftedEllipse]:
    regions: list[ShiftedEllipse] = []
    for r in rows:
        ra = float(r["ra_deg"])
        dec = float(r["dec_deg"])
        if int(r["has_90_err"]) == 1:
            regions.append(
                ShiftedEllipse.from_asymmetric_bounds(
                    ra_deg=ra,
                    dec_deg=dec,
                    ra_err_plus=float(r["ra_err_plus_deg"]),
                    ra_err_minus=float(r["ra_err_minus_deg"]),
                    dec_err_plus=float(r["dec_err_plus_deg"]),
                    dec_err_minus=float(r["dec_err_minus_deg"]),
                    label=r["name"],
                )
            )
        else:
            regions.append(
                ShiftedEllipse.from_circle(
                    ra_deg=ra, dec_deg=dec, radius_deg=DEFAULT_HES_RADIUS_DEG, label=r["name"]
                )
            )
    return regions


def _peak_rss_mib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0


def _table5_histograms(
    track_names: list[str], vou_rows: list[dict[str, str]]
) -> dict[str, dict[str, list[int]]]:
    """Build literal Table 5 cumulative multiplicity histograms for IBL/HBL and LBL."""
    idx_map = {name: i for i, name in enumerate(track_names)}
    out: dict[str, dict[str, list[int]]] = {"ibl_hbl": {}, "lbl": {}}
    for s in SCALES:
        rings = RING_CUMULATIVE[s]
        c_h = np.zeros(len(track_names), dtype=int)
        c_l = np.zeros(len(track_names), dtype=int)
        for r in vou_rows:
            if r["ring"] not in rings:
                continue
            i = idx_map[r["icecube_name"]]
            if r["sed_class"] == "IBL/HBL":
                c_h[i] += 1
            elif r["sed_class"] == "LBL":
                c_l[i] += 1
        key = f"{s:.1f}"
        out["ibl_hbl"][key] = multiplicity_histogram(c_h, max_bin=4).tolist()
        out["lbl"][key] = multiplicity_histogram(c_l, max_bin=4).tolist()
    return out


def _control_region_audit(tracks: list[dict[str, str]]) -> dict[str, float]:
    """Count naive +/- 6 deg Dec-shifted 3 deg circles surviving |b| > 10 deg cut."""
    ra = np.array([float(r["ra_deg"]) for r in tracks], dtype=float)
    dec = np.array([float(r["dec_deg"]) for r in tracks], dtype=float)
    n_center_ok = 0
    n_full_disk_ok = 0
    for shift in (-6.0, 6.0):
        dec_s = dec + shift
        valid = (dec_s >= -90.0) & (dec_s <= 90.0)
        _, b_s = icrs_to_galactic_deg(ra[valid], dec_s[valid])
        n_center_ok += int(np.count_nonzero(np.abs(b_s) > 10.0))
        n_full_disk_ok += int(np.count_nonzero(np.abs(b_s) > 13.0))
    return {
        "naive_center_b_gt_10_circles": n_center_ok,
        "naive_full_disk_b_gt_10_circles": n_full_disk_ok,
        "paper_effective_circles": CONTROL_AREA_DEG2 / (math.pi * 9.0),
        "paper_control_area_deg2": CONTROL_AREA_DEG2,
        "paper_density_per_deg2": RHO_CONTROL,
        "paper_deg2_per_source_actual": 1.0 / RHO_CONTROL,
        "paper_deg2_per_source_prose": 27.4,
    }


def _profile_summary(res) -> dict[str, object]:
    return {
        "best_n": int(res.best_n),
        "ts_vs_null": float(res.ts_vs_null),
        "sigma_wilks": float(math.sqrt(max(0.0, res.ts_vs_null))),
        "ci_68": [float(res.ci_68[0]), float(res.ci_68[1])],
        "ci_95": [float(res.ci_95[0]), float(res.ci_95[1])],
        "ul_90_one_sided": float(res.ul_90_one_sided),
        "ul_95_one_sided": float(res.ul_95_one_sided),
        "ul_99_one_sided": float(res.ul_99_one_sided),
        "ul_90_two_sided": float(res.ul_90_two_sided),
    }


def _parse_redshifts(vou_rows: list[dict[str, str]], hsp_rows: list[dict[str, str]]) -> dict:
    """Compare Table 5 IBL/HBL redshifts against 3HSP catalog redshifts (Fig. 6)."""
    ibl_rows = [r for r in vou_rows if r["sed_class"] == "IBL/HBL"]
    z_all: list[float] = []
    z_strict: list[float] = []
    n_missing = 0
    n_uncertain = 0
    for r in ibl_rows:
        raw = r["redshift_raw"].strip()
        if not raw or raw in {"--", "---"}:
            n_missing += 1
            continue
        m = re.search(r"(\d+(?:\.\d+)?)", raw)
        if not m:
            n_missing += 1
            continue
        val = float(m.group(1))
        z_all.append(val)
        if ">" in raw or "?" in raw:
            n_uncertain += 1
        else:
            z_strict.append(val)

    z_3hsp = np.array(
        [float(r["z"]) for r in hsp_rows if r["z"].strip() and float(r["z"]) > 0.0], dtype=float
    )
    n_3hsp_missing = len(hsp_rows) - int(z_3hsp.size)
    z_all_arr = np.asarray(z_all, dtype=float)
    z_strict_arr = np.asarray(z_strict, dtype=float)
    ks_all = ks_2samp(z_all_arr, z_3hsp)
    ks_strict = ks_2samp(z_strict_arr, z_3hsp)

    return {
        "n_ibl_hbl_total": len(ibl_rows),
        "n_with_z": int(z_all_arr.size),
        "n_missing_z": int(n_missing),
        "n_uncertain_or_limit_z": int(n_uncertain),
        "missing_frac_ibl_hbl": n_missing / len(ibl_rows),
        "median_z_all": float(np.median(z_all_arr)),
        "min_z_all": float(np.min(z_all_arr)),
        "max_z_all": float(np.max(z_all_arr)),
        "median_z_strict": float(np.median(z_strict_arr)),
        "n_3hsp_total": len(hsp_rows),
        "n_3hsp_with_z": int(z_3hsp.size),
        "missing_frac_3hsp": n_3hsp_missing / len(hsp_rows),
        "median_z_3hsp": float(np.median(z_3hsp)),
        "ks_stat_all": float(ks_all.statistic),
        "ks_p_all": float(ks_all.pvalue),
        "ks_stat_strict": float(ks_strict.statistic),
        "ks_p_strict": float(ks_strict.pvalue),
        "_z_ibl_arr": z_all_arr,
        "_z_3hsp_arr": z_3hsp,
    }


def _run_path_a(
    regions: list[ShiftedEllipse],
    hsp_rows: list[dict[str, str]],
    fhl_rows: list[dict[str, str]],
    lac_rows: list[dict[str, str]],
    nogamma_rows: list[dict[str, str]],
    n_scr: int,
    rng: np.random.Generator,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """Run Sec. 3.1 catalog cross-matching with Galactic-longitude randomization."""

    def _subset_coords(rows, ra_k, dec_k):
        return (
            np.array([float(r[ra_k]) for r in rows], dtype=float),
            np.array([float(r[dec_k]) for r in rows], dtype=float),
        )

    blz_classes = {"bll", "fsrq", "bcu"}
    lac_blz = [r for r in lac_rows if r["class"].strip().lower() in blz_classes]
    lac_ra = np.array([float(r["ra_deg"]) for r in lac_blz], dtype=float)
    lac_dec = np.array([float(r["dec_deg"]) for r in lac_blz], dtype=float)
    lac_nu = np.array(
        [float(r["nu_hz"]) if r["nu_hz"].strip() else 0.0 for r in lac_blz], dtype=float
    )
    lac_masks = {
        "4lac_all": np.ones(len(lac_blz), dtype=bool),
        "4lac_lsp": (lac_nu > 0.0) & (lac_nu < 1e14),
        "4lac_isp_hsp": lac_nu >= 1e14,
        "4lac_no_sed": lac_nu <= 0.0,
    }

    fhl_blz = [r for r in fhl_rows if r["cl"].strip().lower() in blz_classes]
    fhl_ra = np.array([float(r["ra_deg"]) for r in fhl_blz], dtype=float)
    fhl_dec = np.array([float(r["dec_deg"]) for r in fhl_blz], dtype=float)
    fhl_nu = np.array(
        [float(r["nu_pk_hz"]) if r["nu_pk_hz"].strip() else 0.0 for r in fhl_blz], dtype=float
    )
    fhl_masks = {
        "3fhl_all": np.ones(len(fhl_blz), dtype=bool),
        "3fhl_lsp": (fhl_nu > 0.0) & (fhl_nu < 1e14),
        "3fhl_isp_hsp": fhl_nu >= 1e14,
    }

    hsp_ra = np.array([float(r["RAJ2000"]) for r in hsp_rows], dtype=float)
    hsp_dec = np.array([float(r["DEJ2000"]) for r in hsp_rows], dtype=float)
    hsp_masks = {
        "3hsp_all": np.ones(len(hsp_rows), dtype=bool),
        "3hsp_gamma": np.array([bool(r["Gamma"].strip()) for r in hsp_rows], dtype=bool),
    }

    results: dict[str, object] = {}
    null_arrays: dict[str, np.ndarray] = {}
    post_trial_by_cat: dict[str, dict[str, object]] = {}

    for cat_name, ra, dec, masks in [
        ("4lac", lac_ra, lac_dec, lac_masks),
        ("3fhl", fhl_ra, fhl_dec, fhl_masks),
        ("3hsp", hsp_ra, hsp_dec, hsp_masks),
    ]:
        sync = synchronized_galactic_longitude_scramble_test(
            ra,
            dec,
            masks,
            regions,
            scale=1.0,
            projection="coordinate_plane",
            count_mode="pairs",
            n_trials=n_scr,
            batch_size=250,
            rng=rng,
        )
        post_trial_by_cat[cat_name] = {
            "n_tests": len(masks),
            "min_p_observed": float(sync["min_p_observed"]),
            "min_p_observed_plus1": float(sync["min_p_observed_plus1"]),
            "empirical_post_trial_p": float(sync["post_trial_p"]),
            "empirical_post_trial_p_plus1": float(sync["post_trial_p_plus1"]),
            "empirical_post_trial_sigma": _finite_or_none(float(sync["post_trial_sigma"])),
            "empirical_post_trial_sigma_plus1": float(sync["post_trial_sigma_plus1"]),
            "bonferroni_p_plus1": float(sync["bonferroni_p_plus1"]),
        }
        for key, mask in masks.items():
            sub_res = sync["subsets"][key]
            m_uniq = match_catalog_to_regions(
                ra[mask], dec[mask], regions, scale=1.0, projection="coordinate_plane"
            )
            m_tang = match_catalog_to_regions(
                ra[mask], dec[mask], regions, scale=1.0, projection="tangent_plane"
            )
            geom_exp = galactic_longitude_geometric_expectation(
                ra[mask], dec[mask], regions, scale=1.0, projection="coordinate_plane", n_lon=720
            )
            null_arrays[f"path_a_null_{key}"] = np.asarray(sub_res["null_counts"], dtype=np.int32)
            results[key] = {
                "n_catalog": int(mask.sum()),
                "observed_pairs": int(sub_res["observed"]),
                "observed_unique": int(m_uniq.n_unique_sources),
                "observed_tangent_pairs": int(m_tang.n_pairs),
                "expected_mean": float(sub_res["expected_mean"]),
                "expected_geometric": float(geom_exp),
                "null_std": float(sub_res["null_std"]),
                "p_value": float(sub_res["p_value"]),
                "p_value_plus1": float(sub_res["p_value_plus1"]),
                "sigma": _finite_or_none(float(sub_res["sigma"])),
                "sigma_plus1": float(sub_res["sigma_plus1"]),
                "paper": PAPER_TABLE3[key],
            }

    # Exact 3HSP closure check: 29 total = 12 gamma + 17 non-gamma (Table 4).
    m_hsp = match_catalog_to_regions(
        hsp_ra, hsp_dec, regions, scale=1.0, projection="coordinate_plane"
    )
    matched_hsp_gamma = [
        hsp_rows[s]["Name"] for _, s in m_hsp.matched_pairs if hsp_rows[s]["Gamma"].strip()
    ]
    matched_hsp_nogamma = [
        hsp_rows[s]["Name"] for _, s in m_hsp.matched_pairs if not hsp_rows[s]["Gamma"].strip()
    ]

    def _norm(name: str) -> str:
        return re.sub(r"\s+", "", name).upper()

    t4_set = {_norm(r["source_name"]) for r in nogamma_rows}
    found_ng_set = {_norm(x) for x in matched_hsp_nogamma}

    # Paired-seed projection comparison on 3HSP All (coordinate_plane vs tangent_plane).
    paired_seed = 9001
    res_hsp_coord_p = galactic_longitude_scramble_test(
        hsp_ra,
        hsp_dec,
        regions,
        scale=1.0,
        projection="coordinate_plane",
        n_trials=min(n_scr, 2000),
        rng=np.random.default_rng(paired_seed),
    )
    res_hsp_tang_p = galactic_longitude_scramble_test(
        hsp_ra,
        hsp_dec,
        regions,
        scale=1.0,
        projection="tangent_plane",
        n_trials=min(n_scr, 2000),
        rng=np.random.default_rng(paired_seed),
    )
    geom_hsp_tang = galactic_longitude_geometric_expectation(
        hsp_ra, hsp_dec, regions, scale=1.0, projection="tangent_plane", n_lon=720
    )

    p_global_bonf9 = min(1.0, 9.0 * min(results[k]["p_value_plus1"] for k in PAPER_TABLE3))
    results["post_trial_by_catalog"] = post_trial_by_cat
    results["3hsp_closure"] = {
        "matched_total": int(m_hsp.n_pairs),
        "matched_gamma": len(matched_hsp_gamma),
        "matched_nogamma": len(matched_hsp_nogamma),
        "table4_count": len(nogamma_rows),
        "table4_overlap": len(t4_set & found_ng_set),
        "paired_coord_expected": float(res_hsp_coord_p["expected_mean"]),
        "paired_tangent_expected": float(res_hsp_tang_p["expected_mean"]),
        "geometric_tangent_expected": float(geom_hsp_tang),
        "bonferroni_9_p": float(p_global_bonf9),
        "bonferroni_9_sigma": float(-ndtri(p_global_bonf9)),
    }
    return results, null_arrays


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce Giommi et al. (2020) IceCube-Blazar study"
    )
    parser.add_argument("--scale", choices=tuple(SCALE_CONFIGS), default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    cfg = SCALE_CONFIGS[args.scale]
    out_dir = output_directory(parser, __file__, args.out, scale=args.scale)

    t0 = time.perf_counter()
    rng = np.random.default_rng(20200127)

    # 1. Load staged datasets
    tracks_70 = _read_csv("icecube_tracks_70.csv")
    tracks_24 = _read_csv("icecube_tracks_excluded_24.csv")
    vou_72 = _read_csv("vou_counterparts_72.csv")
    nogamma_17 = _read_csv("3hsp_nogamma_matches_17.csv")
    hsp_rows = _read_csv("3hsp_catalog.csv")
    fhl_rows = _read_csv("3fhl_catalog.csv")
    lac_rows = _read_csv("4lac_highlat_catalog.csv")

    regions = _build_regions(tracks_70)
    track_names = [r["name"] for r in tracks_70]
    ra_70 = np.array([float(r["ra_deg"]) for r in tracks_70], dtype=float)
    dec_70 = np.array([float(r["dec_deg"]) for r in tracks_70], dtype=float)
    pub_b_70 = np.array([float(r["published_gal_lat_deg"]) for r in tracks_70], dtype=float)
    l_70, true_b_70 = icrs_to_galactic_deg(ra_70, dec_70)
    b_diffs = np.abs(true_b_70 - pub_b_70)
    worst_b_idx = int(np.argmax(b_diffs))

    # Classify excluded 24 tracks into 3 mutually exclusive masks:
    # (1) |b| <= 10 deg, (2) |b| > 10 deg and area > 9*pi (28.274 deg^2), (3) other exclusions.
    excl_regions = _build_regions(tracks_24)
    excl_areas = ellipse_area_deg2(excl_regions, scale=1.0, projection="coordinate_plane")
    excl_pub_b = np.array([float(r["published_gal_lat_deg"]) for r in tracks_24], dtype=float)
    area_cut_deg2 = math.pi * 9.0
    excl_low_b_mask = np.abs(excl_pub_b) <= 10.0
    excl_large_area_mask = (~excl_low_b_mask) & (excl_areas > area_cut_deg2)
    excl_other_mask = (~excl_low_b_mask) & (~excl_large_area_mask)
    n_excl_low_b = int(np.count_nonzero(excl_low_b_mask))
    n_excl_large_area = int(np.count_nonzero(excl_large_area_mask))
    n_excl_other = int(np.count_nonzero(excl_other_mask))
    excl_190619a_area = float(excl_areas[[r["name"] for r in tracks_24].index("IceCube-190619A")])

    # 2. Exact ellipse areas & Table 6 background expectations
    area_coord_1 = ellipse_area_deg2(regions, scale=1.0, projection="coordinate_plane")
    area_tang_1 = ellipse_area_deg2(regions, scale=1.0, projection="tangent_plane")
    tot_coord = float(area_coord_1.sum())
    tot_tang = float(area_tang_1.sum())
    bg_table = {}
    for s in SCALES:
        k = f"{s:.1f}"
        bg_table[k] = {
            "area_coord_deg2": tot_coord * s * s,
            "area_tang_deg2": tot_tang * s * s,
            "expected_coord_103_2573": tot_coord * s * s * RHO_CONTROL,
            "expected_tang_103_2573": tot_tang * s * s * RHO_CONTROL,
            "expected_coord_27p4": tot_coord * s * s * RHO_PROSE_27P4,
        }

    # 3. Path A: Catalog cross-matching with Galactic-longitude scrambling
    path_a, path_a_arrays = _run_path_a(
        regions, hsp_rows, fhl_rows, lac_rows, nogamma_17, cfg["n_scr"], rng
    )

    # 4. Path B: Exact multiplicity profile likelihood (Fig. 4 + literal Table 5 + tangent audit)
    mu_coord_1 = area_coord_1 * RHO_CONTROL
    mu_tang_1 = area_tang_1 * RHO_CONTROL
    t5_hists = _table5_histograms(track_names, vou_72)

    prof_fig4_hbl = profile_multiplicity_likelihood(
        FIG4_IBL_HBL_1P3, mu_coord_1 * 1.3**2, max_signal=40
    )
    prof_fig4_hbl_tang = profile_multiplicity_likelihood(
        FIG4_IBL_HBL_1P3, mu_tang_1 * 1.3**2, max_signal=40
    )
    prof_fig4_lbl = profile_multiplicity_likelihood(
        FIG4_LBL_1P3, mu_coord_1 * 1.3**2, max_signal=40
    )

    t5_profiles: dict[str, dict[str, object]] = {"ibl_hbl": {}, "lbl": {}}
    for s in SCALES:
        k = f"{s:.1f}"
        mu_s = mu_coord_1 * (s * s)
        ph = profile_multiplicity_likelihood(t5_hists["ibl_hbl"][k], mu_s, max_signal=40)
        pl = profile_multiplicity_likelihood(t5_hists["lbl"][k], mu_s, max_signal=40)
        t5_profiles["ibl_hbl"][k] = {
            "hist": t5_hists["ibl_hbl"][k],
            "total_sources": int(sum(m * c for m, c in enumerate(t5_hists["ibl_hbl"][k]))),
            **_profile_summary(ph),
        }
        t5_profiles["lbl"][k] = {
            "hist": t5_hists["lbl"][k],
            "total_sources": int(sum(m * c for m, c in enumerate(t5_hists["lbl"][k]))),
            **_profile_summary(pl),
        }

    # Exact Poisson tail check at s = 1.3 (paper prose quotes 1.5e-3 vs exact 1.61e-3)
    poisson_p_35_at_20p1 = float(poisson.sf(34, 20.1))
    poisson_p_35_at_exact = float(poisson.sf(34, float((mu_coord_1 * 1.3**2).sum())))

    # Exact + MC multiplicity moments at s = 1.3 (Fig. 4 bands)
    mom_h0 = expected_multiplicity_moments(
        mu_coord_1 * 1.3**2, n_signal=0, n_trials=cfg["n_mom_mc"], rng=rng
    )
    mom_h1_15 = expected_multiplicity_moments(
        mu_coord_1 * 1.3**2, n_signal=15, n_trials=cfg["n_mom_mc"], rng=rng
    )
    pull_hbl = (FIG4_IBL_HBL_1P3 - mom_h0["mean_exact"]) / np.maximum(mom_h0["std_mc"], 1e-12)
    pull_lbl = (FIG4_LBL_1P3 - mom_h0["mean_exact"]) / np.maximum(mom_h0["std_mc"], 1e-12)

    # 5. Correlated nested-scale trial-factor calibration across [1.0, 1.1, 1.3, 1.5]
    trials_exact = simulate_nested_scan_trial_factor(
        mu_coord_1,
        SCALES,
        obs_best_ts=prof_fig4_hbl.ts_vs_null,
        max_signal=40,
        n_trials=cfg["n_trial_mc"],
        rng=rng,
    )
    # Also evaluate empirical post-trial p at the paper's published TS=12.51.
    max_ts_null = np.asarray(trials_exact["max_ts_null"], dtype=float)
    p_post_paper_ts = float(
        (np.count_nonzero(max_ts_null >= 12.51 - 1e-12) + 1) / (max_ts_null.size + 1)
    )

    # 6. Redshift distribution (Fig. 6) & Exposure significance scaling (Sec. 5)
    z_info = _parse_redshifts(vou_72, hsp_rows)
    z_ibl_arr = z_info.pop("_z_ibl_arr")
    z_3hsp_arr = z_info.pop("_z_3hsp_arr")

    exp_scaling = exposure_significance_scaling(
        mu_coord_1 * 1.3**2,
        signal_fraction=15.0 / 70.0,
        exposure_multipliers=[1.0, 1.5, 2.0, 2.5],
        n_trials=cfg["n_exp_mc"],
        rng=rng,
    )

    elapsed = time.perf_counter() - t0
    rss_mib = _peak_rss_mib()

    summary = {
        "scale": args.scale,
        "config": cfg,
        "runtime_s": round(elapsed, 3),
        "peak_rss_mib": round(rss_mib, 1),
        "sample_audit": {
            "n_tracks_included": len(tracks_70),
            "n_tracks_excluded": len(tracks_24),
            "n_excluded_low_b": n_excl_low_b,
            "n_excluded_large_area": n_excl_large_area,
            "n_excluded_other": n_excl_other,
            "excl_190619a_area_deg2": excl_190619a_area,
            "n_hes_fixed_radius": sum(1 for r in regions if r.is_circle),
            "n_vou_total": len(vou_72),
            "n_vou_ibl_hbl": sum(1 for r in vou_72 if r["sed_class"] == "IBL/HBL"),
            "n_vou_lbl": sum(1 for r in vou_72 if r["sed_class"] == "LBL"),
            "n_vou_m87": sum(1 for r in vou_72 if r["sed_class"] == "M87"),
            "m87_chance_prob_coord": tot_coord / M87_SKY_AREA_DEG2,
            "m87_chance_prob_tang": tot_tang / M87_SKY_AREA_DEG2,
            "worst_gal_lat_typo_track": track_names[worst_b_idx],
            "worst_gal_lat_published_deg": float(pub_b_70[worst_b_idx]),
            "worst_gal_lat_true_deg": float(true_b_70[worst_b_idx]),
            "worst_gal_lat_diff_deg": float(b_diffs[worst_b_idx]),
            "max_other_gal_lat_diff_deg": float(np.max(np.delete(b_diffs, worst_b_idx))),
            "control_region_audit": _control_region_audit(tracks_70),
        },
        "areas_and_backgrounds": bg_table,
        "path_a_catalog_crossmatch": path_a,
        "path_b_multiplicity_likelihood": {
            "fig4_ibl_hbl_1p3_coord": {
                "hist": FIG4_IBL_HBL_1P3.tolist(),
                "total_sources": 35,
                **_profile_summary(prof_fig4_hbl),
                "paper_best_n": 15,
                "paper_ci_68_halfwidth": 3.6,
                "paper_ts": 12.51,
                "paper_local_sigma": 3.56,
            },
            "fig4_ibl_hbl_1p3_tangent": {
                "hist": FIG4_IBL_HBL_1P3.tolist(),
                "total_sources": 35,
                **_profile_summary(prof_fig4_hbl_tang),
            },
            "fig4_lbl_1p3_coord": {
                "hist": FIG4_LBL_1P3.tolist(),
                "total_sources": 17,
                **_profile_summary(prof_fig4_lbl),
                "paper_ul_90": 3.48,
            },
            "table5_literal_profiles": t5_profiles,
            "poisson_p_35_at_20p1": poisson_p_35_at_20p1,
            "poisson_p_35_at_exact_20p13": poisson_p_35_at_exact,
            "moments_1p3_h0": {k: v.tolist() for k, v in mom_h0.items()},
            "moments_1p3_h1_15": {k: v.tolist() for k, v in mom_h1_15.items()},
            "pull_fig4_hbl": pull_hbl.tolist(),
            "pull_fig4_lbl": pull_lbl.tolist(),
        },
        "nested_scan_trial_calibration": {
            "scales": trials_exact["scales"],
            "n_trials": cfg["n_trial_mc"],
            "n_unique_hists_evaluated": trials_exact["n_unique_hists_evaluated"],
            "local_exceedances": trials_exact["local_exceedances"],
            "local_p_values": trials_exact["local_p_values"],
            "local_p_plus1": trials_exact["local_p_plus1"],
            "post_trial_exceedances": trials_exact["post_trial_exceedances"],
            "post_trial_p": trials_exact["post_trial_p"],
            "post_trial_p_ci95": trials_exact["post_trial_p_ci95"],
            "post_trial_p_plus1": trials_exact["post_trial_p_plus1"],
            "post_trial_sigma": _finite_or_none(float(trials_exact["post_trial_sigma"])),
            "post_trial_sigma_plus1": trials_exact["post_trial_sigma_plus1"],
            "post_trial_2class_p_plus1": min(1.0, 2.0 * float(trials_exact["post_trial_p_plus1"])),
            "post_trial_2class_sigma_plus1": float(
                -ndtri(min(1.0 - 1e-15, 2.0 * float(trials_exact["post_trial_p_plus1"])))
            ),
            "post_trial_2class_sigma_ci95": [
                float(-ndtri(min(1.0 - 1e-15, 2.0 * float(trials_exact["post_trial_p_ci95"][1])))),
                (
                    float(
                        -ndtri(min(1.0 - 1e-15, 2.0 * float(trials_exact["post_trial_p_ci95"][0])))
                    )
                    if float(trials_exact["post_trial_p_ci95"][0]) > 0.0
                    else None
                ),
            ],
            "trial_factor_raw": _finite_or_none(float(trials_exact["trial_factor_raw"])),
            "trial_factor_plus1": trials_exact["trial_factor_plus1"],
            "threshold_trial_factors": {
                k: {
                    "mean_local_p": float(v["mean_local_p"]),
                    "post_trial_p": float(v["post_trial_p"]),
                    "trial_factor": _finite_or_none(float(v["trial_factor"])),
                }
                for k, v in trials_exact["threshold_trial_factors"].items()
            },
            "post_trial_p_plus1_at_paper_ts_12p51": p_post_paper_ts,
            "paper_trial_factor_4scales": 1.64,
            "paper_trial_factor_total": 3.28,
            "paper_post_trial_p": 6.2e-4,
            "paper_post_trial_sigma": 3.23,
        },
        "redshift_comparison": z_info,
        "exposure_scaling": exp_scaling,
    }

    (out_dir / "summary.json").write_text(
        json.dumps(_json_safe(summary), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        out_dir / "results.npz",
        ra_70=ra_70,
        dec_70=dec_70,
        l_70=l_70,
        b_70=true_b_70,
        area_coord_1=area_coord_1,
        area_tang_1=area_tang_1,
        excl_ra=np.array([float(r["ra_deg"]) for r in tracks_24], dtype=float),
        excl_dec=np.array([float(r["dec_deg"]) for r in tracks_24], dtype=float),
        excl_b=excl_pub_b,
        excl_areas=excl_areas,
        n_grid=prof_fig4_hbl.n_grid,
        dts_fig4_hbl=prof_fig4_hbl.delta_ts,
        dts_fig4_hbl_tang=prof_fig4_hbl_tang.delta_ts,
        dts_t5_hbl_1p3=profile_multiplicity_likelihood(
            t5_hists["ibl_hbl"]["1.3"], mu_coord_1 * 1.3**2, max_signal=40
        ).delta_ts,
        dts_fig4_lbl=prof_fig4_lbl.delta_ts,
        max_ts_null=max_ts_null,
        z_ibl=z_ibl_arr,
        z_3hsp=z_3hsp_arr,
        **path_a_arrays,
    )

    print(f"Completed scale={args.scale} in {elapsed:.2f}s (RSS {rss_mib:.1f} MiB)")
    print(
        f"  Areas: coord={tot_coord:.3f} deg^2 (exp@1.3={tot_coord*1.69*RHO_CONTROL:.2f}), "
        f"tang={tot_tang:.3f} deg^2 (exp@1.3={tot_tang*1.69*RHO_CONTROL:.2f})"
    )
    print(
        f"  Path A 3HSP All: obs={path_a['3hsp_all']['observed_pairs']} "
        f"(exp={path_a['3hsp_all']['expected_mean']:.2f}, "
        f"p={path_a['3hsp_all']['p_value_plus1']:.4g}, "
        f"sig={path_a['3hsp_all']['sigma_plus1']:.2f}s); "
        f"4LAC={path_a['4lac_all']['observed_pairs']}; 3FHL={path_a['3fhl_all']['observed_pairs']}"
    )
    print(
        f"  Path B Fig4 IBL/HBL (s=1.3): N_hat={prof_fig4_hbl.best_n}, "
        f"TS={prof_fig4_hbl.ts_vs_null:.2f} (paper 12.51), "
        f"T5 literal N_hat={t5_profiles['ibl_hbl']['1.3']['best_n']}, "
        f"TS={t5_profiles['ibl_hbl']['1.3']['ts_vs_null']:.2f}"
    )
    print(
        f"  Path B LBL (s=1.3): N_hat={prof_fig4_lbl.best_n}, "
        f"UL90(1-sided)={prof_fig4_lbl.ul_90_one_sided:.2f} (paper 3.48), "
        f"UL90(2-sided)={prof_fig4_lbl.ul_90_two_sided:.2f}"
    )
    print(
        f"  Nested trials ({cfg['n_trial_mc']}): "
        f"p_post(+1)={trials_exact['post_trial_p_plus1']:.4g}, "
        f"f_eff(+1)={trials_exact['trial_factor_plus1']:.2f} (paper 1.64); "
        f"Exposure alpha={exp_scaling['fit_exponent']:.2f} (paper 0.55), "
        f"T_5sig={exp_scaling['exposure_for_5sigma']:.2f}x"
    )


if __name__ == "__main__":
    main()
