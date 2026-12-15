"""Clean-room reproduction of Olivera-Nieto et al. (2026), A&A (arXiv:2607.06360).

Reproduces:
1. The 100-source black-hole X-ray binary (BHXRB) catalog synthesis and 5 GHz peak
   radio luminosity ordering (Fig. 1).
2. Censored small-sample Kendall rank correlations (Akritas & Siebert 1996) between
   >100 TeV gamma-ray luminosity and 9 binary/power properties with asymmetric
   uncertainty propagation and permutation tests (Figs. 2-3), plus the synthetic
   small-sample power curve (Sec. 6).
3. Galactic-plane spatial association of non-detected BHXRBs against unassociated
   1HGPS and 1LHAASO gamma-ray sources using a 2D Gaussian KDE null population and
   exact Poisson on/off WStat profile-likelihood statistics (Figs. 4-6), plus
   directional jet-cone coincidences and Gaia dormant black-hole checks.

Usage:
    python reproductions/2026_xrb_jets_extreme_acceleration/main.py --scale default
"""

from __future__ import annotations

import argparse
import json
import pathlib
import resource
import sys
import time
import warnings

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from astrolab._io import add_output_argument, output_directory  # noqa: E402
from astrolab.catalog_association import (  # noqa: E402
    angular_separation_deg,
    galactic_plane_kde_sample,
    jet_cone_coincidence_counts,
    on_off_separation_analysis,
    source_level_empirical_null,
)
from astrolab.censored_stats import (  # noqa: E402
    censored_kendall_permutation,
    sample_size_significance_curve,
)

SCALES: dict[str, dict[str, int]] = {
    "test": {
        "n_mc": 60,
        "n_perm": 500,
        "n_sim": 10_000,
        "n_emp_trials": 500,
        "n_power_mc": 40,
        "n_power_perm": 500,
    },
    "default": {
        "n_mc": 500,
        "n_perm": 4000,
        "n_sim": 90_774,
        "n_emp_trials": 5_000,
        "n_power_mc": 200,
        "n_power_perm": 4000,
    },
    "paper": {
        "n_mc": 1000,
        "n_perm": 10_000,
        "n_sim": 200_000,
        "n_emp_trials": 20_000,
        "n_power_mc": 400,
        "n_power_perm": 10_000,
    },
}

KPC_CM = 3.0856775814913673e21
NU_REF_HZ = 5.0e9
MJY_TO_CGS = 1.0e-26
LHAASO_LAT_DEG = 29.3577
LHAASO_MAX_ZENITH_DEG = 50.0
CYG_X3_FLARE_FLUX_100TEV = 1.75e-13  # erg cm^-2 s^-1 (Table 1)

DETECTED_TABLE1 = {
    "SS 433",
    "V4641 Sgr",
    "GRS 1915+105",
    "MAXI J1820+070",
    "Cyg X-1",
    "Cyg X-3",
}
HGPS_EXTRA_FIRM = {
    "HESS J1747-248",
    "HESS J1646-458",
    "HESS J1857+026",
    "HESS J1713-381",
}
GAIA_DORMANT_BHS = {
    "Gaia BH1": (262.1712, -0.5811),
    "Gaia BH2": (207.5697, -59.2390),
    "Gaia BH3": (294.8278, 14.9309),
}
SEP_BIN_EDGES = np.logspace(-2.0, np.log10(20.0), 34)
POWER_NS = np.array([4, 5, 6, 7, 8, 9, 10, 12, 15, 18], dtype=int)

CORR_SPECS = [
    # (key, label, col, errn_col, errp_col, lim_col, paper_tau, paper_sigma, positive)
    ("Mbh", r"$M_{\mathrm{BH}}$", "Mbh", "Mbh_errn", "Mbh_errp", "MbhLimit", 0.34, 0.30, True),
    (
        "Porb",
        r"$P_{\mathrm{orb}}$",
        "Porb",
        "Porb error",
        "Porb error",
        "PorbLimit",
        0.65,
        1.14,
        True,
    ),
    ("incl", r"$i$", "i", "i_errn", "i_errp", "iLimit", 0.33, 1.09, True),
    ("DutyCycle", "Duty cycle", "DutyCycle", None, None, None, 0.03, 0.05, True),
    (
        "Ldt_mean",
        r"$L\Delta t_{\mathrm{mean}}$",
        "Ldt_mean",
        "Ldt_mean_err",
        "Ldt_mean_err",
        None,
        0.05,
        0.08,
        True,
    ),
    (
        "Ldt_max",
        r"$L\Delta t_{\mathrm{max}}$",
        "Ldt_max",
        "Ldt_max_err",
        "Ldt_max_err",
        None,
        0.05,
        0.08,
        True,
    ),
    (
        "LpeakSDS_max",
        r"$L_{\mathrm{peak,SDS}}$",
        "LpeakSDS_max",
        "LpeakSDS_max_errn",
        "LpeakSDS_max_errp",
        None,
        -0.10,
        0.28,
        True,
    ),
    (
        "LpeakHCS_max",
        r"$L_{\mathrm{peak,HCS}}$",
        "LpeakHCS_max",
        "LpeakHCS_max_errn",
        "LpeakHCS_max_errp",
        None,
        0.81,
        1.62,
        True,
    ),
    (
        "L_radio",
        r"$L_{\mathrm{5\,GHz}}$",
        "L radio",
        "L radio_errn",
        "L radio_errp",
        None,
        0.64,
        1.53,
        True,
    ),
]


def _col_float(table: Table, name: str) -> np.ndarray:
    """Extract a 1D float array with masked/invalid entries mapped to NaN."""
    col = table[name]
    mask = np.ma.getmaskarray(col)
    out = np.full(len(table), np.nan, dtype=float)
    for i in range(len(table)):
        if not mask[i]:
            try:
                out[i] = float(col[i])
            except (TypeError, ValueError):
                out[i] = np.nan
    return out


def _col_str(table: Table, name: str) -> list[str]:
    col = table[name]
    mask = np.ma.getmaskarray(col)
    return ["" if mask[i] else str(col[i]).strip() for i in range(len(table))]


def _load_catalogs(ref_dir: pathlib.Path) -> tuple[Table, dict, dict]:
    """Load BHXRB (MIT), unassociated 1HGPS components, and unassociated 1LHAASO sources."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bhxrb = Table.read(ref_dir / "BHXRB_candidate_table_OliveraNieto2026.ecsv")

    with fits.open(ref_dir / "hgps_catalog_v1.fits.gz") as hdul:
        src = Table(hdul["HGPS_SOURCES"].data)
        comp = Table(hdul["HGPS_GAUSS_COMPONENTS"].data)
    src_cls = {str(r["Source_Name"]).strip(): str(r["Source_Class"]).strip() for r in src}
    keep_hgps = [
        i
        for i, r in enumerate(comp)
        if (
            str(r["Source_Name"]).strip() == ""
            or src_cls.get(str(r["Source_Name"]).strip()) == "Unid"
        )
        and str(r["Source_Name"]).strip() not in HGPS_EXTRA_FIRM
    ]
    h_sub = comp[keep_hgps]
    h_l = np.asarray(h_sub["GLON"], dtype=float)
    h_b = np.asarray(h_sub["GLAT"], dtype=float)
    h_icrs = SkyCoord(l=h_l * u.deg, b=h_b * u.deg, frame="galactic").icrs
    hgps = {
        "names": [str(x).strip() for x in h_sub["Component_ID"]],
        "parents": [str(x).strip() for x in h_sub["Source_Name"]],
        "l": h_l,
        "b": h_b,
        "ra": h_icrs.ra.deg,
        "dec": h_icrs.dec.deg,
    }

    with fits.open(ref_dir / "1LHAASO_catalog.fits") as hdul:
        lh = Table(hdul[1].data)
    l_ra_all = np.asarray(lh["RAJ2000"], dtype=float)
    l_dec_all = np.asarray(lh["DECJ2000"], dtype=float)
    l_gal_all = SkyCoord(ra=l_ra_all * u.deg, dec=l_dec_all * u.deg, frame="icrs").galactic
    # Baseline 1LHAASO unassociated sample: empty ASSO_Name and |b| < 20 deg (N=24;
    # matches paper Sec. 5.1 that only 4U 1957+115 lies < 0.5 deg and Fig. 5's 3 ON pairs).
    keep_lh = [
        i
        for i, r in enumerate(lh)
        if not str(r["ASSO_Name"]).strip() and abs(float(l_gal_all.b.deg[i])) < 20.0
    ]
    identified_hess = {k for k, v in src_cls.items() if v != "Unid"} | HGPS_EXTRA_FIRM
    gamma_only_pfx = (
        "HESS",
        "4FGL",
        "3FGL",
        "2HWC",
        "3HWC",
        "MGRO",
        "VER",
        "MAGIC",
        "TeV",
        "FGL",
        "FHES",
        "2FHL",
        "3FHL",
        "HAWC",
        "LHAASO",
        "1LHAASO",
    )
    keep_lh_broad = [
        i
        for i, r in enumerate(lh)
        if abs(float(l_gal_all.b.deg[i])) < 20.0
        and (
            not str(r["ASSO_Name"]).strip()
            or (
                str(r["ASSO_Name"]).strip().startswith(gamma_only_pfx)
                and str(r["ASSO_Name"]).strip() not in identified_hess
            )
        )
    ]
    l_sub = lh[keep_lh]
    lhaaso = {
        "names": [str(x).strip() for x in l_sub["Source_Name"]],
        "l": l_gal_all.l.deg[keep_lh],
        "b": l_gal_all.b.deg[keep_lh],
        "ra": l_ra_all[keep_lh],
        "dec": l_dec_all[keep_lh],
        "broad_l": l_gal_all.l.deg[keep_lh_broad],
        "broad_b": l_gal_all.b.deg[keep_lh_broad],
        "broad_count": len(keep_lh_broad),
    }
    return bhxrb, hgps, lhaaso


def _json_safe(obj):
    """Recursively convert non-finite floats (Inf/NaN) to None for strict JSON."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def _run_correlations(
    bhxrb: Table, n_mc: int, n_perm: int, *, cyg_x3_mode: str = "bubble_ul", seed_base: int = 100
) -> dict[str, dict]:
    """Compute censored Kendall tau_K across all 9 variables (comparable & all_pairs)."""
    names = _col_str(bhxrb, "FinalName")
    lg100 = _col_float(bhxrb, "Lg (>100 TeV)")
    lg100_en = _col_float(bhxrb, "Lg_errn (>100 TeV)")
    lg100_ep = _col_float(bhxrb, "Lg_errp (>100 TeV)")
    dist_kpc = _col_float(bhxrb, "FinalDist")

    has_lg = np.isfinite(lg100) & (lg100 > 0.0)
    results: dict[str, dict] = {}
    for idx, (key, _label, col, en_col, ep_col, lim_col, p_tau, p_sig, pos) in enumerate(
        CORR_SPECS
    ):
        x_all = _col_float(bhxrb, col)
        en_all = _col_float(bhxrb, en_col) if en_col else np.zeros(len(bhxrb))
        ep_all = _col_float(bhxrb, ep_col) if ep_col else np.zeros(len(bhxrb))
        lim_all = _col_str(bhxrb, lim_col) if lim_col else [""] * len(bhxrb)

        xs, x_en, x_ep, xc = [], [], [], []
        ys, y_en, y_ep, yc = [], [], [], []
        used_names = []
        for i in range(len(bhxrb)):
            if not has_lg[i]:
                continue
            xv = x_all[i]
            if not np.isfinite(xv) or xv <= 0.0:
                continue
            name = names[i]
            if name == "Cyg X-3" and cyg_x3_mode == "excluded":
                continue
            xflag = -1 if lim_all[i] == "<" else (1 if lim_all[i] == ">" else 0)
            # Sec. 4.2.1: MAXI J1820+070 duty cycle (27.14%) is an upper limit.
            if key == "DutyCycle" and name == "MAXI J1820+070":
                xflag = -1
            yv = lg100[i]
            yen = max(0.0, lg100_en[i]) if np.isfinite(lg100_en[i]) else 0.0
            yep = max(0.0, lg100_ep[i]) if np.isfinite(lg100_ep[i]) else 0.0
            if name == "Cyg X-3":
                if cyg_x3_mode == "flare_ll":
                    yv = 4.0 * np.pi * (dist_kpc[i] * KPC_CM) ** 2 * CYG_X3_FLARE_FLUX_100TEV
                    yflag, yen, yep = 1, 0.0, 0.0
                else:
                    yflag, yen, yep = -1, 0.0, 0.0
            elif yen == 0.0 and yep == 0.0:
                yflag = -1
            else:
                yflag = 0
            xs.append(xv)
            x_en.append(max(0.0, en_all[i]) if np.isfinite(en_all[i]) else 0.0)
            x_ep.append(max(0.0, ep_all[i]) if np.isfinite(ep_all[i]) else 0.0)
            xc.append(xflag)
            ys.append(yv)
            y_en.append(yen)
            y_ep.append(yep)
            yc.append(yflag)
            used_names.append(name)

        res = censored_kendall_permutation(
            xs,
            ys,
            x_cens=xc,
            y_cens=yc,
            x_err=(x_en, x_ep),
            y_err=(y_en, y_ep),
            n_mc=n_mc,
            n_perm=n_perm,
            seed=seed_base + idx,
            positive=pos,
            normalization="comparable",
        )
        res_all = censored_kendall_permutation(
            xs,
            ys,
            x_cens=xc,
            y_cens=yc,
            x_err=(x_en, x_ep),
            y_err=(y_en, y_ep),
            n_mc=n_mc,
            n_perm=n_perm,
            seed=seed_base + idx,
            positive=pos,
            normalization="all_pairs",
        )
        results[key] = {
            "n": res.n,
            "n_det_y": int(sum(1 for c in yc if c == 0)),
            "n_ul_y": int(sum(1 for c in yc if c == -1)),
            "n_ll_y": int(sum(1 for c in yc if c == 1)),
            "n_inf_point": res.n_inf,
            "n_perm_valid": res.n_perm_valid,
            "n_perm_undefined": res.n_perm_undefined,
            "tau_point": res.tau_point,
            "tau_mean": res.tau_mean,
            "tau_std": res.tau_std,
            "tau_all_pairs_mean": res_all.tau_mean,
            "p_value": res.p_value,
            "p_value_plus1": res.p_value_plus1,
            "sigma": res.sigma,
            "sigma_plus1": res.sigma_plus1,
            "paper_tau": p_tau,
            "paper_sigma": p_sig,
            "sources": used_names,
        }
    return results


def _pairwise_seps_capped(
    src_l: np.ndarray,
    src_b: np.ndarray,
    tgt_l: np.ndarray,
    tgt_b: np.ndarray,
    max_deg: float = 20.0,
) -> np.ndarray:
    """Return all pair separations strictly below ``max_deg`` in chunked memory."""
    parts: list[np.ndarray] = []
    chunk = max(1, 2_000_000 // max(tgt_l.size, 1))
    for k in range(0, src_l.size, chunk):
        sep = angular_separation_deg(
            src_l[k : k + chunk, None], src_b[k : k + chunk, None], tgt_l[None, :], tgt_b[None, :]
        )
        parts.append(sep[sep < max_deg])
    return np.concatenate(parts) if parts else np.empty(0, dtype=float)


def _pack_assoc(res) -> dict:
    return {
        "n_obs_on": res.n_obs_on,
        "n_sim_on": res.n_sim_on,
        "expected_on": res.expected_on,
        "n_obs_off": res.n_obs_off,
        "n_sim_off": res.n_sim_off,
        "alpha": res.alpha,
        "ts_sum": res.ts_sum,
        "n_on_bins_nonzero": res.n_on_bins_nonzero,
        "sigma_sum_1dof": res.sigma_sum_1dof,
        "ts_pos_sum": res.ts_pos_sum,
        "p_chi2_k": res.p_chi2_k,
        "sigma_chi2_k": res.sigma_chi2_k,
        "ts_pooled": res.ts_pooled,
        "sigma_pooled": res.sigma_pooled,
    }


def run_reproduction(scale: str, out_dir: pathlib.Path) -> dict:
    """Execute the full Olivera-Nieto et al. (2026) reproduction at the requested scale."""
    t0 = time.perf_counter()
    cfg = SCALES[scale]
    ref_dir = pathlib.Path(__file__).resolve().parent / "reference"
    bhxrb, hgps, lhaaso = _load_catalogs(ref_dir)

    names = _col_str(bhxrb, "FinalName")
    classes = _col_str(bhxrb, "Class")
    l_deg = _col_float(bhxrb, "l")
    b_deg = _col_float(bhxrb, "b")
    ra_deg = _col_float(bhxrb, "ra")
    dec_deg = _col_float(bhxrb, "dec")
    dist_kpc = _col_float(bhxrb, "FinalDist")
    f5_cgs = _col_float(bhxrb, "F5 radio")
    l_rad = _col_float(bhxrb, "L radio")
    l_rad_en = _col_float(bhxrb, "L radio_errn")
    l_rad_ep = _col_float(bhxrb, "L radio_errp")
    lg100 = _col_float(bhxrb, "Lg (>100 TeV)")
    lg100_en = _col_float(bhxrb, "Lg_errn (>100 TeV)")
    lg100_ep = _col_float(bhxrb, "Lg_errp (>100 TeV)")
    lg100_sens = _col_float(bhxrb, "Lg_sens_KM2A_point_100TeV_3p0")
    jet_pa = _col_float(bhxrb, "jet position angle")

    radio_det = np.isfinite(l_rad) & (l_rad > 0.0)
    lhaaso_fov = np.abs(dec_deg - LHAASO_LAT_DEG) <= LHAASO_MAX_ZENITH_DEG
    # Fig. 1 caption: V4641 Sgr marked outside nominal 50 deg zenith FoV.
    for i, nm in enumerate(names):
        if nm == "V4641 Sgr":
            lhaaso_fov[i] = False

    # Radio luminosity formula cross-check: L = 4 pi D^2 (nu F_nu) (not divided by 4 pi D^2).
    l_rad_recomp = 4.0 * np.pi * (dist_kpc * KPC_CM) ** 2 * f5_cgs
    ok_rad = radio_det & np.isfinite(f5_cgs) & (f5_cgs > 0.0) & np.isfinite(dist_kpc)
    rad_ratio = l_rad[ok_rad] / l_rad_recomp[ok_rad]

    # 1. Censored Kendall tau_K correlations (common random numbers across Cyg X-3 modes)
    corr_base = _run_correlations(
        bhxrb, cfg["n_mc"], cfg["n_perm"], cyg_x3_mode="bubble_ul", seed_base=100
    )
    corr_excl = _run_correlations(
        bhxrb, cfg["n_mc"], cfg["n_perm"], cyg_x3_mode="excluded", seed_base=100
    )
    corr_flare = _run_correlations(
        bhxrb, cfg["n_mc"], cfg["n_perm"], cyg_x3_mode="flare_ll", seed_base=100
    )
    i_v4 = names.index("V4641 Sgr")
    i_c3 = names.index("Cyg X-3")
    rng_c3 = np.random.default_rng(100)
    z_v4 = rng_c3.standard_normal(max(cfg["n_mc"] * 20, 5000))
    v4_draws = lg100[i_v4] + z_v4 * np.where(z_v4 >= 0.0, lg100_ep[i_v4], lg100_en[i_v4])
    v4_above_c3_frac = float(np.mean(v4_draws > lg100[i_c3]))

    power = sample_size_significance_curve(
        POWER_NS, rel_err=0.10, n_mc=cfg["n_power_mc"], n_perm=cfg["n_power_perm"], seed=300
    )

    # 2. Galactic-plane spatial association
    sep_gc = angular_separation_deg(l_deg, b_deg, 0.0, 0.0)
    in_plane_all = (np.abs(b_deg) < 20.0) & (sep_gc > 4.0)
    is_det = np.array([nm in DETECTED_TABLE1 for nm in names], dtype=bool)
    is_ab = np.array([c in {"A", "B"} for c in classes], dtype=bool)
    m_real = in_plane_all & (~is_det)
    m_rdet = m_real & radio_det
    m_rund = m_real & (~radio_det)
    m_rdet_ab = m_rdet & is_ab
    m_rund_ab = m_rund & is_ab

    # Synthetic KDE null fitted to the Galactic-plane BHXRB population
    sim_l, sim_b = galactic_plane_kde_sample(
        l_deg[in_plane_all],
        b_deg[in_plane_all],
        cfg["n_sim"],
        max_abs_b=20.0,
        min_gc_sep_deg=4.0,
        seed=42,
    )
    comb_l = np.concatenate([hgps["l"], lhaaso["l"]])
    comb_b = np.concatenate([hgps["b"], lhaaso["b"]])

    obs_hgps = _pairwise_seps_capped(l_deg[m_real], b_deg[m_real], hgps["l"], hgps["b"])
    sim_hgps = _pairwise_seps_capped(sim_l, sim_b, hgps["l"], hgps["b"])
    res_hgps = on_off_separation_analysis(obs_hgps, sim_hgps, SEP_BIN_EDGES)

    obs_lh = _pairwise_seps_capped(l_deg[m_real], b_deg[m_real], lhaaso["l"], lhaaso["b"])
    sim_lh = _pairwise_seps_capped(sim_l, sim_b, lhaaso["l"], lhaaso["b"])
    res_lh = on_off_separation_analysis(obs_lh, sim_lh, SEP_BIN_EDGES)

    obs_rdet = _pairwise_seps_capped(l_deg[m_rdet], b_deg[m_rdet], comb_l, comb_b)
    obs_rund = _pairwise_seps_capped(l_deg[m_rund], b_deg[m_rund], comb_l, comb_b)
    sim_comb = _pairwise_seps_capped(sim_l, sim_b, comb_l, comb_b)
    res_rdet = on_off_separation_analysis(obs_rdet, sim_comb, SEP_BIN_EDGES)
    res_rund = on_off_separation_analysis(obs_rund, sim_comb, SEP_BIN_EDGES)

    obs_rdet_ab = _pairwise_seps_capped(l_deg[m_rdet_ab], b_deg[m_rdet_ab], comb_l, comb_b)
    obs_rund_ab = _pairwise_seps_capped(l_deg[m_rund_ab], b_deg[m_rund_ab], comb_l, comb_b)
    res_rdet_ab = on_off_separation_analysis(obs_rdet_ab, sim_comb, SEP_BIN_EDGES)
    res_rund_ab = on_off_separation_analysis(obs_rund_ab, sim_comb, SEP_BIN_EDGES)

    # Broader 1LHAASO sensitivity (N=66 non-gamma-counterpart sources, |b|<20)
    obs_lh_broad = _pairwise_seps_capped(
        l_deg[m_real], b_deg[m_real], lhaaso["broad_l"], lhaaso["broad_b"]
    )
    sim_lh_broad = _pairwise_seps_capped(sim_l, sim_b, lhaaso["broad_l"], lhaaso["broad_b"])
    res_lh_broad = on_off_separation_analysis(obs_lh_broad, sim_lh_broad, SEP_BIN_EDGES)

    # Source-level empirical null calibration (accounts for multi-pair clustering & OFF variance)
    emp_specs = [
        ("1hgps", hgps["l"], hgps["b"], int(m_real.sum()), res_hgps.sigma_pooled, 501),
        ("1lhaaso", lhaaso["l"], lhaaso["b"], int(m_real.sum()), res_lh.sigma_pooled, 502),
        ("radio_detected", comb_l, comb_b, int(m_rdet.sum()), res_rdet.sigma_pooled, 503),
        ("radio_detected_ab", comb_l, comb_b, int(m_rdet_ab.sum()), res_rdet_ab.sigma_pooled, 504),
        ("radio_undetected", comb_l, comb_b, int(m_rund.sum()), res_rund.sigma_pooled, 505),
    ]
    emp_null: dict[str, dict] = {}
    for ekey, tl, tb, nsrc, obs_sig, eseed in emp_specs:
        er = source_level_empirical_null(
            sim_l, sim_b, tl, tb, nsrc, obs_sig, n_trials=cfg["n_emp_trials"], seed=eseed
        )
        emp_null[ekey] = {
            "n_trials": er.n_trials,
            "n_sources": er.n_sources,
            "p_one_sided": er.p_one_sided,
            "p_one_sided_plus1": er.p_one_sided_plus1,
            "sigma_one_sided": er.sigma_one_sided,
            "sigma_one_sided_plus1": er.sigma_one_sided_plus1,
            "null_mean_n_on": er.null_mean_n_on,
            "null_var_n_on": er.null_var_n_on,
        }

    # Bandwidth sensitivity audit (0.7x, 1.0x, 1.4x Scott)
    bw_audit: dict[str, dict] = {}
    for bw in (0.7, 1.0, 1.4):
        sl_b, sb_b = galactic_plane_kde_sample(
            l_deg[in_plane_all], b_deg[in_plane_all], cfg["n_sim"], bw_scale=bw, seed=42
        )
        r_h = on_off_separation_analysis(
            obs_hgps, _pairwise_seps_capped(sl_b, sb_b, hgps["l"], hgps["b"]), SEP_BIN_EDGES
        )
        r_r = on_off_separation_analysis(
            obs_rdet, _pairwise_seps_capped(sl_b, sb_b, comb_l, comb_b), SEP_BIN_EDGES
        )
        bw_audit[f"{bw:.1f}"] = {"1hgps": _pack_assoc(r_h), "radio_detected": _pack_assoc(r_r)}

    # 3. Jet-direction cone coincidences (Sec. 5.3) & Gaia dormant BHs (Sec. 5.4)
    has_pa = np.isfinite(jet_pa)
    m_pa = in_plane_all & (~is_det) & has_pa
    cone_hgps, rad_hgps = jet_cone_coincidence_counts(
        ra_deg[m_pa], dec_deg[m_pa], jet_pa[m_pa], hgps["ra"], hgps["dec"]
    )
    cone_lh, rad_lh = jet_cone_coincidence_counts(
        ra_deg[m_pa], dec_deg[m_pa], jet_pa[m_pa], lhaaso["ra"], lhaaso["dec"]
    )
    rng_pa = np.random.default_rng(77)
    sim_icrs = SkyCoord(l=sim_l * u.deg, b=sim_b * u.deg, frame="galactic").icrs
    sim_pa = rng_pa.uniform(0.0, 180.0, size=sim_l.size)
    scone_hgps, srad_hgps = jet_cone_coincidence_counts(
        sim_icrs.ra.deg, sim_icrs.dec.deg, sim_pa, hgps["ra"], hgps["dec"]
    )
    exp_cone_hgps = rad_hgps * (scone_hgps / srad_hgps) if srad_hgps else 0.0

    gaia_seps = {}
    for gname, (gra, gdec) in GAIA_DORMANT_BHS.items():
        gaia_seps[gname] = {
            "min_sep_1hgps_deg": float(
                np.min(angular_separation_deg(gra, gdec, hgps["ra"], hgps["dec"]))
            ),
            "min_sep_1lhaaso_deg": float(
                np.min(angular_separation_deg(gra, gdec, lhaaso["ra"], lhaaso["dec"]))
            ),
        }

    # Named close pairs check
    named_targets = [
        "MAXI J1631-479",
        "4U 1630-472",
        "GRO J1655-40",
        "MAXI J1848-015",
        "EXO 1846-031",
    ]
    named_hgps = {}
    for nm in named_targets:
        i = names.index(nm)
        seps = angular_separation_deg(l_deg[i], b_deg[i], hgps["l"], hgps["b"])
        j = int(np.argmin(seps))
        named_hgps[nm] = {
            "component": hgps["names"][j],
            "parent": hgps["parents"][j],
            "sep_deg": float(seps[j]),
        }
    i_4u = names.index("4U 1957+115")
    seps_4u = angular_separation_deg(l_deg[i_4u], b_deg[i_4u], lhaaso["l"], lhaaso["b"])
    j_4u = int(np.argmin(seps_4u))
    named_4u = {"source": lhaaso["names"][j_4u], "sep_deg": float(seps_4u[j_4u])}

    elapsed_s = time.perf_counter() - t0
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    l_real_w = (l_deg[in_plane_all] + 180.0) % 360.0 - 180.0
    l_sim_w = (sim_l + 180.0) % 360.0 - 180.0

    summary = {
        "scale": scale,
        "config": cfg,
        "runtime_s": round(elapsed_s, 3),
        "peak_rss_mib": round(rss_mib, 1),
        "catalog_counts": {
            "total_bhxrb": len(names),
            "radio_detected": int(radio_det.sum()),
            "radio_undetected": int((~radio_det).sum()),
            "in_plane_all": int(in_plane_all.sum()),
            "in_plane_nondet": int(m_real.sum()),
            "in_plane_radio_detected": int(m_rdet.sum()),
            "in_plane_radio_undetected": int(m_rund.sum()),
            "in_plane_radio_detected_ab": int(m_rdet_ab.sum()),
            "in_plane_radio_undetected_ab": int(m_rund_ab.sum()),
            "hgps_unassoc_components": len(hgps["names"]),
            "lhaaso_unassoc_sources": len(lhaaso["names"]),
            "lhaaso_broad_unassoc_sources": lhaaso["broad_count"],
            "total_with_jet_pa": int(has_pa.sum()),
            "radio_formula_median_ratio": float(np.median(rad_ratio)),
            "radio_formula_max_rel_diff": float(np.max(np.abs(rad_ratio - 1.0))),
            "v4641_above_cygx3_bubble_mc_frac": v4_above_c3_frac,
        },
        "galactic_null_moments": {
            "real_l_mean": float(np.mean(l_real_w)),
            "real_l_std": float(np.std(l_real_w)),
            "real_b_mean": float(np.mean(b_deg[in_plane_all])),
            "real_b_std": float(np.std(b_deg[in_plane_all])),
            "sim_l_mean": float(np.mean(l_sim_w)),
            "sim_l_std": float(np.std(l_sim_w)),
            "sim_b_mean": float(np.mean(sim_b)),
            "sim_b_std": float(np.std(sim_b)),
        },
        "correlations_100tev": corr_base,
        "correlations_100tev_cyg_x3_excluded": corr_excl,
        "correlations_100tev_cyg_x3_flare_ll": corr_flare,
        "power_curve": {k: v.tolist() for k, v in power.items()},
        "spatial_association": {
            "1hgps": _pack_assoc(res_hgps),
            "1lhaaso": _pack_assoc(res_lh),
            "1lhaaso_broad": _pack_assoc(res_lh_broad),
            "radio_detected": _pack_assoc(res_rdet),
            "radio_undetected": _pack_assoc(res_rund),
            "radio_detected_ab": _pack_assoc(res_rdet_ab),
            "radio_undetected_ab": _pack_assoc(res_rund_ab),
            "empirical_null": emp_null,
            "bw_audit": bw_audit,
        },
        "jet_cone": {
            "n_pa_sources": int(m_pa.sum()),
            "1hgps_in_cone": cone_hgps,
            "1hgps_in_2deg": rad_hgps,
            "1hgps_sim_in_cone": scone_hgps,
            "1hgps_sim_in_2deg": srad_hgps,
            "1hgps_expected_in_cone": round(exp_cone_hgps, 3),
            "1lhaaso_in_cone": cone_lh,
            "1lhaaso_in_2deg": rad_lh,
        },
        "gaia_dormant_bhs": gaia_seps,
        "named_close_pairs": {"1hgps": named_hgps, "1lhaaso_4u1957": named_4u},
    }

    np.savez_compressed(
        out_dir / "results.npz",
        sep_bin_edges=SEP_BIN_EDGES,
        sep_bin_centers=res_hgps.bin_centers,
        hgps_obs=res_hgps.obs_counts,
        hgps_exp=res_hgps.expected_counts,
        hgps_sig=res_hgps.bin_sigma,
        lh_obs=res_lh.obs_counts,
        lh_exp=res_lh.expected_counts,
        lh_sig=res_lh.bin_sigma,
        rdet_obs=res_rdet.obs_counts,
        rdet_exp=res_rdet.expected_counts,
        rdet_sig=res_rdet.bin_sigma,
        rund_obs=res_rund.obs_counts,
        rund_exp=res_rund.expected_counts,
        rund_sig=res_rund.bin_sigma,
        real_l_wrapped=l_real_w,
        real_b=b_deg[in_plane_all],
        sim_l_wrapped=l_sim_w[:25_000],
        sim_b=sim_b[:25_000],
        radio_names=np.asarray([names[i] for i in np.where(radio_det)[0]]),
        radio_l5=l_rad[radio_det],
        radio_l5_en=l_rad_en[radio_det],
        radio_l5_ep=l_rad_ep[radio_det],
        radio_fov=lhaaso_fov[radio_det],
        radio_lg100=lg100[radio_det],
        radio_lg100_en=lg100_en[radio_det],
        radio_lg100_ep=lg100_ep[radio_det],
        lg100_sens=lg100_sens,
        power_n=power["n"],
        power_tau=power["tau_mean"],
        power_sigma_perm=power["sigma_perm_plus1"],
        power_sigma_normal=power["sigma_normal"],
        power_sigma_exact=power["sigma_exact_floor"],
    )
    summary_clean = _json_safe(summary)
    (out_dir / "summary.json").write_text(
        json.dumps(summary_clean, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary_clean


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Olivera-Nieto et al. (2026) BHXRB reproduction.")
    parser.add_argument("--scale", choices=tuple(SCALES), default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out, scale=args.scale)
    summary = run_reproduction(args.scale, out_dir)
    print(
        f"Completed scale={args.scale} in {summary['runtime_s']:.2f}s "
        f"(RSS {summary['peak_rss_mib']:.1f} MiB)"
    )
    for k, v in summary["correlations_100tev"].items():
        print(
            f"  {k:13s}: N={v['n']:2d} tau={v['tau_mean']:+.3f} (paper {v['paper_tau']:+.2f}) "
            f"sig={v['sigma']:.2f} (paper {v['paper_sigma']:.2f})"
        )
    for k in (
        "1hgps",
        "1lhaaso",
        "radio_detected",
        "radio_undetected",
        "radio_detected_ab",
        "radio_undetected_ab",
    ):
        a = summary["spatial_association"][k]
        print(
            f"  assoc {k:19s}: ON={a['n_obs_on']:2d} exp={a['expected_on']:5.2f} "
            f"TS_sum={a['ts_sum']:5.2f} ({a['sigma_sum_1dof']:.2f}s, "
            f"chi2_k={a['sigma_chi2_k']:.2f}s) "
            f"TS_pool={a['ts_pooled']:5.2f} ({a['sigma_pooled']:+.2f}s)"
        )


if __name__ == "__main__":
    main()
