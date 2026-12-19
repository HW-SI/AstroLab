"""Reproduce Tank, Crocker & Krumholz (2025/2026), OJA DOI 10.33232/001c.164086.

Analysis and independent physical audit of the spatio-spectral morphology of the Fermi
Bubbles (`arXiv:2511.07066v2`, Zenodo `10.5281/zenodo.19675422` CC-BY-4.0):

  1. Lossless bit-for-bit unpack of all 20,736 shared non-zero HEALPix (`NSIDE=128` RING)
     best-fit pixel spectra (`proton_EPL`, `electron_EPL`, `proton_BPL`, `electron_BPL`),
     exact total CR energy budgets (>1 GeV and >5.6 GeV), degenerate-fit audit, latitude
     spectral hardening, and BPL break-index distribution (Delta alpha < 1).
  2. Axisymmetric 3D North/South bubble surface R(z) fitted to the 20,736-pixel sky
     footprint, sightline chord depths d(l, b), prism volumes V = Omega D^2 d, and local
     CR energy density maps u_CRe(l, b) and u_CRp(l, b) plus CR vs. thermal gas pressure.
  3. Calibrated Popescu et al. (2017)-like multi-component Galactic spatial ISRF grid
     (bulge/disk starlight + MIR/warm/cold dust + uniform 2.73 K CMB), path-averaged
     ISRF along bubble sightlines, exact Blumenthal-Gould KN IC forward spectra at
     benchmark pixels `a` and `b`, KN/Thomson suppression ratios, and continuum vs.
     unweighted 135-wavelength-bin ISRF audit.
  4. Independent hadronic forward modeling (pure-H Kafexhiu+2014 Pythia8 vs. Naima-style
     nuclear enhancement), full-bubble 1-316.23 GeV hadronic luminosity, and t_had ~ 104 Gyr.
  5. Independent variable-projection PL/EPL/BPL spectral re-fitting to the 10-bin observed
     Platz+2023 M2 non-dust gamma-ray SEDs at benchmark pixels `a` and `b`.
  6. Exact full-KN IC cooling-time map t_IC(E_cut) across the bubbles auditing the physical
     CMB-only upper limit t_IC,total <= t_IC,CMB (0.537 Myr at point `a`).

Inputs consumed by `main.py` (`cold_run_reference: true` in `meta.yaml`):
  - `reference/zenodo_fits.npz`: real published catalog data (Zenodo 19675422, CC-BY-4.0).
  - `reference/point_ab_sed.csv`: observed Platz+2023 M2 non-dust gamma-ray SEDs at `a` & `b`.
  (`reference/external_benchmarks.json` is strictly isolated to `figures.py` and `verify.py`.)

Run:  ./.conda/bin/python reproductions/2025_fermi_bubbles_spatio_spectral/main.py [--scale test]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import astropy.constants as const
import numpy as np

from astrolab import hadronic_pp as hpp
from astrolab import hadronic_radiation as hrad
from astrolab import leptonic_radiation as lr
from astrolab import nuclear_enhancement as nuc
from astrolab._io import add_output_argument, output_directory
from astrolab.axisymmetric_geometry import (
    AxisymmetricSurface,
    line_of_sight_average,
    pixel_prism_volume_cm3,
    ray_axisymmetric_intersections,
)
from astrolab.radiation_fields import (
    EV_TO_ERG,
    GreybodyComponent,
    SpatialISRFGrid,
    blackbody_u_lambda,
    composite_isrf_grid,
    photon_number_density,
    split_isrf_components,
)
from astrolab.spectral_inversion import (
    broken_power_law_spectrum,
    cr_total_energy_erg,
    exponential_cutoff_power_law,
    fit_spectral_model,
    log_grid_quadrature_weights,
)

HERE = Path(__file__).resolve().parent
REF_DIR = HERE / "reference"

SCALES = {
    "test": {"n_e_rad": 160, "n_los": 12, "n_scan": 128, "map_stride": 4},
    "default": {"n_e_rad": 320, "n_los": 20, "n_scan": 256, "map_stride": 1},
    "paper": {"n_e_rad": 640, "n_los": 32, "n_scan": 384, "map_stride": 1},
}

# Physical constants & fiducial parameters (Tank, Crocker & Krumholz 2025/2026)
R_SUN_KPC = 8.2
KPC_TO_CM = float(const.kpc.cgs.value)
YR_TO_S = lr.YR_TO_S
MYR_TO_S = 1.0e6 * YR_TO_S
GYR_TO_S = 1.0e9 * YR_TO_S
GEV_TO_ERG = lr.GEV_TO_ERG
M_P_GEV = float(const.m_p.cgs.value * lr.C_CGS**2 / GEV_TO_ERG)
N_H_FIDUCIAL = 1.0e-3  # cm^-3
T_CMB_K = 2.73  # K (Naima built-in CMB temperature used by Tank+2025)
HEALPIX_NSIDE = 128
PIXEL_OMEGA_SR = 4.0 * math.pi / (12.0 * HEALPIX_NSIDE**2)  # 6.3915866e-5 sr
E0_GEV = 10.0
ROW_INDEX_A = 4322
ROW_INDEX_B = 19275

# Axisymmetric Beta-teardrop R(z) parameters fitted strictly to the 20,736 Zenodo sky footprint
# (North: z_max = 11.4 kpc, R_max = 4.08 kpc; South: z_max = 13.0 kpc, R_max = 4.02 kpc).
NORTH_PROFILE_PARAMS = (11.4, 4.08, 0.65, 0.60)
SOUTH_PROFILE_PARAMS = (13.0, 4.02, 0.70, 0.65)

# Standard multi-latitude / multi-longitude diagnostic sightlines (pure sky coordinates)
DEPTH_PROBE_COORDS: dict[str, tuple[float, float]] = {
    "a": (0.375, 44.99388),
    "b": (1.054688, 1.193748),
    "N_15_0": (0.0, 15.0),
    "N_30_0": (0.0, 30.0),
    "N_45_0": (0.0, 45.0),
    "N_30_p15": (15.0, 30.0),
    "N_30_m15": (-15.0, 30.0),
    "S_15_0": (0.0, -15.0),
    "S_30_0": (0.0, -30.0),
    "S_45_0": (0.0, -45.0),
    "S_30_p15": (15.0, -30.0),
    "S_30_m15": (-15.0, -30.0),
}


def unpack_zenodo_catalog(npz_path: Path) -> dict[str, np.ndarray]:
    """Losslessly unpack byte-shuffled float64 Zenodo 19675422 shared non-zero pixel fits."""
    with np.load(npz_path, allow_pickle=False) as z:
        row_idx = np.asarray(z["row_index_u16"], dtype=np.int64)
        shuffled = np.asarray(z["data_f64_col_byteshuffled"], dtype=np.uint8)
        n_total = int(z["n_total_pixels"])
    arr = np.ascontiguousarray(np.transpose(shuffled, (0, 2, 1))).view("<f8").reshape(16, -1).T
    lat_deg = arr[:, 0].copy()
    lon_deg_360 = arr[:, 1].copy()
    lon_deg = np.where(lon_deg_360 > 180.0, lon_deg_360 - 360.0, lon_deg_360)
    return {
        "row_index": row_idx,
        "n_total_pixels": np.array(n_total, dtype=np.int64),
        "lat_deg": lat_deg,
        "lon_deg_360": lon_deg_360,
        "lon_deg": lon_deg,
        "proton_epl": arr[:, 2:5].copy(),  # [A (eV^-1), alpha, E_cut (GeV)]
        "electron_epl": arr[:, 5:8].copy(),  # [A (eV^-1), alpha, E_cut (GeV)]
        "proton_bpl": arr[:, 8:12].copy(),  # [A (eV^-1), E_break (GeV), alpha_1, alpha_2]
        "electron_bpl": arr[:, 12:16].copy(),  # [A (eV^-1), E_break (GeV), alpha_1, alpha_2]
    }


def load_point_ab_sed(csv_path: Path) -> dict[str, dict[str, np.ndarray]]:
    """Read 10-bin observed Platz+2023 M2 non-dust gamma-ray SEDs at points `a` and `b`."""
    out: dict[str, dict[str, list[float]]] = {}
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            pt = row["point"].strip()
            bucket = out.setdefault(pt, {"energy_gev": [], "sed": [], "err": []})
            bucket["energy_gev"].append(float(row["energy_gev"]))
            bucket["sed"].append(float(row["sed_erg_cm2_s"]))
            bucket["err"].append(float(row["sed_err_erg_cm2_s"]))
    return {
        pt: {k: np.asarray(v, dtype=np.float64) for k, v in vals.items()}
        for pt, vals in out.items()
    }


def build_bubble_surface() -> (
    tuple[AxisymmetricSurface, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
):
    """Construct North/South axisymmetric Fermi Bubble surface R(z)."""

    def _beta_teardrop(
        h_kpc: float, r_max: float, a_exp: float, b_exp: float
    ) -> tuple[np.ndarray, np.ndarray]:
        z_nodes = np.linspace(0.0, h_kpc, 240)
        u = z_nodes / h_kpc
        u_pk = a_exp / (a_exp + b_exp)
        pk = (u_pk**a_exp) * ((1.0 - u_pk) ** b_exp)
        r_nodes = r_max * (u**a_exp) * ((1.0 - u) ** b_exp) / pk
        r_nodes[0] = 0.0
        r_nodes[-1] = 0.0
        return z_nodes, r_nodes

    zn, rn = _beta_teardrop(*NORTH_PROFILE_PARAMS)
    zs, rs = _beta_teardrop(*SOUTH_PROFILE_PARAMS)
    surf = AxisymmetricSurface.from_profiles(zn, rn, zs, rs)
    return surf, zn, rn, zs, rs


def build_popescu_like_isrf() -> tuple[SpatialISRFGrid, list[GreybodyComponent], np.ndarray]:
    """Build a 5-component greybody cylindrical proxy ISRF calibrated to Popescu+2017 Fig. 2."""
    r_grid = np.array(
        [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0]
    )
    z_grid = np.array([0.0, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0])
    lam_grid = np.geomspace(0.09, 1000.0, 200)

    def u_star_bulge(r: np.ndarray, z: np.ndarray) -> np.ndarray:
        d = np.sqrt(r**2 + (z / 0.65) ** 2)
        return 375.0 / (1.0 + d / 0.35) ** 3.2

    def u_star_disk(r: np.ndarray, z: np.ndarray) -> np.ndarray:
        return 3.5 * np.exp(-r / 4.2) / (1.0 + (z / 1.98) ** 2)

    def u_dust_mir(r: np.ndarray, z: np.ndarray) -> np.ndarray:
        return 0.80 * np.exp(-r / 4.0) / (1.0 + (z / 1.55) ** 2)

    def u_dust_warm(r: np.ndarray, z: np.ndarray) -> np.ndarray:
        return 7.0 * np.exp(-r / 3.5) / (1.0 + (z / 0.35) ** 2)

    def u_dust_cold(r: np.ndarray, z: np.ndarray) -> np.ndarray:
        return 0.68 * np.exp(-r / 4.8) / (1.0 + (z / 2.40) ** 2)

    components = [
        GreybodyComponent("bulge_nir", 2900.0, u_star_bulge),
        GreybodyComponent("disk_opt", 3000.0, u_star_disk),
        GreybodyComponent("mir_dust", 280.0, u_dust_mir),
        GreybodyComponent("warm_dust", 63.0, u_dust_warm),
        GreybodyComponent("cold_dust", 32.5, u_dust_cold),
    ]
    grid = composite_isrf_grid(r_grid, z_grid, lam_grid, components, r_split_kpc=4.0, n_fit=3)
    return grid, components, lam_grid


def hadronic_response_matrix(
    e_gamma_gev: np.ndarray,
    e_p_total_gev: np.ndarray,
    distance_cm: float,
    *,
    nuclear_enhanced: bool,
    n_h_cm3: float = N_H_FIDUCIAL,
) -> np.ndarray:
    """Linear response R[j, k] mapping proton dN/dE_tot [eV^-1] to E_g^2 dPhi/dE_g [erg cm^-2 s^-1].

    Uses Kafexhiu+2014 Pythia8 differential cross-section evaluated on proton kinetic energy
    T_p = E_tot - m_p c^2, with v = c convention matching Naima PionDecay (and optionally
    Naima-style nuclear enhancement via `astrolab.nuclear_enhancement`).
    """
    t_p_gev = e_p_total_gev - M_P_GEV
    # Kafexhiu differential cross-section dsigma/dE_gamma in cm^2 GeV^-1: shape (N_p, N_g)
    dsigma = (
        hpp.pp_gamma_differential_cross_section(
            t_p_gev[:, None], e_gamma_gev[None, :], model="pythia8"
        )
        * hrad.MB_TO_CM2
    )
    if nuclear_enhanced:
        # Naima-style Kafexhiu+2014 nuclear enhancement factor (eps_c=1.37, eps_1=0.29, eps_2=0.10)
        sigma_r_pp = math.pi * nuc.PROTON_GEOMETRIC_RADIUS_FM**2 * nuc.FM2_TO_MB
        coeffs = nuc.NuclearEnhancementCoefficients(
            eps_c=1.37, eps_1=0.29, eps_2=0.10, sigma_r_pp_mb=sigma_r_pp
        )
        enh = nuc.nuclear_enhancement_factor(
            t_p_gev, coeffs, hpp.pp_inelastic_cross_section, low_energy_policy="clamp"
        )
        dsigma = dsigma * enh[:, None]
    w_gev = log_grid_quadrature_weights(e_p_total_gev)  # dE_p in GeV
    # dN/dE_tot in GeV^-1 is 1e9 * (dN/dE_tot in eV^-1);
    # flux E_g^2 dPhi/dE_g [erg cm^-2 s^-1] = (E_g^2 [GeV^2] * GEV_TO_ERG [erg/GeV])
    # * (c * n_H / (4 pi D^2)) * sum_k (1e9 * dN/dE_eV) * dsigma[k, j] * w_gev[k]
    prefactor = (
        (e_gamma_gev**2)
        * GEV_TO_ERG
        * (lr.C_CGS * n_h_cm3 / (4.0 * math.pi * distance_cm**2))
        * 1.0e9
    )
    return prefactor[:, None] * dsigma.T * w_gev[None, :]


def leptonic_response_matrix(
    e_gamma_gev: np.ndarray,
    e_e_gev: np.ndarray,
    distance_cm: float,
    wavelength_um: np.ndarray,
    u_lambda_ev_cm3_um: np.ndarray,
) -> np.ndarray:
    """Response R[j, k] mapping electron dN/dE [eV^-1] to E_g^2 dPhi/dE_g [erg cm^-2 s^-1]."""
    eg_erg = e_gamma_gev * GEV_TO_ERG
    ee_erg = e_e_gev * GEV_TO_ERG
    eps_erg, n_ph = photon_number_density(wavelength_um, u_lambda_ev_cm3_um, energy_unit="erg")
    kern = lr.ic_photon_kernel(eg_erg, ee_erg, eps_erg, n_ph)  # s^-1 erg^-1, shape (N_g, N_e)
    w_erg = log_grid_quadrature_weights(ee_erg)  # dE_e in erg
    # dN/dE_erg = (dN/dE_eV) / EV_TO_ERG
    prefactor = (eg_erg**2) / (4.0 * math.pi * distance_cm**2) / EV_TO_ERG
    return prefactor[:, None] * kern * w_erg[None, :]


def run_reproduction(cfg: dict[str, int]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Run all scientific stages at the requested numerical scale."""
    cat = unpack_zenodo_catalog(REF_DIR / "zenodo_fits.npz")
    obs_ab = load_point_ab_sed(REF_DIR / "point_ab_sed.csv")
    n_pix = int(cat["lat_deg"].size)
    lat_deg, lon_deg = cat["lat_deg"], cat["lon_deg"]
    lat_rad, lon_rad = np.deg2rad(lat_deg), np.deg2rad(lon_deg)
    row_idx = cat["row_index"]
    ia = int(np.where(row_idx == ROW_INDEX_A)[0][0])
    ib = int(np.where(row_idx == ROW_INDEX_B)[0][0])

    # -------------------------------------------------------------------------
    # Stage 1: Exact 20,736-pixel energy budgets, anomalies, hardening & BPL Delta alpha
    # -------------------------------------------------------------------------
    w_p_epl_1 = cr_total_energy_erg("EPL", cat["proton_epl"], 1.0, e0_gev=E0_GEV)
    w_p_bpl_1 = cr_total_energy_erg("BPL", cat["proton_bpl"], 1.0, e0_gev=E0_GEV)
    w_e_epl_1 = cr_total_energy_erg("EPL", cat["electron_epl"], 1.0, e0_gev=E0_GEV)
    w_e_bpl_1 = cr_total_energy_erg("BPL", cat["electron_bpl"], 1.0, e0_gev=E0_GEV)
    w_p_epl_5p6 = cr_total_energy_erg("EPL", cat["proton_epl"], 5.6, e0_gev=E0_GEV)
    w_p_bpl_5p6 = cr_total_energy_erg("BPL", cat["proton_bpl"], 5.6, e0_gev=E0_GEV)
    w_e_epl_5p6 = cr_total_energy_erg("EPL", cat["electron_epl"], 5.6, e0_gev=E0_GEV)
    w_e_bpl_5p6 = cr_total_energy_erg("BPL", cat["electron_bpl"], 5.6, e0_gev=E0_GEV)

    energy_budgets = {
        "n_nonzero_pixels": n_pix,
        "total_solid_angle_sr": float(n_pix * PIXEL_OMEGA_SR),
        "proton_epl_gt_1gev_erg": float(np.sum(w_p_epl_1)),
        "proton_bpl_gt_1gev_erg": float(np.sum(w_p_bpl_1)),
        "electron_epl_gt_1gev_erg": float(np.sum(w_e_epl_1)),
        "electron_bpl_gt_1gev_erg": float(np.sum(w_e_bpl_1)),
        "proton_epl_gt_5p6gev_erg": float(np.sum(w_p_epl_5p6)),
        "proton_bpl_gt_5p6gev_erg": float(np.sum(w_p_bpl_5p6)),
        "electron_epl_gt_5p6gev_erg": float(np.sum(w_e_epl_5p6)),
        "electron_bpl_gt_5p6gev_erg": float(np.sum(w_e_bpl_5p6)),
        "anomalies": {
            "n_electron_epl_ecut_gt_10tev": int(np.sum(cat["electron_epl"][:, 2] > 1.0e4)),
            "max_electron_epl_ecut_gev": float(np.max(cat["electron_epl"][:, 2])),
            "max_electron_bpl_alpha2": float(np.max(cat["electron_bpl"][:, 3])),
            "n_proton_epl_ecut_gt_10tev": int(np.sum(cat["proton_epl"][:, 2] > 1.0e4)),
        },
    }

    # Latitude-binned spectral hardening (5-deg bins from -60 to +60 deg) & BPL Delta alpha
    lat_edges = np.linspace(-60.0, 60.0, 25)
    lat_centers = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    p_alpha_med = np.full(lat_centers.size, np.nan)
    e_alpha_med = np.full(lat_centers.size, np.nan)
    p_ecut_med = np.full(lat_centers.size, np.nan)
    e_ecut_med = np.full(lat_centers.size, np.nan)
    for k, (lo, hi) in enumerate(zip(lat_edges[:-1], lat_edges[1:])):
        m = (lat_deg >= lo) & (lat_deg < hi)
        if np.any(m):
            p_alpha_med[k] = float(np.median(cat["proton_epl"][m, 1]))
            e_alpha_med[k] = float(np.median(cat["electron_epl"][m, 1]))
            p_ecut_med[k] = float(np.median(cat["proton_epl"][m, 2]))
            e_ecut_med[k] = float(np.median(cat["electron_epl"][m, 2]))

    dalpha_p = cat["proton_bpl"][:, 3] - cat["proton_bpl"][:, 2]
    dalpha_e = cat["electron_bpl"][:, 3] - cat["electron_bpl"][:, 2]
    m_south_tip = lat_deg < -35.0
    m_north_cap = lat_deg > 35.0
    m_mid_lat = np.abs(lat_deg) < 20.0
    morphology = {
        "proton_epl_alpha_median_south_tip": float(np.median(cat["proton_epl"][m_south_tip, 1])),
        "proton_epl_alpha_median_north_cap": float(np.median(cat["proton_epl"][m_north_cap, 1])),
        "proton_epl_alpha_median_low_lat": float(np.median(cat["proton_epl"][m_mid_lat, 1])),
        "electron_epl_alpha_median_south_tip": float(
            np.median(cat["electron_epl"][m_south_tip, 1])
        ),
        "electron_epl_alpha_median_north_cap": float(
            np.median(cat["electron_epl"][m_north_cap, 1])
        ),
        "electron_epl_alpha_median_low_lat": float(np.median(cat["electron_epl"][m_mid_lat, 1])),
        "proton_bpl_dalpha_median": float(np.median(dalpha_p)),
        "proton_bpl_dalpha_frac_lt_1": float(np.mean(dalpha_p < 1.0)),
        "electron_bpl_dalpha_median": float(np.median(dalpha_e)),
        "electron_bpl_dalpha_frac_lt_1": float(np.mean(dalpha_e < 1.0)),
    }

    # -------------------------------------------------------------------------
    # Stage 2: 3D Axisymmetric Geometry, LOS depths & CR energy densities
    # -------------------------------------------------------------------------
    surf, zn, rn, zs, rs = build_bubble_surface()
    stride = int(cfg["map_stride"])
    map_idx = np.unique(np.concatenate([np.arange(0, n_pix, stride), np.array([ia, ib])]))
    ia_m = int(np.where(map_idx == ia)[0][0])
    ib_m = int(np.where(map_idx == ib)[0][0])

    inter = ray_axisymmetric_intersections(
        surf,
        lon_rad[map_idx],
        lat_rad[map_idx],
        r_sun_kpc=R_SUN_KPC,
        n_scan=int(cfg["n_scan"]),
        n_bisect=36,
    )
    hit = inter.hit
    depth_kpc = inter.depth_kpc
    # Consistent distance convention: use D_plane = R0 / (cos b cos l) for BOTH the forward
    # radiative normalization (W ~ D^2) and the pixel prism volume V = Omega D_plane^2 d
    # (inferred from Sec. 5.1 wording and commented-out TeX line 314; not uniquely printed as
    # an equation in the published text). Also compute a fixed-catalog-energy volume sensitivity
    # check holding Zenodo W fixed while substituting chord-midpoint distance D_mid in V.
    d_plane_kpc = R_SUN_KPC / (np.cos(lat_rad[map_idx]) * np.cos(lon_rad[map_idx]))
    vol_plane_cm3 = np.where(
        hit & (depth_kpc > 0.0),
        pixel_prism_volume_cm3(
            np.where(hit, depth_kpc, 0.0),
            np.where(hit, d_plane_kpc, 0.0),
            PIXEL_OMEGA_SR,
        ),
        np.nan,
    )
    vol_mid_cm3 = np.where(
        hit & (depth_kpc > 0.0),
        pixel_prism_volume_cm3(
            np.where(hit, depth_kpc, 0.0),
            np.where(hit, inter.s_mid_kpc, 0.0),
            PIXEL_OMEGA_SR,
        ),
        np.nan,
    )
    u_cre_ev_cm3 = np.where(
        hit & (vol_plane_cm3 > 0.0), w_e_epl_1[map_idx] / (vol_plane_cm3 * EV_TO_ERG), np.nan
    )
    u_crp_ev_cm3 = np.where(
        hit & (vol_plane_cm3 > 0.0), w_p_epl_1[map_idx] / (vol_plane_cm3 * EV_TO_ERG), np.nan
    )
    u_cre_dmid_ev_cm3 = np.where(
        hit & (vol_mid_cm3 > 0.0), w_e_epl_1[map_idx] / (vol_mid_cm3 * EV_TO_ERG), np.nan
    )
    u_crp_dmid_ev_cm3 = np.where(
        hit & (vol_mid_cm3 > 0.0), w_p_epl_1[map_idx] / (vol_mid_cm3 * EV_TO_ERG), np.nan
    )

    # Limb & latitude CRe energy density audit (explicitly including depth > 0.5 kpc cut and
    # matched-longitude |l|<8 deg latitude check across both D_plane and D_mid conventions).
    abs_lat_m = np.abs(lat_deg[map_idx])
    abs_lon_m = np.abs(lon_deg[map_idx])
    valid_u = hit & np.isfinite(u_cre_ev_cm3) & (depth_kpc > 0.5)
    low_core = valid_u & (abs_lat_m < 20.0) & (abs_lon_m < 10.0)
    high_cap = valid_u & (abs_lat_m > 35.0)
    low_spine = valid_u & (abs_lat_m < 20.0) & (abs_lon_m < 8.0)
    high_spine = valid_u & (abs_lat_m > 35.0) & (abs_lon_m < 8.0)
    outer_limb = valid_u & (abs_lat_m > 15.0) & (abs_lon_m > 16.0)
    inner_spine = valid_u & (abs_lat_m > 15.0) & (abs_lon_m < 8.0)

    k_b_ev_k = float(const.k_B.cgs.value / EV_TO_ERG)
    p_crp_over_kb_med = float(np.nanmedian(u_crp_ev_cm3[valid_u]) / (3.0 * k_b_ev_k))
    p_crp_dmid_over_kb_med = float(np.nanmedian(u_crp_dmid_ev_cm3[valid_u]) / (3.0 * k_b_ev_k))
    # Thermal pressure P_th / k_B = 2.3 n_H T (fully ionized He/H=0.1, T = 4.5e6 K)
    p_th_over_kb = 2.3 * N_H_FIDUCIAL * 4.5e6

    # Evaluate chord depths at 12 multi-latitude / multi-longitude probe sightlines
    probe_names = list(DEPTH_PROBE_COORDS.keys())
    probe_lon = np.deg2rad([DEPTH_PROBE_COORDS[k][0] for k in probe_names])
    probe_lat = np.deg2rad([DEPTH_PROBE_COORDS[k][1] for k in probe_names])
    probe_inter = ray_axisymmetric_intersections(
        surf, probe_lon, probe_lat, r_sun_kpc=R_SUN_KPC, n_scan=int(cfg["n_scan"]), n_bisect=36
    )
    depth_probes = {name: float(d) for name, d in zip(probe_names, probe_inter.depth_kpc)}

    # Exact single-HEALPix-ring comparison of Zenodo non-zero mask max |l| vs Beta-teardrop
    # projected boundary evaluated at the exact same ring latitude (refined via bisection).
    unique_rings = np.unique(np.round(lat_deg, 6))
    lon_scan_deg = np.linspace(0.0, 35.0, 701)
    boundary_residuals_deg: list[dict[str, float]] = []
    for b_target in (1.193748, 5.0, 15.0, 30.0, 45.0, -15.0, -30.0, -45.0):
        b_ring = float(unique_rings[int(np.argmin(np.abs(unique_rings - b_target)))])
        ring = np.abs(lat_deg - b_ring) < 1.0e-4
        zenodo_max_abs_l = float(np.max(np.abs(lon_deg[ring])))
        b_rad = np.deg2rad(b_ring)
        scan_inter = ray_axisymmetric_intersections(
            surf,
            np.deg2rad(lon_scan_deg),
            np.full_like(lon_scan_deg, b_rad),
            r_sun_kpc=R_SUN_KPC,
            n_scan=128,
            n_bisect=24,
        )
        hit_idx = np.flatnonzero(scan_inter.hit)
        if hit_idx.size and int(hit_idx[-1]) + 1 < lon_scan_deg.size:
            lo_deg = float(lon_scan_deg[int(hit_idx[-1])])
            hi_deg = float(lon_scan_deg[int(hit_idx[-1]) + 1])
            for _ in range(28):
                mid_deg = 0.5 * (lo_deg + hi_deg)
                mid_hit = bool(
                    ray_axisymmetric_intersections(
                        surf,
                        np.deg2rad(mid_deg),
                        b_rad,
                        r_sun_kpc=R_SUN_KPC,
                        n_scan=256,
                        n_bisect=24,
                    ).hit
                )
                if mid_hit:
                    lo_deg = mid_deg
                else:
                    hi_deg = mid_deg
            model_max_abs_l = 0.5 * (lo_deg + hi_deg)
        else:
            model_max_abs_l = float(lon_scan_deg[hit_idx[-1]]) if hit_idx.size else 0.0
        boundary_residuals_deg.append(
            {
                "target_lat_deg": float(b_target),
                "ring_lat_deg": b_ring,
                "n_ring_pixels": int(np.sum(ring)),
                "zenodo_max_abs_lon_deg": zenodo_max_abs_l,
                "model_max_abs_lon_deg": float(model_max_abs_l),
                "residual_deg": float(model_max_abs_l - zenodo_max_abs_l),
            }
        )

    geometry_summary = {
        "distance_convention_primary": (
            "D_plane = R_sun / (cos b cos l) (unified with radiative normalization)"
        ),
        "d_mid_sensitivity_note": (
            "Fixed-catalog-energy volume sensitivity (holds Zenodo W fixed while replacing "
            "D_plane with D_mid in V; rescaling W ~ D^2 simultaneously would cancel D^2)."
        ),
        "n_mapped_pixels": int(map_idx.size),
        "n_valid_energy_density_pixels_depth_gt_0p5kpc": int(np.sum(valid_u)),
        "hit_fraction": float(np.mean(hit)),
        "multi_segment_count": int(np.sum(inter.n_segments > 1)),
        "point_a_depth_kpc": float(depth_kpc[ia_m]),
        "point_b_depth_kpc": float(depth_kpc[ib_m]),
        "depth_probes_kpc": depth_probes,
        "boundary_residuals_deg": boundary_residuals_deg,
        "point_a_d_plane_kpc": float(d_plane_kpc[ia_m]),
        "point_b_d_plane_kpc": float(d_plane_kpc[ib_m]),
        "max_depth_kpc": float(np.max(depth_kpc[hit])),
        "median_depth_kpc": float(np.median(depth_kpc[hit])),
        "u_cre_ev_cm3_median_low_core": float(np.median(u_cre_ev_cm3[low_core])),
        "u_cre_ev_cm3_median_high_cap": float(np.median(u_cre_ev_cm3[high_cap])),
        "u_cre_ev_cm3_median_inner_spine": float(np.median(u_cre_ev_cm3[inner_spine])),
        "u_cre_ev_cm3_median_outer_limb": float(np.median(u_cre_ev_cm3[outer_limb])),
        "u_cre_limb_to_spine_d_plane": float(
            np.median(u_cre_ev_cm3[outer_limb]) / np.median(u_cre_ev_cm3[inner_spine])
        ),
        "u_cre_high_to_low_d_plane": float(
            np.median(u_cre_ev_cm3[high_cap]) / np.median(u_cre_ev_cm3[low_core])
        ),
        "u_cre_high_to_low_matched_lon_d_plane": float(
            np.median(u_cre_ev_cm3[high_spine]) / np.median(u_cre_ev_cm3[low_spine])
        ),
        "u_cre_limb_to_spine_d_mid": float(
            np.median(u_cre_dmid_ev_cm3[outer_limb]) / np.median(u_cre_dmid_ev_cm3[inner_spine])
        ),
        "u_cre_high_to_low_d_mid": float(
            np.median(u_cre_dmid_ev_cm3[high_cap]) / np.median(u_cre_dmid_ev_cm3[low_core])
        ),
        "u_cre_high_to_low_matched_lon_d_mid": float(
            np.median(u_cre_dmid_ev_cm3[high_spine]) / np.median(u_cre_dmid_ev_cm3[low_spine])
        ),
        "u_crp_ev_cm3_median_bubble": float(np.median(u_crp_ev_cm3[valid_u])),
        "u_crp_ev_cm3_median_bubble_d_mid": float(np.median(u_crp_dmid_ev_cm3[valid_u])),
        "p_crp_over_kb_k_cm3_median": p_crp_over_kb_med,
        "p_crp_over_kb_k_cm3_median_d_mid": p_crp_dmid_over_kb_med,
        "p_th_over_kb_k_cm3_4p5mk": float(p_th_over_kb),
        "p_crp_to_p_th_ratio_median": float(p_crp_over_kb_med / p_th_over_kb),
        "p_crp_to_p_th_ratio_median_d_mid": float(p_crp_dmid_over_kb_med / p_th_over_kb),
    }

    # -------------------------------------------------------------------------
    # Stage 3: Calibrated Popescu-like spatial ISRF, LOS averages & point a/b IC audit
    # -------------------------------------------------------------------------
    isrf_grid, isrf_comps, lam_grid = build_popescu_like_isrf()
    # Evaluate GC (0, 0) and halo (0, 8 kpc) ISRF spectra (matching Popescu+2017 Fig. 2)
    u_lam_gc = isrf_grid.u_lambda_at(0.0, 0.0)
    u_lam_halo = isrf_grid.u_lambda_at(0.0, 8.0)
    lam_cmb_plot = np.geomspace(100.0, 1.0e4, 160)
    u_lam_cmb_plot = blackbody_u_lambda(lam_cmb_plot, T_CMB_K)

    # Unified path-averaged SpatialISRFGrid along EVERY hit sightline (used identically for
    # sky cooling maps, single-point spectra, and spectral inversions; zero silent NaN zeroing!).
    u_lam_avg_map, _ = line_of_sight_average(
        isrf_grid.u_lambda_at,
        surf,
        lon_rad[map_idx],
        lat_rad[map_idx],
        r_sun_kpc=R_SUN_KPC,
        n_nodes=int(cfg["n_los"]),
        intersections=inter,
        ray_chunk_size=1024,
    )
    if not np.all(np.isfinite(u_lam_avg_map[hit])):
        raise ValueError("Non-finite path-averaged ISRF encountered on valid hit bubble pixel(s).")

    # Measure finite-wavelength-grid truncation error at GC (0,0) and halo (0,8) vs analytic sum U_c
    u_analytic_gc = float(sum(float(c.energy_density_fn(0.0, 0.0)) for c in isrf_comps))
    u_analytic_halo = float(sum(float(c.energy_density_fn(0.0, 8.0)) for c in isrf_comps))
    u_grid_gc = float(np.trapezoid(lam_grid * u_lam_gc, np.log(lam_grid)))
    u_grid_halo = float(np.trapezoid(lam_grid * u_lam_halo, np.log(lam_grid)))
    isrf_band_trunc_err_gc = abs(u_grid_gc / u_analytic_gc - 1.0)
    isrf_band_trunc_err_halo = abs(u_grid_halo / u_analytic_halo - 1.0)

    # Point a and b exact LOS-averaged ISRF spectra and IC component decomposition (using the
    # exact same unified u_lam_avg_map, including `far_tail` so SED and cooling match!).
    n_e_rad = int(cfg["n_e_rad"])
    e_e_gev = np.geomspace(1.0, 1.0e5, n_e_rad)
    e_gamma_ab = obs_ab["a"]["energy_gev"]
    e_gamma_dense = np.geomspace(1.0, 350.0, 60)

    # Popescu+2017 discrete sampling multipliers for the unweighted-bin audit hypothesis
    dln_15 = float(np.log(5.0 / 0.091) / 14.0)
    dln_120 = float(np.log(1000.0 / 3.0) / 119.0)

    ab_forward: dict[str, Any] = {}
    ab_arrays: dict[str, np.ndarray] = {}
    for pt, idx_full, idx_m in (("a", ia, ia_m), ("b", ib, ib_m)):
        u_avg_lam = u_lam_avg_map[idx_m]
        sp = split_isrf_components(
            lam_grid, u_avg_lam, star_max_um=3.0, dust_max_um=300.0, cmb_temperature_k=T_CMB_K
        )
        d_cm = float(d_plane_kpc[idx_m]) * KPC_TO_CM
        e_par = cat["electron_epl"][idx_full]
        ne_ev = exponential_cutoff_power_law(e_e_gev, e_par[0], e_par[1], e_par[2], e0=E0_GEV)

        comp_seds: dict[str, np.ndarray] = {}
        comp_seds_dense: dict[str, np.ndarray] = {}
        r_lep_tot = np.zeros((e_gamma_ab.size, e_e_gev.size), dtype=np.float64)
        for cname, comp in sp.items():
            r_mat = leptonic_response_matrix(
                e_gamma_ab, e_e_gev, d_cm, comp.wavelength_um, comp.u_lambda
            )
            r_lep_tot += r_mat
            comp_seds[cname] = r_mat @ ne_ev
            if cname in ("starlight", "dust", "cmb"):
                r_dense = leptonic_response_matrix(
                    e_gamma_dense, e_e_gev, d_cm, comp.wavelength_um, comp.u_lambda
                )
                comp_seds_dense[cname] = r_dense @ ne_ev
                ab_arrays[f"pt_{pt}_ic_{cname}"] = comp_seds[cname]
                ab_arrays[f"pt_{pt}_ic_{cname}_dense"] = comp_seds_dense[cname]

        # Hadronic forward spectra (pure-H vs Naima-style nuclear enhancement, EPL & BPL)
        e_p_gev = np.geomspace(2.0, 1.0e5, n_e_rad)
        p_epl = cat["proton_epl"][idx_full]
        p_bpl = cat["proton_bpl"][idx_full]
        np_epl_ev = exponential_cutoff_power_law(e_p_gev, p_epl[0], p_epl[1], p_epl[2], e0=E0_GEV)
        np_bpl_ev = broken_power_law_spectrum(
            e_p_gev, p_bpl[0], p_bpl[1], p_bpl[2], p_bpl[3], e0=E0_GEV
        )
        r_had_pure = hadronic_response_matrix(e_gamma_ab, e_p_gev, d_cm, nuclear_enhanced=False)
        r_had_enh = hadronic_response_matrix(e_gamma_ab, e_p_gev, d_cm, nuclear_enhanced=True)
        r_had_pure_d = hadronic_response_matrix(
            e_gamma_dense, e_p_gev, d_cm, nuclear_enhanced=False
        )
        r_had_enh_d = hadronic_response_matrix(e_gamma_dense, e_p_gev, d_cm, nuclear_enhanced=True)

        ab_arrays[f"pt_{pt}_had_epl_pure"] = r_had_pure @ np_epl_ev
        ab_arrays[f"pt_{pt}_had_epl_enh"] = r_had_enh @ np_epl_ev
        ab_arrays[f"pt_{pt}_had_bpl_enh"] = r_had_enh @ np_bpl_ev
        ab_arrays[f"pt_{pt}_had_epl_pure_dense"] = r_had_pure_d @ np_epl_ev
        ab_arrays[f"pt_{pt}_had_epl_enh_dense"] = r_had_enh_d @ np_epl_ev
        ab_arrays[f"pt_{pt}_had_bpl_enh_dense"] = r_had_enh_d @ np_bpl_ev

        # Independent variable-projection PL/EPL/BPL spectral re-fitting against observed SEDs
        y_obs, y_err = obs_ab[pt]["sed"], obs_ab[pt]["err"]

        fits_pt: dict[str, Any] = {}
        for ch_name, r_fit, e_grid_fit, bnds_extra in (
            ("hadronic_enh", r_had_enh, e_p_gev, {"e_cut": (100.0, 2.0e5), "e_break": (20.0, 5e3)}),
            (
                "hadronic_pure",
                r_had_pure,
                e_p_gev,
                {"e_cut": (100.0, 2.0e5), "e_break": (20.0, 5e3)},
            ),
            (
                "leptonic_continuum",
                r_lep_tot,
                e_e_gev,
                {"e_cut": (100.0, 2.0e5), "e_break": (20.0, 5e3)},
            ),
        ):
            fits_pt[ch_name] = {}
            for mname in ("PL", "EPL", "BPL"):
                bnds = (
                    {"alpha": (1.5, 4.8)}
                    if mname == "PL"
                    else (
                        {"alpha": (1.5, 4.8), "e_cut": bnds_extra["e_cut"]}
                        if mname == "EPL"
                        else {
                            "e_break": bnds_extra["e_break"],
                            "alpha_1": (1.5, 4.5),
                            "alpha_2": (1.8, 5.5),
                        }
                    )
                )
                n_st = 12 if mname == "BPL" else 8
                res_f = fit_spectral_model(
                    mname, y_obs, y_err, r_fit, e_grid_fit, e0=E0_GEV, bounds=bnds, n_starts=n_st
                )
                w_fit_1gev = float(cr_total_energy_erg(mname, res_f.params, 1.0, e0_gev=E0_GEV))
                fits_pt[ch_name][mname] = {
                    "params": res_f.params.tolist(),
                    "chi2": float(res_f.chi2),
                    "dof": int(res_f.dof),
                    "chi2_red": float(res_f.chi2_red),
                    "energy_gt_1gev_erg": w_fit_1gev if math.isfinite(w_fit_1gev) else None,
                    "flags": list(res_f.flags),
                }
                ab_arrays[f"pt_{pt}_fit_{ch_name}_{mname}"] = res_f.model_flux

        w_e_zen = float(w_e_epl_1[idx_full])
        w_e_refit = fits_pt["leptonic_continuum"]["EPL"]["energy_gt_1gev_erg"]
        unw_tot = (
            comp_seds["dust"] / dln_120
            + comp_seds["starlight"] / dln_15
            + comp_seds["cmb"]
            + comp_seds.get("far_tail", 0.0)
        )
        ab_forward[pt] = {
            "row_index": int(row_idx[idx_full]),
            "lat_deg": float(lat_deg[idx_full]),
            "lon_deg": float(lon_deg[idx_full]),
            "d_plane_kpc": float(d_plane_kpc[idx_m]),
            "los_depth_kpc": float(depth_kpc[idx_m]),
            "u_starlight_ev_cm3": float(sp["starlight"].energy_density_ev_cm3),
            "u_dust_ev_cm3": float(sp["dust"].energy_density_ev_cm3),
            "u_far_tail_ev_cm3": float(
                sp["far_tail"].energy_density_ev_cm3 if "far_tail" in sp else 0.0
            ),
            "u_cmb_ev_cm3": float(sp["cmb"].energy_density_ev_cm3),
            "ic_cmb_erg_cm2_s": comp_seds["cmb"].tolist(),
            "ic_dust_continuum_erg_cm2_s": comp_seds["dust"].tolist(),
            "ic_starlight_continuum_erg_cm2_s": comp_seds["starlight"].tolist(),
            "ic_far_tail_continuum_erg_cm2_s": (
                comp_seds["far_tail"].tolist()
                if "far_tail" in comp_seds
                else [0.0] * e_gamma_ab.size
            ),
            "ic_dust_unweighted_120bin_erg_cm2_s": (comp_seds["dust"] / dln_120).tolist(),
            "ic_starlight_unweighted_15bin_erg_cm2_s": (comp_seds["starlight"] / dln_15).tolist(),
            "unweighted_hypothesis_total_over_obs_range": [
                float(np.min(unw_tot / y_obs)),
                float(np.max(unw_tot / y_obs)),
            ],
            "electron_epl_energy_ratio_continuum_over_zenodo": (
                float(w_e_refit / w_e_zen) if w_e_refit is not None else None
            ),
            "had_epl_pure_erg_cm2_s": ab_arrays[f"pt_{pt}_had_epl_pure"].tolist(),
            "had_epl_enh_erg_cm2_s": ab_arrays[f"pt_{pt}_had_epl_enh"].tolist(),
            "had_bpl_enh_erg_cm2_s": ab_arrays[f"pt_{pt}_had_bpl_enh"].tolist(),
            "fits": fits_pt,
        }

    # Exact KN / Thomson cooling loss ratios at point a (E_cut = 2319.04 GeV) for monoenergetic
    # representative photon energies (1.6, 0.1, 0.03, 9.3e-4 eV) + Gamma_e = 4 eps E_e / (m_e c^2)^2
    ecut_a_erg = float(cat["electron_epl"][ia, 2]) * GEV_TO_ERG
    kn_probe_ev = np.array([1.6, 0.1, 0.03, 9.3e-4])
    kn_ratios = []
    kn_gammas = []
    for eps_ev in kn_probe_ev:
        eps_erg = eps_ev * EV_TO_ERG
        gamma_kn = 4.0 * eps_erg * ecut_a_erg / lr.M_E_ERG**2
        # Narrow top-hat photon density around eps_erg carrying unit energy density 1 erg cm^-3
        grid_eps = eps_erg * np.linspace(0.99, 1.01, 25)
        n_narrow = np.ones_like(grid_eps)
        u_narrow = float(np.trapezoid(grid_eps * n_narrow, grid_eps))
        n_narrow = n_narrow / u_narrow  # normalized to U = 1 erg cm^-3
        b_kn = float(lr.ic_loss_rate(np.array([ecut_a_erg]), grid_eps, n_narrow)[0])
        b_th = (4.0 / 3.0) * lr.SIGMA_T_CM2 * lr.C_CGS * (ecut_a_erg / lr.M_E_ERG) ** 2 * 1.0
        kn_ratios.append(b_kn / b_th)
        kn_gammas.append(float(gamma_kn))

    # -------------------------------------------------------------------------
    # Stage 4: Full-bubble 1-316.23 GeV hadronic luminosity & t_had ~ 104 Gyr
    # -------------------------------------------------------------------------
    e_p_lum = np.geomspace(2.0, 1.0e5, n_e_rad)
    # Sum dN/dE_tot across ALL 20,736 shared non-zero pixels
    np_sum_epl = np.zeros_like(e_p_lum)
    np_sum_bpl = np.zeros_like(e_p_lum)
    for start in range(0, n_pix, 2048):
        sl = slice(start, min(start + 2048, n_pix))
        np_sum_epl += np.sum(
            exponential_cutoff_power_law(
                e_p_lum[None, :],
                cat["proton_epl"][sl, 0:1],
                cat["proton_epl"][sl, 1:2],
                cat["proton_epl"][sl, 2:3],
                e0=E0_GEV,
            ),
            axis=0,
        )
        np_sum_bpl += np.sum(
            broken_power_law_spectrum(
                e_p_lum[None, :],
                cat["proton_bpl"][sl, 0:1],
                cat["proton_bpl"][sl, 1:2],
                cat["proton_bpl"][sl, 2:3],
                cat["proton_bpl"][sl, 3:4],
                e0=E0_GEV,
            ),
            axis=0,
        )
    eg_band = np.geomspace(1.0, 316.227766, 96)
    w_eg_band = log_grid_quadrature_weights(eg_band)
    # 4 pi D^2 * E_g^2 dPhi/dE_g = E_g^2 dL/dE_g -> L = int (E_g dL/dE_g) d ln E_g
    # Use distance = 1 / sqrt(4 pi) so response gives E_g^2 dN_g/(dE_g dt) in erg s^-1 directly!
    d_unit = 1.0 / math.sqrt(4.0 * math.pi)
    r_lum_pure = hadronic_response_matrix(eg_band, e_p_lum, d_unit, nuclear_enhanced=False)
    r_lum_enh = hadronic_response_matrix(eg_band, e_p_lum, d_unit, nuclear_enhanced=True)

    # Integral E_g dN_g/dE_g dt dE_g = sum_j (E_g^2 dN_g/dE_g dt)_j * (w_eg_band_j / eg_band_j)
    dln_eg = w_eg_band / eg_band
    l_epl_pure = float(np.dot(r_lum_pure @ np_sum_epl, dln_eg))
    l_bpl_pure = float(np.dot(r_lum_pure @ np_sum_bpl, dln_eg))
    l_epl_enh = float(np.dot(r_lum_enh @ np_sum_epl, dln_eg))
    l_bpl_enh = float(np.dot(r_lum_enh @ np_sum_bpl, dln_eg))
    # Hadronic cooling timescale arithmetic: t_had = W(>5.6 GeV) / (6 * L_gamma)
    t_had_prose_gyr = float(7.9e56 / (4.0e37 * 6.0) / GYR_TO_S)
    t_had_pure_gyr = float(
        energy_budgets["proton_epl_gt_5p6gev_erg"] / (l_epl_pure * 6.0) / GYR_TO_S
    )
    t_had_enh_gyr = float(energy_budgets["proton_epl_gt_5p6gev_erg"] / (l_epl_enh * 6.0) / GYR_TO_S)

    hadronic_luminosity = {
        "band_gev": [1.0, 316.227766],
        "epl_pure_h_erg_s": l_epl_pure,
        "bpl_pure_h_erg_s": l_bpl_pure,
        "epl_nuclear_enh_erg_s": l_epl_enh,
        "bpl_nuclear_enh_erg_s": l_bpl_enh,
        "t_had_prose_gyr": t_had_prose_gyr,
        "t_had_from_pure_h_gyr": t_had_pure_gyr,
        "t_had_from_enh_gyr": t_had_enh_gyr,
    }

    # -------------------------------------------------------------------------
    # Stage 5: Exact full-KN IC cooling-time map t_IC(E_cut) & CMB-only upper-limit audit
    # -------------------------------------------------------------------------
    # Exact linearity of ic_loss_rate in seed photon density: precompute unit-energy-density
    # loss rate b_unit_c(E_cut) for each of the 5 greybody components + CMB!
    ecut_map_gev = cat["electron_epl"][map_idx, 2]
    ecut_map_erg = ecut_map_gev * GEV_TO_ERG
    # Evaluate ic_loss_rate directly on a 300-point log grid spanning [min(E_cut), max(E_cut)]
    # and log-log interpolate (verified < 2e-4 across 10 decades, zero clipping/dropping).
    e_cool_tab_erg = np.geomspace(
        0.5 * float(np.min(ecut_map_erg)), 2.0 * float(np.max(ecut_map_erg)), 300
    )
    ln_ec_tab = np.log(e_cool_tab_erg)
    ln_ec_map = np.log(ecut_map_erg)

    # CMB Planck cooling rate (T = 2.73 K, exact blackbody)
    kt_cmb = lr.K_B_ERG_K * T_CMB_K
    eps_cmb_erg = np.geomspace(1.0e-3 * kt_cmb, 40.0 * kt_cmb, 240)
    n_cmb_cgs = lr.blackbody_photon_density(eps_cmb_erg, T_CMB_K)
    b_cmb_tab = lr.ic_loss_rate(e_cool_tab_erg, eps_cmb_erg, n_cmb_cgs)
    b_cmb_map = np.exp(np.interp(ln_ec_map, ln_ec_tab, np.log(b_cmb_tab)))

    # Unified ISRF cooling directly from u_lam_avg_map via exact linear projection of
    # lr.ic_loss_rate onto each photon-energy node (zero divergence between map & single-point!).
    eps_isrf_erg, n_isrf_hit = photon_number_density(
        lam_grid, u_lam_avg_map[hit], energy_unit="erg"
    )
    # Build (N_tab, N_lam) loss-rate basis matrix M[i, l] such that (n_ph @ M.T)[p, i] ==
    # lr.ic_loss_rate(e_cool_tab_erg, eps_isrf_erg, n_ph[p])[i] to machine precision!
    eye_ph = np.eye(eps_isrf_erg.size, dtype=np.float64)
    loss_basis = np.column_stack(
        [lr.ic_loss_rate(e_cool_tab_erg, eps_isrf_erg, eye_ph[j]) for j in range(eps_isrf_erg.size)]
    )
    # Vectorized log-log interpolation of the (N_tab, N_lam) basis at each hit pixel's E_cut!
    ln_ec_hit = ln_ec_map[hit]
    j_hi = np.clip(np.searchsorted(ln_ec_tab, ln_ec_hit, side="right"), 1, ln_ec_tab.size - 1)
    j_lo = j_hi - 1
    frac = (ln_ec_hit - ln_ec_tab[j_lo]) / (ln_ec_tab[j_hi] - ln_ec_tab[j_lo])
    b_lo = np.einsum("ij,ij->i", n_isrf_hit, loss_basis[j_lo])
    b_hi = np.einsum("ij,ij->i", n_isrf_hit, loss_basis[j_hi])
    b_isrf_map = np.full_like(b_cmb_map, np.nan)
    b_isrf_map[hit] = np.exp((1.0 - frac) * np.log(b_lo) + frac * np.log(b_hi))

    b_tot_map = b_cmb_map + b_isrf_map
    t_ic_cmb_myr = (ecut_map_erg / b_cmb_map) / MYR_TO_S
    t_ic_tot_myr = np.where(hit, (ecut_map_erg / b_tot_map) / MYR_TO_S, np.nan)

    # Exact direct (uninterpolated) cooling times at a and b using the exact same u_lam_avg_map
    ecut_ab_erg = np.array([cat["electron_epl"][ia, 2], cat["electron_epl"][ib, 2]]) * GEV_TO_ERG
    b_cmb_ab_exact = lr.ic_loss_rate(ecut_ab_erg, eps_cmb_erg, n_cmb_cgs)
    t_cmb_ab_exact_myr = (ecut_ab_erg / b_cmb_ab_exact) / MYR_TO_S

    t_tot_ab_exact_myr = []
    for k_ab, (idx_m, e_erg_val) in enumerate(((ia_m, ecut_ab_erg[0]), (ib_m, ecut_ab_erg[1]))):
        eps_s, n_s = photon_number_density(lam_grid, u_lam_avg_map[idx_m], energy_unit="erg")
        b_s = float(lr.ic_loss_rate(np.array([e_erg_val]), eps_s, n_s)[0])
        b_all = float(b_cmb_ab_exact[k_ab]) + b_s
        t_tot_ab_exact_myr.append(float((e_erg_val / b_all) / MYR_TO_S))

    map_vs_direct_a = abs(float(t_ic_tot_myr[ia_m]) / t_tot_ab_exact_myr[0] - 1.0)
    map_vs_direct_b = abs(float(t_ic_tot_myr[ib_m]) / t_tot_ab_exact_myr[1] - 1.0)

    cooling_audit = {
        "kn_probe_ev": kn_probe_ev.tolist(),
        "kn_gamma_at_point_a": kn_gammas,
        "kn_to_thomson_ratio_at_point_a": kn_ratios,
        "point_a_ecut_gev": float(cat["electron_epl"][ia, 2]),
        "point_b_ecut_gev": float(cat["electron_epl"][ib, 2]),
        "point_a_t_ic_cmb_only_myr": float(t_cmb_ab_exact_myr[0]),
        "point_b_t_ic_cmb_only_myr": float(t_cmb_ab_exact_myr[1]),
        "point_a_t_ic_total_myr": float(t_tot_ab_exact_myr[0]),
        "point_b_t_ic_total_myr": float(t_tot_ab_exact_myr[1]),
        "point_a_map_vs_direct_rel_diff": float(map_vs_direct_a),
        "point_b_map_vs_direct_rel_diff": float(map_vs_direct_b),
        "median_t_ic_total_myr_hit": float(np.nanmedian(t_ic_tot_myr[hit])),
        "median_t_ic_cmb_only_myr_hit": float(np.median(t_ic_cmb_myr[hit])),
        "max_ratio_t_total_over_t_cmb_hit": float(np.max(t_ic_tot_myr[hit] / t_ic_cmb_myr[hit])),
        "all_pixels_satisfy_t_tot_le_t_cmb": bool(
            np.all(t_ic_tot_myr[hit] <= t_ic_cmb_myr[hit] * (1.0 + 1e-12))
        ),
    }

    # Package compact NPZ arrays (all strictly < 2 MiB total!)
    arrays: dict[str, np.ndarray] = {
        "map_indices": map_idx.astype(np.int32),
        "map_lat_deg": lat_deg[map_idx].astype(np.float32),
        "map_lon_deg": lon_deg[map_idx].astype(np.float32),
        "map_hit": hit.astype(np.uint8),
        "map_depth_kpc": depth_kpc.astype(np.float32),
        "map_u_cre_ev_cm3": u_cre_ev_cm3.astype(np.float32),
        "map_u_crp_ev_cm3": u_crp_ev_cm3.astype(np.float32),
        "map_t_ic_cmb_myr": t_ic_cmb_myr.astype(np.float32),
        "map_t_ic_tot_myr": t_ic_tot_myr.astype(np.float32),
        "map_p_alpha": cat["proton_epl"][map_idx, 1].astype(np.float32),
        "map_e_alpha": cat["electron_epl"][map_idx, 1].astype(np.float32),
        "map_p_ecut_gev": cat["proton_epl"][map_idx, 2].astype(np.float32),
        "map_e_ecut_gev": cat["electron_epl"][map_idx, 2].astype(np.float32),
        "map_p_dalpha": dalpha_p[map_idx].astype(np.float32),
        "map_e_dalpha": dalpha_e[map_idx].astype(np.float32),
        "lat_bin_centers_deg": lat_centers,
        "lat_p_alpha_med": p_alpha_med,
        "lat_e_alpha_med": e_alpha_med,
        "lat_p_ecut_med": p_ecut_med,
        "lat_e_ecut_med": e_ecut_med,
        "surface_zn_kpc": zn,
        "surface_rn_kpc": rn,
        "surface_zs_kpc": zs,
        "surface_rs_kpc": rs,
        "isrf_lam_um": lam_grid,
        "isrf_u_lam_gc": u_lam_gc,
        "isrf_u_lam_halo": u_lam_halo,
        "isrf_lam_cmb_um": lam_cmb_plot,
        "isrf_u_lam_cmb": u_lam_cmb_plot,
        "e_gamma_ab_gev": e_gamma_ab,
        "e_gamma_dense_gev": e_gamma_dense,
        **ab_arrays,
    }
    md_dust = (lam_grid >= 20.0) & (lam_grid <= 300.0)
    md_band = (lam_grid >= 3.0) & (lam_grid <= 300.0)
    lu_gc = lam_grid * u_lam_gc
    lu_halo = lam_grid * u_lam_halo
    summary: dict[str, Any] = {
        "energy_budgets": energy_budgets,
        "morphology": morphology,
        "geometry": geometry_summary,
        "isrf_audit": {
            "model_kind": (
                "5-component greybody cylindrical proxy calibrated to Popescu+2017 Fig. 2"
            ),
            "dln_15_starlight": dln_15,
            "dln_120_dust": dln_120,
            "unweighted_starlight_multiplier": 1.0 / dln_15,
            "unweighted_dust_multiplier": 1.0 / dln_120,
            "gc_starlight_peak_lam_u_lam": float(np.max(lu_gc[lam_grid < 3.0])),
            "gc_dust_peak_lam_u_lam": float(np.max(lu_gc[md_dust])),
            "gc_dust_peak_um": float(lam_grid[md_dust][int(np.argmax(lu_gc[md_dust]))]),
            "halo_starlight_peak_lam_u_lam": float(np.max(lu_halo[lam_grid < 3.0])),
            "halo_dust_peak_lam_u_lam": float(np.max(lu_halo[md_dust])),
            "halo_dust_peak_um": float(lam_grid[md_dust][int(np.argmax(lu_halo[md_dust]))]),
            "halo_dust_u_3_300_ev_cm3": float(
                np.trapezoid(lu_halo[md_band], np.log(lam_grid[md_band]))
            ),
            "finite_band_truncation_err_gc": float(isrf_band_trunc_err_gc),
            "finite_band_truncation_err_halo": float(isrf_band_trunc_err_halo),
        },
        "points_ab": ab_forward,
        "hadronic_luminosity": hadronic_luminosity,
        "cooling_audit": cooling_audit,
    }
    return arrays, summary


def main() -> None:
    """Parse CLI, execute selected scale, and write summary.json and results.npz."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scale", choices=sorted(SCALES), default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)

    t0 = time.perf_counter()
    arrays, summary = run_reproduction(SCALES[args.scale])
    summary["scale"] = args.scale
    summary["grid"] = SCALES[args.scale]
    summary["compute_runtime_s"] = round(time.perf_counter() - t0, 2)

    np.savez_compressed(out / "results.npz", **arrays)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    eb = summary["energy_budgets"]
    hl = summary["hadronic_luminosity"]
    ca = summary["cooling_audit"]
    print(f"[{args.scale}] compute {summary['compute_runtime_s']:.2f} s")
    print(
        f"  W(>1 GeV): p-EPL={eb['proton_epl_gt_1gev_erg']:.3e}, "
        f"p-BPL={eb['proton_bpl_gt_1gev_erg']:.3e}, "
        f"e-EPL={eb['electron_epl_gt_1gev_erg']:.3e}, "
        f"e-BPL={eb['electron_bpl_gt_1gev_erg']:.3e} erg"
    )
    print(
        f"  L_gamma (1-316 GeV): pure-H={hl['epl_pure_h_erg_s']:.3e}, "
        f"enh={hl['epl_nuclear_enh_erg_s']:.3e} erg/s; t_had={hl['t_had_prose_gyr']:.1f} Gyr"
    )
    print(
        f"  Point a cooling: t_IC,CMB={ca['point_a_t_ic_cmb_only_myr']:.4f} Myr, "
        f"t_IC,tot={ca['point_a_t_ic_total_myr']:.4f} Myr "
        f"(all t_tot<=t_CMB: {ca['all_pixels_satisfy_t_tot_le_t_cmb']})"
    )
    print(f"Outputs written to {out}")


if __name__ == "__main__":
    main()
