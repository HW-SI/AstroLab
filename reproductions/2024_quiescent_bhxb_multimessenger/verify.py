"""Independent verification suite (V01–V10) for Kantzas & Calore (2024).

Reads `outputs/results.npz` (and `outputs/summary.json`) and verifies:
- Universal upfront schema, non-emptiness, finiteness, and monotonic-axis gate,
- Independent closed-form analytics and `scipy.integrate` quadratures for all
  four Appendix B spatial profiles,
- Direct coordinate recomputation and exact radial/angular KS bounds,
- Full-band BHJet & MLJet comparisons against `reference/fig2_*.csv`,
- Multi-band ROI positivity, exact HAWC pivot, and all-vertex vector PDF closure,
- Exact orientation-prior Doppler moments and isotropic neutrino additive closure,
- Radio monotonicity, published SPI/CTAO sensitivity agreement, and non-trivial
  paired detectability counts,
- Independent proton injection power quadrature, independent `J_thin / J_obs`
  reconstruction, and true thin-disc transport linearity at `f_esc = 1e-4`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy import integrate, special, stats

SCRIPT_DIR = Path(__file__).resolve().parent
REF_DIR = SCRIPT_DIR / "reference"

H_PLANCK_ERG_S = 6.62607015e-27
EV_TO_ERG = 1.602176634e-12
GEV_TO_ERG = 1.602176634e-3
TEV_TO_ERG = 1.602176634


def _load_curves_csv(
    path: Path, key_cols: tuple[str, ...]
) -> dict[tuple[str, ...], tuple[np.ndarray, np.ndarray]]:
    buckets: dict[tuple[str, ...], list[tuple[float, float]]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row[c] for c in key_cols)
            buckets.setdefault(key, []).append(
                (float(row["nu_hz"]), float(row["nu_fnu_erg_cm2_s"]))
            )
    out: dict[tuple[str, ...], tuple[np.ndarray, np.ndarray]] = {}
    for key, pts in buckets.items():
        arr = np.array(pts, dtype=float)
        order = np.argsort(arr[:, 0])
        out[key] = (arr[order, 0], arr[order, 1])
    return out


def _universal_integrity_gate(data: np.lib.npyio.NpzFile) -> tuple[bool, str]:
    required_nonempty = [
        "nu_hz",
        "e_nu_tev",
        "disc_xyz_kpc",
        "bulge_xyz_kpc",
        "a0620_bhjet_jet_total",
        "a0620_mljet_jet_total",
        "a0620_bhjet_pp_gamma",
        "a0620_mljet_pp_gamma",
        "nu_total_upper",
        "nu_total_upper_iso",
        "nu_disc_upper_iso",
        "nu_bulge_iso",
        "cr_p_gev_c",
        "cr_q_p_bhjet",
        "cr_j_thin_bhjet",
        "cr_j_thin_bhjet_fesc1e4",
    ]
    missing = [k for k in required_nonempty if k not in data.files]
    if missing:
        return False, f"Missing required keys: {', '.join(missing[:6])}"

    bad: list[str] = []
    for key in data.files:
        arr = np.asarray(data[key])
        if np.issubdtype(arr.dtype, np.number):
            if not np.all(np.isfinite(arr)):
                n_bad = int(np.count_nonzero(~np.isfinite(arr)))
                bad.append(f"{key}({n_bad})")
    if bad:
        return False, f"Non-finite entries found: {', '.join(bad[:8])}"

    for key in required_nonempty:
        if np.asarray(data[key]).size == 0:
            return False, f"Required array {key} is empty."

    for axis_key in ("nu_hz", "e_nu_tev", "cr_p_gev_c", "radio_thresh_cgs"):
        ax = np.asarray(data[axis_key], dtype=float)
        if ax.ndim != 1 or np.any(ax <= 0.0) or np.any(np.diff(ax) <= 0.0):
            return False, f"Axis {axis_key} is not strictly positive and increasing."

    return True, f"All {len(data.files)} arrays strictly finite with valid schema and axes."


def run_verification(out_dir: Path) -> dict[str, object]:
    """Run V01–V10 checks on `out_dir/results.npz` and emit `verification.json`."""
    t0 = time.perf_counter()
    npz_path = out_dir / "results.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing results file: {npz_path}")

    data = np.load(npz_path)
    gate_ok, gate_msg = _universal_integrity_gate(data)

    checks: list[dict[str, object]] = []

    def _record(cid: str, name: str, ok: bool, detail: str) -> None:
        checks.append({"id": cid, "name": name, "ok": bool(ok and gate_ok), "detail": detail})

    # ---- V01: Lorimer disc normalization & Eq. (B.4) factor-of-2 ----
    r0, h, b_idx, c_dec = 8.3, 0.18, 1.9, 5.0
    v_quad_r12_z4, _ = integrate.dblquad(
        lambda z, r: 2.0
        * math.pi
        * r
        * ((r / r0) ** b_idx)
        * math.exp(-c_dec * (r - r0) / r0 - abs(z) / h),
        0.0,
        12.0,
        lambda _r: -4.0,
        lambda _r: 4.0,
        epsabs=1e-9,
        epsrel=1e-9,
    )
    v_inf_analytic = (
        4.0
        * math.pi
        * (r0**2)
        * h
        * math.exp(c_dec)
        * special.gamma(b_idx + 2.0)
        / (c_dec ** (b_idx + 2.0))
    )
    rel_v_inf = abs(float(data["norm_v_lor_exact_inf"]) - v_inf_analytic) / v_inf_analytic
    rel_v_trunc = abs(float(data["norm_v_lor_r12_z4"]) - v_quad_r12_z4) / v_quad_r12_z4
    ratio_b4 = float(data["norm_n0_lor_printed_b4"]) / float(data["norm_n0_lor_exact_inf"])
    v01_ok = rel_v_inf < 1e-10 and rel_v_trunc < 1e-8 and abs(ratio_b4 - 2.0) < 1e-10
    _record(
        "V01",
        "Lorimer disc normalization & Eq. (B.4) factor-of-2 audit",
        v01_ok,
        f"rel_inf={rel_v_inf:.2e}, rel_r12_z4={rel_v_trunc:.2e}, printed/exact={ratio_b4:.6f}",
    )

    # ---- V02: GC Gaussian 98040 / Eq. (B.5) & Spherical bulge Eq. (B.7) ----
    mu_c, sig_c = 0.002, 0.020
    gc_r_int, _ = integrate.quad(
        lambda r: 2.0
        * math.pi
        * r
        * math.exp(-0.5 * ((r - mu_c) / sig_c) ** 2)
        / (math.sqrt(2.0 * math.pi) * sig_c),
        0.0,
        np.inf,
        epsabs=1e-13,
        epsrel=1e-12,
    )
    n0_gc_indep = 1000.0 / (gc_r_int * h)
    rel_gc_quoted = abs(float(data["norm_n0_gc_norm_onesided"]) - 98040.0) / 98040.0
    rel_gc_indep = abs(float(data["norm_n0_gc_norm_onesided"]) - n0_gc_indep) / n0_gc_indep
    # Also independently verify printed Eq. (B.5) value (~50781.37)
    v_gc_b5_indep = (
        math.sqrt(2.0 * math.pi)
        * h
        * (
            2.0 * sig_c * math.exp(-(mu_c**2) / (4.0 * sig_c**2))
            + math.sqrt(math.pi) * mu_c * (math.erf(mu_c / (2.0 * sig_c)) + 1.0)
        )
    )
    rel_gc_printed = abs(float(data["norm_n0_gc_printed"]) - 1000.0 / v_gc_b5_indep) / (
        1000.0 / v_gc_b5_indep
    )

    rb = 0.5
    v_sph_indep, _ = integrate.quad(
        lambda r: 4.0 * math.pi * r * r * math.exp(-0.5 * (r / rb) ** 2),
        0.0,
        np.inf,
        epsabs=1e-13,
        epsrel=1e-12,
    )
    rel_sph = abs(float(data["norm_v_sph_exact"]) - v_sph_indep) / v_sph_indep
    ratio_sph_b7 = float(data["norm_v_sph_printed"]) / float(data["norm_v_sph_exact"])
    expected_sph_ratio = 8.0 / math.sqrt(math.pi)
    v02_ok = (
        rel_gc_quoted < 1e-5
        and rel_gc_indep < 1e-9
        and rel_gc_printed < 1e-10
        and rel_sph < 1e-10
        and abs(ratio_sph_b7 - expected_sph_ratio) < 1e-9
    )
    _record(
        "V02",
        "GC Gaussian 98040/B.5 audit & Spherical bulge Eq. (B.7)",
        v02_ok,
        f"rel_98040={rel_gc_quoted:.2e}, rel_B5={rel_gc_printed:.2e}, "
        f"rel_sph={rel_sph:.2e}, B7_ratio={ratio_sph_b7:.6f}",
    )

    # ---- V03: Boxy bulge closed-form Beta/Bessel volume & quadrature convergence ----
    x0, y0, z0 = 0.69, 0.29, 0.27
    ang_int, _ = integrate.quad(
        lambda a: math.cos(a) / ((math.cos(a) ** 4 + math.sin(a) ** 4) ** 0.75),
        0.0,
        0.5 * math.pi,
        epsabs=1e-13,
        epsrel=1e-12,
    )
    rad_int, _ = integrate.quad(lambda s: s * s * float(special.k0(s)), 0.0, np.inf)
    v_bb_indep = x0 * y0 * z0 * 4.0 * math.pi * rad_int * ang_int
    rel_bb_exact = abs(float(data["norm_v_bb_exact"]) - v_bb_indep) / v_bb_indep
    rel_bb_conv = abs(
        float(data["norm_v_bb_r12_z2"]) - float(data["norm_v_bb_r12_z2_coarse"])
    ) / float(data["norm_v_bb_r12_z2"])
    # Verify finite-volume truncation strictly reduces volume relative to infinite domain
    bb_offset = float(data["norm_n0_bb_quoted"]) / float(data["norm_n0_bb_exact"]) - 1.0
    v03_ok = (
        rel_bb_exact < 1e-8
        and rel_bb_conv < 1e-6
        and 0.99 * v_bb_indep < float(data["norm_v_bb_r12_z2"]) < v_bb_indep
        and 0.03 < bb_offset < 0.045
    )
    _record(
        "V03",
        "Boxy bulge K_0(r_s) exact volume, convergence & 7420 offset",
        v03_ok,
        f"rel_exact={rel_bb_exact:.2e}, rel_conv={rel_bb_conv:.2e}, "
        f"quoted_offset={100*bb_offset:.2f}%",
    )

    # ---- V04: Population sampling marginals, angular tests & direct coordinate recomputation ----
    disc_xyz = np.asarray(data["disc_xyz_kpc"], dtype=float)
    disc_r = np.asarray(data["disc_r_kpc"], dtype=float)
    disc_z = np.asarray(data["disc_z_kpc"], dtype=float)
    disc_lon = np.asarray(data["disc_lon_deg"], dtype=float)
    disc_lat = np.asarray(data["disc_lat_deg"], dtype=float)
    disc_dist = np.asarray(data["disc_dist_kpc"], dtype=float)
    bulge_xyz = np.asarray(data["bulge_xyz_kpc"], dtype=float)
    bulge_lon = np.asarray(data["bulge_lon_deg"], dtype=float)
    bulge_lat = np.asarray(data["bulge_lat_deg"], dtype=float)
    bulge_dist = np.asarray(data["bulge_dist_kpc"], dtype=float)

    # Recompute (l, b, d) directly from stored Cartesian xyz to catch coordinate tampering
    def _recompute_lbd(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dx = xyz[:, 0] + r0
        dy = xyz[:, 1]
        dz = xyz[:, 2]
        d = np.sqrt(dx * dx + dy * dy + dz * dz)
        lon = np.degrees(np.arctan2(dy, dx))
        lon = np.where(lon >= 180.0, lon - 360.0, lon)
        lat = np.degrees(np.arcsin(np.clip(dz / d, -1.0, 1.0)))
        return lon, lat, d

    dl_chk, db_chk, dd_chk = _recompute_lbd(disc_xyz)
    bl_chk, bb_chk, bd_chk = _recompute_lbd(bulge_xyz)
    coord_err = max(
        float(np.max(np.abs(disc_lon - dl_chk))),
        float(np.max(np.abs(disc_lat - db_chk))),
        float(np.max(np.abs(disc_dist - dd_chk))),
        float(np.max(np.abs(bulge_lon - bl_chk))),
        float(np.max(np.abs(bulge_lat - bb_chk))),
        float(np.max(np.abs(bulge_dist - bd_chk))),
    )

    # Sample-size-aware KS critical threshold (alpha ~ 1e-4 -> 2.23 / sqrt(N))
    ks_crit_d = 2.23 / math.sqrt(disc_r.size)
    a_gam = b_idx + 2.0
    cdf_rmax = float(special.gammainc(a_gam, c_dec * 20.0 / r0))
    ks_r = stats.kstest(disc_r, lambda r: special.gammainc(a_gam, c_dec * r / r0) / cdf_rmax)
    z_cdf_max = 1.0 - math.exp(-2.0 / h)
    ks_z = stats.kstest(np.abs(disc_z), lambda z: (1.0 - np.exp(-z / h)) / z_cdf_max)

    # Boxy angular marginals & finite-domain expected r_s
    planar_sq = (bulge_xyz[:, 0] / x0) ** 2 + (bulge_xyz[:, 1] / y0) ** 2
    bulge_rs = np.power(planar_sq**2 + (bulge_xyz[:, 2] / z0) ** 4, 0.25)
    bulge_zeta4 = np.clip((bulge_xyz[:, 2] / (z0 * bulge_rs)) ** 4, 0.0, 1.0)
    bulge_phi = np.mod(np.arctan2(bulge_xyz[:, 1] / y0, bulge_xyz[:, 0] / x0), 2.0 * math.pi)
    ks_crit_b = 2.5 / math.sqrt(bulge_rs.size)
    ks_phi = stats.kstest(bulge_phi, stats.uniform(0.0, 2.0 * math.pi).cdf)
    ks_zeta4 = stats.kstest(bulge_zeta4, stats.beta(0.25, 0.5).cdf)
    mean_rs = float(np.mean(bulge_rs))
    se_rs = float(np.std(bulge_rs) / math.sqrt(bulge_rs.size))

    geom_ok = (
        coord_err < 1e-10
        and np.all((disc_r >= 0.0) & (disc_r <= 20.0 + 1e-9))
        and np.all(np.abs(disc_z) <= 2.0 + 1e-9)
        and abs(float(np.median(bulge_dist)) - 8.3) < 0.25
    )
    v04_ok = (
        geom_ok
        and ks_r.statistic < ks_crit_d
        and ks_z.statistic < ks_crit_d
        and ks_phi.statistic < ks_crit_b
        and ks_zeta4.statistic < max(ks_crit_b, 0.03)
        and abs(mean_rs - 8.0 / math.pi) < max(0.05, 5.0 * se_rs)
    )
    _record(
        "V04",
        "3D sampling marginals, angular uniformity & coordinate identity",
        v04_ok,
        f"coord_err={coord_err:.2e}, KS_R={ks_r.statistic:.4f} (<{ks_crit_d:.4f}), "
        f"KS_z={ks_z.statistic:.4f}, KS_phi={ks_phi.statistic:.4f}, E[rs]={mean_rs:.3f}",
    )

    # ---- V05: Surrogate A0620-00 BHJet & MLJet SED vs Fig. 2 + sensitivity ledger ----
    nu_hz = np.asarray(data["nu_hz"], dtype=float)
    bh_tot = np.asarray(data["a0620_bhjet_jet_total"], dtype=float)
    ml_tot = np.asarray(data["a0620_mljet_jet_total"], dtype=float)
    bh_pp = np.asarray(data["a0620_bhjet_pp_gamma"], dtype=float)
    ml_pp = np.asarray(data["a0620_mljet_pp_gamma"], dtype=float)
    bh_nu = np.asarray(data["a0620_bhjet_pp_nu"], dtype=float)

    f_10kev = 10.0e3 * EV_TO_ERG / H_PLANCK_ERG_S
    f_10gev = 10.0 * GEV_TO_ERG / H_PLANCK_ERG_S
    f_1tev = TEV_TO_ERG / H_PLANCK_ERG_S

    # Approximate neutrino scaling self-consistency at 1 TeV
    nu_1tev_val = float(np.interp(f_1tev, nu_hz, bh_nu))
    gam_2tev_val = float(np.interp(2.0 * f_1tev, nu_hz, bh_pp))
    rel_nu_branch = abs(nu_1tev_val - 1.5 * gam_2tev_val) / max(1.5 * gam_2tev_val, 1e-40)

    # Compare BOTH BHJet and MLJet against lossless vector-extracted Fig. 2 curves
    fig2_bh = _load_curves_csv(REF_DIR / "fig2_a0620_bhjet_sed.csv", ("component",))
    fig2_ml = _load_curves_csv(REF_DIR / "fig2_a0620_mljet_sed.csv", ("component",))
    bh_10kev_rat = float(np.interp(f_10kev, nu_hz, bh_tot)) / float(
        np.interp(f_10kev, *fig2_bh[("syn_jet",)])
    )
    bh_10gev_rat = float(np.interp(f_10gev, nu_hz, bh_pp)) / float(
        np.interp(f_10gev, *fig2_bh[("pp_pi0",)])
    )
    ml_10kev_rat = float(np.interp(f_10kev, nu_hz, ml_tot)) / float(
        np.interp(f_10kev, *fig2_ml[("syn_jet",)])
    )
    ml_10gev_val = float(np.interp(f_10gev, nu_hz, ml_pp))
    ml_10gev_rat = ml_10gev_val / float(np.interp(f_10gev, *fig2_ml[("pp_pi0",)]))

    # Verify 0.5x / 2x surrogate sensitivity scaling at 10 keV
    s_half = float(np.interp(f_10kev, nu_hz, data["surrogate_sens_bhjet_half"]))
    s_base = float(np.interp(f_10kev, nu_hz, bh_tot))
    s_dbl = float(np.interp(f_10kev, nu_hz, data["surrogate_sens_bhjet_double"]))
    sens_ok = s_half < s_base < s_dbl and abs(s_dbl / s_half - 4.0) < 0.05

    # Both BHJet and MLJet must be strictly positive and within bounded order of Fig. 2
    v05_ok = (
        np.all(bh_tot > 0.0)
        and np.all(ml_tot > 0.0)
        and ml_10gev_val > 1e-24
        and rel_nu_branch < 0.03
        and 0.25 < bh_10kev_rat < 3.0
        and 0.2 < bh_10gev_rat < 3.0
        and 0.2 < ml_10kev_rat < 3.0
        and 0.1 < ml_10gev_rat < 5.0
        and sens_ok
    )
    _record(
        "V05",
        "BHJet & MLJet SED surrogates vs Fig. 2 & parameter sensitivity",
        v05_ok,
        f"BH(10keV/10GeV)=({bh_10kev_rat:.2f},{bh_10gev_rat:.2f}), "
        f"ML(10keV/10GeV)=({ml_10kev_rat:.2f},{ml_10gev_rat:.2f}), "
        f"2x/0.5x={s_dbl/s_half:.2f}, nu_err={rel_nu_branch:.3f}",
    )

    # ---- V06: A0620-00 Table 1 / Table 2 energetics closure ----
    g_cgs = 6.67430e-8
    c_cgs = 2.99792458e10
    m_sun = 1.98841e33
    m_p = 1.67262192369e-24
    sigma_t = 6.6524587321e-25
    rg_indep = g_cgs * (6.61 * m_sun) / (c_cgs**2)
    ledd_indep = 4.0 * math.pi * g_cgs * (6.61 * m_sun) * m_p * c_cgs / sigma_t
    pjet_bh_indep = 2.86e-5 * ledd_indep
    pjet_ml_indep = 7.0e-6 * ledd_indep
    rel_rg = abs(float(data["a0620_bhjet_rg_cm"]) - rg_indep) / rg_indep
    rel_ledd = abs(float(data["a0620_bhjet_ledd_erg_s"]) - ledd_indep) / ledd_indep
    rat_bh = float(data["a0620_bhjet_p_tot_over_pjet"])
    rat_ml = float(data["a0620_mljet_p_tot_over_pjet"])
    exp_rat_bh = (3.10e35 + 1.70e34) / pjet_bh_indep
    exp_rat_ml = (4.0e33 + 1.10e34) / pjet_ml_indep
    v06_ok = (
        rel_rg < 1e-5
        and rel_ledd < 1e-5
        and abs(rat_bh - exp_rat_bh) / exp_rat_bh < 1e-5
        and abs(rat_ml - exp_rat_ml) / exp_rat_ml < 1e-5
        and rat_bh > 10.0
        and rat_ml > 2.0
    )
    _record(
        "V06",
        "A0620-00 Table 1 vs Table 2 jet energetics closure audit",
        v06_ok,
        f"rel_rg={rel_rg:.2e}, rel_Ledd={rel_ledd:.2e}, "
        f"(Pp+Pe)/Pjet: BHJet={rat_bh:.2f}, MLJet={rat_ml:.2f}",
    )

    # ---- V07: Multi-band ROI positivity, HAWC exact pivot & full-vertex vector PDF closure ----
    nu_7tev = 7.0 * TEV_TO_ERG / H_PLANCK_ERG_S
    hawc_nu = np.asarray(data["nu_hawc_hz"], dtype=float)
    hawc_in = np.asarray(data["hawc_diff_inner"], dtype=float)
    hawc_out = np.asarray(data["hawc_diff_outer"], dtype=float)
    om_in = math.radians(30.0) * 2.0 * math.sin(math.radians(2.0))
    om_out = math.radians(30.0) * 2.0 * math.sin(math.radians(4.0))
    exp_hawc_in_7 = (7.0**2) * 8.89e-12 * TEV_TO_ERG * om_in
    exp_hawc_out_7 = (7.0**2) * 5.45e-12 * TEV_TO_ERG * om_out
    got_hawc_in_7 = float(
        np.power(10.0, np.interp(math.log10(nu_7tev), np.log10(hawc_nu), np.log10(hawc_in)))
    )
    got_hawc_out_7 = float(
        np.power(10.0, np.interp(math.log10(nu_7tev), np.log10(hawc_nu), np.log10(hawc_out)))
    )
    rel_hawc_in = abs(got_hawc_in_7 - exp_hawc_in_7) / exp_hawc_in_7
    rel_hawc_out = abs(got_hawc_out_7 - exp_hawc_out_7) / exp_hawc_out_7

    # Check ALL overlapping vertices of published vector PDF sum rules (not just midpoint)
    max_ref_closure = 0.0
    for fn, key_prefix in [
        ("fig5_nustar_curves.csv", ("BHJet",)),
        ("fig6_integral_curves.csv", ("BHJet",)),
        ("fig7_fermi_centre_curves.csv", ("BHJet",)),
    ]:
        curves = _load_curves_csv(REF_DIR / fn, ("model", "component"))
        tu_x, tu_y = curves[key_prefix + ("total_upper",)]
        lu_x, lu_y = curves[key_prefix + ("lorimer_upper",)]
        bb_x, bb_y = curves[key_prefix + ("boxy_bulge",)]
        x_lo = max(float(tu_x[0]), float(lu_x[0]), float(bb_x[0]))
        x_hi = min(float(tu_x[-1]), float(lu_x[-1]), float(bb_x[-1]))
        x_chk = tu_x[(tu_x >= x_lo) & (tu_x <= x_hi)]
        tu_v = np.interp(x_chk, tu_x, tu_y)
        sum_v = np.interp(x_chk, lu_x, lu_y) + np.interp(x_chk, bb_x, bb_y)
        max_ref_closure = max(max_ref_closure, float(np.max(np.abs(tu_v - sum_v) / sum_v)))

    # Strict positivity, ordering & exact additive closure across ALL 13 ROIs and ALL branches
    roi_eval_freqs = {
        "nustar": f_10kev,
        "integral": 100.0e3 * EV_TO_ERG / H_PLANCK_ERG_S,
        "fermi_centre": f_10gev,
        "fermi_intermediate": f_10gev,
        "fermi_ridge": f_10gev,
        "fermi_off_plane": f_10gev,
        "hess": f_1tev,
        "hawc_inner": 3.0 * f_1tev,
        "hawc_outer": 3.0 * f_1tev,
        "lhaaso_inner": 10.0 * f_1tev,
        "lhaaso_outer": 10.0 * f_1tev,
        "ctao": f_1tev,
        "full_sky": f_10kev,
    }
    max_cold_closure = 0.0
    all_rois_positive = True
    for roi, f_ch in roi_eval_freqs.items():
        tu = np.asarray(data[f"roi_bhjet_total_u_uni_{roi}"], dtype=float)
        du = np.asarray(data[f"roi_bhjet_disc_u_uni_{roi}"], dtype=float)
        tl = np.asarray(data[f"roi_bhjet_total_l_uni_{roi}"], dtype=float)
        dl = np.asarray(data[f"roi_bhjet_disc_l_uni_{roi}"], dtype=float)
        bb = np.asarray(data[f"roi_bhjet_bulge_uni_{roi}"], dtype=float)
        ti = np.asarray(data[f"roi_bhjet_total_u_iso_{roi}"], dtype=float)

        tu_ml = np.asarray(data[f"roi_mljet_total_u_uni_{roi}"], dtype=float)
        du_ml = np.asarray(data[f"roi_mljet_disc_u_uni_{roi}"], dtype=float)
        tl_ml = np.asarray(data[f"roi_mljet_total_l_uni_{roi}"], dtype=float)
        dl_ml = np.asarray(data[f"roi_mljet_disc_l_uni_{roi}"], dtype=float)
        bb_ml = np.asarray(data[f"roi_mljet_bulge_uni_{roi}"], dtype=float)

        if (
            float(np.interp(f_ch, nu_hz, tu)) <= 1e-22
            or float(np.interp(f_ch, nu_hz, tl)) <= 1e-23
            or float(np.interp(f_ch, nu_hz, ti)) <= 1e-23
            or float(np.interp(f_ch, nu_hz, tu_ml)) <= 1e-25
            or float(np.interp(f_ch, nu_hz, tl_ml)) <= 1e-26
            or bool(np.any(tu < -1e-35))
            or bool(np.any(tl < -1e-35))
            or bool(np.any(ti < -1e-35))
            or bool(np.any(tu_ml < -1e-35))
            or bool(np.any(tl_ml < -1e-35))
            or bool(np.any(tu < tl - 1e-35))
            or bool(np.any(tu_ml < tl_ml - 1e-35))
        ):
            all_rois_positive = False

        for tot_a, disc_a, bulge_a in (
            (tu, du, bb),
            (tl, dl, bb),
            (tu_ml, du_ml, bb_ml),
            (tl_ml, dl_ml, bb_ml),
        ):
            denom = np.maximum(tot_a, 1e-40)
            max_cold_closure = max(
                max_cold_closure, float(np.max(np.abs(tot_a - (disc_a + bulge_a)) / denom))
            )

    v07_ok = (
        all_rois_positive
        and rel_hawc_in < 1e-6
        and rel_hawc_out < 1e-6
        and max_ref_closure < 2e-3
        and max_cold_closure < 1e-12
    )
    _record(
        "V07",
        "HAWC pivot, ROI positivity & full-vertex vector PDF sum closure",
        v07_ok,
        f"rois_pos={all_rois_positive}, hawc_err=({rel_hawc_in:.2e},{rel_hawc_out:.2e}), "
        f"ref_sum_err={max_ref_closure:.2e}, cold_sum_err={max_cold_closure:.2e}",
    )

    # ---- V08: Orientation-prior beaming bias & isotropic neutrino additive closure ----
    th1_rad = math.radians(1.0)
    th17_rad = math.radians(17.0)
    p17_rat_exact = ((17.0 - 1.0) / 89.0) / (1.0 - math.cos(th17_rad))
    p17_rat_got = float(data["orient_p_lt17_uni"]) / float(data["orient_p_lt17_iso"])
    rel_p17 = abs(p17_rat_got - p17_rat_exact) / p17_rat_exact

    gam3 = 3.0
    beta3 = math.sqrt(1.0 - 1.0 / (gam3**2))
    d3_uni_ind, _ = integrate.quad(
        lambda t: (1.0 / (gam3 * (1.0 - beta3 * math.cos(t)))) ** 3 / (0.5 * math.pi - th1_rad),
        th1_rad,
        0.5 * math.pi,
    )
    d3_iso_ind, _ = integrate.quad(
        lambda t: (1.0 / (gam3 * (1.0 - beta3 * math.cos(t)))) ** 3 * math.sin(t),
        0.0,
        0.5 * math.pi,
    )
    d4_uni_ind, _ = integrate.quad(
        lambda t: (1.0 / (gam3 * (1.0 - beta3 * math.cos(t)))) ** 4 / (0.5 * math.pi - th1_rad),
        th1_rad,
        0.5 * math.pi,
    )
    d4_iso_ind, _ = integrate.quad(
        lambda t: (1.0 / (gam3 * (1.0 - beta3 * math.cos(t)))) ** 4 * math.sin(t),
        0.0,
        0.5 * math.pi,
    )
    g_grid = np.asarray(data["orient_gamma_grid"], dtype=float)
    idx_g3 = int(np.argmin(np.abs(g_grid - 3.0)))
    r3_got = float(data["orient_d3_uni"][idx_g3] / data["orient_d3_iso"][idx_g3])
    r4_got = float(data["orient_d4_uni"][idx_g3] / data["orient_d4_iso"][idx_g3])
    r3_ind = d3_uni_ind / d3_iso_ind
    r4_ind = d4_uni_ind / d4_iso_ind

    # Verify photon INTEGRAL bias and isotropic neutrino additive closure (catches H2/zeroing)
    e_nu = np.asarray(data["e_nu_tev"], dtype=float)
    nu_u = np.asarray(data["nu_total_upper"], dtype=float)
    nu_i = np.asarray(data["nu_total_upper_iso"], dtype=float)
    nu_di = np.asarray(data["nu_disc_upper_iso"], dtype=float)
    nu_bi = np.asarray(data["nu_bulge_iso"], dtype=float)
    nu_bu = np.asarray(data["nu_bulge"], dtype=float)
    nu_iso_closure = float(np.max(np.abs(nu_i - (nu_di + nu_bi)) / np.maximum(nu_i, 1e-40)))
    nu_u_1t = float(np.interp(1.0, e_nu, nu_u))
    nu_i_1t = float(np.interp(1.0, e_nu, nu_i))
    nu_bi_1t = float(np.interp(1.0, e_nu, nu_bi))
    nu_bu_1t = float(np.interp(1.0, e_nu, nu_bu))

    # Verify IceCube (2023) Table 1 all-flavour (3x per-flavour) 100 TeV templates independently
    exp_ic_pi0_100 = 3.0 * 21.8e-12 * TEV_TO_ERG
    ic_pi0 = np.asarray(data["icecube_pi0"], dtype=float)
    ic_kra5 = np.asarray(data["icecube_kra5"], dtype=float)
    ic_kra50 = np.asarray(data["icecube_kra50"], dtype=float)
    ic_pi0_100 = float(
        np.power(10.0, np.interp(math.log10(100.0), np.log10(e_nu), np.log10(ic_pi0)))
    )
    ic_kra5_100 = float(
        np.power(10.0, np.interp(math.log10(100.0), np.log10(e_nu), np.log10(ic_kra5)))
    )
    ic_kra50_100 = float(
        np.power(10.0, np.interp(math.log10(100.0), np.log10(e_nu), np.log10(ic_kra50)))
    )
    rel_ic_pi0 = abs(ic_pi0_100 - exp_ic_pi0_100) / exp_ic_pi0_100
    ic_templates_ok = (
        rel_ic_pi0 < 1e-5
        and bool(np.all(ic_pi0 > 0.0))
        and bool(np.all(ic_kra5 > 0.0))
        and bool(np.all(ic_kra50 > 0.0))
        and (0.4 * exp_ic_pi0_100 <= ic_kra5_100 <= 1.2 * exp_ic_pi0_100)
        and (0.4 * exp_ic_pi0_100 <= ic_kra50_100 <= 1.2 * exp_ic_pi0_100)
        and bool(np.all(np.diff(ic_pi0) < 0.0))
        and bool(np.all(np.diff(ic_kra5) < 0.0))
        and bool(np.all(np.diff(ic_kra50) < 0.0))
    )

    f_100kev = 100.0e3 * EV_TO_ERG / H_PLANCK_ERG_S
    int_uni = float(np.interp(f_100kev, nu_hz, data["roi_bhjet_total_u_uni_integral"]))
    int_iso = float(np.interp(f_100kev, nu_hz, data["roi_bhjet_total_u_iso_integral"]))
    roi_bias = int_uni / max(int_iso, 1e-40)
    v08_ok = (
        rel_p17 < 1e-8
        and abs(r3_got - r3_ind) / r3_ind < 1e-6
        and abs(r4_got - r4_ind) / r4_ind < 1e-6
        and roi_bias > 1.8
        and nu_iso_closure < 1e-12
        and nu_i_1t > 1e-15
        and nu_u_1t > 1.8 * nu_i_1t
        and nu_bu_1t > 1.8 * nu_bi_1t
        and ic_templates_ok
    )
    _record(
        "V08",
        "Orientation-prior beaming bias, IceCube all-flavour & neutrino closure",
        v08_ok,
        f"P(<17)_rat={p17_rat_got:.4f}, G=3_d3={r3_got:.3f}, INTEGRAL_u/i={roi_bias:.2f}, "
        f"nu_1TeV_u/i={nu_u_1t/max(nu_i_1t, 1e-40):.2f}, ic_pi0_err={rel_ic_pi0:.2e}",
    )

    # ---- V09: Radio logN-logS, SPI/CTAO sensitivity accuracy & paired detectability ----
    r_th = np.asarray(data["radio_thresh_cgs"], dtype=float)
    r_up_uni = np.asarray(data["radio_n_upper_uni"], dtype=float)
    r_lo_uni = np.asarray(data["radio_n_lower_uni"], dtype=float)
    r_up_iso = np.asarray(data["radio_n_upper_iso"], dtype=float)
    f_10ujy = 10.0e-6 * 1.0e-23 * 1.28e9
    r_up_uni_10 = float(np.interp(math.log10(f_10ujy), np.log10(r_th), r_up_uni))
    r_lo_uni_10 = float(np.interp(math.log10(f_10ujy), np.log10(r_th), r_lo_uni))
    r_up_iso_10 = float(np.interp(math.log10(f_10ujy), np.log10(r_th), r_up_iso))
    n10_u_uni = float(data["n_radio_10ujy_upper_uni"])
    n10_l_uni = float(data["n_radio_10ujy_lower_uni"])
    n10_u_iso = float(data["n_radio_10ujy_upper_iso"])
    radio_curve_consistent = (
        r_up_uni[0] > 500.0
        and r_lo_uni[0] > 50.0
        and r_up_iso[0] > 500.0
        and n10_u_uni > 0.0
        and n10_l_uni > 0.0
        and n10_u_iso > 0.0
        and abs(r_up_uni_10 - n10_u_uni) / max(n10_u_uni, 1.0) < 0.15
        and abs(r_lo_uni_10 - n10_l_uni) / max(n10_l_uni, 1.0) < 0.15
        and abs(r_up_iso_10 - n10_u_iso) / max(n10_u_iso, 1.0) < 0.15
    )
    mono_ok = (
        bool(np.all(np.diff(r_up_uni) <= 0.0))
        and bool(np.all(np.diff(r_lo_uni) <= 0.0))
        and bool(np.all(np.diff(r_up_iso) <= 0.0))
        and bool(np.all(r_up_uni >= r_lo_uni))
        and radio_curve_consistent
    )

    # Verify cold-run SPI & CTAO sensitivities against reference/fig6_fig8_sensitivities.csv
    ref_sens = _load_curves_csv(REF_DIR / "fig6_fig8_sensitivities.csv", ("instrument",))
    spi_ref_x, spi_ref_y = ref_sens[("INTEGRAL_SPI",)]
    ctao_ref_x, ctao_ref_y = ref_sens[("CTAO_South",)]
    spi_mod = np.interp(
        np.log10(spi_ref_x),
        np.log10(data["trial_nu_spi_hz"]),
        np.log10(data["trial_sens_spi_cgs"]),
    )
    ctao_mod = np.interp(
        np.log10(ctao_ref_x),
        np.log10(data["trial_nu_ctao_hz"]),
        np.log10(data["trial_sens_ctao_cgs"]),
    )
    spi_sens_med_err = float(np.median(np.abs(np.power(10.0, spi_mod) / spi_ref_y - 1.0)))
    ctao_sens_med_err = float(np.median(np.abs(np.power(10.0, ctao_mod) / ctao_ref_y - 1.0)))

    spi_uni = np.asarray(data["trial_spi_counts_uni"], dtype=float)
    spi_iso = np.asarray(data["trial_spi_counts_iso"], dtype=float)
    ctao_g18_uni = np.asarray(data["trial_ctao_counts_uni"], dtype=float)
    ctao_g18_iso = np.asarray(data["trial_ctao_counts_iso"], dtype=float)
    ctao_g3_uni = np.asarray(data["trial_ctao_g3_uni"], dtype=float)
    ctao_g3_iso = np.asarray(data["trial_ctao_g3_iso"], dtype=float)
    counts_nonneg = all(
        bool(np.all(arr >= 0.0))
        for arr in (spi_uni, spi_iso, ctao_g18_uni, ctao_g18_iso, ctao_g3_uni, ctao_g3_iso)
    )

    # Verify pooled CTAO detections array integrity (count match, physical bounds, mean consistency)
    det_dist = np.asarray(data["trial_ctao_g3_det_dist_uni"], dtype=float)
    det_ang = np.asarray(data["trial_ctao_g3_det_ang_uni"], dtype=float)
    expected_det_n = int(round(float(np.sum(ctao_g3_uni))))
    pooled_ctao_ok = det_dist.size == expected_det_n and det_ang.size == expected_det_n
    if expected_det_n > 0 and pooled_ctao_ok:
        pooled_ctao_ok = (
            bool(np.all((det_dist > 0.0) & (det_dist < 5.0)))
            and bool(np.all((det_ang > 0.0) & (det_ang <= 90.0)))
            and abs(float(np.mean(det_dist)) - float(data["trial_ctao_mean_dist_uni_kpc"])) < 1e-10
            and abs(float(np.mean(det_ang)) - float(data["trial_ctao_mean_ang_uni_deg"])) < 1e-10
        )

    # Cross-check summary.json completeness, finiteness & exact agreement with results.npz
    summary_path = out_dir / "summary.json"
    summary_ok = summary_path.exists()
    if summary_ok:
        summ = json.loads(summary_path.read_text())
        n_r = float(spi_uni.size)
        expected_pairs = [
            ("n_realizations", n_r),
            (
                "norm_lor_ratio_printed_to_exact",
                float(data["norm_n0_lor_printed_b4"]) / float(data["norm_n0_lor_exact_inf"]),
            ),
            (
                "norm_gc_onesided_vs_quoted",
                float(data["norm_n0_gc_norm_onesided"]) / float(data["norm_n0_gc_quoted"]),
            ),
            (
                "norm_sph_ratio_exact_to_printed",
                float(data["norm_n0_sph_exact"]) / float(data["norm_n0_sph_printed"]),
            ),
            (
                "norm_bb_quoted_vs_exact",
                float(data["norm_n0_bb_quoted"]) / float(data["norm_n0_bb_exact"]),
            ),
            ("a0620_bhjet_ptot_over_pjet", float(data["a0620_bhjet_p_tot_over_pjet"])),
            ("a0620_mljet_ptot_over_pjet", float(data["a0620_mljet_p_tot_over_pjet"])),
            (
                "orient_p_lt17_ratio",
                float(data["orient_p_lt17_uni"]) / float(data["orient_p_lt17_iso"]),
            ),
            ("ctao_g18_uni_mean", float(np.mean(ctao_g18_uni))),
            ("ctao_g18_iso_mean", float(np.mean(ctao_g18_iso))),
            ("ctao_g3_uni_mean", float(np.mean(ctao_g3_uni))),
            ("ctao_g3_uni_se", float(np.std(ctao_g3_uni, ddof=1) / math.sqrt(n_r))),
            ("ctao_g3_iso_mean", float(np.mean(ctao_g3_iso))),
            ("ctao_g3_iso_se", float(np.std(ctao_g3_iso, ddof=1) / math.sqrt(n_r))),
            ("ctao_g3_mean_dist_uni_kpc", float(data["trial_ctao_mean_dist_uni_kpc"])),
            ("ctao_g3_mean_ang_uni_deg", float(data["trial_ctao_mean_ang_uni_deg"])),
            ("spi_det_uni_mean", float(np.mean(spi_uni))),
            ("spi_det_uni_se", float(np.std(spi_uni, ddof=1) / math.sqrt(n_r))),
            ("spi_det_iso_mean", float(np.mean(spi_iso))),
            ("spi_det_iso_se", float(np.std(spi_iso, ddof=1) / math.sqrt(n_r))),
            ("radio_10ujy_upper_uni", n10_u_uni),
            ("radio_10ujy_lower_uni", n10_l_uni),
            ("radio_10ujy_upper_iso", n10_u_iso),
            ("cr_frac_1tev_bhjet_fesc1", float(data["cr_frac_1tev_bhjet"])),
            ("cr_frac_1tev_mljet_fesc1", float(data["cr_frac_1tev_mljet"])),
            ("cr_frac_1tev_appb_fesc1", float(data["cr_frac_1tev_appb"])),
        ]
        # Reject any non-finite numeric entry anywhere in summary.json
        for s_val in summ.values():
            if isinstance(s_val, (int, float)) and not math.isfinite(float(s_val)):
                summary_ok = False
                break
        if summary_ok:
            for s_key, npz_val in expected_pairs:
                if s_key not in summ:
                    summary_ok = False
                    break
                got_v = float(summ[s_key])
                if not math.isfinite(got_v) or not (
                    abs(got_v - npz_val) <= 1e-10 * max(1.0, abs(npz_val))
                ):
                    summary_ok = False
                    break

    # Require strictly positive CTAO detections at full-population scale (n_realizations >= 50)
    ctao_nontrivial = (
        float(np.mean(ctao_g3_uni)) > 0.0
        and float(np.mean(ctao_g3_uni)) > float(np.mean(ctao_g3_iso))
        if ctao_g3_uni.size >= 50
        else float(np.mean(ctao_g3_uni)) >= float(np.mean(ctao_g3_iso))
    )
    det_ok = (
        spi_uni.size >= 10
        and counts_nonneg
        and pooled_ctao_ok
        and summary_ok
        and float(np.mean(spi_uni)) > float(np.mean(spi_iso))
        and ctao_nontrivial
        and spi_sens_med_err < 0.15
        and ctao_sens_med_err < 0.15
        and n10_u_uni > n10_u_iso
        and n10_u_uni > n10_l_uni
    )
    v09_ok = mono_ok and det_ok
    _record(
        "V09",
        "Radio logN-logS, sensitivity accuracy & paired SPI/CTAO counts",
        v09_ok,
        f"sens_err=(SPI:{spi_sens_med_err:.2f},CTAO:{ctao_sens_med_err:.2f}), "
        f"SPI(U/I)=({np.mean(spi_uni):.2f},{np.mean(spi_iso):.2f}), "
        f"CTAO_G3(U/I)=({np.mean(ctao_g3_uni):.2f},{np.mean(ctao_g3_iso):.2f}), "
        f"pooled_ok={pooled_ctao_ok}, summ_ok={summary_ok}",
    )

    # ---- V10: Independent Galactic CR power quadrature, J_thin/J_obs & solver linearity ----
    p_cr = np.asarray(data["cr_p_gev_c"], dtype=float)
    t_cr = np.asarray(data["cr_t_gev"], dtype=float)
    j_obs = np.asarray(data["cr_j_obs"], dtype=float)

    # Independently integrate stored q_p arrays against kinetic energy T
    max_p_err = 0.0
    for tag in ("bhjet", "mljet", "appb"):
        q_arr = np.asarray(data[f"cr_q_p_{tag}"], dtype=float)
        pt = float(data[f"cr_p_target_{tag}"])
        p_indep = float(np.trapezoid(t_cr * q_arr, p_cr)) * GEV_TO_ERG
        max_p_err = max(max_p_err, abs(p_indep - pt) / pt)

    # Eq. (B.12) missing factor of E on E^-2 in [1, 36000] GeV
    b12_exact = math.log(36000.0) / (1.0 - 1.0 / 36000.0)
    rel_b12 = abs(float(data["cr_eq_b12_energy_factor_gev"]) - b12_exact) / b12_exact

    # Independently recompute 1 TeV fraction, escape-scan curve & slab ratio for ALL THREE models
    f_grid = np.asarray(data["cr_f_esc_grid"], dtype=float)
    max_frac_recomp = 0.0
    max_curve_err = 0.0
    all_slab_ok = True
    slab_rats: dict[str, float] = {}
    frac_1t_map: dict[str, float] = {}
    for tag in ("bhjet", "mljet", "appb"):
        j_thin_m = np.asarray(data[f"cr_j_thin_{tag}"], dtype=float)
        j_lb_m = np.asarray(data[f"cr_j_lb_{tag}"], dtype=float)
        frac_ind = float(np.interp(1000.0, t_cr, j_thin_m / j_obs))
        frac_sto = float(data[f"cr_frac_1tev_{tag}"])
        max_frac_recomp = max(max_frac_recomp, abs(frac_sto - frac_ind) / max(frac_ind, 1e-40))
        f_curve = np.asarray(data[f"cr_frac_1tev_{tag}_vs_fesc"], dtype=float)
        max_curve_err = max(
            max_curve_err, float(np.max(np.abs((f_curve / f_grid) / max(frac_ind, 1e-40) - 1.0)))
        )
        j_thin_1t_m = float(np.interp(1000.0, t_cr, j_thin_m))
        j_lb_1t_m = float(np.interp(1000.0, t_cr, j_lb_m))
        s_rat = j_thin_1t_m / max(j_lb_1t_m, 1e-40)
        slab_rats[tag] = s_rat
        frac_1t_map[tag] = frac_ind
        if not (0.8 < s_rat < 1.35):
            all_slab_ok = False

    # Verify true solver linearity from the independent f_esc = 1e-4 transport run
    j_thin_bh = np.asarray(data["cr_j_thin_bhjet"], dtype=float)
    j_thin_f4 = np.asarray(data["cr_j_thin_bhjet_fesc1e4"], dtype=float)
    pos_j = j_thin_bh > 1e-30
    solver_lin_err = float(np.max(np.abs((j_thin_f4[pos_j] / j_thin_bh[pos_j]) / 1.0e-4 - 1.0)))

    v10_ok = (
        max_p_err < 1e-10
        and rel_b12 < 1e-8
        and max_frac_recomp < 1e-10
        and solver_lin_err < 1e-10
        and max_curve_err < 1e-10
        and all_slab_ok
    )
    _record(
        "V10",
        "Independent CR power quadrature, J_thin/J_obs & solver linearity",
        v10_ok,
        f"p_err={max_p_err:.2e}, frac_recomp={max_frac_recomp:.2e}, "
        f"curve_err={max_curve_err:.2e}, solver_lin={solver_lin_err:.2e}, "
        f"thin/slab(BH,ML)=({slab_rats['bhjet']:.3f},{slab_rats['mljet']:.3f}), "
        f"frac_1TeV_BH={frac_1t_map['bhjet']:.3f}",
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
