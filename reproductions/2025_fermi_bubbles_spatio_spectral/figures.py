"""Publication-quality figures for the Tank, Crocker & Krumholz (2025/2026) reproduction.

Generates four multi-panel PNG figures in `outputs/`:
  1. `fig1_spatio_spectral_maps_and_hardening.png`: 20,736-pixel Galactic sky maps of
     EPL spectral index alpha and cutoff energy E_cut, latitude-binned southern-tip
     hardening profiles, and BPL break-index contrast Delta alpha = alpha_2 - alpha_1.
  2. `fig2_point_ab_sed_inversion_and_isrf.png`: Independent variable-projection PL/EPL/BPL
     fits to points `a` and `b`, pure-H vs. nuclear-enhanced hadronic spectra, and
     continuum vs. Fig. 8 ISRF IC component decomposition (starlight, dust, CMB).
  3. `fig3_3d_geometry_and_energy_density.png`: Axisymmetric 3D LOS depth map vs. Fig. 9
     (12 multi-latitude/longitude probes + waist audit), unified D_plane u_CRe and u_CRp
     maps with saturation annotations, and total CR energy budget closure vs. Fig. 1.
  4. `fig4_kn_cooling_timescale_audit.png`: Spatial full-KN IC cooling-time map t_IC(E_cut),
     physical CMB-only upper-limit audit vs. Fig. 11 (0.537 Myr vs. 0.943 Myr at point `a`),
     KN/Thomson suppression ratios, and calibrated 5-component proxy ISRF vs. Fig. 2.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.path import Path as MplPath
from scipy.spatial import cKDTree

from astrolab.spectral_inversion import cr_total_energy_erg

HERE = Path(__file__).resolve().parent
REF_DIR = HERE / "reference"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.6,
            "axes.titlesize": 10.4,
            "axes.labelsize": 9.8,
            "legend.fontsize": 7.6,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "lines.linewidth": 1.8,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 165,
            "savefig.bbox": "tight",
        }
    )


def _load_obs_ab() -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, list[float]]] = {}
    with (REF_DIR / "point_ab_sed.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            pt = row["point"].strip()
            bucket = out.setdefault(pt, {"energy_gev": [], "sed": [], "err": []})
            bucket["energy_gev"].append(float(row["energy_gev"]))
            bucket["sed"].append(float(row["sed_erg_cm2_s"]))
            bucket["err"].append(float(row["sed_err_erg_cm2_s"]))
    return {pt: {k: np.asarray(v) for k, v in vals.items()} for pt, vals in out.items()}


def _rasterize_sky_map(
    lon: np.ndarray, lat: np.ndarray, val: np.ndarray, *, nx: int = 240, ny: int = 380
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest-HEALPix-pixel raster on a regular (lon, lat) grid without meridian streaks."""
    lon_edges = np.linspace(-34.0, 34.0, nx + 1)
    lat_edges = np.linspace(-66.0, 64.0, ny + 1)
    lon_c = 0.5 * (lon_edges[:-1] + lon_edges[1:])
    lat_c = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    ll, bb = np.meshgrid(lon_c, lat_c)

    # Project to 3D unit vectors so angular nearest-neighbor distance is exact across latitudes
    def _xyz(lo_d: np.ndarray, la_d: np.ndarray) -> np.ndarray:
        lo_r, la_r = np.deg2rad(lo_d), np.deg2rad(la_d)
        cb = np.cos(la_r)
        return np.column_stack([cb * np.cos(lo_r), cb * np.sin(lo_r), np.sin(la_r)])

    tree = cKDTree(_xyz(lon, lat))
    dist, idx = tree.query(_xyz(ll.ravel(), bb.ravel()), k=1)
    # NSIDE=128 pixel resolution is 0.458 deg; keep grid cells within 0.52 deg of a catalog pixel
    max_chord = 2.0 * np.sin(0.5 * np.deg2rad(0.52))
    grid = np.where(dist <= max_chord, val[idx], np.nan).reshape(ny, nx)
    return lon_edges, lat_edges, grid


def _plot_sky_map(
    ax: plt.Axes,
    lon: np.ndarray,
    lat: np.ndarray,
    val: np.ndarray,
    *,
    cmap: str,
    label: str,
    title: str,
    vmin: float | None = None,
    vmax: float | None = None,
    log_norm: bool = False,
    extend: str = "neither",
    annotate_saturation: bool = False,
    contour_polys: dict | None = None,
    mark_ab: bool = True,
) -> None:
    ok = np.isfinite(val) & (val > 0.0 if log_norm else True)
    lon_e, lat_e, grid = _rasterize_sky_map(lon[ok], lat[ok], val[ok])
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad(color="#181828")
    norm = LogNorm(vmin=vmin, vmax=vmax) if log_norm else None
    mesh = ax.pcolormesh(
        lon_e,
        lat_e,
        np.ma.masked_invalid(grid),
        cmap=cmap_obj,
        norm=norm,
        vmin=None if log_norm else vmin,
        vmax=None if log_norm else vmax,
        shading="flat",
        rasterized=True,
    )
    if contour_polys is not None:
        for hemi in ("north", "south"):
            pts = np.asarray(contour_polys[hemi], dtype=float)
            pts_c = np.vstack([pts, pts[0]])
            ax.plot(pts_c[:, 0], pts_c[:, 1], color="#ffffff", lw=0.95, ls="--", alpha=0.82)
    if mark_ab:
        ax.scatter(
            [0.375, 1.055],
            [44.99, 1.19],
            s=26,
            c="#ff2a2a",
            edgecolors="#ffffff",
            lw=0.7,
            zorder=5,
        )
        ax.text(2.4, 44.5, "a", color="#ffffff", fontsize=8.5, fontweight="bold", zorder=6)
        ax.text(3.2, 1.2, "b", color="#ffffff", fontsize=8.5, fontweight="bold", zorder=6)
    if annotate_saturation and (vmin is not None or vmax is not None):
        v_ok = val[ok]
        n_lo = int(np.sum(v_ok < vmin)) if vmin is not None else 0
        n_hi = int(np.sum(v_ok > vmax)) if vmax is not None else 0
        parts = []
        if n_hi > 0:
            parts.append(f">{vmax:g}: {n_hi:,} px")
        if n_lo > 0:
            parts.append(f"<{vmin:g}: {n_lo:,} px")
        if parts:
            ax.text(
                0.02,
                0.02,
                "Clipped: " + ", ".join(parts),
                transform=ax.transAxes,
                fontsize=7.0,
                color="#f0f0f0",
                bbox={"facecolor": "#111122", "alpha": 0.78, "edgecolor": "#555566", "pad": 2.2},
            )
    ax.set_xlim(34.0, -34.0)  # Astronomical Galactic convention: +l on left, -l on right
    ax.set_ylim(-66.0, 64.0)
    ax.set_xlabel(r"Galactic longitude $\ell$ [deg]")
    ax.set_ylabel(r"Galactic latitude $b$ [deg]")
    ax.set_title(title)
    ax.set_facecolor("#181828")
    cb = plt.colorbar(mesh, ax=ax, pad=0.02, fraction=0.05, extend=extend)
    cb.set_label(label, fontsize=8.6)


def plot_fig1(npz: np.lib.npyio.NpzFile, summary: dict, bench: dict, out_dir: Path) -> None:
    """Fig. 1: EPL alpha & E_cut sky maps, latitude hardening profile, and BPL Delta alpha."""
    lon, lat = npz["map_lon_deg"], npz["map_lat_deg"]
    polys = bench.get("fig1_inner_contour_deg")

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.6))
    ax1, ax2, ax3, ax4 = axes.ravel()

    _plot_sky_map(
        ax1,
        lon,
        lat,
        npz["map_e_alpha"],
        cmap="viridis_r",
        vmin=2.7,
        vmax=3.7,
        extend="both",
        annotate_saturation=True,
        label=r"Electron EPL index $\alpha$",
        title=r"(a) Electron EPL Index $\alpha$ (20,736 Zenodo pixels)",
        contour_polys=polys,
    )
    _plot_sky_map(
        ax2,
        lon,
        lat,
        npz["map_e_ecut_gev"],
        cmap="magma",
        vmin=300.0,
        vmax=3.0e4,
        log_norm=True,
        extend="both",
        annotate_saturation=True,
        label=r"Electron $E_{\rm cut}$ [GeV]",
        title=r"(b) Electron EPL $E_{\rm cut}$ (2,584 pixels $>10\,\mathrm{TeV}$)",
        contour_polys=polys,
    )

    # Panel (c): Latitude-binned spectral hardening profile
    b_c = npz["lat_bin_centers_deg"]
    ax3.plot(
        b_c,
        npz["lat_p_alpha_med"],
        "o-",
        color="#1f77b4",
        ms=4.5,
        label=r"Proton EPL median $\alpha(b)$",
    )
    ax3.plot(
        b_c,
        npz["lat_e_alpha_med"] - 0.9,
        "s-",
        color="#d62728",
        ms=4.5,
        label=r"Electron EPL median $\alpha(b) - 0.9$",
    )
    ax3.axvspan(
        -60.0, -35.0, color="#2ca02c", alpha=0.12, label="Southern tip hardening ($b<-35^\\circ$)"
    )
    ax3.axvline(0.0, color="#666666", ls=":", lw=1.0)
    morph = summary["morphology"]
    ax3.text(
        -58.0,
        2.61,
        (
            f"South tip ($b<-35^\\circ$):\n"
            f"$\\alpha_p = {morph['proton_epl_alpha_median_south_tip']:.2f}$, "
            f"$\\alpha_e = {morph['electron_epl_alpha_median_south_tip']:.2f}$\n"
            f"North cap ($b>35^\\circ$):\n"
            f"$\\alpha_p = {morph['proton_epl_alpha_median_north_cap']:.2f}$, "
            f"$\\alpha_e = {morph['electron_epl_alpha_median_north_cap']:.2f}$"
        ),
        fontsize=7.6,
        bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "#cccccc", "pad": 3.0},
    )
    ax3.set_xlim(-60.0, 60.0)
    ax3.set_ylim(2.15, 2.75)
    ax3.set_xlabel(r"Galactic latitude $b$ [deg]")
    ax3.set_ylabel(r"Median spectral index ($\alpha_p$, $\alpha_e - 0.9$)")
    ax3.set_title(r"(c) Southern-Tip Spectral Hardening Across $5^\circ$ Bins")
    ax3.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel (d): BPL Delta alpha = alpha_2 - alpha_1 histogram vs Delta alpha = 1 cooling break
    dp = npz["map_p_dalpha"]
    de = npz["map_e_dalpha"]
    de_out = de[np.isfinite(de) & (de > 1.3)]
    bins = np.linspace(-0.2, 1.3, 46)
    ax4.hist(
        dp[np.isfinite(dp)],
        bins=bins,
        density=True,
        alpha=0.55,
        color="#1f77b4",
        label=f"Proton BPL (med {morph['proton_bpl_dalpha_median']:.2f}, 100% $<1$)",
    )
    ax4.hist(
        de[np.isfinite(de) & (de <= 1.3)],
        bins=bins,
        density=True,
        alpha=0.55,
        color="#d62728",
        label=(
            f"Electron BPL (med {morph['electron_bpl_dalpha_median']:.2f}, "
            f"{100*morph['electron_bpl_dalpha_frac_lt_1']:.2f}% $<1$)"
        ),
    )
    ax4.axvline(
        1.0,
        color="#111111",
        ls="--",
        lw=1.8,
        label=r"Standard Thomson break ($\Delta\alpha = 1$)",
    )
    if de_out.size > 0:
        out_str = ", ".join(f"{v:.2f}" for v in np.sort(de_out))
        ax4.text(
            0.03,
            0.94,
            f"Truncated e-BPL outliers (>1.3): {de_out.size} px ({out_str})",
            transform=ax4.transAxes,
            va="top",
            fontsize=7.3,
            bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "#cccccc", "pad": 2.5},
        )
    ax4.set_xlim(-0.15, 1.25)
    ax4.set_xlabel(r"BPL spectral index break $\Delta\alpha = \alpha_2 - \alpha_1$")
    ax4.set_ylabel(r"Probability density")
    ax4.set_title(r"(d) BPL Break Amplitude Disfavors Thomson $\Delta\alpha = 1$ Break")
    ax4.legend(loc="center right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_spatio_spectral_maps_and_hardening.png")
    plt.close(fig)


def plot_fig2(npz: np.lib.npyio.NpzFile, summary: dict, bench: dict, out_dir: Path) -> None:
    """Fig. 2: Point a & b PL/EPL/BPL re-fits, pure-H vs nuclear-enh, & IC ISRF audit."""
    obs = _load_obs_ab()
    eg_ab = npz["e_gamma_ab_gev"]
    eg_d = npz["e_gamma_dense_gev"]

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.8))
    ax1, ax2, ax3, ax4 = axes.ravel()

    # Panels (a) and (b): Hadronic pure-H vs nuclear-enhanced & independent PL/EPL/BPL re-fits
    for ax, pt, title in (
        (ax1, "a", r"(a) Point a ($b=45.0^\circ, \ell=0.4^\circ$): Hadronic & Indep. Re-Fits"),
        (ax2, "b", r"(b) Point b ($b=1.2^\circ, \ell=1.1^\circ$): Hadronic & Indep. Re-Fits"),
    ):
        ax.errorbar(
            obs[pt]["energy_gev"],
            obs[pt]["sed"],
            yerr=obs[pt]["err"],
            fmt="o",
            ms=4.5,
            color="#111111",
            zorder=6,
            label="Platz+2023 M2 non-dust data",
        )
        ax.loglog(
            eg_d,
            npz[f"pt_{pt}_had_epl_pure_dense"],
            color="#ff7f0e",
            ls="--",
            lw=1.9,
            label="Zenodo p-EPL (pure H, Pythia8)",
        )
        ax.loglog(
            eg_d,
            npz[f"pt_{pt}_had_epl_enh_dense"],
            color="#1f77b4",
            lw=2.1,
            label="Zenodo p-EPL (Naima nuclear enh.)",
        )
        fits_h = summary["points_ab"][pt]["fits"]["hadronic_enh"]
        ax.loglog(
            eg_ab,
            npz[f"pt_{pt}_fit_hadronic_enh_PL"],
            color="#7f7f7f",
            ls=":",
            lw=1.7,
            label=f"Indep. PL fit ($\\chi^2={fits_h['PL']['chi2']:.2f}$)",
        )
        ax.loglog(
            eg_ab,
            npz[f"pt_{pt}_fit_hadronic_enh_EPL"],
            color="#d62728",
            ls=(0, (4, 1.5)),
            lw=1.6,
            label=f"Indep. EPL fit ($\\chi^2={fits_h['EPL']['chi2']:.2f}$)",
        )
        ax.loglog(
            eg_ab,
            npz[f"pt_{pt}_fit_hadronic_enh_BPL"],
            color="#2ca02c",
            ls="-.",
            lw=1.8,
            label=f"Indep. BPL fit ($\\chi^2={fits_h['BPL']['chi2']:.2f}$)",
        )
        if pt == "b":
            lep_b = summary["points_ab"]["b"]["fits"]["leptonic_continuum"]
            ax.text(
                0.97,
                0.95,
                (
                    "Note: correlated bins ($\\chi^2$ for ranking only)\n"
                    f"Leptonic EPL hits bound ($E_{{\\rm cut}}=200\\,$TeV,\n"
                    f"$\\chi^2={lep_b['EPL']['chi2']:.2f}$ vs PL ${lep_b['PL']['chi2']:.2f}$)"
                ),
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7.0,
                bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "#cccccc", "pad": 2.5},
            )
        ax.set_xlim(1.0, 320.0)
        ax.set_xlabel(r"$\gamma$-ray energy $E_\gamma$ [GeV]")
        ax.set_ylabel(r"$E_\gamma^2\,d\Phi/dE_\gamma$ [$\mathrm{erg\,cm^{-2}\,s^{-1}}$]")
        ax.set_title(title)
        ax.legend(loc="lower left", fontsize=7.2, frameon=True, framealpha=0.92)

    # Panels (c) and (d): Leptonic IC component audit vs Tank+2025 Fig. 8 benchmarks
    for ax, pt, title in (
        (ax3, "a", r"(c) Point a IC Audit: Continuum Proxy ISRF vs. Fig. 8"),
        (ax4, "b", r"(d) Point b IC Audit: Continuum Proxy ISRF vs. Fig. 8"),
    ):
        ref8 = bench["fig8_components"][pt]
        ax.errorbar(
            obs[pt]["energy_gev"],
            obs[pt]["sed"],
            yerr=obs[pt]["err"],
            fmt="o",
            ms=4.0,
            color="#111111",
            alpha=0.8,
            label="Observed M2 SED",
        )
        ax.loglog(
            ref8["E_gev"],
            ref8["dust"],
            "s",
            ms=4.0,
            mfc="none",
            mec="#d62728",
            label="Fig. 8 Dust (ref)",
        )
        ax.loglog(
            ref8["E_gev"],
            ref8["stellar"],
            "^",
            ms=4.0,
            mfc="none",
            mec="#2ca02c",
            label="Fig. 8 Starlight (ref)",
        )
        ax.loglog(
            ref8["E_gev"],
            ref8["cmb"],
            "D",
            ms=4.0,
            mfc="none",
            mec="#9467bd",
            label="Fig. 8 CMB (ref)",
        )
        ax.loglog(
            eg_d,
            npz[f"pt_{pt}_ic_cmb_dense"],
            color="#9467bd",
            lw=2.1,
            label="This work: exact CMB (<1.5% match)",
        )
        ax.loglog(
            eg_d,
            npz[f"pt_{pt}_ic_dust_dense"],
            color="#d62728",
            lw=2.0,
            label="This work: continuum Dust (proxy)",
        )
        ax.loglog(
            eg_d,
            npz[f"pt_{pt}_ic_starlight_dense"],
            color="#2ca02c",
            lw=1.9,
            label="This work: continuum Starlight",
        )
        if pt == "a":
            ax.loglog(
                eg_ab,
                summary["points_ab"]["a"]["ic_dust_unweighted_120bin_erg_cm2_s"],
                color="#d62728",
                ls=":",
                lw=1.7,
                label=r"Dust $\times 1/\Delta\ln\lambda_{120}$ ($\approx 20.5\times$)",
            )
            ax.set_ylim(2.0e-17, 3.0e-13)
        else:
            r_unw = summary["points_ab"]["b"]["unweighted_hypothesis_total_over_obs_range"]
            ax.text(
                0.97,
                0.95,
                (
                    "Counter-evidence at pt b:\n"
                    f"Uniform $20.5\\times/3.5\\times$ overshoots\n"
                    f"obs by ${r_unw[0]:.2f}\\text{{--}}{r_unw[1]:.2f}\\times$"
                ),
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7.1,
                bbox={"facecolor": "#fff5f0", "alpha": 0.92, "edgecolor": "#d62728", "pad": 2.5},
            )
            ax.set_ylim(8.0e-18, 2.5e-12)
        ax.set_xlim(1.0, 320.0)
        ax.set_xlabel(r"$\gamma$-ray energy $E_\gamma$ [GeV]")
        ax.set_ylabel(r"$E_\gamma^2\,d\Phi/dE_\gamma$ [$\mathrm{erg\,cm^{-2}\,s^{-1}}$]")
        ax.set_title(title)
        ax.legend(loc="lower left", ncol=2, fontsize=6.7, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_point_ab_sed_inversion_and_isrf.png")
    plt.close(fig)


def plot_fig3(npz: np.lib.npyio.NpzFile, summary: dict, bench: dict, out_dir: Path) -> None:
    """Fig. 3: 3D LOS depth vs Fig. 9, unified D_plane u_CRe & u_CRp maps, and budget closure."""
    lon, lat = npz["map_lon_deg"], npz["map_lat_deg"]
    polys = bench.get("fig1_inner_contour_deg")
    geom = summary["geometry"]
    fig9_pts = bench["fig9_los_depth_benchmarks"]["points"]
    probes = geom["depth_probes_kpc"]
    ref_a = fig9_pts["a"]
    ref_b = fig9_pts["b"]
    max_int_pct = 100.0 * max(
        abs(probes[k] / info["depth_kpc"] - 1.0)
        for k, info in fig9_pts.items()
        if info["region"] == "interior"
    )
    a_pct = 100.0 * (geom["point_a_depth_kpc"] / ref_a["depth_kpc"] - 1.0)
    b_pct = 100.0 * (geom["point_b_depth_kpc"] / ref_b["depth_kpc"] - 1.0)

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.6))
    ax1, ax2, ax3, ax4 = axes.ravel()

    _plot_sky_map(
        ax1,
        lon,
        lat,
        npz["map_depth_kpc"],
        cmap="viridis",
        vmin=0.0,
        vmax=9.2,
        extend="max",
        label=r"Line-of-sight chord depth $d(\ell, b)$ [kpc]",
        title=(
            "(a) 3D Axisymmetric LOS Depth "
            f"(11 interior pts $\\leq {max_int_pct:.2f}\\%$ vs Fig. 9)"
        ),
        contour_polys=polys,
    )
    ax1.text(
        0.02,
        0.02,
        (
            f"a: {geom['point_a_depth_kpc']:.2f} vs {ref_a['depth_kpc']:.2f} kpc ({a_pct:+.1f}%)\n"
            f"b waist: {geom['point_b_depth_kpc']:.2f} vs "
            f"{ref_b['depth_kpc']:.2f}$\\pm${ref_b['sigma_kpc']:.2f} kpc ({b_pct:+.1f}%)"
        ),
        transform=ax1.transAxes,
        fontsize=7.0,
        color="#f5f5f5",
        bbox={"facecolor": "#111122", "alpha": 0.82, "edgecolor": "#666677", "pad": 2.4},
    )

    _plot_sky_map(
        ax2,
        lon,
        lat,
        npz["map_u_cre_ev_cm3"],
        cmap="inferno",
        vmin=1.0e-3,
        vmax=5.0e-2,
        log_norm=True,
        extend="both",
        annotate_saturation=True,
        label=r"Electron $u_{\rm CRe}$ ($D_{\rm plane}$) [$\mathrm{eV\,cm^{-3}}$]",
        title=r"(b) $u_{\rm CRe}$ (Unified $D_{\rm plane}$; Limb/Spine $=2.02\times$)",
        contour_polys=polys,
    )
    ax2.text(
        0.02,
        0.96,
        (
            f"Limb/spine: {geom['u_cre_limb_to_spine_d_plane']:.2f}x ($D_{{\\rm plane}}$), "
            f"{geom['u_cre_limb_to_spine_d_mid']:.2f}x (fixed-$W$ $D_{{\\rm mid}}$)\n"
            f"High/low lat: {geom['u_cre_high_to_low_d_plane']:.2f}x ($D_{{\\rm plane}}$) vs "
            f"{geom['u_cre_high_to_low_d_mid']:.2f}x (fixed-$W$ $D_{{\\rm mid}}$)"
        ),
        transform=ax2.transAxes,
        va="top",
        fontsize=6.9,
        color="#f5f5f5",
        bbox={"facecolor": "#111122", "alpha": 0.82, "edgecolor": "#666677", "pad": 2.3},
    )

    _plot_sky_map(
        ax3,
        lon,
        lat,
        npz["map_u_crp_ev_cm3"],
        cmap="plasma",
        vmin=5.0,
        vmax=200.0,
        log_norm=True,
        extend="both",
        annotate_saturation=True,
        label=r"Proton $u_{\rm CRp}\,n_{\rm H,-3}$ ($D_{\rm plane}$) [$\mathrm{eV\,cm^{-3}}$]",
        title=(
            r"(c) $u_{\rm CRp}$ (Med $35.5\,\mathrm{eV\,cm^{-3}}$; "
            r"$P_{\rm CRp}/P_{\rm th}=13.3$)"
        ),
        contour_polys=polys,
    )

    # Panel (d): Exact energy budget closure (Zenodo 20,736 vs prose vs Fig. 1 inner contour)
    with np.load(REF_DIR / "zenodo_fits.npz", allow_pickle=False) as zf:
        sh = np.asarray(zf["data_f64_col_byteshuffled"], dtype=np.uint8)
    full = np.ascontiguousarray(np.transpose(sh, (0, 2, 1))).view("<f8").reshape(16, -1).T
    lat_f = full[:, 0]
    lon_f = np.where(full[:, 1] > 180.0, full[:, 1] - 360.0, full[:, 1])
    in_inner = np.zeros(lat_f.size, dtype=bool)
    for hemi in ("north", "south"):
        in_inner |= MplPath(polys[hemi]).contains_points(np.column_stack([lon_f, lat_f]))

    wp_epl = cr_total_energy_erg("EPL", full[:, 2:5], 1.0)
    wp_bpl = cr_total_energy_erg("BPL", full[:, 8:12], 1.0)
    we_epl = cr_total_energy_erg("EPL", full[:, 5:8], 1.0)
    we_bpl = cr_total_energy_erg("BPL", full[:, 12:16], 1.0)
    wp_5p6 = cr_total_energy_erg("EPL", full[:, 2:5], 5.6)

    prose = bench["prose_energy_budgets_erg"]
    labels = [
        "p-EPL\n(>1 GeV)",
        "p-BPL\n(>1 GeV)",
        "p-EPL\n(>5.6 GeV)",
        "e-EPL\n(>1 GeV)",
        "e-BPL\n(>1 GeV)",
    ]
    prose_vals = np.array(
        [
            prose["proton_epl_gt_1gev"],
            prose["proton_bpl_gt_1gev"],
            prose["proton_gt_5p6gev"],
            prose["electron_epl_gt_1gev"],
            prose["electron_bpl_gt_1gev"],
        ]
    )
    full_vals = np.array([wp_epl.sum(), wp_bpl.sum(), wp_5p6.sum(), we_epl.sum(), we_bpl.sum()])
    inner_vals = np.array(
        [
            wp_epl[in_inner].sum(),
            wp_bpl[in_inner].sum(),
            wp_5p6[in_inner].sum(),
            we_epl[in_inner].sum(),
            we_bpl[in_inner].sum(),
        ]
    )
    x = np.arange(len(labels))
    w = 0.34
    ax4.bar(
        x - w / 2,
        full_vals / prose_vals,
        width=w,
        color="#1f77b4",
        label="Full 20,736 non-zero mask (within 1.8% of prose)",
    )
    ax4.bar(
        x + w / 2,
        inner_vals / prose_vals,
        width=w,
        color="#ff7f0e",
        label=f"Fig. 1 inner black contour ({int(in_inner.sum())} px)",
    )
    ax4.axhline(1.0, color="#111111", ls="--", lw=1.3, label="Published prose budget (= 1.0)")
    for xi, r_f, r_i in zip(x, full_vals / prose_vals, inner_vals / prose_vals):
        ax4.text(xi - w / 2, r_f + 0.025, f"{r_f:.2f}", ha="center", fontsize=7.6, color="#1f77b4")
        ax4.text(xi + w / 2, r_i + 0.025, f"{r_i:.2f}", ha="center", fontsize=7.6, color="#c45c00")
    ax4.set_xticks(x)
    ax4.set_xticklabels(labels, fontsize=8.4)
    ax4.set_ylim(0.0, 1.24)
    ax4.set_ylabel(r"Ratio $W_{\rm computed} / W_{\rm prose}$")
    ax4.set_title(r"(d) Energy Budget Closure & Mask-Footprint Audit")
    ax4.legend(loc="lower right", fontsize=7.4, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_3d_geometry_and_energy_density.png")
    plt.close(fig)


def plot_fig4(npz: np.lib.npyio.NpzFile, summary: dict, bench: dict, out_dir: Path) -> None:
    """Fig. 4: Full-KN cooling map, KN suppression, CMB upper-limit audit, and proxy ISRF."""
    lon, lat = npz["map_lon_deg"], npz["map_lat_deg"]
    polys = bench.get("fig1_inner_contour_deg")
    ca = summary["cooling_audit"]
    iaud = summary["isrf_audit"]

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.6))
    ax1, ax2, ax3, ax4 = axes.ravel()

    _plot_sky_map(
        ax1,
        lon,
        lat,
        npz["map_t_ic_tot_myr"],
        cmap="coolwarm_r",
        vmin=1.0e-2,
        vmax=2.0,
        log_norm=True,
        extend="both",
        annotate_saturation=True,
        label=r"Full-KN $t_{\rm IC,total}(E_{\rm cut})$ [Myr]",
        title=r"(a) Exact Full-KN Cooling Time $t_{\rm IC}(E_{\rm cut})$ Map",
        contour_polys=polys,
    )

    # Panel (b): Point a & b cooling-time audit vs Fig. 11 (CMB-only upper-limit inequality!)
    cats = [
        "Point a\nCMB-only\n(upper limit)",
        "Point a\nCMB + ISRF\n(this work)",
        "Point a\nFig. 11\n(published)",
        "Point b\nCMB-only\n(upper limit)",
        "Point b\nCMB + ISRF\n(this work)",
        "Point b\nFig. 11\n(published)",
    ]
    vals = [
        ca["point_a_t_ic_cmb_only_myr"],
        ca["point_a_t_ic_total_myr"],
        bench["fig11_cooling_time_myr"]["a"],
        ca["point_b_t_ic_cmb_only_myr"],
        ca["point_b_t_ic_total_myr"],
        bench["fig11_cooling_time_myr"]["b"],
    ]
    cols = ["#1f77b4", "#2ca02c", "#d62728", "#1f77b4", "#2ca02c", "#d62728"]
    xpos = np.arange(len(cats))
    ax2.bar(xpos, vals, color=cols, alpha=0.88)
    ax2.axhline(
        ca["point_a_t_ic_cmb_only_myr"],
        xmin=0.0,
        xmax=0.49,
        color="#1f77b4",
        ls="--",
        lw=1.4,
        label=r"Physical upper limit $t_{\rm IC,tot} \leq t_{\rm IC,CMB}$",
    )
    for xi, v in zip(xpos, vals):
        ax2.text(xi, v + 0.025, f"{v:.3f}", ha="center", fontsize=8.0, fontweight="bold")
    ax2.annotate(
        "+76% above\nCMB limit!",
        xy=(2.0, vals[2]),
        xytext=(2.55, 0.86),
        fontsize=8.1,
        color="#8c1d18",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#8c1d18", "lw": 1.1},
    )
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(cats, fontsize=7.5)
    ax2.set_ylim(0.0, 1.12)
    ax2.set_ylabel(r"IC cooling time $t_{\rm IC}(E_{\rm cut})$ [Myr]")
    ax2.set_title(r"(b) Physical CMB Upper-Limit Audit vs. Fig. 11")
    ax2.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.92)

    # Panel (c): Exact KN / Thomson loss ratios across seed-photon energies at Point a (2.32 TeV)
    kn_r = np.array(ca["kn_to_thomson_ratio_at_point_a"])
    gam = np.array(ca["kn_gamma_at_point_a"])
    names = ["Starlight\n(1.6 eV)", "Warm dust\n(0.1 eV)", "FIR dust\n(0.03 eV)", "CMB\n(0.93 meV)"]
    x_k = np.arange(len(names))
    ax3.bar(x_k, kn_r, color=["#d62728", "#ff7f0e", "#f0b90b", "#1f77b4"], alpha=0.9)
    ax3.axhline(1.0, color="#333333", ls="--", lw=1.2, label="Thomson limit (= 1)")
    for xi, r, g in zip(x_k, kn_r, gam):
        y_txt = r + 0.08 if r > 0.85 else r + 0.03
        ax3.text(
            xi,
            y_txt,
            f"{r:.4f}\n($\\Gamma_e={g:.2g}$)",
            ha="center",
            fontsize=7.8,
            color="#222222",
        )
    ax3.set_xticks(x_k)
    ax3.set_xticklabels(names, fontsize=8.4)
    ax3.set_ylim(0.0, 1.28)
    ax3.set_ylabel(r"Exact KN / Thomson loss ratio $b_{\rm IC,KN}/b_{\rm IC,Th}$")
    ax3.set_title(r"(c) KN Suppression at Point a ($E_{\rm cut} = 2.32\,\mathrm{TeV}$)")
    ax3.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.92)

    # Panel (d): Calibrated 5-component proxy ISRF at GC (0,0) & halo (0,8 kpc) + CMB vs Fig. 2
    lam = npz["isrf_lam_um"]
    lam_c = npz["isrf_lam_cmb_um"]
    cmb_u = npz["isrf_u_lam_cmb"]
    ax4.loglog(
        lam, lam * npz["isrf_u_lam_gc"], color="#1f77b4", lw=2.0, label="GC $(0, 0)$ (5-comp proxy)"
    )
    ax4.loglog(
        lam,
        lam * npz["isrf_u_lam_halo"],
        color="#ff7f0e",
        lw=2.0,
        label="Halo $(0, 8\\,\\mathrm{kpc})$ (5-comp proxy)",
    )
    ax4.loglog(
        lam_c, lam_c * cmb_u, color="#9467bd", ls="--", lw=1.8, label="CMB ($2.73\\,\\mathrm{K}$)"
    )
    p2 = bench["fig2_isrf_peaks_ev_cm3"]
    ax4.scatter(
        [1.25, p2["gc_r0_z0"]["dust_peak_um"], 1.26, p2["halo_r0_z8"]["dust_peak_um"], 1400.0],
        [
            p2["gc_r0_z0"]["starlight_peak_1p3um"],
            p2["gc_r0_z0"]["dust_peak_60um"],
            p2["halo_r0_z8"]["starlight_peak_1p3um"],
            p2["halo_r0_z8"]["dust_peak_110um"],
            p2["halo_r0_z8"]["cmb_peak_1400um"],
        ],
        s=44,
        facecolors="none",
        edgecolors="#111111",
        linewidths=1.3,
        zorder=6,
        label="Digitized Popescu+2017 Fig. 2 peaks",
    )
    ax4.text(
        0.97,
        0.95,
        (
            f"Halo dust peak: {iaud['halo_dust_peak_lam_u_lam']:.4f} vs 0.0479\n"
            f"Halo $U_{{3\\text{{-}}300\\mu\\mathrm{{m}}}}$: "
            f"{iaud['halo_dust_u_3_300_ev_cm3']:.3f} vs 0.121 eV/cm$^3$"
        ),
        transform=ax4.transAxes,
        ha="right",
        va="top",
        fontsize=7.0,
        bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "#cccccc", "pad": 2.4},
    )
    ax4.axvline(3.0, color="#666666", ls=":", lw=1.1)
    ax4.axvline(300.0, color="#666666", ls=":", lw=1.1)
    ax4.set_xlim(0.1, 1.0e4)
    ax4.set_ylim(1.0e-3, 600.0)
    ax4.set_xlabel(r"Wavelength $\lambda$ [$\mu\mathrm{m}$]")
    ax4.set_ylabel(r"$\lambda\,u_\lambda$ [$\mathrm{eV\,cm^{-3}}$]")
    ax4.set_title(r"(d) Calibrated 5-Component Proxy ISRF vs. Fig. 2")
    ax4.legend(loc="lower left", fontsize=7.2, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_kn_cooling_timescale_audit.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate figures for Tank+2025 reproduction.")
    parser.add_argument("--out", type=Path, default=HERE / "outputs")
    args = parser.parse_args()
    out_dir = args.out.resolve()
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    bench = json.loads((REF_DIR / "external_benchmarks.json").read_text(encoding="utf-8"))
    npz = np.load(out_dir / "results.npz", allow_pickle=False)
    _apply_style()
    plot_fig1(npz, summary, bench, out_dir)
    plot_fig2(npz, summary, bench, out_dir)
    plot_fig3(npz, summary, bench, out_dir)
    plot_fig4(npz, summary, bench, out_dir)
    print(f"Generated 4 figures in {out_dir}")


if __name__ == "__main__":
    main()
