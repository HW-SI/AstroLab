"""Publication-grade comparison figures for Kantzas & Calore (2024), A&A 690, A87.

Generates four multi-panel figures under `outputs/` (or `--out`):
1. `fig1_galactic_population_normalizations.png` — 3D spatial distributions,
   heliocentric distances, sky map, and Appendix B normalization audit.
2. `fig2_a0620_jet_energetics_sed.png` — Semi-analytic BHJet & MLJet broadband
   SED surrogates vs vector-extracted Fig. 2 curves, hadronic pp gamma/neutrino
   channels, and Table 1 vs Table 2 energetics closure.
3. `fig3_multimessenger_diffuse_emission.png` — Multi-band diffuse emission
   across NuSTAR, INTEGRAL/SPI, Fermi-LAT, H.E.S.S./HAWC/LHAASO, IceCube
   neutrinos (with exact isotropic bulge), and broadband diffuse budget.
4. `fig4_detectability_orientation_cr_budget.png` — Radio 1.28 GHz logN-logS,
   paired orientation-prior systematics (mean +/- SE), pooled CTAO (d, theta)
   detections across all realizations, and independent Galactic CR budget audit.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_astrolab")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import special

SCRIPT_DIR = Path(__file__).resolve().parent
REF_DIR = SCRIPT_DIR / "reference"

H_PLANCK_ERG_S = 6.62607015e-27
EV_TO_ERG = 1.602176634e-12
GEV_TO_ERG = 1.602176634e-3
TEV_TO_ERG = 1.602176634

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
    }
)


def _load_curves(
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


def plot_fig1_population(data: np.lib.npyio.NpzFile, fig_dir: Path) -> None:
    """Figure 1: Galactic spatial distributions and Appendix B normalization audit."""
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.4), constrained_layout=True)

    ax = axes[0, 0]
    r_samp = data["disc_r_kpc"]
    r_grid = np.linspace(0.05, 20.0, 300)
    a_gam, scale = 3.9, 8.3 / 5.0
    cdf_max = float(special.gammainc(a_gam, 20.0 / scale))
    pdf_r = (
        np.power(r_grid, a_gam - 1.0)
        * np.exp(-r_grid / scale)
        / (special.gamma(a_gam) * (scale**a_gam) * cdf_max)
    )
    ax.hist(
        r_samp,
        bins=40,
        density=True,
        alpha=0.55,
        color="#2b6cb0",
        label="MC sample (truncated Gamma)",
    )
    ax.plot(r_grid, pdf_r, "k-", lw=2.0, label="Analytic radial PDF")
    ax.axvline(8.3, color="#c53030", ls=":", lw=1.3, label=r"$R_\odot = 8.3$ kpc")
    ax.set_xlabel("Galactocentric radius $R$ (kpc)")
    ax.set_ylabel(r"Probability density $p(R)$ ($\mathrm{kpc}^{-1}$)")
    ax.set_title("(a) Lorimer Disc Radial Profile ($R \\leq 20$ kpc)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.88)

    # Panel B: Boxy bulge projected (x, z) density without white-hole artifacts (vmin=0)
    ax = axes[0, 1]
    bxyz = data["bulge_xyz_kpc"]
    h2d = ax.hist2d(
        bxyz[:, 0], bxyz[:, 2], bins=45, range=[[-2.5, 2.5], [-1.2, 1.2]], cmap="magma", vmin=0
    )
    fig.colorbar(h2d[3], ax=ax, label="Sources per bin", pad=0.02)
    ax.set_xlabel("Galactocentric $x$ (kpc)")
    ax.set_ylabel("Galactocentric $z$ (kpc)")
    ax.set_title(r"(b) Triaxial Boxy Bulge $K_0(r_s)$ Projection")

    # Panel C: Galactic sky map with explicit subsampling note
    ax = axes[0, 2]
    n_d = min(4000, data["disc_lon_deg"].size)
    n_b = min(2500, data["bulge_lon_deg"].size)
    ax.scatter(
        data["disc_lon_deg"][:n_d],
        data["disc_lat_deg"][:n_d],
        s=2.0,
        alpha=0.35,
        color="#2b6cb0",
        label=f"Lorimer disc (subsampled {n_d})",
        rasterized=True,
    )
    ax.scatter(
        data["bulge_lon_deg"][:n_b],
        data["bulge_lat_deg"][:n_b],
        s=2.5,
        alpha=0.45,
        color="#dd6b20",
        label=f"Boxy bulge (subsampled {n_b})",
        rasterized=True,
    )
    ax.set_xlim(180, -180)
    ax.set_ylim(-60, 60)
    ax.set_xlabel("Galactic longitude $l$ (deg)")
    ax.set_ylabel("Galactic latitude $b$ (deg)")
    ax.set_title("(c) Galactic Sky Distribution")
    ax.legend(markerscale=4, frameon=True, facecolor="white", framealpha=0.88)

    ax = axes[1, 0]
    ax.hist(
        data["disc_dist_kpc"],
        bins=40,
        density=True,
        alpha=0.5,
        color="#2b6cb0",
        label="Lorimer disc",
    )
    ax.hist(
        data["bulge_dist_kpc"],
        bins=40,
        density=True,
        alpha=0.55,
        color="#dd6b20",
        label="Boxy bulge",
    )
    ax.axvline(8.3, color="k", ls="--", lw=1.2, label="Galactic Centre (8.3 kpc)")
    ax.set_xlim(0, 24)
    ax.set_xlabel("Heliocentric distance $d$ (kpc)")
    ax.set_ylabel(r"Probability density ($\mathrm{kpc}^{-1}$)")
    ax.set_title("(d) Heliocentric Distance Distributions")
    ax.legend(frameon=True, facecolor="white", framealpha=0.88)

    ax = axes[1, 1]
    labels = [
        "Lorimer\nEq. (B.4)\nprint/exact",
        "GC Gauss\nEq. (B.5)\nprint/quot",
        "GC 1-sided\nrecovered\n/quoted",
        "Sph. Bulge\nEq. (B.7)\nprint/exact",
        "Boxy Bulge\nEq. (B.8)\nquot/exact",
    ]
    ratios = [
        float(data["norm_n0_lor_printed_b4"] / data["norm_n0_lor_exact_inf"]),
        float(data["norm_n0_gc_printed"] / data["norm_n0_gc_quoted"]),
        float(data["norm_n0_gc_norm_onesided"] / data["norm_n0_gc_quoted"]),
        float(data["norm_n0_sph_printed"] / data["norm_n0_sph_exact"]),
        float(data["norm_n0_bb_quoted"] / data["norm_n0_bb_exact"]),
    ]
    colors = ["#c53030", "#c53030", "#2f855a", "#c53030", "#d69e2e"]
    x_pos = np.arange(len(labels))
    bars = ax.bar(x_pos, ratios, color=colors, edgecolor="black", lw=0.8, alpha=0.85)
    ax.axhline(1.0, color="k", ls="--", lw=1.3, label="Exact agreement (= 1.0)")
    for b, val in zip(bars, ratios):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            val + 0.06,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(0, 2.45)
    ax.set_ylabel(r"Normalization ratio ($N_0^{\mathrm{paper}} / N_0^{\mathrm{ref}}$)")
    ax.set_title("(e) Appendix B Normalization Audit")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.88)

    ax = axes[1, 2]
    b_labels = ["Infinite\ndomain", "R<=20 kpc\n|z|<=2 kpc", "R<=12 kpc\n|z|<=4 kpc"]
    lor_fracs = [
        1.0,
        float(data["norm_v_lor_r20_z2"] / data["norm_v_lor_exact_inf"]),
        float(data["norm_v_lor_r12_z4"] / data["norm_v_lor_exact_inf"]),
    ]
    bb_fracs = [
        1.0,
        float(data["norm_v_bb_r20_z2"] / data["norm_v_bb_exact"]),
        float(data["norm_v_bb_r12_z4"] / data["norm_v_bb_exact"]),
    ]
    xp = np.arange(len(b_labels))
    w = 0.34
    ax.bar(
        xp - w / 2, lor_fracs, width=w, color="#2b6cb0", edgecolor="k", lw=0.7, label="Lorimer disc"
    )
    ax.bar(
        xp + w / 2, bb_fracs, width=w, color="#dd6b20", edgecolor="k", lw=0.7, label="Boxy bulge"
    )
    ax.axhline(
        10000.0 / 7420.0 / float(data["norm_v_bb_exact"]),
        color="#c53030",
        ls=":",
        lw=1.4,
        label="Boxy bulge V implied by 7420",
    )
    ax.set_xticks(xp)
    ax.set_xticklabels(b_labels, fontsize=8.5)
    ax.set_ylim(0.90, 1.02)
    ax.set_ylabel(r"Contained volume fraction $V_{\mathrm{cut}} / V_\infty$")
    ax.set_title("(f) Finite-Boundary Truncation Effect")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.88)

    fig.suptitle(
        "Galactic qBHXB Spatial Populations & Appendix B Normalization Audit "
        "(Kantzas & Calore 2024)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(fig_dir / "fig1_galactic_population_normalizations.png", dpi=200)
    plt.close(fig)


def plot_fig2_a0620_sed(data: np.lib.npyio.NpzFile, fig_dir: Path) -> None:
    """Figure 2: A0620-00 semi-analytic SED surrogates vs Fig. 2 vector curves & energetics."""
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), constrained_layout=True)
    nu = data["nu_hz"]
    bh_ref = _load_curves(REF_DIR / "fig2_a0620_bhjet_sed.csv", ("component",))
    ml_ref = _load_curves(REF_DIR / "fig2_a0620_mljet_sed.csv", ("component",))
    sens_ref = _load_curves(REF_DIR / "fig6_fig8_sensitivities.csv", ("instrument",))

    # Panel A: BHJet surrogate vs published Fig. 2
    ax = axes[0, 0]
    ax.loglog(
        nu,
        data["a0620_bhjet_syn_jet"],
        color="#1b5e20",
        lw=2.0,
        label="Surrogate Syn ($z>z_{\\rm diss}$)",
    )
    ax.loglog(
        nu,
        data["a0620_bhjet_syn_base"],
        color="#4caf50",
        ls="-.",
        lw=1.4,
        label="Surrogate Syn base",
    )
    ax.loglog(
        nu,
        data["a0620_bhjet_ic_base"] + data["a0620_bhjet_ic_jet"],
        color="#1e40af",
        ls=":",
        lw=1.5,
        label="Surrogate IC",
    )
    ax.loglog(
        nu,
        data["a0620_bhjet_pp_gamma"],
        color="#9b2c2c",
        lw=2.0,
        label=r"Surrogate $pp\to\pi^0\to2\gamma$",
    )
    for comp, col, ls, lbl in [
        ("syn_jet", "black", "--", "Published Fig. 2 Syn jet"),
        ("pp_pi0", "#e53e3e", "--", r"Published Fig. 2 $pp\to\pi^0$"),
    ]:
        if (comp,) in bh_ref:
            ax.loglog(*bh_ref[(comp,)], color=col, ls=ls, lw=1.4, alpha=0.85, label=lbl)
    if ("fermi_lat_sens",) in bh_ref:
        ax.loglog(
            *bh_ref[("fermi_lat_sens",)], color="#6b46c1", lw=1.3, label="Fermi-LAT sens. (Fig. 2)"
        )
    if ("CTAO_South",) in sens_ref:
        ax.loglog(
            *sens_ref[("CTAO_South",)], color="#00838f", lw=1.5, label="CTAO-S sens. (Fig. 8)"
        )
    if ("INTEGRAL_SPI",) in sens_ref:
        ax.loglog(*sens_ref[("INTEGRAL_SPI",)], color="#d97706", lw=1.5, label="SPI sens. (Fig. 6)")
    ax.set_xlim(1e7, 3e28)
    ax.set_ylim(1e-23, 1e-6)
    ax.set_xlabel("Frequency $\\nu$ (Hz)")
    ax.set_ylabel(r"$\nu F_\nu$ ($\mathrm{erg\,s^{-1}\,cm^{-2}}$)")
    ax.set_title("(a) A0620-00 BHJet: Semi-Analytic Surrogate vs Fig. 2")
    ax.legend(
        ncol=2, loc="upper left", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.90
    )

    # Panel B: MLJet surrogate vs published Fig. 2
    ax = axes[0, 1]
    ax.loglog(
        nu,
        data["a0620_mljet_syn_jet"],
        color="#1b5e20",
        lw=2.0,
        label="Surrogate Syn ($z>z_{\\rm diss}$)",
    )
    ax.loglog(
        nu,
        data["a0620_mljet_syn_base"],
        color="#4caf50",
        ls="-.",
        lw=1.4,
        label="Surrogate Syn base",
    )
    ax.loglog(
        nu,
        data["a0620_mljet_ic_base"] + data["a0620_mljet_ic_jet"],
        color="#1e40af",
        ls=":",
        lw=1.6,
        label="Surrogate IC (pair-rich)",
    )
    ax.loglog(
        nu,
        data["a0620_mljet_pp_gamma"],
        color="#9b2c2c",
        lw=2.0,
        label=r"Surrogate $pp\to\pi^0$ ($\eta_e=190$)",
    )
    for comp, col, ls, lbl in [
        ("syn_jet", "black", "--", "Published Fig. 2 Syn jet"),
        ("ic_jet", "#2563eb", "--", "Published Fig. 2 IC jet"),
        ("pp_pi0", "#e53e3e", "--", r"Published Fig. 2 $pp\to\pi^0$"),
    ]:
        if (comp,) in ml_ref:
            ax.loglog(*ml_ref[(comp,)], color=col, ls=ls, lw=1.4, alpha=0.85, label=lbl)
    ax.set_xlim(1e7, 3e28)
    ax.set_ylim(1e-23, 1e-6)
    ax.set_xlabel("Frequency $\\nu$ (Hz)")
    ax.set_ylabel(r"$\nu F_\nu$ ($\mathrm{erg\,s^{-1}\,cm^{-2}}$)")
    ax.set_title(r"(b) A0620-00 MLJet ($\eta_e=190$): Surrogate vs Fig. 2")
    ax.legend(
        ncol=2, loc="upper left", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.90
    )

    # Panel C: Hadronic gamma-ray & approximate neutrino channels (mask zeros cleanly)
    ax = axes[1, 0]
    e_gev = (H_PLANCK_ERG_S * nu) / GEV_TO_ERG
    m_bh = (e_gev >= 0.1) & (e_gev <= 3e4) & (data["a0620_bhjet_pp_gamma"] > 1e-24)
    m_nu = (e_gev >= 0.1) & (e_gev <= 3e4) & (data["a0620_bhjet_pp_nu"] > 1e-24)
    m_ml = (e_gev >= 0.1) & (e_gev <= 3e4) & (data["a0620_mljet_pp_gamma"] > 1e-24)
    ax.loglog(
        e_gev[m_bh],
        data["a0620_bhjet_pp_gamma"][m_bh],
        color="#9b2c2c",
        lw=2.1,
        label=r"BHJet $pp\to\pi^0\to2\gamma$ (surrogate)",
    )
    ax.loglog(
        e_gev[m_nu],
        data["a0620_bhjet_pp_nu"][m_nu],
        color="#2b6cb0",
        ls="-.",
        lw=1.9,
        label=r"BHJet approx. all-flavour $\nu$",
    )
    ax.loglog(
        e_gev[m_ml],
        data["a0620_mljet_pp_gamma"][m_ml],
        color="#dd6b20",
        lw=1.9,
        label=r"MLJet $pp\to\pi^0\to2\gamma$ (surrogate)",
    )
    if ("pp_pi0",) in bh_ref:
        ref_e = (H_PLANCK_ERG_S * bh_ref[("pp_pi0",)][0]) / GEV_TO_ERG
        ax.loglog(
            ref_e,
            bh_ref[("pp_pi0",)][1],
            "k--",
            lw=1.5,
            label=r"Published Fig. 2 BHJet $pp\to\pi^0$",
        )
    if ("pp_pi0",) in ml_ref:
        ref_e_m = (H_PLANCK_ERG_S * ml_ref[("pp_pi0",)][0]) / GEV_TO_ERG
        ax.loglog(
            ref_e_m,
            ml_ref[("pp_pi0",)][1],
            color="#744210",
            ls=":",
            lw=1.6,
            label=r"Published Fig. 2 MLJet $pp\to\pi^0$",
        )
    ax.set_xlim(0.1, 3e4)
    ax.set_ylim(1e-23, 3e-16)
    ax.set_xlabel("Particle energy $E$ (GeV)")
    ax.set_ylabel(r"$E^2 d\Phi/dE$ ($\mathrm{erg\,s^{-1}\,cm^{-2}}$)")
    ax.set_title("(c) Hadronic Gamma-Ray & Neutrino Channels (A0620-00)")
    ax.legend(loc="lower left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.90)
    if ("pp_pi0",) in bh_ref and ("pp_pi0",) in ml_ref:
        bh_e_ref = (H_PLANCK_ERG_S * bh_ref[("pp_pi0",)][0]) / GEV_TO_ERG
        ml_e_ref = (H_PLANCK_ERG_S * ml_ref[("pp_pi0",)][0]) / GEV_TO_ERG
        r_bh_10 = float(np.interp(10.0, e_gev, data["a0620_bhjet_pp_gamma"])) / float(
            np.interp(10.0, bh_e_ref, bh_ref[("pp_pi0",)][1])
        )
        r_bh_1t = float(np.interp(1e3, e_gev, data["a0620_bhjet_pp_gamma"])) / float(
            np.interp(1e3, bh_e_ref, bh_ref[("pp_pi0",)][1])
        )
        r_ml_10 = float(np.interp(10.0, e_gev, data["a0620_mljet_pp_gamma"])) / float(
            np.interp(10.0, ml_e_ref, ml_ref[("pp_pi0",)][1])
        )
        ax.text(
            0.97,
            0.96,
            (
                "Surrogate / Fig. 2:\n"
                f"BHJet 10 GeV: {r_bh_10:.2f}x\n"
                f"BHJet 1 TeV:  {r_bh_1t:.2f}x\n"
                f"MLJet 10 GeV: {r_ml_10:.2f}x"
            ),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.3,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#fffbeb", edgecolor="#cbd5e0"),
        )

    # Panel D: Table 1 vs Table 2 energetics closure bar chart
    ax = axes[1, 1]
    x_m = np.arange(2)
    w = 0.24
    p_jet_vals = [float(data["a0620_bhjet_p_jet_erg_s"]), float(data["a0620_mljet_p_jet_erg_s"])]
    p_e_vals = [1.70e34, 1.10e34]
    p_p_vals = [3.10e35, 4.0e33]
    b1 = ax.bar(
        x_m - w,
        p_jet_vals,
        width=w,
        color="#2b6cb0",
        edgecolor="k",
        lw=0.8,
        label=r"Table 1 $P_{\rm jet}$",
    )
    b2 = ax.bar(
        x_m, p_e_vals, width=w, color="#2f855a", edgecolor="k", lw=0.8, label=r"Table 2 $P_e$"
    )
    b3 = ax.bar(
        x_m + w, p_p_vals, width=w, color="#c53030", edgecolor="k", lw=0.8, label=r"Table 2 $P_p$"
    )
    ax.axhline(
        8.9e34, color="#6b46c1", ls="--", lw=1.5, label=r"Appendix B $P_p = 8.9\times 10^{34}$"
    )
    ax.set_yscale("log")
    ax.set_ylim(1e33, 2e36)
    ax.set_xticks(x_m)
    ax.set_xticklabels(
        [
            f"BHJet\n$(P_p+P_e)/P_{{\\rm jet}} = {float(data['a0620_bhjet_p_tot_over_pjet']):.2f}$",
            f"MLJet\n$(P_p+P_e)/P_{{\\rm jet}} = {float(data['a0620_mljet_p_tot_over_pjet']):.2f}$",
        ]
    )
    for bars in (b1, b2, b3):
        for b in bars:
            val = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                val * 1.12,
                f"{val:.1e}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax.set_ylabel(r"Power ($\mathrm{erg\,s^{-1}}$)")
    ax.set_title("(d) A0620-00 Energetics Audit (Table 1 vs Table 2)")
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.88)

    fig.suptitle(
        "A0620-00 Quiescent Jet Semi-Analytic Surrogate vs Published Fig. 2 & Energetics Audit",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(fig_dir / "fig2_a0620_jet_energetics_sed.png", dpi=200)
    plt.close(fig)


def plot_fig3_diffuse(data: np.lib.npyio.NpzFile, fig_dir: Path) -> None:
    """Figure 3: Multi-messenger Galactic diffuse contribution across keV to 100 TeV."""
    fig, axes = plt.subplots(2, 3, figsize=(14.8, 8.6), constrained_layout=True)
    nu = data["nu_hz"]

    obs = _load_curves(REF_DIR / "observed_diffuse_data.csv", ("instrument", "region"))
    ref_nu = _load_curves(REF_DIR / "fig5_nustar_curves.csv", ("model", "component"))
    ref_in = _load_curves(REF_DIR / "fig6_integral_curves.csv", ("model", "component"))
    ref_fe = _load_curves(REF_DIR / "fig7_fermi_centre_curves.csv", ("model", "component"))
    ref_tv = _load_curves(REF_DIR / "fig8_tev_curves.csv", ("instrument", "component"))
    sens = _load_curves(REF_DIR / "fig6_fig8_sensitivities.csv", ("instrument",))

    # Panel A: NuSTAR
    ax = axes[0, 0]
    m = (nu >= 8e17) & (nu <= 7e18)
    ax.fill_between(
        nu[m],
        data["roi_bhjet_total_l_uni_nustar"][m],
        data["roi_bhjet_total_u_uni_nustar"][m],
        color="#2b6cb0",
        alpha=0.25,
        label="Surrogate BHJet (uniform, L–U)",
    )
    ax.loglog(
        nu[m],
        data["roi_bhjet_total_u_iso_nustar"][m],
        color="#2f855a",
        ls="-.",
        lw=1.7,
        label="Surrogate BHJet (isotropic U)",
    )
    ax.loglog(*ref_nu[("BHJet", "total_upper")], "k-", lw=1.5, label="Published Fig. 5 upper")
    ax.loglog(*ref_nu[("BHJet", "total_lower")], "k--", lw=1.2, label="Published Fig. 5 lower")
    ax.loglog(
        *obs[("NuSTAR", "gc_1_to_3_deg")],
        ".",
        ms=3.5,
        color="#dd6b20",
        label="NuSTAR diffuse (Perez+2019)",
    )
    ax.set_xlim(9e17, 6.5e18)
    ax.set_ylim(2e-12, 2e-8)
    ax.set_xlabel("Frequency $\\nu$ (Hz)")
    ax.set_ylabel(r"$\nu F_\nu$ ($\mathrm{erg\,s^{-1}\,cm^{-2}}$)")
    ax.set_title(r"(a) NuSTAR ($1^\circ \leq |l|,|b| \leq 3^\circ$)")
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.88)

    # Panel B: INTEGRAL/SPI
    ax = axes[0, 1]
    m = (nu >= 9e18) & (nu <= 2.5e21)
    ax.fill_between(
        nu[m],
        data["roi_bhjet_total_l_uni_integral"][m],
        data["roi_bhjet_total_u_uni_integral"][m],
        color="#2b6cb0",
        alpha=0.25,
        label="Surrogate BHJet (uniform, L–U)",
    )
    ax.loglog(
        nu[m],
        data["roi_bhjet_total_u_iso_integral"][m],
        color="#2f855a",
        ls="-.",
        lw=1.7,
        label="Surrogate BHJet (isotropic U)",
    )
    ax.loglog(*ref_in[("BHJet", "total_upper")], "k-", lw=1.5, label="Published Fig. 6 upper")
    ax.loglog(*ref_in[("BHJet", "total_lower")], "k--", lw=1.2, label="Published Fig. 6 lower")
    ax.loglog(
        *obs[("INTEGRAL_SPI", "abs_l_b_le_47.5")],
        "o",
        ms=3.5,
        color="#dd6b20",
        label="INTEGRAL diffuse",
    )
    ax.loglog(
        *sens[("INTEGRAL_SPI",)], color="#b7791f", ls=":", lw=1.6, label="SPI point-source sens."
    )
    ax.set_xlim(9e18, 2.5e21)
    ax.set_ylim(1e-11, 2e-7)
    ax.set_xlabel("Frequency $\\nu$ (Hz)")
    ax.set_ylabel(r"$\nu F_\nu$ ($\mathrm{erg\,s^{-1}\,cm^{-2}}$)")
    ax.set_title(r"(b) INTEGRAL/SPI ($|l|,|b| \leq 47.5^\circ$)")
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.88)

    # Panel C: Fermi-LAT Centre
    ax = axes[0, 2]
    m = (nu >= 4e22) & (nu <= 5e25)
    ax.fill_between(
        nu[m],
        data["roi_bhjet_total_l_uni_fermi_centre"][m],
        data["roi_bhjet_total_u_uni_fermi_centre"][m],
        color="#2b6cb0",
        alpha=0.25,
        label="Surrogate BHJet (uniform, L–U)",
    )
    ax.loglog(
        nu[m],
        data["roi_mljet_total_u_uni_fermi_centre"][m],
        color="#805ad5",
        ls=":",
        lw=1.7,
        label="Surrogate MLJet upper",
    )
    ax.loglog(*ref_fe[("BHJet", "total_upper")], "k-", lw=1.5, label="Published Fig. 7 BHJet U")
    ax.loglog(
        *obs[("Fermi_LAT", "centre_l80_b8")],
        "s",
        ms=3.5,
        color="#2f855a",
        label="Fermi-LAT diffuse",
    )
    ax.set_xlim(4e22, 4e25)
    ax.set_ylim(1e-15, 3e-7)
    ax.set_xlabel("Frequency $\\nu$ (Hz)")
    ax.set_ylabel(r"$\nu F_\nu$ ($\mathrm{erg\,s^{-1}\,cm^{-2}}$)")
    ax.set_title(r"(c) Fermi-LAT ($|l|\leq 80^\circ, |b|\leq 8^\circ$)")
    ax.legend(loc="lower right", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.88)

    # Panel D: TeV (H.E.S.S., HAWC inner & LHAASO inner) with top-right legend clear of curves
    ax = axes[1, 0]
    m = (nu >= 3e25) & (nu <= 3e28)
    ax.fill_between(
        nu[m],
        data["roi_bhjet_total_l_uni_hess"][m],
        data["roi_bhjet_total_u_uni_hess"][m],
        color="#00838f",
        alpha=0.25,
        label="Surrogate H.E.S.S. (L–U)",
    )
    ax.loglog(
        nu[m],
        data["roi_bhjet_total_u_uni_hawc_inner"][m],
        color="#9b2c2c",
        lw=1.6,
        label="Surrogate HAWC inner U",
    )
    ax.loglog(
        nu[m],
        data["roi_bhjet_total_u_uni_lhaaso_inner"][m],
        color="#6b46c1",
        ls="-.",
        lw=1.6,
        label="Surrogate LHAASO inner U",
    )
    ax.loglog(*ref_tv[("HESS", "total_upper")], "k-", lw=1.3, label="Published H.E.S.S. U")
    ax.loglog(
        *ref_tv[("HAWC", "inner_upper")],
        color="#9b2c2c",
        ls="--",
        lw=1.3,
        label="Published HAWC in U",
    )
    ax.loglog(
        *ref_tv[("LHAASO", "inner_upper")],
        color="#6b46c1",
        ls=":",
        lw=1.4,
        label="Published LHAASO in U",
    )
    ax.loglog(*obs[("HESS", "gc_l1_b5")], "o", ms=3.0, color="#00838f", label="H.E.S.S. diffuse")
    ax.loglog(
        data["nu_hawc_hz"],
        data["hawc_diff_inner"],
        color="#c53030",
        ls=":",
        lw=1.6,
        label="HAWC analytic diffuse",
    )
    ax.set_xlim(3e25, 3e28)
    ax.set_ylim(1e-15, 2e-9)
    ax.set_xlabel("Frequency $\\nu$ (Hz)")
    ax.set_ylabel(r"$\nu F_\nu$ ($\mathrm{erg\,s^{-1}\,cm^{-2}}$)")
    ax.set_title("(d) TeV Diffuse: H.E.S.S., HAWC & LHAASO Inner")
    ax.legend(
        ncol=2, loc="upper right", fontsize=6.6, frameon=True, facecolor="white", framealpha=0.90
    )

    # Panel E: IceCube Galactic diffuse neutrinos (corrected isotropic disc + isotropic bulge)
    ax = axes[1, 1]
    e_nu = data["e_nu_tev"]
    ax.fill_between(
        e_nu,
        data["nu_total_lower"],
        data["nu_total_upper"],
        color="#2b6cb0",
        alpha=0.28,
        label="Surrogate BHJet (uniform, L–U)",
    )
    ax.loglog(
        e_nu,
        data["nu_total_upper_iso"],
        color="#2f855a",
        ls="-.",
        lw=1.8,
        label="Surrogate BHJet (isotropic U)",
    )
    ax.loglog(
        e_nu, data["nu_bulge_iso"], color="#718096", ls="--", lw=1.3, label="Boxy bulge (isotropic)"
    )
    ax.loglog(
        e_nu,
        data["icecube_pi0"],
        color="#1d4ed8",
        lw=1.8,
        label=r"IceCube $\pi^0$ (all-flav, $3\times$)",
    )
    ax.loglog(
        e_nu,
        data["icecube_kra5"],
        color="#dd6b20",
        lw=1.8,
        label=r"IceCube $\mathrm{KRA}_\gamma^5$ (approx. all-flav)",
    )
    ax.loglog(
        e_nu,
        data["icecube_kra50"],
        color="#2f855a",
        ls=":",
        lw=1.8,
        label=r"IceCube $\mathrm{KRA}_\gamma^{50}$ (approx. all-flav)",
    )
    ax.set_xlim(0.5, 100.0)
    ax.set_ylim(1e-15, 1e-8)
    ax.set_xlabel(r"Neutrino energy $E_\nu$ (TeV)")
    ax.set_ylabel(r"$E_\nu^2 dN/dE_\nu$ ($\mathrm{erg\,s^{-1}\,cm^{-2}}$)")
    ax.set_title("(e) Galactic Diffuse Neutrinos vs IceCube (2023)")
    ax.legend(loc="lower right", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.90)

    # Panel F: Broadband diffuse budget overview (exact IceCube pi0 all-flavour denominator)
    ax = axes[1, 2]
    bands = [
        "NuSTAR\n10 keV",
        "INTEGRAL\n100 keV",
        "Fermi\n10 GeV",
        "H.E.S.S.\n1 TeV",
        "HAWC in\n3 TeV",
        "IceCube\n1 TeV\n" + r"(vs $\pi^0$)",
    ]
    f_pts = [
        10.0e3 * EV_TO_ERG / H_PLANCK_ERG_S,
        100.0e3 * EV_TO_ERG / H_PLANCK_ERG_S,
        10.0 * GEV_TO_ERG / H_PLANCK_ERG_S,
        1.0 * TEV_TO_ERG / H_PLANCK_ERG_S,
        3.0 * TEV_TO_ERG / H_PLANCK_ERG_S,
    ]
    diff_vals = [
        float(np.interp(f_pts[0], *obs[("NuSTAR", "gc_1_to_3_deg")])),
        float(np.interp(f_pts[1], *obs[("INTEGRAL_SPI", "abs_l_b_le_47.5")])),
        float(np.interp(f_pts[2], *obs[("Fermi_LAT", "centre_l80_b8")])),
        float(np.interp(f_pts[3], *obs[("HESS", "gc_l1_b5")])),
        float(np.interp(f_pts[4], data["nu_hawc_hz"], data["hawc_diff_inner"])),
        float(np.interp(1.0, e_nu, data["icecube_pi0"])),
    ]
    our_uni = [
        float(np.interp(f_pts[0], nu, data["roi_bhjet_total_u_uni_nustar"])),
        float(np.interp(f_pts[1], nu, data["roi_bhjet_total_u_uni_integral"])),
        float(np.interp(f_pts[2], nu, data["roi_bhjet_total_u_uni_fermi_centre"])),
        float(np.interp(f_pts[3], nu, data["roi_bhjet_total_u_uni_hess"])),
        float(np.interp(f_pts[4], nu, data["roi_bhjet_total_u_uni_hawc_inner"])),
        float(np.interp(1.0, e_nu, data["nu_total_upper"])),
    ]
    our_iso = [
        float(np.interp(f_pts[0], nu, data["roi_bhjet_total_u_iso_nustar"])),
        float(np.interp(f_pts[1], nu, data["roi_bhjet_total_u_iso_integral"])),
        float(np.interp(f_pts[2], nu, data["roi_bhjet_total_u_iso_fermi_centre"])),
        float(np.interp(f_pts[3], nu, data["roi_bhjet_total_u_iso_hess"])),
        float(np.interp(f_pts[4], nu, data["roi_bhjet_total_u_iso_hawc_inner"])),
        float(np.interp(1.0, e_nu, data["nu_total_upper_iso"])),
    ]
    pct_uni = [100.0 * u / d for u, d in zip(our_uni, diff_vals)]
    pct_iso = [100.0 * i / d for i, d in zip(our_iso, diff_vals)]
    xp = np.arange(len(bands))
    w = 0.35
    ax.bar(
        xp - w / 2,
        pct_uni,
        width=w,
        color="#2b6cb0",
        edgecolor="k",
        lw=0.7,
        label="BHJet upper (uniform $\\theta$)",
    )
    ax.bar(
        xp + w / 2,
        pct_iso,
        width=w,
        color="#2f855a",
        edgecolor="k",
        lw=0.7,
        label="BHJet upper (isotropic $\\cos\\theta$)",
    )
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 2e2)
    ax.set_xticks(xp)
    ax.set_xticklabels(bands, fontsize=7.6)
    ax.set_ylabel("Contribution to Galactic diffuse (%)")
    ax.set_title("(f) Multi-Messenger Diffuse Budget Overview")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.88)

    fig.suptitle(
        "Multi-Messenger Galactic Diffuse Contribution of Quiescent BHXBs (keV to 100 TeV)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(fig_dir / "fig3_multimessenger_diffuse_emission.png", dpi=200)
    plt.close(fig)


def plot_fig4_detectability_and_cr(data: np.lib.npyio.NpzFile, fig_dir: Path) -> None:
    """Figure 4: Radio logN-logS, orientation bias, pooled CTAO detections & CR audit."""
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0), constrained_layout=True)

    # Panel A: 1.28 GHz cumulative source counts logN-logS
    ax = axes[0, 0]
    th = data["radio_thresh_cgs"]
    ax.fill_between(
        th,
        np.maximum(data["radio_n_lower_uni"], 0.5),
        np.maximum(data["radio_n_upper_uni"], 0.5),
        color="#2b6cb0",
        alpha=0.28,
        label="Uniform $\\theta$ (Lower–Upper disc)",
    )
    ax.loglog(
        th,
        np.maximum(data["radio_n_upper_uni"], 0.5),
        color="#1a365d",
        lw=2.0,
        label="Uniform $\\theta$ upper",
    )
    ax.loglog(
        th,
        np.maximum(data["radio_n_upper_iso"], 0.5),
        color="#2f855a",
        ls="-.",
        lw=2.0,
        label="Isotropic $\\cos\\theta$ upper",
    )
    f_10ujy = 10.0e-6 * 1.0e-23 * 1.28e9
    f_1ujy = 1.0e-6 * 1.0e-23 * 1.28e9
    ax.axvline(
        f_10ujy, color="#c53030", ls="--", lw=1.4, label=r"MeerKAT/VLA ($10\,\mu\mathrm{Jy}$)"
    )
    ax.axvline(f_1ujy, color="#6b46c1", ls=":", lw=1.4, label=r"SKA / ngVLA ($1\,\mu\mathrm{Jy}$)")
    ax.set_xlim(1e-21, 5e-18)
    ax.set_ylim(0.8, 2e5)
    ax.set_xlabel(r"1.28 GHz energy flux $\nu F_\nu$ ($\mathrm{erg\,s^{-1}\,cm^{-2}}$)")
    ax.set_ylabel(r"Cumulative source count $N(>\nu F_\nu)$")
    ax.set_title("(a) Radio 1.28 GHz Cumulative Source Counts (Surrogate)")
    ax.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.88)
    n10_u = int(round(float(data["n_radio_10ujy_upper_uni"])))
    n10_l = int(round(float(data["n_radio_10ujy_lower_uni"])))
    n10_i = int(round(float(data["n_radio_10ujy_upper_iso"])))
    ax.text(
        0.97,
        0.96,
        (
            r"Surrogate $N(>10\,\mu\mathrm{Jy})$:" + "\n"
            f"Uni upper: {n10_u:,}\n"
            f"Uni lower: {n10_l:,}\n"
            f"Iso upper: {n10_i:,}\n"
            "(Paper Fig. 9: ~few hundred)"
        ),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fffbeb", edgecolor="#cbd5e0"),
    )

    # Panel B: Orientation-prior Doppler moment & paired detection bias (with MC SE)
    ax = axes[0, 1]
    g_grid = data["orient_gamma_grid"]
    p17_ratio = float(data["orient_p_lt17_uni"] / data["orient_p_lt17_iso"])
    ax.plot(
        g_grid,
        data["orient_d3_uni"] / data["orient_d3_iso"],
        "o-",
        color="#2b6cb0",
        lw=2.0,
        label=(
            r"$\langle\delta^3\rangle_{\rm uni}/" r"\langle\delta^3\rangle_{\rm iso}$ (continuous)"
        ),
    )
    ax.plot(
        g_grid,
        data["orient_d4_uni"] / data["orient_d4_iso"],
        "s--",
        color="#c53030",
        lw=2.0,
        label=(
            r"$\langle\delta^4\rangle_{\rm uni}/" r"\langle\delta^4\rangle_{\rm iso}$ (moving blob)"
        ),
    )
    ax.axhline(
        p17_ratio,
        color="#2f855a",
        ls=":",
        lw=1.7,
        label=rf"$P_{{\rm uni}}(<17^\circ)/P_{{\rm iso}}(<17^\circ) = {p17_ratio:.2f}$",
    )
    n_runs = data["trial_spi_counts_uni"].size
    spi_u = float(np.mean(data["trial_spi_counts_uni"]))
    spi_u_se = float(np.std(data["trial_spi_counts_uni"], ddof=1) / np.sqrt(n_runs))
    spi_i = float(np.mean(data["trial_spi_counts_iso"]))
    spi_i_se = float(np.std(data["trial_spi_counts_iso"], ddof=1) / np.sqrt(n_runs))
    cta_u = float(np.mean(data["trial_ctao_g3_uni"]))
    cta_u_se = float(np.std(data["trial_ctao_g3_uni"], ddof=1) / np.sqrt(n_runs))
    cta_i = float(np.mean(data["trial_ctao_g3_iso"]))
    cta_i_se = float(np.std(data["trial_ctao_g3_iso"], ddof=1) / np.sqrt(n_runs))
    ax.text(
        0.38,
        0.06,
        (
            f"Paired MC ({n_runs} runs, mean ± SE):\n"
            f"SPI ($\\Gamma=1.8$): {spi_u:.2f}±{spi_u_se:.2f} vs {spi_i:.2f}±{spi_i_se:.2f}\n"
            f"CTAO ($\\Gamma=3$): {cta_u:.2f}±{cta_u_se:.2f} vs {cta_i:.2f}±{cta_i_se:.2f}"
        ),
        transform=ax.transAxes,
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7fafc", "edgecolor": "#cbd5e0"},
    )
    ax.set_xlabel(r"Bulk Lorentz factor $\Gamma$")
    ax.set_ylabel("Uniform / Isotropic Enhancement Factor")
    ax.set_title(r"(b) Orientation-Prior Bias: Uniform $\theta$ vs Isotropic $\cos\theta$")
    ax.legend(loc="upper left", fontsize=7.7, frameon=True, facecolor="white", framealpha=0.88)

    # Panel C: Pooled CTAO detections across all realizations + single-run sub-threshold background
    ax = axes[1, 0]
    p_d = data["trial_plane_dist_kpc"]
    p_th = data["trial_plane_theta_uni_deg"]
    p_rat = data["trial_plane_ratio_uni"]
    if p_d.size > 0:
        sc = ax.scatter(
            p_d,
            p_th,
            c=np.log10(np.maximum(p_rat, 1e-3)),
            cmap="viridis",
            s=18,
            alpha=0.75,
            edgecolors="none",
            label="Run-0 candidates ($\\mathcal{D} \\geq 0.05$)",
        )
        fig.colorbar(sc, ax=ax, label=r"$\log_{10}(\max_\nu S / S_{\rm CTAO})$", pad=0.02)
    det_d = data["trial_ctao_g3_det_dist_uni"]
    det_a = data["trial_ctao_g3_det_ang_uni"]
    if det_d.size > 0:
        ax.scatter(
            det_d,
            det_a,
            s=52,
            facecolors="none",
            edgecolors="#e53e3e",
            lw=1.5,
            label=f"Pooled detections ({det_d.size} across {n_runs} runs)",
        )
    ax.axvline(2.0, color="#c53030", ls="--", lw=1.3, label=r"Paper limit $d \lesssim 2$ kpc")
    ax.axhline(
        17.0, color="#6b46c1", ls=":", lw=1.4, label=r"Paper limit $\theta \lesssim 17^\circ$"
    )
    ax.set_xlim(0, 3.8)
    ax.set_ylim(0, 24)
    ax.set_xlabel("Heliocentric distance $d$ (kpc)")
    ax.set_ylabel(r"Viewing angle $\theta$ (deg)")
    ax.set_title(r"(c) CTAO Detectability Plane ($\Gamma=3$, Uniform $\theta$)")
    ax.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.90)

    # Panel D: Independent Galactic thin-disc CR proton fraction vs f_esc
    ax = axes[1, 1]
    f_esc = data["cr_f_esc_grid"]
    ax.loglog(
        f_esc,
        data["cr_frac_1tev_bhjet_vs_fesc"],
        color="#c53030",
        lw=2.1,
        label=r"Table 2 BHJet ($P_p=3.1\times 10^{35}$)",
    )
    ax.loglog(
        f_esc,
        data["cr_frac_1tev_appb_vs_fesc"],
        color="#2b6cb0",
        ls="--",
        lw=2.0,
        label=r"Appendix B ($P_p=8.9\times 10^{34}$)",
    )
    ax.loglog(
        f_esc,
        data["cr_frac_1tev_mljet_vs_fesc"],
        color="#2f855a",
        ls="-.",
        lw=2.0,
        label=r"Table 2 MLJet ($P_p=4.0\times 10^{33}$)",
    )
    ax.axhline(1e-10, color="black", ls=":", lw=1.8, label=r"Published claim ($< 10^{-10}$)")
    ax.axhline(
        1.0, color="#718096", ls="--", lw=1.0, alpha=0.7, label="100% of ref. local proton flux"
    )
    ax.set_xlim(1e-11, 1.0)
    ax.set_ylim(1e-13, 10.0)
    ax.set_xlabel(r"Mean CR escape fraction $\langle f_{\rm esc}\rangle$")
    ax.set_ylabel(r"$J_{p,\mathrm{qBHXB}}(1\,\mathrm{TeV}) / J_{p,\mathrm{obs}}(1\,\mathrm{TeV})$")
    ax.set_title("(d) Independent Thin-Disc CR Benchmark (vs Ref. Power Law)")
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.88)

    fig.suptitle(
        "Point-Source Detectability, Orientation-Prior Systematics & Galactic CR Budget Audit",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(fig_dir / "fig4_detectability_orientation_cr_budget.png", dpi=200)
    plt.close(fig)


def generate_figures(out_dir: Path) -> list[Path]:
    """Generate all four comparison figures directly under `out_dir`."""
    npz_path = out_dir / "results.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing {npz_path}; run main.py first.")
    out_dir.mkdir(parents=True, exist_ok=True)
    data = np.load(npz_path)

    plot_fig1_population(data, out_dir)
    plot_fig2_a0620_sed(data, out_dir)
    plot_fig3_diffuse(data, out_dir)
    plot_fig4_detectability_and_cr(data, out_dir)
    return sorted(out_dir.glob("fig*.png"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=SCRIPT_DIR / "outputs",
        help="Directory containing results.npz (default: outputs/).",
    )
    args = parser.parse_args()
    paths = generate_figures(args.out.resolve())
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
