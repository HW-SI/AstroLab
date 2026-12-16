"""Publication-grade figures for Kafexhiu et al. (2014) reproduction.

Generates 4 multi-panel PNG figures directly contrasting the clean-room numerical
reproduction (`outputs/results.npz`, `outputs/summary.json`) against digitized
published curves and MC points from the arXiv EPS figures (`reference/*.csv`):

    1. fig1_cross_sections_and_multiplicity.png  (Figs. 1-5 & 9 counterparts)
    2. fig2_differential_spectra_and_symmetry.png (Figs. 10-13 + 1 GeV PRD/arXiv + moments)
    3. fig3_nuclear_enhancement_and_boundaries.png (Fig. 14 + low-E divergence + boundary audit)
    4. fig4_astrophysical_sed_and_scaling.png     (Fig. 15 + Eq. 27 threshold + Table VIII cutoff)
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from astrolab.hadronic_pp import M_PI0_GEV, PP_MODEL_NAMES, pp_gamma_shape

HERE = pathlib.Path(__file__).resolve().parent
REF_DIR = HERE / "reference"

MODEL_COLORS = {
    "geant4": "#c92a2a",
    "pythia8": "#1c7ed6",
    "sibyll": "#2b8a3e",
    "qgsjet": "#7048e8",
}
MODEL_LABELS = {
    "geant4": "Geant 4.10.0",
    "pythia8": "Pythia 8.18",
    "sibyll": "SIBYLL 2.1",
    "qgsjet": "QGSJET-I",
}


def _configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": ":",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.dpi": 160,
        }
    )


def _load_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _plot_fig1(data: np.lib.npyio.NpzFile, summary: dict, out_dir: pathlib.Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), constrained_layout=True)

    tp = data["tp_grid"]
    sig_in = data["sig_inel_grid"]
    tp_low = data["tp_low"]
    t_th = summary["constants"]["tp_threshold_gev"]
    t_cross = summary["constants"]["near_threshold_sigma1pi_gt_inel_crossing_gev"]

    # (a) Total inelastic & inclusive pi0 cross-sections across 4 models
    ax = axes[0, 0]
    ax.loglog(
        tp, sig_in, color="#212529", lw=2.0, ls="--", label=r"$\sigma_{\mathrm{inel}}$ (Eq. 1)"
    )
    for m in PP_MODEL_NAMES:
        sp = data[f"sig_pi_{m}"]
        if m == "geant4":
            nat = tp <= 1.0e5
            ext = tp >= 1.0e5
            ax.loglog(tp[nat], sp[nat], color=MODEL_COLORS[m], lw=1.8, label=MODEL_LABELS[m])
            ax.loglog(
                tp[ext],
                sp[ext],
                color=MODEL_COLORS[m],
                lw=1.6,
                ls=":",
                label="Geant4 extrap. (>100 TeV)",
            )
        else:
            ax.loglog(tp, sp, color=MODEL_COLORS[m], lw=1.6, label=MODEL_LABELS[m])
    ax.axvline(100.0, color="#868e96", lw=0.9, ls=":")
    ax.set_xlim(0.27, 1.2e6)
    ax.set_ylim(1.0e-3, 3.0e3)
    ax.set_xlabel(r"$T_p$ [GeV]")
    ax.set_ylabel(r"Cross-section $\sigma$ [mb]")
    ax.set_title("(a) Total Inelastic & 4-Model Inclusive $\\pi^0$ Cross-Sections")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, ncol=2, fontsize=7.6)

    # (b) Near-threshold & low-energy resonance channels (Figs. 2-3 & 5a)
    ax = axes[0, 1]
    sig_1pi = data["sig_1pi_low"]
    sig_2pi = data["sig_2pi_low"]
    sig_in_low = data["sig_inel_low"]
    excl_sum = 2.0 * data["sig_excl_pp2pi0"] + data["sig_excl_xpippi0"]
    ax.loglog(
        tp_low,
        sig_in_low,
        color="#212529",
        lw=1.9,
        ls="--",
        label=r"$\sigma_{\mathrm{inel}}$ (Eq. 1)",
    )
    ax.loglog(tp_low, sig_1pi, color="#c92a2a", lw=1.8, label=r"$\sigma_{1\pi}$ (Eqs. 2–4)")
    pos2 = sig_2pi > 0
    ax.loglog(
        tp_low[pos2], sig_2pi[pos2], color="#1c7ed6", lw=1.8, label=r"$\sigma_{2\pi}$ (Eq. 5)"
    )
    pos_ex = (tp_low >= 0.70) & (excl_sum > 0)
    ax.loglog(
        tp_low[pos_ex],
        excl_sum[pos_ex],
        color="#0ca678",
        lw=1.4,
        ls=":",
        label=r"Fig. 3 excl. sum ($2\sigma_{2\pi^0}+\sigma_{\pi^+\pi^0}$)",
    )
    ax.axvspan(
        t_th,
        t_cross,
        color="#ff6b6b",
        alpha=0.22,
        label=rf"$\sigma_{{1\pi}}>\sigma_{{\mathrm{{inel}}}}$ ($T_p<{t_cross:.4f}$ GeV)",
    )
    ax.axvline(0.56, color="#868e96", lw=0.9, ls=":")
    ax.set_xlim(0.275, 2.05)
    ax.set_ylim(1.0e-5, 50.0)
    ax.set_xlabel(r"$T_p$ [GeV]")
    ax.set_ylabel(r"Cross-section $\sigma$ [mb]")
    ax.set_title("(b) Low-Energy Channels ($T_p \\leq 2$ GeV) & Threshold Crossing")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)

    # (c) Average pi0 multiplicity <n_pi0> across all 4 models (Fig. 4)
    ax = axes[1, 0]
    hi = tp >= 1.0
    for m in PP_MODEL_NAMES:
        mu = data[f"mult_{m}"]
        if m == "geant4":
            nat = (tp >= 1.0) & (tp <= 1.0e5)
            ext = tp >= 1.0e5
            ax.loglog(tp[nat], mu[nat], color=MODEL_COLORS[m], lw=1.9, label=MODEL_LABELS[m])
            ax.loglog(tp[ext], mu[ext], color=MODEL_COLORS[m], lw=1.6, ls=":")
        else:
            ax.loglog(tp[hi], mu[hi], color=MODEL_COLORS[m], lw=1.7, label=MODEL_LABELS[m])
    qgs_d_sp = summary["boundary_discontinuities"]["100.0_qgsjet"]["delta_sigma_pi_pct"]
    qgs_m_rat = (
        summary["high_energy_model_comparison"]["qgsjet"]["100+"]["mult"]
        / summary["high_energy_model_comparison"]["geant4"]["100+"]["mult"]
    )
    ax.annotate(
        f"QGSJET-I +{qgs_d_sp:.1f}% jump\nat 100 GeV ({qgs_m_rat:.2f}× G4)",
        xy=(100.0, summary["high_energy_model_comparison"]["qgsjet"]["100+"]["mult"]),
        xytext=(15.0, 9.5),
        fontsize=7.8,
        arrowprops={"arrowstyle": "->", "color": MODEL_COLORS["qgsjet"], "lw": 1.1},
        bbox={
            "boxstyle": "round,pad=0.25",
            "fc": "#f8f0fc",
            "ec": MODEL_COLORS["qgsjet"],
            "alpha": 0.9,
        },
    )
    ax.set_xlim(1.0, 1.2e6)
    ax.set_ylim(0.1, 35.0)
    ax.set_xlabel(r"$T_p$ [GeV]")
    ax.set_ylabel(r"Average $\pi^0$ multiplicity $\langle n_{\pi^0}\rangle$")
    ax.set_title("(c) Average $\\pi^0$ Multiplicity (Eqs. 6–7 & Table IV)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.0)

    # (d) Peak amplitude normalized by sigma_inel: A_max / sigma_inel (Fig. 9)
    ax = axes[1, 1]
    for m in PP_MODEL_NAMES:
        ratio = data[f"amax_{m}"][hi] / sig_in[hi]
        if m == "geant4":
            tp_h = tp[hi]
            nat = tp_h <= 1.0e5
            ext = tp_h >= 1.0e5
            ax.semilogx(
                tp_h[nat],
                ratio[nat],
                color=MODEL_COLORS[m],
                lw=1.9,
                label=f"{MODEL_LABELS[m]} (composite)",
            )
            ax.semilogx(tp_h[ext], ratio[ext], color=MODEL_COLORS[m], lw=1.6, ls=":")
            # Show Geant4 native branch below 2 GeV where it differs from experimental sigma_pi
            g4_nat_lo = (tp >= 1.0) & (tp <= 2.0)
            ax.semilogx(
                tp[g4_nat_lo],
                data["amax_g4_native"][g4_nat_lo] / sig_in[g4_nat_lo],
                color="#862e9c",
                lw=1.4,
                ls="--",
                label="Geant4 native (1–2 GeV)",
            )
        else:
            ax.semilogx(tp[hi], ratio, color=MODEL_COLORS[m], lw=1.7, label=MODEL_LABELS[m])
    qgs_d_am = summary["boundary_discontinuities"]["100.0_qgsjet"]["delta_amax_pct"]
    qgs_am_100 = (
        summary["high_energy_model_comparison"]["qgsjet"]["100+"]["amax_mb_per_gev"]
        / summary["cross_section_anchors"]["100"]["sigma_inel_mb"]
    )
    ax.annotate(
        f"QGSJET-I +{qgs_d_am:.1f}%\npeak jump",
        xy=(100.0, qgs_am_100),
        xytext=(300.0, 10.6),
        fontsize=7.8,
        arrowprops={"arrowstyle": "->", "color": MODEL_COLORS["qgsjet"], "lw": 1.1},
        bbox={
            "boxstyle": "round,pad=0.25",
            "fc": "#f8f0fc",
            "ec": MODEL_COLORS["qgsjet"],
            "alpha": 0.9,
        },
    )
    ax.set_xlim(1.0, 1.2e6)
    ax.set_ylim(1.2, 13.0)
    ax.set_xlabel(r"$T_p$ [GeV]")
    ax.set_ylabel(r"$A_{\max} / \sigma_{\mathrm{inel}}$ [GeV$^{-1}$]")
    ax.set_title(
        r"(d) Normalized $\gamma$-Ray Peak $A_{\max}/\sigma_{\mathrm{inel}}$ (Eq. 12, Tab. VII)"
    )
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.8)

    fig.savefig(out_dir / "fig1_cross_sections_and_multiplicity.png")
    plt.close(fig)


def _plot_fig2(data: np.lib.npyio.NpzFile, summary: dict, out_dir: pathlib.Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), constrained_layout=True)
    rows_sp = _load_csv(REF_DIR / "fig10_13_model_spectra_eps.csv")

    # (a) T_p = 1.0 GeV: PRD vs arXiv Table V branch vs Geant4Tp1GeV.eps
    ax = axes[0, 0]
    eg1 = data["eg_1gev"]
    ax.loglog(
        eg1,
        data["ds_1gev_prd"],
        color="#c92a2a",
        lw=2.0,
        label=r"This work: PRD Table V ($1\leq T_p\leq 4$)",
    )
    ax.loglog(
        eg1,
        data["ds_1gev_arxiv"],
        color="#e67700",
        lw=1.7,
        ls="--",
        label=r"arXiv v2 Table V ($T_p\leq 1$)",
    )
    mc1 = [
        (float(r["egamma_gev"]), float(r["dsigma_deg_mb_per_gev"]))
        for r in rows_sp
        if r["model"] == "geant4" and float(r["tp_gev"]) == 1.0 and r["series"] == "mc_points"
    ]
    fit1 = [
        (float(r["egamma_gev"]), float(r["dsigma_deg_mb_per_gev"]))
        for r in rows_sp
        if r["model"] == "geant4" and float(r["tp_gev"]) == 1.0 and r["series"] == "paper_fit_curve"
    ]
    ax.scatter(
        [p[0] for p in mc1[::2]],
        [p[1] for p in mc1[::2]],
        s=18,
        facecolors="none",
        edgecolors="#212529",
        lw=0.9,
        label="Paper Fig. 10 Geant4 MC (EPS)",
    )
    ax.loglog(
        [p[0] for p in fit1],
        [p[1] for p in fit1],
        color="#111111",
        lw=1.1,
        ls=":",
        label="Paper Fig. 10 red fit (EPS)",
    )
    ax.axvline(0.5 * M_PI0_GEV, color="#868e96", lw=0.9, ls="-.")
    ax.annotate(
        r"$m_{\pi^0}/2 = 67.5$ MeV",
        xy=(0.5 * M_PI0_GEV, 1.5),
        xytext=(0.082, 1.5),
        fontsize=7.8,
        color="#495057",
        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#ced4da", "alpha": 0.9},
    )
    ax.set_xlim(8.0e-3, 0.85)
    ax.set_ylim(1.0e-2, 90.0)
    ax.set_xlabel(r"$E_\gamma$ [GeV]")
    ax.set_ylabel(r"$d\sigma_\gamma / dE_\gamma$ [mb GeV$^{-1}$]")
    ax.set_title("(a) $T_p = 1.0$ GeV: PRD vs. arXiv Table V Audit (Fig. 10)")
    ax.legend(loc="lower center", frameon=True, framealpha=0.92, fontsize=7.5)

    # (b) T_p = 1 TeV across all 4 models overlaid on digitized Fig. 10-13 EPS MC points
    ax = axes[0, 1]
    eg1t = data["eg_1tev"]
    # Offset vertically by powers of 10 so all 4 models + EPS MC overlays are crystal clear
    offsets = {"geant4": 1.0, "pythia8": 10.0, "sibyll": 100.0, "qgsjet": 1000.0}
    for m in PP_MODEL_NAMES:
        fac = offsets[m]
        ds = data[f"ds_1tev_{m}"]
        tag = (
            f"{MODEL_LABELS[m]}"
            if fac == 1.0
            else f"{MODEL_LABELS[m]} ($\\times 10^{{{int(np.log10(fac))}}}$)"
        )
        ax.loglog(eg1t, ds * fac, color=MODEL_COLORS[m], lw=1.8, label=tag)
        mc_m = [
            (float(r["egamma_gev"]), float(r["dsigma_deg_mb_per_gev"]))
            for r in rows_sp
            if r["model"] == m and float(r["tp_gev"]) == 1000.0 and r["series"] == "mc_points"
        ]
        ax.scatter(
            [p[0] for p in mc_m[::4]],
            [p[1] * fac for p in mc_m[::4]],
            s=14,
            facecolors="none",
            edgecolors=MODEL_COLORS[m],
            lw=0.8,
            alpha=0.85,
        )
    ax.axvline(0.5 * M_PI0_GEV, color="#868e96", lw=0.9, ls="-.")
    ax.set_xlim(1.0e-2, 1.2e3)
    ax.set_ylim(1.0e-5, 1.0e6)
    ax.set_xlabel(r"$E_\gamma$ [GeV]")
    ax.set_ylabel(r"$d\sigma_\gamma/dE_\gamma \times$ offset [mb GeV$^{-1}$]")
    ax.set_title("(b) $T_p = 1$ TeV: 4-Model Curves vs. Paper MC Points (Figs. 10–13)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.6)

    # (c) Shape residuals F_calc / F_EPS - 1 at 1 TeV across all 4 models
    ax = axes[1, 0]
    for m in PP_MODEL_NAMES:
        fit_m = [
            (float(r["egamma_gev"]), float(r["dsigma_deg_mb_per_gev"]))
            for r in rows_sp
            if r["model"] == m and float(r["tp_gev"]) == 1000.0 and r["series"] == "paper_fit_curve"
        ]
        eg_r = np.array([p[0] for p in fit_m])
        ds_r = np.array([p[1] for p in fit_m])
        mid = (eg_r >= 0.02) & (eg_r <= 300.0)
        f_calc = pp_gamma_shape(1.0e3, eg_r[mid], model=m)
        f_eps = ds_r[mid] / float(np.max(ds_r))
        rel_pct = 100.0 * (f_calc / f_eps - 1.0)
        ax.semilogx(
            eg_r[mid],
            rel_pct,
            color=MODEL_COLORS[m],
            lw=1.5,
            label=f"{MODEL_LABELS[m]} (med {np.median(np.abs(rel_pct)):.2f}%)",
        )
    ax.axhline(0.0, color="#212529", lw=1.0, ls="--")
    ax.axhspan(-1.0, 1.0, color="#dee2e6", alpha=0.45, label="±1% shape band")
    ax.set_xlim(1.8e-2, 350.0)
    ax.set_ylim(-4.5, 4.5)
    ax.set_xlabel(r"$E_\gamma$ [GeV]")
    ax.set_ylabel(r"$(F_{\mathrm{calc}}/F_{\mathrm{EPS}} - 1)$ [%]")
    ax.set_title("(c) 1 TeV Normalized Shape Residuals vs. Digitized EPS Fits")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.5, ncol=2)

    # (d) Photon-number ratio R_N = M_0 / (2 sigma_pi) & inelasticity K_gamma
    ax = axes[1, 1]
    mtps = data["moment_tps"][1:]  # exclude 0.28 GeV (K_gamma = 31) from linear axis, annotate it!
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    for m in PP_MODEL_NAMES:
        rn = data[f"r_num_{m}"][1:]
        kg = data[f"k_gam_{m}"][1:]
        ax.semilogx(
            mtps, rn, color=MODEL_COLORS[m], lw=1.7, marker="o", ms=3.5, label=MODEL_LABELS[m]
        )
        ax2.semilogx(
            mtps, kg, color=MODEL_COLORS[m], lw=1.2, ls="--", marker="s", ms=2.8, alpha=0.75
        )
    ax.axhline(1.0, color="#212529", lw=1.0, ls=":")
    ax.set_xlim(0.28, 1.4e6)
    ax.set_ylim(0.85, 1.32)
    ax2.set_ylim(0.0, 0.30)
    ax.set_xlabel(r"$T_p$ [GeV]")
    ax.set_ylabel(r"Photon-number ratio $R_N = M_0 / (2\sigma_\pi)$ (solid)")
    ax2.set_ylabel(
        r"Photon inelasticity $K_\gamma = M_1 / (T_p\sigma_{\mathrm{inel}})$ (dashed)",
        color="#495057",
    )
    ax.set_title(r"(d) Empirical Moment Audit: $R_N$ & $K_\gamma$ ($T_p \geq 0.3$ GeV)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6, ncol=2)
    rn_028 = summary["moments_ledger"]["models"]["geant4"]["r_number"][0]
    kg_028 = summary["moments_ledger"]["models"]["geant4"]["k_gamma"][0]
    ax.text(
        0.98,
        0.04,
        f"Note: at $T_p=0.28$ GeV,\n$R_N={rn_028:.2f}$, $K_\\gamma={kg_028:.1f}$ (off-scale)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.4,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#fff5f5", "ec": "#e03131", "alpha": 0.9},
    )

    fig.savefig(out_dir / "fig2_differential_spectra_and_symmetry.png")
    plt.close(fig)


def _plot_fig3(data: np.lib.npyio.NpzFile, summary: dict, out_dir: pathlib.Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), constrained_layout=True)
    rows_nuc = _load_csv(REF_DIR / "fig14_nuclear_enhancement_eps.csv")

    # (a) Fig. 14 direct overlay: Sihver with/without G vs digitized EPS Sihver/Letaw/Tripathi
    ax = axes[0, 0]
    tp_n = data["tp_nuc"]
    ax.semilogx(
        tp_n,
        data["eps_with_g"],
        color="#c92a2a",
        lw=2.2,
        label=r"This work: Sihver (with $\mathcal{G}$)",
    )
    ax.semilogx(
        tp_n,
        data["eps_no_g"],
        color="#c92a2a",
        lw=1.7,
        ls="--",
        label=r"This work: Sihver ($\mathcal{G}=1$)",
    )

    def _get_nuc(name: str) -> tuple[np.ndarray, np.ndarray]:
        pts = [
            (float(r["tp_gev_per_n"]), float(r["epsilon"])) for r in rows_nuc if r["curve"] == name
        ]
        return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])

    x_sg, y_sg = _get_nuc("sihver_with_G")
    x_s0, y_s0 = _get_nuc("sihver_no_G")
    x_lg, y_lg = _get_nuc("letaw_with_G")
    x_tg, y_tg = _get_nuc("tripathi_with_G")
    ax.scatter(
        x_sg[::6],
        y_sg[::6],
        s=18,
        facecolors="none",
        edgecolors="#212529",
        lw=0.9,
        zorder=5,
        label="Paper Fig. 14 Sihver (EPS)",
    )
    ax.scatter(
        x_s0[::6],
        y_s0[::6],
        s=14,
        marker="x",
        color="#495057",
        lw=0.9,
        zorder=5,
        label=r"Paper Fig. 14 Sihver ($\mathcal{G}=1$, EPS)",
    )
    ax.semilogx(
        x_lg,
        y_lg,
        color="#2b8a3e",
        lw=1.3,
        ls="-.",
        alpha=0.85,
        label="Paper Fig. 14 Letaw 1983 (EPS)",
    )
    ax.semilogx(
        x_tg,
        y_tg,
        color="#1c7ed6",
        lw=1.3,
        ls=":",
        alpha=0.9,
        label="Paper Fig. 14 Tripathi 1999 (EPS)",
    )
    ax.axvline(1.0e3, color="#868e96", lw=0.9, ls=":")
    ax.set_xlim(1.0, 1.0e6)
    ax.set_ylim(1.56, 2.02)
    ax.set_xlabel(r"$T_p$ [GeV nucleon$^{-1}$]")
    ax.set_ylabel(r"Nuclear enhancement factor $\epsilon(T_p)$")
    ax.set_title("(a) Nuclear Enhancement Factor vs. Paper Fig. 14 (EPS)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.2)

    # (b) Low-energy divergence audit below 1 GeV/n
    ax = axes[0, 1]
    t_th = summary["constants"]["tp_threshold_gev"]
    tp_div = np.geomspace(t_th * 1.0012, 10.0, 200)
    ne = summary["nuclear_enhancement"]
    from astrolab.hadronic_pp import pp_inelastic_cross_section

    sig_d = pp_inelastic_cross_section(tp_div)
    eps_d = ne["eps_c"] + (ne["eps_1"] + ne["eps_2"]) * (ne["sigma_r_pp_mb"] / sig_d)
    eps_at_1 = float(np.interp(1.0, tp_div, eps_d))
    ax.loglog(
        tp_div,
        eps_d,
        color="#c92a2a",
        lw=2.0,
        label=r"Raw Eq. (24) $\epsilon(T_p) \propto (T_p - T_p^{\mathrm{th}})^{-3}$",
    )
    ax.loglog(
        tp_div,
        np.where(tp_div < 1.0, eps_at_1, eps_d),
        color="#1c7ed6",
        lw=1.7,
        ls="--",
        label="Explicit clamp at $1$ GeV/n (sensitivity)",
    )
    ax.axvspan(t_th, 1.0, color="#ffe3e3", alpha=0.45, label=r"Glauber breakdown ($T_p < 1$ GeV/n)")
    ax.set_xlim(0.275, 10.0)
    ax.set_ylim(1.3, 1.0e8)
    ax.set_xlabel(r"$T_p$ [GeV nucleon$^{-1}$]")
    ax.set_ylabel(r"$\epsilon(T_p)$")
    ax.set_title("(b) Low-Energy Breakdown & Threshold Divergence Audit")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)

    # (c) Piecewise boundary discontinuity fingerprint: sigma_pi & A_max
    ax = axes[1, 0]
    bd = summary["boundary_discontinuities"]
    keys = list(bd.keys())
    short_labels = [
        "0.56",
        "1.0",
        "2.0",
        "4.0",
        "5.0",
        "20",
        "50\n(P8)",
        "100\n(G4)",
        "100\n(SIB)",
        "100\n(QGS)",
    ]
    x_pos = np.arange(len(keys))
    d_sp = [bd[k]["delta_sigma_pi_pct"] for k in keys]
    d_am = [bd[k]["delta_amax_pct"] for k in keys]
    w = 0.38
    ax.bar(
        x_pos - w / 2, d_sp, width=w, color="#1c7ed6", alpha=0.85, label=r"$\Delta \sigma_\pi$ [%]"
    )
    ax.bar(
        x_pos + w / 2, d_am, width=w, color="#c92a2a", alpha=0.85, label=r"$\Delta A_{\max}$ [%]"
    )
    ax.axhline(0.0, color="#212529", lw=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_labels, fontsize=7.8)
    ax.set_ylabel(r"Step jump $(f^+/f^- - 1)$ [%]")
    ax.set_title("(c) Piecewise Boundary Jumps: $\\sigma_\\pi$ & Peak $A_{\\max}$")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0)

    # (d) Piecewise shape jumps: X_gamma = 0.5 vs E_gamma = 0.2 GeV
    ax = axes[1, 1]
    d_x05 = [bd[k]["delta_dsigma_x05_pct"] for k in keys]
    d_02 = [bd[k]["delta_dsigma_0p2gev_pct"] for k in keys]
    ax.bar(
        x_pos - w / 2,
        d_x05,
        width=w,
        color="#7048e8",
        alpha=0.82,
        label=r"$\Delta(d\sigma/dE_\gamma)$ at $X_\gamma=0.5$",
    )
    ax.bar(
        x_pos + w / 2,
        d_02,
        width=w,
        color="#2b8a3e",
        alpha=0.85,
        label=r"$\Delta(d\sigma/dE_\gamma)$ at $E_\gamma=0.2$ GeV",
    )
    ax.axhline(0.0, color="#212529", lw=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_labels, fontsize=7.8)
    ax.set_ylabel(r"Step jump $(f^+/f^- - 1)$ [%]")
    ax.set_title("(d) Differential Cross-Section Step Jumps Across Boundaries")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.8)

    fig.savefig(out_dir / "fig3_nuclear_enhancement_and_boundaries.png")
    plt.close(fig)


def _plot_fig4(data: np.lib.npyio.NpzFile, summary: dict, out_dir: pathlib.Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), constrained_layout=True)
    rows_f15 = _load_csv(REF_DIR / "fig15_astrophysical_sed_eps.csv")

    eg = data["eg_sed"]
    e2_full = (eg**2) * data["phi_fig15"]
    e2_nojac = (eg**2) * data["phi_fig15_no_jac"]
    e2_nuc = (eg**2) * data["phi_fig15_nuc"]
    e2_del = (eg**2) * data["phi_fig15_delta"]

    def _get_f15(name: str) -> tuple[np.ndarray, np.ndarray]:
        pts = [
            (float(r["egamma_gev"]), float(r["e2_phi_gev_cm3_s"]))
            for r in rows_f15
            if r["curve"] == name
        ]
        return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])

    x_blk, y_blk = _get_f15("geant4_full")
    x_enh, y_enh = _get_f15("geant4_nuclear_enhanced")
    x_del, y_del = _get_f15("delta_approx")

    # (a) Fig. 15 Astrophysical SED overlay
    ax = axes[0, 0]
    ax.loglog(eg, e2_full, color="#212529", lw=2.1, label="This work: Geant4 full ($dp/dT_p$)")
    ax.scatter(
        x_blk[::18],
        y_blk[::18],
        s=20,
        facecolors="none",
        edgecolors="#c92a2a",
        lw=1.0,
        zorder=5,
        label="Paper Fig. 15 Geant4 (EPS)",
    )
    ax.loglog(
        eg,
        e2_nuc,
        color="#1c7ed6",
        lw=1.6,
        ls="-.",
        label=r"Nuclear enhanced ($\epsilon$ clamped 1 GeV/n)",
    )
    ax.loglog(x_enh, y_enh, color="#74c0fc", lw=1.1, ls=":", label="Paper Fig. 15 enhanced (EPS)")
    ax.loglog(eg, e2_del, color="#ae3ec9", lw=1.5, ls="--", label=r"$\delta$-approx ($K_\pi=0.17$)")
    ax.loglog(
        x_del, y_del, color="#da77f2", lw=1.0, ls=":", label=r"Paper Fig. 15 $\delta$-approx (EPS)"
    )
    ax.set_xlim(1.0e-2, 1.5e4)
    ax.set_ylim(1.0e-3, 20.0)
    ax.set_xlabel(r"$E_\gamma$ [GeV]")
    ax.set_ylabel(r"$E_\gamma^2 \Phi_\gamma(E_\gamma)$ [GeV cm$^{-3}$ s$^{-1}$]")
    ax.set_title(r"(a) Astrophysical SED ($\alpha=2, \beta=1, p_{\max}=10^4$ GeV; Fig. 15)")
    ax.legend(loc="lower center", frameon=True, framealpha=0.92, fontsize=7.1, ncol=2)

    # (b) Residuals vs Fig. 15 EPS & Jacobian / delta-approx sensitivity
    ax = axes[0, 1]
    f15 = summary["fig15_sed_audit"]
    b_eg = np.array(f15["benchmark_egamma_gev"])
    b_y = np.array(f15["benchmark_e2phi_64"])
    eps_b = np.exp(np.interp(np.log(b_eg), np.log(x_blk), np.log(y_blk)))
    ax.semilogx(
        b_eg,
        100.0 * (b_y / eps_b - 1.0),
        color="#c92a2a",
        lw=1.8,
        marker="o",
        ms=4.5,
        label="This work / Fig. 15 EPS − 1 [%]",
    )
    ax.semilogx(
        eg,
        100.0 * (e2_nojac / e2_full - 1.0),
        color="#e67700",
        lw=1.6,
        ls="--",
        label="Omitting $dp/dT_p$ Jacobian [%]",
    )
    ax.axhline(0.0, color="#212529", lw=0.9, ls=":")
    ax.axhspan(-1.0, 1.0, color="#dee2e6", alpha=0.45, label="±1% agreement band")
    ax.axvline(0.5 * M_PI0_GEV, color="#868e96", lw=0.9, ls="-.")
    ax.set_xlim(1.0e-2, 1.2e4)
    ax.set_ylim(-9.0, 4.0)
    ax.set_xlabel(r"$E_\gamma$ [GeV]")
    ax.set_ylabel("Relative difference [%]")
    ax.set_title("(b) Fig. 15 Closure Residual & Relativistic Jacobian Check")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)

    # (c) Threshold bump scaling Eq. (27): eta and delta/2 vs alpha_p
    ax = axes[1, 0]
    ts = summary["threshold_scaling"]
    al_vals = np.array([float(k) for k in ts.keys()])
    eta_vals = np.array([ts[k]["eta_fit"] for k in ts.keys()])
    del_half = np.array([0.5 * ts[k]["delta_fit"] for k in ts.keys()])
    al_line = np.linspace(1.4, 2.6, 50)
    ax.plot(
        al_line,
        0.1 + 0.9 * al_line,
        color="#212529",
        lw=1.7,
        ls="--",
        label=r"Paper rule $\eta \approx 0.1 + 0.9\alpha_p$",
    )
    ax.plot(
        al_vals,
        eta_vals,
        color="#c92a2a",
        lw=1.8,
        marker="o",
        ms=5.5,
        label=r"Fitted $\eta$ (Eq. 27)",
    )
    ax.plot(
        al_vals,
        del_half,
        color="#1c7ed6",
        lw=1.4,
        ls=":",
        marker="s",
        ms=4.5,
        label=r"Fitted $\delta / 2$ ($\delta/\eta \approx 2.00$)",
    )
    ax.set_xlim(1.42, 2.58)
    ax.set_ylim(1.3, 2.6)
    ax.set_xlabel(r"Proton spectral index $\alpha_p$")
    ax.set_ylabel(r"Threshold bump exponents $\eta, \, \delta/2$")
    ax.set_title("(c) Threshold Bump Scaling (Eq. 27, $\\delta \\approx 2\\eta$ Symmetry)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.8)

    # (d) Cutoff sharpness beta' vs Table VIII formula a*beta/(beta+b) at alpha_p = 2.0
    ax = axes[1, 1]
    cs = summary["table_viii_cutoff_sweep"]
    beta_line = np.linspace(0.25, 2.6, 80)
    tab8_ab = summary["table_viii_ab"]
    for m in PP_MODEL_NAMES:
        a_t, b_t = tab8_ab[m]["2"]
        ax.plot(
            beta_line,
            a_t * beta_line / (beta_line + b_t),
            color=MODEL_COLORS[m],
            lw=1.6,
            ls="--",
            alpha=0.8,
        )
        b_dict = cs[m]["2"]
        bs = np.array([float(k) for k in b_dict.keys()])
        bps = np.array([b_dict[k]["beta_gamma"] for k in b_dict.keys()])
        ax.scatter(
            bs,
            bps,
            color=MODEL_COLORS[m],
            s=36,
            zorder=5,
            label=f"{MODEL_LABELS[m]} (Tab. VIII $a={a_t}, b={b_t}$)",
        )
    ax.plot(
        beta_line,
        np.minimum(beta_line, 1.5),
        color="#868e96",
        lw=1.0,
        ls=":",
        label=r"1:1 line ($\delta$-approx limit $\beta'\approx\beta$)",
    )
    ax.set_xlim(0.25, 2.3)
    ax.set_ylim(0.25, 1.15)
    ax.set_xlabel(r"Proton cutoff sharpness $\beta$")
    ax.set_ylabel(r"Secondary $\gamma$-ray cutoff sharpness $\beta'$")
    ax.set_title(r"(d) High-Energy Cutoff Scaling ($\alpha_p = 2.0$ vs. Table VIII)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.2)

    fig.savefig(out_dir / "fig4_astrophysical_sed_and_scaling.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Kafexhiu et al. (2014) reproduction figures"
    )
    parser.add_argument("--out", type=pathlib.Path, default=HERE / "outputs")
    args = parser.parse_args()
    out_dir = args.out.resolve()

    _configure_style()
    data = np.load(out_dir / "results.npz")
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))

    _plot_fig1(data, summary, out_dir)
    _plot_fig2(data, summary, out_dir)
    _plot_fig3(data, summary, out_dir)
    _plot_fig4(data, summary, out_dir)
    print(f"Generated 4 figures in {out_dir}")


if __name__ == "__main__":
    main()
