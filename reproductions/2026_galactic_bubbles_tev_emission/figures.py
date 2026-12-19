"""Publication-quality figures for the Roy (2026) Galactic-bubble TeV emission reproduction.

Generates four multi-panel PNG figures in `outputs/` comparing first-principles calculations
directly against vector-extracted curves from Roy (2026, arXiv:2612.28952v1) Figs. 1-3 and
verbatim primary Fermi-LAT (Ackermann et al. 2014 Table 2) and HAWC (Abeysekara et al. 2017
Table 2) observations.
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

HERE = Path(__file__).resolve().parent
REF_DIR = HERE / "reference"

COLORS = {
    "bohm": "#1f77b4",
    "d3e28": "#ff7f0e",
    "d3e29": "#2ca02c",
    "d1e30": "#d62728",
}
LABELS = {
    "bohm": r"Bohm ($\eta = 1$)",
    "d3e28": r"$D_0 = 3\times 10^{28}\,\mathrm{cm^2\,s^{-1}}$",
    "d3e29": r"$D_0 = 3\times 10^{29}\,\mathrm{cm^2\,s^{-1}}$",
    "d1e30": r"$D_0 = 10^{30}\,\mathrm{cm^2\,s^{-1}}$",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 10.8,
            "axes.labelsize": 10.2,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "lines.linewidth": 1.8,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "figure.dpi": 180,
            "savefig.bbox": "tight",
        }
    )


def plot_fig1(npz: np.lib.npyio.NpzFile, summary: dict, out_dir: Path) -> None:
    """Fig. 1: Acceleration, cooling (Thomson & KN), age & diffusion timescales vs Roy Fig. 1."""
    rows1 = _read_csv(REF_DIR / "fig1_timescales_vectors.csv")
    e_gev = npz["fig1_e_gev"]
    en = summary["characteristic_energies"]
    k_th = float(summary["thomson_mapping"]["e_gamma_gev_per_e_gev2"])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 5.0), gridspec_kw={"width_ratios": [1.58, 1.0]}
    )

    ax1.loglog(e_gev, npz["fig1_t_acc_myr"], color="#111111", lw=2.0, label=r"$t_{\rm acc}$ (Bohm)")
    ax1.loglog(
        e_gev, npz["fig1_t_cool_myr"], color="#d62728", lw=2.0, label=r"$t_{\rm cool}$ (Syn+IC, Th)"
    )
    ax1.loglog(
        e_gev,
        npz["fig1_t_cool_kn_myr"],
        color="#d62728",
        ls="--",
        lw=1.7,
        label=r"$t_{\rm cool}$ (Syn+IC, exact KN)",
    )
    ax1.loglog(
        e_gev,
        npz["fig1_t_cool_ic_myr"],
        color="#ff7f0e",
        ls="-.",
        lw=1.6,
        label=r"$t_{\rm cool,IC}$ (CMB, Th)",
    )
    ax1.axhline(7.0, color="#6a3d9a", lw=1.7, ls=":", label=r"$t_{\rm age} = 7\,\mathrm{Myr}$")
    ax1.loglog(
        e_gev,
        npz["fig1_t_diff_myr"][0],
        color=COLORS["bohm"],
        ls="-.",
        lw=1.5,
        label=r"$t_{\rm diff}$ (Bohm)",
    )
    ax1.loglog(
        e_gev,
        npz["fig1_t_diff_myr"][1],
        color=COLORS["d3e28"],
        ls="--",
        lw=1.5,
        label=r"$t_{\rm diff}$ ($3\times 10^{28}$)",
    )
    ax1.loglog(
        e_gev,
        npz["fig1_t_diff_myr"][3],
        color=COLORS["d1e30"],
        ls="--",
        lw=1.5,
        label=r"$t_{\rm diff}$ ($10^{30}$)",
    )

    # Overlay ALL 7 Roy (2026) Fig. 1 vector timescale series (including t_age and Bohm t_diff)
    first_v = True
    for ser in (
        "t_acc",
        "t_cool",
        "t_cool_ic",
        "t_age",
        "t_diff_bohm",
        "t_diff_d3e28",
        "t_diff_d1e30",
    ):
        pts = [
            (float(r["e_electron_gev"]), float(r["timescale_myr"]))
            for r in rows1
            if r["series"] == ser
        ]
        if pts:
            xs, ys = zip(*pts)
            ax1.scatter(
                xs,
                ys,
                s=24,
                facecolors="none",
                edgecolors="#222222",
                zorder=6,
                label="Roy (2026) Fig. 1 vectors (all 7)" if first_v else None,
            )
            first_v = False

    ax1.axvline(en["e_br_gev"], color="#444444", ls=":", lw=1.2)
    ax1.axvline(en["e_max_thomson_tev"] * 1e3, color="#d62728", ls=":", lw=1.2)
    ax1.axvline(en["grid_e_max_tev"] * 1e3, color="#8c1d18", ls="-.", lw=0.9, alpha=0.7)
    ax1.axvline(en["e_max_kn_tev"] * 1e3, color="#1f77b4", ls="--", lw=1.2)
    ax1.text(
        en["e_br_gev"] * 1.15,
        2.5e-5,
        f"$E_{{\\rm br}}={en['e_br_gev']:.1f}$ GeV\n(grid {en['grid_e_br_gev']:.1f})",
        fontsize=8.0,
        color="#333333",
    )
    ax1.text(
        en["e_max_kn_tev"] * 1e3 * 1.18,
        2.5e-5,
        (
            f"$E_{{\\max,\\rm Th}}={en['e_max_thomson_tev']:.2f}$ TeV\n"
            f"(Fig. 1 grid {en['grid_e_max_tev']:.2f})\n"
            f"$E_{{\\max,\\rm KN}}={en['e_max_kn_tev']:.2f}$ TeV"
        ),
        fontsize=7.8,
        color="#8c1d18",
    )
    ax1.set_xlim(1.0, 1.0e7)
    ax1.set_ylim(1.0e-6, 1.0e6)
    ax1.set_xlabel(r"Electron energy $E_e$ [GeV]")
    ax1.set_ylabel(r"Timescale [Myr]")
    ax1.set_title(r"(a) Shock Acceleration, Cooling & Escape Timescales")
    # Place legend cleanly outside below panel (a) so ZERO curves are occluded anywhere
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=3,
        frameon=True,
        framealpha=0.95,
        fontsize=7.2,
    )

    ax_top = ax1.secondary_xaxis(
        "top",
        functions=(
            lambda x: k_th * np.maximum(x, 1e-30) ** 2,
            lambda y: np.sqrt(np.maximum(y, 1e-30) / k_th),
        ),
    )
    ax_top.set_xlabel(
        r"Formal Thomson map $E_\gamma = \frac{4}{3}\gamma^2\epsilon_{\rm CMB}$ [GeV] "
        r"(KN suppression grows for $E_e \gtrsim 10\,\mathrm{TeV}$)",
        fontsize=9.0,
    )

    # Panel (b): Exact KN / Thomson CMB-IC cooling ratio
    e_kn = npz["kn_e_gev_40tev"]
    ratio_kn = npz["kn_loss_ratio_40tev"]
    ax2.semilogx(
        e_kn / 1e3,
        ratio_kn,
        color="#1f77b4",
        lw=2.2,
        label=r"$b_{\rm IC,KN}(E_e) / b_{\rm IC,Th}(E_e)$",
    )
    ax2.axhline(1.0, color="#666666", ls=":", lw=1.2, label="Thomson limit (= 1)")
    for e_p, r_p in zip(en["kn_probe_tev"], en["kn_loss_ratio"]):
        ax2.scatter([e_p], [r_p], color="#d62728", s=36, zorder=5)
        if e_p < 15.0:
            ax2.annotate(
                f"{e_p:.0f} TeV: {r_p:.3f}",
                xy=(e_p, r_p),
                xytext=(e_p * 1.12, r_p + 0.03),
                fontsize=8.2,
                color="#8c1d18",
            )
        elif e_p < 30.0:
            ax2.annotate(
                f"{e_p:.0f} TeV: {r_p:.3f}",
                xy=(e_p, r_p),
                xytext=(e_p * 0.65, r_p - 0.035),
                ha="right",
                fontsize=8.2,
                color="#8c1d18",
                arrowprops={"arrowstyle": "->", "color": "#8c1d18", "lw": 0.9},
            )
        else:
            ax2.annotate(
                f"{e_p:.0f} TeV: {r_p:.3f}",
                xy=(e_p, r_p),
                xytext=(e_p * 0.72, r_p - 0.055),
                ha="right",
                fontsize=8.2,
                color="#8c1d18",
                arrowprops={"arrowstyle": "->", "color": "#8c1d18", "lw": 0.9},
            )
    ax2.set_xlim(0.1, 45.0)
    ax2.set_ylim(0.45, 1.08)
    ax2.set_xlabel(r"Electron energy $E_e$ [TeV]")
    ax2.set_ylabel(r"Exact KN / Thomson CMB-IC loss ratio")
    ax2.set_title(r"(b) Klein–Nishina Suppression on $2.7255\,\mathrm{K}$ CMB")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_timescales_and_emax.png")
    plt.close(fig)


def plot_fig2(npz: np.lib.npyio.NpzFile, summary: dict, out_dir: Path) -> None:
    """Fig. 2: Dual-branch IC SED (prose 20 TeV vs reconstructed 40 TeV) + primary observations."""
    vec_rows = _read_csv(REF_DIR / "fig2_spectrum_vectors.csv")
    obs_rows = _read_csv(REF_DIR / "fig2_obs_points.csv")
    eg = npz["e_gamma_gev"]
    keys = summary["model_keys"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), sharey=True)

    # Panel (a): Reconstructed Fig. 2 branch (40 TeV, no advection) vs Roy 174 vector vertices
    for i, key in enumerate(keys):
        ax1.loglog(
            eg, npz["sed_fig2"][i], color=COLORS[key], lw=2.0, label=f"This work: {LABELS[key]}"
        )
        vx = [float(r["e_gamma_gev"]) for r in vec_rows if r["model"] == key]
        vy = [float(r["intensity_gev_cm2_s_sr"]) for r in vec_rows if r["model"] == key]
        ax1.scatter(
            vx[::2],
            vy[::2],
            s=14,
            facecolors="none",
            edgecolors=COLORS[key],
            linewidths=0.9,
            zorder=5,
            label="Roy (2026) Fig. 2 vectors (every 2nd of 174)" if i == 0 else None,
        )

    f_roy = [r for r in obs_rows if r["dataset"] == "roy_fig2_fermi"]
    ax1.errorbar(
        [float(r["e_gamma_gev"]) for r in f_roy],
        [float(r["intensity_gev_cm2_s_sr"]) for r in f_roy],
        yerr=[[float(r["err_low"]) for r in f_roy], [float(r["err_high"]) for r in f_roy]],
        fmt="o",
        ms=3.4,
        color="#222222",
        elinewidth=1.0,
        alpha=0.85,
        label="Fermi-LAT (plotted in Roy Fig. 2)",
    )
    f_ul = [r for r in obs_rows if r["dataset"] == "roy_fig2_fermi_ul"]
    ax1.errorbar(
        [float(r["e_gamma_gev"]) for r in f_ul],
        [float(r["intensity_gev_cm2_s_sr"]) for r in f_ul],
        yerr=[0.25 * float(r["intensity_gev_cm2_s_sr"]) for r in f_ul],
        uplims=True,
        fmt="v",
        ms=4.0,
        color="#222222",
    )
    h_roy = [r for r in obs_rows if r["dataset"] == "roy_fig2_hawc_ul"]
    ax1.errorbar(
        [float(r["e_gamma_gev"]) for r in h_roy],
        [float(r["intensity_gev_cm2_s_sr"]) for r in h_roy],
        yerr=[0.28 * float(r["intensity_gev_cm2_s_sr"]) for r in h_roy],
        uplims=True,
        fmt="s",
        ms=5.0,
        color="#7b2cbf",
        label="HAWC 1.22 TeV (Roy Fig. 2)",
    )

    ax1.set_xlim(0.1, 8.0e3)
    ax1.set_ylim(1.0e-8, 1.5e-6)
    ax1.set_xlabel(r"$\gamma$-ray energy $E_\gamma$ [GeV]")
    ax1.set_ylabel(
        r"$E_\gamma^2\,dN_\gamma/(dE_\gamma\,dt\,dA\,d\Omega)$ "
        r"[$\mathrm{GeV\,cm^{-2}\,s^{-1}\,sr^{-1}}$]"
    )
    ax1.set_title(r"(a) Fig. 2 Reconstructed Branch ($E_{\max}=40$ TeV, $t_{\rm adv}=\infty$)")
    ax1.legend(loc="lower left", fontsize=7.4, frameon=True, framealpha=0.92)

    # Panel (b): Prose 20 TeV branch vs verbatim Ackermann+2014 (all 25) & HAWC (all 4)
    for i, key in enumerate(keys):
        ax2.loglog(
            eg, npz["sed_prose"][i], color=COLORS[key], lw=2.0, label=f"Prose 20 TeV: {LABELS[key]}"
        )
    ax2.loglog(
        eg,
        npz["sed_fig2"][0],
        color="#111111",
        ls="--",
        lw=1.5,
        label=r"Fig. 2 branch ($40\,\mathrm{TeV}$, Bohm)",
    )
    ax2.axvline(1294.9, color="#8c1d18", ls=":", lw=1.3)
    ax2.text(
        1550.0,
        6.2e-7,
        "20 TeV Thomson\ncutoff (1.295 TeV)",
        fontsize=8.0,
        color="#8c1d18",
        bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none", "pad": 1.5},
    )

    ack = [r for r in obs_rows if r["dataset"] == "ackermann2014_table2"]
    ack_pos = [r for r in ack if float(r["intensity_gev_cm2_s_sr"]) > 0.0]
    ack_zero = [r for r in ack if float(r["intensity_gev_cm2_s_sr"]) == 0.0]
    # Systematic error band across all 24 positive bins
    ex_sys = [float(r["e_gamma_gev"]) for r in ack_pos]
    ylo_sys = [float(r["sys_low"]) for r in ack_pos]
    yhi_sys = [float(r["sys_high"]) for r in ack_pos]
    ax2.fill_between(
        ex_sys,
        ylo_sys,
        yhi_sys,
        color="#888888",
        alpha=0.22,
        label="Ackermann+2014 Table 2 sys. band",
    )
    ax2.errorbar(
        ex_sys,
        [float(r["intensity_gev_cm2_s_sr"]) for r in ack_pos],
        yerr=[float(r["err_high"]) for r in ack_pos],
        fmt="D",
        ms=3.2,
        color="#333333",
        alpha=0.88,
        label="Ackermann+2014 Table 2 (25 bins, stat)",
    )
    # 25th bin (487.1 GeV): central = 0.00 (non-negative fit bound), stat = 1.46e-7, sys <= 1.28e-7
    # Plot as open vertical bar from plot floor up to 1-sigma stat (NOT an upper-limit arrow!).
    for r in ack_zero:
        ex_z = float(r["e_gamma_gev"])
        y_stat = float(r["err_high"])
        y_sys_hi = float(r["sys_high"])
        ax2.vlines(ex_z, 1.0e-8, y_stat, colors="#333333", lw=1.3, ls="--")
        ax2.scatter(
            [ex_z],
            [y_stat],
            s=28,
            marker="D",
            facecolors="none",
            edgecolors="#333333",
            linewidths=1.2,
            zorder=6,
            label=f"Ackermann 487 GeV: 0 (+{y_stat*1e7:.2f}e-7 stat, {y_sys_hi*1e7:.2f}e-7 sys)",
        )

    hawc4 = [r for r in obs_rows if r["dataset"] == "abeysekara2017_hawc_north_ul"]
    for j, r in enumerate(hawc4):
        elo = float(r["e_low_gev"])
        ul = float(r["intensity_gev_cm2_s_sr"])
        is_ovf = r["is_overflow"].lower() == "true"
        ehi = 8.2e4 if is_ovf else float(r["e_high_gev"])
        ax2.hlines(
            ul,
            elo,
            ehi,
            colors="#7b2cbf",
            lw=2.2,
            ls="--" if is_ovf else "-",
            label="HAWC North 95% UL (Abeysekara+2017, 4th overflow)" if j == 0 else None,
        )
        em = np.sqrt(elo * ehi)
        ax2.annotate(
            "",
            xy=(em, ul * 0.72),
            xytext=(em, ul),
            arrowprops={"arrowstyle": "->", "color": "#7b2cbf", "lw": 1.3},
        )
        if is_ovf:
            ax2.annotate(
                "",
                xy=(1.15e5, ul),
                xytext=(8.0e4, ul),
                arrowprops={"arrowstyle": "->", "color": "#7b2cbf", "lw": 1.5},
            )
            ax2.text(3.6e4, ul * 1.18, ">39.1 TeV", fontsize=7.2, color="#7b2cbf")

    ax2.set_xlim(0.1, 1.45e5)
    ax2.set_ylim(7.0e-9, 1.5e-6)
    ax2.set_xlabel(r"$\gamma$-ray energy $E_\gamma$ [GeV]")
    ax2.set_title(r"(b) Prose Branch ($E_{\max}=20$ TeV, $t_{\rm adv}=\infty$) vs. Primary Data")
    ax2.legend(
        loc="lower left",
        fontsize=6.3,
        labelspacing=0.22,
        handlelength=1.6,
        frameon=True,
        framealpha=0.92,
    )

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_ic_spectrum_and_40tev_audit.png")
    plt.close(fig)


def plot_fig3(npz: np.lib.npyio.NpzFile, summary: dict, out_dir: Path) -> None:
    """Fig. 3: Unclipped transport scales l_in, l_out, l_total & limb boost normalisations."""
    rows3 = _read_csv(REF_DIR / "fig3_rim_vectors.csv")
    e_rim = npz["rim_e_gev"]
    keys = summary["model_keys"]
    k_th = float(summary["thomson_mapping"]["e_gamma_gev_per_e_gev2"])
    en = summary["characteristic_energies"]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9.6, 8.0), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0]}
    )

    for i, key in enumerate(keys):
        # Consistent unclipped transport scales: l_total = l_in + l_out everywhere
        ax1.loglog(
            e_rim,
            npz["rim_l_total_pc"][i],
            color=COLORS[key],
            lw=2.1,
            label=f"Total $\\ell$: {LABELS[key]}",
        )
        ax1.loglog(e_rim, npz["rim_l_in_pc"][i], color=COLORS[key], ls="--", lw=1.1, alpha=0.8)
        ax1.loglog(e_rim, npz["rim_l_out_pc"][i], color=COLORS[key], ls=":", lw=1.2, alpha=0.85)
        for qty, mk, lab in (
            ("l_in_pc", "o", r"Roy Fig. 3 $\ell_{\rm in}$ (capped at $R$)"),
            ("l_out_pc", "^", r"Roy Fig. 3 $\ell_{\rm out}$ vectors"),
        ):
            vx = [
                float(r["e_electron_gev"])
                for r in rows3
                if r["quantity"] == qty and r["model"] == key
            ]
            vy = [float(r["value"]) for r in rows3 if r["quantity"] == qty and r["model"] == key]
            ax1.scatter(
                vx,
                vy,
                s=18,
                marker=mk,
                facecolors="none",
                edgecolors=COLORS[key],
                zorder=5,
                label=lab if i == 0 else None,
            )

    ax1.axhline(7000.0, color="#222222", ls="-", lw=1.1, alpha=0.65, label=r"$R = 7\,\mathrm{kpc}$")
    ax1.axhline(
        1000.0,
        color="#8c1d18",
        ls="-.",
        lw=1.4,
        label=r"Abstract $\ell = 1\,\mathrm{kpc}$ threshold",
    )
    ax1.axhline(
        7000.0 / 12.0,
        color="#555555",
        ls=":",
        lw=1.1,
        label=r"Swept shell $R/(3r) = 583\,\mathrm{pc}$",
    )
    ax1.axvline(en["e_br_gev"], color="#444444", ls=":", lw=1.2)
    ax1.set_ylim(3.0e-5, 3.0e4)
    ax1.set_ylabel(r"Transport / emitting-layer width [pc]")
    ax1.set_title(
        r"(a) Unclipped Transport Widths $\ell = \ell_{\rm in} + \ell_{\rm out}$ "
        r"(dashed: $\ell_{\rm in}$; dotted: $\ell_{\rm out}$; markers: Roy Fig. 3)"
    )
    ax1.legend(loc="lower right", ncol=2, fontsize=7.4, frameon=True, framealpha=0.92)

    ax_top = ax1.secondary_xaxis(
        "top",
        functions=(
            lambda x: k_th * np.maximum(x, 1e-30) ** 2,
            lambda y: np.sqrt(np.maximum(y, 1e-30) / k_th),
        ),
    )
    ax_top.set_xlabel(r"Formal Thomson CMB-IC photon energy $E_\gamma$ [GeV]")

    for i, key in enumerate(keys):
        ax2.semilogx(
            e_rim,
            npz["rim_boost_interior"][i],
            color=COLORS[key],
            lw=2.0,
            label=f"Interior $[R-\\ell, R]$: {LABELS[key]}",
        )
        ax2.semilogx(
            e_rim,
            npz["rim_boost_straddling"][i],
            color=COLORS[key],
            ls="--",
            lw=1.3,
            alpha=0.82,
            label=r"Straddling ref. $I_{\rm ref} = L/(4\pi^2 R^2)$" if i == 0 else None,
        )
        ax2.semilogx(
            e_rim,
            npz["rim_boost_straddling_aperture"][i],
            color=COLORS[key],
            ls=":",
            lw=1.5,
            alpha=0.9,
            label=r"Straddling aperture $\langle I\rangle_{b\leq R}$" if i == 0 else None,
        )
        vx = [
            float(r["e_electron_gev"])
            for r in rows3
            if r["quantity"] == "boost" and r["model"] == key
        ]
        vy = [float(r["value"]) for r in rows3 if r["quantity"] == "boost" and r["model"] == key]
        ax2.scatter(
            vx[::2],
            vy[::2],
            s=18,
            facecolors="none",
            edgecolors=COLORS[key],
            zorder=5,
            label="Roy Fig. 3 boost vectors" if i == 0 else None,
        )

    ax2.axhline(
        1.5, color="#555555", ls=":", lw=1.1, label=r"Solid-sphere limit ($\mathcal{B} = 1.5$)"
    )
    ax2.axvline(en["e_br_gev"], color="#444444", ls=":", lw=1.2)
    ax2.set_xlim(1.0, 2.0e4)
    ax2.set_ylim(0.0, 24.5)
    ax2.set_xlabel(r"Electron energy $E_e$ [GeV]")
    ax2.set_ylabel(r"Limb-brightening factor $\mathcal{B}$")
    ax2.set_title(
        r"(b) Limb Boost (solid: interior; dashed: straddling $I_{\rm ref}=L/(4\pi^2 R^2)$; "
        r"dotted: straddling aperture $\langle I\rangle_{b\leq R}$)"
    )
    ax2.legend(loc="upper left", ncol=2, fontsize=7.4, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_rim_thickness_and_limb_boost.png")
    plt.close(fig)


def plot_fig4(npz: np.lib.npyio.NpzFile, summary: dict, out_dir: Path) -> None:
    """Fig. 4: Physical audit — KN kernel, cutoff shape, dual-branch advection & shell profiles."""
    eg = npz["e_gamma_gev"]
    keys = summary["model_keys"]
    b_r = npz["shell_b_over_r"]
    e_cut_exp = float(summary["kn_exp_cutoff_tev"])

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.4))
    ax1, ax2, ax3, ax4 = axes.ravel()

    # (a) Thomson delta vs full KN kernel (20 TeV sharp & exponential cutoff)
    ax1.loglog(
        eg,
        npz["sed_delta_20tev"],
        color="#111111",
        ls="--",
        lw=1.8,
        label=r"Thomson $\delta$ ($20\,\mathrm{TeV}$ sharp)",
    )
    ax1.loglog(
        eg,
        npz["sed_kernel_thomson_cooling_20tev"],
        color="#ff7f0e",
        lw=1.9,
        label=r"KN kernel + Th cooling ($20\,\mathrm{TeV}$)",
    )
    ax1.loglog(
        eg,
        npz["sed_kernel_kn_cooling_20tev"],
        color="#1f77b4",
        lw=2.1,
        label=r"KN kernel + KN cooling ($20\,\mathrm{TeV}$)",
    )
    ax1.loglog(
        eg,
        npz["sed_kernel_kn_cooling_exp_cutoff"],
        color="#2ca02c",
        ls="-.",
        lw=2.0,
        label=f"KN kernel + KN cooling (exp. cutoff {e_cut_exp:.1f} TeV)",
    )
    ax1.loglog(
        eg,
        npz["sed_delta_40tev"],
        color="#d62728",
        ls=":",
        lw=1.7,
        label=r"Roy Fig. 2 ($40\,\mathrm{TeV}$ Thomson $\delta$)",
    )
    ax1.set_xlim(10.0, 1.0e4)
    ax1.set_ylim(1.0e-9, 5.0e-7)
    ax1.set_xlabel(r"$E_\gamma$ [GeV]")
    ax1.set_ylabel(
        r"$E_\gamma^2\,dN_\gamma/(dE_\gamma\,dt\,dA\,d\Omega)$ "
        r"[$\mathrm{GeV\,cm^{-2}\,s^{-1}\,sr^{-1}}$]"
    )
    ax1.set_title(r"(a) Exact Klein–Nishina Kernel & Cutoff-Shape Audit")
    ax1.legend(loc="lower left", fontsize=7.5, frameon=True, framealpha=0.92)

    # (b) Advective escape sensitivity on BOTH 40 TeV and 20 TeV prose branches (Bohm)
    adv_labels = [
        (0, r"$t_{\rm adv} = R/v_{\rm sh} = 9.78\,\mathrm{Myr}$", "#ff7f0e"),
        (1, r"$t_{\rm adv} = 4R/v_{\rm sh} = 39.1\,\mathrm{Myr}$", "#2ca02c"),
        (2, r"$t_{\rm adv} = t_{\rm age} = 7.0\,\mathrm{Myr}$", "#d62728"),
    ]
    ax2.loglog(
        eg,
        npz["sed_fig2"][0],
        color="#111111",
        lw=2.0,
        label=r"$40\,\mathrm{TeV}$, $t_{\rm adv}=\infty$ (Fig. 2)",
    )
    ax2.loglog(
        eg,
        npz["sed_prose"][0],
        color="#555555",
        ls=":",
        lw=1.9,
        label=r"$20\,\mathrm{TeV}$, $t_{\rm adv}=\infty$ (prose)",
    )
    for idx_a, lab, col in adv_labels:
        ax2.loglog(eg, npz["sed_fig2_advection"][idx_a, 0], color=col, ls="--", lw=1.6, label=lab)
        ax2.loglog(eg, npz["sed_prose_advection"][idx_a, 0], color=col, ls="-.", lw=1.3, alpha=0.8)
    ax2.set_xlim(0.1, 6.0e3)
    ax2.set_ylim(1.0e-8, 6.0e-7)
    ax2.set_xlabel(r"$E_\gamma$ [GeV]")
    ax2.set_ylabel(
        r"$E_\gamma^2\,dN_\gamma/(dE_\gamma\,dt\,dA\,d\Omega)$ "
        r"[$\mathrm{GeV\,cm^{-2}\,s^{-1}\,sr^{-1}}$]"
    )
    ax2.set_title(
        r"(b) Advection Sensitivity (Bohm: dashed $40\,\mathrm{TeV}$; dash-dot $20\,\mathrm{TeV}$)"
    )
    ax2.legend(loc="lower left", fontsize=7.5, frameon=True, framealpha=0.92)

    # (c) Projected surface brightness profiles I(b) / (L / pi R^2) at 20 TeV
    for i, key in enumerate(keys):
        ax3.plot(
            b_r,
            npz["shell_profile_interior"][i],
            color=COLORS[key],
            lw=1.9,
            label=f"Interior: {LABELS[key]}",
        )
        ax3.plot(
            b_r, npz["shell_profile_straddling"][i], color=COLORS[key], ls="--", lw=1.4, alpha=0.85
        )
    ax3.axvline(1.0, color="#222222", ls=":", lw=1.1, label=r"Shock front $b = R$")
    bohm_info = summary["rim_at_20tev"]["bohm"]
    bohm_peak = float(bohm_info["boost_interior"])
    bohm_bpk = float(bohm_info["peak_b_over_r_interior"])
    ax3.text(
        1.03,
        5.65,
        f"Bohm cusp = {bohm_peak:.2f}\nat $b/R={bohm_bpk:.4f}$\n(clipped at $y=6$)",
        fontsize=7.6,
        color=COLORS["bohm"],
        va="top",
        bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none", "pad": 1.5},
    )
    ax3.set_xlim(0.0, 1.30)
    ax3.set_ylim(0.0, 6.0)
    ax3.set_xlabel(r"Normalized impact parameter $b / R$")
    ax3.set_ylabel(r"Normalized intensity $I(b) / I_{\rm ref}$ [$I_{\rm ref}=L/(4\pi^2 R^2)$]")
    ax3.set_title(r"(c) 20 TeV Radial Rim Profile (solid: interior; dashed: straddling)")
    ax3.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.92)

    # (d) Leaky-box energy budget partition across all 4 diffusion models (Fig. 2 branch)
    bud = summary["energy_budget"]["fig2"]
    max_clos = max(abs(v["closure"]) for b in summary["energy_budget"].values() for v in b.values())
    x_pos = np.arange(len(keys))
    rad = np.array([bud[k]["radiated"] for k in keys])
    esc = np.array([bud[k]["escaped"] for k in keys])
    sto = np.array([bud[k]["storage"] for k in keys])
    bnd = np.array([bud[k]["boundary"] for k in keys])
    ax4.bar(x_pos, rad, label="Radiated (Syn+IC)", color="#1f77b4")
    ax4.bar(x_pos, esc, bottom=rad, label="Diffusive escape", color="#ff7f0e")
    ax4.bar(x_pos, sto, bottom=rad + esc, label="Stored ($dW/dt$)", color="#2ca02c")
    ax4.bar(x_pos, bnd, bottom=rad + esc + sto, label=r"Low-$E$ boundary flux", color="#9467bd")
    ax4.axhline(1.0, color="#111111", ls="--", lw=1.1)
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(["Bohm", r"$3\times 10^{28}$", r"$3\times 10^{29}$", r"$10^{30}$"])
    ax4.set_ylim(0.0, 1.18)
    ax4.set_ylabel(r"Fraction of injected power $L_{\rm inj}$")
    exp_c = int(np.floor(np.log10(max(max_clos, 1e-30))))
    mant_c = max_clos / (10.0**exp_c)
    ax4.set_title(
        f"(d) Exact Leaky-Box Energy Conservation "
        f"($\\max|\\Delta| = {mant_c:.2f}\\times 10^{{{exp_c}}}$)"
    )
    ax4.legend(loc="upper right", ncol=2, fontsize=7.5, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_kn_cutoff_and_shell_audit.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate figures for Roy (2026) reproduction.")
    parser.add_argument("--out", type=Path, default=HERE / "outputs")
    args = parser.parse_args()
    out_dir = args.out.resolve()
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    npz = np.load(out_dir / "results.npz", allow_pickle=False)
    _apply_style()
    plot_fig1(npz, summary, out_dir)
    plot_fig2(npz, summary, out_dir)
    plot_fig3(npz, summary, out_dir)
    plot_fig4(npz, summary, out_dir)
    print(f"Generated 4 figures in {out_dir}")


if __name__ == "__main__":
    main()
