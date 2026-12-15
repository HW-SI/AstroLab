"""Publication figures for Olivera-Nieto et al. (2026), A&A (arXiv:2607.06360).

Generates 4 figures in outputs/ with explicit Paper vs. This work comparisons:
1. fig1_radio_luminosity.png — Ordered peak 5 GHz radio luminosities of 68 radio-detected BHXRBs.
2. fig2_3_correlations_100tev.png — 3x3 grid of >100 TeV gamma-ray luminosity vs. 9 properties.
3. fig5_6_catalog_associations.png — 2x2 ON/OFF separation distributions + WStat residuals.
4. fig_diagnostics_power_and_null.png — 4-panel Galactic KDE null, tau_K, power curve, WStat audit.

Usage:
    python reproductions/2026_xrb_jets_extreme_acceleration/figures.py
"""

from __future__ import annotations

import argparse
import json
import pathlib
import warnings

import matplotlib
import numpy as np
from astropy.table import Table

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
KPC_CM = 3.0856775814913673e21
CYG_X3_FLARE_FLUX_100TEV = 1.75e-13

PANEL_META = [
    (
        "Mbh",
        r"Black hole mass $M_{\mathrm{BH}}\ (M_\odot)$",
        "Mbh",
        "Mbh_errn",
        "Mbh_errp",
        "MbhLimit",
        False,
    ),
    (
        "Porb",
        r"Orbital period $P_{\mathrm{orb}}\ (\mathrm{h})$",
        "Porb",
        "Porb error",
        "Porb error",
        "PorbLimit",
        True,
    ),
    ("incl", r"Inclination $i\ (\mathrm{deg})$", "i", "i_errn", "i_errp", "iLimit", False),
    ("DutyCycle", r"Outburst duty cycle (%)", "DutyCycle", None, None, None, False),
    (
        "Ldt_mean",
        r"Mean outburst energy $L\Delta t_{\mathrm{mean}}\ (\mathrm{erg})$",
        "Ldt_mean",
        "Ldt_mean_err",
        "Ldt_mean_err",
        None,
        True,
    ),
    (
        "Ldt_max",
        r"Max outburst energy $L\Delta t_{\mathrm{max}}\ (\mathrm{erg})$",
        "Ldt_max",
        "Ldt_max_err",
        "Ldt_max_err",
        None,
        True,
    ),
    (
        "LpeakSDS_max",
        r"Peak soft-state $L_{\mathrm{peak,SDS}}\ (\mathrm{erg\,s}^{-1})$",
        "LpeakSDS_max",
        "LpeakSDS_max_errn",
        "LpeakSDS_max_errp",
        None,
        True,
    ),
    (
        "LpeakHCS_max",
        r"Peak hard-state $L_{\mathrm{peak,HCS}}\ (\mathrm{erg\,s}^{-1})$",
        "LpeakHCS_max",
        "LpeakHCS_max_errn",
        "LpeakHCS_max_errp",
        None,
        True,
    ),
    (
        "L_radio",
        r"Peak 5 GHz radio $L_{\mathrm{5\,GHz}}\ (\mathrm{erg\,s}^{-1})$",
        "L radio",
        "L radio_errn",
        "L radio_errp",
        None,
        True,
    ),
]

PAPER_ASSOC = {
    "1hgps": ("1HGPS (unassociated)", 13.61, 3.69),
    "1lhaaso": ("1LHAASO (unassociated)", 3.30, 1.82),
    "radio_detected": ("Radio-detected (1HGPS + 1LHAASO)", 15.46, 3.93),
    "radio_undetected": ("Radio-undetected (1HGPS + 1LHAASO)", 0.26, 0.51),
}

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.linewidth": 0.9,
        "figure.dpi": 150,
    }
)


def _col_float(table: Table, name: str) -> np.ndarray:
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


def plot_fig1_radio(npz: dict, out_dir: pathlib.Path) -> None:
    """Reproduce Fig. 1: ordered 5 GHz peak radio luminosities of 68 radio-detected BHXRBs."""
    names = npz["radio_names"]
    l5 = npz["radio_l5"]
    l5_en = npz["radio_l5_en"]
    l5_ep = npz["radio_l5_ep"]
    fov = npz["radio_fov"].astype(bool)
    lg100 = npz["radio_lg100"]
    lg100_en = npz["radio_lg100_en"]
    lg100_ep = npz["radio_lg100_ep"]

    order = np.argsort(l5)
    names, l5 = names[order], l5[order]
    l5_en, l5_ep = l5_en[order], l5_ep[order]
    fov = fov[order]
    lg100, lg100_en, lg100_ep = lg100[order], lg100_en[order], lg100_ep[order]

    # Mark Cyg X-3 with its Table 1 flaring luminosity in Fig. 1 (per paper Fig. 1 caption).
    det_lg = np.full(len(names), np.nan)
    for i, nm in enumerate(names):
        if nm == "Cyg X-3":
            det_lg[i] = 4.0 * np.pi * (8.3 * KPC_CM) ** 2 * CYG_X3_FLARE_FLUX_100TEV
        elif lg100[i] > 0.0 and (lg100_en[i] > 0.0 or lg100_ep[i] > 0.0):
            det_lg[i] = lg100[i]

    fig, ax = plt.subplots(figsize=(14.5, 4.8))
    x = np.arange(len(names))
    cmap = plt.get_cmap("cool_r")
    norm = Normalize(vmin=30.2, vmax=34.2)

    for i in range(len(names)):
        marker = "s" if fov[i] else "o"
        yerr = [[max(0.0, l5_en[i])], [max(0.0, l5_ep[i])]]
        ax.errorbar(
            x[i],
            l5[i],
            yerr=yerr,
            fmt="none",
            ecolor="0.35",
            elinewidth=0.9,
            zorder=2,
        )
        if np.isfinite(det_lg[i]):
            color = cmap(norm(np.log10(det_lg[i])))
            ax.scatter(
                x[i],
                l5[i],
                marker=marker,
                s=44,
                facecolor=color,
                edgecolor="black",
                linewidth=0.9,
                zorder=4,
            )
        else:
            ax.scatter(
                x[i],
                l5[i],
                marker=marker,
                s=34,
                facecolor="white",
                edgecolor="black",
                linewidth=0.8,
                zorder=3,
            )

    ax.scatter(
        [], [], marker="o", facecolor="white", edgecolor="black", label="Outside nominal LHAASO FoV"
    )
    ax.scatter(
        [],
        [],
        marker="s",
        facecolor="white",
        edgecolor="black",
        label="Inside LHAASO FoV (zenith $\\leq 50^\\circ$)",
    )
    ax.set_yscale("log")
    ax.set_ylim(2e25, 4e35)
    ax.set_xlim(-1, len(names))
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=90, fontsize=6.6)
    ax.set_ylabel(r"Peak $L_{\mathrm{5\,GHz}}$ ($\mathrm{erg\,s}^{-1}$)")
    ax.set_title(
        "Reproduction of Fig. 1: Peak 5 GHz Radio Luminosity of 68 Radio-Detected BHXRBs "
        "(Olivera-Nieto et al. 2026)"
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.015, aspect=26)
    cbar.set_label(r"$\log_{10} L_{>100\,\mathrm{TeV}}$ ($\mathrm{erg\,s}^{-1}$)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_radio_luminosity.png", dpi=170)
    plt.close(fig)


def plot_fig2_3_correlations(summary: dict, bhxrb: Table, out_dir: pathlib.Path) -> None:
    """Reproduce Figs. 2 & 3: 3x3 grid of >100 TeV luminosity vs 9 system/power properties."""
    names = _col_str(bhxrb, "FinalName")
    lg100 = _col_float(bhxrb, "Lg (>100 TeV)")
    lg100_en = _col_float(bhxrb, "Lg_errn (>100 TeV)")
    lg100_ep = _col_float(bhxrb, "Lg_errp (>100 TeV)")
    lg_sens = _col_float(bhxrb, "Lg_sens_KM2A_point_100TeV_3p0")
    dist_kpc = _col_float(bhxrb, "FinalDist")
    corr = summary["correlations_100tev"]

    fig, axes = plt.subplots(3, 3, figsize=(13.5, 11.4), sharey=True)
    for ax, (key, xlabel, col, en_col, ep_col, lim_col, logx) in zip(axes.ravel(), PANEL_META):
        xv = _col_float(bhxrb, col)
        xen = _col_float(bhxrb, en_col) if en_col else np.zeros(len(bhxrb))
        xep = _col_float(bhxrb, ep_col) if ep_col else np.zeros(len(bhxrb))
        xlim = _col_str(bhxrb, lim_col) if lim_col else [""] * len(bhxrb)

        for i in range(len(bhxrb)):
            if not np.isfinite(xv[i]) or xv[i] <= 0.0:
                continue
            xe_lo = max(0.0, xen[i]) if np.isfinite(xen[i]) else 0.0
            xe_hi = max(0.0, xep[i]) if np.isfinite(xep[i]) else 0.0
            if lg100[i] > 0.0:
                nm = names[i]
                is_det = nm != "Cyg X-3" and (lg100_en[i] > 0.0 or lg100_ep[i] > 0.0)
                if is_det:
                    ax.errorbar(
                        xv[i],
                        lg100[i],
                        xerr=[[xe_lo], [xe_hi]],
                        yerr=[[max(0.0, lg100_en[i])], [max(0.0, lg100_ep[i])]],
                        fmt="o",
                        color="#d62728",
                        ms=5.0,
                        elinewidth=1.0,
                        zorder=5,
                    )
                    if key in ("LpeakHCS_max", "L_radio"):
                        ax.annotate(
                            nm,
                            (xv[i], lg100[i]),
                            xytext=(4, 3),
                            textcoords="offset points",
                            fontsize=6.5,
                            color="#9c1414",
                        )
                elif nm == "Cyg X-3":
                    ax.errorbar(
                        xv[i],
                        lg100[i],
                        xerr=[[xe_lo], [xe_hi]],
                        yerr=[[0.35 * lg100[i]], [0.0]],
                        uplims=True,
                        fmt="s",
                        color="#ff7f50",
                        ms=4.8,
                        elinewidth=1.0,
                        zorder=4,
                    )
                    flare_l = 4.0 * np.pi * (dist_kpc[i] * KPC_CM) ** 2 * CYG_X3_FLARE_FLUX_100TEV
                    ax.scatter(xv[i], flare_l, marker="^", s=34, color="0.45", zorder=4)
                else:
                    ax.errorbar(
                        xv[i],
                        lg100[i],
                        xerr=[[xe_lo], [xe_hi]],
                        yerr=[[0.35 * lg100[i]], [0.0]],
                        uplims=True,
                        fmt="s",
                        color="#ff7f50",
                        ms=4.5,
                        elinewidth=0.9,
                        zorder=4,
                    )
            elif np.isfinite(lg_sens[i]) and lg_sens[i] > 0.0:
                ax.errorbar(
                    xv[i],
                    lg_sens[i],
                    xerr=[[xe_lo], [xe_hi]],
                    yerr=[[0.30 * lg_sens[i]], [0.0]],
                    uplims=True,
                    fmt="o",
                    color="0.35",
                    mfc="white",
                    mec="0.25",
                    ecolor="0.35",
                    ms=3.6,
                    elinewidth=0.7,
                    zorder=2,
                )
            if (
                xlim[i] in {"<", ">"} or (key == "DutyCycle" and names[i] == "MAXI J1820+070")
            ) and lg100[i] > 0.0:
                mark = "<" if (key == "DutyCycle" and names[i] == "MAXI J1820+070") else xlim[i]
                pt_col = (
                    "#d62728"
                    if (names[i] != "Cyg X-3" and (lg100_en[i] > 0.0 or lg100_ep[i] > 0.0))
                    else "#ff7f50"
                )
                dx_pt = -14 if mark == "<" else 14
                ax.annotate(
                    "",
                    xy=(xv[i], lg100[i]),
                    xytext=(dx_pt, 0),
                    textcoords="offset points",
                    arrowprops={
                        "arrowstyle": "<-",
                        "color": pt_col,
                        "lw": 1.1,
                        "shrinkA": 0,
                        "shrinkB": 3,
                    },
                    zorder=6,
                )

        if logx:
            ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1.1e29, 8.0e34)
        ax.set_xlabel(xlabel)
        ax.grid(True, which="major", alpha=0.22)

        c = corr[key]
        box_edge = "#d62728" if abs(c["tau_mean"]) >= 0.5 else "0.55"
        box_ls = "--" if abs(c["tau_mean"]) >= 0.5 else "-"
        txt = (
            f"This work: $\\tau_K={c['tau_mean']:+.2f}$ (${c['sigma']:.2f}\\sigma$, $N={c['n']}$)\n"
            f"Paper: $\\tau_K={c['paper_tau']:+.2f}$ (${c['paper_sigma']:.2f}\\sigma$)"
        )
        ax.text(
            0.97,
            0.05,
            txt,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.3,
            bbox={
                "boxstyle": "round,pad=0.3",
                "fc": "white",
                "ec": box_edge,
                "ls": box_ls,
                "alpha": 0.92,
            },
        )

    for row in range(3):
        axes[row, 0].set_ylabel(r"$L_{>100\,\mathrm{TeV}}$ ($\mathrm{erg\,s}^{-1}$)")

    handles = [
        plt.Line2D([], [], marker="o", ls="", color="#d62728", label="Detected (>100 TeV)"),
        plt.Line2D(
            [], [], marker="s", ls="", color="#ff7f50", label="Measured UL (incl. Cyg X-3 bubble)"
        ),
        plt.Line2D(
            [],
            [],
            marker="o",
            ls="",
            mfc="white",
            mec="0.25",
            label="KM2A sensitivity (not in $\\tau_K$)",
        ),
        plt.Line2D(
            [], [], marker="^", ls="", color="0.45", label="Cyg X-3 flare (sensitivity check)"
        ),
    ]
    fig.legend(
        handles=handles, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 0.992)
    )
    fig.suptitle(
        "Reproduction of Figs. 2 & 3: $>100\\,$TeV Luminosity vs. System & Power Properties "
        "(This Work vs. Olivera-Nieto et al. 2026)",
        y=1.015,
        fontsize=11.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.962))
    fig.savefig(out_dir / "fig2_3_correlations_100tev.png", dpi=165, bbox_inches="tight")
    plt.close(fig)


def plot_fig5_6_associations(summary: dict, npz: dict, out_dir: pathlib.Path) -> None:
    """Reproduce Figs. 5 & 6: 2x2 ON/OFF separation histograms with WStat residual strips."""
    edges = npz["sep_bin_edges"]
    centers = npz["sep_bin_centers"]
    panels = [
        ("1hgps", npz["hgps_obs"], npz["hgps_exp"], npz["hgps_sig"]),
        ("1lhaaso", npz["lh_obs"], npz["lh_exp"], npz["lh_sig"]),
        ("radio_detected", npz["rdet_obs"], npz["rdet_exp"], npz["rdet_sig"]),
        ("radio_undetected", npz["rund_obs"], npz["rund_exp"], npz["rund_sig"]),
    ]

    fig = plt.figure(figsize=(13.2, 8.8))
    outer = GridSpec(2, 2, figure=fig, wspace=0.22, hspace=0.28)
    for idx, (key, obs, exp, sig) in enumerate(panels):
        inner = outer[idx // 2, idx % 2].subgridspec(2, 1, height_ratios=[3.0, 1.2], hspace=0.06)
        ax_top = fig.add_subplot(inner[0])
        ax_bot = fig.add_subplot(inner[1], sharex=ax_top)

        title, p_ts, p_sig = PAPER_ASSOC[key]
        a = summary["spatial_association"][key]

        ax_top.axvspan(
            0.01, 1.0, facecolor="#2ca02c", alpha=0.07, hatch="--", edgecolor="#2ca02c", lw=0.4
        )
        ax_top.axvspan(
            4.0, 20.0, facecolor="#d62728", alpha=0.06, hatch="//", edgecolor="#d62728", lw=0.4
        )
        ax_top.stairs(exp, edges, color="black", lw=1.3, label="Simulated (2D KDE null)")
        nz = obs > 0
        ax_top.errorbar(
            centers[nz],
            obs[nz],
            yerr=np.sqrt(obs[nz]),
            fmt="o",
            color="#d62728",
            ms=4.0,
            elinewidth=1.0,
            label="Observed BHXRB pairs",
        )
        ax_top.set_xscale("log")
        ax_top.set_yscale("log")
        ax_top.set_xlim(0.01, 20.0)
        ax_top.set_ylim(2e-4, 7e2)
        ax_top.set_ylabel("Pair counts")
        ax_top.set_title(title)
        ax_top.tick_params(labelbottom=False)
        ax_top.text(
            0.54,
            0.90,
            "ON",
            transform=ax_top.transAxes,
            color="#1f7a4a",
            fontweight="bold",
            fontsize=8.5,
        )
        ax_top.text(
            0.84,
            0.90,
            "OFF",
            transform=ax_top.transAxes,
            color="#b82525",
            fontweight="bold",
            fontsize=8.5,
        )

        ann = (
            f"This work (sum): $TS={a['ts_sum']:.2f}$ "
            f"(${a['sigma_sum_1dof']:.2f}\\sigma$, $\\chi^2_k={a['sigma_chi2_k']:.2f}\\sigma$)\n"
            f"This work (pooled 1-dof): $TS={a['ts_pooled']:.2f}$ "
            f"(${a['sigma_pooled']:+.2f}\\sigma$)\n"
            f"Paper (CTGAN): $TS_{{\\rm excess}}={p_ts:.2f}$ (${p_sig:.2f}\\sigma$)"
        )
        ax_top.text(
            0.025,
            0.94,
            ann,
            transform=ax_top.transAxes,
            ha="left",
            va="top",
            fontsize=6.8,
            bbox={"boxstyle": "round,pad=0.24", "fc": "white", "ec": "0.75", "alpha": 0.93},
        )
        if idx == 0:
            ax_top.legend(loc="lower right", frameon=True, fontsize=7.6)

        ax_bot.axhline(0.0, color="black", ls="--", lw=0.8)
        ax_bot.axvspan(0.01, 1.0, facecolor="#2ca02c", alpha=0.05)
        ax_bot.axvspan(4.0, 20.0, facecolor="#d62728", alpha=0.04)
        ax_bot.scatter(centers[nz], sig[nz], color="#d62728", s=16, zorder=4)
        ax_bot.set_ylim(-3.8, 4.5)
        ax_bot.set_ylabel(r"WStat ($\sigma$)")
        ax_bot.set_xlabel("Angular separation to gamma-ray source (deg)")
        ax_bot.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Reproduction of Figs. 5 & 6: BHXRB–Gamma-Ray Spatial Separations "
        "(Per-Bin vs. Pooled WStat vs. Paper)",
        y=0.985,
        fontsize=11.5,
    )
    fig.savefig(out_dir / "fig5_6_catalog_associations.png", dpi=165, bbox_inches="tight")
    plt.close(fig)


def plot_diagnostics(summary: dict, npz: dict, out_dir: pathlib.Path) -> None:
    """4-panel diagnostic figure: Galactic null, tau_K summary, power curve, and WStat audit."""
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2))

    # (a) Galactic longitude l & latitude b null comparison (Fig. 4 benchmark)
    ax = axes[0, 0]
    m = summary["galactic_null_moments"]
    bins_l = np.linspace(-180, 180, 31)
    ax.hist(
        npz["real_l_wrapped"],
        bins=bins_l,
        density=True,
        histtype="step",
        color="#d62728",
        lw=1.5,
        label=(
            f"Obs $l$ ($\\mu={m['real_l_mean']:.1f}^\\circ,"
            f" \\sigma={m['real_l_std']:.1f}^\\circ$)"
        ),
    )
    ax.hist(
        npz["sim_l_wrapped"],
        bins=bins_l,
        density=True,
        histtype="step",
        color="black",
        ls="--",
        lw=1.3,
        label=f"KDE $l$ ($\\mu={m['sim_l_mean']:.1f}^\\circ, \\sigma={m['sim_l_std']:.1f}^\\circ$)",
    )
    ax.set_xlabel("Galactic longitude $l$ (deg)")
    ax.set_ylabel("Probability density")
    ax.set_title("(a) Galactic-Plane $(l, b)$ Null (cf. Fig. 4 CTGAN)")
    ax.legend(loc="upper left", fontsize=7.0)
    ax.grid(alpha=0.22)
    # Inset showing Galactic latitude b (matching Fig. 4 right panel)
    ax_in = ax.inset_axes([0.60, 0.48, 0.37, 0.47])
    bins_b = np.linspace(-20, 20, 21)
    ax_in.hist(npz["real_b"], bins=bins_b, density=True, histtype="step", color="#d62728", lw=1.2)
    ax_in.hist(
        npz["sim_b"], bins=bins_b, density=True, histtype="step", color="black", ls="--", lw=1.1
    )
    ax_in.set_xlabel("$b$ (deg)", fontsize=7.0)
    ax_in.set_title(
        f"$\\sigma_b={m['real_b_std']:.1f}^\\circ$ vs ${m['sim_b_std']:.1f}^\\circ$", fontsize=6.8
    )
    ax_in.tick_params(labelsize=6.5)

    # (b) 9-variable tau_K summary: This work vs Paper
    ax = axes[0, 1]
    keys = [k[0] for k in PANEL_META]
    short_labels = [
        "$M_{\\rm BH}$",
        "$P_{\\rm orb}$",
        "$i$",
        "Duty",
        "$L\\Delta t_{\\rm mean}$",
        "$L\\Delta t_{\\rm max}$",
        "$L_{\\rm peak,SDS}$",
        "$L_{\\rm peak,HCS}$",
        "$L_{\\rm 5\\,GHz}$",
    ]
    y = np.arange(len(keys))
    ours = [summary["correlations_100tev"][k]["tau_mean"] for k in keys]
    ours_err = [summary["correlations_100tev"][k]["tau_std"] for k in keys]
    paper = [summary["correlations_100tev"][k]["paper_tau"] for k in keys]
    flare = [summary["correlations_100tev_cyg_x3_flare_ll"][k]["tau_mean"] for k in keys]

    ax.axvline(0.0, color="0.4", lw=0.8)
    ax.axvline(0.5, color="#d62728", ls=":", lw=1.0, label="Strong threshold ($\\tau_K=0.5$)")
    ax.errorbar(
        ours,
        y + 0.16,
        xerr=ours_err,
        fmt="o",
        color="#0f8a8a",
        ms=5.5,
        label="This work (Cyg X-3 bubble UL)",
    )
    ax.scatter(
        flare, y - 0.02, marker="^", color="#7f7f7f", s=30, label="This work (Cyg X-3 flare LL)"
    )
    ax.scatter(
        paper, y - 0.20, marker="s", color="#d62728", s=38, label="Olivera-Nieto et al. (2026)"
    )
    ax.set_yticks(y)
    ax.set_yticklabels(short_labels)
    ax.set_xlim(-0.45, 1.05)
    ax.set_xlabel(r"Censored Kendall $\tau_K$ vs. $L_{>100\,\mathrm{TeV}}$")
    ax.set_title("(b) Rank Correlation Benchmark Across All 9 Properties")
    ax.legend(loc="upper left", fontsize=7.3)
    ax.grid(axis="x", alpha=0.22)

    # (c) Small-sample power curve (Sec. 6)
    ax = axes[1, 0]
    ns = npz["power_n"]
    ax.plot(
        ns,
        npz["power_sigma_normal"],
        "o-",
        color="#0f8a8a",
        lw=1.6,
        label="Normal approx ($\\tau_K / \\sigma_0$)",
    )
    ax.plot(
        ns,
        npz["power_sigma_perm"],
        "s--",
        color="#13212c",
        lw=1.3,
        label="Permutation bound ($p_{+1}$, 4000 perms)",
    )
    ax.plot(
        ns,
        npz["power_sigma_exact"],
        ":",
        color="0.5",
        lw=1.2,
        label="Exact permutation ceiling ($2/N!$)",
    )
    for target_n, target_s, lbl in [
        (5, 2.0, "Paper: $N=5 \\to 2\\sigma$"),
        (9, 3.0, "Paper: $N\\approx 9 \\to 3\\sigma$"),
        (15, 5.0, "Paper: $N\\approx 15 \\to 5\\sigma$"),
    ]:
        ax.scatter(target_n, target_s, marker="*", s=110, color="#d62728", zorder=6)
        ax.annotate(
            lbl,
            (target_n, target_s),
            xytext=(6, -12),
            textcoords="offset points",
            fontsize=7.5,
            color="#9c1414",
        )
    ax.axhline(3.0, color="#d62728", ls="--", lw=0.8, alpha=0.5)
    ax.axhline(5.0, color="#d62728", ls="--", lw=0.8, alpha=0.5)
    ax.set_xlabel("Detected sample size $N$ (idealized linear relation, 10% error)")
    ax.set_ylabel("Attainable significance ($\\sigma$)")
    ax.set_ylim(0.5, 6.2)
    ax.set_title("(c) Illustrative Significance vs. Sample Size (Sec. 6)")
    ax.legend(loc="upper left", fontsize=7.4)
    ax.grid(alpha=0.22)

    # (d) WStat methodology & source-level empirical null audit
    ax = axes[1, 1]
    cats = ["1hgps", "1lhaaso", "radio_detected", "radio_detected_ab", "radio_undetected"]
    cat_labels = [
        "1HGPS",
        "1LHAASO",
        "Radio-det\n(all)",
        "Radio-det\n(Class A+B)",
        "Radio-undet\n(all)",
    ]
    x = np.arange(len(cats))
    w = 0.16
    s_paper = [3.69, 1.82, 3.93, 4.10, 0.51]
    s_sum = [summary["spatial_association"][c]["sigma_sum_1dof"] for c in cats]
    s_chi2 = [summary["spatial_association"][c]["sigma_chi2_k"] for c in cats]
    s_pool = [summary["spatial_association"][c]["sigma_pooled"] for c in cats]
    s_emp = [
        summary["spatial_association"]["empirical_null"][c]["sigma_one_sided_plus1"] for c in cats
    ]

    ax.bar(
        x - 2 * w, s_paper, w, color="#d62728", alpha=0.82, label="Paper $\\sqrt{TS_{\\rm excess}}$"
    )
    ax.bar(x - w, s_sum, w, color="#13212c", alpha=0.85, label="This work $\\sqrt{TS_{\\rm sum}}$")
    ax.bar(x, s_chi2, w, color="#0f8a8a", alpha=0.85, label="Exact $\\chi^2_k$ ($k$ bins)")
    ax.bar(x + w, s_pool, w, color="#ff9f1c", alpha=0.90, label="Pooled ON WStat (1-dof)")
    ax.bar(x + 2 * w, s_emp, w, color="#6a4c93", alpha=0.90, label="Source-level empirical null")
    ax.axhline(3.0, color="#d62728", ls="--", lw=0.9, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(cat_labels, fontsize=7.8)
    ax.set_ylim(-0.4, 6.4)
    ax.set_ylabel("Significance ($\\sigma$)")
    ax.set_title("(d) Spatial Significance Audit: Analytic vs. Source-Level Null")
    ax.legend(loc="upper right", fontsize=6.8)
    ax.grid(axis="y", alpha=0.22)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_diagnostics_power_and_null.png", dpi=165)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Olivera-Nieto et al. (2026) figures.")
    parser.add_argument("--out", type=pathlib.Path, default=HERE / "outputs")
    args = parser.parse_args()
    out_dir = args.out
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    npz = dict(np.load(out_dir / "results.npz", allow_pickle=False))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bhxrb = Table.read(HERE / "reference" / "BHXRB_candidate_table_OliveraNieto2026.ecsv")

    plot_fig1_radio(npz, out_dir)
    plot_fig2_3_correlations(summary, bhxrb, out_dir)
    plot_fig5_6_associations(summary, npz, out_dir)
    plot_diagnostics(summary, npz, out_dir)
    print(f"Generated 4 figures in {out_dir}")


if __name__ == "__main__":
    main()
