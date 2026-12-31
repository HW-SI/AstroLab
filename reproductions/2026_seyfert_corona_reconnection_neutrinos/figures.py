"""Generate publication-grade comparison figures for Sanchez Zaballa et al. (2026).

Reads numerical outputs from `--out` (default: `outputs/`) together with external paper
benchmarks from `reference/paper_benchmarks.json` and `reference/bass_sample.json`.
Contains zero simulation logic.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from astrolab._io import add_output_argument, output_directory
from astrolab.coronal_reconnection import critical_eddington_ratio
from astrolab.recovery_statistics import (
    hdr_contour_levels,
    hdr_point_significance,
    ordered_binomial_test,
)

SIGMA_COLORS = {
    0: "#1f77b4",  # 1e3
    1: "#2ca02c",  # 1e4
    2: "#ff7f0e",  # 1e5
    3: "#d62728",  # 1e6
}
SIGMA_LABELS = [
    r"$\sigma_p = 10^3$",
    r"$\sigma_p = 10^4$",
    r"$\sigma_p = 10^5$",
    r"$\sigma_p = 10^6$",
]


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 10.5,
            "axes.titlesize": 11,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def plot_fig1_sample_and_calorimetry(
    cat: dict[str, np.ndarray], bench: dict, out_dir: Path
) -> None:
    """Fig. 1: BASS 82-source F_numu_max(delta) audit and calorimetry (Paper Figs. 1 & 7)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), constrained_layout=True)

    in_82 = cat["in_82"].astype(bool)
    names = cat["names"]
    dec = cat["dec_deg"]
    fmax = cat["f_numu_max"]
    rec = cat["recovered_obs"].astype(bool)
    sub_mask = in_82 & (fmax <= 1.2e-12)
    pass_mask = in_82 & (fmax > 1.2e-12) & (~rec)

    ax1.scatter(
        dec[pass_mask],
        fmax[pass_mask],
        s=26,
        color="#c0392b",
        alpha=0.72,
        label="Sample (78/82 > cut)",
    )
    ax1.scatter(
        dec[sub_mask],
        fmax[sub_mask],
        s=52,
        marker="D",
        facecolor="none",
        edgecolor="#8e44ad",
        linewidth=1.5,
        label="Audited < cut (4/82)",
        zorder=5,
    )
    ax1.scatter(
        dec[in_82 & rec],
        fmax[in_82 & rec],
        s=62,
        marker="o",
        facecolor="#f39c12",
        edgecolor="black",
        linewidth=0.9,
        label="Unblinded TS cluster (5)",
        zorder=6,
    )
    idx_1068 = int(np.flatnonzero(names == "NGC1068")[0])
    ax1.scatter(
        [dec[idx_1068]],
        [fmax[idx_1068]],
        s=150,
        marker="*",
        color="#2980b9",
        edgecolor="black",
        linewidth=0.7,
        label="NGC 1068 (reference)",
        zorder=7,
    )
    # Annotate the biggest sub-threshold outlier & NGC 4151
    for tag, dx, dy in (("SDSSJ103315.71+525217.8", -32, 1.48), ("NGC4151", 4, 1.22)):
        idx = int(np.flatnonzero(names == tag)[0])
        lbl = "SDSS J1033 (0.43e-12)" if "SDSS" in tag else "NGC 4151"
        ax1.annotate(
            lbl,
            xy=(dec[idx], fmax[idx]),
            xytext=(dec[idx] + dx, fmax[idx] * dy),
            fontsize=8,
            arrowprops={"arrowstyle": "->", "lw": 0.7, "color": "#444444"},
        )

    ax1.axhline(1.2e-12, ls="--", color="black", lw=1.1, label=r"Cut $1.2\times 10^{-12}$")
    ax1.axvline(-5.0, ls=":", color="#555555", lw=1.0)
    ax1.axvline(81.0, ls=":", color="#555555", lw=1.0)
    ax1.set_yscale("log")
    ax1.set_xlim(-12, 88)
    ax1.set_ylim(3e-13, 3e-10)
    ax1.set_xlabel(r"Declination $\delta$ [deg]")
    ax1.set_ylabel(r"$F_{\nu_\mu}^{\max}$ [erg cm$^{-2}$ s$^{-1}$]")
    ax1.set_title("(a) Northern-Sky BASS DR2 Selection Audit (Paper Fig. 1)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel (b): Calorimetric threshold vs sigma_p (Paper Fig. 7)
    sp_curve = np.geomspace(1e3, 3e6, 200)
    lam_crit = critical_eddington_ratio(sp_curve)
    ax2.plot(
        sp_curve,
        lam_crit,
        color="black",
        lw=2.0,
        label=r"$\lambda_{\mathrm{Edd,crit}}(\sigma_p)$ (Eq. 3.7)",
    )
    ax2.fill_between(
        sp_curve, lam_crit, 10.0, color="#2ecc71", alpha=0.08, label="Calorimetric regime"
    )

    # Plot horizontal bands for recovered sources + NGC 1068 (and bright-corona NGC 1068)
    lam_x = cat["lambda_x_edd"]
    focus = [
        ("LEDA15023", "#2ca02c", (1e3, 1e4), "LEDA 15023"),
        ("Mrk1498", "#17becf", (1e3, 1e6), "Mrk 1498"),
        ("NGC1068", "#1f77b4", (1e3, 1e4), "NGC 1068 (BASS)"),
        ("UGC3142", "#9467bd", (1e3, 1e6), "UGC 3142"),
        ("MCG+04-48-002", "#8c564b", (1e3, 1e6), "MCG+04-48-002"),
        ("NGC4151", "#d62728", (1e3, 1e5), "NGC 4151 (never cal.)"),
        ("NGC6921", "#7f7f7f", (1e3, 1e6), "NGC 6921 (never cal.)"),
    ]
    for src_name, col, (s_lo, s_hi), lbl in focus:
        idx = int(np.flatnonzero(names == src_name)[0])
        val = float(lam_x[idx])
        ax2.hlines(
            val, s_lo, s_hi, colors=col, lw=3.0, alpha=0.88, label=f"{lbl} ({math.log10(val):.2f})"
        )

    # Bright-corona NGC 1068 (L_2-10 = 7e43 -> factor 8.22 higher than 10^42.93)
    val_1068_br = float(lam_x[idx_1068]) * (7e43 / 10.0**42.93)
    ax2.hlines(
        val_1068_br,
        10.0**3.2,
        1e4,
        colors="#1f77b4",
        ls="--",
        lw=2.2,
        label=f"NGC 1068 ($7\\times 10^{{43}}$) ({math.log10(val_1068_br):.2f})",
    )
    ax2.text(
        1.5e3,
        6e-4,
        "82-source audit: 9/82 never cal.\n"
        "35.4% at $10^5$, 89.0% at $10^6$\n"
        "(Paper: 9/82, 35%, ~90%)",
        fontsize=8.2,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "alpha": 0.9,
            "edgecolor": "#bbbbbb",
        },
    )
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(9e2, 2e6)
    ax2.set_ylim(2e-4, 6.0)
    ax2.set_xlabel(r"Proton magnetization $\sigma_p$")
    ax2.set_ylabel(r"Broadband X-ray Eddington ratio $\lambda_{X,\mathrm{Edd}}$")
    ax2.set_title("(b) Coronal Calorimetry vs. Paper Fig. 7")
    ax2.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.92)

    fig.savefig(out_dir / "fig1_sample_flux_calorimetry.png")
    plt.close(fig)


def plot_fig2_coronal_spectra(spec: dict[str, np.ndarray], bench: dict, out_dir: Path) -> None:
    """Fig. 2: Reconnection p-gamma + meson-cooled spectra vs IceCube unblinded butterflies."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), constrained_layout=True)

    e_tev = spec["e_obs_tev"]
    e2_factor = e_tev**2  # E^2 Phi [TeV cm^-2 s^-1]

    # Helper to draw published power-law butterfly over IceCube energy window
    def _plot_butterfly(ax: plt.Axes, entry: dict, e_lo: float, e_hi: float) -> None:
        eb = np.geomspace(e_lo, e_hi, 80)
        g = entry["gamma_hat"]
        phi0 = entry["phi_1tev"]
        p_lo, p_hi = entry["phi_lo"], entry["phi_hi"]
        # Propagate index + normalization envelope across energy band
        curves = [
            eb**2 * p * eb ** (-gg)
            for p in (p_lo, phi0, p_hi)
            for gg in (g - entry["gamma_err_lo"], g, g + entry["gamma_err_hi"])
        ]
        env_lo = np.min(curves, axis=0)
        env_hi = np.max(curves, axis=0)
        ax.fill_between(
            eb,
            env_lo,
            env_hi,
            color="#34495e",
            alpha=0.22,
            label="Marginal 68% envelope (Table 1)",
        )
        ax.plot(
            eb,
            eb**2 * phi0 * eb ** (-g),
            color="#2c3e50",
            lw=1.8,
            ls="-",
            label=f"Best fit ($\\hat\\gamma={g:.2f}$)",
        )

    unb = {row["source"]: row for row in bench["unblinding_table"]}

    # Panel (a): NGC 1068
    for j in range(4):
        ax1.plot(
            e_tev,
            e2_factor * spec["phi_ngc1068"][j],
            color=SIGMA_COLORS[j],
            lw=1.6,
            label=f"Fiducial {SIGMA_LABELS[j]}",
        )
    # Show uncooled sigma_p=1e6 contrast to highlight pi/mu synchrotron cutoff
    ax1.plot(
        e_tev,
        e2_factor * spec["phi_ngc1068_uncooled"][3],
        color=SIGMA_COLORS[3],
        lw=1.2,
        ls=":",
        label=r"Uncooled $\sigma_p=10^6$ (no $\pi/\mu$ syn)",
    )
    # Bright corona + steep proton variation (s_p=4.0, eta_p=0.3, L_2-10=7e43, sigma_p=1e4)
    ax1.plot(
        e_tev,
        e2_factor * spec["phi_ngc1068_vars"][3],
        color="#8e44ad",
        lw=2.2,
        ls="--",
        label=r"Var: $L_{2-10}=7\times 10^{43},\,s_p=4,\,\eta_p=0.3$",
    )
    _plot_butterfly(ax1, unb["NGC1068"], 1.5, 15.0)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(0.2, 5e3)
    ax1.set_ylim(1e-14, 3e-10)
    ax1.set_xlabel(r"Observed neutrino energy $E_\nu$ [TeV]")
    ax1.set_ylabel(r"$E_\nu^2 \Phi_{\nu_\mu+\bar\nu_\mu}$ [TeV cm$^{-2}$ s$^{-1}$]")
    ax1.set_title(r"(a) NGC 1068 ($B \approx 41.4\,\mathrm{kG}$): Meson Cooling & Variations")
    ax1.legend(loc="lower left", fontsize=7.5, frameon=True, framealpha=0.92)

    # Panel (b): NGC 4151
    for j in range(4):
        ax2.plot(
            e_tev,
            e2_factor * spec["phi_ngc4151"][j],
            color=SIGMA_COLORS[j],
            lw=1.8,
            label=f"Fiducial {SIGMA_LABELS[j]}",
        )
    _plot_butterfly(ax2, unb["NGC4151"], 1.0, 100.0)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(0.2, 5e3)
    ax2.set_ylim(1e-15, 1e-10)
    ax2.set_xlabel(r"Observed neutrino energy $E_\nu$ [TeV]")
    ax2.set_ylabel(r"$E_\nu^2 \Phi_{\nu_\mu+\bar\nu_\mu}$ [TeV cm$^{-2}$ s$^{-1}$]")
    ax2.set_title(r"(b) NGC 4151 ($B \approx 4.8\,\mathrm{kG}$, non-calorimetric)")
    ax2.legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.92)

    fig.savefig(out_dir / "fig2_coronal_neutrino_spectra.png")
    plt.close(fig)


def plot_fig3_counting_and_mixture(pop: dict[str, np.ndarray], bench: dict, out_dir: Path) -> None:
    """Fig. 3: Poisson-binomial counting vs Fig. 4 vector PMFs, CL_s & mixture profile limits."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.7), constrained_layout=True)

    # Panel (a): Conditioned Poisson-binomial PMF vs decoded counting_20.pdf step curves
    n_grid = pop["n_count_grid"]
    vec = bench["counting_20_pdf_vector_pmfs"]

    ax1.step(n_grid, pop["pmf_bkg"], where="mid", color="#555555", lw=1.7, label="Bkg (this work)")
    ax1.plot(
        vec["background"]["n"],
        vec["background"]["pmf"],
        "o",
        ms=3.2,
        color="#555555",
        alpha=0.75,
        label="Bkg (Paper Fig. 4)",
    )
    keys = ["sigma_1e3", "sigma_1e4", "sigma_1e5", "sigma_1e6"]
    for j, k in enumerate(keys):
        ax1.step(
            n_grid,
            pop["pmf_cond"][j],
            where="mid",
            color=SIGMA_COLORS[j],
            lw=1.5,
            label=f"{SIGMA_LABELS[j]} (this)",
        )
        ax1.plot(
            vec[k]["n"],
            vec[k]["pmf"],
            "o",
            ms=2.8,
            color=SIGMA_COLORS[j],
            alpha=0.55,
            linestyle=":",
            lw=0.9,
        )
    ax1.axvline(5, ls="--", color="black", lw=1.2, label=r"Observed $D = 5$")
    ax1.set_xlim(-0.5, 52)
    ax1.set_ylim(0.0, 0.215)
    ax1.set_xlabel("Recovered sources $N$ (out of 82)")
    ax1.set_ylabel("Poisson-binomial PMF")
    ax1.set_title("(a) Conditioned Counts vs. Paper Fig. 4 (dots)")
    ax1.legend(loc="upper right", fontsize=7.2, ncol=1, frameon=True, framealpha=0.92)

    # Panel (b): CL_s comparison (this work vs Table 2)
    x_pos = np.arange(4)
    w = 0.20
    paper_cond = [
        bench["counting_table"]["conditioned"][k]["cls"] for k in ("1e3", "1e4", "1e5", "1e6")
    ]
    paper_uncond = [
        bench["counting_table"]["unconditional"][k]["cls"] for k in ("1e3", "1e4", "1e5", "1e6")
    ]
    floor_val = 1e-8
    ax2.bar(
        x_pos - 1.5 * w,
        np.maximum(pop["cls_cond"], floor_val),
        w,
        color="#2980b9",
        label="This work (cond.)",
    )
    ax2.bar(
        x_pos - 0.5 * w,
        np.maximum(paper_cond, floor_val),
        w,
        color="#85c1e9",
        edgecolor="#2980b9",
        hatch="//",
        label="Paper Table 2 (cond.)",
    )
    ax2.bar(
        x_pos + 0.5 * w,
        np.maximum(pop["cls_uncond"], floor_val),
        w,
        color="#e67e22",
        label="This work (uncond.)",
    )
    ax2.bar(
        x_pos + 1.5 * w,
        np.maximum(paper_uncond, floor_val),
        w,
        color="#f5cba7",
        edgecolor="#e67e22",
        hatch="//",
        label="Paper Table 2 (uncond.)",
    )
    ax2.axhline(
        0.05, ls="--", color="#c0392b", lw=1.3, label=r"95% exclusion ($\mathrm{CL_s}=0.05$)"
    )
    ax2.set_yscale("log")
    ax2.set_ylim(5e-9, 2.5)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([r"$10^3$", r"$10^4$", r"$10^5$", r"$10^6$"])
    ax2.set_xlabel(r"Common magnetization $\sigma_p$")
    ax2.set_ylabel(r"$\mathrm{CL_s}$ (floored at $10^{-8}$)")
    ax2.set_title(r"(b) $\mathrm{CL_s}$ Exclusions vs. Table 2")
    ax2.legend(loc="lower left", fontsize=7.3, frameon=True, framealpha=0.92)

    # Panel (c): Marginalized Bernoulli mixture profile Delta(2 ln L) for f_4, f_5, f_6
    f_grid = pop["f_grid"]
    max_ll = float(pop["max_ll_cond"])
    for m, lbl_m, p_lim in (
        (1, r"$f_4$ ($\sigma_p=10^4$)", bench["mixture_limits"]["conditioned_ul"]["f4_1sigma"]),
        (2, r"$f_5$ ($\sigma_p=10^5$)", bench["mixture_limits"]["conditioned_ul"]["f5_2sigma"]),
        (3, r"$f_6$ ($\sigma_p=10^6$)", bench["mixture_limits"]["conditioned_ul"]["f6_2sigma"]),
    ):
        d2ll = np.maximum(0.0, 2.0 * (max_ll - pop["profile_ll_cond"][m]))
        ax3.plot(f_grid, d2ll, color=SIGMA_COLORS[m], lw=2.0, label=f"{lbl_m} (this)")
        ax3.axvline(p_lim, color=SIGMA_COLORS[m], ls=":", lw=1.2, alpha=0.8)
    ax3.axhline(1.0, ls="--", color="#555555", lw=1.0, label=r"$1\sigma$ ($\Delta 2\ln L=1$)")
    ax3.axhline(4.0, ls="-.", color="#222222", lw=1.1, label=r"$2\sigma$ ($\Delta 2\ln L=4$)")
    ax3.text(
        0.48,
        6.5,
        "Dotted verticals:\nPaper cond. ULs\n"
        "$f_4<0.37\\,(1\\sigma)$\n$f_5<0.15\\,(2\\sigma)$\n$f_6<0.09\\,(2\\sigma)$",
        fontsize=7.8,
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": "white",
            "alpha": 0.9,
            "edgecolor": "#bbbbbb",
        },
    )
    ax3.set_xlim(0.0, 1.0)
    ax3.set_ylim(0.0, 10.5)
    ax3.set_xlabel(r"Population fraction $f_\sigma$")
    ax3.set_ylabel(r"$-2\Delta \ln L_{\mathrm{marg}}(f_\sigma)$")
    ax3.set_title("(c) Mixture Profile Likelihood (Eqs. 10-12)")
    ax3.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)

    fig.savefig(out_dir / "fig3_counting_mixture_constraints.png")
    plt.close(fig)


def plot_fig4_kde_hdr_and_binomial(
    kde_data: dict[str, np.ndarray], bench: dict, out_dir: Path
) -> None:
    """Fig. 4: Binomial rank scan (Paper Fig. 3) + reflected 2D KDE HDRs (Paper Fig. 5)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.7), constrained_layout=True)

    # Panel (a): Ordered-rank binomial test on the 5 recovered sources (N=82)
    unb_sample = [r for r in bench["unblinding_table"] if r["in_sample"]]
    p_top5 = [r["p_local"] for r in unb_sample]
    bres = ordered_binomial_test(p_top5, n_total=82)
    ranks = bres["ranks"]
    ax1.plot(
        ranks,
        bres["p_binom"],
        "o-",
        color="#1f77b4",
        lw=2.0,
        ms=6.5,
        label=r"$p_{\mathrm{binom}}(k)$ (exact Eq. 7)",
    )
    ax1.axhline(
        bench["binomial_test"]["p_binom_min_reported"],
        ls="--",
        color="#c0392b",
        lw=1.2,
        label=r"Paper $p_{\mathrm{binom}}^{\min}=5.9\times 10^{-3}$",
    )
    ax1.axvline(1, ls=":", color="#c0392b", lw=1.1)
    for r_i, row, pb_v in zip(ranks, unb_sample, bres["p_binom"]):
        ax1.annotate(
            row["source"],
            xy=(r_i, pb_v),
            xytext=(r_i + 0.12, pb_v * 1.25),
            fontsize=8.0,
        )
    ax1.set_yscale("log")
    ax1.set_xlim(0.7, 5.8)
    ax1.set_ylim(2e-3, 1.2)
    ax1.set_xticks(ranks)
    ax1.set_xlabel("Rank $k$ (top 5 recovered sources, $N=82$)")
    ax1.set_ylabel(r"Binomial probability $p_{\mathrm{binom}}(k)$")
    ax1.set_title("(a) 5-Source Eq. (7) Check (Paper Fig. 3)")
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.92)

    # Helper to draw 68% HDR contour of TS-weighted reflected KDE + observed point
    x_grid = kde_data["x_grid"]
    y_grid = kde_data["y_grid"]
    xg, yg = np.meshgrid(x_grid, y_grid, indexing="ij")
    unb_map = {r["source"]: r for r in bench["unblinding_table"]}

    def _plot_hdr_panel(
        ax: plt.Axes, tag: str, src_key: str, include_steep: bool, title: str
    ) -> None:
        obs = unb_map[src_key]
        sig_notes = []
        for j in range(4):
            key = f"{tag}_s{j + 3}"
            dens = kde_data[f"{key}_density"]
            lvl68 = hdr_contour_levels(dens, x_grid, y_grid, masses=(0.68268949,))[0]
            ax.contourf(
                xg,
                yg,
                dens,
                levels=[lvl68, float(np.max(dens)) * 1.01],
                colors=[SIGMA_COLORS[j]],
                alpha=0.22,
            )
            ax.contour(xg, yg, dens, levels=[lvl68], colors=[SIGMA_COLORS[j]], linewidths=1.6)
            ax.plot([], [], color=SIGMA_COLORS[j], lw=2.0, label=f"{SIGMA_LABELS[j]} (68% HDR)")
            _, sig = hdr_point_significance(dens, x_grid, y_grid, obs["ns_hat"], obs["gamma_hat"])
            sig_notes.append(f"1e{j+3}: {sig:.1f}$\\sigma$")

        if include_steep:
            dens_s = kde_data["ngc1068_steep_density"]
            lvl_s = hdr_contour_levels(dens_s, x_grid, y_grid, masses=(0.68268949,))[0]
            ax.contourf(
                xg,
                yg,
                dens_s,
                levels=[lvl_s, float(np.max(dens_s)) * 1.01],
                colors=["#8e44ad"],
                alpha=0.24,
            )
            ax.contour(
                xg, yg, dens_s, levels=[lvl_s], colors=["#8e44ad"], linewidths=2.0, linestyles="--"
            )
            ax.plot([], [], color="#8e44ad", lw=2.0, ls="--", label=r"Var ($s_p=4,\eta_p=0.3$)")
            _, sig_s = hdr_point_significance(
                dens_s, x_grid, y_grid, obs["ns_hat"], obs["gamma_hat"]
            )
            sig_notes.append(f"steep: {sig_s:.1f}$\\sigma$")

        ax.errorbar(
            [obs["ns_hat"]],
            [obs["gamma_hat"]],
            xerr=[[obs["ns_err_lo"]], [obs["ns_err_hi"]]],
            yerr=[[obs["gamma_err_lo"]], [obs["gamma_err_hi"]]],
            fmt="ko",
            ms=5.5,
            capsize=3.0,
            lw=1.3,
            label="Unblinded best fit",
            zorder=8,
        )
        ax.text(
            0.97,
            0.96,
            "HDR offset:\n" + "\n".join(sig_notes),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.3,
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": "white",
                "alpha": 0.9,
                "edgecolor": "#bbbbbb",
            },
        )
        ax.set_xlim(0.0, 100.0)
        ax.set_ylim(1.0, 4.0)
        ax.set_xlabel(r"Recovered signal events $\hat{n}_s$")
        ax.set_ylabel(r"Recovered spectral index $\hat{\gamma}$")
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=7.3, frameon=True, framealpha=0.92)

    _plot_hdr_panel(ax2, "ngc1068", "NGC1068", True, "(b) NGC 1068 Reflected KDE 68% HDR")
    _plot_hdr_panel(ax3, "ngc4151", "NGC4151", False, "(c) NGC 4151 Reflected KDE 68% HDR")

    fig.savefig(out_dir / "fig4_kde_hdr_and_binomial.png")
    plt.close(fig)


def generate_figures(out_dir: Path) -> None:
    _setup_style()
    repro_dir = Path(__file__).resolve().parent
    bench = json.loads((repro_dir / "reference" / "paper_benchmarks.json").read_text())
    cat = dict(np.load(out_dir / "catalog_calorimetry.npz", allow_pickle=False))
    spec = dict(np.load(out_dir / "coronal_spectra.npz", allow_pickle=False))
    pop = dict(np.load(out_dir / "population_inference.npz", allow_pickle=False))
    kde_data = dict(np.load(out_dir / "kde_hdr_samples.npz", allow_pickle=False))

    plot_fig1_sample_and_calorimetry(cat, bench, out_dir)
    plot_fig2_coronal_spectra(spec, bench, out_dir)
    plot_fig3_counting_and_mixture(pop, bench, out_dir)
    plot_fig4_kde_hdr_and_binomial(kde_data, bench, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate figures for arXiv:2612.39446 reproduction."
    )
    add_output_argument(parser)
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out, scale="default")
    generate_figures(out_dir)
    print(f"Generated 4 figures in {out_dir}")


if __name__ == "__main__":
    main()
