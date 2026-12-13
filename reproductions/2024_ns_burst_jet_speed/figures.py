"""Generate publication-quality figures for the Russell et al. (2024) reproduction.

Reads results.npz from outputs/ (or --out) and writes:
- fig1_synthetic_burst_stack_zdcf.png
- fig2_lag_frequency_and_posterior.png
- fig3_systematics_and_jet_population.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

from astrolab._io import add_output_argument, output_directory

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 160,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def _plot_fig1(d: np.lib.npyio.NpzFile, out_dir: Path) -> Path:
    """Fig. 1: 10-burst synthetic stack + Alexander ZDCF & Eq. (13) peak recovery."""
    fig = plt.figure(figsize=(12.2, 7.6), constrained_layout=True)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.05, 1.15])

    # Top panel: stacked X-ray + 9 GHz + 5.5 GHz light curves
    ax_top = fig.add_subplot(gs[0, :])
    t = d["syn_t_min"]
    mask = (t >= -10.0) & (t <= 26.0)
    tm = t[mask]
    ax_top.errorbar(
        tm,
        d["syn_r9_stack"][mask] * 1e3,
        yerr=d["syn_r9_err"][mask] * 1e3,
        fmt="o-",
        ms=3.5,
        lw=1.3,
        color="#1f77b4",
        label="9 GHz stacked radio (mJy -> uJy)",
    )
    ax_top.errorbar(
        tm,
        d["syn_r55_stack"][mask] * 1e3,
        yerr=d["syn_r55_err"][mask] * 1e3,
        fmt="s-",
        ms=3.5,
        lw=1.3,
        color="#d62728",
        label="5.5 GHz stacked radio",
    )
    ax_top.axvline(0.0, color="#444444", ls=":", lw=1.1)
    ax_top.axvline(2.5, color="#1f77b4", ls="--", lw=1.0, alpha=0.65)
    ax_top.axvline(3.5, color="#d62728", ls="--", lw=1.0, alpha=0.65)
    ax_top.axvline(10.0, color="#888888", ls="-.", lw=0.9, alpha=0.65)
    ax_top.text(10.3, 1290, "2 truncated bursts drop (N: 10 -> 8)", fontsize=8.3, color="#555555")
    ax_top.set_xlim(-10.0, 26.0)
    ax_top.set_ylim(680.0, 1400.0)
    ax_top.set_xlabel("Time since X-ray burst onset (min)")
    ax_top.set_ylabel("Radio flux density (uJy)")
    ax_top.set_title(
        "(a) Cold 10-Burst Synthetic 4U 1728-34 Stack (1-min cadence; injected lags 2.5 & 3.5 min)"
    )

    ax_x = ax_top.twinx()
    ax_x.step(
        tm,
        d["syn_x_stack"][mask],
        where="mid",
        color="#e69f00",
        lw=1.6,
        alpha=0.85,
        label="X-ray burst (counts/s, right axis)",
    )
    ax_x.set_ylabel("X-ray count rate (arb. counts/s)", color="#b37400")
    ax_x.tick_params(axis="y", colors="#b37400")
    ax_x.grid(False)
    ax_x.set_ylim(-5.0, 105.0)

    h1, l1 = ax_top.get_legend_handles_labels()
    h2, l2 = ax_x.get_legend_handles_labels()
    ax_top.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.92)

    # Bottom 3 panels: ZDCF + Eq. (13) peak likelihood + ICCF + null control
    specs = [
        ("x9", "(b) X-ray -> 9 GHz", "#1f77b4", 0),
        ("x55", "(c) X-ray -> 5.5 GHz", "#d62728", 1),
        ("r955", "(d) 9 GHz -> 5.5 GHz", "#2ca02c", 2),
    ]
    mc_peaks = d["mc_zdcf_peaks"]
    mc_cov = d["mc_zdcf_covered"]
    inj = d["syn_injected_peak_lags"]
    noiseless = d["syn_noiseless_ccf_lags"]

    for col, (k, title, color, idx) in enumerate(specs):
        ax = fig.add_subplot(gs[1, col])
        lags = d[f"zdcf_{k}_lags"]
        r = d[f"zdcf_{k}_r"]
        r_lo = d[f"zdcf_{k}_r_lo"]
        r_hi = d[f"zdcf_{k}_r_hi"]
        pk = d[f"zdcf_{k}_peak"]  # [peak, err_lo, err_hi]

        ax.plot(
            d[f"null_{k}_lags"],
            d[f"null_{k}_r"],
            color="#999999",
            lw=1.0,
            alpha=0.75,
            label="Off-burst null ZDCF",
        )
        ax.plot(
            d[f"iccf_{k}_lags"],
            d[f"iccf_{k}_r"],
            color="#333333",
            ls="--",
            lw=1.1,
            alpha=0.8,
            label="Linear ICCF",
        )
        ax.errorbar(
            lags,
            r,
            yerr=[r_lo, r_hi],
            fmt="o-",
            ms=3.8,
            lw=1.2,
            capsize=2.0,
            color=color,
            label="Alexander ZDCF",
        )
        ax.axvspan(pk[0] - pk[1], pk[0] + pk[2], color=color, alpha=0.16, label="Eq. (13) 1-sigma")
        ax.axvline(pk[0], color=color, ls="-", lw=1.2)
        ax.axvline(inj[idx], color="#111111", ls=":", lw=1.1, label="Injected peak")

        mc_mean = float(np.mean(mc_peaks[:, idx]))
        mc_std = float(np.std(mc_peaks[:, idx]))
        cov_pct = 100.0 * float(np.mean(mc_cov[:, idx]))
        ax.text(
            0.03,
            0.04,
            (
                f"ZDCF: {pk[0]:+.2f} +{pk[2]:.2f}/-{pk[1]:.2f} min\n"
                f"Noiseless CCF: {noiseless[idx]:+.2f} min\n"
                f"MC ({len(mc_peaks)}): {mc_mean:+.2f} +/- {mc_std:.2f} (cov {cov_pct:.0f}%)"
            ),
            transform=ax.transAxes,
            fontsize=7.8,
            va="bottom",
            ha="left",
            bbox={
                "boxstyle": "round,pad=0.28",
                "facecolor": "white",
                "alpha": 0.9,
                "edgecolor": "#cccccc",
            },
        )
        ax.set_xlim(-12.0, 12.0)
        ax.set_ylim(-0.75, 1.12)
        ax.set_xlabel("Time lag (min)")
        if col == 0:
            ax.set_ylabel("Correlation coefficient r")
        ax.set_title(title)
        if col == 0:
            ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.9)

    out_path = out_dir / "fig1_synthetic_burst_stack_zdcf.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig2(d: np.lib.npyio.NpzFile, out_dir: Path) -> Path:
    """Fig. 2: ED Table 4 lag-frequency fit, slope-only likelihood, and beta_jet posterior."""
    fig = plt.figure(figsize=(12.2, 8.2), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.0])

    # Top-left: split into main lag-dxi panel + residual chi sub-panel
    gs_tl = gs[0, 0].subgridspec(2, 1, height_ratios=[3.2, 1.0], hspace=0.06)
    ax_fit = fig.add_subplot(gs_tl[0, 0])
    ax_res = fig.add_subplot(gs_tl[1, 0], sharex=ax_fit)

    dxi = d["ed4_dxi_ghz_inv"]
    y_obs = d["ed4_lag_min"]
    e_lo = d["ed4_err_lo_min"]
    e_hi = d["ed4_err_hi_min"]
    dxi_c = d["dxi_curve"]
    sq_dop = d["slope_quantiles_rl_doppler"]  # [2.5, 15, 50, 85, 97.5]
    sq_p26 = d["slope_quantiles_rl_p26"]

    ax_fit.fill_between(
        dxi_c,
        sq_dop[0] * dxi_c,
        sq_dop[4] * dxi_c,
        color="#ff7f0e",
        alpha=0.14,
        label="R&L+Doppler 95%",
    )
    ax_fit.fill_between(
        dxi_c,
        sq_dop[1] * dxi_c,
        sq_dop[3] * dxi_c,
        color="#ff7f0e",
        alpha=0.30,
        label="R&L+Doppler 68%",
    )
    ax_fit.plot(dxi_c, sq_dop[2] * dxi_c, color="#d95f02", lw=2.0, label="R&L+Doppler median")
    ax_fit.plot(
        dxi_c, sq_p26[2] * dxi_c, color="#1f77b4", ls="--", lw=1.4, label="R&L static (p=2.6)"
    )
    ax_fit.errorbar(
        dxi,
        y_obs,
        yerr=[e_lo, e_hi],
        fmt="ko",
        ms=6.0,
        capsize=3.0,
        lw=1.4,
        zorder=5,
        label="ED Table 4 stacked lags",
    )
    labels_pt = ["9 -> 5.5 GHz", "X -> 9 GHz", "X -> 5.5 GHz"]
    order_pt = [2, 0, 1]
    offsets = [(0.004, -0.55), (-0.015, 0.85), (-0.038, 0.85)]
    for (idx, txt), (dx_o, dy_o) in zip(zip(order_pt, labels_pt), offsets):
        ax_fit.annotate(
            txt,
            (dxi[idx], y_obs[idx]),
            xytext=(dxi[idx] + dx_o, y_obs[idx] + dy_o),
            fontsize=8.0,
            color="#222222",
        )
    ax_fit.set_xlim(0.0, 0.20)
    ax_fit.set_ylim(0.0, 5.4)
    ax_fit.set_ylabel("Time lag (min)")
    ax_fit.set_title("(a) Multi-Band Lag vs. Inverse Frequency (ED Table 4)")
    ax_fit.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.92)
    plt.setp(ax_fit.get_xticklabels(), visible=False)

    # Residuals chi for R&L+Doppler median line
    y_med = sq_dop[2] * dxi
    sig_used = np.where(y_med >= y_obs, e_hi, e_lo)
    chi = (y_obs - y_med) / sig_used
    ax_res.axhline(0.0, color="#444444", ls=":", lw=1.0)
    ax_res.plot(dxi, chi, "ko", ms=5.0)
    ax_res.set_ylim(-2.5, 2.5)
    ax_res.set_yticks([-2, 0, 2])
    ax_res.set_xlabel(r"$\Delta\xi = \nu_2^{-1} - \nu_1^{-1}\ (\mathrm{GHz}^{-1})$")
    ax_res.set_ylabel(r"$\chi$")

    # Top-right: slope-only likelihood before imposing Z prior
    ax_sl = fig.add_subplot(gs[0, 1])
    sg = d["slope_grid"]
    ax_sl.plot(sg, d["slope_pdf_split"], color="#d95f02", lw=2.0, label="3-pair split-normal")
    ax_sl.plot(
        sg, d["slope_pdf_sym"], color="#1f77b4", ls="--", lw=1.5, label="3-pair symmetric Gaussian"
    )
    ax_sl.plot(
        sg,
        d["slope_pdf_rank2"],
        color="#2ca02c",
        ls="-.",
        lw=1.6,
        label=r"Rank-2 correlated ($\rho=0.5$)",
    )
    s_unw = float(d["slope_unweighted"])
    ax_sl.axvline(s_unw, color="#444444", ls=":", lw=1.3, label=f"Unweighted OLS ({s_unw:.2f})")
    ax_sl.set_xlim(4.0, 38.0)
    ax_sl.set_xlabel(r"Lag slope $s = \tau / \Delta\xi\ (\mathrm{min\,GHz})$")
    ax_sl.set_ylabel("Likelihood density (normalized)")
    ax_sl.set_title("(b) Scale-Free Slope Likelihood (Prior to $Z$ Calibration)")
    ax_sl.legend(loc="upper right", fontsize=8.2, frameon=True, framealpha=0.92)

    # Bottom-left: Bayesian beta_jet posterior comparing C1 models + deterministic check
    ax_b = fig.add_subplot(gs[1, 0])
    bc = d["beta_hist_centers"]
    b_p26 = d["summary_beta_rl_p26"]
    b_dop = d["summary_beta_rl_doppler"]
    b_brd = d["summary_beta_rl_broad_p"]
    b_prs = d["summary_beta_prose_zbase"]
    ax_b.axvspan(
        0.38 - 0.08,
        0.38 + 0.11,
        color="#cccccc",
        alpha=0.45,
        label=r"Russell+24 ($0.38^{+0.11}_{-0.08}$)",
    )
    ax_b.axvline(0.38, color="#555555", ls=":", lw=1.2)
    ax_b.plot(
        bc,
        d["beta_pdf_rl_doppler"],
        color="#d95f02",
        lw=2.1,
        label=rf"R&L + Doppler (${b_dop[0]:.3f}^{{+{b_dop[2]:.3f}}}_{{-{b_dop[1]:.3f}}}$)",
    )
    ax_b.plot(
        bc,
        d["beta_pdf_rl_p26"],
        color="#1f77b4",
        lw=1.8,
        label=rf"R&L static $p=2.6$ (${b_p26[0]:.3f}^{{+{b_p26[2]:.3f}}}_{{-{b_p26[1]:.3f}}}$)",
    )
    ax_b.plot(
        bc,
        d["beta_pdf_rl_broad_p"],
        color="#7570b3",
        ls="--",
        lw=1.5,
        label=rf"R&L broad $p$ (${b_brd[0]:.3f}^{{+{b_brd[2]:.3f}}}_{{-{b_brd[1]:.3f}}}$)",
    )
    ax_b.plot(
        bc,
        d["beta_pdf_prose_zbase"],
        color="#d62728",
        ls="-.",
        lw=1.7,
        label=(
            rf"Prose $z_{{\rm base}}=1.3\times10^8$ cm "
            rf"(${b_prs[0]:.3f}^{{+{b_prs[2]:.3f}}}_{{-{b_prs[1]:.3f}}}$)"
        ),
    )
    ax_b.set_xlim(0.05, 0.88)
    ax_b.set_xlabel(r"Compact jet bulk speed $\beta_{\rm jet} = v/c$")
    ax_b.set_ylabel("Posterior probability density")
    ax_b.set_title("(c) Jet Speed Posterior & $C_1$ Scale Calibration Audit")
    ax_b.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.92)

    # Bottom-right: Deterministic 2D quadrature vs. Importance-sampled Gamma posterior
    ax_g = fig.add_subplot(gs[1, 1])
    gg = d["det_gamma_grid"]
    g_det = d["det_gamma_summary_rl_p26"]
    g_mc = d["summary_gamma_rl_p26"]
    g_dop = d["summary_gamma_rl_doppler"]
    ax_g.axvspan(
        1.08 - 0.03,
        1.08 + 0.06,
        color="#cccccc",
        alpha=0.45,
        label=r"Russell+24 ($\Gamma=1.08^{+0.06}_{-0.03}$)",
    )
    ax_g.plot(
        gg,
        d["det_gamma_pdf_rl_p26"],
        color="#1f77b4",
        lw=2.2,
        label=rf"Det. 2D quadrature (${g_det[0]:.3f}^{{+{g_det[2]:.3f}}}_{{-{g_det[1]:.3f}}}$)",
    )
    # Transform beta_pdf_rl_p26 onto Gamma via Jacobian d(beta)/d(Gamma) = 1 / (beta * Gamma^3)
    g_from_bc = 1.0 / np.sqrt(1.0 - bc**2)
    pdf_g_mc = d["beta_pdf_rl_p26"] / (bc * g_from_bc**3)
    ax_g.plot(
        g_from_bc,
        pdf_g_mc,
        "o",
        ms=3.2,
        color="#111111",
        alpha=0.75,
        label=rf"Importance MC (${g_mc[0]:.3f}^{{+{g_mc[2]:.3f}}}_{{-{g_mc[1]:.3f}}}$)",
    )
    pdf_g_dop = d["beta_pdf_rl_doppler"] / (bc * g_from_bc**3)
    ax_g.plot(
        g_from_bc,
        pdf_g_dop,
        color="#d95f02",
        lw=1.7,
        ls="--",
        label=rf"R&L + Doppler (${g_dop[0]:.3f}^{{+{g_dop[2]:.3f}}}_{{-{g_dop[1]:.3f}}}$)",
    )
    ax_g.set_xlim(1.0, 1.65)
    ax_g.set_xlabel(r"Bulk Lorentz factor $\Gamma_{\rm jet}$")
    ax_g.set_ylabel("Posterior probability density")
    ax_g.set_title("(d) Lorentz Factor Verification: MC vs. Deterministic Quadrature")
    ax_g.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)

    out_path = out_dir / "fig2_lag_frequency_and_posterior.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig3(d: np.lib.npyio.NpzFile, out_dir: Path) -> Path:
    """Fig. 3: Inclination degeneracy, systematic budget, and NS vs. BH jet context."""
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.2), constrained_layout=True)

    # Panel (a): (theta, beta) degeneracy & two-sided flux ratio contours
    ax0 = axes[0]
    th = d["deg_theta_deg"]
    bg = d["deg_beta_grid"]
    fr = d["deg_flux_ratio_map"]
    ax0.axvspan(
        25.0,
        53.0,
        color="#ffe8cc",
        alpha=0.55,
        label=r"4U 1728-34 $\theta$ prior ($25^\circ$–$53^\circ$)",
    )
    cs = ax0.contour(
        th, bg, fr, levels=[1.5, 2.0, 3.0, 4.0, 6.0, 10.0], colors="#666666", linewidths=0.9
    )
    ax0.clabel(cs, fmt=r"$F_{\rm a}/F_{\rm r}=%.1f$", fontsize=7.5, inline=True)
    ax0.plot(
        th,
        d["deg_beta_curve_rl"],
        color="#1f77b4",
        lw=2.2,
        label=r"$Z_{\rm RL}=1.89\times10^{22}$ cm Hz",
    )
    ax0.plot(
        th,
        d["deg_beta_curve_prose"],
        color="#d62728",
        ls="--",
        lw=2.0,
        label=r"$Z_{\rm prose}=7.8\times10^{21}$ cm Hz",
    )
    ax0.axhline(0.38, color="#333333", ls=":", lw=1.1)
    cj_diff = float(d["counterjet_max_rel_diff"])
    ax0.text(
        0.04,
        0.95,
        f"Maccarone (2022) counter-jet\ncancellation error: {cj_diff:.1e}",
        transform=ax0.transAxes,
        fontsize=7.8,
        va="top",
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "alpha": 0.9,
            "edgecolor": "#cccccc",
        },
    )
    ax0.set_xlim(5.0, 85.0)
    ax0.set_ylim(0.05, 0.88)
    ax0.set_xlabel(r"Jet inclination angle $\theta$ (deg)")
    ax0.set_ylabel(r"Jet speed $\beta_{\rm jet} = v/c$")
    ax0.set_title("(a) Inclination Degeneracy & Flux Ratio")
    ax0.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)

    # Panel (b): Systematic sensitivity forest plot for beta_jet
    ax1 = axes[1]
    rows = [
        ("Russell+24 (published)", np.array([0.38, 0.08, 0.11]), "#444444"),
        ("R&L + Doppler (this work)", d["summary_beta_rl_doppler"], "#d95f02"),
        ("R&L static p=2.6 (baseline)", d["summary_beta_rl_p26"], "#1f77b4"),
        ("Flat-in-beta prior", d["sens_beta_flat_beta"], "#2ca02c"),
        ("Rank-2 cov. (rho=0.5)", d["summary_beta_rank2"], "#17becf"),
        ("Broad p in (2.05, 5)", d["summary_beta_rl_broad_p"], "#7570b3"),
        ("Launch lag tau0=0.5 min", d["sens_beta_tau0_05"], "#8c564b"),
        ("Launch lag tau0=1.0 min", d["sens_beta_tau0_10"], "#8c564b"),
        ("Opacity q=0.95 (-5%)", d["sens_beta_q095"], "#e377c2"),
        ("Opacity q=1.05 (+5%)", d["sens_beta_q105"], "#e377c2"),
        ("Prose z_base=1.3e8 cm", d["summary_beta_prose_zbase"], "#d62728"),
    ]
    y_pos = np.arange(len(rows))[::-1]
    ax1.axvspan(0.38 - 0.08, 0.38 + 0.11, color="#dddddd", alpha=0.55)
    for y, (lbl, vals, col) in zip(y_pos, rows):
        ax1.errorbar(
            vals[0],
            y,
            xerr=[[vals[1]], [vals[2]]],
            fmt="o",
            ms=5.5,
            lw=1.6,
            capsize=3.0,
            color=col,
        )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=8.2)
    ax1.set_xlim(0.10, 0.85)
    ax1.set_xlabel(r"Inferred $\beta_{\rm jet}$ (median, 15th–85th pct)")
    ax1.set_title("(b) Systematic Budget of Speed Inversion")

    # Panel (c): Compact-jet vs. discrete-ejecta speed context across NS and BH XRBs
    ax2 = axes[2]
    # Literature benchmarks clearly separating steady compact jets from discrete ejecta/shocks
    # Format: (name, beta_mid, err_lo, err_hi, category, is_lower_limit)
    pop = [
        (
            "4U 1728-34 (NS, R&L+Dop)",
            float(d["summary_beta_rl_doppler"][0]),
            float(d["summary_beta_rl_doppler"][1]),
            float(d["summary_beta_rl_doppler"][2]),
            "ns_compact",
            False,
        ),
        ("4U 1728-34 (NS, Russell+24)", 0.38, 0.08, 0.11, "ns_compact", False),
        ("Cyg X-1 (BH, Tetarenko+19)", 0.92, 0.06, 0.04, "bh_compact", False),
        ("MAXI J1820+070 (BH, Tetarenko+21)", 0.77, 0.09, 0.07, "bh_compact", False),
        ("V404 Cyg (BH, Tetarenko+19)", 0.60, 0.15, 0.15, "bh_compact", False),
        ("GX 339-4 (BH, Casella+10)", 0.87, 0.00, 0.08, "bh_compact", True),
        ("Sco X-1 (NS, Fomalont+01)", 0.45, 0.12, 0.12, "ns_knot", False),
        ("Cir X-1 (NS, Fender+04)", 0.95, 0.05, 0.04, "ns_knot", True),
    ]
    yp = np.arange(len(pop))[::-1]
    cat_style = {
        "ns_compact": ("#d95f02", "o", "NS compact jet (lag)"),
        "bh_compact": ("#1f77b4", "s", "BH compact jet (lag)"),
        "ns_knot": ("#2ca02c", "^", "NS discrete knot/shock"),
    }
    seen_cats: set[str] = set()
    for y, (name, bm, lo, hi, cat, is_lim) in zip(yp, pop):
        col, mk, cat_lbl = cat_style[cat]
        lbl = cat_lbl if cat not in seen_cats else None
        seen_cats.add(cat)
        if is_lim:
            ax2.errorbar(
                bm,
                y,
                xerr=[[0.0], [hi]],
                fmt=mk,
                ms=6.0,
                lw=1.6,
                color=col,
                xuplims=False,
                xlolims=True,
                label=lbl,
            )
        else:
            ax2.errorbar(
                bm, y, xerr=[[lo], [hi]], fmt=mk, ms=6.0, lw=1.6, capsize=3.0, color=col, label=lbl
            )
    ax2.axvline(0.50, color="#888888", ls="--", lw=0.9, alpha=0.7)
    ax2.text(0.515, 6.2, r"NS $v_{\rm esc}\approx0.5c$", fontsize=8.0, color="#555555")
    ax2.set_yticks(yp)
    ax2.set_yticklabels([p[0] for p in pop], fontsize=8.0)
    ax2.set_xlim(0.15, 1.03)
    ax2.set_xlabel(r"Jet / ejecta speed $\beta = v/c$")
    ax2.set_title("(c) NS vs. BH Jet Speeds by Class")
    ax2.legend(loc="lower left", fontsize=7.5, frameon=True, framealpha=0.92)

    out_path = out_dir / "fig3_systematics_and_jet_population.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render figures for Russell et al. (2024) reproduction."
    )
    parser.add_argument("--scale", choices=("test", "default", "paper"), default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out, scale=args.scale)
    data = np.load(out_dir / "results.npz")
    p1 = _plot_fig1(data, out_dir)
    p2 = _plot_fig2(data, out_dir)
    p3 = _plot_fig3(data, out_dir)
    print(f"Rendered figures:\n  {p1}\n  {p2}\n  {p3}")


if __name__ == "__main__":
    main()
