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
        "axes.titlesize": 10.8,
        "axes.labelsize": 10,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 160,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def _plot_fig1(d: np.lib.npyio.NpzFile, out_dir: Path) -> Path:
    """Fig. 1: 10-burst synthetic stack + exact Alexander Eq. (13) ZDCF recovery."""
    fig = plt.figure(figsize=(12.4, 7.8), constrained_layout=True)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.05, 1.18])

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
        label=r"9 GHz stacked radio ($\mu\mathrm{Jy}$)",
    )
    ax_top.errorbar(
        tm,
        d["syn_r55_stack"][mask] * 1e3,
        yerr=d["syn_r55_err"][mask] * 1e3,
        fmt="s-",
        ms=3.5,
        lw=1.3,
        color="#d62728",
        label=r"5.5 GHz stacked radio ($\mu\mathrm{Jy}$)",
    )
    ax_top.axvline(0.0, color="#444444", ls=":", lw=1.1)
    ax_top.axvline(2.5, color="#1f77b4", ls="--", lw=1.0, alpha=0.65)
    ax_top.axvline(3.5, color="#d62728", ls="--", lw=1.0, alpha=0.65)
    ax_top.axvline(10.0, color="#888888", ls="-.", lw=0.9, alpha=0.65)
    ax_top.text(
        10.3,
        1185,
        r"2 truncated bursts drop ($N: 10 \to 8$ for $t > 10$ min)",
        fontsize=8.2,
        color="#555555",
    )
    ax_top.set_xlim(-10.0, 26.0)
    ax_top.set_ylim(680.0, 1410.0)
    ax_top.set_xlabel("Time since X-ray burst onset (min; 1-min exposure bins)")
    ax_top.set_ylabel(r"Radio flux density ($\mu\mathrm{Jy}$)")
    ax_top.set_title(
        "(a) Cold 10-Burst Synthetic 4U 1728-34 Stack "
        "(10 s X-ray burst + delayed radio flares, 1-min binned)"
    )

    ax_x = ax_top.twinx()
    ax_x.step(
        tm,
        d["syn_x_stack"][mask],
        where="mid",
        color="#e69f00",
        lw=1.6,
        alpha=0.88,
        label="X-ray burst (1-min binned rate, right axis)",
    )
    ax_x.set_ylabel("X-ray count rate (arb. counts/s)", color="#b37400")
    ax_x.tick_params(axis="y", colors="#b37400")
    ax_x.grid(False)
    ax_x.set_ylim(-5.0, max(105.0, float(np.max(d["syn_x_stack"][mask])) * 1.25))

    h1, l1 = ax_top.get_legend_handles_labels()
    h2, l2 = ax_x.get_legend_handles_labels()
    ax_top.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.92)

    specs = [
        ("x9", r"(b) X-ray $\to$ 9 GHz", "#1f77b4", 0),
        ("x55", r"(c) X-ray $\to$ 5.5 GHz", "#d62728", 1),
        ("r955", r"(d) 9 GHz $\to$ 5.5 GHz", "#2ca02c", 2),
    ]
    mc_peaks = d["mc_zdcf_peaks"]
    mc_cov_nl = d["mc_zdcf_covered_nl"]
    inj = d["syn_injected_peak_lags"]
    noiseless = d["syn_noiseless_ccf_lags"]
    null_q95 = d["null_white_max_r_q95"]

    for col, (k, title, color, idx) in enumerate(specs):
        ax = fig.add_subplot(gs[1, col])
        lags = d[f"zdcf_{k}_lags"]
        r = d[f"zdcf_{k}_r"]
        r_lo = d[f"zdcf_{k}_r_lo"]
        r_hi = d[f"zdcf_{k}_r_hi"]
        pk = d[f"zdcf_{k}_peak"]  # [peak, err_lo, err_hi, enclosed_prob]

        ax.axhline(null_q95[idx], color="#999999", ls=":", lw=1.0, label="95% white-null floor")
        ax.plot(
            d[f"null_{k}_lags"],
            d[f"null_{k}_r"],
            color="#aaaaaa",
            lw=0.9,
            alpha=0.70,
            label="Single off-burst null",
        )
        ax.plot(
            d[f"iccf_{k}_lags"],
            d[f"iccf_{k}_r"],
            color="#333333",
            ls="--",
            lw=1.1,
            alpha=0.80,
            label="Linear ICCF",
        )
        ax.errorbar(
            lags,
            r,
            yerr=[r_lo, r_hi],
            fmt="o-",
            ms=3.6,
            lw=1.2,
            capsize=2.0,
            color=color,
            label="Alexander ZDCF",
        )
        ax.axvspan(
            pk[0] - pk[1],
            pk[0] + pk[2],
            color=color,
            alpha=0.16,
            label="Eq. (13) fiducial interval",
        )
        ax.axvline(pk[0], color=color, ls="-", lw=1.2)
        ax.axvline(inj[idx], color="#111111", ls=":", lw=1.1, label="Injected peak")

        mc_mean = float(np.mean(mc_peaks[:, idx]))
        mc_sd = float(np.std(mc_peaks[:, idx]))
        cov_pct = 100.0 * float(np.mean(mc_cov_nl[:, idx]))
        ax.text(
            0.03,
            0.04,
            (
                f"ZDCF: {pk[0]:+.2f} +{pk[2]:.2f}/-{pk[1]:.2f} min\n"
                f"Noiseless CCF: {noiseless[idx]:+.2f} min\n"
                f"MC ({len(mc_peaks)}): {mc_mean:+.2f} +/- {mc_sd:.2f} (SD; cov {cov_pct:.0f}%)"
            ),
            transform=ax.transAxes,
            fontsize=7.4,
            va="bottom",
            ha="left",
            bbox={
                "boxstyle": "round,pad=0.26",
                "facecolor": "white",
                "alpha": 0.92,
                "edgecolor": "#cccccc",
            },
        )
        ax.set_xlim(-12.0, 12.0)
        ax.set_ylim(-0.72, 1.12)
        ax.set_xlabel("Time lag (min)")
        if col == 0:
            ax.set_ylabel("Correlation coefficient r")
        ax.set_title(title)
        if col == 0:
            ax.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.92)

    out_path = out_dir / "fig1_synthetic_burst_stack_zdcf.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig2(d: np.lib.npyio.NpzFile, out_dir: Path) -> Path:
    """Fig. 2: ED Table 4 lag-frequency fit, 4 slope controls, and beta/Gamma posteriors."""
    fig = plt.figure(figsize=(12.6, 8.4), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.0])

    # Top-left: lag-dxi fit + residual chi sub-panel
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
        label="R&L+Doppler 95% credible band",
    )
    ax_fit.fill_between(
        dxi_c,
        sq_dop[1] * dxi_c,
        sq_dop[3] * dxi_c,
        color="#ff7f0e",
        alpha=0.30,
        label="R&L+Doppler 70% (15th–85th) band",
    )
    ax_fit.plot(
        dxi_c, sq_dop[2] * dxi_c, color="#d95f02", lw=2.0, label="R&L+Doppler (k=3, kin.) median"
    )
    ax_fit.plot(
        dxi_c,
        sq_p26[2] * dxi_c,
        color="#1f77b4",
        ls="--",
        lw=1.4,
        label="R&L static (p=2.6) median",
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
    labels_pt = [r"9 $\to$ 5.5 GHz", r"X $\to$ 9 GHz", r"X $\to$ 5.5 GHz"]
    order_pt = [2, 0, 1]
    offsets = [(0.005, -0.58), (-0.014, 0.85), (-0.042, 0.85)]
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
    ax_fit.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)
    plt.setp(ax_fit.get_xticklabels(), visible=False)

    y_med = sq_dop[2] * dxi
    sig_used = np.where(y_med >= y_obs, e_hi, e_lo)
    chi = (y_obs - y_med) / sig_used
    ax_res.axhline(0.0, color="#444444", ls=":", lw=1.0)
    ax_res.plot(dxi, chi, "ko", ms=5.0)
    ax_res.set_ylim(-2.5, 2.5)
    ax_res.set_yticks([-2, 0, 2])
    ax_res.set_xlabel(r"$\Delta\xi = \nu_2^{-1} - \nu_1^{-1}\ (\mathrm{GHz}^{-1})$")
    ax_res.set_ylabel(r"$\chi$")

    # Top-right: 4 separated slope-only likelihood controls
    ax_sl = fig.add_subplot(gs[0, 1])
    sg = d["slope_grid"]
    ax_sl.plot(sg, d["slope_pdf_split"], color="#d95f02", lw=2.0, label="3-pair split-normal")
    ax_sl.plot(
        sg, d["slope_pdf_sym3"], color="#1f77b4", ls="--", lw=1.5, label="3-pair symmetric Gaussian"
    )
    ax_sl.plot(
        sg,
        d["slope_pdf_sym2_indep"],
        color="#7570b3",
        ls=":",
        lw=1.7,
        label=r"2-pair (X$\to$9, X$\to$5.5) indep. sym.",
    )
    ax_sl.plot(
        sg,
        d["slope_pdf_sym2_corr"],
        color="#2ca02c",
        ls="-.",
        lw=1.7,
        label=r"2-pair (X$\to$9, X$\to$5.5) corr. ($\rho=0.5$)",
    )
    s_unw = float(d["slope_unweighted"])
    ax_sl.axvline(
        s_unw, color="#444444", ls="-", lw=1.0, alpha=0.65, label=f"Unweighted OLS ({s_unw:.2f})"
    )
    ax_sl.set_xlim(4.0, 38.0)
    ax_sl.set_xlabel(r"Lag slope $s = \tau / \Delta\xi\ (\mathrm{min\,GHz})$")
    ax_sl.set_ylabel("Likelihood density (normalized)")
    ax_sl.set_title("(b) Scale-Free Slope Likelihood Controls (Prior to $Z$)")
    ax_sl.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92)

    # Bottom-left: Bayesian beta_jet posterior across separated C1 models
    ax_b = fig.add_subplot(gs[1, 0])
    bc = d["beta_hist_centers"]
    b_p26 = d["summary_beta_rl_p26"]
    b_dop = d["summary_beta_rl_doppler"]
    b_brd = d["summary_beta_rl_broad_p"]
    b_prs = d["summary_beta_prose_zbase"]
    tail_max = 100.0 * float(np.max(d["beta_hist_tail_mass"]))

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
        label=(
            rf"R&L+Doppler ($k=3$, kin., $\kappa=1$: "
            rf"${b_dop[0]:.3f}^{{+{b_dop[2]:.3f}}}_{{-{b_dop[1]:.3f}}}$)"
        ),
    )
    ax_b.plot(
        bc,
        d["beta_pdf_rl_p26"],
        color="#1f77b4",
        lw=1.8,
        label=(
            rf"R&L static $p=2.6$ total "
            rf"(${b_p26[0]:.3f}^{{+{b_p26[2]:.3f}}}_{{-{b_p26[1]:.3f}}}$)"
        ),
    )
    ax_b.plot(
        bc,
        d["beta_pdf_rl_broad_p"],
        color="#7570b3",
        ls="--",
        lw=1.5,
        label=rf"R&L $p\in[2.05,5]$ (${b_brd[0]:.3f}^{{+{b_brd[2]:.3f}}}_{{-{b_brd[1]:.3f}}}$)",
    )
    ax_b.plot(
        bc,
        d["beta_pdf_prose_zbase"],
        color="#d62728",
        ls="-.",
        lw=1.7,
        label=(
            rf"Prose-scaled $Z(S,D)$ "
            rf"(${b_prs[0]:.3f}^{{+{b_prs[2]:.3f}}}_{{-{b_prs[1]:.3f}}}$)"
        ),
    )
    ax_b.text(
        0.97,
        0.56,
        f"Omitted tail outside [0.05, 0.90]: <= {tail_max:.2f}%",
        transform=ax_b.transAxes,
        fontsize=7.3,
        ha="right",
        color="#555555",
    )
    ax_b.set_xlim(0.05, 0.90)
    ax_b.set_xlabel(r"Compact jet bulk speed $\beta_{\rm jet} = v/c$")
    ax_b.set_ylabel("Posterior probability density")
    ax_b.set_title(r"(c) Conditional Speed Posteriors & $C_1$ Calibration Audit")
    ax_b.legend(loc="upper right", fontsize=7.4, frameon=True, framealpha=0.92)

    # Bottom-right: Unified 4D deterministic quadrature vs. Importance MC (BOTH static & Doppler!)
    ax_g = fig.add_subplot(gs[1, 1])
    gg = d["det_gamma_grid"]
    g_det_st = d["det_gamma_summary_rl_p26"]
    g_det_dk = d["det_gamma_summary_rl_dop_k3"]
    g_mc_st = d["summary_gamma_rl_p26"]
    g_mc_dk = d["summary_gamma_rl_doppler"]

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
        lw=2.1,
        label=(
            rf"Det. 4D quad. static $p=2.6$ "
            rf"(${g_det_st[0]:.3f}^{{+{g_det_st[2]:.3f}}}_{{-{g_det_st[1]:.3f}}}$)"
        ),
    )
    ax_g.plot(
        gg,
        d["det_gamma_pdf_rl_dop_k3"],
        color="#d95f02",
        lw=2.1,
        label=(
            rf"Det. 4D quad. Doppler $k=3$ "
            rf"(${g_det_dk[0]:.3f}^{{+{g_det_dk[2]:.3f}}}_{{-{g_det_dk[1]:.3f}}}$)"
        ),
    )
    g_from_bc = 1.0 / np.sqrt(1.0 - bc**2)
    pdf_g_st = d["beta_pdf_rl_p26"] / (bc * g_from_bc**3)
    pdf_g_dk = d["beta_pdf_rl_doppler"] / (bc * g_from_bc**3)
    ax_g.plot(
        g_from_bc,
        pdf_g_st,
        "o",
        ms=3.0,
        color="#0b3c5d",
        alpha=0.78,
        label=(
            rf"MC static $p=2.6$ "
            rf"(${g_mc_st[0]:.3f}^{{+{g_mc_st[2]:.3f}}}_{{-{g_mc_st[1]:.3f}}}$)"
        ),
    )
    ax_g.plot(
        g_from_bc,
        pdf_g_dk,
        "s",
        ms=3.0,
        color="#8c2d04",
        alpha=0.78,
        label=rf"MC Doppler $k=3$ (${g_mc_dk[0]:.3f}^{{+{g_mc_dk[2]:.3f}}}_{{-{g_mc_dk[1]:.3f}}}$)",
    )
    tail_st = 100.0 * float(d["tail_prob_gamma_gt_2p2"][0])
    ax_g.text(
        0.97,
        0.56,
        rf"Display $\Gamma \leq 1.65$; $P(\Gamma>2.2)={tail_st:.2f}\%$ (static)",
        transform=ax_g.transAxes,
        fontsize=7.3,
        ha="right",
        color="#555555",
    )
    ax_g.set_xlim(1.0, 1.65)
    ax_g.set_xlabel(r"Bulk Lorentz factor $\Gamma_{\rm jet}$")
    ax_g.set_ylabel("Posterior probability density")
    ax_g.set_title("(d) Lorentz Factor Verification: MC vs. 4D Quadrature")
    ax_g.legend(loc="upper right", fontsize=7.3, frameon=True, framealpha=0.92)

    out_path = out_dir / "fig2_lag_frequency_and_posterior.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig3(d: np.lib.npyio.NpzFile, out_dir: Path) -> Path:
    """Fig. 3: Inclination degeneracy, systematic budget, and verified NS vs. BH jet speeds."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.6), constrained_layout=True)

    # Panel (a): (theta, beta) degeneracy & two-sided flux ratio contours
    ax0 = axes[0]
    th = d["deg_theta_deg"]
    bg = d["deg_beta_grid"]
    fr = d["deg_flux_ratio_map"]
    s_ctrl = float(d["deg_slope_ctrl_min_ghz"])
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
    # Place contour labels well inside plot bounds and clear of bottom-left legend
    manual_pos = [(72, 0.28), (74, 0.56), (64, 0.56), (50, 0.52), (42, 0.60), (24, 0.62)]
    ax0.clabel(cs, fmt=r"$F_{\rm a}/F_{\rm r}=%.1f$", fontsize=7.3, inline=True, manual=manual_pos)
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
    ax0.axhline(0.38, color="#333333", ls=":", lw=1.2, label=r"Russell+24 ($\beta=0.38$)")
    cj_diff = float(d["counterjet_max_rel_diff"])
    ax0.text(
        0.04,
        0.96,
        (
            f"Slope $s={s_ctrl:.2f}$ min GHz (Doppler med.)\n"
            f"Maccarone (2022) sym. $q=1$ algebraic\n"
            f"cancellation diff: {cj_diff:.1e}"
        ),
        transform=ax0.transAxes,
        fontsize=7.3,
        va="top",
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "alpha": 0.92,
            "edgecolor": "#cccccc",
        },
    )
    ax0.set_xlim(5.0, 85.0)
    ax0.set_ylim(0.05, 0.88)
    ax0.set_xlabel(r"Jet inclination angle $\theta$ (deg)")
    ax0.set_ylabel(r"Jet speed $\beta_{\rm jet} = v/c$")
    ax0.set_title("(a) Inclination Degeneracy & Flux Ratio")
    ax0.legend(loc="lower right", fontsize=7.2, frameon=True, framealpha=0.92)

    # Panel (b): Separated conditional systematic budget for beta_jet
    ax1 = axes[1]
    rows = [
        ("Russell+24 (published)", np.array([0.38, 0.08, 0.11]), "#444444"),
        (r"R&L+Doppler ($k=3$, kin., $\kappa=1$)", d["summary_beta_rl_doppler"], "#d95f02"),
        (r"R&L+Doppler ($k=2$, kin., $\kappa=1$)", d["summary_beta_rl_dop_k2"], "#f1a340"),
        (r"R&L static $p=2.6$ (total)", d["summary_beta_rl_p26"], "#1f77b4"),
        (r"Flat-in-$\beta$ prior", d["sens_beta_flat_beta"], "#2ca02c"),
        (r"2-pair corr. ($\rho=0.5$, $\Gamma_{\max}=3$)", d["summary_beta_rank2"], "#17becf"),
        (r"2-pair corr. ($\rho=0.5$, $\Gamma_{\max}=5$)", d["sens_beta_gmax5_rank2"], "#008080"),
        (r"Broad $p\in[2.05,5]$", d["summary_beta_rl_broad_p"], "#7570b3"),
        (r"Geometry $\kappa_{\rm geom}=2$ ($k=3$)", d["sens_beta_kappa2"], "#b15928"),
        (r"Launch lag $\tau_0=0.5$ min", d["sens_beta_tau0_05"], "#8c564b"),
        (r"Opacity $q=0.95$ / $1.05$ (pivot)", None, "#e377c2"),
        (r"Prose-scaled $Z(S,D)$", d["summary_beta_prose_zbase"], "#d62728"),
        (r"Prose fixed $Z=7.8\times10^{21}$", d["summary_beta_prose_fixed"], "#980043"),
    ]
    y_pos = np.arange(len(rows))[::-1]
    ax1.axvspan(0.38 - 0.08, 0.38 + 0.11, color="#dddddd", alpha=0.55)
    for y, (lbl, vals, col) in zip(y_pos, rows):
        if vals is None:
            # Show both q=0.95 and q=1.05 on the same row connected by a light line
            v1 = d["sens_beta_q095"]
            v2 = d["sens_beta_q105"]
            ax1.plot([v1[0], v2[0]], [y, y], color=col, lw=1.0, ls=":")
            ax1.errorbar(
                v1[0], y, xerr=[[v1[1]], [v1[2]]], fmt="<", ms=5.0, lw=1.4, capsize=2.5, color=col
            )
            ax1.errorbar(
                v2[0], y, xerr=[[v2[1]], [v2[2]]], fmt=">", ms=5.0, lw=1.4, capsize=2.5, color=col
            )
        else:
            ax1.errorbar(
                vals[0],
                y,
                xerr=[[vals[1]], [vals[2]]],
                fmt="o",
                ms=5.0,
                lw=1.5,
                capsize=2.6,
                color=col,
            )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=7.6)
    ax1.set_xlim(0.10, 0.90)
    ax1.set_xlabel(r"Conditional $\beta_{\rm jet}$ (median, 15th–85th pct)")
    ax1.set_title("(b) Conditional Systematic Sensitivity")

    # Panel (c): Verified primary-literature NS vs. BH speeds by measurement class (H4 fix)
    ax2 = axes[2]
    lit_names = [
        "4U 1728-34 (NS, R&L+Dop k=3)",
        "4U 1728-34 (NS, Russell+24)",
        "Cyg X-1 (BH, Tetarenko+19)",
        "MAXI J1820+070 (BH, Tet.+21)",
        "GX 339-4 (BH, Casella+10)",
        "V404 Cyg (BH ejecta #6, Tet.+17)",
        "Sco X-1 (NS lobes, Fomalont+01)",
        "Cir X-1 (NS signal, Fender+04)",
    ]
    b_dop = d["summary_beta_rl_doppler"]
    b_mid = np.concatenate(([b_dop[0]], d["lit_beta_mid"]))
    b_lo = np.concatenate(([b_dop[1]], d["lit_beta_lo"]))
    b_hi = np.concatenate(([b_dop[2]], d["lit_beta_hi"]))
    is_lim = np.concatenate(([0], d["lit_is_lower_limit"]))
    cls_id = np.concatenate(([0], d["lit_class_id"]))

    yp = np.arange(len(lit_names))[::-1]
    cat_style = {
        0: ("#d95f02", "o", "NS compact jet (lag)"),
        1: ("#1f77b4", "s", "BH compact jet (lag)"),
        2: ("#2ca02c", "^", "Discrete ejecta / lobe"),
        3: ("#984ea3", "D", "Energy-transfer signal"),
    }
    seen_cats: set[int] = set()
    for y, bm, lo, hi, lim, cid in zip(yp, b_mid, b_lo, b_hi, is_lim, cls_id):
        col, mk, cat_lbl = cat_style[int(cid)]
        lbl = cat_lbl if int(cid) not in seen_cats else None
        seen_cats.add(int(cid))
        if lim:
            ax2.plot(bm, y, marker=mk, ms=6.0, color=col, ls="none", label=lbl)
            ax2.annotate(
                "",
                xy=(min(0.999, bm + max(0.05, 0.5 * hi)), y),
                xytext=(bm, y),
                arrowprops={"arrowstyle": "->", "color": col, "lw": 1.6},
            )
        else:
            ax2.errorbar(
                bm, y, xerr=[[lo], [hi]], fmt=mk, ms=5.8, lw=1.5, capsize=2.8, color=col, label=lbl
            )
    ax2.axvline(0.50, color="#888888", ls="--", lw=0.9, alpha=0.7)
    ax2.axvline(1.00, color="#222222", ls="-", lw=1.0, alpha=0.6)
    ax2.text(0.515, 6.2, r"NS $v_{\rm esc}\approx0.5c$", fontsize=7.6, color="#555555")
    ax2.set_yticks(yp)
    ax2.set_yticklabels(lit_names, fontsize=7.6)
    ax2.set_xlim(0.18, 1.005)
    ax2.set_xlabel(r"Speed $\beta = v/c$ ($\beta < 1$)")
    ax2.set_title("(c) Verified NS vs. BH Speeds by Class")
    ax2.legend(loc="lower left", fontsize=7.0, frameon=True, framealpha=0.92)

    # High-beta zoom inset [0.85, 1.00] placed cleanly clear of V404 Cyg & y-labels
    ax_in = ax2.inset_axes([0.20, 0.37, 0.43, 0.34])
    zoom_idx = [2, 3, 4, 7]  # Cyg X-1, MAXI J1820, GX 339-4, Cir X-1
    zoom_lbl = ["Cyg X-1", "J1820", "GX 339", "Cir X-1"]
    for zy, (zi, zt) in enumerate(zip(zoom_idx[::-1], zoom_lbl[::-1])):
        col, mk, _ = cat_style[int(cls_id[zi])]
        bm, lo, hi, lim = b_mid[zi], b_lo[zi], b_hi[zi], is_lim[zi]
        if lim:
            ax_in.plot(bm, zy, marker=mk, ms=4.5, color=col)
            ax_in.plot([bm, 1.0], [zy, zy], color=col, lw=1.2, ls="--")
        else:
            ax_in.errorbar(
                bm, zy, xerr=[[lo], [hi]], fmt=mk, ms=4.5, lw=1.2, capsize=2.0, color=col
            )
    ax_in.axvline(1.0, color="#222222", lw=0.8)
    ax_in.set_yticks(range(len(zoom_lbl)))
    ax_in.set_yticklabels(zoom_lbl[::-1], fontsize=6.6)
    ax_in.set_xlim(0.84, 1.005)
    ax_in.set_xticks([0.85, 0.92, 1.00])
    ax_in.tick_params(axis="x", labelsize=6.5)
    ax_in.set_title(r"High-$\beta$ zoom", fontsize=7.0, pad=2)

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
