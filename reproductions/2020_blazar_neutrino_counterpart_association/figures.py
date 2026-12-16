"""Generate publication-quality figures for Giommi et al. (2020) reproduction.

Reads outputs/summary.json, outputs/results.npz, and reference/ CSVs to render:
  1. outputs/fig1_sky_map_and_areas.png       — Equatorial Aitoff sky map (Fig. 1) + area audit
  2. outputs/fig2_profile_likelihoods.png     — IBL/HBL & LBL profile likelihoods (Figs. 3 & 5)
  3. outputs/fig3_multiplicity_and_redshift.png — Multiplicity counts (Fig. 4) & redshift (Fig. 6)
  4. outputs/fig4_catalog_and_trials_audit.png — Path A cross-match, trial factor, & exposure
"""

from __future__ import annotations

import json
import pathlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from astrolab.catalog_association import galactic_to_icrs_deg

HERE = pathlib.Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.8,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "axes.linewidth": 0.9,
        "figure.dpi": 160,
    }
)


def _ra_to_aitoff_rad(ra_deg: np.ndarray) -> np.ndarray:
    """Wrap RA in [0, 360) to [-pi, pi] for Hammer/Aitoff plotting."""
    wrapped = ((np.asarray(ra_deg, dtype=float) + 180.0) % 360.0) - 180.0
    return np.radians(wrapped)


def plot_fig1_sky_and_areas(summary: dict, data: np.lib.npyio.NpzFile) -> None:
    """Fig. 1: Equatorial Hammer-Aitoff sky distribution + coordinate vs tangent area audit."""
    fig = plt.figure(figsize=(13.2, 4.9))
    gs = GridSpec(1, 2, width_ratios=[1.55, 1.0], wspace=0.22)

    ax1 = fig.add_subplot(gs[0, 0], projection="hammer")
    # Galactic plane band |b| <= 10 deg
    l_grid = np.linspace(0.0, 360.0, 720)
    for b_val, ls, lw, alpha in [
        (0.0, "-", 1.1, 0.55),
        (10.0, "--", 0.9, 0.45),
        (-10.0, "--", 0.9, 0.45),
    ]:
        ra_g, dec_g = galactic_to_icrs_deg(l_grid, np.full_like(l_grid, b_val))
        x_g = _ra_to_aitoff_rad(ra_g)
        y_g = np.radians(dec_g)
        # Break line across +/- pi seam
        order = np.argsort(x_g)
        xs, ys = x_g[order], y_g[order]
        jumps = np.abs(np.diff(ys)) > 0.35
        xs_plot = np.where(np.concatenate([[False], jumps]), np.nan, xs)
        lbl = r"Galactic plane ($b = 0^\circ, \pm 10^\circ$)" if b_val == 0.0 else None
        ax1.plot(xs_plot, ys, color="0.45", ls=ls, lw=lw, alpha=alpha, label=lbl)

    ra_70 = data["ra_70"]
    dec_70 = data["dec_70"]
    excl_ra = data["excl_ra"]
    excl_dec = data["excl_dec"]
    excl_b = data["excl_b"]
    excl_areas = data["excl_areas"]
    low_b = np.abs(excl_b) <= 10.0
    large_area = (~low_b) & (excl_areas > np.pi * 9.0)
    other_excl = (~low_b) & (~large_area)

    ax1.scatter(
        _ra_to_aitoff_rad(ra_70),
        np.radians(dec_70),
        s=32,
        c="#1f6fb2",
        edgecolors="white",
        linewidths=0.45,
        zorder=5,
        label=r"Included tracks ($N = 70$, $|b|>10^\circ$)",
    )
    ax1.scatter(
        _ra_to_aitoff_rad(excl_ra[low_b]),
        np.radians(excl_dec[low_b]),
        s=36,
        c="#d62728",
        marker="s",
        edgecolors="white",
        linewidths=0.45,
        zorder=4,
        label=rf"Excluded: $|b|\leq 10^\circ$ ($N = {int(low_b.sum())}$)",
    )
    ax1.scatter(
        _ra_to_aitoff_rad(excl_ra[large_area]),
        np.radians(excl_dec[large_area]),
        s=46,
        c="#ff8c00",
        marker="^",
        edgecolors="0.2",
        linewidths=0.45,
        zorder=4,
        label=rf"Excluded: area $> 9\pi\,\mathrm{{deg}}^2$ ($N = {int(large_area.sum())}$)",
    )
    ax1.scatter(
        _ra_to_aitoff_rad(excl_ra[other_excl]),
        np.radians(excl_dec[other_excl]),
        s=42,
        c="#9467bd",
        marker="D",
        edgecolors="white",
        linewidths=0.45,
        zorder=4,
        label=rf"Other published exclusions ($N = {int(other_excl.sum())}$)",
    )
    ax1.grid(True, alpha=0.30, lw=0.6)
    ax1.set_title("(a) IceCube High-Energy Tracks in Hammer-Aitoff (cf. Fig. 1)", pad=14)
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.28),
        ncol=2,
        frameon=True,
        framealpha=0.92,
        fontsize=7.6,
    )

    # Panel (b): Background expectation audit across scales [1.0, 1.1, 1.3, 1.5]
    ax2 = fig.add_subplot(gs[0, 1])
    scales = [1.0, 1.1, 1.3, 1.5]
    keys = [f"{s:.1f}" for s in scales]
    bg = summary["areas_and_backgrounds"]
    exp_coord = [bg[k]["expected_coord_103_2573"] for k in keys]
    exp_tang = [bg[k]["expected_tang_103_2573"] for k in keys]
    exp_27p4 = [bg[k]["expected_coord_27p4"] for k in keys]
    paper_exp = [11.9, 14.4, 20.1, 26.8]

    x = np.arange(len(scales))
    w = 0.24
    ax2.bar(x - w, exp_coord, width=w, color="#1f6fb2", label=r"$\pi a b \times 103/2573$ (coord.)")
    ax2.bar(
        x,
        exp_tang,
        width=w,
        color="#2ca02c",
        label=r"$\pi a b \cos\delta_c \times 103/2573$ (tangent)",
    )
    ax2.bar(x + w, exp_27p4, width=w, color="0.65", label=r"$\pi a b / 27.4$ (prose density)")
    ax2.plot(
        x - w,
        paper_exp,
        "o",
        color="#d62728",
        ms=6.5,
        zorder=6,
        label="Giommi et al. (2020) Table 6",
    )
    for xi, pe, ec in zip(x, paper_exp, exp_coord, strict=True):
        ax2.text(
            xi - w, ec + 0.6, f"{ec:.1f}", ha="center", va="bottom", fontsize=7.8, color="#1f6fb2"
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels([rf"$\Omega_{{90\times {k}}}$" for k in keys])
    ax2.set_ylabel("Expected random blazars per class")
    ax2.set_ylim(0, 31.5)
    ax2.set_title("(b) Area Projection & Control-Density Audit (Table 6)")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.subplots_adjust(left=0.05, right=0.98, top=0.90, bottom=0.20)
    fig.savefig(OUT_DIR / "fig1_sky_map_and_areas.png", dpi=170)
    plt.close(fig)


def plot_fig2_profile_likelihoods(summary: dict, data: np.lib.npyio.NpzFile) -> None:
    """Figs. 3 & 5: Exact DP profile likelihoods for IBL/HBL and LBL in Omega_{90x1.3}."""
    n_grid = data["n_grid"]
    dts_hbl = data["dts_fig4_hbl"]
    dts_hbl_t = data["dts_fig4_hbl_tang"]
    dts_t5 = data["dts_t5_hbl_1p3"]
    dts_lbl = data["dts_fig4_lbl"]

    pb = summary["path_b_multiplicity_likelihood"]
    p_hbl = pb["fig4_ibl_hbl_1p3_coord"]
    p_hbl_t = pb["fig4_ibl_hbl_1p3_tangent"]
    p_t5 = pb["table5_literal_profiles"]["ibl_hbl"]["1.3"]
    p_lbl = pb["fig4_lbl_1p3_coord"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))

    # Left: IBL/HBL (Fig. 3)
    m1 = np.isfinite(dts_hbl) & (n_grid <= 28)
    m2 = np.isfinite(dts_hbl_t) & (n_grid <= 28)
    m3 = np.isfinite(dts_t5) & (n_grid <= 28)
    ax1.plot(
        n_grid[m1],
        dts_hbl[m1],
        "o-",
        color="#1f6fb2",
        lw=2.0,
        ms=4.2,
        label=(
            rf"Exact DP (Fig. 4, 35 src): $\hat{{N}}={p_hbl['best_n']}$, "
            rf"$TS={p_hbl['ts_vs_null']:.2f}$ ({p_hbl['sigma_wilks']:.2f}$\sigma$)"
        ),
    )
    ax1.plot(
        n_grid[m2],
        dts_hbl_t[m2],
        "--",
        color="#2ca02c",
        lw=1.6,
        label=(
            rf"Tangent-plane $\cos\delta_c$ (35 src): $\hat{{N}}={p_hbl_t['best_n']}$, "
            rf"$TS={p_hbl_t['ts_vs_null']:.2f}$ ({p_hbl_t['sigma_wilks']:.2f}$\sigma$)"
        ),
    )
    ax1.plot(
        n_grid[m3],
        dts_t5[m3],
        "s:",
        color="#d95f02",
        lw=1.5,
        ms=3.6,
        label=(
            rf"Table 5 literal (33 src): $\hat{{N}}={p_t5['best_n']}$, "
            rf"$TS={p_t5['ts_vs_null']:.2f}$ ({p_t5['sigma_wilks']:.2f}$\sigma$)"
        ),
    )
    # Paper benchmark marker at N=0 (TS=12.51) and N=15 (TS=0)
    ax1.scatter(
        [0, 15],
        [12.51, 0.0],
        marker="*",
        s=110,
        color="#d62728",
        zorder=7,
        label=r"Paper Fig. 3 benchmark: $\hat{N}=15\pm 3.6$, $TS=12.51$",
    )
    for lvl, txt, xpos, ha in [
        (1.0, r"$1\sigma$ (68%)", 26.8, "right"),
        (4.0, r"$2\sigma$ (95%)", 26.8, "right"),
        (9.0, r"$3\sigma$ (99.7%)", 15.0, "center"),
    ]:
        ax1.axhline(lvl, color="0.55", ls="--", lw=0.9)
        ax1.text(xpos, lvl + 0.28, txt, ha=ha, va="bottom", fontsize=7.8, color="0.35")

    ax1.set_xlim(-0.6, 27.5)
    ax1.set_ylim(-0.4, 16.5)
    ax1.set_xlabel(r"Number of signal sources $N_{\mathrm{srcs}}$")
    ax1.set_ylabel(r"$-2\Delta \ln \mathcal{L}$")
    ax1.set_title(r"(a) IBL/HBL Profile Likelihood in $\Omega_{90\times 1.3}$ (cf. Fig. 3)")
    ax1.grid(True, alpha=0.22)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.6)

    # Right: LBL (Fig. 5)
    ml = np.isfinite(dts_lbl) & (n_grid <= 12)
    ax2.plot(
        n_grid[ml],
        dts_lbl[ml],
        "o-",
        color="#1f6fb2",
        lw=2.0,
        ms=4.5,
        label=r"Exact DP (LBL, 17 src): $\hat{N}=0$, $TS=0$",
    )
    for lvl, name, col, ul in [
        (1.6424, "90% 1-sided", "#2ca02c", p_lbl["ul_90_one_sided"]),
        (2.7055, "95% 1-sided / 90% 2-sided", "#d95f02", p_lbl["ul_95_one_sided"]),
        (5.4119, "99% 1-sided", "#7570b3", p_lbl["ul_99_one_sided"]),
    ]:
        ax2.axhline(lvl, color=col, ls="--", lw=1.0)
        ax2.axvline(ul, color=col, ls=":", lw=1.0, alpha=0.8)
        ax2.text(
            9.8,
            lvl + 0.16,
            f"{name}: UL = {ul:.2f}",
            ha="right",
            va="bottom",
            fontsize=7.7,
            color=col,
        )

    ax2.scatter(
        [3.48],
        [1.6424],
        marker="*",
        s=110,
        color="#d62728",
        zorder=7,
        label=r"Paper Fig. 5 benchmark: $N_{\mathrm{srcs}}^{\mathrm{UL,90}} = 3.48$",
    )
    ax2.set_xlim(-0.3, 10.2)
    ax2.set_ylim(-0.2, 8.2)
    ax2.set_xlabel(r"Number of signal sources $N_{\mathrm{srcs}}$")
    ax2.set_ylabel(r"$-2\Delta \ln \mathcal{L}$")
    ax2.set_title(r"(b) LBL Profile Likelihood & One-Sided Upper Limits (cf. Fig. 5)")
    ax2.grid(True, alpha=0.22)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=8.0)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_profile_likelihoods.png", dpi=170)
    plt.close(fig)


def plot_fig3_multiplicity_and_redshift(summary: dict, data: np.lib.npyio.NpzFile) -> None:
    """Figs. 4 & 6: Multiplicity histograms with H0/H1 bands, pulls, and redshift comparison."""
    pb = summary["path_b_multiplicity_likelihood"]
    m_h0 = pb["moments_1p3_h0"]
    m_h1 = pb["moments_1p3_h1_15"]
    obs_hbl = np.array(pb["fig4_ibl_hbl_1p3_coord"]["hist"], dtype=float)
    obs_t5 = np.array(pb["table5_literal_profiles"]["ibl_hbl"]["1.3"]["hist"], dtype=float)
    obs_lbl = np.array(pb["fig4_lbl_1p3_coord"]["hist"], dtype=float)
    pull_hbl = np.array(pb["pull_fig4_hbl"], dtype=float)
    pull_lbl = np.array(pb["pull_fig4_lbl"], dtype=float)

    fig = plt.figure(figsize=(13.2, 5.2))
    gs = GridSpec(
        2, 2, height_ratios=[2.3, 1.0], width_ratios=[1.15, 1.0], hspace=0.08, wspace=0.25
    )

    # Left top: Multiplicity counts (Fig. 4)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_bot = fig.add_subplot(gs[1, 0], sharex=ax_top)
    bins = np.arange(5)
    h0_mean = np.array(m_h0["mean_exact"])
    h0_std = np.array(m_h0["std_mc"])
    h1_mean = np.array(m_h1["mean_exact"])
    h1_std = np.array(m_h1["std_mc"])

    ax_top.fill_between(
        bins,
        h0_mean - h0_std,
        h0_mean + h0_std,
        step="mid",
        color="0.72",
        alpha=0.45,
        label=r"$H_0$ (background, $\mu=20.13$)",
    )
    ax_top.step(bins, h0_mean, where="mid", color="0.35", lw=1.2)
    ax_top.fill_between(
        bins,
        h1_mean - h1_std,
        h1_mean + h1_std,
        step="mid",
        color="#4e9af1",
        alpha=0.35,
        label=r"$H_1$ (bg + $\hat{N}=15$ signal)",
    )
    ax_top.step(bins, h1_mean, where="mid", color="#1f6fb2", lw=1.3)
    ax_top.errorbar(
        bins - 0.10,
        obs_hbl,
        yerr=np.sqrt(np.maximum(obs_hbl, 1.0)),
        fmt="o",
        color="#d62728",
        ms=5.8,
        capsize=2.5,
        label="IBL/HBL (Fig. 4, 35 src)",
    )
    ax_top.scatter(
        bins - 0.10,
        obs_t5,
        marker="d",
        s=34,
        facecolors="none",
        edgecolors="#d95f02",
        lw=1.2,
        zorder=6,
        label="IBL/HBL (Table 5 literal, 33 src)",
    )
    ax_top.errorbar(
        bins + 0.10,
        obs_lbl,
        yerr=np.sqrt(np.maximum(obs_lbl, 1.0)),
        fmt="s",
        color="0.15",
        ms=5.0,
        capsize=2.5,
        label="LBL (17 src)",
    )
    ax_top.set_ylabel("Number of IceCube tracks")
    ax_top.set_ylim(-1.0, 63.0)
    ax_top.set_title(r"(a) Multiplicity Distribution in $\Omega_{90\times 1.3}$ (cf. Fig. 4)")
    ax_top.grid(True, alpha=0.22)
    ax_top.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.5)
    plt.setp(ax_top.get_xticklabels(), visible=False)

    # Left bottom: Gaussian pulls vs H0
    ax_bot.axhline(0.0, color="0.35", ls="--", lw=0.9)
    ax_bot.axhline(2.0, color="0.75", ls=":", lw=0.8)
    ax_bot.axhline(-2.0, color="0.75", ls=":", lw=0.8)
    ax_bot.plot(bins - 0.08, pull_hbl, "o", color="#d62728", ms=5.5, label="IBL/HBL pull")
    ax_bot.plot(bins + 0.08, pull_lbl, "s", color="0.15", ms=4.8, label="LBL pull")
    ax_bot.set_xticks(bins)
    ax_bot.set_xticklabels(["0", "1", "2", "3", r"$\geq 4$"])
    ax_bot.set_xlabel("Counterparts per IceCube track")
    ax_bot.set_ylabel(r"Pull ($\sigma$)")
    ax_bot.set_ylim(-4.6, 3.8)
    ax_bot.grid(True, alpha=0.22)

    # Right (full height): Redshift distribution (Fig. 6)
    ax_z = fig.add_subplot(gs[:, 1])
    z_ibl = data["z_ibl"]
    z_3hsp = data["z_3hsp"]
    zi = summary["redshift_comparison"]

    z_edges = np.linspace(0.0, 1.0, 11)
    h_ibl, _ = np.histogram(z_ibl, bins=z_edges)
    h_3hsp, _ = np.histogram(z_3hsp, bins=z_edges)
    # Scale 3HSP total (including missing-z bin) to 47 objects for Fig. 6 visual comparison.
    n_3hsp_miss = zi["n_3hsp_total"] - zi["n_3hsp_with_z"]
    scale_fac = zi["n_ibl_hbl_total"] / zi["n_3hsp_total"]
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
    # Place No-Redshift bin cleanly at x = 1.15
    x_plot = np.append(z_centers, 1.15)
    y_ibl = np.append(h_ibl, zi["n_missing_z"])

    ax_z.bar(
        z_centers,
        h_3hsp * scale_fac,
        width=0.095,
        color="0.82",
        edgecolor="0.35",
        lw=0.9,
        label=f"3HSP scaled to 47 (med $z={zi['median_z_3hsp']:.2f}$)",
    )
    ax_z.bar(
        1.15,
        n_3hsp_miss * scale_fac,
        width=0.095,
        color="0.82",
        edgecolor="0.35",
        lw=0.9,
        hatch="//",
    )
    ax_z.errorbar(
        x_plot,
        y_ibl,
        yerr=np.sqrt(np.maximum(y_ibl, 1.0)),
        fmt="o",
        color="#1f6fb2",
        ms=5.8,
        capsize=2.5,
        zorder=5,
        label=f"VOU IBL/HBL (N=47, med $z={zi['median_z_all']:.2f}$)",
    )
    ax_z.axvline(1.05, color="0.5", ls="--", lw=0.9)
    ax_z.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.15])
    ax_z.set_xticklabels(["0.0", "0.2", "0.4", "0.6", "0.8", "1.0", "No $z$"])
    ax_z.set_xlim(-0.04, 1.28)
    ax_z.set_ylim(0.0, 14.5)
    ax_z.set_xlabel("Redshift $z$")
    ax_z.set_ylabel("Number of IBL/HBL sources")
    ax_z.set_title("(b) IBL/HBL Redshift Distribution vs. 3HSP (cf. Fig. 6)")
    ax_z.grid(True, axis="y", alpha=0.22)
    ax_z.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)
    n_3hsp_gt1 = int(np.count_nonzero(z_3hsp > 1.0))
    ax_z.text(
        0.03,
        0.95,
        (
            f"Two-sample KS ($N={zi['n_with_z']}$ vs {zi['n_3hsp_with_z']}):\n"
            f"$D={zi['ks_stat_all']:.3f}$, $p={zi['ks_p_all']:.2f}$ (consistent)\n"
            f"Missing $z$: {zi['n_missing_z']}/47 ({100*zi['missing_frac_ibl_hbl']:.1f}%) vs "
            f"{100*zi['missing_frac_3hsp']:.1f}%\n"
            f"Note: {n_3hsp_gt1} 3HSP sources with $z>1$ in KS"
        ),
        transform=ax_z.transAxes,
        va="top",
        ha="left",
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "0.7", "alpha": 0.92},
    )

    fig.subplots_adjust(left=0.06, right=0.98, top=0.91, bottom=0.12)
    fig.savefig(OUT_DIR / "fig3_multiplicity_and_redshift.png", dpi=170)
    plt.close(fig)


def plot_fig4_catalog_and_trials(summary: dict, data: np.lib.npyio.NpzFile) -> None:
    """Path A catalog cross-match audit, nested-scan trial calibration, and exposure scaling."""
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.6))

    # Panel (a): Path A 3HSP All Galactic-longitude scramble distribution + summary of 3 catalogs
    ax = axes[0]
    pa = summary["path_a_catalog_crossmatch"]
    null_3hsp = data["path_a_null_3hsp_all"]
    bins = np.arange(int(null_3hsp.min()) - 0.5, max(int(null_3hsp.max()), 32) + 1.5, 1.0)
    ax.hist(
        null_3hsp,
        bins=bins,
        density=True,
        color="#74a9cf",
        alpha=0.65,
        edgecolor="#1f6fb2",
        lw=0.6,
        label=rf"3HSP $l$-scramble null ($\mu={pa['3hsp_all']['expected_mean']:.2f}$)",
    )
    ax.axvline(
        pa["3hsp_all"]["observed_pairs"],
        color="#d62728",
        lw=2.0,
        label=(
            rf"Observed 3HSP: $N_s={pa['3hsp_all']['observed_pairs']}$ "
            rf"($p_{{+1}}={pa['3hsp_all']['p_value_plus1']:.4f}$)"
        ),
    )
    ax.axvline(15.8, color="0.3", ls="--", lw=1.2, label="Paper Table 3 expected (15.8)")
    ax.set_xlabel(r"3HSP sources inside 70 IceCube $\Omega_{90}$")
    ax.set_ylabel("Probability density")
    ax.set_title("(a) Path A: 3HSP Galactic-Longitude Null")
    ax.grid(True, alpha=0.22)
    ax.set_ylim(0.0, 0.125)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.2)
    pt_hsp = pa["post_trial_by_catalog"]["3hsp"]
    ax.text(
        0.03,
        0.97,
        (
            f"4LAC: {pa['4lac_all']['observed_pairs']} vs {pa['4lac_all']['expected_mean']:.1f} "
            f"($p={pa['4lac_all']['p_value_plus1']:.2f}$)\n"
            f"3FHL: {pa['3fhl_all']['observed_pairs']} vs {pa['3fhl_all']['expected_mean']:.1f} "
            f"($p={pa['3fhl_all']['p_value_plus1']:.2f}$)\n"
            f"3HSP $\\gamma$: {pa['3hsp_gamma']['observed_pairs']} vs "
            f"{pa['3hsp_gamma']['expected_mean']:.1f} "
            f"($p={pa['3hsp_gamma']['p_value_plus1']:.2f}$)\n"
            f"3HSP emp. post: $p={pt_hsp['empirical_post_trial_p_plus1']:.4f}$"
        ),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.0,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.7", "alpha": 0.92},
    )

    # Panel (b): Correlated nested-scale max(TS) null distribution & trial factor
    ax = axes[1]
    tc = summary["nested_scan_trial_calibration"]
    max_ts = data["max_ts_null"]
    ts_grid = np.linspace(0.0, 15.0, 200)
    surv = np.array([np.mean(max_ts >= t) for t in ts_grid])
    from scipy.stats import chi2

    # 1-sided half-chi2_1 survival for single scale vs empirical multi-scale survival
    half_chi2 = 0.5 * chi2.sf(ts_grid, df=1)
    ax.semilogy(
        ts_grid,
        np.maximum(surv, 1.0 / (max_ts.size + 1)),
        color="#1f6fb2",
        lw=2.0,
        label=rf"Correlated 4-scale $\max_s TS$ ({tc['n_trials']} MC)",
    )
    ax.semilogy(
        ts_grid,
        half_chi2,
        "--",
        color="0.35",
        lw=1.3,
        label=r"Single-scale $\frac{1}{2}\chi^2_1$ reference",
    )
    ax.axvline(12.874, color="#d62728", lw=1.6, ls="-", label=r"This work $TS=12.87$")
    ax.axvline(12.51, color="#d95f02", lw=1.3, ls=":", label=r"Paper $TS=12.51$")
    tf6 = tc["threshold_trial_factors"]["ts_6"]["trial_factor"]
    tf9 = tc["threshold_trial_factors"]["ts_9"]["trial_factor"]
    ax.text(
        0.04,
        0.06,
        (
            f"Empirical 4-scale trial factor:\n"
            f"  at $TS=6$: $f_{{\\rm eff}}={tf6:.2f}$\n"
            f"  at $TS=9$: $f_{{\\rm eff}}={tf9:.2f}$\n"
            f"  Paper (4 scales): $1.64$ (2 classes: $3.28$)\n"
            f"Post-trial 2-class (+1): ${tc['post_trial_2class_sigma_plus1']:.2f}\\sigma$"
        ),
        transform=ax.transAxes,
        va="bottom",
        ha="left",
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": "0.7", "alpha": 0.92},
    )
    ax.set_xlim(0.0, 14.5)
    ax.set_ylim(5e-5, 1.0)
    ax.set_xlabel("Profile likelihood test statistic $TS$")
    ax.set_ylabel(r"Null survival probability $P(\max_s TS \geq t)$")
    ax.set_title("(b) Nested-Scale Trial-Factor Calibration")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.4)

    # Panel (c): Exposure significance scaling Sigma(T) ~ T^alpha (Sec. 5)
    ax = axes[2]
    ex = summary["exposure_scaling"]
    t_arr = np.array(ex["exposure_multipliers"], dtype=float)
    med = np.array(ex["median_sigma"], dtype=float)
    q16 = np.array(ex["q16_sigma"], dtype=float)
    q84 = np.array(ex["q84_sigma"], dtype=float)

    ax.fill_between(t_arr, q16, q84, color="#74a9cf", alpha=0.35, label="MC 16th–84th percentile")
    ax.plot(t_arr, med, "o-", color="#1f6fb2", lw=2.0, ms=5.5, label=r"Median exact DP $\sqrt{TS}$")
    t_fine = np.linspace(0.95, 2.6, 100)
    fit_y = ex["fit_amplitude"] * t_fine ** ex["fit_exponent"]
    ax.plot(
        t_fine,
        fit_y,
        "--",
        color="#d62728",
        lw=1.5,
        label=rf"Power-law fit: $\Sigma \propto T^{{{ex['fit_exponent']:.2f}}}$ (paper $0.55$)",
    )
    ax.axhline(5.0, color="0.35", ls=":", lw=1.2)
    ax.axvline(
        ex["exposure_for_5sigma"],
        color="#2ca02c",
        ls="--",
        lw=1.2,
        label=rf"$5\sigma$ threshold: $T_{{5\sigma}}={ex['exposure_for_5sigma']:.2f}\times$",
    )
    ax.set_xlabel(r"Exposure multiplier $T / T_{\mathrm{2020}}$ ($M = 70\,T$ tracks)")
    ax.set_ylabel(r"Median local asymptotic $\sqrt{TS}$ ($\sigma$)")
    ax.set_title(r"(c) Local Wilks $\sqrt{TS}$ Exposure Scaling (cf. Sec. 5)")
    ax.set_xlim(0.9, 2.6)
    ax.set_ylim(2.2, 7.2)
    ax.grid(True, alpha=0.22)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.4)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_catalog_and_trials_audit.png", dpi=170)
    plt.close(fig)


def main() -> None:
    summary = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf-8"))
    data = np.load(OUT_DIR / "results.npz")
    plot_fig1_sky_and_areas(summary, data)
    plot_fig2_profile_likelihoods(summary, data)
    plot_fig3_multiplicity_and_redshift(summary, data)
    plot_fig4_catalog_and_trials(summary, data)
    print(f"Generated 4 figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
