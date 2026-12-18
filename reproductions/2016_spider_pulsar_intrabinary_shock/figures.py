"""Publication figures for Romani & Sanchez (2016) + Roberts et al. (2014) IBS reproduction.

Reads ``outputs/summary.json`` and ``outputs/results.npz``, plus the published
Fig. 6 benchmark curve ``reference/j2215_paper_ibs_xray_model.csv`` strictly for
visual overlay in Figure 3.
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

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 10.3,
        "axes.labelsize": 9.6,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.fontsize": 8.0,
        "figure.titlesize": 11.8,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "savefig.dpi": 180,
    }
)


def _load_paper_j2215_curve() -> tuple[np.ndarray, np.ndarray]:
    ph, val = [], []
    with (REF_DIR / "j2215_paper_ibs_xray_model.csv").open("r", newline="") as f:
        for row in csv.DictReader(f):
            ph.append(float(row["phase"]))
            val.append(float(row["ibs_model_norm"]))
    return np.asarray(ph, dtype=float), np.asarray(val, dtype=float)


def _repeat_two_orbits(ph: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(ph % 1.0)
    p1 = (ph % 1.0)[order]
    y1 = y[order]
    return np.concatenate([p1, p1 + 1.0]), np.concatenate([y1, y1])


def make_fig1(summary: dict, npz: np.lib.npyio.NpzFile, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.8), constrained_layout=True)

    # (a) CRW96 exact vs. RS16 Eq. (28) approximation
    ax = axes[0, 0]
    betas = npz["crw_beta_grid"]
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, betas.size))
    for i, b in enumerate(betas):
        xe, ye = npz["crw_x_exact"][i], npz["crw_y_exact"][i]
        xa, ya = npz["crw_x_approx"][i], npz["crw_y_approx"][i]
        m = (xe >= -0.8) & (xe <= 1.8) & (ye <= 1.5)
        ax.plot(xe[m], ye[m], color=colors[i], lw=1.8, label=rf"$\beta={b:g}$")
        ax.plot(xe[m], -ye[m], color=colors[i], lw=1.8)
        ma = (xa >= -0.8) & (xa <= 1.8) & (ya <= 1.5)
        ax.plot(xa[ma], ya[ma], color="0.15", ls="--", lw=0.85, alpha=0.65)
        ax.plot(xa[ma], -ya[ma], color="0.15", ls="--", lw=0.85, alpha=0.65)
    ax.scatter([0.0], [0.0], c="crimson", s=55, marker="*", zorder=6)
    ax.scatter([1.0], [0.0], c="royalblue", s=45, zorder=6)
    ax.text(-0.02, -0.22, "Pulsar", color="crimson", fontsize=8.4, fontweight="bold", ha="center")
    ax.text(
        1.14,
        -0.24,
        "Companion\nwind",
        color="royalblue",
        fontsize=8.2,
        fontweight="bold",
        ha="center",
    )
    ax.plot([], [], color="0.15", ls="--", lw=1.0, label="CRW96 Eq. (28) approx")
    ax.set_xlim(-0.75, 1.75)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$x / d$")
    ax.set_ylabel(r"$y / d$")
    ax.set_title(r"(a) Exact CRW96 Shock Curves vs. Closed-Form Approx")
    ax.legend(ncol=2, loc="upper left", frameon=True, framealpha=0.92, fontsize=7.5)
    ax.grid(alpha=0.22)

    # (b) 2D orbital-plane right-handed CCW Coriolis sweep-back spirals (beta = 0.5)
    ax = axes[0, 1]
    vrels = npz["spiral_vrel_values"]
    sp_colors = ["#c62828", "#ef6c00", "#1565c0", "#455a64"]
    sp_styles = ["-", "-", "--", ":"]
    for i, vr in enumerate(vrels):
        lbl = r"$v_{\rm Rel}=\infty$ (no sweep)" if vr > 1e5 else rf"$v_{{\rm Rel}}={vr:g}$"
        ax.plot(
            npz["spiral_x"][i],
            npz["spiral_y"][i],
            color=sp_colors[i],
            ls=sp_styles[i],
            lw=2.0,
            label=lbl,
        )
    ang = np.linspace(0.0, 2.0 * np.pi, 180)
    rc = 0.22
    ax.fill(1.0 + rc * np.cos(ang), rc * np.sin(ang), color="#90caf9", alpha=0.65, ec="#1565c0")
    ax.scatter([0.0], [0.0], c="crimson", s=65, marker="*", zorder=6)
    ax.annotate(
        "",
        xy=(1.0, 0.54),
        xytext=(1.0, 0.24),
        arrowprops={"arrowstyle": "->", "color": "#1565c0", "lw": 1.6},
    )
    ax.text(1.05, 0.42, r"$\vec{v}_{\rm orb}$ ($+y$, CCW)", color="#1565c0", fontsize=8.2)
    ax.text(-0.78, 1.18, r"$\phi_B=0.75$ (leading $+y$)", fontsize=8.0, color="0.3")
    ax.text(-0.78, -1.25, r"$\phi_B=0.25$ (trailing $-y$)", fontsize=8.0, color="0.3")
    ax.text(1.26, -0.05, r"$\phi_B=0$", fontsize=8.0, color="0.3")
    ax.text(-0.76, -0.05, r"$\phi_B=0.5$", fontsize=8.0, color="0.3")
    ax.set_xlim(-0.85, 1.85)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$x / a$")
    ax.set_ylabel(r"$y / a$")
    ax.set_title(r"(b) Coriolis Sweep-Back Toward Trailing $-y$ ($\beta=0.5,\;\lambda=0.7$)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.5)
    ax.grid(alpha=0.22)

    # (c) Komissarov & Lyutikov (2011) oblique MHD shock jump
    ax = axes[1, 0]
    d1 = npz["mhd_delta1_deg"]
    ax.plot(d1, npz["mhd_gamma2_s0"], color="#2e7d32", lw=1.8, label=r"$\Gamma_2(\sigma=0)$")
    ax.plot(d1, npz["mhd_gamma2_s1"], color="#1565c0", lw=2.0, label=r"$\Gamma_2(\sigma=1)$")
    ax.plot(d1, npz["mhd_gamma2_s10"], color="#c62828", lw=1.8, label=r"$\Gamma_2(\sigma=10)$")
    ax.set_yscale("log")
    ax.set_xlim(5.0, 90.0)
    ax.set_ylim(1.0, 60.0)
    ax.set_xlabel(r"Incident wind grazing angle $\delta_1$ (deg)")
    ax.set_ylabel(r"Post-shock Lorentz factor $\Gamma_2$")
    ax.set_title(r"(c) Relativistic Oblique MHD Jump (KL11) & $\delta_2$ Deflection")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.0)
    ax.grid(alpha=0.22, which="both")

    ins = ax.inset_axes([0.42, 0.46, 0.52, 0.46])
    ins.plot(
        d1,
        npz["mhd_delta2_exact_s1_deg"],
        color="#1565c0",
        lw=1.6,
        label=r"Exact $\delta_2$",
    )
    ins.plot(
        d1,
        npz["mhd_delta2_small_s1_deg"],
        color="#d84315",
        ls="--",
        lw=1.5,
        label=r"RS16 $\arctan(\chi\delta_1)$",
    )
    ins.set_xlim(0.0, 90.0)
    ins.set_ylim(0.0, 92.0)
    ins.set_xlabel(r"$\delta_1$ (deg)", fontsize=7.5)
    ins.set_ylabel(r"$\delta_2$ (deg)", fontsize=7.5)
    ins.tick_params(labelsize=7.0)
    ins.legend(loc="upper left", fontsize=6.6, frameon=True, framealpha=0.9)
    ins.grid(alpha=0.2)

    # (d) Post-shock synchrotron cooling: exact CGS vs. RS16 printed Sec. 2 formula
    ax = axes[1, 1]
    mc = summary["mhd_and_cooling"]
    e_kev = npz["cool_energy_kev"]
    tau_ex_iso = npz["cool_tau_exact_iso_s"]
    tau_ex_perp = npz["cool_tau_exact_perp_s"]
    tau_rs16 = npz["cool_tau_rs16_s"]
    b_fid = mc["b_ibs_fiducial_g"]
    t_flow_c = mc["t_flow_c_fiducial_s"]
    t_flow_c3 = mc["t_flow_c3_fiducial_s"]

    ax.loglog(
        e_kev,
        tau_ex_iso,
        color="#1565c0",
        lw=2.1,
        label=rf"Exact CGS (pitch-avg losses, $B={b_fid:.1f}\,\mathrm{{G}}$)",
    )
    ax.loglog(
        e_kev,
        tau_ex_perp,
        color="#00838f",
        lw=1.7,
        ls="-.",
        label=r"Exact CGS $\sin\alpha = 1$",
    )
    ax.loglog(
        e_kev,
        tau_rs16,
        color="#c62828",
        lw=1.9,
        ls="--",
        label=r"RS16 Sec. 2 printed ($30\,E^{-1/2}B^{-3/2}$)",
    )
    ax.axhline(
        t_flow_c,
        color="0.15",
        ls=":",
        lw=1.5,
        label=rf"Flow $a/c = {t_flow_c:.2f}\,\mathrm{{s}}$",
    )
    ax.axhline(
        t_flow_c3,
        color="0.45",
        ls="--",
        lw=1.2,
        label=rf"Post-shock $a/(c/3) = {t_flow_c3:.1f}\,\mathrm{{s}}$",
    )
    ax.axhspan(0.02, t_flow_c3, color="#e3f2fd", alpha=0.35)
    t_iso_1 = mc["tau_cool_1kev_exact_iso_s"]
    t_rs_1 = mc["tau_cool_1kev_rs16_printed_s"]
    g_iso_1 = mc["gamma_e_1kev_exact_iso"]
    ax.scatter([1.0], [t_iso_1], c="#1565c0", s=42, zorder=5)
    ax.scatter([1.0], [t_rs_1], c="#c62828", s=42, zorder=5)
    ax.annotate(
        rf"$1\,\mathrm{{keV}}$ exact: ${t_iso_1:.1f}\,\mathrm{{s}}$"
        "\n"
        rf"($\gamma_e={g_iso_1/1e4:.2f}\times 10^4$, slow)",
        xy=(1.0, t_iso_1),
        xytext=(2.3, 62.0),
        fontsize=7.6,
        color="#0d47a1",
        arrowprops={"arrowstyle": "->", "color": "#1565c0", "lw": 1.0},
    )
    ax.annotate(
        rf"RS16 printed: ${t_rs_1:.2f}\,\mathrm{{s}}$"
        "\n"
        rf"($\sim{mc['tau_ratio_exact_iso_to_rs16']:.0f}\times$ shorter)",
        xy=(1.0, t_rs_1),
        xytext=(2.6, 0.55),
        fontsize=7.6,
        color="#b71c1c",
        arrowprops={"arrowstyle": "->", "color": "#c62828", "lw": 1.0},
    )
    ax.set_xlim(0.32, 316.0)
    ax.set_ylim(0.02, 220.0)
    ax.set_xlabel(r"Synchrotron photon energy $E$ (keV)")
    ax.set_ylabel(r"Synchrotron cooling time $t_{\rm syn}$ (s)")
    ax.set_title(r"(d) Exact CGS Cooling vs. RS16 Sec. 2 Prescription")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.1)
    ax.grid(alpha=0.22, which="both")

    fig.suptitle(
        "Thin-Shell IBS Geometry, Relativistic MHD Jump, and Synchrotron Cooling Regimes",
        fontweight="bold",
    )
    fig.savefig(out_dir / "fig1_ibs_geometry_and_mhd_jump.png")
    plt.close(fig)


def make_fig2(summary: dict, npz: np.lib.npyio.NpzFile, out_dir: Path) -> None:
    betas = npz["fig2_betas"]
    phases = npz["fig2_phases"]
    inc_deg = npz["fig2_inc_deg"]
    skymaps = npz["fig2_skymaps"]
    cuts = npz["fig2_cuts_lc"]
    doppler = npz["fig2_doppler_cuts_b01_b10"]

    dphi = float(phases[1] - phases[0]) if phases.size > 1 else 0.0
    dinc = float(inc_deg[1] - inc_deg[0]) if inc_deg.size > 1 else 0.0
    im_extent = [
        float(phases[0]) - 0.5 * dphi,
        float(phases[-1]) + 0.5 * dphi,
        float(inc_deg[0]) - 0.5 * dinc,
        float(inc_deg[-1]) + 0.5 * dinc,
    ]

    fig, axes = plt.subplots(
        2,
        5,
        figsize=(14.4, 6.2),
        gridspec_kw={"height_ratios": [1.05, 1.05]},
        constrained_layout=True,
    )
    im = None
    cut_colors = ["#111111", "#1565c0", "#d84315"]
    cut_labels = [r"$i=90^\circ$ (Gauss)", r"$i=70^\circ$ (Gauss)", r"$i=50^\circ$ (Gauss)"]

    for ib, b_val in enumerate(betas):
        ax_top = axes[0, ib]
        im = ax_top.imshow(
            skymaps[ib],
            origin="lower",
            aspect="auto",
            extent=im_extent,
            cmap="inferno",
            vmin=0.0,
            vmax=1.0,
        )
        for deg, col in zip((90.0, 70.0, 50.0), ("white", "#90caf9", "#ffab91")):
            ax_top.axhline(deg, color=col, ls="--", lw=0.85, alpha=0.8)
        regime = "BW-like" if b_val < 1.0 else ("Equal" if b_val == 1.0 else "RB-like")
        ax_top.set_title(rf"$\beta = {b_val:g}$ ({regime})", fontsize=9.8)
        ax_top.set_xlim(0.0, 1.0)
        ax_top.set_ylim(0.0, 180.0)
        ax_top.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax_top.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
        if ib == 0:
            ax_top.set_ylabel(r"Inclination $i$ (deg)")
        else:
            ax_top.set_yticklabels([])
        ax_top.set_xlabel(r"Binary phase $\phi_B$")

        ax_bot = axes[1, ib]
        for ic in range(3):
            p2, y2 = _repeat_two_orbits(phases, cuts[ib, ic])
            ax_bot.plot(
                p2,
                y2,
                color=cut_colors[ic],
                lw=1.7 if ic < 2 else 1.4,
                label=cut_labels[ic] if ib == 0 else None,
            )
        if ib in (0, 4):
            d_idx = 0 if ib == 0 else 1
            # Scale unit-peak Doppler curve to i=70 deg Gaussian peak for direct shape match
            g70_peak = max(float(np.max(cuts[ib, 1])), 1.0e-30)
            p2d, y2d = _repeat_two_orbits(phases, doppler[d_idx] * g70_peak)
            ax_bot.plot(
                p2d,
                y2d,
                color="#2e7d32",
                ls=":",
                lw=1.5,
                label=r"$D^{3+\alpha}$ ($70^\circ$, matched)" if ib == 0 else None,
            )
        bt_b = summary["beta_transition_vrel3"][f"beta_{b_val:g}"]
        ax_bot.text(
            0.04,
            0.94,
            (
                rf"$r_{{70}}=F_2/F_1={bt_b['peak_ratio_i70']:.2f}$"
                if ib == 0
                else rf"$r_{{70}}={bt_b['peak_ratio_i70']:.2f}$"
            ),
            transform=ax_bot.transAxes,
            fontsize=7.6,
            va="top",
            ha="left",
            color="0.25",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.8, "ec": "none"},
        )
        ax_bot.axvline(1.0, color="0.65", ls=":", lw=0.9)
        ax_bot.axvline(0.5, color="0.82", ls="--", lw=0.8)
        ax_bot.axvline(1.5, color="0.82", ls="--", lw=0.8)
        ax_bot.set_xlim(0.0, 2.0)
        ax_bot.set_ylim(0.0, 1.18)
        ax_bot.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax_bot.set_xlabel(r"Binary phase $\phi_B$")
        if ib == 0:
            ax_bot.set_ylabel(r"Flux / peak($i=90^\circ$)")
        else:
            ax_bot.set_yticklabels([])
        ax_bot.grid(alpha=0.2)

    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=True,
        framealpha=0.94,
        fontsize=8.3,
        bbox_to_anchor=(0.48, -0.065),
    )
    assert im is not None
    cbar = fig.colorbar(im, ax=axes[0, :], location="right", shrink=0.95, pad=0.015)
    cbar.set_label("Norm. intensity")
    fig.suptitle(
        r"IBS Tangential Synchrotron Skymaps and $\beta < 1 \to \beta > 1$ "
        r"Phase Flip ($v_{\rm Rel} = 3$, $\sigma = 1$)",
        fontweight="bold",
    )
    fig.savefig(out_dir / "fig2_synchrotron_skymaps_and_beta_transition.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3(summary: dict, npz: np.lib.npyio.NpzFile, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.8), constrained_layout=True)
    phases = npz["fig2_phases"]
    fits = summary["spider_xray_fits"]

    # (a) PSR J1959+2048 (BW, beta < 1)
    ax = axes[0]
    p_obs, r_obs = _repeat_two_orbits(npz["j1959_obs_phase"], npz["j1959_obs_rate"])
    _, e_obs = _repeat_two_orbits(npz["j1959_obs_phase"], npz["j1959_obs_err"])
    p_m, y_nom = _repeat_two_orbits(phases, npz["j1959_mod_nominal"])
    _, y_best = _repeat_two_orbits(phases, npz["j1959_mod_best"])
    ax.errorbar(
        p_obs,
        r_obs,
        yerr=e_obs,
        fmt="o",
        ms=4.0,
        color="0.15",
        ecolor="0.35",
        capsize=2.0,
        lw=1.0,
        label="XMM-Newton (RS16 Fig. 3a)",
    )
    n19 = fits["j1959"]["nominal"]
    b19 = fits["j1959"]["grid_best"]
    ax.plot(
        p_m,
        y_nom,
        color="#1565c0",
        lw=1.9,
        label=rf"Nominal $\beta=0.1, v_{{\rm Rel}}=3$ ($\chi^2={n19['chi2_ibs']:.1f}$)",
    )
    ax.plot(
        p_m,
        y_best,
        color="#c62828",
        ls="--",
        lw=1.7,
        label=(
            rf"Grid best $\beta={b19['beta']:g}, v_{{\rm Rel}}={b19['v_rel']:g}$ "
            rf"($\chi^2={b19['chi2_ibs']:.1f}$)"
        ),
    )
    ax.axvline(1.0, color="0.7", ls=":", lw=1.0)
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(45.0, 144.0)
    ax.set_xlabel(r"Binary phase $\phi_B$")
    ax.set_ylabel("XMM-Newton counts / bin")
    ax.set_title(
        rf"(a) BW PSR J1959+2048 ($\Delta\chi^2={b19['delta_chi2_vs_flat']:+.1f}$ vs. flat)"
    )
    ax.legend(loc="upper center", fontsize=7.4, frameon=True, framealpha=0.92)
    ax.grid(alpha=0.22)

    # (b) PSR J2129-0429 (RB, beta > 1)
    ax = axes[1]
    p_obs, r_obs = _repeat_two_orbits(npz["j2129_obs_phase"], npz["j2129_obs_rate"])
    _, e_obs = _repeat_two_orbits(npz["j2129_obs_phase"], npz["j2129_obs_err"])
    p_m, y_nom = _repeat_two_orbits(phases, npz["j2129_mod_nominal"])
    ax.errorbar(
        p_obs,
        r_obs,
        yerr=e_obs,
        fmt="o",
        ms=2.8,
        color="0.2",
        ecolor="0.5",
        capsize=1.4,
        lw=0.8,
        alpha=0.85,
        label="XMM-Newton (RS16 Fig. 3b)",
    )
    n21 = fits["j2129"]["nominal"]
    ax.plot(
        p_m,
        y_nom,
        color="#c62828",
        lw=2.1,
        label=(
            rf"IBS $\beta=10, v_{{\rm Rel}}=3$ "
            rf"($\chi^2_\nu={n21['reduced_chi2_ibs']:.1f},\;\Delta\chi^2={n21['delta_chi2_vs_flat']:+.0f}$)"
        ),
    )
    ax.axvline(0.5, color="0.75", ls="--", lw=0.9)
    ax.axvline(1.5, color="0.75", ls="--", lw=0.9)
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(-0.005, 0.245)
    ax.set_xlabel(r"Binary phase $\phi_B$")
    ax.set_ylabel(r"XMM-Newton rate ($\mathrm{cnts\,s^{-1}}$)")
    ax.set_title(r"(b) RB PSR J2129-0429 (High-$\beta$ Phase Flip)")
    ax.legend(loc="upper center", fontsize=7.4, frameon=True, framealpha=0.92)
    ax.grid(alpha=0.22)

    # (c) PSR J2215+5135 (Chandra ACIS + RS16 Fig. 6 published shape benchmark)
    ax = axes[2]
    p_obs, r_obs = _repeat_two_orbits(npz["j2215_obs_phase"], npz["j2215_obs_rate"])
    _, e_obs = _repeat_two_orbits(npz["j2215_obs_phase"], npz["j2215_obs_err"])
    p_m, y_nom = _repeat_two_orbits(phases, npz["j2215_mod_nominal"])
    _, y_best = _repeat_two_orbits(phases, npz["j2215_mod_best"])
    p_ref, y_ref = _load_paper_j2215_curve()
    p_ref2, y_ref2 = _repeat_two_orbits(p_ref, y_ref)

    ax.errorbar(
        p_obs,
        r_obs,
        yerr=e_obs,
        fmt="o",
        ms=4.0,
        color="0.15",
        ecolor="0.35",
        capsize=2.0,
        lw=1.0,
        label="Chandra ACIS (17 ks)",
    )
    n22 = fits["j2215"]["nominal"]
    b22 = fits["j2215"]["grid_best"]
    ax.plot(
        p_ref2,
        y_ref2,
        color="#2e7d32",
        ls=":",
        lw=2.0,
        label="RS16 Fig. 6 (peak-scaled shape)",
    )
    ax.plot(
        p_m,
        y_nom,
        color="#1565c0",
        lw=1.9,
        label=rf"This IBS $\beta=0.5, v_{{\rm Rel}}=0.28$ ($\chi^2={n22['chi2_ibs']:.1f}$)",
    )
    ax.plot(
        p_m,
        y_best,
        color="#c62828",
        ls="--",
        lw=1.7,
        label=(
            rf"Grid best $\beta={b22['beta']:g}, v_{{\rm Rel}}={b22['v_rel']:g}$ "
            rf"($\chi^2={b22['chi2_ibs']:.1f}$)"
        ),
    )
    ax.axvline(1.0, color="0.7", ls=":", lw=1.0)
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(0.0, 1.72)
    ax.set_xlabel(r"Binary phase $\phi_B$")
    ax.set_ylabel(r"ACIS rate ($\mathrm{cnts\,ks^{-1}}$)")
    ax.set_title(r"(c) RB PSR J2215+5135 (Small-$v_{\rm Rel}$ Single Peak)")
    ax.legend(loc="upper right", fontsize=7.1, frameon=True, framealpha=0.92)
    ax.grid(alpha=0.22)

    fig.suptitle(
        "Real Spider-Pulsar Orbital X-Ray Light Curves vs. 3D IBS Tangential Synchrotron Model",
        fontweight="bold",
    )
    fig.savefig(out_dir / "fig3_spider_xray_lightcurves_comparison.png")
    plt.close(fig)


def make_fig4(summary: dict, npz: np.lib.npyio.NpzFile, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.0), constrained_layout=True)

    # (a) Day-side Roche-lobe temperature difference map: T_IBS - T_Direct
    ax = axes[0, 0]
    cx = npz["comp_pos_x"]
    cy = npz["comp_pos_y"]
    cz = npz["comp_pos_z"]
    dt = npz["comp_t_ibs_k"] - npz["comp_t_dir_k"]
    day = cx <= 1.0
    vmax = max(float(np.max(np.abs(dt[day]))), 100.0)
    sc = ax.scatter(
        cy[day],
        cz[day],
        c=dt[day],
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        s=32,
        edgecolors="none",
    )
    ax.axvline(0.0, color="0.3", ls="--", lw=0.9)
    ax.axhline(0.0, color="0.3", ls="--", lw=0.9)
    ax.text(-0.13, 0.21, "Trailing\n(-y, hotter)", fontsize=8.0, color="#b71c1c", ha="center")
    ax.text(0.13, 0.21, "Leading\n(+y, cooler)", fontsize=8.0, color="#0d47a1", ha="center")
    ax.set_xlim(-0.27, 0.27)
    ax.set_ylim(-0.27, 0.27)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"Companion day-side $y / a$ (orbital direction $+y$)")
    ax.set_ylabel(r"Companion day-side $z / a$")
    ax.set_title(r"(a) J2215 Day-Side Heating Asymmetry ($T_{\rm IBS} - T_{\rm Direct}$)")
    cb = fig.colorbar(sc, ax=ax, shrink=0.88, pad=0.02)
    cb.set_label(r"$\Delta T_{\rm eff}$ (K)")
    ax.grid(alpha=0.2)

    # (b) Synthesized B, V, R optical light curves: Direct vs. Prompt-Beamed IBS
    ax = axes[0, 1]
    ph = npz["fig2_phases"]
    band_cols = {"B": "#1565c0", "V": "#2e7d32", "R": "#c62828"}
    for b_key in ("B", "V", "R"):
        p_d, m_d = _repeat_two_orbits(ph, npz[f"comp_lc_dir_{b_key}"])
        p_i, m_i = _repeat_two_orbits(ph, npz[f"comp_lc_ibs_{b_key}"])
        sel = p_d <= 1.25
        dphi_val = summary["j2215_companion_heating"]["dphi_ibs_bvr"][b_key]
        ax.plot(
            p_i[sel],
            m_i[sel],
            color=band_cols[b_key],
            lw=2.0,
            label=rf"{b_key} (IBS, $\Delta\phi={dphi_val:+.4f}$)",
        )
        ax.plot(p_d[sel], m_d[sel], color=band_cols[b_key], ls="--", lw=1.25, alpha=0.75)
    ax.plot([], [], color="0.3", ls="--", lw=1.25, label=r"Direct heating ($\Delta\phi=0$)")
    ax.axvline(0.5, color="0.55", ls=":", lw=1.1)
    ax.axhspan(18.7, 20.2, color="#e8f5e9", alpha=0.35, zorder=0)
    ax.text(
        0.03,
        18.12,
        "SH14 obs. " r"$V\approx 18.7\text{–}20.2$",
        fontsize=7.6,
        color="#1b5e20",
    )
    ax.set_xlim(0.0, 1.25)
    ax.set_ylim(21.45, 17.75)
    ax.set_xlabel(r"Binary phase $\phi_B$")
    ax.set_ylabel("Apparent magnitude (Vega, $A_V=0.79$)")
    ax.set_title(r"(b) J2215 BVR Light Curves ($T_D=9000\,\mathrm{K}, f_1=0.905$)")
    ax.legend(loc="upper right", fontsize=7.3, frameon=True, framealpha=0.93)
    ax.grid(alpha=0.22)

    # (c) Optical phase shift Delta phi(v_Rel) and prompt IBS luminosity penalty
    ax = axes[1, 0]
    v_scan = npz["vrel_scan"]
    ax.semilogx(
        v_scan,
        -npz["vrel_scan_dphi_B"],
        "o-",
        color="#1565c0",
        ms=4.0,
        lw=1.7,
        label=r"$-\Delta\phi_B$",
    )
    ax.semilogx(
        v_scan,
        -npz["vrel_scan_dphi_V"],
        "s-",
        color="#2e7d32",
        ms=3.8,
        lw=1.6,
        label=r"$-\Delta\phi_V$",
    )
    ax.semilogx(
        v_scan,
        -npz["vrel_scan_dphi_R"],
        "^-",
        color="#c62828",
        ms=3.8,
        lw=1.5,
        label=r"$-\Delta\phi_R$ (prompt)",
    )
    ax.semilogx(
        v_scan,
        -npz["vrel_scan_dphi_V_rs16"],
        "v:",
        color="#00695c",
        ms=3.8,
        lw=1.5,
        label=r"$-\Delta\phi_V$ ($1/\Gamma_2$)",
    )
    ax.axhline(0.0089, color="#e65100", ls=":", lw=1.4, label="RGFK15 obs. (0.0089)")
    ax.axhline(0.0140, color="#bf360c", ls="-.", lw=1.4, label="SH14 obs. (0.0140)")
    ax.axvline(0.283, color="0.35", ls=":", lw=1.1)
    ax.text(0.30, 0.0018, r"$v_{\rm Rel}=0.283$", fontsize=7.8, color="0.25")
    ax.set_xlabel(r"Relative wind speed $v_{\rm Rel} = v_W / v_{\rm orb}$ ($\beta = 0.5$)")
    ax.set_ylabel(r"Optical maximum advance $-\Delta\phi = 0.5 - \phi_{\max}$")
    ax.set_ylim(
        -0.001,
        max(
            float(np.max(-npz["vrel_scan_dphi_R"])),
            float(np.max(-npz["vrel_scan_dphi_V_rs16"])),
        )
        * 1.25,
    )
    ax.set_title(r"(c) Sweep-Back Phase Shift & Prompt-IBS Luminosity Penalty")
    ax.grid(alpha=0.22, which="both")

    ax_r = ax.twinx()
    ax_r.semilogx(
        v_scan,
        npz["vrel_scan_l_penalty"],
        "D--",
        color="#6a1b9a",
        ms=3.8,
        lw=1.6,
        label=r"$L_{\rm IBS}/L_{\rm Dir}$ (prompt)",
    )
    ax_r.semilogx(
        v_scan,
        npz["vrel_scan_l_penalty_rs16"],
        "x:",
        color="#ad1457",
        ms=4.5,
        lw=1.4,
        label=r"$L_{\rm IBS}/L_{\rm Dir}$ ($1/\Gamma_2$)",
    )
    ax_r.set_ylabel(r"Prompt IBS power penalty $L_{H,\rm IBS} / L_{H,\rm Dir}$", color="#6a1b9a")
    ax_r.tick_params(axis="y", colors="#6a1b9a")
    ax_r.set_ylim(1.0, max(float(np.max(npz["vrel_scan_l_penalty_rs16"])) * 1.18, 2.9))
    ax.set_xticks([0.2, 0.3, 0.5, 1.0, 2.0, 5.0])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_r.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(
        h1 + h2, l1 + l2, loc="upper right", ncol=2, fontsize=6.5, frameon=True, framealpha=0.93
    )

    # (d) Roberts et al. (2014) shock-flux proxy + J2215 evaporation / dipole channeling
    ax = axes[1, 1]
    rob = summary["roberts_2014_scaling"]
    names = [r["name"].replace("PSR ", "") for r in rob]
    sflux = [r["shock_flux_proxy_cgs"] * 1e12 for r in rob]
    wfrac = [r["wind_solid_angle_frac"] * 100.0 for r in rob]
    bar_cols = ["#455a64" if r["spider_class"] == "BW" else "#c62828" for r in rob]
    y_pos = np.arange(len(names))
    bars = ax.barh(y_pos, sflux, color=bar_cols, alpha=0.85, height=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel(
        r"Roberts (2014) proxy $(\dot{E}/d^2)(R_L/2a)^2$ "
        r"($10^{-12}\,\mathrm{erg\,s^{-1}\,cm^{-2}}$)",
        fontsize=8.9,
    )
    ax.set_title("(d) Roberts (2014) Wind Interception & J2215 Evaporation")
    ax.set_xlim(0.0, max(sflux) * 1.56)
    for bar, wf, r in zip(bars, wfrac, rob):
        ax.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2.0,
            rf"{r['spider_class']}: $f_\Omega={wf:.2f}\%$",
            va="center",
            fontsize=7.6,
            color="0.15",
        )
    ev = summary["j2215_evaporation_and_channeling"]
    mdot_rs_mant = ev["mdot_exact_msun_yr"] * 1e9
    mdot_cl_mant = ev["mdot_timing_closed_msun_yr"] * 1e9
    box_txt = (
        r"J2215+5135 Mass-Loss ($\dot{M}$ in $M_\odot\,\mathrm{yr^{-1}}$) & Field"
        "\n"
        rf"• Timing-closed ($q={ev['q_timing_closed_mc023']:.2f},\;M_C=0.23\,M_\odot$):"
        "\n"
        rf"  $v_W={ev['v_wind_timing_closed_kms']:.1f}\,\mathrm{{km\,s^{{-1}}}}$, "
        rf"$\dot{{M}}={mdot_cl_mant:.2f}\times 10^{{-9}}$, "
        rf"$\tau={ev['tau_evap_timing_closed_myr']:.1f}\,\mathrm{{Myr}}$"
        "\n"
        rf"• RS16 $v_W$-match ($q={ev['q_rs16_vw_match']:.2f}$):"
        "\n"
        rf"  $v_W={ev['v_wind_kms']:.1f}\,\mathrm{{km\,s^{{-1}}}}$, "
        rf"$\dot{{M}}={mdot_rs_mant:.2f}\times 10^{{-9}}$, "
        rf"$\tau={ev['tau_evap_q594_timing_closed_myr']:.1f}\,\mathrm{{Myr}}$"
        "\n"
        rf"• Channeling $B_C(r_0=r_C) > {ev['bc_channeling_r0_eq_rc_g']:.1f}\,\mathrm{{G}}$"
    )
    ax.text(
        0.98,
        0.97,
        box_txt,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.9,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#fafafa",
            "edgecolor": "0.65",
            "alpha": 0.95,
        },
    )
    ax.grid(alpha=0.22, axis="x")

    fig.suptitle(
        "3D Roche-Lobe Companion Heating, Optical Asymmetry, and Spider-Pulsar Shock Budgets",
        fontweight="bold",
    )
    fig.savefig(
        out_dir / "fig4_roche_heating_optical_asymmetry_and_evaporation.png", bbox_inches="tight"
    )
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate figures for Romani & Sanchez (2016) IBS reproduction."
    )
    parser.add_argument("--out", type=Path, default=HERE / "outputs")
    args = parser.parse_args()
    out_dir = args.out.resolve()
    summary = json.loads((out_dir / "summary.json").read_text())
    npz = np.load(out_dir / "results.npz")

    make_fig1(summary, npz, out_dir)
    make_fig2(summary, npz, out_dir)
    make_fig3(summary, npz, out_dir)
    make_fig4(summary, npz, out_dir)
    print(f"Generated 4 figures in {out_dir}")


if __name__ == "__main__":
    main()
