"""Generate publication-quality figures for Lier, Jain, Armas & Porth (2025).

Reads results.npz from outputs/ (or --out) and writes:
- fig1_boosted_telegraph_1d.png
- fig2_rotated_telegraph_2d_convergence.png
- fig3_brio_wu_shock_comparison.png
- fig4_dispersion_causality_audit.png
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
        "legend.fontsize": 8.2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 160,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def _plot_fig1(d: np.lib.npyio.NpzFile, out_dir: Path) -> Path:
    """Fig. 1: Boosted 1D one-form telegraph wave (cf. Paper Fig. 1) & 1D convergence."""
    fig = plt.figure(figsize=(12.2, 5.2), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.45, 1.0], height_ratios=[2.4, 1.0])

    ax_w = fig.add_subplot(gs[0, 0])
    ax_e = fig.add_subplot(gs[1, 0], sharex=ax_w)
    ax_c = fig.add_subplot(gs[:, 1])

    x = d["t1d_x"]
    step = max(1, len(x) // 64)
    ax_w.plot(x[::step], d["t1d_by_init"][::step], "b+", ms=5.5, mew=1.2, label="Numerical, t=0.00")
    ax_w.plot(x, d["t1d_by_init"], "r--", lw=1.4, label="Analytic, t=0.0")
    ax_w.plot(x[::step], d["t1d_by_num"][::step], "g+", ms=5.5, mew=1.2, label="Numerical, t=0.40")
    ax_w.plot(x, d["t1d_by_exact"], "m--", lw=1.5, label="Analytic, t=0.4")
    ax_w.set_ylabel(r"$b^y$")
    ax_w.set_xlim(-0.5, 0.5)
    ax_w.set_title(
        rf"(a) Boosted 1D One-Form Telegraph Wave ($N_x={len(x)}$, $u^x=1$, $r=\tau=0.1$)"
    )
    ax_w.legend(loc="lower left", frameon=True, framealpha=0.92)
    plt.setp(ax_w.get_xticklabels(), visible=False)

    err = d["t1d_by_num"] - d["t1d_by_exact"]
    ax_e.axhline(0.0, color="#444444", ls=":", lw=0.9)
    ax_e.plot(x, err * 1e4, color="#2ca02c", lw=1.3)
    ax_e.set_xlabel(r"$x$")
    ax_e.set_ylabel(r"Err ($\times 10^{-4}$)")

    n1 = d["t1d_n_list"].astype(float)
    l1 = d["t1d_l1"]
    li = d["t1d_linf"]
    p1 = float(-np.polyfit(np.log2(n1), np.log2(l1), 1)[0])
    pi = float(-np.polyfit(np.log2(n1), np.log2(li), 1)[0])
    ax_c.loglog(n1, l1, "bo-", lw=1.8, ms=6.0, label=rf"$L_1$ (order $p={p1:.2f}$)")
    ax_c.loglog(n1, li, "rs-", lw=1.8, ms=6.0, label=rf"$L_\infty$ (order $p={pi:.2f}$)")
    ref = l1[0] * (n1 / n1[0]) ** (-2.0) * 1.6
    ax_c.loglog(n1, ref, "k--", lw=1.2, label=r"$\propto N_x^{-2}$")
    ax_c.set_xlabel(r"Grid cells $N_x$")
    ax_c.set_ylabel(r"Error in $b^y$ at $t=0.4$")
    ax_c.set_title("(b) 1D Spatial Convergence")
    ax_c.legend(loc="lower left", frameon=True, framealpha=0.92)

    out_path = out_dir / "fig1_boosted_telegraph_1d.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig2(d: np.lib.npyio.NpzFile, out_dir: Path) -> Path:
    """Fig. 2: Rotated, boosted 2D one-form telegraph convergence & FCT snapshot."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.1), constrained_layout=True)

    ax0 = axes[0]
    n2 = d["t2d_n_list"].astype(float)
    l1 = d["t2d_l1_b"]
    li = d["t2d_linf_b"]
    p1 = float(d["t2d_order_l1"])
    pi = float(d["t2d_order_linf"])
    t_end = float(d["t2d_end_time"])

    ax0.loglog(
        n2,
        l1,
        "b+-",
        ms=8.0,
        mew=1.8,
        lw=2.0,
        label=rf"This work $L_1(\mathbf{{b}})$ ($p={p1:.2f}$)",
    )
    ax0.loglog(
        n2,
        li,
        "rx-",
        ms=7.5,
        mew=1.8,
        lw=2.0,
        label=rf"This work $L_\infty(\mathbf{{b}})$ ($p={pi:.2f}$)",
    )
    ax0.loglog(
        d["paper_fig2_nx"],
        d["paper_fig2_l1"],
        "b^:",
        ms=5.0,
        alpha=0.50,
        lw=1.1,
        label="Lier+25 Fig. 2 $L_1$ (BHAC, CC BY 4.0)",
    )
    ax0.loglog(
        d["paper_fig2_nx"],
        d["paper_fig2_linf"],
        "rv:",
        ms=5.0,
        alpha=0.50,
        lw=1.1,
        label=r"Lier+25 Fig. 2 $L_\infty$ (BHAC)",
    )
    guide = li[0] * 0.55 * (n2 / n2[0]) ** (-2.0)
    ax0.loglog(n2, guide, "k--", lw=1.3, label=r"$\propto N_x^{-2}$")
    ax0.set_xlabel(r"$N_x$ (with $N_y = N_x / 2$)")
    ax0.set_ylabel(rf"Error at $t={t_end:.1f}$")
    ax0.set_title(r"(a) Rotated, Boosted 2D Convergence ($\tan\alpha=2$, $r=\tau=0.2$)")
    ax0.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)

    ax1 = axes[1]
    x2 = d["t2d_x"]
    y2 = d["t2d_y"]
    bx_num = d["t2d_Bx_num"]
    im = ax1.pcolormesh(x2, y2, bx_num.T, shading="auto", cmap="RdBu_r")
    cbar = fig.colorbar(im, ax=ax1, pad=0.02)
    cbar.set_label(r"$B^x = J^{tx}$")
    # Overlay exact analytic contours
    ax1.contour(x2, y2, d["t2d_bx_exact"].T, levels=7, colors="k", linewidths=0.7, alpha=0.55)
    drift_max = float(np.max(d["t2d_div_drift"]))
    ax1.text(
        0.03,
        0.95,
        f"Finest grid: {len(x2)}x{len(y2)}\nToth FCT corner div(B)\ndrift: {drift_max:.1e}",
        transform=ax1.transAxes,
        fontsize=8.0,
        va="top",
        bbox={
            "boxstyle": "round,pad=0.26",
            "facecolor": "white",
            "alpha": 0.90,
            "edgecolor": "#cccccc",
        },
    )
    ax1.set_aspect("equal")
    ax1.set_xlabel(r"$x$")
    ax1.set_ylabel(r"$y$")
    ax1.set_title(rf"(b) 2D Lab Field $B^x$ & Analytic $b^x$ Contours ($t={t_end:.1f}$)")

    out_path = out_dir / "fig2_rotated_telegraph_2d_convergence.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig3(d: np.lib.npyio.NpzFile, out_dir: Path) -> Path:
    """Fig. 3: Transverse relativistic Brio-Wu shock tube across 3 resistivities."""
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 6.2), sharex=True, constrained_layout=True)
    x = d["bw_x"]
    etas = d["bw_etas"]
    taus = d["bw_taus"]
    t_bw = float(d["bw_t_end"])

    for col in range(3):
        tag = f"e{col}"
        et, ta = float(etas[col]), float(taus[col])
        ax_b = axes[0, col]
        ax_p = axes[1, col]

        (l1,) = ax_b.plot(
            x, d[f"bw_of_{tag}_By"], color="#1f77b4", lw=1.7, label="One-form RMHD (explicit)"
        )
        (l2,) = ax_b.plot(
            x,
            d[f"bw_im_{tag}_By"],
            color="#d62728",
            ls="--",
            lw=1.5,
            label="Traditional Maxwell-Ohm (IMEX)",
        )
        (l3,) = ax_b.plot(x, d["bw_ideal_By"], color="#b030b0", ls=":", lw=1.5, label="Ideal RMHD")
        ax_b.set_ylim(-0.88, 0.62)
        ax_b.set_xlim(-0.5, 0.5)
        exp_lbl = int(round(np.log10(et)))
        ratio = int(round(ta / et))
        ax_b.set_title(
            rf"$\eta = r = 10^{{{exp_lbl}}}$, $\tau = {ratio}r$ ($N_x={len(x)}$, $t={t_bw:.2f}$)"
        )
        if col == 0:
            ax_b.set_ylabel(r"$B^y = J^{ty}$")
        cons_of = float(d[f"bw_of_{tag}_cons_err"])
        cons_im = float(d[f"bw_im_{tag}_cons_err"])
        ax_b.text(
            0.03,
            0.06,
            f"Cons. err: OF {cons_of:.1e}, IMEX {cons_im:.1e}",
            transform=ax_b.transAxes,
            fontsize=7.5,
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": "white",
                "alpha": 0.9,
                "edgecolor": "#cccccc",
            },
        )

        ax_p.plot(x, d[f"bw_of_{tag}_p"], color="#1f77b4", lw=1.7)
        ax_p.plot(x, d[f"bw_im_{tag}_p"], color="#d62728", ls="--", lw=1.5)
        ax_p.plot(x, d["bw_ideal_p"], color="#b030b0", ls=":", lw=1.5)
        ax_p.set_ylim(0.0, 1.08)
        ax_p.set_xlabel(r"$x$")
        if col == 0:
            ax_p.set_ylabel(r"Thermal pressure $p$")

    fig.legend(
        handles=[l1, l2, l3],
        loc="outside upper center",
        ncol=3,
        frameon=True,
        framealpha=0.95,
        fontsize=9.2,
    )
    out_path = out_dir / "fig3_brio_wu_shock_comparison.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig4(d: np.lib.npyio.NpzFile, out_dir: Path) -> Path:
    """Fig. 4: Alfvén dispersion, repaired Appendix B wavefronts & causality phase map."""
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.9), constrained_layout=True)

    # Panel (a): Finite-kappa Alfvén cubic dispersion
    ax0 = axes[0]
    kap = d["alf_kappa"]
    ax0.semilogx(
        kap, d["alf_phase_spd"], color="#1f77b4", lw=2.1, label=r"$|\mathrm{Im}\,s_\omega|/\kappa$"
    )
    # Analytic low/high-kappa asymptotes for Tube Left (cos^2=0.5, a=1/26, r/tau=0.5)
    v_lo = float(np.sqrt(1.0 / 26.0))
    v_hi = float(np.sqrt(1.0 / 26.0 + 0.5))
    ax0.axhline(v_lo, color="#1f77b4", ls=":", lw=1.1, label=rf"Ideal $v_A\cos\theta={v_lo:.3f}$")
    ax0.axhline(
        v_hi, color="#0b3c5d", ls="--", lw=1.1, label=rf"BDNK $\sqrt{{a+r/\tau}}={v_hi:.3f}$"
    )
    ax0.set_xlabel(r"Wavenumber $\kappa$")
    ax0.set_ylabel(r"Alfvén phase speed $|\omega_R|/\kappa$", color="#1f77b4")
    ax0.tick_params(axis="y", colors="#1f77b4")
    ax0.set_ylim(0.0, 0.92)
    ax0.set_title("(a) Finite-$\\kappa$ Alfvén Dispersion & Damping")

    ax0r = ax0.twinx()
    ax0r.loglog(
        kap,
        d["alf_damp_osc"],
        color="#d95f02",
        lw=1.7,
        ls="-.",
        label=r"Damping $-\mathrm{Re}\,s_{\rm osc}$",
    )
    ax0r.loglog(
        kap,
        d["alf_damp_fast"],
        color="#d62728",
        lw=1.4,
        ls=":",
        label=r"Transient $-\mathrm{Re}\,s_{\rm fast}$",
    )
    ax0r.set_ylabel(r"Damping rate $-\mathrm{Re}\,s_\omega$", color="#b34700")
    ax0r.tick_params(axis="y", colors="#b34700")
    ax0r.grid(False)
    h1, l1 = ax0.get_legend_handles_labels()
    h2, l2 = ax0r.get_legend_handles_labels()
    ax0.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=6.7, frameon=True, framealpha=0.94)

    # Panel (b): Angular magnetosonic wavefront speeds (repaired Eq. B9d)
    ax1 = axes[1]
    th = d["wf_theta_deg"]
    ax1.axhspan(1.0, 1.42, color="#ffd6d6", alpha=0.45, label=r"Acausal ($|W| > c$)")
    ax1.axhline(1.0, color="#222222", ls="--", lw=1.2)
    ax1.plot(
        th,
        d["wf_tube_r2"],
        color="#d62728",
        lw=2.1,
        label=rf"Tube Right ($\tau=2r$, max {np.max(d['wf_tube_r2']):.3f}c)",
    )
    ax1.plot(
        th,
        d["wf_blast_ext"],
        color="#d95f02",
        lw=1.9,
        ls="-.",
        label=rf"Blast Exterior ($\tau=5r$, max {np.max(d['wf_blast_ext']):.3f}c)",
    )
    ax1.plot(
        th,
        d["wf_tube_r4"],
        color="#1f77b4",
        lw=2.0,
        label=rf"Tube Right ($\tau=4r$, max {np.max(d['wf_tube_r4']):.3f}c)",
    )
    ax1.plot(
        th,
        d["wf_tube_l2"],
        color="#2ca02c",
        lw=1.8,
        ls="--",
        label=rf"Tube Left ($\tau=2r$, max {np.max(d['wf_tube_l2']):.3f}c)",
    )
    eig_diff = float(d["wf_max_eig_diff"])
    ax1.text(
        0.04,
        0.05,
        f"Repaired Eq. (B9d) vs. 6-var\neigenproblem diff: {eig_diff:.1e}",
        transform=ax1.transAxes,
        fontsize=7.5,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "alpha": 0.92,
            "edgecolor": "#cccccc",
        },
    )
    ax1.set_xlim(0.0, 90.0)
    ax1.set_ylim(0.50, 1.40)
    ax1.set_xlabel(r"Propagation angle $\theta$ from $\mathbf{b}_0$ (deg)")
    ax1.set_ylabel(r"Maximum wavefront speed $\max|W|/c$")
    ax1.set_title("(b) Appendix B Wavefront Causality Audit")
    ax1.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.92)

    # Panel (c): Causality phase diagram in (sigma_M = b^2/w, tau/r)
    ax2 = axes[2]
    sm = d["cmap_sigma_m"]
    tr = d["cmap_tau_over_r"]
    mw = d["cmap_max_w"]
    cf = ax2.contourf(sm, tr, mw, levels=np.linspace(0.6, 1.6, 21), cmap="coolwarm", extend="both")
    cbar = fig.colorbar(cf, ax=ax2, pad=0.02)
    cbar.set_label(r"$\max_\theta |W|/c$")
    cs_c = ax2.contour(sm, tr, mw, levels=[1.0], colors="#111111", linewidths=2.2)
    ax2.clabel(cs_c, fmt=r"Causal $|W|=1$", fontsize=7.8, inline=True)
    # Weak Alfvén-only bound tau/r = 1 + sigma_M
    ax2.plot(
        sm, 1.0 + sm, color="#222222", ls="--", lw=1.4, label=r"Alfvén bound $\tau/r = 1+\sigma_M$"
    )
    # Mark Tube Left (sigma_M = 0.25/3, tau/r=2) and Tube Right (sigma_M = 0.25/0.325, tau/r=2,4)
    ax2.plot(0.25 / 3.0, 2.0, "go", ms=6.5, mec="k", label="Tube Left (causal)")
    ax2.plot(0.25 / 0.325, 2.0, "rX", ms=7.5, mec="k", label="Tube Right (2r, acausal)")
    ax2.plot(0.25 / 0.325, 4.0, "bs", ms=6.5, mec="k", label="Tube Right (4r, causal)")
    ax2.set_xscale("log")
    ax2.set_xlim(1.0e-2, 10.0)
    ax2.set_ylim(1.05, 8.0)
    ax2.set_xlabel(r"Magnetization $\sigma_M = b_0^2 / w_0$ ($\hat\gamma=2$)")
    ax2.set_ylabel(r"Relaxation ratio $\tau / r$")
    ax2.set_title("(c) Magnetosonic vs. Alfvén Causality Map")
    ax2.legend(loc="upper left", fontsize=7.0, frameon=True, framealpha=0.92)

    out_path = out_dir / "fig4_dispersion_causality_audit.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render figures for Lier et al. (2025) reproduction."
    )
    parser.add_argument("--scale", choices=("test", "default", "paper"), default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out, scale=args.scale)
    data = np.load(out_dir / "results.npz")
    paths = [
        _plot_fig1(data, out_dir),
        _plot_fig2(data, out_dir),
        _plot_fig3(data, out_dir),
        _plot_fig4(data, out_dir),
    ]
    print("Rendered figures:\n  " + "\n  ".join(str(p) for p in paths))


if __name__ == "__main__":
    main()
