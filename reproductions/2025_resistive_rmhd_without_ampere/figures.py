"""Generate publication-quality figures for Lier, Jain, Armas & Porth (2025).

Reads results.npz from outputs/ (or --out) and digitized CC BY 4.0 paper targets
from reference/paper_targets.json, writing:
- fig1_boosted_telegraph_1d.png
- fig2_rotated_telegraph_2d_convergence.png
- fig3_brio_wu_shock_comparison.png
- fig4_dispersion_causality_audit.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

from astrolab._io import add_output_argument, output_directory
from astrolab.rmhd_waves import rotated_boosted_telegraph_2d

REPRO_DIR = Path(__file__).resolve().parent
REF_TARGETS_PATH = REPRO_DIR / "reference" / "paper_targets.json"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 10.6,
        "axes.labelsize": 10,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 160,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def _load_paper_targets() -> dict[str, object]:
    return json.loads(REF_TARGETS_PATH.read_text(encoding="utf-8"))


def _plot_fig1(d: np.lib.npyio.NpzFile, ref: dict[str, object], out_dir: Path) -> Path:
    """Fig. 1: Boosted 1D one-form telegraph wave (cf. Paper Fig. 1) & 1D convergence."""
    fig = plt.figure(figsize=(12.4, 5.3), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.45, 1.0], height_ratios=[2.4, 1.0])

    ax_w = fig.add_subplot(gs[0, 0])
    ax_e = fig.add_subplot(gs[1, 0], sharex=ax_w)
    ax_c = fig.add_subplot(gs[:, 1])

    x = d["t1d_x"]
    n_x = len(x)
    step = max(1, n_x // 64)
    idx_show = sorted(set(range(0, n_x, step)) | {n_x - 1})
    ax_w.plot(
        x[idx_show],
        d["t1d_by_init"][idx_show],
        "b+",
        ms=5.2,
        mew=1.2,
        label="Analytic init, $t=0.00$",
    )
    ax_w.plot(x, d["t1d_by_init"], "r--", lw=1.3, label="Analytic curve, $t=0.0$")
    ax_w.plot(
        x[idx_show],
        d["t1d_by_num"][idx_show],
        "g+",
        ms=5.5,
        mew=1.3,
        label="Numerical (this work), $t=0.40$",
    )
    ax_w.plot(x, d["t1d_by_exact"], "m--", lw=1.5, label="Analytic curve, $t=0.4$")
    f1_ref = ref["fig1"]
    x_bhac = float(f1_ref["t04_endpoint_x"])
    by_bhac = float(f1_ref["t04_bhac_numeric_by"])
    ax_w.plot(
        x_bhac,
        by_bhac,
        "D",
        mfc="none",
        mec="k",
        ms=8.5,
        mew=1.6,
        clip_on=False,
        zorder=6,
        label=rf"Lier+25 Fig. 1 BHAC endpoint ($x={x_bhac:.4f}$, $t=0.4$)",
    )
    ax_w.set_ylabel(r"$b^y$ (code units, $c=1$)")
    ax_w.set_xlim(-0.5, 0.5)
    ax_w.set_title(rf"(a) Boosted 1D One-Form Telegraph Wave ($N_x={n_x}$, $u^x=1$, $r=\tau=0.1$)")
    ax_w.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)
    by_num_end = float(d["t1d_by_num"][-1])
    by_ex_end = float(d["t1d_by_exact"][-1])
    same_x = abs(float(x[-1]) - x_bhac) < 1e-6
    end_hdr = (
        f"Right cell $x={x[-1]:.4f}$ ($t=0.4$):"
        if same_x
        else f"This work ($N_x={n_x}$, $x={x[-1]:.4f}$):"
    )
    bhac_hdr = (
        "BHAC Fig. 1 ($N_x=128$):" if same_x else f"BHAC Fig. 1 ($N_x=128$, $x={x_bhac:.4f}$):"
    )
    ax_w.text(
        0.02,
        0.95,
        f"{end_hdr}\n"
        f"  num {by_num_end:.4f} vs. exact {by_ex_end:.4f} ({by_num_end - by_ex_end:+.4f})\n"
        f"{bhac_hdr} {by_bhac:.4f} ({by_bhac - float(f1_ref['t04_analytic_by']):+.4f})",
        transform=ax_w.transAxes,
        fontsize=7.0,
        va="top",
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "white",
            "alpha": 0.92,
            "edgecolor": "#ccc",
        },
    )
    plt.setp(ax_w.get_xticklabels(), visible=False)

    err = d["t1d_by_num"] - d["t1d_by_exact"]
    ax_e.axhline(0.0, color="#444444", ls=":", lw=0.9)
    ax_e.plot(x, err * 1e4, color="#2ca02c", lw=1.3)
    ax_e.set_xlabel(r"$x$ (code units)")
    ax_e.set_ylabel(r"Err ($\times 10^{-4}$)")

    n1 = d["t1d_n_list"].astype(float)
    l1 = d["t1d_l1"]
    li = d["t1d_linf"]
    p1_fit = float(d["t1d_order_l1_fit"])
    pi_fit = float(d["t1d_order_linf_fit"])
    p1_pair = float(d["t1d_order_l1_pair"])
    pi_pair = float(d["t1d_order_linf_pair"])
    ax_c.loglog(
        n1,
        l1,
        "bo-",
        lw=1.8,
        ms=6.0,
        label=rf"$L_1$ (fit {p1_fit:.2f}, last pair {p1_pair:.2f})",
    )
    ax_c.loglog(
        n1,
        li,
        "rs-",
        lw=1.8,
        ms=6.0,
        label=rf"$L_\infty$ (fit {pi_fit:.2f}, last pair {pi_pair:.2f})",
    )
    ref_line = l1[0] * (n1 / n1[0]) ** (-2.0) * 1.6
    ax_c.loglog(n1, ref_line, "k--", lw=1.2, label=r"$\propto N_x^{-2}$")
    ax_c.set_xlabel(r"Grid cells $N_x$")
    ax_c.set_ylabel(r"Error in $b^y$ at $t=0.4$")
    ax_c.set_title("(b) 1D Spatial Convergence")
    ax_c.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)

    out_path = out_dir / "fig1_boosted_telegraph_1d.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig2(d: np.lib.npyio.NpzFile, ref: dict[str, object], out_dir: Path) -> Path:
    """Fig. 2: Rotated, boosted 2D one-form telegraph convergence & FCT snapshot."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.1), constrained_layout=True)

    ax0 = axes[0]
    n2 = d["t2d_n_list"].astype(float)
    l1 = d["t2d_l1_b"]
    li = d["t2d_linf_b"]
    p1_fit = float(d["t2d_order_l1_fit"])
    pi_fit = float(d["t2d_order_linf_fit"])
    p1_pair = float(d["t2d_order_l1_pair"])
    pi_pair = float(d["t2d_order_linf_pair"])
    t_end = float(d["t2d_end_time"])

    ax0.loglog(
        n2,
        l1,
        "b+-",
        ms=8.0,
        mew=1.8,
        lw=2.0,
        label=rf"This work $L_1(\mathbf{{b}})$ (fit {p1_fit:.2f}, pair {p1_pair:.2f})",
    )
    ax0.loglog(
        n2,
        li,
        "rx-",
        ms=7.5,
        mew=1.8,
        lw=2.0,
        label=rf"This work $L_\infty(\mathbf{{b}})$ (fit {pi_fit:.2f}, pair {pi_pair:.2f})",
    )
    f2_ref = ref["fig2"]
    ax0.loglog(
        f2_ref["nx"],
        f2_ref["l1"],
        "b^:",
        ms=5.0,
        alpha=0.55,
        lw=1.1,
        label="Lier+25 Fig. 2 $L_1$ (BHAC, CC BY 4.0)",
    )
    ax0.loglog(
        f2_ref["nx"],
        f2_ref["linf"],
        "rv:",
        ms=5.0,
        alpha=0.55,
        lw=1.1,
        label=r"Lier+25 Fig. 2 $L_\infty$ (BHAC)",
    )
    guide = li[0] * 0.55 * (n2 / n2[0]) ** (-2.0)
    ax0.loglog(n2, guide, "k--", lw=1.3, label=r"$\propto N_x^{-2}$")
    ax0.set_xlabel(r"$N_x$ (with $N_y = N_x / 2$)")
    ax0.set_ylabel(rf"Inferred vector norm error at $t={t_end:.1f}$")
    ax0.set_title(r"(a) Rotated, Boosted 2D Convergence ($\tan\alpha=2$, $r=\tau=0.2$, $c=1$)")
    ax0.legend(loc="lower left", fontsize=7.3, frameon=True, framealpha=0.92)

    ax1 = axes[1]
    x2 = d["t2d_x"]
    y2 = d["t2d_y"]
    bx_num = d["t2d_Bx_num"]
    xi2, yi2 = np.meshgrid(x2, y2, indexing="ij")
    bx_exact = rotated_boosted_telegraph_2d(
        xi2, yi2, t_end, tan_alpha=2.0, u_y=0.5, k=2.0 * np.pi, r=0.2, tau=0.2
    )["B_x"]
    im = ax1.pcolormesh(x2, y2, bx_num.T, shading="auto", cmap="RdBu_r")
    # Overlay MATCHED exact B^x contours (same physical field as colormap!)
    ax1.contour(x2, y2, bx_exact.T, levels=8, colors="k", linewidths=0.75, alpha=0.65)
    ax1.set_aspect("equal")
    cbar = fig.colorbar(im, ax=ax1, shrink=0.56, pad=0.02)
    cbar.set_label(r"$B^x = J^{tx}$ (code units)")

    drift_max = float(np.max(d["t2d_div_drift"]))
    init_fine = float(d["t2d_div_init"][-1])
    ax1.text(
        0.03,
        0.95,
        f"Finest grid: {len(x2)}x{len(y2)}\n"
        f"Init corner |div B|: {init_fine:.2e}\n"
        f"All-stage FCT drift: {drift_max:.1e}",
        transform=ax1.transAxes,
        fontsize=7.6,
        va="top",
        bbox={
            "boxstyle": "round,pad=0.24",
            "facecolor": "white",
            "alpha": 0.92,
            "edgecolor": "#cccccc",
        },
    )
    ax1.set_xlabel(r"$x$ (code units)")
    ax1.set_ylabel(r"$y$ (code units)")
    ax1.set_title(rf"(b) 2D Lab Field $B^x$ (color) & Exact $B^x$ Contours ($t={t_end:.1f}$)")

    out_path = out_dir / "fig2_rotated_telegraph_2d_convergence.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig3(d: np.lib.npyio.NpzFile, ref: dict[str, object], out_dir: Path) -> Path:
    """Fig. 3: Transverse relativistic Brio-Wu shock tube across 3 resistivities.

    Overlays the digitized Lier+25 Fig. 3 BHAC probe values (hollow markers) at
    ``x = 0.15`` (One-form, IMEX, Ideal) and ``x = 0.30`` (Ideal) when the run
    reaches the paper's ``t = 0.4``.
    """
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 6.8), sharex=True, constrained_layout=True)
    x = d["bw_x"]
    etas = d["bw_etas"]
    taus = d["bw_taus"]
    t_bw = float(d["bw_t_end"])
    l4 = None
    show_ref = abs(t_bw - 0.4) < 1.0e-9
    p15 = ref["fig3_probes_x015"]
    p30 = ref["fig3_probes_x030"]
    ref_style = {"mfc": "none", "ms": 8.0, "mew": 1.6, "ls": "none", "zorder": 6}
    ref_handles: list = []

    for col in range(3):
        tag = f"e{col}"
        et, ta = float(etas[col]), float(taus[col])
        ax_b = axes[0, col]
        ax_p = axes[1, col]

        (l1,) = ax_b.plot(
            x,
            d[f"bw_of_{tag}_By"],
            color="#1f77b4",
            lw=1.7,
            label=r"One-form RMHD (explicit, $s_{\max}=1$)",
        )
        (l2,) = ax_b.plot(
            x,
            d[f"bw_im_{tag}_By"],
            color="#d62728",
            ls="--",
            lw=1.5,
            label="Traditional Maxwell-Ohm (ARS222 IMEX)",
        )
        (l3,) = ax_b.plot(x, d["bw_ideal_By"], color="#b030b0", ls=":", lw=1.5, label="Ideal RMHD")
        if col == 0:
            (l4,) = ax_b.plot(
                x,
                d["bw_of_e0_s14_By"],
                color="#17becf",
                ls="-.",
                lw=1.1,
                alpha=0.85,
                label=r"One-form HLL sensitivity ($s_{\max}=1.4$)",
            )
        ax_b.set_ylim(-0.88, 0.62)
        ax_b.set_xlim(-0.5, 0.5)
        exp_lbl = int(round(np.log10(et)))
        ratio = int(round(ta / et))
        ax_b.set_title(
            rf"$\eta = r = 10^{{{exp_lbl}}}$, $\tau = {ratio}r$ ($N_x={len(x)}$, $t={t_bw:.2f}$)"
        )
        if col == 0:
            ax_b.set_ylabel(r"$B^y = J^{ty}$ (code units, $c=1$)")
        cons_of = float(d[f"bw_of_{tag}_cons_err"])
        cons_im = float(d[f"bw_im_{tag}_cons_err"])
        st_of = int(d[f"bw_of_{tag}_steps"])
        st_im = int(d[f"bw_im_{tag}_steps"])
        ax_b.text(
            0.03,
            0.05,
            f"Max |dU+int F|: OF {cons_of:.1e} ({st_of} st)\n" f"IMEX {cons_im:.1e} ({st_im} st)",
            transform=ax_b.transAxes,
            fontsize=7.2,
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": "white",
                "alpha": 0.92,
                "edgecolor": "#cccccc",
            },
        )

        ax_p.plot(x, d[f"bw_of_{tag}_p"], color="#1f77b4", lw=1.7)
        ax_p.plot(x, d[f"bw_im_{tag}_p"], color="#d62728", ls="--", lw=1.5)
        ax_p.plot(x, d["bw_ideal_p"], color="#b030b0", ls=":", lw=1.5)
        if col == 0:
            ax_p.plot(x, d["bw_of_e0_s14_p"], color="#17becf", ls="-.", lw=1.1, alpha=0.85)
        ax_p.set_ylim(0.0, 1.08)
        ax_p.set_xlabel(r"$x$ (code units)")
        if col == 0:
            ax_p.set_ylabel(r"Thermal pressure $p$")

        if show_ref:
            # Digitized Lier+25 Fig. 3 BHAC (Nx=1024) probes with staggered marker sizes
            # so overlapping right-column probes remain individually visible.
            for ax, fld in ((ax_b, "By"), (ax_p, "p")):
                for x_probe in (0.15, 0.30):
                    ax.axvline(x_probe, color="#999999", ls=":", lw=0.7, zorder=1)
                h_of = ax.plot(
                    0.15, p15[f"oneform_{fld}"][col], "o", mec="#1f77b4", **{**ref_style, "ms": 8.6}
                )
                h_im = ax.plot(
                    0.15, p15[f"imex_{fld}"][col], "D", mec="#d62728", **{**ref_style, "ms": 6.6}
                )
                h_id = ax.plot(
                    [0.15, 0.30],
                    [p15[f"ideal_{fld}"], p30[f"ideal_{fld}"]],
                    "s",
                    mec="#b030b0",
                    **{**ref_style, "ms": 5.2},
                )
            if col == 0:
                ref_handles = [h_of[0], h_im[0], h_id[0]]
            # Residual callout at x = 0.15: this work minus BHAC reference
            res_lines = []
            for lbl, key, pre in (("OF", "oneform", "bw_of"), ("IMEX", "imex", "bw_im")):
                num_b = float(np.interp(0.15, x, d[f"{pre}_{tag}_By"]))
                num_p = float(np.interp(0.15, x, d[f"{pre}_{tag}_p"]))
                db = num_b - float(p15[f"{key}_By"][col])
                dp = num_p - float(p15[f"{key}_p"][col])
                res_lines.append(rf"{lbl}: $\Delta B^y$ {db:+.3f}, $\Delta p$ {dp:+.3f}")
            ax_p.text(
                0.97,
                0.95,
                "This work - BHAC at $x=0.15$\n" + "\n".join(res_lines),
                transform=ax_p.transAxes,
                ha="right",
                va="top",
                fontsize=7.0,
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "facecolor": "white",
                    "alpha": 0.92,
                    "edgecolor": "#cccccc",
                },
            )

    handles = [l1, l2, l3] + ([l4] if l4 is not None else [])
    if ref_handles:
        ref_handles[0].set_label(r"Lier+25 Fig. 3 (BHAC $N_x=1024$, digitized): One-form")
        ref_handles[1].set_label(r"Lier+25 Fig. 3 (BHAC $N_x=1024$, digitized): IMEX")
        ref_handles[2].set_label(r"Lier+25 Fig. 3 (BHAC $N_x=1024$, digitized): Ideal")
        handles += ref_handles
    else:
        fig.text(0.5, 0.005, f"BHAC refs omitted: t={t_bw:.2f} != paper t=0.4", ha="center")
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=3 if ref_handles else 2,
        frameon=True,
        framealpha=0.95,
        fontsize=8.8,
    )
    out_path = out_dir / "fig3_brio_wu_shock_comparison.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig4(d: np.lib.npyio.NpzFile, out_dir: Path) -> Path:
    """Independent Theory & Causality Audit (Appendix B; distinct from Paper Fig. 4 blast)."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.2), constrained_layout=True)
    fig.suptitle(
        "Independent Linearized Dispersion & Appendix B Causality Audit (code units, $c=1$; "
        "not Lier+25 Fig. 4 blast)",
        fontsize=10.8,
        fontweight="bold",
    )

    # Panel (a): Finite-kappa Alfvén cubic dispersion with ALL 3 exact branches (fixes M2!)
    ax0 = axes[0]
    kap = d["alf_kappa"]
    re_s = d["alf_roots_re"]  # shape (121, 3), sorted ascending in Re(s) -> -Re(s) descending!
    over = d["alf_is_overdamped"].astype(bool)
    ax0.semilogx(
        kap, d["alf_phase_spd"], color="#1f77b4", lw=2.1, label=r"Phase $|\mathrm{Im}\,s|/\kappa$"
    )
    v_lo = float(np.sqrt(1.0 / 26.0))
    v_hi = float(np.sqrt(1.0 / 26.0 + 0.5))
    ax0.axhline(v_lo, color="#1f77b4", ls=":", lw=1.1, label=rf"Ideal $v_A\cos\theta={v_lo:.3f}$")
    ax0.axhline(
        v_hi, color="#0b3c5d", ls="--", lw=1.1, label=rf"BDNK $\sqrt{{a+r/\tau}}={v_hi:.3f}$"
    )
    if np.any(over):
        k_ov = kap[over]
        ax0.axvspan(
            float(k_ov[0]) * 0.85,
            float(k_ov[-1]) * 1.15,
            color="#ffe0b2",
            alpha=0.55,
            label="3-real-root gap",
        )
    ax0.set_xlabel(r"Wavenumber $\kappa$")
    ax0.set_ylabel(r"Alfvén phase speed $|\omega_R|/\kappa$", color="#1f77b4")
    ax0.tick_params(axis="y", colors="#1f77b4")
    ax0.set_ylim(0.0, 0.92)
    ax0.set_title("(a) Finite-$\\kappa$ Alfvén Cubic (3 Exact Roots)")

    ax0r = ax0.twinx()
    # Plot all 3 distinct damping branches -Re(s_0) >= -Re(s_1) >= -Re(s_2)
    ax0r.loglog(
        kap, -re_s[:, 0], color="#d62728", lw=1.4, ls=":", label=r"$-\mathrm{Re}\,s_1$ (fast)"
    )
    ax0r.loglog(
        kap, -re_s[:, 1], color="#d95f02", lw=1.7, ls="-.", label=r"$-\mathrm{Re}\,s_2$ (mid)"
    )
    ax0r.loglog(
        kap,
        -re_s[:, 2],
        color="#8c564b",
        lw=1.3,
        ls="--",
        alpha=0.85,
        label=r"$-\mathrm{Re}\,s_3$ (slow)",
    )
    ax0r.set_ylabel(r"Damping rates $-\mathrm{Re}\,s_j$", color="#b34700")
    ax0r.tick_params(axis="y", colors="#b34700")
    ax0r.grid(False)
    h1, l1 = ax0.get_legend_handles_labels()
    h2, l2 = ax0r.get_legend_handles_labels()
    ax0.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=6.2, frameon=True, framealpha=0.94)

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
        f"Density-consistent Eq. (B9d) vs.\n6-var eigenproblem diff: {eig_diff:.1e}",
        transform=ax1.transAxes,
        fontsize=7.3,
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
    ax1.set_title("(b) Repaired Appendix B Wavefronts")
    ax1.legend(loc="upper left", fontsize=7.4, frameon=True, framealpha=0.92)

    # Panel (c): Causality phase map for fixed rho=p=1 (p/w = 1/3, gamma_hat = 2), 31-angle max
    ax2 = axes[2]
    sm = d["cmap_sigma_m"]
    tr = d["cmap_tau_over_r"]
    wmap = d["cmap_max_w"]
    levels = np.linspace(0.60, 1.60, 21)
    cf = ax2.contourf(sm, tr, wmap, levels=levels, cmap="coolwarm", extend="both")
    cs = ax2.contour(sm, tr, wmap, levels=[1.0], colors="k", linewidths=2.0)
    ax2.clabel(cs, fmt=r"Causal $|W|=1$", fontsize=7.8, inline=True)
    ax2.plot(
        sm, 1.0 + sm, color="#222222", ls="--", lw=1.4, label=r"Alfvén bound $\tau/r = 1+\sigma_M$"
    )
    # Mark Tube Left (exact slice p/w=1/3) and Tube Right (projected ref, actual p/w=0.308)
    ax2.plot(0.25 / 3.0, 2.0, "go", ms=6.5, mec="k", label=r"Tube Left ($p/w=1/3$, causal)")
    ax2.plot(
        0.25 / 0.325,
        2.0,
        "rX",
        ms=7.5,
        mec="k",
        label=r"Tube Right proj. ($2r$, $1.32c$)",
    )
    ax2.plot(
        0.25 / 0.325,
        4.0,
        "bs",
        ms=6.5,
        mec="k",
        label=r"Tube Right proj. ($4r$, $0.94c$)",
    )
    ax2.set_xscale("log")
    ax2.set_xlim(sm[0], sm[-1])
    ax2.set_ylim(tr[0], tr[-1])
    ax2.set_xlabel(r"Magnetization $\sigma_M = b_0^2/w_0$ ($\hat{\gamma}=2$, $p/w=1/3$ slice)")
    ax2.set_ylabel(r"Relaxation ratio $\tau/r$")
    ax2.set_title(r"(c) Causality Map ($p/w=1/3$ Slice, 31-Angle Max)")
    ax2.legend(loc="upper left", fontsize=7.0, frameon=True, framealpha=0.92)
    cbar = fig.colorbar(cf, ax=ax2, pad=0.02)
    cbar.set_label(rf"$\max_\theta |W|/c$ (sat. $>1.6$; max {np.max(wmap):.2f})")

    out_path = out_dir / "fig4_dispersion_causality_audit.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def render_figures(out_dir: Path) -> list[Path]:
    npz_path = out_dir / "results.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing simulation output: {npz_path}")
    ref = _load_paper_targets()
    with np.load(npz_path) as d:
        return [
            _plot_fig1(d, ref, out_dir),
            _plot_fig2(d, ref, out_dir),
            _plot_fig3(d, ref, out_dir),
            _plot_fig4(d, out_dir),
        ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Lier et al. (2025) figures.")
    parser.add_argument("--scale", choices=("test", "default", "paper"), default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out, scale=args.scale)
    paths = render_figures(out_dir)
    print("Rendered figures:")
    for p in paths:
        print(f"  {p}")


if __name__ == "__main__":
    main()
