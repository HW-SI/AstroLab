"""Plotting suite for Mao et al. (2026) AMSP disc-occultation reproduction.

Generates:
- outputs/fig1_ray_trajectories.png             : Curved Schwarzschild rays & disc hole (Fig. 1)
- outputs/fig2_cross_check_profiles.png         : Spherical profiles & Eq. 2 vs exact (Fig. 2)
- outputs/fig3_relative_obscuration.png         : 4D MC Relative Obscuration triangle (Fig. 3)
- outputs/fig4_scenarios_and_inference_bias.png : Scenario A/B profiles & Asimov bias (Fig. 4+)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import main as m  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11,
        "legend.fontsize": 7.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "axes.linewidth": 1.1,
    }
)


def _truncate_at_disc(
    r_arr: np.ndarray, th_arr: np.ndarray, r_in: float
) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Stop a curved polar trajectory at the equatorial plane (theta = pi/2) if r_d >= r_in."""
    s_side = np.sign(th_arr - 0.5 * np.pi)
    cross_idx = np.flatnonzero(s_side[:-1] * s_side[1:] <= 0.0)
    if cross_idx.size == 0:
        return r_arr, th_arr, None
    k = int(cross_idx[0])
    t0, t1 = float(th_arr[k]), float(th_arr[k + 1])
    frac = (0.5 * np.pi - t0) / (t1 - t0) if abs(t1 - t0) > 1e-12 else 0.0
    r_cross = float(r_arr[k] + frac * (r_arr[k + 1] - r_arr[k]))
    if r_cross >= r_in:
        return (
            np.append(r_arr[: k + 1], r_cross),
            np.append(th_arr[: k + 1], 0.5 * np.pi),
            r_cross,
        )
    return r_arr, th_arr, r_cross


def plot_fig1(res: dict[str, np.ndarray], out_dir: Path) -> None:
    """Figure 1: Polar Schwarzschild photon trajectories and equatorial thin-disc blocking."""
    fig = plt.figure(figsize=(7.0, 7.0), dpi=180)
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)

    th_circ = np.linspace(0.0, 2.0 * np.pi, 360)
    ax.plot(th_circ, np.full_like(th_circ, m.R_EQ_BASE_KM), "k--", lw=1.6, label="Star (12 km)")
    ax.plot(
        [0.5 * np.pi, 0.5 * np.pi],
        [m.R_IN_BASE_KM, 57.5],
        "k-",
        lw=4.5,
        label=r"Opaque disc ($r \geq 24.5$ km)",
    )
    ax.plot([1.5 * np.pi, 1.5 * np.pi], [m.R_IN_BASE_KM, 57.5], "k-", lw=4.5)
    ax.plot([0.0, 0.0], [0.0, 60.0], color="#475569", lw=0.9)
    ax.plot([np.pi, np.pi], [0.0, 60.0], color="#475569", lw=0.9)

    colors = ["#dc2626", "#16a34a", "#2563eb", "#9333ea"]
    alphas = res["alphas_deg"]
    for idx, (al_d, col) in enumerate(zip(alphas, colors)):
        rn, tn, _ = _truncate_at_disc(res["ray_n_r"][idx], res["ray_n_th"][idx], m.R_IN_BASE_KM)
        lbl = rf"$\theta=45^\circ, \alpha={al_d:.0f}^\circ$"
        if int(al_d) == 40:
            lbl += " (crosses at 109.9 km)"
        elif int(al_d) == 60:
            lbl += " (blocked at 24.6 km)"
        elif int(al_d) == 90:
            lbl += " (passes hole, 14.1 km)"
        ax.plot(tn, rn, color=col, lw=1.7, ls="-", label=lbl)
    for idx, (al_d, col) in enumerate(zip(alphas, colors)):
        rs, ts, _ = _truncate_at_disc(res["ray_s_r"][idx], res["ray_s_th"][idx], m.R_IN_BASE_KM)
        ax.plot(
            2.0 * np.pi - ts,
            rs,
            color=col,
            lw=1.7,
            ls="--",
            label=rf"$\theta=135^\circ, \alpha={al_d:.0f}^\circ$",
        )

    ax.scatter(
        [np.radians(45.0), 2.0 * np.pi - np.radians(135.0)],
        [m.R_EQ_BASE_KM, m.R_EQ_BASE_KM],
        color="k",
        s=34,
        zorder=6,
    )
    ax.set_ylim(0.0, 60.0)
    ax.set_yticks([12.0, 24.5, 40.0, 60.0])
    ax.set_yticklabels(["12", "24.5", "40", "60 km"], fontsize=8.5)
    ax.set_xticks(np.radians([0, 45, 90, 135, 180, 225, 270, 315]))
    ax.set_xticklabels(
        ["0° (N)", "45°", "90° (Disc)", "135°", "180° (S)", "135°", "90° (Disc)", "45°"],
        fontsize=8.3,
    )
    ax.tick_params(axis="x", pad=12)
    ax.set_title("Fig. 1: Curved Schwarzschild Rays (Display Cutoff 60 km)", pad=18)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=2, frameon=True, fontsize=7.4)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_ray_trajectories.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2(res: dict[str, np.ndarray], summary: dict[str, object], out_dir: Path) -> None:
    """Figure 2: Two-cycle spherical-star pulse profiles & Beloborodov Eq. 2 vs exact check."""
    ph = res["f2_phases"]
    ph2 = np.concatenate([ph, ph + 1.0])

    def _dup(arr: np.ndarray) -> np.ndarray:
        return np.concatenate([arr, arr])

    fig, axes = plt.subplots(3, 1, figsize=(7.8, 9.0), dpi=180, sharex=True)

    # Top: Total & Primary (With Occ) — legend positioned cleanly above curves.
    ax = axes[0]
    ax.plot(
        ph2, _dup(res["f2_ex_tot"]), color="#cbd5e1", lw=4.0, label="Exact geodesic: Total (Occ)"
    )
    ax.plot(ph2, _dup(res["f2_tot_occ"]), "k--", lw=1.6, label="Beloborodov Eq. (2): Total (Occ)")
    ax.plot(ph2, _dup(res["f2_p1_occ"]), color="#dc2626", ls="-.", lw=1.6, label="Primary (Occ)")
    ax.set_ylim(0.80, 1.22)
    ax.set_ylabel("Normalized flux")
    ax.set_title(
        r"Fig. 2: Spherical-Star Mask Check ($1.4\,M_\odot, 12\,\mathrm{km}, i=58^\circ$)"
        "\n"
        r"Mao et al. (2026) Fig. 2 cross-check "
        r"($\theta_{\rm p}=14^\circ$, $\zeta=33^\circ$, $R_{\rm in}=24.5\,\mathrm{km}$, $h=-0.65$)",
        fontsize=9.6,
    )
    ax.legend(loc="upper center", ncol=3, frameon=True, fontsize=7.6)

    # Middle: Secondary (With Occ vs No Occ) — legend cleanly above peaks.
    ax = axes[1]
    ax.plot(
        ph2,
        _dup(res["f2_ex_p2_occ"]),
        color="#cbd5e1",
        lw=4.0,
        label="Exact geodesic: Secondary (Occ)",
    )
    ax.plot(
        ph2,
        _dup(res["f2_p2_occ"]),
        color="#dc2626",
        ls="-.",
        lw=1.6,
        label="Eq. (2): Secondary (Occ)",
    )
    ax.plot(ph2, _dup(res["f2_p2_no"]), "k--", lw=1.6, label="Secondary (No Occ)")
    ax.set_ylim(-0.04, 0.50)
    ax.set_ylabel("Normalized flux")
    ax.legend(loc="upper center", ncol=3, frameon=True, fontsize=7.6)

    # Bottom: Common-normalization residual (Eq. 2 minus exact geodesic) with zoomed y-axis.
    ax = axes[2]
    diff_tot = res["f2_tot_occ"] - res["f2_ex_tot"]
    max_d = max(float(np.max(np.abs(diff_tot))), 1e-4)
    lim = max(2.2 * max_d, 5e-4)  # headroom for the paper cross-check callout
    ax.axhline(0.0, color="#64748b", lw=0.9, ls="--")
    f2s = summary["fig2_cross_check"]
    lbl_d = (
        f"Eq. (2) − Exact (max common={f2s['max_common_diff_eq2_vs_exact']:.2e}, "
        f"max rel sec={f2s['max_rel_diff_sec_above_1e3']:.2e})"
    )
    ax.plot(ph2, _dup(diff_tot), "k-", lw=1.4, label=lbl_d)
    max_common = float(f2s["max_common_diff_eq2_vs_exact"])
    max_rel_sec = float(f2s["max_rel_diff_sec_above_1e3"])
    tot_pk = float(np.max(res["f2_tot_occ"]))
    tot_ph = float(ph[int(np.argmax(res["f2_tot_occ"]))])
    ax.text(
        0.012,
        0.95,
        "Internal mask check (Eq. 2 vs. exact): "
        r"max $|\Delta P|/\langle P_{\rm tot}\rangle$ = "
        f"{max_common:.2e}, rel. sec. = {max_rel_sec:.2e}\n"
        f"Total peak {tot_pk:.3f} at phase {tot_ph:.2f}; "
        r"(Mao+26 Fig. 2 X-PSI vs. IC inter-code diff: $|\sigma_P| < 4\times10^{-3}$)",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.2,
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#94a3b8", "alpha": 0.92},
    )
    ax.set_ylim(-lim, lim)
    ax.set_xlim(0.0, 2.0)
    ax.set_xlabel("Rotational phase (cycles)")
    ax.set_ylabel(r"$\Delta P / \langle P_{\mathrm{tot}} \rangle$")
    ax.legend(loc="lower center", frameon=True, fontsize=7.6)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_cross_check_profiles.png")
    plt.close(fig)


def _fig3_paper_comparison_text(res: dict[str, np.ndarray], ok: np.ndarray) -> str:
    """Summarize reproduced RO trends next to the qualitative Mao et al. (2026) RO survey."""
    ro = res["scan_ro"][ok]
    inc = res["scan_i_deg"][ok]
    th = res["scan_th_deg"][ok]
    r_in = res["scan_r_in_km"][ok]
    zeta = res["scan_zeta_deg"][ok]

    def _mean(sel: np.ndarray) -> float:
        return float(np.mean(ro[sel])) if np.any(sel) else float("nan")

    rows = [
        "Reproduced vs. Mao et al. (2026) RO survey (paper Fig. 3)",
        f"All draws: <RO> = {float(np.mean(ro)):.3f}, range [{np.min(ro):.2f}, {np.max(ro):.2f}]",
        f"i <= 30 / >= 75 deg: {_mean(inc <= 30.0):.3f} / {_mean(inc >= 75.0):.3f}"
        "  [paper: ~0.5 at high i]",
        f"theta >= 150 deg: {_mean(th >= 150.0):.3f}  [paper: ~0.6 near S pole]",
        f"R_in <= 16 / >= 26 km: {_mean(r_in <= 16.0):.3f} / {_mean(r_in >= 26.0):.3f}"
        "  [paper: falls with R_in]",
        f"zeta <= 30 / >= 60 deg: {_mean(zeta <= 30.0):.3f} / {_mean(zeta >= 60.0):.3f}"
        "  [paper: weak]",
        "Bolometric h = -0.65 baseline vs. paper Fig. 3 scan",
        "(radiation model not uniquely specified): compare trends only.",
    ]
    return "\n".join(rows)


def plot_fig3(res: dict[str, np.ndarray], out_dir: Path) -> None:
    """Figure 3: 4D Monte Carlo Relative Obscuration triangle (masking <2-sample cells)."""
    ro = res["scan_ro"]
    ok = np.isfinite(ro)
    cols = [
        (res["scan_i_deg"][ok], np.linspace(0.0, 90.0, 13), r"$i$ (deg)"),
        (res["scan_th_deg"][ok], np.linspace(0.0, 180.0, 13), r"$\theta$ (deg)"),
        (res["scan_r_in_km"][ok], np.linspace(12.0, 30.0, 13), r"$R_{\mathrm{in}}$ (km)"),
        (res["scan_zeta_deg"][ok], np.linspace(0.0, 90.0, 13), r"$\zeta$ (deg)"),
    ]
    ro_ok = ro[ok]

    fig, axes = plt.subplots(4, 4, figsize=(9.8, 8.9), dpi=180)
    last_im = None
    for r in range(4):
        for c in range(4):
            ax = axes[r, c]
            if c > r:
                ax.axis("off")
                continue
            x_v, x_e, x_lbl = cols[c]
            if r == c:
                xc = 0.5 * (x_e[:-1] + x_e[1:])
                means = np.full(xc.size, np.nan)
                stds = np.full(xc.size, np.nan)
                for b in range(xc.size):
                    sel = (x_v >= x_e[b]) & (x_v < x_e[b + 1])
                    if int(np.sum(sel)) >= 2:
                        means[b] = float(np.mean(ro_ok[sel]))
                        stds[b] = float(np.std(ro_ok[sel]))
                ax.plot(xc, means, color="#7e22ce", lw=2.0, label="Bin mean $RO$")
                ax.fill_between(
                    xc,
                    np.clip(means - stds, 0.0, 1.0),
                    np.clip(means + stds, 0.0, 1.0),
                    color="#d8b4fe",
                    alpha=0.45,
                    label=r"$\pm 1\sigma$ (clipped $[0,1]$)",
                )
                ax.set_ylim(0.0, 1.0)
                if r == 0:
                    ax.set_ylabel("$RO$")
                    ax.legend(loc="upper left", fontsize=7.0, frameon=True)
            else:
                y_v, y_e, y_lbl = cols[r]
                grid = np.full((y_e.size - 1, x_e.size - 1), np.nan)
                for iy in range(y_e.size - 1):
                    sy = (y_v >= y_e[iy]) & (y_v < y_e[iy + 1])
                    for ix in range(x_e.size - 1):
                        sel = sy & (x_v >= x_e[ix]) & (x_v < x_e[ix + 1])
                        if int(np.sum(sel)) >= 2:
                            grid[iy, ix] = float(np.mean(ro_ok[sel]))
                cmap = plt.get_cmap("plasma").copy()
                cmap.set_bad("#d9d9d9")  # cells with < 2 draws (matches the title note)
                last_im = ax.pcolormesh(
                    x_e, y_e, np.ma.masked_invalid(grid), cmap=cmap, vmin=0.0, vmax=0.65
                )
                if c == 0:
                    ax.set_ylabel(y_lbl)
                else:
                    ax.set_yticklabels([])
            if r == 3:
                ax.set_xlabel(x_lbl)
            else:
                ax.set_xticklabels([])

    fig.suptitle(
        f"Fig. 3: Single-Spot Relative Obscuration ($N={int(np.sum(ok))}$, $<2$ draws grey)",
        y=0.995,
        fontsize=11.0,
    )
    fig.text(
        0.36,
        0.935,
        _fig3_paper_comparison_text(res, ok),
        va="top",
        ha="left",
        fontsize=7.6,
        linespacing=1.35,
        bbox={"boxstyle": "round,pad=0.5", "fc": "#f8fafc", "ec": "#7e22ce", "lw": 1.0},
    )
    fig.subplots_adjust(right=0.87, hspace=0.14, wspace=0.28, top=0.95)
    if last_im is not None:
        cax = fig.add_axes([0.90, 0.14, 0.022, 0.76])
        cb = fig.colorbar(last_im, cax=cax, extend="max")
        cb.set_label("Mean Relative Obscuration ($RO$)")
    fig.savefig(out_dir / "fig3_relative_obscuration.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4(res: dict[str, np.ndarray], summary: dict[str, object], out_dir: Path) -> None:
    """Figure 4 & Inference Diagnostic: Scenario A/B profiles & fixed-geometry Asimov bias."""
    ph = res["sc_phases"]
    ph2 = np.concatenate([ph, ph + 1.0])

    def _dup(a: np.ndarray) -> np.ndarray:
        return np.concatenate([a, a])

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.2), dpi=180)

    # Panel (a): Scenario A bolometric profiles (self-normalized & common-normalized flux loss).
    ax = axes[0, 0]
    ax.plot(ph2, _dup(res["sc_a_no_iso"]), color="#dc2626", ls="--", lw=1.7, label="No Occ ($h=0$)")
    ax.plot(ph2, _dup(res["sc_a_occ_iso"]), "k-", lw=2.0, label="With Occ (self-norm, $h=0$)")
    ax.plot(
        ph2,
        _dup(res["sc_a_occ_common"]),
        color="#2563eb",
        ls="-.",
        lw=1.5,
        label="With Occ (common norm vs No Occ)",
    )
    ax.plot(
        ph2,
        _dup(res["sc_a_occ_beam"]),
        color="#0f766e",
        ls=":",
        lw=1.6,
        label="With Occ ($h=+0.5$)",
    )
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(0.75, 1.32)
    ax.set_xlabel("Phase (cycles)")
    ax.set_ylabel("Normalized bolometric flux")
    ax.set_title(r"(a) Scenario A ($\cos\theta_{\rm p}=0.97, \cos i=0.53$)")
    ax.legend(loc="upper center", ncol=2, frameon=True, fontsize=7.3)
    ax.text(
        0.02,
        0.04,
        f"This work ($h=0$ occ) peak {float(np.max(res['sc_a_occ_iso'])):.2f} "
        "(Mao+26 slab peak ~1.28)",
        transform=ax.transAxes,
        fontsize=6.9,
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#cbd5e1", "alpha": 0.9},
    )

    # Panel (b): Scenario B bolometric profiles.
    ax = axes[0, 1]
    ax.plot(ph2, _dup(res["sc_b_no_iso"]), color="#dc2626", ls="--", lw=1.7, label="No Occ ($h=0$)")
    ax.plot(ph2, _dup(res["sc_b_occ_iso"]), "k-", lw=2.0, label="With Occ (self-norm, $h=0$)")
    ax.plot(
        ph2,
        _dup(res["sc_b_occ_common"]),
        color="#2563eb",
        ls="-.",
        lw=1.5,
        label="With Occ (common norm vs No Occ)",
    )
    ax.plot(
        ph2,
        _dup(res["sc_b_occ_beam"]),
        color="#0f766e",
        ls=":",
        lw=1.6,
        label="With Occ ($h=+0.5$)",
    )
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(0.62, 1.72)
    ax.set_xlabel("Phase (cycles)")
    ax.set_ylabel("Normalized bolometric flux")
    ax.set_title(r"(b) Scenario B ($\cos\theta_{\rm p}=0.50, \cos i=0.53$)")
    ax.legend(loc="upper center", ncol=2, frameon=True, fontsize=7.3)
    ax.text(
        0.02,
        0.04,
        f"This work ($h=0$ occ) peak {float(np.max(res['sc_b_occ_iso'])):.2f} "
        "(Mao+26 slab peak ~1.7)",
        transform=ax.transAxes,
        fontsize=6.9,
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#cbd5e1", "alpha": 0.9},
    )

    # Panels (c) & (d): Fixed-geometry (M, R_eq) Asimov Delta(-ln L) + Poisson trials.
    mg = res["bias_m_grid"]
    rg = res["bias_r_grid"]
    bd = summary["fig4_bias_diagnostic"]
    msun = r"$M_\odot$"
    paper_a = (
        f"Mao+26 X-PSI, A3 (no occ) / A4 (occ): M = 1.54 / 1.53 {msun};\n"
        "truth missed at 68% even with blocking (geometry-driven)"
    )
    paper_b = (
        f"Mao+26 X-PSI, B12 (no occ): extra 2.27 {msun}, 15.75 km mode with\n"
        f"free secondary spot; B13 (occ): single mode 1.41 $\\pm$ 0.04 {msun}"
    )
    specs = [
        (
            axes[1, 0],
            "bias_a_dnll_occ",
            "bias_a_dnll_no",
            "bias_a_trials_no",
            bd["scenario_a_asimov_no_occ"],
            "(c) Scenario A: Fixed-Geometry Asimov $\\Delta(-\\ln\\mathcal{L})$ Slice",
            paper_a,
        ),
        (
            axes[1, 1],
            "bias_b_dnll_occ",
            "bias_b_dnll_no",
            "bias_b_trials_no",
            bd["scenario_b_asimov_no_occ"],
            "(d) Scenario B: Fixed-Geometry Asimov $\\Delta(-\\ln\\mathcal{L})$ Slice",
            paper_b,
        ),
    ]
    for ax, k_occ, k_no, k_tr, f_no, title, paper_txt in specs:
        ax.text(
            0.02,
            0.98,
            f"This slice (fixed geometry): No-Occ M = {f_no['mass_msun']:.2f} vs. "
            f"truth {m.M_BASE_MSUN:.2f} {msun}\n" + paper_txt,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=6.6,
            zorder=9,
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#64748b", "alpha": 0.9},
        )
        levels = [1.15, 3.09, 5.91]
        ax.contourf(
            mg,
            rg,
            res[k_occ].T,
            levels=[0.0, 1.15, 3.09, 5.91],
            colors=["#bbf7d0", "#dcfce7", "#f0fdf4"],
            alpha=0.85,
        )
        ax.contour(mg, rg, res[k_occ].T, levels=levels, colors="#15803d", linewidths=1.6)
        ax.contour(
            mg, rg, res[k_no].T, levels=levels, colors="#dc2626", linewidths=1.6, linestyles="--"
        )
        ax.plot(
            [],
            [],
            color="#15803d",
            lw=1.6,
            label=rf"Matched Occ ({len(mg)}$\times${len(rg)} grid-rel. $\Delta\mathrm{{NLL}}$)",
        )
        ax.plot(
            [],
            [],
            color="#dc2626",
            lw=1.6,
            ls="--",
            label=r"No-Occ (grid-rel. $\Delta\mathrm{NLL}=1.15,3.09,5.91$)",
        )
        tr_pts = res[k_tr]
        ax.scatter(
            tr_pts[:, 0],
            tr_pts[:, 1],
            s=18,
            color="#ef4444",
            alpha=0.50,
            label="No-Occ Poisson trials",
        )
        ax.scatter(
            [f_no["mass_msun"]],
            [f_no["r_eq_km"]],
            marker="s",
            s=52,
            color="#991b1b",
            zorder=7,
            label=f"Asimov No-Occ MLE ({f_no['mass_msun']:.2f}, {f_no['r_eq_km']:.1f})",
        )
        ax.scatter(
            [m.M_BASE_MSUN],
            [m.R_EQ_BASE_KM],
            marker="*",
            s=140,
            color="#111111",
            zorder=8,
            label=r"Injected truth ($1.4\,M_\odot, 12\,\mathrm{km}$)",
        )
        ax.set_xlim(float(mg[0]), float(mg[-1]))
        ax.set_ylim(float(rg[0]), float(rg[-1]))
        ax.set_xlabel(r"Neutron star mass $M$ ($M_\odot$)")
        ax.set_ylabel(r"Equatorial radius $R_{\mathrm{eq}}$ (km)")
        ax.set_title(title)
        ax.legend(loc="lower right", frameon=True, fontsize=7.0)

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_scenarios_and_inference_bias.png")
    plt.close(fig)


def generate_all_figures(out_dir: Path) -> None:
    """Load saved outputs and render all target figures."""
    with np.load(out_dir / "results.npz") as data:
        res = {k: data[k] for k in data.files}
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    plot_fig1(res, out_dir)
    plot_fig2(res, summary, out_dir)
    plot_fig3(res, out_dir)
    plot_fig4(res, summary, out_dir)
