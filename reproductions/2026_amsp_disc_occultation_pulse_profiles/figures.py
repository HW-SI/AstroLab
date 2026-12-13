"""Plotting suite for Mao et al. (2026) AMSP disc-occultation reproduction.

Generates:
- outputs/fig1_ray_trajectories.png             : Curved Schwarzschild rays & disc hole (Fig. 1)
- outputs/fig2_cross_check_profiles.png         : Spherical profiles & Eq. 2 vs exact (Fig. 2)
- outputs/fig3_relative_obscuration.png         : 4D MC Relative Obscuration triangle (Fig. 3)
- outputs/fig4_scenarios_and_inference_bias.png : Scenario A/B profiles & Poisson bias (Fig. 4+)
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
        "legend.fontsize": 8.0,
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
    fig = plt.figure(figsize=(6.8, 6.8), dpi=180)
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)

    # Star surface circle & thin opaque equatorial disc from R_in = 24.5 km to 60 km.
    th_circ = np.linspace(0.0, 2.0 * np.pi, 360)
    ax.plot(
        th_circ, np.full_like(th_circ, m.R_EQ_BASE_KM), "k--", lw=1.6, label="Star surface (12 km)"
    )
    ax.plot(
        [0.5 * np.pi, 0.5 * np.pi],
        [m.R_IN_BASE_KM, 58.5],
        "k-",
        lw=4.5,
        label=r"Accretion disc ($r \geq 24.5$ km)",
    )
    ax.plot([1.5 * np.pi, 1.5 * np.pi], [m.R_IN_BASE_KM, 58.5], "k-", lw=4.5)
    ax.plot([0.0, 0.0], [0.0, 60.0], color="#475569", lw=0.9)
    ax.plot([np.pi, np.pi], [0.0, 60.0], color="#475569", lw=0.9)

    colors = ["#dc2626", "#16a34a", "#2563eb", "#9333ea"]
    alphas = res["alphas_deg"]
    for idx, (al_d, col) in enumerate(zip(alphas, colors)):
        rn, tn, _ = _truncate_at_disc(res["ray_n_r"][idx], res["ray_n_th"][idx], m.R_IN_BASE_KM)
        ax.plot(
            tn, rn, color=col, lw=1.7, ls="-", label=rf"$\theta=45^\circ, \alpha={al_d:.0f}^\circ$"
        )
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
        fontsize=8.5,
    )
    ax.tick_params(axis="x", pad=9)
    ax.set_title("Fig. 1: Curved Schwarzschild Photon Rays & Equatorial Disc Occultation", pad=16)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.27), ncol=2, frameon=True, fontsize=7.8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_ray_trajectories.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2(res: dict[str, np.ndarray], out_dir: Path) -> None:
    """Figure 2: Two-cycle spherical-star pulse profiles & Beloborodov Eq. 2 vs exact check."""
    ph = res["f2_phases"]
    ph2 = np.concatenate([ph, ph + 1.0])

    def _dup(arr: np.ndarray) -> np.ndarray:
        return np.concatenate([arr, arr])

    fig, axes = plt.subplots(3, 1, figsize=(7.6, 8.6), dpi=180, sharex=True)

    # Top: Total (With Occ) & Primary (With Occ).
    ax = axes[0]
    ax.plot(
        ph2,
        _dup(res["f2_ex_tot"]),
        color="#cbd5e1",
        lw=4.0,
        label="Exact geodesic: Total (With Occ)",
    )
    ax.plot(
        ph2, _dup(res["f2_tot_occ"]), "k--", lw=1.6, label="Eq. (2) Beloborodov: Total (With Occ)"
    )
    ax.plot(
        ph2,
        _dup(res["f2_p1_occ"]),
        color="#dc2626",
        ls="-.",
        lw=1.6,
        label="Primary spot (With Occ)",
    )
    ax.set_ylim(0.80, 1.18)
    ax.set_ylabel("Normalized flux")
    ax.set_title(
        r"Fig. 2: Spherical-Star Pulse Cross-Check "
        r"($1.4\,M_\odot, 12\,\mathrm{km}, i=58^\circ$)"
    )
    ax.legend(loc="upper right", frameon=True, fontsize=8.0)

    # Middle: Secondary (With Occ vs No Occ).
    ax = axes[1]
    ax.plot(
        ph2,
        _dup(res["f2_ex_p2_occ"]),
        color="#cbd5e1",
        lw=4.0,
        label="Exact geodesic: Secondary (With Occ)",
    )
    ax.plot(
        ph2,
        _dup(res["f2_p2_occ"]),
        color="#dc2626",
        ls="-.",
        lw=1.6,
        label="Eq. (2): Secondary (With Occ)",
    )
    ax.plot(ph2, _dup(res["f2_p2_no"]), "k--", lw=1.6, label="Secondary (No Occ)")
    ax.set_ylim(-0.04, 0.46)
    ax.set_ylabel("Normalized flux")
    ax.legend(loc="upper right", frameon=True, fontsize=8.0)

    # Bottom: Signed difference (Eq. 2 minus exact geodesic) normalized by mean total flux.
    ax = axes[2]
    diff_tot = res["f2_tot_occ"] - res["f2_ex_tot"]
    diff_sec = res["f2_p2_occ"] - res["f2_ex_p2_occ"]
    ax.axhline(0.0, color="#64748b", lw=0.9, ls="--")
    ax.axhline(
        0.004, color="#94a3b8", lw=0.8, ls=":", label="Paper X-PSI vs IC bound ($\\pm 0.004$)"
    )
    ax.axhline(-0.004, color="#94a3b8", lw=0.8, ls=":")
    ax.plot(ph2, _dup(diff_tot), "k-", lw=1.4, label="Total: Eq. (2) − Exact")
    ax.plot(
        ph2, _dup(diff_sec), color="#2563eb", ls=":", lw=1.5, label="Secondary: Eq. (2) − Exact"
    )
    ax.set_ylim(-0.005, 0.005)
    ax.set_xlim(0.0, 2.0)
    ax.set_xlabel("Rotational phase (cycles)")
    ax.set_ylabel(r"$\Delta P / \langle P_{\mathrm{tot}} \rangle$")
    ax.legend(loc="lower right", frameon=True, fontsize=7.8)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_cross_check_profiles.png")
    plt.close(fig)


def plot_fig3(res: dict[str, np.ndarray], out_dir: Path) -> None:
    """Figure 3: 4D Monte Carlo Relative Obscuration corner/triangle plot."""
    ro = res["scan_ro"]
    ok = np.isfinite(ro)
    cols = [
        (res["scan_i_deg"][ok], np.linspace(0.0, 90.0, 13), r"$i$ (deg)"),
        (res["scan_th_deg"][ok], np.linspace(0.0, 180.0, 13), r"$\theta$ (deg)"),
        (res["scan_r_in_km"][ok], np.linspace(12.0, 30.0, 13), r"$R_{\mathrm{in}}$ (km)"),
        (res["scan_zeta_deg"][ok], np.linspace(0.0, 90.0, 13), r"$\zeta$ (deg)"),
    ]
    ro_ok = ro[ok]

    fig, axes = plt.subplots(4, 4, figsize=(9.6, 8.8), dpi=180)
    last_im = None
    for r in range(4):
        for c in range(4):
            ax = axes[r, c]
            if c > r:
                ax.axis("off")
                continue
            x_v, x_e, x_lbl = cols[c]
            if r == c:
                # 1D bin mean +/- 1sigma band.
                xc = 0.5 * (x_e[:-1] + x_e[1:])
                means = np.full(xc.size, np.nan)
                stds = np.full(xc.size, np.nan)
                for b in range(xc.size):
                    sel = (x_v >= x_e[b]) & (x_v < x_e[b + 1])
                    if np.any(sel):
                        means[b] = float(np.mean(ro_ok[sel]))
                        stds[b] = float(np.std(ro_ok[sel]))
                ax.plot(xc, means, color="#7e22ce", lw=2.0, label="Mean $RO$")
                ax.fill_between(
                    xc,
                    np.clip(means - stds, 0.0, 1.0),
                    np.clip(means + stds, 0.0, 1.0),
                    color="#d8b4fe",
                    alpha=0.45,
                    label=r"$\pm 1\sigma$",
                )
                ax.set_ylim(0.0, 1.0)
                if r == 0:
                    ax.set_ylabel("$RO$")
                    ax.legend(loc="upper left", fontsize=7.5, frameon=True)
            else:
                y_v, y_e, y_lbl = cols[r]
                grid = np.full((y_e.size - 1, x_e.size - 1), np.nan)
                for iy in range(y_e.size - 1):
                    sy = (y_v >= y_e[iy]) & (y_v < y_e[iy + 1])
                    for ix in range(x_e.size - 1):
                        sel = sy & (x_v >= x_e[ix]) & (x_v < x_e[ix + 1])
                        if np.any(sel):
                            grid[iy, ix] = float(np.mean(ro_ok[sel]))
                last_im = ax.pcolormesh(x_e, y_e, grid, cmap="plasma", vmin=0.0, vmax=0.65)
                if c == 0:
                    ax.set_ylabel(y_lbl)
                else:
                    ax.set_yticklabels([])
            if r == 3:
                ax.set_xlabel(x_lbl)
            else:
                ax.set_xticklabels([])

    fig.suptitle(
        f"Fig. 3: Single-Spot Relative Obscuration ($N={int(np.sum(ok))}$ visible geometries)",
        y=0.995,
        fontsize=11.5,
    )
    fig.subplots_adjust(right=0.87, hspace=0.14, wspace=0.28, top=0.95)
    if last_im is not None:
        cax = fig.add_axes([0.90, 0.14, 0.022, 0.76])
        cb = fig.colorbar(last_im, cax=cax)
        cb.set_label("Mean Relative Obscuration ($RO$)")
    fig.savefig(out_dir / "fig3_relative_obscuration.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4(res: dict[str, np.ndarray], summary: dict[str, object], out_dir: Path) -> None:
    """Figure 4 & Inference Bias: Scenario A/B profiles + Poisson (M, R_eq) bias contours."""
    ph = res["sc_phases"]
    ph2 = np.concatenate([ph, ph + 1.0])

    def _dup(a: np.ndarray) -> np.ndarray:
        return np.concatenate([a, a])

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.8), dpi=180)

    # Panel (a): Scenario A bolometric profiles.
    ax = axes[0, 0]
    ax.plot(ph2, _dup(res["sc_a_occ_iso"]), "k-", lw=2.0, label="With Occ (isotropic $h=0$)")
    ax.plot(
        ph2,
        _dup(res["sc_a_no_iso"]),
        color="#dc2626",
        ls="--",
        lw=1.7,
        label="No Occ (isotropic $h=0$)",
    )
    ax.plot(
        ph2,
        _dup(res["sc_a_occ_beam"]),
        color="#0f766e",
        ls="-.",
        lw=1.4,
        label="With Occ (forward-beamed $h=+0.5$)",
    )
    ax.plot(
        ph2,
        _dup(res["sc_a_no_beam"]),
        color="#0ea5e9",
        ls=":",
        lw=1.4,
        label="No Occ (forward-beamed $h=+0.5$)",
    )
    ax.set_xlim(0.0, 2.0)
    ax.set_xlabel("Phase (cycles)")
    ax.set_ylabel("Normalized bolometric flux")
    ax.set_title(r"(a) Scenario A ($\cos\theta_{\rm p}=0.97, \cos i=0.53$)")
    ax.legend(loc="lower right", frameon=True, fontsize=7.5)

    # Panel (b): Scenario B bolometric profiles.
    ax = axes[0, 1]
    ax.plot(ph2, _dup(res["sc_b_occ_iso"]), "k-", lw=2.0, label="With Occ (isotropic $h=0$)")
    ax.plot(
        ph2,
        _dup(res["sc_b_no_iso"]),
        color="#dc2626",
        ls="--",
        lw=1.7,
        label="No Occ (isotropic $h=0$)",
    )
    ax.plot(
        ph2,
        _dup(res["sc_b_occ_beam"]),
        color="#0f766e",
        ls="-.",
        lw=1.4,
        label="With Occ (forward-beamed $h=+0.5$)",
    )
    ax.plot(
        ph2,
        _dup(res["sc_b_no_beam"]),
        color="#0ea5e9",
        ls=":",
        lw=1.4,
        label="No Occ (forward-beamed $h=+0.5$)",
    )
    ax.set_xlim(0.0, 2.0)
    ax.set_xlabel("Phase (cycles)")
    ax.set_ylabel("Normalized bolometric flux")
    ax.set_title(r"(b) Scenario B ($\cos\theta_{\rm p}=0.50, \cos i=0.53$)")
    ax.legend(loc="upper right", frameon=True, fontsize=7.5)

    # Panels (c) & (d): 2D (M, R_eq) Poisson profile-likelihood shift (Matched vs No-Occ).
    mg = res["bias_m_grid"]
    rg = res["bias_r_grid"]
    bd = summary["fig4_bias_diagnostic"]
    specs = [
        (
            axes[1, 0],
            "bias_a_dnll_occ",
            "bias_a_dnll_no",
            bd["scenario_a_fit_occ"],
            bd["scenario_a_fit_no_occ"],
            "(c) Scenario A: $(M, R_{\\mathrm{eq}})$ Misspecification Shift",
        ),
        (
            axes[1, 1],
            "bias_b_dnll_occ",
            "bias_b_dnll_no",
            bd["scenario_b_fit_occ"],
            bd["scenario_b_fit_no_occ"],
            "(d) Scenario B: $(M, R_{\\mathrm{eq}})$ Misspecification Shift",
        ),
    ]
    for ax, k_occ, k_no, f_occ, f_no, title in specs:
        levels = [1.15, 3.09, 5.91]  # 68%, 95%, 99.7% 2D Delta(-ln L)
        ax.contourf(
            mg,
            rg,
            res[k_occ].T,
            levels=[0.0, 1.15, 3.09, 5.91],
            colors=["#bbf7d0", "#dcfce7", "#f0fdf4"],
            alpha=0.85,
        )
        ax.contour(
            mg, rg, res[k_occ].T, levels=levels, colors="#15803d", linewidths=1.7, linestyles="-"
        )
        ax.contour(
            mg, rg, res[k_no].T, levels=levels, colors="#dc2626", linewidths=1.6, linestyles="--"
        )
        ax.plot([], [], color="#15803d", lw=1.7, label="Matched model (With Occ) 68/95/99.7%")
        ax.plot(
            [],
            [],
            color="#dc2626",
            lw=1.5,
            ls="--",
            label="Misspecified model (No Occ) 68/95/99.7%",
        )
        ax.scatter(
            [m.M_BASE_MSUN],
            [m.R_EQ_BASE_KM],
            marker="*",
            s=140,
            color="#111111",
            zorder=8,
            label="Injected truth ($1.4\\,M_\\odot, 12\\,\\mathrm{km}$)",
        )
        ax.scatter(
            [f_occ["mass_msun"]],
            [f_occ["r_eq_km"]],
            marker="o",
            s=55,
            color="#15803d",
            zorder=7,
            label=f"4D MLE Occ ({f_occ['mass_msun']:.2f}, {f_occ['r_eq_km']:.1f})",
        )
        ax.scatter(
            [f_no["mass_msun"]],
            [f_no["r_eq_km"]],
            marker="s",
            s=55,
            color="#dc2626",
            zorder=7,
            label=f"4D MLE No-Occ ({f_no['mass_msun']:.2f}, {f_no['r_eq_km']:.1f})",
        )
        ax.set_xlabel(r"Neutron star mass $M$ ($M_\odot$)")
        ax.set_ylabel(r"Equatorial radius $R_{\mathrm{eq}}$ (km)")
        ax.set_title(title)
        ax.legend(loc="upper left", frameon=True, fontsize=7.0)

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_scenarios_and_inference_bias.png")
    plt.close(fig)


def generate_all_figures(out_dir: Path) -> None:
    """Load saved outputs and render all target figures."""
    with np.load(out_dir / "results.npz") as data:
        res = {k: data[k] for k in data.files}
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    plot_fig1(res, out_dir)
    plot_fig2(res, out_dir)
    plot_fig3(res, out_dir)
    plot_fig4(res, summary, out_dir)
