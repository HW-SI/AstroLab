"""Plotting suite for the H.E.S.S. Collaboration (2024) SS 433 reproduction.

Generates:
- outputs/figS13_timescales.png : Cooling & DSA acceleration timescales (Fig. S13)
- outputs/figS10_mwl_sed.png    : Multi-wavelength SEDs + S11 duration sweep (Fig. S10 + S11)
- outputs/fig4_gamma_profiles.png : Energy-dependent 1D gamma-ray flux profiles (Fig. 4 A-C)
- outputs/fig_diagnostics.png   : ISRF/S14 inputs, centroid shifts, L1495 ratio & ledger checks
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
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "legend.fontsize": 8.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.linewidth": 1.1,
    }
)


def plot_fig_s13(res: dict[str, np.ndarray], out_dir: Path) -> None:
    """Figure S13: Eastern jet electron cooling, adiabatic guide, and DSA timescales."""
    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=180)
    e = res["e_s13_tev"]

    ax.loglog(e, res["t_ic_yr"], color="#f29f05", lw=2.3, label=r"$t_{\mathrm{IC}}$ (KN)")
    ax.loglog(
        e,
        res["t_ic_thomson_yr"],
        color="#f29f05",
        lw=1.2,
        ls=":",
        alpha=0.75,
        label=r"$t_{\mathrm{IC}}$ (Thomson)",
    )
    ax.loglog(
        e,
        res["t_syn_yr"],
        color="#0d47a1",
        lw=2.3,
        label=r"$t_{\mathrm{syn}}$ ($19.5\,\mu\mathrm{G}$)",
    )
    ax.loglog(
        e, res["t_cool_yr"], color="#111111", lw=2.4, ls="--", label=r"$t_{\mathrm{cool}}$ (total)"
    )

    # Conical-expansion adiabatic timescale guides t_ad ~ (3/2) z_0 / v_0 with z_0 = 23 pc.
    z_ad_cm = 23.0 * m.lr.PC_TO_CM
    for v_c, col in ((0.01, "#00e600"), (0.10, "#2ea870"), (0.26, "#0b5e20")):
        t_ad_yr = 1.5 * z_ad_cm / (v_c * m.lr.C_CGS * m.lr.YR_TO_S)
        ax.axhline(t_ad_yr, color=col, lw=2.0, ls="-.")
        ax.text(
            2.5e-4, t_ad_yr * 1.18, rf"$v_0 = {v_c:g}c$", color=col, fontsize=9, fontweight="bold"
        )

    # DSA timescales at u_1 = 0.26c for eta = 0.01, 0.1, 1.
    for key, eta_lbl, col, x_txt in (
        ("t_acc_eta_001_yr", r"$\eta = 0.01$", "#e88b72", 2.0),
        ("t_acc_eta_01_yr", r"$\eta = 0.1$", "#b84545", 22.0),
        ("t_acc_eta_1_yr", r"$\eta = 1$", "#6b0000", 220.0),
    ):
        ax.loglog(e, res[key], color=col, lw=2.1, ls=":")
        y_txt = float(np.interp(x_txt, e, res[key]))
        ax.text(x_txt * 0.85, y_txt * 2.0, eta_lbl, color=col, fontsize=9, rotation=32)

    # Shaded E > 200 TeV lower-limit region and hatched attainable window (t_acc < t_cool).
    ax.axvspan(200.0, 6e3, color="#d9dfe6", alpha=0.55, zorder=0)
    mask_hat = (e >= 200.0) & (res["t_cool_yr"] >= res["t_acc_eta_1_yr"])
    ax.fill_between(
        e[mask_hat],
        res["t_acc_eta_1_yr"][mask_hat],
        res["t_cool_yr"][mask_hat],
        facecolor="none",
        edgecolor="#444444",
        hatch="|||",
        linewidth=0.0,
        alpha=0.55,
    )
    ax.text(260.0, 2.5e6, r"$E_{\mathrm{cut}} > 200\,\mathrm{TeV}$", fontsize=8.8, color="#334155")

    ax.set_xlim(1e-4, 6e3)
    ax.set_ylim(1.0, 1e11)
    ax.set_xlabel("Electron energy (TeV)")
    ax.set_ylabel("Timescale (yr)")
    ax.set_title(r"Fig. S13: Cooling & Acceleration Timescales (East, $B = 19.5\,\mu\mathrm{G}$)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out_dir / "figS13_timescales.png")
    plt.close(fig)


def plot_fig_s10(res: dict[str, np.ndarray], out_dir: Path) -> None:
    """Figure S10 (A-B) multi-wavelength SEDs + Fig. S11 injection-duration sensitivity."""
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), dpi=180, height_ratios=[1.25, 1.0])
    k = res["k_sed_tev"]

    # Top row: East (A) and West (B) full MWL SED.
    for col_idx, (side, title, col_main, b_lbl) in enumerate(
        (
            ("east", "A — East jet", "#1a237e", r"$B_{\mathrm{E}} = 19.5\,\mu\mathrm{G}$"),
            ("west", "B — West jet", "#8b0000", r"$B_{\mathrm{W}} = 21.1\,\mu\mathrm{G}$"),
        )
    ):
        ax = axes[0, col_idx]
        tot_1z = res[f"sed_1z_{side}_syn"] + res[f"sed_1z_{side}_ic"]
        tot_pde = res[f"sed_pde_{side}_syn"] + res[f"sed_pde_{side}_ic"]
        ax.loglog(k, tot_1z, color=col_main, lw=2.3, label=f"1-zone finite age ({b_lbl})")
        ax.loglog(k, tot_pde, color="#0f8a8a", lw=1.6, ls="--", label="1D PDE integrated")
        if side == "east":
            tot_200 = res["sed_cut200_east_syn"] + res["sed_cut200_east_ic"]
            ax.loglog(
                k,
                tot_200,
                color="#64748b",
                lw=1.2,
                ls=":",
                label=r"$E_{\mathrm{cut}} = 200\,\mathrm{TeV}$",
            )

        # Table S2 H.E.S.S. best-fit power-law band (1 - 30 TeV).
        s2 = m.TABLE_S2[side]
        e_hess = np.geomspace(1.0, 30.0, 40)
        sed_hess = s2["phi0"] * (e_hess ** (2.0 - s2["gamma"]))
        rel_err = np.hypot(s2["phi0_err"] / s2["phi0"], s2["gamma_err"] * np.abs(np.log(e_hess)))
        ax.fill_between(
            e_hess,
            sed_hess * np.maximum(1.0 - rel_err, 0.25),
            sed_hess * (1.0 + rel_err),
            color=col_main,
            alpha=0.22,
            label="H.E.S.S. Table S2 band",
        )
        ax.loglog(e_hess, sed_hess, color=col_main, lw=1.1, alpha=0.8)

        # Effelsberg 11 cm radio upper limit (2.7 GHz ~ 1.13e-17 TeV).
        ul_val = m.EFFELSBERG_11CM_UL_TEV_CM2_S[side]
        ax.errorbar(
            [1.13e-17],
            [ul_val],
            yerr=[[0.55 * ul_val], [0.0]],
            uplims=[True],
            fmt="*",
            ms=8,
            color="#0284c7" if side == "east" else "#e11d48",
            label="Effelsberg 11 cm UL",
        )
        # X-ray 2-6 keV reference box (Fig. S8: ~3.8-5.2e-12 TeV cm^-2 s^-1).
        ax.axvspan(2e-9, 6e-9, ymin=0.86, ymax=0.95, color="#334155", alpha=0.25)
        ax.text(1.5e-8, 5.5e-12, "XMM/Chandra\n(2–6 keV)", fontsize=7.8, color="#334155")

        ax.set_xlim(1e-18, 1e3)
        ax.set_ylim(1e-15, 1.2e-11)
        ax.set_xlabel("Photon energy (TeV)")
        if col_idx == 0:
            ax.set_ylabel(r"$E_\gamma^2\, d\Phi/dE_\gamma\ (\mathrm{TeV\,cm^{-2}\,s^{-1}})$")
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="lower center", frameon=True, framealpha=0.92, ncol=2)

    # Bottom-left: Fig. S11 injection duration sweep (1 - 100 kyr) on East IC SED.
    ax_age = axes[1, 0]
    cmap = plt.cm.viridis(np.linspace(0.1, 0.9, res["age_sweep_kyr"].size))
    for i, age_kyr in enumerate(res["age_sweep_kyr"]):
        lw = 2.4 if np.isclose(age_kyr, 10.0) else 1.5
        ax_age.loglog(
            k,
            res["sed_age_ic"][i],
            color=cmap[i],
            lw=lw,
            label=f"$T = {age_kyr:g}\\,\\mathrm{{kyr}}$",
        )
    s2e = m.TABLE_S2["east"]
    e_h = np.geomspace(1.0, 30.0, 40)
    ax_age.loglog(
        e_h, s2e["phi0"] * (e_h ** (2.0 - s2e["gamma"])), "k--", lw=1.2, label="H.E.S.S. East S2"
    )
    ax_age.set_xlim(1e-5, 1e3)
    ax_age.set_ylim(1e-15, 2e-12)
    ax_age.set_xlabel("Photon energy (TeV)")
    ax_age.set_ylabel(
        r"$E_\gamma^2\, d\Phi_{\mathrm{IC}}/dE_\gamma\ (\mathrm{TeV\,cm^{-2}\,s^{-1}})$"
    )
    ax_age.set_title("C — Fig. S11: Injection Duration Sensitivity (East IC)", fontweight="bold")
    ax_age.legend(loc="lower left", frameon=True, ncol=2)

    # Bottom-right: Electron spectrum comparison (1-zone exact vs 1D PDE integrated).
    ax_e = axes[1, 1]
    e_tev = res["e_centers_tev"]
    ax_e.loglog(
        e_tev,
        (e_tev**2) * res["n1z_east_erg_inv"] * m.lr.TEV_TO_ERG,
        color="#1a237e",
        lw=2.2,
        label="Exact 1-zone characteristic",
    )
    ax_e.loglog(
        e_tev,
        (e_tev**2) * res["npde_east_erg_inv"] * m.lr.TEV_TO_ERG,
        color="#0f8a8a",
        lw=1.7,
        ls="--",
        label="1D PDE spatial integral",
    )
    ax_e.axvline(
        3.13, color="#64748b", lw=1.2, ls=":", label=r"Synchrotron break ($3.13\,\mathrm{TeV}$)"
    )
    ax_e.set_xlim(1e-4, 2e3)
    ax_e.set_ylim(1e43, 1e47)
    ax_e.set_xlabel("Electron energy (TeV)")
    ax_e.set_ylabel(r"$E^2\,dN_e/dE\ (\mathrm{TeV})$")
    ax_e.set_title("D — Cooled Electron Spectrum Verification (East)", fontweight="bold")
    ax_e.legend(loc="lower left", frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "figS10_mwl_sed.png")
    plt.close(fig)


def plot_fig4(res: dict[str, np.ndarray], summary: dict[str, object], out_dir: Path) -> None:
    """Figure 4 (A-C): Energy-dependent 1D gamma-ray spatial flux profiles."""
    fig, axes = plt.subplots(3, 1, figsize=(8.2, 8.6), dpi=180, sharex=True)
    th = res["theta_eval_deg"]

    band_specs = [
        ("low", "A — 0.8–2.5 TeV", "#0f8a8a", (0.0, 22.0), 0),
        ("mid", "B — 2.5–10 TeV", "#d99b16", (0.0, 4.6), 1),
        ("high", "C — 10–100 TeV (> 10 TeV)", "#9b111e", (-0.15, 1.05), 2),
    ]

    for bname, label, col_band, ylim, idx in band_specs:
        ax = axes[idx]
        f_decel = res[f"prof_decelerating_{bname}"] * 1e14
        f_const = res[f"prof_constant_{bname}"] * 1e14
        f_diff = res[f"prof_pure_diffusion_{bname}"] * 1e14

        ax.plot(
            th,
            f_decel,
            color=col_band,
            lw=2.5,
            label=r"Decelerating ($v_0=0.083c$, $D_{100}=2.3\times 10^{28}$)",
        )
        ax.plot(
            th,
            f_const,
            color="#1e293b",
            lw=1.6,
            ls="--",
            label=r"Constant speed ($v_0=0.061c$, $D_{100}=4.7\times 10^{27}$)",
        )
        ax.plot(
            th,
            f_diff,
            color="#64748b",
            lw=1.4,
            ls=":",
            label=r"Pure diffusion ($v_0=0$, $D_{100}=2.3\times 10^{28}$)",
        )

        # Knot locations (w2, w1, e1, e2).
        for kname, kpos in m.KNOTS_DEG.items():
            ax.axvline(kpos, color="#94a3b8", lw=1.2, ls=":", zorder=0)
            if idx == 2:
                ax.text(
                    kpos - 0.015,
                    ylim[0] + 0.08 * (ylim[1] - ylim[0]),
                    kname,
                    rotation=90,
                    color="#64748b",
                    fontsize=8.5,
                    fontweight="bold",
                    ha="right",
                )

        # Table S4 measured centroids (horizontal error markers placed cleanly clear of text).
        y_mark = ylim[0] + 0.78 * (ylim[1] - ylim[0])
        e_cen, e_err = m.TABLE_S4_DEG["east"][idx]
        w_cen, w_err = m.TABLE_S4_DEG["west"][idx]
        ax.errorbar(
            [e_cen, -w_cen],
            [y_mark, y_mark],
            xerr=[e_err, w_err],
            fmt="o",
            ms=4.5,
            capsize=3,
            color="#111111",
            label="Table S4 sky centroid" if idx == 0 else None,
        )

        ax.set_ylim(*ylim)
        ax.set_ylabel(r"Flux ($10^{-14}\,\mathrm{cm^{-2}\,s^{-1}}$)")
        ax.text(0.02, 0.87, label, transform=ax.transAxes, fontweight="bold", fontsize=10.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.942),
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=8.3,
    )

    axes[2].set_xlim(-0.8, 0.8)
    axes[2].set_xlabel("Signed angular distance from central binary (deg)")

    # Secondary top axis in pc (west negative, east positive).
    ax_top = axes[0].twiny()
    ax_top.set_xlim(-0.8 * m.DEG_TO_PC, 0.8 * m.DEG_TO_PC)
    ax_top.set_xlabel("Distance from central binary (pc)  [west < 0 | east > 0]")

    fig.suptitle(
        r"Fig. 4: Energy-Dependent 1D $\gamma$-Ray Profiles ($0.14^\circ$ box, PSF-convolved)",
        y=0.988,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.885))
    fig.savefig(out_dir / "fig4_gamma_profiles.png")
    plt.close(fig)


def plot_diagnostics(res: dict[str, np.ndarray], summary: dict[str, object], out_dir: Path) -> None:
    """4-panel diagnostic supplement: ISRF, S14 profiles, centroid shifts, L1495 ratio."""
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6), dpi=180)

    # Panel (a): Ambient 4-component Galactic ISRF approximation (Fig. S9A).
    ax = axes[0, 0]
    eps = res["seed_energy_erg"]
    ax.loglog(eps, res["isrf_central_erg_cm3"], color="#0f8a8a", lw=2.2, label="Central SS 433")
    ax.loglog(
        eps, res["isrf_east_erg_cm3"], color="#d99b16", lw=1.6, ls="-.", label="East (0.94× Gal)"
    )
    ax.loglog(
        eps, res["isrf_west_erg_cm3"], color="#9b111e", lw=1.6, ls="--", label="West (1.06× Gal)"
    )
    ax.set_xlim(1e-16, 2e-11)
    ax.set_ylim(1e-15, 5e-12)
    ax.set_xlabel("Seed photon energy (erg)")
    ax.set_ylabel(r"$\epsilon^2 n(\epsilon)\ (\mathrm{erg\,cm^{-3}})$")
    ax.set_title("(a) 4-Component Galactic ISRF Approximation (cf. Fig. S9A)")
    ax.legend(loc="lower right", frameon=True)

    # Panel (b): Analytic smooth Fig. S14 deceleration profiles.
    ax = axes[0, 1]
    ax.plot(
        res["s14_theta_e"], res["s14_lam_e"], color="#0f8a8a", lw=2.3, label="East analytic S14"
    )
    ax.plot(
        res["s14_theta_w"],
        res["s14_lam_w"],
        color="#d95f02",
        lw=2.3,
        ls="--",
        label="West analytic S14",
    )
    ax.axhline(1.0, color="#64748b", lw=1.1, ls=":", label="Constant speed (benchmark)")
    ax.set_xlim(0.22, 0.78)
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("Distance from binary (deg)")
    ax.set_ylabel(r"Normalized velocity profile $\Lambda(z)$")
    ax.set_title("(b) Analytic Deceleration Shapes (cf. Fig. S14)")
    ax.legend(loc="upper right", frameon=True)

    # Panel (c): Energy-dependent band centroids vs Table S4 (cf. Fig. S6).
    ax = axes[1, 0]
    e_band_mid = np.array([np.sqrt(0.8 * 2.5), np.sqrt(2.5 * 10.0), np.sqrt(10.0 * 100.0)])
    mom = summary["moments_deg"]
    for side, col, marker in (("east", "#0f8a8a", "s"), ("west", "#9b111e", "o")):
        s4_pc = [d * m.DEG_TO_PC for d, _ in m.TABLE_S4_DEG[side]]
        s4_err = [e * m.DEG_TO_PC for _, e in m.TABLE_S4_DEG[side]]
        ax.errorbar(
            e_band_mid * (0.96 if side == "east" else 1.04),
            s4_pc,
            yerr=s4_err,
            fmt=marker,
            ms=6,
            capsize=3,
            color=col,
            alpha=0.55,
            label=f"Table S4 {side}",
        )
        decel_pc = [
            abs(mom["decelerating"][side][b]["centroid"]) * m.DEG_TO_PC for b, _, _ in m.BANDS_TEV
        ]
        diff_pc = [
            abs(mom["pure_diffusion"][side][b]["centroid"]) * m.DEG_TO_PC for b, _, _ in m.BANDS_TEV
        ]
        ax.plot(
            e_band_mid,
            decel_pc,
            color=col,
            lw=2.1,
            marker=marker,
            ms=4.5,
            label=f"Decel PDE {side}",
        )
        ax.plot(e_band_mid, diff_pc, color=col, lw=1.2, ls=":", alpha=0.8)

    ax.axhline(m.BASE_OFFSET_PC["east"], color="#0f8a8a", lw=1.0, ls="--", alpha=0.5)
    ax.axhline(m.BASE_OFFSET_PC["west"], color="#9b111e", lw=1.0, ls="--", alpha=0.5)
    ax.set_xscale("log")
    ax.set_xlim(0.7, 60.0)
    ax.set_ylim(20.0, 62.0)
    ax.set_xlabel("Band geometric-mean photon energy (TeV)")
    ax.set_ylabel("Distance from central binary (pc)")
    ax.set_title("(c) Energy-Dependent Centroid Shift (cf. Fig. S6 / Table S4)")
    ax.legend(loc="upper right", frameon=True, ncol=2, fontsize=7.5)

    # Panel (d): Transport scale-separation diagnostic 2 D(E) / (t_cool v_0^2) (L1495 check).
    ax = axes[1, 1]
    e_d = res["e_diag_tev"]
    ax.loglog(
        e_d,
        res["scale_sep_decel_tot"],
        color="#9b111e",
        lw=2.3,
        label=r"Decel ($v_0=0.083c, D_{100}=2.3\times 10^{28}$, syn+IC)",
    )
    ax.loglog(
        e_d,
        res["scale_sep_decel_syn"],
        color="#d99b16",
        lw=1.7,
        ls="--",
        label=r"Decel (synchrotron only, $20\,\mu\mathrm{G}$)",
    )
    ax.loglog(
        e_d,
        res["scale_sep_const_tot"],
        color="#0f8a8a",
        lw=2.0,
        ls="-.",
        label=r"Const ($v_0=0.061c, D_{100}=4.7\times 10^{27}$, syn+IC)",
    )
    ax.axhline(1.0, color="#111111", lw=1.1, ls=":")
    ax.axvline(100.0, color="#64748b", lw=1.0, ls=":")
    r100 = summary["scale_separation_at_100tev_20uG"]["decel_syn_only"]
    ax.annotate(
        rf"At $100\,\mathrm{{TeV}}$: {r100:.2f} (not $\ll 1$)",
        xy=(100.0, r100),
        xytext=(12.0, 1.8),
        arrowprops={"arrowstyle": "->", "color": "#111111", "lw": 1.0},
        fontsize=8.5,
    )
    ax.set_xlim(1.0, 400.0)
    ax.set_ylim(2e-3, 1e1)
    ax.set_xlabel("Electron energy (TeV)")
    ax.set_ylabel(r"$2 D(E) / [t_{\mathrm{cool}}(E)\, v_0^2]$")
    ax.set_title("(d) Advection–Diffusion Scale Separation (L1495 Check)")
    ax.legend(loc="lower right", frameon=True, fontsize=7.6)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_diagnostics.png")
    plt.close(fig)


def generate_all_figures(out_dir: Path) -> None:
    """Load saved outputs and render all target and diagnostic figures."""
    with np.load(out_dir / "results.npz") as data:
        res = {k: data[k] for k in data.files}
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    plot_fig_s13(res, out_dir)
    plot_fig_s10(res, out_dir)
    plot_fig4(res, summary, out_dir)
    plot_diagnostics(res, summary, out_dir)
