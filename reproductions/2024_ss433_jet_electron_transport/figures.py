"""Plotting suite for the H.E.S.S. Collaboration (2024) SS 433 reproduction.

Generates:
- outputs/figS13_timescales.png : Cooling & DSA acceleration timescales (Fig. S13)
- outputs/figS10_mwl_sed.png    : Multi-wavelength SEDs + East S11 duration sweep (Fig. S10 + S11)
- outputs/fig4_gamma_profiles.png : Energy-dependent 1D gamma-ray flux profiles (Fig. 4 A-C)
- outputs/fig_diagnostics.png   : ISRF/S14 inputs vs PDF curves, centroid shifts & L1495 check
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import main as m  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

REF_DIR = Path(__file__).resolve().parent / "reference"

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


def _load_csv_grouped(
    path: Path, key_col: str, x_col: str, y_col: str
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load grouped `(x, y)` reference curves from `reference/*.csv` if present."""
    if not path.exists():
        return {}
    buckets: dict[str, list[tuple[float, float]]] = {}
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            buckets.setdefault(row[key_col], []).append((float(row[x_col]), float(row[y_col])))
    return {
        k: (np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
        for k, pts in buckets.items()
    }


def plot_fig_s13(res: dict[str, np.ndarray], out_dir: Path) -> None:
    """Figure S13: Eastern jet electron cooling, conical adiabatic guide, and DSA timescales."""
    fig, ax = plt.subplots(figsize=(6.6, 5.5), dpi=180)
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

    # Conical-expansion adiabatic guide t_ad = (3/2) z_0 / v_0 with z_0 = 25 pc,
    # matching Fig. S13 reference lines (~12.2, 1.22, 0.47 kyr); distinct from the
    # zero-adiabatic incompressible decelerating transport baseline.
    z_ad_cm = 25.0 * m.lr.PC_TO_CM
    for idx_v, (v_c, col) in enumerate(((0.01, "#00d400"), (0.10, "#2ea870"), (0.26, "#0b5e20"))):
        t_ad_yr = 1.5 * z_ad_cm / (v_c * m.lr.C_CGS * m.lr.YR_TO_S)
        lbl = (
            r"$t_{\mathrm{ad}} = \frac{3}{2}z_0/v_0$ ($z_0=25\,\mathrm{pc}$)"
            if idx_v == 1
            else None
        )
        ax.axhline(t_ad_yr, color=col, lw=2.0, ls="-.", label=lbl)
        ax.text(
            2.5e-4, t_ad_yr * 1.18, rf"$v_0 = {v_c:g}c$", color=col, fontsize=9, fontweight="bold"
        )

    for key, eta_lbl, col, x_txt in (
        ("t_acc_eta_001_yr", r"$\eta = 0.01$", "#e88b72", 2.0),
        ("t_acc_eta_01_yr", r"$\eta = 0.1$", "#b84545", 22.0),
        ("t_acc_eta_1_yr", r"$\eta = 1$", "#6b0000", 220.0),
    ):
        ax.loglog(e, res[key], color=col, lw=2.1, ls=":")
        y_txt = float(np.interp(x_txt, e, res[key]))
        ax.text(x_txt * 0.85, y_txt * 2.0, eta_lbl, color=col, fontsize=9, rotation=32)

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
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)
    fig.tight_layout()
    fig.savefig(out_dir / "figS13_timescales.png")
    plt.close(fig)


def plot_fig_s10(res: dict[str, np.ndarray], out_dir: Path) -> None:
    """Figure S10 (A-B) multi-wavelength SEDs + East Fig. S11 duration sensitivity."""
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), dpi=180, height_ratios=[1.25, 1.0])
    k = res["k_sed_tev"]

    # Physical data-coordinate X-ray bands from Fig. S8 (East XMM e2-sub, West Chandra FoV-corr).
    xray_boxes = {
        "east": (2.0e-9, 6.0e-9, 3.8e-12, 5.2e-12, "XMM (2–6 keV,\ne2-subtracted)"),
        "west": (2.0e-9, 6.0e-9, 3.9e-12, 4.9e-12, "Chandra (2–6 keV,\nFoV-corrected)"),
    }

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

        ul_val = m.EFFELSBERG_11CM_UL_TEV_CM2_S[side]
        ax.errorbar(
            [m.lr.H_PLANCK_ERG_S * (m.lr.C_CGS / 11.0) / m.lr.TEV_TO_ERG],
            [ul_val],
            yerr=[[0.55 * ul_val], [0.0]],
            uplims=[True],
            fmt="*",
            ms=8,
            color="#0284c7" if side == "east" else "#e11d48",
            label="Effelsberg 11 cm UL",
        )

        x0, x1, y0, y1, x_lbl = xray_boxes[side]
        ax.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                facecolor="#334155",
                edgecolor="#1e293b",
                alpha=0.35,
                lw=0.9,
                zorder=4,
            )
        )
        ax.text(1.8e-8, 3.5e-12, x_lbl, fontsize=7.6, color="#334155")

        ax.set_xlim(1e-18, 1e3)
        ax.set_ylim(1e-15, 1.2e-11)
        ax.set_xlabel("Photon energy (TeV)")
        if col_idx == 0:
            ax.set_ylabel(r"$E_\gamma^2\, d\Phi/dE_\gamma\ (\mathrm{TeV\,cm^{-2}\,s^{-1}})$")
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="lower center", frameon=True, framealpha=0.92, ncol=2)

    # Bottom-left: Fig. S11A East duration sensitivity (West panel and GeV ULs omitted).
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
    ax_age.set_title("C — Fig. S11A Demo: East IC Duration Sweep (no GeV ULs)", fontweight="bold")
    ax_age.legend(loc="lower left", frameon=True, ncol=2)

    # Bottom-right: Cooled electron spectrum (1-zone exact vs 1D PDE spatial integral).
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
        label="1D PDE spatial integral (TVD)",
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
    """Figure 4 (A-C): Energy-dependent 1D gamma-ray spatial flux profiles + separate S4 strip."""
    paper_ref = _load_csv_grouped(
        REF_DIR / "fig4_paper_model.csv", "band", "theta_deg", "flux_1e14_cm2_s"
    )
    fig, axes = plt.subplots(
        4, 1, figsize=(8.4, 9.4), dpi=180, sharex=True, height_ratios=[0.42, 1.0, 1.0, 1.0]
    )
    th = res["theta_eval_deg"]

    # Dedicated top position strip for Table S4 2D sky centroids (never mixed with flux y-axis).
    ax_s4 = axes[0]
    for idx_b, (lbl_b, col_b) in enumerate(
        (("L (0.8–2.5)", "#0f8a8a"), ("M (2.5–10)", "#d99b16"), ("H (>10 TeV)", "#9b111e"))
    ):
        e_cen, e_err = m.TABLE_S4_DEG["east"][idx_b]
        w_cen, w_err = m.TABLE_S4_DEG["west"][idx_b]
        ax_s4.errorbar(
            [e_cen, -w_cen],
            [idx_b, idx_b],
            xerr=[e_err, w_err],
            fmt="o",
            ms=4.8,
            capsize=2.8,
            color=col_b,
            lw=1.3,
        )
    for kpos in m.KNOTS_DEG.values():
        ax_s4.axvline(kpos, color="#94a3b8", lw=1.0, ls=":", zorder=0)
    ax_s4.set_yticks([0, 1, 2])
    ax_s4.set_yticklabels(["L", "M", "H"], fontsize=8.5, fontweight="bold")
    ax_s4.set_ylim(-0.6, 2.6)
    ax_s4.set_ylabel("Table S4\ncentroid", fontsize=8.5)

    ax_top = ax_s4.twiny()
    ax_top.set_xlim(-0.8 * m.DEG_TO_PC, 0.8 * m.DEG_TO_PC)
    ax_top.set_xlabel("Distance from central binary (pc)  [west < 0 | east > 0]")

    band_specs = [
        ("low", "A — 0.8–2.5 TeV", "#0f8a8a", (0.0, 16.0), 0),
        ("mid", "B — 2.5–10 TeV", "#d99b16", (0.0, 4.2), 1),
        ("high", "C — 10–100 TeV (> 10 TeV)", "#9b111e", (-0.12, 0.72), 2),
    ]

    for bname, label, col_band, ylim, idx in band_specs:
        ax = axes[idx + 1]
        if bname in paper_ref:
            rx, ry = paper_ref[bname]
            ax.plot(
                rx,
                ry,
                color="#94a3b8",
                lw=2.8,
                alpha=0.65,
                label="Paper Fig. 4 model (arXiv:2401.16019)",
            )
        ax.plot(
            th,
            res[f"prof_decelerating_{bname}"] * 1e14,
            color=col_band,
            lw=2.3,
            label=r"Decelerating PDE ($v_0=0.083c$, $D_{100}=2.3\times 10^{28}$)",
        )
        ax.plot(
            th,
            res[f"prof_constant_{bname}"] * 1e14,
            color="#1e293b",
            lw=1.5,
            ls="--",
            label=r"Constant speed ($v_0=0.061c$, $D_{100}=4.7\times 10^{27}$)",
        )
        ax.plot(
            th,
            res[f"prof_pure_diffusion_{bname}"] * 1e14,
            color="#64748b",
            lw=1.3,
            ls=":",
            label=r"Pure diffusion ($v_0=0$, $D_{100}=2.3\times 10^{28}$)",
        )

        for kname, kpos in m.KNOTS_DEG.items():
            ax.axvline(kpos, color="#94a3b8", lw=1.1, ls=":", zorder=0)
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

        ax.set_ylim(*ylim)
        ax.set_ylabel(r"Flux ($10^{-14}\,\mathrm{cm^{-2}\,s^{-1}}$)")
        ax.text(0.02, 0.85, label, transform=ax.transAxes, fontweight="bold", fontsize=10.2)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.946),
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=8.2,
    )

    axes[3].set_xlim(-0.8, 0.8)
    axes[3].set_xlabel("Signed angular distance from central binary (deg)")
    fig.suptitle(
        r"Fig. 4: Energy-Dependent 1D $\gamma$-Ray Profiles ($0.14^\circ$ box, PSF-convolved)",
        y=0.988,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.888))
    fig.savefig(out_dir / "fig4_gamma_profiles.png")
    plt.close(fig)


def plot_diagnostics(res: dict[str, np.ndarray], summary: dict[str, object], out_dir: Path) -> None:
    """4-panel diagnostic supplement: ISRF vs S9, S14 vs analytic, centroid shifts, L1495 check."""
    s9_ref = _load_csv_grouped(
        REF_DIR / "figS9_isrf_curves.csv", "site", "energy_erg", "u_dln_e_erg_cm3"
    )
    s14_ref = _load_csv_grouped(
        REF_DIR / "figS14_velocity_curves.csv", "side", "theta_deg", "lambda_norm"
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6), dpi=180)

    # Panel (a): 4-component Galactic ISRF approximation vs Fig. S9A central curve.
    ax = axes[0, 0]
    eps = res["seed_energy_erg"]
    if "central" in s9_ref:
        ax.loglog(
            *s9_ref["central"],
            color="#94a3b8",
            lw=2.6,
            alpha=0.75,
            label="Paper Fig. S9A (central)",
        )
    ax.loglog(
        eps, res["isrf_central_erg_cm3"], color="#0f8a8a", lw=2.0, label="4-comp analytic (central)"
    )
    ax.loglog(
        eps, res["isrf_east_erg_cm3"], color="#d99b16", lw=1.4, ls="-.", label="East (0.94× Gal)"
    )
    ax.loglog(
        eps, res["isrf_west_erg_cm3"], color="#9b111e", lw=1.4, ls="--", label="West (1.06× Gal)"
    )
    ax.set_xlim(1e-16, 2e-11)
    ax.set_ylim(1e-15, 5e-12)
    ax.set_xlabel("Seed photon energy (erg)")
    ax.set_ylabel(r"$\epsilon^2 n(\epsilon)\ (\mathrm{erg\,cm^{-3}})$")
    ax.set_title("(a) Analytic Galactic ISRF vs. Paper Fig. S9A")
    ax.legend(loc="lower right", frameon=True, fontsize=7.8)

    # Panel (b): Analytic smooth Fig. S14 deceleration profiles vs paper curves.
    ax = axes[0, 1]
    if "east" in s14_ref:
        ax.plot(*s14_ref["east"], color="#0f8a8a", lw=2.8, alpha=0.35, label="Paper Fig. S14 East")
    if "west" in s14_ref:
        ax.plot(*s14_ref["west"], color="#d95f02", lw=2.8, alpha=0.35, label="Paper Fig. S14 West")
    ax.plot(
        res["s14_theta_e"], res["s14_lam_e"], color="#0f8a8a", lw=2.0, label="Analytic S14 East"
    )
    ax.plot(
        res["s14_theta_w"],
        res["s14_lam_w"],
        color="#d95f02",
        lw=2.0,
        ls="--",
        label="Analytic S14 West",
    )
    ax.axhline(1.0, color="#64748b", lw=1.0, ls=":")
    ax.set_xlim(0.22, 0.78)
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("Distance from binary (deg)")
    ax.set_ylabel(r"Normalized velocity profile $\Lambda(z)$")
    ax.set_title("(b) Analytic Deceleration Shapes vs. Paper Fig. S14")
    ax.legend(loc="upper right", frameon=True, fontsize=7.8)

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
        rf"At $100\,\mathrm{{TeV}}$: {r100:.3f} (not $\ll 1$)",
        xy=(100.0, r100),
        xytext=(10.0, 1.8),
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
