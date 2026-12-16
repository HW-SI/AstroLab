"""Publication-grade figures for Ohira (2025) microquasar CR diffusion halo reproduction.

Reads numerical results from `outputs/results.npz` and overlays digitized vector EPS
references from `reference/*.csv`. Generates four figures into `outputs/`:
    1. `fig1_diffusion_modification_and_regimes.png`
    2. `fig2_microquasar_unified_seds.png`
    3. `fig3_pp_sensitivity_and_geometry.png`
    4. `fig4_halo_morphology_and_tension.png`

Usage:
    python reproductions/2025_microquasar_cr_diffusion_halo/figures.py [--out DIR]
"""

from __future__ import annotations

import argparse
import csv
import math
import pathlib

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REF_DIR = HERE / "reference"
DEFAULT_OUT_DIR = HERE / "outputs"

FIG1_CURVES = [
    ("solid_black", "k", "-", r"$t = 10^5\,\mathrm{yr},\ R_2 = 40\,\mathrm{pc}$"),
    ("solid_red", "#c0392b", "-", r"$t = 10^5\,\mathrm{yr},\ R_2 = 50\,\mathrm{pc}$"),
    ("solid_blue", "#1f618d", "-", r"$t = 10^5\,\mathrm{yr},\ R_2 = 60\,\mathrm{pc}$"),
    ("dashed_black", "k", "--", r"$t = 10^7\,\mathrm{yr},\ R_2 = 40\,\mathrm{pc}$"),
    ("dashed_red", "#c0392b", "--", r"$t = 10^7\,\mathrm{yr},\ R_2 = 50\,\mathrm{pc}$"),
    ("dashed_blue", "#1f618d", "--", r"$t = 10^7\,\mathrm{yr},\ R_2 = 60\,\mathrm{pc}$"),
]

SOURCES_ORDER = [
    ("V4641 Sgr", 0, r"$t = 10^5\,\mathrm{yr}$", r"$E_{\gamma,b} \approx 80\,\mathrm{TeV}$"),
    ("SS 433", 1, r"$t = 10^6\,\mathrm{yr}$", r"$E_{\gamma,b} \approx 8\,\mathrm{TeV}$"),
    ("GRS 1915+105", 2, r"$t = 10^7\,\mathrm{yr}$", r"$E_{\gamma,b} \approx 0.8\,\mathrm{TeV}$"),
    ("MAXI J1820+070", 2, r"$t = 10^7\,\mathrm{yr}$", r"$E_{\gamma,b} \approx 0.8\,\mathrm{TeV}$"),
    ("Cygnus X-1", 2, r"$t = 10^7\,\mathrm{yr}$", r"$E_{\gamma,b} \approx 0.8\,\mathrm{TeV}$"),
]


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 10.5,
            "axes.titlesize": 11,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": ":",
            "savefig.dpi": 200,
            "figure.facecolor": "white",
        }
    )


def _log_interp(x_new: np.ndarray, x_grid: np.ndarray, y_grid: np.ndarray) -> np.ndarray:
    return np.exp(np.interp(np.log(x_new), np.log(x_grid), np.log(y_grid)))


def _load_fig1_eps() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    grouped: dict[str, list[tuple[float, float]]] = {}
    with (REF_DIR / "fig1_modification_eps.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            grouped.setdefault(row["curve"], []).append(
                (float(row["E_cr_TeV"]), float(row["M_value"]))
            )
    return {
        k: (np.array([p[0] for p in v]), np.array([p[1] for p in v])) for k, v in grouped.items()
    }


def _load_model_eps() -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    grouped: dict[str, list[tuple[float, float, bool]]] = {}
    with (REF_DIR / "fig2_6_model_sed_eps.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            grouped.setdefault(row["source"], []).append(
                (
                    float(row["E_gamma_TeV"]),
                    float(row["E2dNdE_erg_cm2_s"]),
                    row["clipped_endpoint"].strip().lower() == "true",
                )
            )
    return {
        k: (
            np.array([p[0] for p in v]),
            np.array([p[1] for p in v]),
            np.array([p[2] for p in v], dtype=bool),
        )
        for k, v in grouped.items()
    }


def _load_obs_eps() -> dict[str, list[dict[str, object]]]:
    grouped: dict[str, list[dict[str, object]]] = {}
    with (REF_DIR / "fig2_6_observed_sed_eps.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            grouped.setdefault(row["source"], []).append(
                {
                    "experiment": row["experiment"],
                    "point_type": row["point_type"],
                    "e_tev": float(row["E_gamma_TeV"]),
                    "flux": float(row["E2dNdE_erg_cm2_s"]),
                    "flux_lo": (
                        float(row["E2dNdE_lo_erg_cm2_s"]) if row["E2dNdE_lo_erg_cm2_s"] else None
                    ),
                    "flux_hi": (
                        float(row["E2dNdE_hi_erg_cm2_s"]) if row["E2dNdE_hi_erg_cm2_s"] else None
                    ),
                }
            )
    return grouped


def make_fig1(data: np.lib.npyio.NpzFile, out_dir: pathlib.Path) -> None:
    eps1 = _load_fig1_eps()
    e_cr = data["e_cr_tev"]
    m_exact = data["fig1_m_exact"]
    m_rg01 = data["fig1_m_rg01"]

    fig = plt.figure(figsize=(11.5, 5.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[3.0, 1.2], width_ratios=[1.25, 1.0])
    ax_main = fig.add_subplot(gs[0, 0])
    ax_res = fig.add_subplot(gs[1, 0], sharex=ax_main)
    ax_slope = fig.add_subplot(gs[:, 1])

    for idx, (cname, col, ls, lbl) in enumerate(FIG1_CURVES):
        ax_main.loglog(e_cr, m_exact[idx], color=col, ls=ls, lw=1.8, label=lbl)
        e_ref, m_ref = eps1[cname]
        # Subsample open markers so digitized EPS vertices stay crisp
        step = max(1, e_ref.size // 14)
        ax_main.loglog(
            e_ref[::step],
            m_ref[::step],
            marker="o",
            ms=3.6,
            mfc="none",
            mec=col,
            mew=0.9,
            ls="none",
            alpha=0.85,
        )
        m_ex_i = _log_interp(e_ref, e_cr, m_exact[idx])
        m_rg_i = _log_interp(e_ref, e_cr, m_rg01[idx])
        ax_res.semilogx(e_ref, np.log10(m_ex_i / m_ref), color=col, ls=ls, lw=1.2, alpha=0.9)
        if cname == "solid_blue":
            ax_res.semilogx(
                e_ref,
                np.log10(m_rg_i / m_ref),
                color="#27ae60",
                ls=":",
                lw=1.7,
                label=(
                    r"$r_g = 0.1\,\mathrm{pc}$ ($0.925\,D_B$, "
                    r"$t=10^5\,\mathrm{yr}, R_2=60\,\mathrm{pc}$)"
                ),
            )

    ax_main.axhline(0.5, color="0.45", ls=":", lw=1.0)
    ax_main.text(28.0, 0.72, r"$M \to 1/2 + R_d/(3\sqrt{\pi}R_1)$", fontsize=8.4, color="0.25")
    ax_main.set_xlim(1.0, 1.0e4)
    ax_main.set_ylim(1.0e-2, 1.05)
    ax_main.set_ylabel(r"Spectral modification factor $M(t, p)$")
    ax_main.set_title(r"Ohira (2025) Fig. 1: Continuous Thin-Shell $M(t,p)$ vs. Digitized EPS")
    ax_main.plot([], [], "ko", mfc="none", ms=4.0, label="Ohira (2025) EPS (open circles)")
    ax_main.legend(
        loc="lower left",
        ncol=1,
        frameon=True,
        framealpha=0.92,
        fontsize=6.9,
        handlelength=1.9,
        labelspacing=0.25,
    )
    plt.setp(ax_main.get_xticklabels(), visible=False)

    ax_res.axhline(0.0, color="0.3", lw=0.8)
    ax_res.set_ylim(-0.055, 0.03)
    ax_res.set_xlabel(r"Cosmic-ray proton energy $E_{\mathrm{CR}}$ [TeV]")
    ax_res.set_ylabel(r"$\log_{10}(M_{\mathrm{ours}}/M_{\mathrm{EPS}})$")
    ax_res.legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.92)

    # Right panel: Asymptotic local spectral slope d log M / d log D across regimes
    rd_rat = data["rd_asymp_ratio"]
    m_thin = data["m_cont_thin"]
    m_std = data["m_cont_std"]
    m_imp = data["m_imp_std"]

    def _dlogm_dlogd(m_arr: np.ndarray) -> np.ndarray:
        # D proportional to R_d^2 => d log M / d log D = 0.5 * d log M / d log R_d
        return 0.5 * np.gradient(np.log(np.maximum(m_arr, 1e-300)), np.log(rd_rat))

    ax_slope.semilogx(
        rd_rat,
        _dlogm_dlogd(m_thin),
        color="#1f618d",
        lw=2.0,
        label=r"Continuous thin shell ($\Delta R/R_1 = 0.01$)",
    )
    ax_slope.semilogx(
        rd_rat,
        _dlogm_dlogd(m_std),
        color="#c0392b",
        lw=2.0,
        label=r"Continuous unified shell ($R_2 = 2 R_1$)",
    )
    ax_slope.semilogx(
        rd_rat,
        _dlogm_dlogd(m_imp),
        color="#7d3c98",
        ls="--",
        lw=1.8,
        label=r"Impulsive shell ($R_2 = 2 R_1$)",
    )
    for val, x_txt, ha_txt, txt in [
        (0.0, 0.0014, "left", r"$\Delta s = 0$ (confined)"),
        (-0.5, 0.0014, "left", r"$\Delta s = \delta/2$ (1D finite-shell)"),
        (-1.0, 0.0014, "left", r"$\Delta s = \delta$ (3D steady state)"),
        (-1.5, 260.0, "right", r"$\Delta s = 3\delta/2$ (3D impulsive)"),
    ]:
        ax_slope.axhline(val, color="0.45", ls=":", lw=1.0)
        ax_slope.text(x_txt, val + 0.04, txt, ha=ha_txt, fontsize=8.2, color="0.25")
    ax_slope.set_xlim(1.0e-3, 3.0e2)
    ax_slope.set_ylim(-1.7, 0.25)
    ax_slope.set_xlabel(r"Dimensionless diffusion length $R_d(t, p) / R_1$")
    ax_slope.set_ylabel(r"Local diffusion slope $d\ln M / d\ln D = -\Delta s / \delta$")
    ax_slope.set_title("Asymptotic Diffusion Regimes (AstroLab Diagnostic)")
    ax_slope.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.2)

    fig.savefig(out_dir / "fig1_diffusion_modification_and_regimes.png")
    plt.close(fig)


def make_fig2(data: np.lib.npyio.NpzFile, out_dir: pathlib.Path) -> None:
    eps_models = _load_model_eps()
    obs_all = _load_obs_eps()
    e_g = data["e_gamma_tev"]
    sed_exact = data["sed_unified_exact"]
    sed_rg01 = data["sed_unified_rg01"]

    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.6), constrained_layout=True)
    axes_flat = axes.ravel()

    for panel_idx, (src, i_age, age_lbl, eb_lbl) in enumerate(SOURCES_ORDER):
        ax = axes_flat[panel_idx]
        e_ref, s_ref, clipped = eps_models[src]
        keep = ~clipped
        s_mod_ref = _log_interp(e_ref[keep], e_g, sed_exact[i_age])
        norm_ex = 10.0 ** float(np.mean(np.log10(s_ref[keep] / s_mod_ref)))
        rms_ex = float(np.sqrt(np.mean(np.log10((s_mod_ref * norm_ex) / s_ref[keep]) ** 2)))

        s_mod_rg = _log_interp(e_ref[keep], e_g, sed_rg01[i_age])
        norm_rg = 10.0 ** float(np.mean(np.log10(s_ref[keep] / s_mod_rg)))

        # Model curves
        ax.loglog(
            e_g, sed_exact[i_age] * norm_ex, color="k", lw=2.0, label="This work (exact Bohm)"
        )
        ax.loglog(
            e_g,
            sed_rg01[i_age] * norm_rg,
            color="#27ae60",
            ls=":",
            lw=1.3,
            label=r"This work ($r_g=0.1\,\mathrm{pc}$)",
        )
        ax.loglog(
            e_ref[keep],
            s_ref[keep],
            color="#e67e22",
            ls="--",
            lw=1.4,
            alpha=0.9,
            label="Ohira (2025) EPS",
        )

        # Observations
        lhaaso_det_lbl = False
        hawc_det_lbl = False
        for pt in obs_all[src]:
            e_pt = float(pt["e_tev"])
            f_pt = float(pt["flux"])
            is_lhaaso = pt["experiment"] == "LHAASO"
            col = "#c0392b" if is_lhaaso else "#1f618d"
            mk = "o" if is_lhaaso else "s"
            if pt["point_type"] == "detection":
                ylo = f_pt - float(pt["flux_lo"]) if pt["flux_lo"] is not None else 0.0
                yhi = float(pt["flux_hi"]) - f_pt if pt["flux_hi"] is not None else 0.0
                lbl = None
                if is_lhaaso and not lhaaso_det_lbl:
                    lbl = "LHAASO"
                    lhaaso_det_lbl = True
                elif not is_lhaaso and not hawc_det_lbl:
                    lbl = "HAWC"
                    hawc_det_lbl = True
                ax.errorbar(
                    e_pt,
                    f_pt,
                    yerr=[[max(ylo, 0.0)], [max(yhi, 0.0)]],
                    fmt=mk,
                    ms=4.5,
                    color=col,
                    ecolor=col,
                    elinewidth=1.0,
                    capsize=2.0,
                    label=lbl,
                    zorder=5,
                )
            else:
                # Downward upper-limit arrow
                ax.annotate(
                    "",
                    xy=(e_pt, f_pt * 0.45),
                    xytext=(e_pt, f_pt),
                    arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.1, "mutation_scale": 8},
                    zorder=4,
                )
                ax.plot(e_pt, f_pt, marker="_", ms=6.0, color=col, mew=1.3, zorder=5)

        ax.set_xlim(1.0, 1.0e3)
        ax.set_ylim(3.0e-15, 3.0e-11)
        ax.set_title(f"{src} ({age_lbl})", fontweight="bold")
        ax.text(
            0.04,
            0.06,
            f"{eb_lbl}\n" + rf"$\mathrm{{RMS}} = {rms_ex:.3f}\,\mathrm{{dex}}$",
            transform=ax.transAxes,
            fontsize=8.3,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "ec": "0.8"},
        )
        if panel_idx >= 3:
            ax.set_xlabel(r"$E_\gamma$ [TeV]")
        if panel_idx in (0, 3):
            ax.set_ylabel(r"$E_\gamma^2\,dN_\gamma/dE_\gamma$ [$\mathrm{erg\,cm^{-2}\,s^{-1}}$]")
        if panel_idx == 0:
            ax.legend(
                loc="lower left",
                bbox_to_anchor=(0.0, 0.22),
                fontsize=7.4,
                frameon=True,
                framealpha=0.9,
            )

    # 6th panel: Unified log residual summary across all 5 sources
    ax_sum = axes_flat[5]
    src_colors = ["#1f618d", "#c0392b", "#27ae60", "#8e44ad", "#d35400"]
    for idx_s, (src, i_age, _al, _eb) in enumerate(SOURCES_ORDER):
        e_ref, s_ref, clipped = eps_models[src]
        keep = ~clipped
        s_mod_ref = _log_interp(e_ref[keep], e_g, sed_exact[i_age])
        norm_ex = 10.0 ** float(np.mean(np.log10(s_ref[keep] / s_mod_ref)))
        res = np.log10((s_mod_ref * norm_ex) / s_ref[keep])
        ax_sum.semilogx(e_ref[keep], res, color=src_colors[idx_s], lw=1.6, label=src)
    ax_sum.axhline(0.0, color="0.3", lw=0.9)
    ax_sum.axhspan(-0.04, 0.04, color="0.88", alpha=0.45, label=r"$\pm 0.04\,\mathrm{dex}$ band")
    ax_sum.set_xlim(1.0, 1.0e3)
    ax_sum.set_ylim(-0.06, 0.13)
    ax_sum.set_xlabel(r"$E_\gamma$ [TeV]")
    ax_sum.set_ylabel(r"$\log_{10}(S_{\mathrm{ours}}/S_{\mathrm{EPS}})$")
    ax_sum.set_title("Shape Residuals vs. EPS (Figs. 2–6)", fontweight="bold")
    ax_sum.legend(loc="upper left", fontsize=7.5, ncol=2, frameon=True, framealpha=0.92)

    fig.suptitle(
        r"Ohira (2025) Figs. 2–6 Unified Microquasar SEDs ($Q_{\mathrm{esc}} \propto p^{-2}$, "
        r"$B = 10\,\mu\mathrm{G}$, $R_1 = 30\,\mathrm{pc}$, $R_2 = 60\,\mathrm{pc}$, Pythia 8)",
        fontsize=12,
    )
    fig.savefig(out_dir / "fig2_microquasar_unified_seds.png")
    plt.close(fig)


def make_fig3(data: np.lib.npyio.NpzFile, out_dir: pathlib.Path) -> None:
    e_g = data["e_gamma_tev"]
    frac_1pev = data["frac_above_1pev"]
    sed_base = data["sed_unified_exact"]
    sed_tp7 = data["sed_unified_tp1e7"]
    sed_tp8 = data["sed_unified_tp1e8"]
    sed_enh = data["sed_unified_enh"]
    rd_ball = data["rd_ball_ratio"]
    m_ball = data["m_ball_std"]
    m_shell = data["m_shell_on_ball_grid"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), constrained_layout=True)

    # Panel A: High-energy T_p > 1 PeV contribution fraction
    ax = axes[0]
    age_meta = [
        (0, "#1f618d", "-", r"V4641 Sgr ($t = 10^5\,\mathrm{yr}$)"),
        (1, "#c0392b", "--", r"SS 433 ($t = 10^6\,\mathrm{yr}$)"),
        (2, "#27ae60", "-.", r"Older halos ($t = 10^7\,\mathrm{yr}$)"),
    ]
    for i_a, col, ls, lbl in age_meta:
        ax.semilogx(e_g, 100.0 * frac_1pev[i_a], color=col, ls=ls, lw=2.0, label=lbl)
    ax.axvline(100.0, color="0.4", ls=":", lw=1.0)
    ax.axhline(50.0, color="0.4", ls=":", lw=1.0)
    ax.set_xlim(1.0, 1.0e3)
    ax.set_ylim(-2.0, 103.0)
    ax.set_xlabel(r"Photon energy $E_\gamma$ [TeV]")
    ax.set_ylabel(r"Flux fraction from $T_p > 1\,\mathrm{PeV}$ [%]")
    ax.set_title(r"Kafexhiu Calibration Limit ($T_p > 1\,\mathrm{PeV}$)")
    ax.legend(loc="upper left", fontsize=8.2, frameon=True, framealpha=0.92)

    # Panel B: Cutoff T_p^max and nuclear enhancement shape sensitivity (V4641 Sgr)
    ax = axes[1]
    r_tp7 = sed_tp7[0] / sed_base[0]
    r_tp8 = sed_tp8[0] / sed_base[0]
    # Normalize nuclear enhancement at 10 TeV to isolate pure spectral shape tilt
    enh_norm = (sed_enh[0] / sed_base[0]) / float(np.interp(10.0, e_g, sed_enh[0] / sed_base[0]))
    ax.semilogx(
        e_g,
        r_tp7,
        color="#c0392b",
        lw=2.0,
        label=r"$T_{p,\max} = 10^7\,\mathrm{GeV}$ / $10^9\,\mathrm{GeV}$",
    )
    ax.semilogx(
        e_g,
        r_tp8,
        color="#1f618d",
        ls="--",
        lw=1.8,
        label=r"$T_{p,\max} = 10^8\,\mathrm{GeV}$ / $10^9\,\mathrm{GeV}$",
    )
    ax.semilogx(
        e_g,
        enh_norm,
        color="#8e44ad",
        ls="-.",
        lw=1.8,
        label=r"ISM $\epsilon(T_p)$ shape (norm. @ $10\,\mathrm{TeV}$)",
    )
    ax.axhline(1.0, color="0.35", ls=":", lw=0.9)
    ax.set_xlim(1.0, 1.0e3)
    ax.set_ylim(0.62, 1.08)
    ax.set_xlabel(r"Photon energy $E_\gamma$ [TeV]")
    ax.set_ylabel("Flux ratio relative to baseline")
    ax.set_title(r"$T_{p,\max}$ & Nuclear Enhancement Sensitivity")
    ax.legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.92)

    # Panel C: Thin shell vs Uniform solid ball source geometry
    ax = axes[2]
    ax.loglog(rd_ball, m_shell, color="#1f618d", lw=2.1, label=r"Thin escape shell ($r' = R_1$)")
    ax.loglog(
        rd_ball,
        m_ball,
        color="#c0392b",
        ls="--",
        lw=2.1,
        label=r"Uniform solid ball ($r' \leq R_1$)",
    )
    ax.loglog(
        rd_ball[rd_ball < 0.25],
        rd_ball[rd_ball < 0.25] / math.sqrt(math.pi),
        color="0.35",
        ls=":",
        lw=1.3,
        label=r"$R_d / (\sqrt{\pi} R_1)$ ball asymptote",
    )
    ax.axhline(0.5, color="0.45", ls=":", lw=1.0)
    ax.set_xlim(5.0e-3, 1.0e2)
    ax.set_ylim(3.0e-4, 1.05)
    ax.set_xlabel(r"Dimensionless diffusion length $R_d / R_1$")
    ax.set_ylabel(r"Emission-shell fraction $M(t, p)$ in $[R_1, 2 R_1]$")
    ax.set_title("Source Geometry: Shell vs. Solid Ball")
    ax.legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.92)

    fig.suptitle("AstroLab Hadronic Extrapolation & Source-Geometry Diagnostics", fontsize=11.5)
    fig.savefig(out_dir / "fig3_pp_sensitivity_and_geometry.png")
    plt.close(fig)


def make_fig4(data: np.lib.npyio.NpzFile, out_dir: pathlib.Path) -> None:
    b_pc = data["b_pc"]
    sb_u_num = data["sb_uniform_num"]
    sb_u_ana = data["sb_uniform_ana"]
    sb_i_num = data["sb_invr_num"]
    sb_i_ana = data["sb_invr_ana"]
    morph_e = data["morph_energies_tev"]
    sb_prof = data["sb_profiles"]
    r39 = data["r39_pc"]
    r68 = data["r68_pc"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), constrained_layout=True)

    # Panel A: Analytic limb-brightening benchmarks
    ax = axes[0]
    ax.plot(
        b_pc, sb_u_num / sb_u_num[0], color="#1f618d", lw=2.0, label=r"Uniform shell (numerical)"
    )
    ax.plot(
        b_pc[::8],
        sb_u_ana[::8] / sb_u_ana[0],
        "o",
        ms=4.0,
        mfc="none",
        mec="#1f618d",
        label=r"Uniform shell analytic ($\sqrt{3}$ limb)",
    )
    ax.plot(
        b_pc, sb_i_num / sb_i_num[0], color="#c0392b", lw=2.0, label=r"Steady $1/r$ (numerical)"
    )
    ax.plot(
        b_pc[::8],
        sb_i_ana[::8] / sb_i_ana[0],
        "s",
        ms=3.8,
        mfc="none",
        mec="#c0392b",
        label=r"Steady $1/r$ analytic ($\mathrm{arcosh}(2)/\ln 2$)",
    )
    ax.axvline(30.0, color="0.4", ls=":", lw=1.0)
    ax.axvline(60.0, color="0.4", ls=":", lw=1.0)
    ax.set_xlim(0.0, 68.0)
    ax.set_ylim(-0.05, 2.15)
    ax.set_xlabel(r"Impact parameter $b$ [pc]")
    ax.set_ylabel(r"Normalized surface brightness $I(b) / I(0)$")
    ax.set_title("Analytic Limb-Brightening Verification")
    ax.legend(loc="lower left", fontsize=7.5, frameon=True, framealpha=0.92)

    # Panel B: Energy-dependent full pp projected surface brightness (V4641 Sgr t=1e5 yr & 1e7 yr)
    ax = axes[1]
    e_styles = [
        (0, "#1f618d", "-", r"$1\,\mathrm{TeV}$ ($10^5\,\mathrm{yr}$)"),
        (2, "#27ae60", "--", r"$50\,\mathrm{TeV}$ ($10^5\,\mathrm{yr}$)"),
        (4, "#c0392b", "-.", r"$1\,\mathrm{PeV}$ ($10^5\,\mathrm{yr}$)"),
    ]
    for i_e, col, ls, lbl in e_styles:
        prof = sb_prof[0, i_e]
        ax.plot(b_pc, prof / prof[0], color=col, ls=ls, lw=2.0, label=lbl)
    prof_old = sb_prof[2, 2]
    ax.plot(
        b_pc,
        prof_old / prof_old[0],
        color="k",
        ls=":",
        lw=2.0,
        label=r"$50\,\mathrm{TeV}$ ($10^7\,\mathrm{yr}$)",
    )
    ax.axvline(30.0, color="0.45", ls=":", lw=0.9)
    ax.set_xlim(0.0, 66.0)
    ax.set_ylim(-0.05, 4.45)
    ax.set_xlabel(r"Impact parameter $b$ [pc]")
    ax.set_ylabel(r"Normalized $I_\gamma(E_\gamma, b) / I_\gamma(E_\gamma, 0)$")
    ax.set_title(r"Full $pp$ Halo Surface Brightness ($[30, 60]\,\mathrm{pc}$)")
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        fontsize=7.3,
        frameon=True,
        framealpha=0.93,
    )

    # Panel C: R39 containment radius & LHAASO angular extent tension
    ax = axes[2]
    ax.semilogx(
        morph_e, r39[0], "o-", color="#1f618d", lw=2.0, label=r"$R_{39}$ ($t = 10^5\,\mathrm{yr}$)"
    )
    ax.semilogx(
        morph_e, r39[2], "s--", color="#c0392b", lw=2.0, label=r"$R_{39}$ ($t = 10^7\,\mathrm{yr}$)"
    )
    ax.semilogx(
        morph_e, r68[2], "^:", color="#7d3c98", lw=1.6, label=r"$R_{68}$ ($t = 10^7\,\mathrm{yr}$)"
    )

    # Physical equivalents of LHAASO angular upper limits at source distances:
    # MAXI J1820+070: d = 2.96 kpc, theta_39 < 0.28 deg => R_39 < 14.47 pc
    # Cygnus X-1: d = 2.2 kpc, theta_39 < 0.22 deg => R_39 < 8.45 pc
    r_lim_maxi = 2960.0 * math.radians(0.28)
    r_lim_cyg = 2200.0 * math.radians(0.22)
    ax.axhline(
        r_lim_maxi,
        color="#d35400",
        ls="--",
        lw=1.4,
        label=rf"MAXI J1820 LHAASO $<0.28^\circ$ ({r_lim_maxi:.1f} pc)",
    )
    ax.axhline(
        r_lim_cyg,
        color="#16a085",
        ls="-.",
        lw=1.4,
        label=rf"Cygnus X-1 LHAASO $<0.22^\circ$ ({r_lim_cyg:.1f} pc)",
    )
    ax.set_xlim(0.8, 1.2e3)
    ax.set_ylim(0.0, 50.0)
    ax.set_xlabel(r"Photon energy $E_\gamma$ [TeV]")
    ax.set_ylabel("2D containment radius [pc]")
    ax.set_title("Uniform-Shell Angular Tension with LHAASO")
    ax.legend(
        loc="center right", bbox_to_anchor=(0.99, 0.43), fontsize=7.0, frameon=True, framealpha=0.93
    )

    fig.suptitle(
        "AstroLab L4 Morphological Extension: 3D-to-2D Spherical Projection & LHAASO Size Tension",
        fontsize=11.5,
    )
    fig.savefig(out_dir / "fig4_halo_morphology_and_tension.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Ohira (2025) reproduction figures.")
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    out_dir: pathlib.Path = args.out
    _setup_style()
    data = np.load(out_dir / "results.npz")
    make_fig1(data, out_dir)
    make_fig2(data, out_dir)
    make_fig3(data, out_dir)
    make_fig4(data, out_dir)
    print(f"Generated 4 figures in {out_dir}")


if __name__ == "__main__":
    main()
