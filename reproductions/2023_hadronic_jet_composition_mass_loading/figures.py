"""Generate 4 publication-grade figures for Kantzas et al. (2023) reproduction.

Command:
    python reproductions/2023_hadronic_jet_composition_mass_loading/figures.py
"""

from __future__ import annotations

import argparse
import csv
import pathlib
from collections import defaultdict

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy import constants as const
from astropy import units as u

from astrolab.cr_kinematics import GEV_TO_ERG
from astrolab.jet_thermodynamics import MP_ME_RATIO

BASE_DIR = pathlib.Path(__file__).resolve().parent
REF_DIR = BASE_DIR / "reference"
H_PLANCK_CGS: float = float(const.h.to_value(u.erg * u.s))

plt.rcParams.update(
    {
        "font.size": 10.0,
        "axes.labelsize": 10.5,
        "axes.titlesize": 10.4,
        "legend.fontsize": 8.3,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "savefig.dpi": 200,
    }
)


def _load_eta_reference() -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray]]:
    out: dict[tuple[str, int], list[tuple[float, float]]] = defaultdict(list)
    with open(REF_DIR / "fig1_a1_specific_enthalpy_pdf.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["panel"], int(row["curve_index"]))
            out[key].append((float(row["eta_e"]), float(row["h_pdf"])))
    return {
        k: (np.array([p[0] for p in pts]), np.array([p[1] for p in pts])) for k, pts in out.items()
    }


def _load_b4_reference() -> dict[str, np.ndarray]:
    cols: dict[str, list[float]] = defaultdict(list)
    with open(REF_DIR / "figb4_steady_mu_evolution_pdf.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for k in ("z_rg", "mu", "gamma", "sigma", "h"):
                cols[k].append(float(row[k]))
    return {k: np.array(v, dtype=np.float64) for k, v in cols.items()}


def _plot_fig1(data: np.lib.npyio.NpzFile, out_dir: pathlib.Path) -> pathlib.Path:
    ref_eta = _load_eta_reference()
    eta = data["eta_grid"]

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.3), constrained_layout=True)

    panels = [
        (
            axes[0, 0],
            "fig1a_p2.2_gemin1.5_gpav1",
            (
                r"(a) Fig. 1a: Leptonic "
                r"($p=2.2,\; \varepsilon_{e,\min}=1.5,\; \langle\varepsilon_p\rangle=1$)"
            ),
            False,
        ),
        (
            axes[0, 1],
            "fig1c_p2.2_gemin1.5_gpav5",
            (
                r"(b) Fig. 1c: Lepto-hadronic "
                r"($p=2.2,\; \langle\varepsilon_p\rangle=5.76$ vs caption $3.63$)"
            ),
            True,
        ),
        (
            axes[1, 0],
            "fig1e_p2.2_gemin1.5_gpav56",
            (
                r"(c) Fig. 1e: Efficient hadronic "
                r"($p=2.2,\; \varepsilon_{p,\min}=10,\; \langle\varepsilon_p\rangle=56.2$)"
            ),
            False,
        ),
        (
            axes[1, 1],
            "figa1f_p1.7_gemin10_gpav1448",
            (
                r"(d) Fig. A1f: Hard power law "
                r"($p=1.7,\; \varepsilon_{\min}=10,\; \langle\varepsilon_p\rangle=1449$)"
            ),
            False,
        ),
    ]

    curve_styles = [
        (0, "#1f77b4", r"$\varepsilon_{e,\max}=10^2$"),
        (19, "#2ca02c", r"$\varepsilon_{e,\max}\approx 2.7\times 10^4$"),
        (39, "#d62728", r"$\varepsilon_{e,\max}=10^7$"),
    ]

    for ax, pid, title, show_caption_audit in panels:
        h_mat = data[f"{pid}_h"]
        ge_means = data[f"{pid}_ge_means"]
        ax.axvspan(1.0e-1, 1.0, color="#eeeeee", alpha=0.85, zorder=0)
        for c_idx, col, lbl in curve_styles:
            ax.loglog(
                eta,
                h_mat[c_idx],
                color=col,
                lw=2.0,
                label=f"{lbl} ($\\langle\\varepsilon_e\\rangle={ge_means[c_idx]:.1f}$)",
            )
            eta_ref, h_ref = ref_eta[(pid, c_idx)]
            ax.loglog(
                eta_ref[::3],
                h_ref[::3],
                "o",
                color=col,
                ms=4.1,
                mfc="white",
                mew=1.1,
                label="Paper PDF (subsampled)" if c_idx == 0 else None,
            )

        if show_caption_audit:
            ax.loglog(
                eta,
                data["fig1c_caption100_h_c0"],
                "--",
                color="#7f7f7f",
                lw=1.7,
                label=r"Caption $\varepsilon_{p,\max}=100$ ($\langle\varepsilon_p\rangle=3.63$)",
            )
            ax.set_ylim(3.5, 11.4)

        ax.axvline(1.0, color="#888888", ls="--", lw=0.8, alpha=0.7)
        ax.axvline(MP_ME_RATIO, color="#444444", ls=":", lw=1.1, alpha=0.8)
        y_lo = ax.get_ylim()[0]
        ax.text(
            MP_ME_RATIO * 1.18,
            y_lo * 1.25 if pid != "fig1c_p2.2_gemin1.5_gpav5" else 3.75,
            r"$\eta_e = m_p/m_e$",
            fontsize=8.1,
            color="#444444",
            rotation=90,
            va="bottom",
        )
        ax.text(
            0.26,
            y_lo * 1.25 if pid != "fig1c_p2.2_gemin1.5_gpav5" else 3.75,
            r"$\eta_e < 1$",
            fontsize=7.6,
            color="#666666",
            rotation=90,
            va="bottom",
        )
        ax.set_title(title, pad=6)
        ax.set_xlabel(r"Pair-to-proton ratio $\eta_e = n_e / n_p$")
        ax.set_ylabel(r"Specific enthalpy $h$")
        ax.grid(True, which="major", alpha=0.25, lw=0.6)
        ax.legend(
            loc="center left" if show_caption_audit else "best",
            fontsize=7.5 if show_caption_audit else 8.2,
            frameon=True,
            framealpha=0.92,
        )

    fig.suptitle(
        "Specific Enthalpy vs. Jet Composition: "
        "4 of 6 Verified Panels vs. Paper Vector PDFs (Figs. 1 & A1)",
        fontsize=11.8,
        fontweight="bold",
    )
    out_path = out_dir / "fig1_specific_enthalpy_and_composition.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig2(data: np.lib.npyio.NpzFile, out_dir: pathlib.Path) -> pathlib.Path:
    ref_b4 = _load_b4_reference()
    z_st = data["z_steady"]
    z_b4 = data["z_b4"]

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.3), constrained_layout=True)
    comp_colors = {
        "mu": ("#1f77b4", r"$\mu$"),
        "gamma": ("#ff7f0e", r"$\gamma$"),
        "sigma": ("#2ca02c", r"$\sigma$"),
        "h": ("#d62728", r"$h$"),
    }

    for ax, cid, title in [
        (
            axes[0, 0],
            "fig2c_eta1_had",
            (
                r"(a) Fig. 2c: Pair-proton steady jet "
                r"($\eta_e=1,\; \langle\varepsilon_e\rangle=6,\; \langle\varepsilon_p\rangle=4$)"
            ),
        ),
        (
            axes[0, 1],
            "fig2d_eta1e4_had",
            (
                r"(b) Fig. 2d: Pair-dominated steady jet "
                r"($\eta_e=10^4,\; \langle\varepsilon_e\rangle=6,\; \langle\varepsilon_p\rangle=4$)"
            ),
        ),
    ]:
        for key, (col, lbl) in comp_colors.items():
            ax.loglog(z_st, data[f"{cid}_{key}"], color=col, lw=2.1, label=lbl)
        ax.axvline(1.0e3, color="#555555", ls=":", lw=1.0)
        ax.set_title(title, pad=6)
        ax.set_xlabel(r"Axial distance $z\;(r_g)$")
        ax.set_ylabel("Dimensionless jet quantities")
        ax.set_ylim(7.0e-4, 1.5e2)
        ax.grid(True, which="major", alpha=0.25, lw=0.6)
        ax.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.92)

    # Panel (c): Fig. B4 model vs 80-point lossless vector PDF benchmark
    ax_b4 = axes[1, 0]
    for key, (col, lbl) in comp_colors.items():
        ax_b4.loglog(z_b4, data[f"b4_{key}"], color=col, lw=2.0, label=f"This work {lbl}")
        ax_b4.loglog(
            ref_b4["z_rg"][::3],
            ref_b4[key][::3],
            "o",
            color=col,
            ms=4.0,
            mfc="white",
            mew=1.0,
            label="Paper B4 PDF" if key == "mu" else None,
        )
    ax_b4.axvline(1.0e3, color="#555555", ls=":", lw=1.0)
    ax_b4.set_title(
        r"(c) Fig. B4 Vector Benchmark "
        r"($\eta_e=10^4,\; \langle\varepsilon_e\rangle=32,\; \langle\varepsilon_p\rangle=4$)",
        pad=6,
    )
    ax_b4.set_xlabel(r"Axial distance $z\;(r_g)$")
    ax_b4.set_ylabel("Dimensionless jet quantities")
    ax_b4.set_ylim(2.0e-2, 3.0e2)
    ax_b4.grid(True, which="major", alpha=0.25, lw=0.6)
    ax_b4.legend(
        loc="center right",
        bbox_to_anchor=(0.99, 0.34),
        ncol=2,
        fontsize=7.8,
        frameon=True,
        framealpha=0.94,
    )

    # Panel (d): Multiplicative vs additive Bernoulli mu discriminator (B4 vs B10)
    ax_disc = axes[1, 1]
    mu_b4_ref = ref_b4["mu"]
    mu_b4_mult = ref_b4["gamma"] * (1.0 + ref_b4["sigma"]) * (1.0 + ref_b4["h"])
    mu_b4_add = ref_b4["gamma"] * (ref_b4["sigma"] + ref_b4["h"] + 1.0)
    ax_disc.semilogx(
        ref_b4["z_rg"],
        100.0 * (mu_b4_mult / mu_b4_ref - 1.0),
        color="#1f77b4",
        lw=2.2,
        label=r"Fig. B4 PDF: multiplicative $\gamma(1+\sigma)(1+h)$",
    )
    ax_disc.semilogx(
        ref_b4["z_rg"],
        100.0 * (mu_b4_add / mu_b4_ref - 1.0),
        "--",
        color="#1f77b4",
        lw=1.8,
        label=r"Fig. B4 PDF: additive $\gamma(\sigma+h+1)$",
    )

    z_b10 = 100.0 * 10.0 ** data["x_b10"]
    ax_disc.semilogx(
        z_b10,
        100.0 * (data["mu_b10_add"] / data["mu_b10_poly"] - 1.0),
        color="#d62728",
        lw=2.2,
        label=r"B10 vs. Eq. (C1) $\mu_{\rm poly}$: additive",
    )
    ax_disc.semilogx(
        z_b10,
        100.0 * (data["mu_b10_mult"] / data["mu_b10_poly"] - 1.0),
        "--",
        color="#d62728",
        lw=1.8,
        label=r"B10 vs. Eq. (C1) $\mu_{\rm poly}$: multiplicative",
    )
    ax_disc.axhline(0.0, color="#333333", ls=":", lw=1.0)
    ax_disc.set_title(
        r"(d) Bernoulli Parameterization Audit: Hot $\sigma$ vs. Cold $\sigma_c$", pad=6
    )
    ax_disc.set_xlabel(r"Axial distance $z\;(r_g)$")
    ax_disc.set_ylabel(r"Relative residual $(\mu_{\rm model}/\mu_{\rm ref} - 1)$ [%]")
    ax_disc.set_ylim(-92.0, 42.0)
    ax_disc.grid(True, which="major", alpha=0.25, lw=0.6)
    ax_disc.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.suptitle(
        "Steady-State Magnetized Jet Evolution & Bernoulli Parameterization Audit (Figs. 2 & B4)",
        fontsize=11.8,
        fontweight="bold",
    )
    out_path = out_dir / "fig2_steady_jet_bernoulli_evolution.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig3(data: np.lib.npyio.NpzFile, out_dir: pathlib.Path) -> pathlib.Path:
    z = data["z_ml"]
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.4), constrained_layout=True)

    # Panel (a): Fig. 4 mass density boost (eta_e0=1) + wind composition dilution (eta_e0=1e4)
    ax0 = axes[0, 0]
    l1 = ax0.loglog(
        z,
        data["ml_eta1_rho_noload_rel"],
        "--",
        color="#1f77b4",
        lw=2.0,
        label=r"No loading ($\eta_{e,0}=1$)",
    )
    l2 = ax0.loglog(
        z,
        data["ml_eta1_rho_rel"],
        color="#ff7f0e",
        lw=2.2,
        label=r"Mass-loaded $f_\rho=10$ ($\eta_{e,0}=1$)",
    )
    ax0.axvline(1.0e2, color="#666666", ls=":", lw=1.0)
    ax0.axvline(1.0e4, color="#666666", ls=":", lw=1.0)
    ax0.set_title(r"(a) Fig. 4: Mass-Density Boost & Wind Dilution ($10^2 \to 10^4\,r_g$)", pad=6)
    ax0.set_xlabel(r"Axial distance $z\;(r_g)$")
    ax0.set_ylabel(r"Normalized mass density $\rho / \rho_0$")
    ax0.grid(True, which="major", alpha=0.25, lw=0.6)
    ax0_r = ax0.twinx()
    l3 = ax0_r.loglog(
        z,
        data["ml_eta1e4_eta_e"],
        ":",
        color="#9467bd",
        lw=2.0,
        label=r"$\eta_e(z)$ (separate $\eta_{e,0}=10^4$ run)",
    )
    ax0_r.set_ylabel(r"Local pair ratio $\eta_e(z)$", color="#9467bd")
    ax0_r.tick_params(axis="y", colors="#9467bd")
    ax0_r.set_ylim(10.0, 2.5e4)
    lines = l1 + l2 + l3
    ax0.legend(
        lines,
        [ln.get_label() for ln in lines],
        loc="lower left",
        fontsize=7.8,
        frameon=True,
        framealpha=0.92,
    )

    # Panel (b): Fig. 6 comparison (solid: eta_e0=1, dashed: eta_e0=1e4)
    ax1 = axes[0, 1]
    styles = [
        ("mu", "#1f77b4", r"$\mu$"),
        ("gamma", "#ff7f0e", r"$\gamma$"),
        ("sigma", "#2ca02c", r"$\sigma$"),
        ("h", "#d62728", r"$h$"),
    ]
    for key, col, lbl in styles:
        ax1.loglog(z, data[f"ml_eta1_{key}"], color=col, lw=2.0, label=lbl)
        ax1.loglog(z, data[f"ml_eta1e4_{key}"], "--", color=col, lw=1.8, alpha=0.88)
    # Explicit line-style legend entries for solid vs dashed composition runs
    ax1.plot([], [], color="#333333", ls="-", lw=1.9, label=r"Solid: $\eta_{e,0}=1$")
    ax1.plot([], [], color="#333333", ls="--", lw=1.8, label=r"Dashed: $\eta_{e,0}=10^4$")
    ax1.axvline(1.0e2, color="#666666", ls=":", lw=1.0)
    ax1.axvline(1.0e4, color="#666666", ls=":", lw=1.0)
    ax1.set_title(
        r"(b) Fig. 6: Mass-Loaded Jet "
        r"($\sigma_0=40,\; \gamma_{\rm acc}=3,\; k_B T_e=200\,\mathrm{keV}$)",
        pad=6,
    )
    ax1.set_xlabel(r"Axial distance $z\;(r_g)$")
    ax1.set_ylabel("Dimensionless jet quantities")
    ax1.set_ylim(2.0e-4, 1.5e2)
    ax1.grid(True, which="major", alpha=0.25, lw=0.6)
    ax1.legend(
        loc="center right",
        bbox_to_anchor=(0.99, 0.36),
        ncol=2,
        fontsize=7.8,
        frameon=True,
        framealpha=0.94,
    )

    # Panel (c): Appendix C artificial mass-loss guard (constrain_h False vs True)
    ax2 = axes[1, 0]
    ax2.loglog(
        z, data["appc_gacc3_raw_mu"], "--", color="#1f77b4", lw=2.0, label=r"Unguarded $\mu$"
    )
    ax2.loglog(
        z, data["appc_gacc3_grd_mu"], color="#1f77b4", lw=2.2, label=r"Guarded $\mu$ (Eq. C1)"
    )
    ax2.loglog(z, data["appc_gacc3_raw_h"], "--", color="#d62728", lw=1.9, label=r"Unguarded $h$")
    ax2.loglog(
        z, data["appc_gacc3_grd_h"], color="#d62728", lw=2.2, label=r"Guarded $h \geq \sigma/100$"
    )
    ax2.loglog(z, data["appc_gacc3_grd_sigma"], color="#2ca02c", lw=1.8, label=r"$\sigma$")
    ax2.loglog(z, data["appc_gacc3_grd_gamma"], color="#ff7f0e", lw=1.8, label=r"$\gamma$")
    ax2.axvline(1.0e2, color="#666666", ls=":", lw=1.0)
    ax2.axvline(1.0e4, color="#666666", ls=":", lw=1.0)
    ax2.set_title(
        r"(c) Appendix C Guard "
        r"($\sigma_0=5,\; \gamma_{\rm acc}=3,\; \eta_{e,0}=10^4,\; 100\,\mathrm{keV}$)",
        pad=6,
    )
    ax2.set_xlabel(r"Axial distance $z\;(r_g)$")
    ax2.set_ylabel("Dimensionless jet quantities")
    ax2.set_ylim(2.0e-5, 8.0e1)
    ax2.grid(True, which="major", alpha=0.25, lw=0.6)
    ax2.legend(loc="lower left", ncol=2, fontsize=7.9, frameon=True, framealpha=0.93)

    # Panel (d): Discussion Fig. 9 f_heat magnetic dissipation sweep
    ax3 = axes[1, 1]
    fh_vals = data["f_heat_values"]
    ls_map = ["-", "--", "-.", ":"]
    ax3.loglog(z, data["fheat_mu"][0], color="#1f77b4", lw=2.2, label=r"$\mu$ (invariant)")
    ax3.loglog(z, data["fheat_gamma"][0], color="#ff7f0e", lw=2.0, label=r"$\gamma$ (invariant)")
    for i, (fh, ls) in enumerate(zip(fh_vals, ls_map)):
        ax3.loglog(
            z,
            data["fheat_h"][i],
            ls=ls,
            color="#d62728",
            lw=1.9,
            label=rf"$h\; (f_{{\rm heat}}={fh:.2f})$",
        )
        ax3.loglog(
            z,
            data["fheat_sigma"][i],
            ls=ls,
            color="#2ca02c",
            lw=1.5,
            alpha=0.85,
            label=r"$\sigma$" if i == 0 else None,
        )
    ax3.axvline(1.0e2, color="#666666", ls=":", lw=1.0)
    ax3.axvline(1.0e4, color="#666666", ls=":", lw=1.0)
    ax3.set_title(
        r"(d) Fig. 9: Magnetic Heating Sweep ($f_{\rm heat} \in \{0, 0.05, 0.25, 0.50\}$)", pad=6
    )
    ax3.set_xlabel(r"Axial distance $z\;(r_g)$")
    ax3.set_ylabel("Dimensionless jet quantities")
    ax3.set_ylim(2.0e-4, 1.2e2)
    ax3.grid(True, which="major", alpha=0.25, lw=0.6)
    ax3.legend(loc="lower left", ncol=2, fontsize=7.9, frameon=True, framealpha=0.93)

    fig.suptitle(
        "GRMHD-Calibrated Mass-Loaded Jet Dynamics, Artificial Mass-Loss Guard & Heating Sweep",
        fontsize=11.8,
        fontweight="bold",
    )
    out_path = out_dir / "fig3_mass_loading_dynamics_and_guards.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_fig4(data: np.lib.npyio.NpzFile, out_dir: pathlib.Path) -> pathlib.Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.1), constrained_layout=True)

    # Panel (a): Fig. 10 & Fig. E1 normalized proton specific enthalpy vs h
    ax0 = axes[0]
    h_grid = data["h_crisis_grid"]
    ge_grid = data["eps_e_crisis_grid"]
    pfrac = data["proton_power_fraction"]
    cmap = plt.get_cmap("viridis")
    norm = mpl.colors.Normalize(vmin=float(ge_grid[0]), vmax=float(ge_grid[-1]))

    for j in range(0, ge_grid.size, 2):
        y = pfrac[1, j, :]
        mask = y > 0.0
        if np.any(mask):
            ax0.loglog(h_grid[mask], y[mask], color=cmap(norm(ge_grid[j])), lw=1.4)

    j_ref = int(np.argmin(np.abs(ge_grid - 10.0)))
    for i_eta, ls, lbl in [
        (0, "--", r"$\eta_e=1,\; \langle\varepsilon_e\rangle=10$ (Fig. E1)"),
        (2, ":", r"$\eta_e=100,\; \langle\varepsilon_e\rangle=10$ (Fig. E1)"),
    ]:
        y = pfrac[i_eta, j_ref, :]
        mask = y > 0.0
        ax0.loglog(h_grid[mask], y[mask], ls=ls, color="#d62728", lw=2.0, label=lbl)

    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax0, pad=0.02)
    cbar.set_label(r"Mean electron Lorentz factor $\langle\varepsilon_e\rangle$")

    ax0.axhline(0.1, color="#555555", ls="-.", lw=1.0, alpha=0.8, label=r"$10\%$ reference level")
    ax0.set_xlim(1.0e-3, 12.0)
    ax0.set_ylim(5.0e-6, 1.0)
    ax0.set_title(r"(a) Figs. 10 & E1: Normalized Proton Enthalpy ($\eta_e=10$, $\mu=20$)", pad=6)
    ax0.set_xlabel(r"Total specific enthalpy $h$")
    ax0.set_ylabel(r"Normalized proton enthalpy $\Gamma_p U_p / (\mu \rho c^2)$")
    ax0.grid(True, which="major", alpha=0.25, lw=0.6)
    ax0.legend(loc="lower right", fontsize=7.9, frameon=True, framealpha=0.93)

    # Panel (b): Clean-room multi-zone lepto-hadronic SED scaling (stationary delta^3 V_lab)
    ax1 = axes[1]
    nu_syn = data["nu_syn_hz"]
    nu_pp = data["e_gamma_gev"] * (GEV_TO_ERG / H_PLANCK_CGS)

    scenarios = [
        ("sed_ml_eta1e4", "#d62728", "-", r"Mass-loaded, $\eta_{e,0}=10^4$"),
        ("sed_ml_eta1e4_guarded", "#9467bd", ":", r"Mass-loaded, $\eta_{e,0}=10^4$ (guarded)"),
        ("sed_ml_eta1_guarded", "#17becf", "-.", r"Mass-loaded, $\eta_{e,0}=1$ (guarded)"),
        ("sed_ml_eta1", "#1f77b4", "-", r"Mass-loaded, $\eta_{e,0}=1$"),
        ("sed_steady_eta1e4", "#ff7f0e", "--", r"Steady, $\eta_e=10^4$"),
        ("sed_steady_eta1", "#2ca02c", "--", r"Steady, $\eta_e=1$"),
    ]
    for sid, col, ls, lbl in scenarios:
        syn_tot = data[f"{sid}_nu_fnu_syn_base"] + data[f"{sid}_nu_fnu_syn_outer"]
        pp_flux = data[f"{sid}_nu_fnu_pp"]
        m_syn = syn_tot > 1.0e-23
        m_pp = pp_flux > 1.0e-23
        if np.any(m_syn):
            ax1.loglog(nu_syn[m_syn], syn_tot[m_syn], color=col, ls=ls, lw=1.9, label=lbl)
        if np.any(m_pp):
            ax1.loglog(nu_pp[m_pp], pp_flux[m_pp], color=col, ls=ls, lw=1.9)

    ax1.axvline(1.0e3 * (GEV_TO_ERG / H_PLANCK_CGS), color="#666666", ls=":", lw=0.9, alpha=0.8)
    ax1.text(
        1.2e3 * (GEV_TO_ERG / H_PLANCK_CGS),
        4.0e-11,
        "1 TeV",
        fontsize=8.0,
        color="#555555",
        rotation=90,
        va="top",
    )
    ax1.text(
        1.5e14,
        1.5e-9,
        "Primary synchrotron\n(thermal + power-law)",
        fontsize=8.4,
        ha="center",
        color="#333333",
    )
    ax1.text(
        1.5e26,
        5.0e-16,
        "Hadronic\n" + r"$pp \to \pi^0 \to 2\gamma$",
        fontsize=8.1,
        ha="center",
        color="#333333",
    )
    ax1.set_xlim(1.0e9, 3.0e28)
    ax1.set_ylim(1.0e-22, 1.5e-8)
    ax1.set_title(
        r"(b) Clean-Room Multi-Zone SED Scaling "
        r"($10\,M_\odot,\; 3\,\mathrm{kpc},\; 10^{-3}\,L_{\rm Edd}$)",
        pad=6,
    )
    ax1.set_xlabel(r"Observed frequency $\nu$ (Hz)")
    ax1.set_ylabel(r"$\nu F_\nu$ ($\mathrm{erg\;s^{-1}\;cm^{-2}}$)")
    ax1.grid(True, which="major", alpha=0.25, lw=0.6)
    ax1.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.93)

    fig.suptitle(
        "Proton Energy Budget & Multi-Zone Lepto-Hadronic SED Scaling (Stationary Jet Frame)",
        fontsize=11.8,
        fontweight="bold",
    )
    out_path = out_dir / "fig4_proton_energy_crisis_and_seds.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_figures(out_dir: pathlib.Path | None = None) -> list[pathlib.Path]:
    target_dir = BASE_DIR / "outputs" if out_dir is None else out_dir.resolve()
    data = np.load(target_dir / "results.npz")
    return [
        _plot_fig1(data, target_dir),
        _plot_fig2(data, target_dir),
        _plot_fig3(data, target_dir),
        _plot_fig4(data, target_dir),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Kantzas et al. (2023) reproduction figures.")
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()
    paths = generate_figures(args.out)
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
