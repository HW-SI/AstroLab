"""Paper-vs-reproduction figures for Wei, Al-Fadhel & Murase (2026).

Generates four figures matching Figs. 2, 3, 7, and 8 of arXiv:2612.49088v1,
overlaying vector-decoded paper benchmarks from ``reference/paper_benchmarks.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from astrolab._io import add_output_argument, output_directory  # noqa: E402

REPRO_DIR = Path(__file__).resolve().parent
BENCHMARK_PATH = REPRO_DIR / "reference" / "paper_benchmarks.json"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.labelsize": 11.5,
            "axes.titlesize": 11.5,
            "legend.fontsize": 8.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "figure.dpi": 160,
            "savefig.bbox": "tight",
        }
    )


def render_fig2(pop: np.lib.npyio.NpzFile, bm: dict | None, out_dir: Path) -> Path:
    """Fig. 2: Effective Eddington ratio lambda_Edd^eff(L_X, z) vs Mayers, Shen & paper."""
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    x = pop["log_lx_grid"]
    lx = np.power(10.0, x)
    mask = (x >= 42.0 - 1e-6) & (x <= 46.0 + 1e-6)

    ax.fill_between(
        lx[mask],
        pop["lam_eff_z_min"][mask],
        pop["lam_eff_z_max"][mask],
        color="#1f77b4",
        alpha=0.18,
        label=r"AstroLab $0 \leq z \leq 4$ envelope",
    )
    ax.plot(
        lx[mask],
        pop["lam_eff_z0"][mask],
        color="#0072B2",
        lw=2.2,
        label=r"AstroLab mode ($z=0$)",
    )
    ax.plot(
        lx[mask],
        pop["lam_fit_wei26"][mask],
        color="#0072B2",
        lw=1.3,
        ls=":",
        label=r"Wei+2026 Eq. (12) fit",
    )
    ax.plot(
        lx[mask],
        pop["lam_fit_mayers"][mask],
        color="#D55E00",
        lw=1.7,
        ls="--",
        label=r"Mayers et al. (2018)",
    )
    ax.plot(
        lx[mask],
        pop["lam_fit_shen"][mask],
        color="#CC79A7",
        lw=1.7,
        ls="--",
        label=r"Shen et al. (2020)",
    )

    if bm is not None:
        f2 = bm["fig2_effective_lambda"]
        ax.scatter(
            f2["anchors"]["Lx_erg_s"],
            f2["anchors"]["population_z0"],
            color="#0072B2",
            edgecolor="white",
            s=42,
            zorder=5,
            label=r"Paper Fig. 2 ($z=0$ vector)",
        )
    ax.scatter(
        [4.0e43],
        [0.457094],
        marker="*",
        s=120,
        color="#111111",
        zorder=6,
        label=r"NGC 1068 ($\lambda_{\rm Edd}=0.46$)",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.0e42, 1.0e46)
    ax.set_ylim(3.0e-3, 55.0)
    ax.set_xlabel(r"Intrinsic 2–10 keV Luminosity $L_X\ [\mathrm{erg\,s^{-1}}]$")
    ax.set_ylabel(r"Effective Eddington Ratio $\lambda_{\rm Edd}^{\rm eff}$")
    ax.set_title("Effective Eddington Ratio vs. Wei et al. (2026) Fig. 2")
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    out_path = out_dir / "fig2_effective_eddington.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def render_fig3(pop: np.lib.npyio.NpzFile, bm: dict | None, out_dir: Path) -> Path:
    """Fig. 3: Marginalized ERDF and XLF at z = 0.3, 2.0, 3.5 vs paper benchmarks."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.9))
    u = pop["log_lambda_grid"]
    lam = np.power(10.0, u)
    x = pop["log_lx_grid"]
    lx = np.power(10.0, x)
    iz_anc = pop["iz_anchors"]
    z_specs = [
        (int(iz_anc[0]), "z = 0.3", "#0072B2", "z0p3"),
        (int(iz_anc[1]), "z = 2.0", "#6A51A3", "z2p0"),
        (int(iz_anc[2]), "z = 3.5", "#B24718", "z3p5"),
    ]
    f3 = bm["fig3_erdf_xlf"] if bm is not None else None

    for iz, lbl, col, bkey in z_specs:
        ax1.plot(lam, pop["erdf"][iz], color=col, lw=2.0, label=f"AstroLab {lbl}")
        ax2.plot(lx, pop["xlf_reconstructed"][iz], color=col, lw=2.0, label=f"AstroLab {lbl}")
        if f3 is not None:
            ax1.plot(
                f3["erdf_lambda"],
                f3[f"erdf_{bkey}"],
                color=col,
                lw=1.3,
                ls="--",
                alpha=0.85,
                label=f"Paper {lbl}",
            )
            ax1.scatter(
                f3["erdf_anchors"]["lambda"],
                f3["erdf_anchors"][bkey],
                color=col,
                edgecolor="white",
                s=36,
                zorder=5,
            )
            ax2.plot(
                f3["xlf_Lx_erg_s"],
                f3[f"xlf_{bkey}"],
                color=col,
                lw=1.3,
                ls="--",
                alpha=0.85,
                label=f"Paper Ueda+14 {lbl}",
            )
            ax2.scatter(
                f3["xlf_anchors"]["Lx_erg_s"],
                f3["xlf_anchors"][bkey],
                color=col,
                edgecolor="white",
                s=36,
                zorder=5,
            )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(3.0e-3, 10.0)
    ax1.set_ylim(1.0e-8, 1.0e-3)
    ax1.set_xlabel(r"Eddington Ratio $\lambda_{\rm Edd}$")
    ax1.set_ylabel(
        r"$d\rho_{\rm AGN} / d\log_{10}\lambda_{\rm Edd}\ [\mathrm{Mpc^{-3}\,dex^{-1}}]$"
    )
    ax1.set_title("(a) Marginalized ERDF vs. Paper Fig. 3(a)")
    ax1.grid(True, which="major", alpha=0.25)
    ax1.legend(ncol=2, fontsize=8.0, loc="lower left", framealpha=0.92)

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(1.0e42, 1.0e46)
    ax2.set_ylim(1.0e-10, 1.0e-3)
    ax2.set_xlabel(r"Intrinsic 2–10 keV Luminosity $L_X\ [\mathrm{erg\,s^{-1}}]$")
    ax2.set_ylabel(r"$d\rho_{\rm AGN} / d\log_{10}L_X\ [\mathrm{Mpc^{-3}\,dex^{-1}}]$")
    ax2.set_title("(b) Marginalized XLF vs. Paper Fig. 3(b)")
    ax2.grid(True, which="major", alpha=0.25)
    ax2.legend(ncol=2, fontsize=8.0, loc="lower left", framealpha=0.92)

    out_path = out_dir / "fig3_erdf_xlf.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def render_fig7(diff: np.lib.npyio.NpzFile, bm: dict | None, out_dir: Path) -> Path:
    """Fig. 7: Diffuse multimessenger backgrounds (CXB + ENB) vs Wei+2026 vector curves."""
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    e_nu = diff["e_nu_obs_gev"]
    e_cxb = diff["e_cxb_obs_gev"]
    f7 = bm["fig7_diffuse_flux"] if bm is not None else None

    cxb = diff["A_prime_e2phi_cxb"]
    ax.plot(
        e_cxb,
        cxb,
        color="#111111",
        lw=2.0,
        label="AstroLab thermal CXB (full $\\lambda_{\\rm Edd}$)",
    )
    ax.fill_between(e_cxb, 0.5 * cxb, 2.0 * cxb, color="#111111", alpha=0.10)

    if f7 is not None:
        ax.plot(
            f7["E_cxb_GeV"],
            f7["A_prime_total_photon"],
            color="#555555",
            lw=1.3,
            ls="-.",
            label="Paper Fig. 7 total photons (incl. deferred AMES MeV cascade)",
        )

    styles = [
        ("A_prime", "Model A' (PL, $q=5/3$)", "#1D52DF", "-"),
        ("C_prime", "Model C' (Step, $q=2.0$)", "#0B8043", "--"),
        ("D_prime", "Model D' (Step, $q=1.9$)", "#B24718", ":"),
    ]
    for key, lbl, col, ls in styles:
        y = diff[f"{key}_e2phi_nu"]
        ax.plot(e_nu, y, color=col, lw=2.1, ls=ls, label=f"AstroLab {lbl}")
        if key == "A_prime":
            ax.fill_between(
                e_nu,
                0.5 * y,
                2.0 * y,
                color=col,
                alpha=0.12,
                label="Factor-of-2 population band (A')",
            )
        if f7 is not None:
            ax.plot(f7["E_nu_GeV"], f7[f"{key}_nu"], color=col, lw=1.1, ls=ls, alpha=0.45)
            ax.scatter(
                f7["anchors_nu"]["E_GeV"],
                f7["anchors_nu"][key],
                color=col,
                edgecolor="white",
                s=40,
                zorder=6,
                label=f"Paper {lbl[:8]} anchors" if key == "A_prime" else None,
            )

    ax.annotate(
        "AMES primary-e / pair-cascade\nMeV gamma rays out of scope",
        xy=(1.0e-3, 1.3e-6),
        xytext=(3.0e-3, 1.5e-5),
        fontsize=8.3,
        color="#666666",
        arrowprops={"arrowstyle": "->", "color": "#888888", "lw": 0.9},
        bbox={"boxstyle": "round,pad=0.3", "fc": "#f8f8f8", "ec": "#cccccc"},
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.0e-5, 3.0e7)
    ax.set_ylim(1.0e-10, 1.0e-4)
    ax.set_xlabel(r"Observed Energy $E\ [\mathrm{GeV}]$")
    ax.set_ylabel(r"$E^2 \Phi(E)\ [\mathrm{GeV\,cm^{-2}\,s^{-1}\,sr^{-1}}]$")
    ax.set_title("Diffuse Thermal CXB & All-Flavor ENB vs. Wei et al. (2026) Fig. 7")
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(loc="lower left", ncol=2, fontsize=8.0, framealpha=0.92)

    out_path = out_dir / "fig7_diffuse_backgrounds.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def render_fig8(diff: np.lib.npyio.NpzFile, bm: dict | None, out_dir: Path) -> Path:
    """Fig. 8: Energy-dependent effective AGN contributors (lambda_Edd, L_X, z)."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), sharex=True)
    e_nu = diff["e_nu_obs_gev"]
    mask = (e_nu >= 1.0e3) & (e_nu <= 1.0e7)
    f8 = bm["fig8_effective_contributors"] if bm is not None else None

    models = [
        ("A_prime", "Model A'", "#D53330", "-"),
        ("C_prime", "Model C'", "#1D52DF", "--"),
        ("D_prime", "Model D'", "#0B8043", ":"),
    ]
    panels = [
        ("lambda_eff", r"Effective $\lambda_{\rm Edd}^{\rm eff}$", True, (3.0e-3, 1.2)),
        ("lx_eff", r"Effective $L_X^{\rm eff}\ [\mathrm{erg\,s^{-1}}]$", True, (1.0e42, 1.0e45)),
        ("z_eff", r"Effective Redshift $z^{\rm eff}$", False, (0.0, 2.0)),
    ]

    for ax, (prop, ylabel, is_log, ylim) in zip(axes, panels):
        for key, lbl, col, ls in models:
            ax.plot(
                e_nu[mask],
                diff[f"{key}_{prop}_smooth"][mask],
                color=col,
                lw=2.0,
                ls=ls,
                label=f"AstroLab {lbl}",
            )
            ax.plot(
                e_nu[mask],
                diff[f"{key}_{prop}_raw"][mask],
                color=col,
                lw=0.8,
                ls=ls,
                alpha=0.25,
            )
            if f8 is not None:
                bm_prop = "Lx_eff" if prop == "lx_eff" else prop
                ax.plot(f8["E_nu_GeV"], f8[key][bm_prop], color=col, lw=1.1, ls=ls, alpha=0.45)
                ax.scatter(
                    f8["anchors"]["E_GeV"],
                    f8["anchors"][key][bm_prop],
                    color=col,
                    edgecolor="white",
                    s=34,
                    zorder=5,
                    label="Paper anchors" if (prop == "lambda_eff" and key == "A_prime") else None,
                )

        ax.set_xscale("log")
        if is_log:
            ax.set_yscale("log")
        ax.set_xlim(1.0e3, 1.0e7)
        ax.set_ylim(*ylim)
        ax.set_xlabel(r"Observed Neutrino Energy $E_\nu\ [\mathrm{GeV}]$")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="major", alpha=0.25)

    axes[0].set_title(r"(a) $\lambda_{\rm Edd}^{\rm eff}(E_\nu)$")
    axes[1].set_title(r"(b) $L_X^{\rm eff}(E_\nu)$")
    axes[2].set_title(r"(c) $z^{\rm eff}(E_\nu)$")
    axes[0].legend(loc="lower left", fontsize=8.0, framealpha=0.92)
    fig.suptitle(
        "Energy-Dependent Effective AGN Contributors vs. Wei et al. (2026) Fig. 8 "
        "(thick: AstroLab smoothed; faint: unsmoothed raw mode; markers: paper)",
        y=1.02,
        fontsize=11.0,
    )

    out_path = out_dir / "fig8_effective_contributors.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def render_all(out_dir: Path) -> list[Path]:
    """Render all four paper-vs-reproduction figures into ``out_dir``."""
    _apply_style()
    pop = np.load(out_dir / "population_results.npz")
    diff = np.load(out_dir / "diffuse_results.npz")
    bm = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8")) if BENCHMARK_PATH.exists() else None
    return [
        render_fig2(pop, bm, out_dir),
        render_fig3(pop, bm, out_dir),
        render_fig7(diff, bm, out_dir),
        render_fig8(diff, bm, out_dir),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Render figures for Wei+2026 reproduction.")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out)
    paths = render_all(out)
    for p in paths:
        print(f"Rendered {p}")


if __name__ == "__main__":
    main()
