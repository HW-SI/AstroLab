"""Figures for the Bhadra et al. (2024) reproduction, styled after the paper's Figs. 2-3.

Reads only ``results.npz`` and ``summary.json`` from the output directory written by main.py.
Run standalone: ./.conda/bin/python reproductions/2024_star_clusters_knee_ankle/figures.py
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from astrolab._io import add_output_argument, output_directory

NAMES = ("Proton", "Helium", "Carbon", "Oxygen", "Neon", "Magnesium", "Silicon", "Iron")
# Colour and line style per element as drawn in the published Fig. 3 raster.
STYLE = {
    "Proton": ("black", "-"),
    "Helium": ("grey", "--"),
    "Oxygen": ("purple", "--"),
    "Carbon": ("red", "--"),
    "Iron": ("blue", "--"),
    "Neon": ("lime", "--"),
    "Silicon": ("magenta", "--"),
    "Magnesium": ("black", ":"),
}
LEGEND_ORDER = ("Proton", "Helium", "Oxygen", "Carbon", "Iron", "Neon", "Silicon", "Magnesium")
TOTAL_COLOR = "#b22222"  # thick maroon/firebrick total curve
E3I_LABEL = r"E$^3$ $\times$ Intensity (cm$^{-2}$sr$^{-1}$s$^{-1}$GeV$^2$)"


def _positive(y: np.ndarray) -> np.ndarray:
    """Mask non-positive values for log-axis display only (data are not modified)."""
    return np.where(y > 0.0, y, np.nan)


def _spectrum_axes(ax, ylim: tuple[float, float]) -> None:
    """Log-log energy axes matching the paper's spectrum panels."""
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.0, 3.0e11)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Energy (GeV)", fontsize=14)
    ax.grid(True, which="both", axis="y", linestyle="--", linewidth=0.5, color="0.7")
    ax.tick_params(labelsize=12)


def fig2_distribution(res, path: Path) -> None:
    """Fig. 2 (bottom): nu(r)/Sigma0 with the peak and Earth's position marked."""
    r, nu = res["r_profile_kpc"], res["nu_over_sigma0"]
    r_peak = float(r[np.argmax(nu)])
    nu_earth = float(np.interp(8.5, r, nu))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(r, nu, color="tab:blue", label="Distribution of star clusters")
    ax.vlines(r_peak, 0.0, nu.max(), colors="black", linestyles="--")
    ax.text(r_peak + 0.1, 0.5, f"{r_peak:.3g} kpc", fontsize=9)
    ax.vlines(8.5, 0.0, nu_earth, colors="red", linestyles="--")
    ax.plot([8.5], [nu_earth], "o", color="red", ms=4)
    ax.annotate(
        "Position of earth",
        xy=(8.5, nu_earth),
        xytext=(9.6, 0.5),
        fontsize=9,
        arrowprops={"arrowstyle": "-|>", "color": "black", "lw": 2.5},
    )
    ax.set_xlim(0.0, 15.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Distance from Galactic centre (kpc)")
    ax.set_ylabel(r"$dN/dA$ (arbitrary unit)")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _load_fig3_reference() -> tuple[list[float], list[float]] | None:
    """Read optional Fig. 3 raster points from reference/ (not required for cold runs)."""
    ref = Path(__file__).resolve().parent / "reference" / "fig3_raster_points.csv"
    if not ref.exists():
        return None
    energies, values = [], []
    with ref.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            energies.append(float(row["energy_gev"]))
            values.append(float(row["total_e3i_gev2_cm2_s_sr"]))
    return energies, values


def fig3_cluster_spectrum(res, summary, path: Path) -> None:
    """Fig. 3: propagated star-cluster spectra (8 elements + total), f = 5%, 50 PeV."""
    e = res["energy_gev"]
    fig, ax = plt.subplots(figsize=(9.3, 5.8))
    for name in LEGEND_ORDER:
        color, ls = STYLE[name]
        ax.plot(e, _positive(res["cluster_e3i"][NAMES.index(name)]), ls, color=color, label=name)
    ax.plot(
        e,
        _positive(res["cluster_total_e3i"]),
        color=TOTAL_COLOR,
        lw=2.8,
        label="Total (this work, Mode B)",
    )
    ref = _load_fig3_reference()
    if ref is not None:
        ref_e = np.asarray(ref[0], dtype=float)
        ref_v = np.asarray(ref[1], dtype=float)
        ax.errorbar(
            ref_e,
            ref_v,
            yerr=0.10 * ref_v,
            fmt="x",
            color="0.25",
            ms=8,
            mew=2.0,
            elinewidth=1.1,
            capsize=3.0,
            label="Bhadra+24 Fig. 3 total (raster ±10%)",
        )
        peak_ours = float(np.nanmax(res["cluster_total_e3i"]))
        peak_ref = float(np.max(ref_v))
        factor = peak_ref / peak_ours if peak_ours > 0 else np.nan
        ax.text(
            0.02,
            0.57,
            (
                "Comparison vs. Bhadra+24 Fig. 3\n"
                f"Peak amplitude: {factor:.1f}× below paper "
                f"({peak_ours:.1f} vs. ~{peak_ref:.0f})\n"
                "Deficit grows to 13–16× above 1 EeV\n"
                "Species normalization remains uncertain"
            ),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.6,
            bbox={
                "facecolor": "white",
                "alpha": 0.92,
                "edgecolor": "0.65",
                "boxstyle": "round,pad=0.35",
            },
        )
    _spectrum_axes(ax, (0.02, 1.0e3))
    ax.set_ylabel(E3I_LABEL, fontsize=14)
    ax.legend(loc="upper left", ncol=2, fontsize=10, framealpha=0.9)
    ax.set_title(
        f"Star clusters, f = {summary['f_cr']:g}, $p_{{\\max}}c$ = 50 PeV "
        "(exact azimuthal kernel vs. Bhadra+24 Fig. 3)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_diagnostics(res, summary, path: Path) -> None:
    """Diagnostics: (a) Eq. 4 kernel UV limit, (b) SNR + cluster synthesis, (c) Mode B vs A."""
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.4))
    e = res["energy_gev"]

    ax = axes[0]
    k = res["kernel_k"]
    limit = summary["printed_kernel_limit_2r_nu"]
    ax.loglog(k, np.abs(res["kernel_ks_printed"]), color="C3", label=r"printed $J_0[k(r-r')]$")
    ax.loglog(k, np.abs(res["kernel_ks_exact"]), color="C0", label=r"exact $J_0(kr)J_0(kr')$")
    ax.axhline(limit, color="0.3", ls="--", lw=1, label=rf"$2r\nu(r)$ = {limit:.5f} kpc$^{{-1}}$")
    lines = [
        f"$k_{{max}}$={km:g}: {val:.2f}"
        for km, val in zip(res["printed_k_max"], res["printed_to_exact_proton_1e7"])
    ]
    ax.text(
        0.03,
        0.04,
        "printed/exact proton N at 1e7 GeV\n" + "\n".join(lines),
        transform=ax.transAxes,
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.7"},
    )
    ax.set_xlabel(r"$k$ (kpc$^{-1}$)")
    ax.set_ylabel(r"$|k\,S(k)|$ (kpc$^{-1}$), $r$ = 8.5 kpc")
    ax.set_title("(a) Eq. (4) off-axis kernel: UV behaviour")
    ax.legend(loc="center left", fontsize=9)

    ax = axes[1]
    snr_total = res["snr_e3i"].sum(axis=0)
    cl_total = res["cluster_total_e3i"]
    ax.plot(e, _positive(snr_total), color=TOTAL_COLOR, lw=2, label="SNR (Thoudam+16 recon.)")
    ax.plot(e, _positive(cl_total), color=TOTAL_COLOR, lw=2, ls="--", label="Star clusters")
    ax.plot(e, _positive(snr_total + cl_total), color="blue", lw=2, label="Galactic total")
    _spectrum_axes(ax, (0.2, 2.0e3))
    ax.set_ylabel(E3I_LABEL, fontsize=11)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title(r"(b) Galactic SNR + clusters and $\langle\ln A\rangle$")
    twin = ax.twinx()
    gal_ln_a = np.where(snr_total + cl_total > 1.0e-3, res["ln_a_galactic"], np.nan)
    twin.plot(e, gal_ln_a, color="green", lw=1.6, label=r"$\langle\ln A\rangle$")
    twin.set_ylim(0.0, np.log(56.0))
    twin.set_ylabel(r"$\langle\ln A\rangle$ (Galactic)", color="green")
    twin.tick_params(axis="y", colors="green")

    ax = axes[2]
    for i, name in ((0, "Proton"), (2, "Carbon"), (7, "Iron")):
        color = STYLE[name][0]
        ax.plot(e, _positive(res["cluster_e3i"][i]), color=color, label=f"{name} (B)")
        ax.plot(e, _positive(res["cluster_mode_a_e3i"][i]), color=color, ls=":", label="(A)")
    ax.plot(e, _positive(cl_total), color=TOTAL_COLOR, lw=2.4, label="Total (B: number)")
    ax.plot(
        e,
        _positive(res["cluster_mode_a_e3i"].sum(axis=0)),
        color=TOTAL_COLOR,
        lw=2.4,
        ls=":",
        label="Total (A: energy)",
    )
    ax.plot(
        e,
        _positive(res["cluster_mode_m_e3i"].sum(axis=0)),
        color="0.25",
        lw=2.0,
        ls="-.",
        label=r"Total (M: $f_i/A_i$)",
    )
    _spectrum_axes(ax, (0.02, 1.0e3))
    ax.set_ylabel(E3I_LABEL, fontsize=11)
    ax.legend(loc="upper left", ncol=2, fontsize=8)
    ax.set_title(r"(c) Species weighting: B vs A vs $f_i/A_i$")

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def make_figures(out_dir: Path) -> None:
    """Draw all three figures from ``out_dir/results.npz`` and ``out_dir/summary.json``."""
    plt.switch_backend("Agg")
    out_dir = Path(out_dir)
    with np.load(out_dir / "results.npz") as data:
        res = {key: data[key] for key in data.files}
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    fig2_distribution(res, out_dir / "fig2_cluster_distribution.png")
    fig3_cluster_spectrum(res, summary, out_dir / "fig3_cluster_spectrum.png")
    fig_diagnostics(res, summary, out_dir / "fig_diagnostics.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Redraw figures from saved outputs.")
    add_output_argument(parser)
    make_figures(output_directory(parser, __file__, parser.parse_args().out))
