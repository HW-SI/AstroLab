"""Generate publication-quality figures for Cristofari, Blasi & Caprioli (2021).

Reads cold-run numerical outputs from `outputs/results.npz` and overlays
lossless vector-extracted published curves from `reference/*.csv`.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

SCRIPT_DIR = Path(__file__).resolve().parent
REF_DIR = SCRIPT_DIR / "reference"


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.4,
            "axes.labelsize": 9.6,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
            "legend.fontsize": 7.5,
            "axes.grid": True,
            "grid.alpha": 0.24,
            "grid.linestyle": "--",
            "figure.dpi": 200,
        }
    )


def _load_segments(
    path: Path, key_cols: tuple[str, ...], x_col: str, y_col: str
) -> dict[tuple[str, ...], list[tuple[np.ndarray, np.ndarray]]]:
    seg_map: dict[tuple[str, ...], dict[int, list[tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = tuple(row[c] for c in key_cols)
            seg_id = int(row.get("segment", 0))
            seg_map[key][seg_id].append((float(row[x_col]), float(row[y_col])))
    out: dict[tuple[str, ...], list[tuple[np.ndarray, np.ndarray]]] = {}
    for k, sm in seg_map.items():
        segs = []
        for sid in sorted(sm):
            pts = sm[sid]
            segs.append(
                (
                    np.array([p[0] for p in pts], dtype=np.float64),
                    np.array([p[1] for p in pts], dtype=np.float64),
                )
            )
        out[k] = segs
    return out


def _align_scale(
    p_mc: np.ndarray,
    mod_y: np.ndarray,
    ref_segs: list[tuple[np.ndarray, np.ndarray]],
    p_anchor: float = 50.0,
) -> float:
    rx = np.concatenate([s[0] for s in ref_segs])
    ry = np.concatenate([s[1] for s in ref_segs])
    order = np.argsort(rx)
    rx, ry = rx[order], ry[order]
    m_a = float(
        np.interp(math.log10(p_anchor), np.log10(p_mc), np.log10(np.maximum(mod_y, 1e-300)))
    )
    r_a = float(np.interp(math.log10(p_anchor), np.log10(rx), np.log10(np.maximum(ry, 1e-300))))
    return 10.0 ** (r_a - m_a)


def _median_dex(
    p_mc: np.ndarray,
    mod_y: np.ndarray,
    scale: float,
    ref_segs: list[tuple[np.ndarray, np.ndarray]],
    p_lo: float,
    p_hi: float,
    n_pts: int = 60,
) -> float:
    rx = np.concatenate([s[0] for s in ref_segs])
    ry = np.concatenate([s[1] for s in ref_segs])
    order = np.argsort(rx)
    rx, ry = rx[order], ry[order]
    x_lo = max(p_lo, float(rx[0]))
    x_hi = min(p_hi, float(rx[-1]))
    x_grid = np.geomspace(x_lo, x_hi, n_pts)
    r_grid = np.power(10.0, np.interp(np.log10(x_grid), np.log10(rx), np.log10(ry)))
    m_grid = np.power(
        10.0,
        np.interp(np.log10(x_grid), np.log10(p_mc), np.log10(np.maximum(mod_y * scale, 1e-300))),
    )
    return float(np.median(np.abs(np.log10(m_grid / r_grid))))


def plot_fig1_bfield_and_dynamics(data: np.lib.npyio.NpzFile, out_dir: Path) -> None:
    """Figure 1: Downstream magnetization (Vink 2012) & SNR shock/B2/p_max evolution."""
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), constrained_layout=True)

    # Panel A: Vink (2012) downstream magnetization vs v_sh + lossless Fig. 1 model overlay
    ax = axes[0, 0]
    v = data["vink_v_km_s"]
    ref_vink = _load_segments(
        REF_DIR / "fig1_vink_models.csv", ("model",), "v_sh_km_s", "b2_over_8pi_rho_erg_g"
    )
    ax.loglog(
        v,
        data["vink_q2_bell4_fig1"],
        color="#c53030",
        ls=":",
        lw=2.1,
        label=r"Bell $\alpha=4.0$ ($I=14$, Fig. 1)",
    )
    ax.loglog(
        v,
        data["vink_q2_bell4_exact"],
        color="#f56565",
        ls="-",
        lw=1.15,
        alpha=0.85,
        label=r"Bell $\alpha=4.0$ (exact $I(v_{\rm sh})$)",
    )
    ax.loglog(
        v,
        data["vink_q2_bell43_fig1"],
        color="#9b2c2c",
        ls="-",
        lw=2.0,
        label=r"Bell $\alpha=4.3$ ($I=20/3$, Fig. 1)",
    )
    ax.loglog(
        v,
        data["vink_q2_bell43_exact"],
        color="#ed8936",
        ls="--",
        lw=1.45,
        alpha=0.90,
        label=r"Bell $\alpha=4.3$ (exact $I < 4.47$)",
    )
    ax.loglog(
        v,
        data["vink_q2_modified"],
        color="#2f855a",
        ls="--",
        lw=2.1,
        label=r"Modified resonant ($\propto v_{\rm sh}^2$)",
    )
    ax.loglog(
        v,
        data["vink_q2_resonant_fig1"],
        color="#6b46c1",
        ls="-.",
        lw=1.9,
        label=r"Resonant ($\propto v_{\rm sh}$, Fig. 1)",
    )
    # Overlay lossless vector-extracted Fig. 1 model curves as subtle black markers
    for idx_m, mkey in enumerate(
        ("bell_alpha_4.0", "bell_alpha_4.3", "modified_resonant", "resonant")
    ):
        for s_i, (rx, ry) in enumerate(ref_vink[(mkey,)]):
            step = max(1, rx.size // 9)
            ax.loglog(
                rx[::step],
                ry[::step],
                linestyle="none",
                marker="x",
                ms=4.2,
                mew=1.0,
                color="black",
                alpha=0.72,
                label="Published Fig. 1 curves" if (idx_m == 0 and s_i == 0) else None,
            )

    # Overlay Vink (2012) data points with bidirectional error bars
    v_d, v_lo, v_hi, q_d, q_lo, q_hi = [], [], [], [], [], []
    with (REF_DIR / "fig1_vink_data.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            vc, qc = float(row["v_sh_km_s"]), float(row["b2_over_8pi_rho_erg_g"])
            v_d.append(vc)
            v_lo.append(vc - float(row["v_sh_lo_km_s"]))
            v_hi.append(float(row["v_sh_hi_km_s"]) - vc)
            q_d.append(qc)
            q_lo.append(qc - float(row["q_lo_erg_g"]))
            q_hi.append(float(row["q_hi_erg_g"]) - qc)
    ax.errorbar(
        v_d,
        q_d,
        xerr=[v_lo, v_hi],
        yerr=[q_lo, q_hi],
        fmt="o",
        color="#1d4ed8",
        ms=5.0,
        ecolor="#1d4ed8",
        elinewidth=1.2,
        capsize=2.5,
        label="Vink (2012) SNRs (Fig. 1)",
        zorder=5,
    )
    ax.set_xlim(1e3, 5e4)
    ax.set_ylim(1e13, 4e17)
    ax.set_xlabel(r"Shock velocity $v_{\rm sh}$ ($\mathrm{km\,s^{-1}}$)")
    ax.set_ylabel(r"$B_2^2 / (8\pi\rho)$ ($\mathrm{erg\,g^{-1}}$)")
    ax.set_title("(a) Downstream Magnetization vs. Vink (2012) & Fig. 1")
    ax.legend(loc="upper left", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Shock radius & velocity evolution across Type Ia, II, II*
    ax = axes[0, 1]
    ax2 = ax.twinx()
    colors = {"ia": "#1d4ed8", "ii": "#2f855a", "iistar": "#c53030"}
    labels = {
        "ia": "Type Ia (ISM)",
        "ii": "Type II (RSG wind+bubble)",
        "iistar": "Type II* (dense wind)",
    }
    for tag in ("ia", "ii", "iistar"):
        t_yr = data[f"traj_{tag}_t_yr"]
        ax.loglog(t_yr, data[f"traj_{tag}_r_pc"], color=colors[tag], lw=2.0)
        ax2.loglog(
            t_yr, data[f"traj_{tag}_v_km_s"], color=colors[tag], ls="--", lw=1.45, alpha=0.85
        )
    ax.set_xlim(10.0, 2.5e4)
    ax.set_ylim(0.05, 180.0)
    ax2.set_ylim(80.0, 1.5e5)
    ax.set_xlabel("Remnant age $t$ (yr)")
    ax.set_ylabel(r"Shock radius $R_{\rm sh}$ (pc) — solid")
    ax2.set_ylabel(r"Shock speed $v_{\rm sh}$ ($\mathrm{km\,s^{-1}}$) — dashed")
    ax.set_title("(b) SNR Shock Kinematics (Type Ia, II, II*)")
    handles_b = [
        Line2D([0], [0], color=colors[t], lw=2.0, label=labels[t]) for t in ("ia", "ii", "iistar")
    ] + [
        Line2D([0], [0], color="black", lw=1.8, ls="-", label=r"Solid: $R_{\rm sh}$ (left)"),
        Line2D([0], [0], color="black", lw=1.4, ls="--", label=r"Dashed: $v_{\rm sh}$ (right)"),
    ]
    ax.legend(
        handles=handles_b,
        loc="upper left",
        fontsize=7.2,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
    )

    # Panel C: Maximum proton & electron momentum evolution p_max(t) with CSM transition markers
    ax = axes[1, 0]
    for tag in ("ia", "ii", "iistar"):
        t_yr = data[f"traj_{tag}_t_yr"]
        ax.loglog(
            t_yr,
            data[f"{tag}_a40_bell_p_max_p_mc"],
            color=colors[tag],
            lw=2.0,
            label=f"{labels[tag]} $p_{{\\max,p}}$",
        )
        ax.loglog(
            t_yr,
            data[f"{tag}_a40_bell_p_max_e_mc"],
            color=colors[tag],
            ls=":",
            lw=1.8,
            label=f"{labels[tag]} $p_{{\\max,e}}$",
        )
    # Mark Type II* wind->bubble (r_1) and bubble->ISM (r_b) crossings explicitly
    t_iistar = data["traj_iistar_t_yr"]
    r_iistar = data["traj_iistar_r_pc"]
    t_r1_s = float(np.interp(float(data["iistar_r1_pc"]), r_iistar, t_iistar))
    t_rb_s = float(np.interp(float(data["ii_rb_pc"]), r_iistar, t_iistar))
    ax.axvline(t_r1_s, color="#c53030", ls="--", lw=0.9, alpha=0.55)
    ax.axvline(t_rb_s, color="#c53030", ls="-.", lw=0.9, alpha=0.55)
    ax.text(
        t_r1_s * 1.07,
        4.2e6,
        r"II* $r_1$",
        color="#9b2c2c",
        fontsize=7.3,
        va="top",
        ha="left",
    )
    ax.text(
        t_rb_s * 1.07,
        4.2e6,
        r"II* $r_b$",
        color="#9b2c2c",
        fontsize=7.3,
        va="top",
        ha="left",
    )
    ax.axhline(
        1.0e6,
        color="black",
        ls="-.",
        lw=1.0,
        alpha=0.55,
        label=r"Knee scale ($\sim 1\,\mathrm{PeV}$)",
    )
    ax.set_xlim(10.0, 2.5e4)
    ax.set_ylim(5.0e2, 8.0e6)
    ax.set_xlabel("Remnant age $t$ (yr)")
    ax.set_ylabel(r"Maximum momentum $p_{\max} / (m_p c)$")
    ax.set_title(r"(c) Proton vs. Electron Maximum Momentum ($\alpha=4.0$, Bell)")
    ax.legend(
        ncol=2, loc="lower left", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.92
    )

    # Panel D: Type Ia downstream B_2(t) across all 3 amplification prescriptions
    ax = axes[1, 1]
    t_80 = data["traj_ia_80_t_yr"]
    ax.loglog(
        t_80,
        data["fig5_80_bell_b2_g"] * 1e6,
        color="#d97706",
        lw=2.1,
        label="Bell NRI + compressed floor",
    )
    ax.loglog(
        t_80,
        data["fig5_80_bell_res_b2_g"] * 1e6,
        color="#6b46c1",
        ls="-.",
        lw=1.9,
        label="Bell + Resonant (Eq. 9)",
    )
    ax.loglog(
        t_80,
        data["fig5_80_mod_b2_g"] * 1e6,
        color="#2f855a",
        ls="--",
        lw=2.1,
        label=r"Modified resonant (Eq. 10, $\propto v_{\rm sh}$)",
    )
    ax.axhline(
        math.sqrt(11.0) * 3.0,
        color="#4a5568",
        ls=":",
        lw=1.3,
        label=r"Compressed ISM $\sqrt{11} B_0 \approx 10\,\mu\mathrm{G}$",
    )
    ax.axvline(
        float(data["traj_ia_t_rad_kyr"]) * 1e3,
        color="#c53030",
        ls=":",
        lw=1.3,
        label=rf"$t_{{\rm rad}} = {data['traj_ia_t_rad_kyr']:.1f}\,\mathrm{{kyr}}$",
    )
    ax.set_xlim(10.0, 8.0e4)
    ax.set_ylim(5.0, 8.0e2)
    ax.set_xlabel("Remnant age $t$ (yr)")
    ax.set_ylabel(r"Downstream magnetic field $B_2$ ($\mu\mathrm{G}$)")
    ax.set_title(r"(d) Type Ia Late-Time Downstream $B_2(t)$ ($\alpha=4.3$)")
    ax.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(
        "SNR Magnetic Field Amplification, Shock Kinematics & Maximum Momentum Evolution",
        fontsize=12.4,
        fontweight="bold",
    )
    fig.savefig(out_dir / "fig1_magnetic_field_and_shock_dynamics.png", dpi=200)
    plt.close(fig)


def _plot_species_grid(
    data: np.lib.npyio.NpzFile,
    out_dir: Path,
    *,
    species: str,
    ref_csv: Path,
    fig_name: str,
    suptitle: str,
) -> None:
    """Shared 2x3 (spectrum + local slope) plot for Fig. 2 protons and Fig. 3 electrons."""
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(14.6, 8.7),
        gridspec_kw={"height_ratios": [1.85, 1.0]},
        constrained_layout=True,
    )
    p_mc = data["p_mc"]
    ref = _load_segments(ref_csv, ("sn_type", "alpha", "panel", "component"), "p_mc", "y_val")

    specs = (
        [
            ("Ia", "ia", "Type Ia", (20.0, 1e6), (3e3, 5e7), (3.8, 5.5)),
            ("II", "ii", "Type II", (20.0, 1e6), (3e4, 5e8), (3.8, 5.5)),
            ("IIstar", "iistar", "Type II*", (20.0, 3e7), (1e4, 1e8), (3.8, 6.5)),
        ]
        if species == "p"
        else [
            ("Ia", "ia", "Type Ia", (20.0, 1e6), (0.2, 5e3), (3.8, 5.5)),
            ("II", "ii", "Type II", (20.0, 1e6), (0.2, 5e4), (3.8, 5.5)),
            ("IIstar", "iistar", "Type II*", (20.0, 1e6), (0.2, 5e4), (3.8, 5.5)),
        ]
    )

    comp_styles = (
        [
            ("acc", "#1d4ed8", "-.", "No-loss acc"),
            ("loss", "#c53030", "--", "Downstream loss"),
            ("esc", "#2f855a", ":", "Upstream esc"),
            ("tot", "#dd6b20", "-", "Total (loss + esc)"),
        ]
        if species == "p"
        else [
            ("acc", "#4a5568", "-.", "No-loss acc"),
            ("loss", "#6b46c1", "-", "Downstream loss"),
            ("esc", "#2f855a", ":", "Upstream esc"),
            ("tot", "#dd6b20", "--", "Total (loss + esc)"),
        ]
    )

    for col_i, (sn_csv, sn_npz, title, xlim, ylim_top, ylim_bot) in enumerate(specs):
        ax_top = axes[0, col_i]
        ax_bot = axes[1, col_i]
        res_lines: list[str] = []

        for alpha_csv, alpha_npz, lw_mod, alpha_lbl in [
            ("4.0", "40", 2.0, r"$\alpha=4$"),
            ("4.3", "43", 1.1, r"$\alpha=4.3$"),
        ]:
            pref = f"{sn_npz}_a{alpha_npz}_bell"
            tot_key = (sn_csv, alpha_csv, "spectrum", "tot")
            scale = _align_scale(p_mc, data[f"{pref}_p4_n_{species}_tot"], ref[tot_key], 50.0)
            p_hi_res = (
                0.7 * float(max(s[0][-1] for s in ref[tot_key])) if species == "p" else 1000.0
            )
            med_dex = _median_dex(
                p_mc, data[f"{pref}_p4_n_{species}_tot"], scale, ref[tot_key], 30.0, p_hi_res
            )
            if species == "p":
                rx_all = np.concatenate([s[0] for s in ref[tot_key]])
                ry_all = np.concatenate([s[1] for s in ref[tot_key]])
                m_all = np.power(
                    10.0,
                    np.interp(
                        np.log10(rx_all),
                        np.log10(p_mc),
                        np.log10(np.maximum(data[f"{pref}_p4_n_p_tot"] * scale, 1e-300)),
                    ),
                )
                raw_dex = float(np.median(np.abs(np.log10(m_all / ry_all))))
                res_lines.append(rf"$\alpha={alpha_csv}$: {med_dex:.3f} (raw {raw_dex:.3f}) dex")
            else:
                res_lines.append(rf"$\alpha={alpha_csv}$: {med_dex:.3f} dex")

            tot_valid = data[f"{pref}_q_{species}_tot_valid"] > 0.5
            for comp, col, ls, clbl in comp_styles:
                y_mod = data[f"{pref}_p4_n_{species}_{comp}"] * scale
                y_plot = np.where(y_mod > 0.1 * ylim_top[0], y_mod, np.nan)
                lbl = f"{clbl}" if alpha_csv == "4.0" else None
                ax_top.loglog(p_mc, y_plot, color=col, ls=ls, lw=lw_mod, label=lbl)

                q_mod = data[f"{pref}_q_{species}_{comp}"]
                if comp == "tot":
                    m_q = tot_valid & (y_mod > ylim_top[0]) & (q_mod > 0.5) & (q_mod < 12.0)
                else:
                    m_q = (y_mod > ylim_top[0]) & (q_mod > 0.5) & (q_mod < 12.0)
                q_plot = np.where(m_q, q_mod, np.nan)
                ax_bot.semilogx(p_mc, q_plot, color=col, ls=ls, lw=lw_mod)

            # Overlay published total curve in black dashed/dotted for direct visual comparison
            ref_lbl = f"Pub. Fig. {'2' if species == 'p' else '3'} tot ({alpha_lbl})"
            for s_idx, (rx, ry) in enumerate(ref[tot_key]):
                ax_top.loglog(
                    rx,
                    ry,
                    color="black",
                    ls="--" if alpha_csv == "4.0" else ":",
                    lw=1.25 if alpha_csv == "4.0" else 1.0,
                    alpha=0.80,
                    label=ref_lbl if s_idx == 0 else None,
                )
            ref_q_key = (sn_csv, alpha_csv, "slope", "tot")
            if ref_q_key in ref:
                for rx, ry in ref[ref_q_key]:
                    ax_bot.semilogx(
                        rx,
                        ry,
                        color="black",
                        ls="--" if alpha_csv == "4.0" else ":",
                        lw=1.1,
                        alpha=0.75,
                    )

        ax_top.set_xlim(*xlim)
        ax_top.set_ylim(*ylim_top)
        ax_top.set_title(f"({'abc'[col_i]}) {title}")
        band_txt = r"30–0.7$p_{\rm ref,max}$" if species == "p" else r"30–1000 $m_p c$"
        ax_top.text(
            0.03,
            0.04,
            f"Med. residual ({band_txt}):\n" + "\n".join(res_lines),
            transform=ax_top.transAxes,
            fontsize=7.0,
            va="bottom",
            ha="left",
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": "white",
                "alpha": 0.88,
                "ec": "#cbd5e0",
            },
        )
        if col_i == 0:
            ax_top.set_ylabel(r"$p^4 N(p)$ (arb. units, aligned at $50\,m_p c$)")
            handles, lbls = ax_top.get_legend_handles_labels()
            handles.extend(
                [
                    Line2D([0], [0], color="#4a5568", lw=2.0, label=r"Thick: $\alpha=4.0$"),
                    Line2D([0], [0], color="#4a5568", lw=1.1, label=r"Thin: $\alpha=4.3$"),
                ]
            )
            lbls.extend([r"Thick: $\alpha=4.0$", r"Thin: $\alpha=4.3$"])
            ax_top.legend(
                handles,
                lbls,
                loc="upper right",
                fontsize=6.8,
                frameon=True,
                facecolor="white",
                framealpha=0.92,
            )
        ax_bot.set_xlim(*xlim)
        ax_bot.set_ylim(*ylim_bot)
        ax_bot.set_xlabel(r"Momentum $p / (m_p c)$")
        if col_i == 0:
            ax_bot.set_ylabel(r"Local slope $q(p)$")

    fig.suptitle(suptitle, fontsize=12.4, fontweight="bold")
    fig.savefig(out_dir / fig_name, dpi=200)
    plt.close(fig)


def plot_fig4_slope_diff_and_late_time(data: np.lib.npyio.NpzFile, out_dir: Path) -> None:
    """Figure 4: Proton-electron slope difference Delta q(p) & Fig. 5 late-time sensitivity."""
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), constrained_layout=True)
    p_mc = data["p_mc"]
    ref4 = _load_segments(
        REF_DIR / "fig4_slope_difference.csv", ("sn_type", "alpha", "model"), "p_mc", "delta_q"
    )
    ref5 = _load_segments(
        REF_DIR / "fig5_electrons_late_time.csv",
        ("duration_kyr", "model", "panel"),
        "p_mc",
        "y_val",
    )

    diff_panels = [
        (axes[0, 0], "Ia", "ia", "(a) Type Ia: $\\Delta q = q_e - q_p$", (6.31, 3e4), (-0.4, 1.0)),
        (axes[0, 1], "II", "ii", "(b) Type II: $\\Delta q = q_e - q_p$", (6.31, 3e4), (-0.4, 1.0)),
        (
            axes[1, 0],
            "IIstar",
            "iistar",
            "(c) Type II*: $\\Delta q = q_e - q_p$",
            (6.31, 4e4),
            (-0.2, 0.8),
        ),
    ]

    for ax, sn_csv, sn_npz, title, xlim, ylim in diff_panels:
        for a_csv, a_npz, lw_m in [("4.0", "40", 2.1), ("4.3", "43", 1.15)]:
            for bm_csv, bm_npz, col, ls, mlbl in [
                ("bell", "bell", "#1d4ed8", "-", "Bell NRI"),
                ("modified_resonant", "mod", "#c53030", "--", "Modified res. (Eq. 10)"),
            ]:
                dq = data[f"{sn_npz}_a{a_npz}_{bm_npz}_delta_q"]
                dq_ok = data[f"{sn_npz}_a{a_npz}_{bm_npz}_delta_q_valid"] > 0.5
                e_tot = data[f"{sn_npz}_a{a_npz}_{bm_npz}_p4_n_e_tot"]
                m_ok = (
                    dq_ok & (p_mc >= xlim[0]) & (p_mc <= xlim[1]) & (e_tot > 1e-6 * np.max(e_tot))
                )
                dq_plot = np.where(m_ok, dq, np.nan)
                lbl = f"{mlbl}" if a_csv == "4.0" else None
                ax.semilogx(p_mc, dq_plot, color=col, ls=ls, lw=lw_m, label=lbl)
                for s_i, (rx, ry) in enumerate(ref4[(sn_csv, a_csv, bm_csv)]):
                    ax.semilogx(
                        rx,
                        ry,
                        color=col,
                        ls=":" if bm_csv == "modified_resonant" else "-.",
                        lw=1.2 if a_csv == "4.0" else 0.8,
                        alpha=0.68,
                        label=f"Pub. Fig. 4 {mlbl}" if (a_csv == "4.0" and s_i == 0) else None,
                    )
        if sn_npz == "ia":
            dq_fi = data["sens_ia_fi_mod_a40_delta_q"]
            dq_fi_ok = data["sens_ia_fi_mod_a40_delta_q_valid"] > 0.5
            e_fi = data["sens_ia_fi_mod_a40_p4_n_e_tot"]
            m_fi = dq_fi_ok & (p_mc >= xlim[0]) & (p_mc <= xlim[1]) & (e_fi > 1e-6 * np.max(e_fi))
            ax.semilogx(
                p_mc,
                np.where(m_fi, dq_fi, np.nan),
                color="#dd6b20",
                ls="-.",
                lw=1.6,
                label=r"Mod. res. (frozen $B_2(t)$)",
            )
        ax.axhline(0.0, color="black", lw=0.8, alpha=0.5)
        ax.axvline(100.0, color="#4a5568", ls=":", lw=0.9, alpha=0.55)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel(r"Momentum $p / (m_p c)$")
        ax.set_ylabel(r"Slope difference $\Delta q = q_e - q_p$")
        ax.set_title(title)
        handles, lbls = ax.get_legend_handles_labels()
        handles.extend(
            [
                Line2D([0], [0], color="#4a5568", lw=2.1, label=r"Thick: $\alpha=4.0$"),
                Line2D([0], [0], color="#4a5568", lw=1.15, label=r"Thin: $\alpha=4.3$"),
            ]
        )
        lbls.extend([r"Thick: $\alpha=4.0$", r"Thin: $\alpha=4.3$"])
        ax.legend(
            handles,
            lbls,
            loc="upper left",
            fontsize=6.7,
            frameon=True,
            facecolor="white",
            framealpha=0.92,
        )

    # Panel D: Fig. 5 Type Ia (alpha=4.3) late-time 20 kyr vs 80 kyr + ALL 6 published overlays
    ax = axes[1, 1]
    scale20 = _align_scale(
        p_mc, data["ia_a43_bell_p4_n_e_tot"], ref5[("20", "bell", "spectrum")], 50.0
    )
    scale80 = _align_scale(
        p_mc, data["fig5_80_bell_p4_n_e_tot"], ref5[("80", "bell", "spectrum")], 50.0
    )

    f5_curves = [
        ("ia_a43_bell_p4_n_e_tot", scale20, "#dd6b20", "-", 2.2, "Bell (20 kyr)"),
        ("fig5_20_bell_res_p4_n_e_tot", scale20, "#6b46c1", "-.", 2.2, "Bell + Res. (20 kyr)"),
        ("ia_a43_mod_p4_n_e_tot", scale20, "#2f855a", "--", 2.2, "Modified res. (20 kyr)"),
        ("fig5_80_bell_p4_n_e_tot", scale80, "#dd6b20", "-", 1.1, "Bell (80 kyr)"),
        ("fig5_80_bell_res_p4_n_e_tot", scale80, "#6b46c1", "-.", 1.1, "Bell + Res. (80 kyr)"),
        ("fig5_80_mod_p4_n_e_tot", scale80, "#2f855a", "--", 1.1, "Modified res. (80 kyr)"),
    ]
    for key, sc, col, ls, lw, lbl in f5_curves:
        y = data[key] * sc
        m = (p_mc >= 20.0) & (p_mc <= 1e5) & (y > 0.05)
        ax.loglog(p_mc, np.where(m, y, np.nan), color=col, ls=ls, lw=lw, label=lbl)

    # Overlay all 6 published Fig. 5 curves (20 kyr = open circles, 80 kyr = x markers)
    for dur, mkr in [("20", "o"), ("80", "x")]:
        for bm_csv, col in [
            ("bell", "#dd6b20"),
            ("bell_plus_resonant", "#6b46c1"),
            ("modified_resonant", "#2f855a"),
        ]:
            for rx, ry in ref5[(dur, bm_csv, "spectrum")]:
                step = max(1, rx.size // 12)
                ax.loglog(
                    rx[::step],
                    ry[::step],
                    linestyle="none",
                    marker=mkr,
                    ms=3.3 if mkr == "o" else 3.8,
                    mfc="none" if mkr == "o" else col,
                    mec=col,
                    color=col,
                    mew=1.0,
                    alpha=0.82,
                )

    ax.set_xlim(20.0, 1e5)
    ax.set_ylim(0.2, 500.0)
    ax.set_xlabel(r"Momentum $p / (m_p c)$")
    ax.set_ylabel(r"$p^4 N_e(p)$ (arb. units, shared Bell $50\,m_p c$ norm.)")
    ax.set_title(r"(d) Type Ia ($\alpha=4.3$) Late-Time Electron Cooling: 20 vs. 80 kyr")
    # Compute shared-Bell and shape-only [30, 200] m_p c residuals matching verify.py V10 (40 pts)
    r_b20 = _median_dex(
        p_mc,
        data["ia_a43_bell_p4_n_e_tot"],
        scale20,
        ref5[("20", "bell", "spectrum")],
        30.0,
        200.0,
        n_pts=40,
    )
    r_br20 = _median_dex(
        p_mc,
        data["fig5_20_bell_res_p4_n_e_tot"],
        scale20,
        ref5[("20", "bell_plus_resonant", "spectrum")],
        30.0,
        200.0,
        n_pts=40,
    )
    r_m20_sh = _median_dex(
        p_mc,
        data["ia_a43_mod_p4_n_e_tot"],
        scale20,
        ref5[("20", "modified_resonant", "spectrum")],
        30.0,
        200.0,
        n_pts=40,
    )
    sc_m20_ind = _align_scale(
        p_mc, data["ia_a43_mod_p4_n_e_tot"], ref5[("20", "modified_resonant", "spectrum")], 50.0
    )
    r_m20_ind = _median_dex(
        p_mc,
        data["ia_a43_mod_p4_n_e_tot"],
        sc_m20_ind,
        ref5[("20", "modified_resonant", "spectrum")],
        30.0,
        200.0,
        n_pts=40,
    )
    ax.text(
        0.025,
        0.035,
        "20 kyr med. res. (30–200 $m_p c$):\n"
        f"Shared norm — Bell: {r_b20:.3f}, B+R: {r_br20:.3f}, Mod: {r_m20_sh:.3f} dex\n"
        f"Shape-only (50 $m_p c$ align) — Mod: {r_m20_ind:.3f} dex",
        transform=ax.transAxes,
        fontsize=6.5,
        va="bottom",
        ha="left",
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": "white",
            "alpha": 0.90,
            "ec": "#cbd5e0",
        },
    )
    handles_d, lbls_d = ax.get_legend_handles_labels()
    handles_d.extend(
        [
            Line2D(
                [0],
                [0],
                color="black",
                ls="none",
                marker="o",
                ms=3.8,
                mfc="none",
                mec="black",
                mew=1.0,
                label="Pub. Fig. 5 (20 kyr)",
            ),
            Line2D(
                [0],
                [0],
                color="black",
                ls="none",
                marker="x",
                ms=4.2,
                mew=1.0,
                label="Pub. Fig. 5 (80 kyr)",
            ),
        ]
    )
    lbls_d.extend(["Pub. Fig. 5 (20 kyr)", "Pub. Fig. 5 (80 kyr)"])
    ax.legend(
        handles_d,
        lbls_d,
        ncol=2,
        loc="upper right",
        fontsize=6.6,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
    )

    fig.suptitle(
        "Proton-Electron Spectral Slope Difference & Late-Time Magnetic-Field Sensitivity",
        fontsize=12.4,
        fontweight="bold",
    )
    fig.savefig(out_dir / "fig4_slope_difference_and_late_time_sensitivity.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=SCRIPT_DIR / "outputs",
        help="Directory containing results.npz and receiving PNGs.",
    )
    args = parser.parse_args()
    out_dir = args.out.resolve()
    data = np.load(out_dir / "results.npz")
    _set_style()
    plot_fig1_bfield_and_dynamics(data, out_dir)
    _plot_species_grid(
        data,
        out_dir,
        species="p",
        ref_csv=REF_DIR / "fig2_protons_spectra.csv",
        fig_name="fig2_cumulative_proton_spectra.png",
        suptitle=(
            r"Cumulative SNR Proton Spectra $p^4 N_p(p)$ & Local Slopes $q_p(p)$ "
            "vs. Published Fig. 2"
        ),
    )
    _plot_species_grid(
        data,
        out_dir,
        species="e",
        ref_csv=REF_DIR / "fig3_electrons_spectra.csv",
        fig_name="fig3_cumulative_electron_spectra.png",
        suptitle=(
            r"Cumulative SNR Electron Spectra $p^4 N_e(p)$ & Local Slopes $q_e(p)$ "
            "(Bell NRI) vs. Published Fig. 3"
        ),
    )
    plot_fig4_slope_diff_and_late_time(data, out_dir)
    for fn in sorted(out_dir.glob("fig*.png")):
        print(fn)


if __name__ == "__main__":
    main()
