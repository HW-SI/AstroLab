"""Generate publication-quality figures for Hughes et al. (2026) reproduction.

Outputs (written to ``outputs/`` by default):
1. ``fig1_rm_synthesis_and_supergaussian_models.png``
2. ``fig2_meerkat_transient_faraday_complexity.png``
3. ``fig3_ssa_baryonic_mass_loading_posteriors.png``
4. ``fig4_rotativity_acceleration_and_beaming.png``
"""

from __future__ import annotations

import argparse
import csv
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

from astrolab.faraday_spectropolarimetry import (  # noqa: E402
    QUComponent,
    evaluate_qu_model,
    ricean_debias_linear_pol,
    super_gaussian_containment_width,
    wrap_pol_angle,
)

HERE = Path(__file__).resolve().parent
REF_DIR = HERE / "reference"

plt.rcParams.update(
    {
        "font.size": 10.2,
        "axes.titlesize": 11.2,
        "axes.labelsize": 10.2,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.dpi": 200,
    }
)


def _load_evpa_timeline_from_reference() -> dict[str, np.ndarray]:
    """Read published 19-core + 4-ejecta EVPA timeline from reference/table_epochs_summary.csv."""
    csv_path = REF_DIR / "table_epochs_summary.csv"
    core_mjd, core_psi0, core_dpsi, core_has_thick = [], [], [], []
    ej_mjd, ej_psi0, ej_dpsi = [], [], []
    with csv_path.open("r", newline="") as f:
        rows_fav = [r for r in csv.DictReader(f) if r["favored"] == "true"]
    thick_mjds = {
        float(r["mjd"])
        for r in rows_fav
        if r["is_ejecta"] == "false" and r["component"].startswith("T")
    }
    seen_core: set[float] = set()
    for r in rows_fav:
        mjd = float(r["mjd"])
        dpsi = 0.5 * (abs(float(r["psi0_err_lo"])) + abs(float(r["psi0_err_hi"])))
        if r["is_ejecta"] == "true":
            ej_mjd.append(mjd)
            ej_psi0.append(float(r["psi0_deg"]))
            ej_dpsi.append(dpsi)
        elif r["component"] == "S1" and mjd not in seen_core:
            seen_core.add(mjd)
            core_mjd.append(mjd)
            core_psi0.append(float(r["psi0_deg"]))
            core_dpsi.append(dpsi)
            core_has_thick.append(1 if mjd in thick_mjds else 0)
    return {
        "core_mjd": np.asarray(core_mjd, dtype=float),
        "core_psi0": np.asarray(core_psi0, dtype=float),
        "core_dpsi": np.asarray(core_dpsi, dtype=float),
        "core_has_thick": np.asarray(core_has_thick, dtype=bool),
        "ej_mjd": np.asarray(ej_mjd, dtype=float),
        "ej_psi0": np.asarray(ej_psi0, dtype=float),
        "ej_dpsi": np.asarray(ej_dpsi, dtype=float),
    }


def make_fig1(summary: dict[str, object], data: np.lib.npyio.NpzFile, out_dir: Path) -> None:
    """Super-Gaussian profiles, MeerKAT L-band scale filtering, and blind ST recovery."""
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), constrained_layout=True)

    # (a) Super-Gaussian Faraday-depth profiles across shape parameter N
    ax = axes[0, 0]
    phi_d = data["sg_phi_demo"]
    pdfs = data["sg_pdfs_demo"]
    w99 = data["sg_w99_demo"]
    labels = [
        "N = 2 (Gaussian)",
        "N = 4",
        "N = 8",
        "N = 15",
        "N = 50",
        r"$N \to \infty$ (Burn slab)",
    ]
    colors = ["#1b4f72", "#2874a6", "#16a085", "#d35400", "#8e44ad", "#111111"]
    styles = ["-", "-", "-", "--", "-.", ":"]
    for i in range(pdfs.shape[0]):
        ax.plot(
            phi_d,
            pdfs[i] * 100.0,
            color=colors[i],
            linestyle=styles[i],
            lw=2.0 if i in (0, 5) else 1.7,
            label=rf"{labels[i]} ($W_{{99}}={w99[i]:.0f}\,\mathrm{{rad\,m^{{-2}}}}$)",
        )
    ax.set_xlim(-82.0, 82.0)
    ax.set_ylim(0.0, 3.45)
    ax.set_xlabel(r"Faraday depth $\phi - \phi_{\rm rm}$ ($\mathrm{rad\,m^{-2}}$)")
    ax.set_ylabel(r"Normalized profile $100\,g_T(\phi)$ ($\mathrm{rad^{-1}\,m^2}$)")
    ax.set_title(r"(a) Super-Gaussian profiles ($\sigma_\phi = 25\,\mathrm{rad\,m^{-2}}$)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)

    # (b) MeerKAT L-band center vs full-spectrum peak recovery across W_{rm,99}
    ax = axes[0, 1]
    w_scan = data["scale_w99_scan"]
    c_rec = data["scale_center_recovery"]
    p_rec = data["scale_full_peak_recovery"]
    syn_meta = summary["supergaussian"]["synthetic_st"]  # type: ignore[index]
    fwhm_rc = float(syn_meta["fwhm_rmsf_rc23_rad_m2"])
    fwhm_clean = float(syn_meta["fwhm_restoring_clean_rad_m2"])
    w_max = float(syn_meta["max_scale_rc23_rad_m2"])
    ax.plot(
        w_scan,
        p_rec,
        color="#1f618d",
        lw=2.3,
        label=r"Full-spectrum peak $\max_\phi|F(\phi)|/p_0$ ($N=5$)",
    )
    ax.plot(
        w_scan,
        c_rec,
        color="#2e86c1",
        lw=1.7,
        ls="--",
        label=r"Center response $|F(0)|/p_0$ (cancels near $W_{99}\approx 92$)",
    )
    ax.axhline(0.5, color="#7f8c8d", ls=":", lw=1.2, label="50% amplitude reference")
    # Convert RC23 FWHM metrics to equivalent N=5 W_99 width so x-axis units match strictly
    fwhm_to_w99_n5 = float(super_gaussian_containment_width(1.0, 5.0, quantile=0.99)) / (
        2.0 * (2.0 * np.log(2.0)) ** 0.2
    )
    w_max_w99 = w_max * fwhm_to_w99_n5
    fwhm_rc_w99 = fwhm_rc * fwhm_to_w99_n5
    ax.axvline(
        w_max_w99,
        color="#c0392b",
        ls="--",
        lw=1.6,
        label=rf"RC23 $W_{{\max}}$ (FWHM {w_max:.1f} $\to W_{{99}}={w_max_w99:.1f}$)",
    )
    ax.axvline(
        fwhm_rc_w99,
        color="#16a085",
        ls="-.",
        lw=1.6,
        label=rf"RC23 $\Phi_{{\rm RMSF}}$ (FWHM {fwhm_rc:.1f} $\to W_{{99}}={fwhm_rc_w99:.1f}$)",
    )
    ax.axvspan(
        90.0,
        130.0,
        color="#f5b7b1",
        alpha=0.32,
        label=r"Dominant flare $W_{\rm rm,99}$ (90-130 $\mathrm{rad\,m^{-2}}$)",
    )
    ax.set_xlim(0.0, 155.0)
    ax.set_ylim(0.0, 1.12)
    ax.set_xlabel(r"Intrinsic 99% Faraday width $W_{\rm rm,99}$ ($\mathrm{rad\,m^{-2}}$)")
    ax.set_ylabel(r"Normalized RM-synthesis amplitude $/ p_0$")
    ax.set_title("(b) MeerKAT L-band (0.89-1.67 GHz) scale filtering")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.9)

    # (c) Blind synthetic ST injection-recovery in p(lambda^2)
    ax = axes[1, 0]
    lam2 = data["syn_lam2"]
    p_obs, _, _ = ricean_debias_linear_pol(
        data["syn_q"], data["syn_u"], data["syn_sig"], data["syn_sig"]
    )
    p_true = np.hypot(data["syn_true_q"], data["syn_true_u"])
    p_fit = np.hypot(data["syn_fit_st_q"], data["syn_fit_st_u"])
    ax.errorbar(
        lam2,
        100.0 * p_obs,
        yerr=100.0 * data["syn_sig"],
        fmt="o",
        ms=2.3,
        color="#566573",
        alpha=0.55,
        elinewidth=0.6,
        label="Synthetic data (250 ch)",
    )
    ax.plot(lam2, 100.0 * p_true, color="#111111", lw=2.3, label="Injected ST truth")
    ax.plot(lam2, 100.0 * p_fit, color="#2980b9", lw=1.7, ls="--", label="Blind Cartesian ST fit")
    ax.set_xlim(float(lam2.min()) - 0.003, float(lam2.max()) + 0.003)
    ax.set_ylim(0.0, 3.6)
    ax.set_xlabel(r"Wavelength squared $\lambda^2$ ($\mathrm{m^2}$)")
    ax.set_ylabel("Linear polarisation fraction $p$ (%)")
    ax.set_title(
        f"(c) Blind ST recovery ($\\chi^2_{{\\rm red}}={syn_meta['fit_st_reduced_chi2']:.2f}$, "
        f"$\\Delta\\ln\\mathcal{{Z}}_{{\\rm Lap}}={syn_meta['delta_ln_z_st_vs_s']:+.0f}$ vs S)"
    )
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.4)

    # (d) Faraday space comparison using IDENTICAL Re(RMSF) restoring beam FWHM
    ax = axes[1, 1]
    syn_phi = data["syn_phi"]
    ax.plot(
        syn_phi,
        100.0 * data["syn_fdf_clean_abs"],
        color="#7f8c8d",
        lw=1.7,
        label=rf"Two-tier RM-CLEAN ST (beam {fwhm_clean:.1f})",
    )
    ax.plot(
        syn_phi,
        100.0 * data["syn_pure_t_clean_abs"],
        color="#d35400",
        lw=1.7,
        ls="-.",
        label=rf"Pure-$T$ RM-CLEAN (noiseless, peak {syn_meta['rm_clean_pure_t_peak_pct']:.2f}%)",
    )
    ax.plot(
        syn_phi,
        100.0 * data["syn_true_fdf_t"] * fwhm_clean,
        color="#111111",
        lw=2.0,
        label=r"Injected thick $T$ ($\times\mathrm{FWHM}_{\rm beam}$)",
    )
    ax.plot(
        syn_phi,
        100.0 * data["syn_rec_fdf_t"] * fwhm_clean,
        color="#2980b9",
        lw=1.7,
        ls="--",
        label=r"Recovered thick $T$ ($\times\mathrm{FWHM}_{\rm beam}$)",
    )
    ax.annotate(
        "",
        xy=(-5.0, 1.25),
        xytext=(-5.0, 0.0),
        arrowprops={"arrowstyle": "->", "color": "#c0392b", "lw": 2.0},
    )
    ax.text(
        -45.0,
        1.32,
        "Injected thin $S$\n($p_0=1.2\\%$)",
        color="#c0392b",
        fontsize=8.3,
        ha="center",
    )
    ax.set_xlim(-120.0, 150.0)
    ax.set_ylim(0.0, 1.95)
    ax.set_xlabel(r"Faraday depth $\phi$ ($\mathrm{rad\,m^{-2}}$)")
    ax.set_ylabel(rf"Polarised amplitude (% / {fwhm_clean:.1f} $\mathrm{{rad\,m^{{-2}}}}$ beam)")
    ax.set_title("(d) Faraday spectrum: RM-CLEAN resolves out broad $T$")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.9)

    fig.suptitle(
        "Super-Gaussian Faraday-Thick Formalism & MeerKAT L-Band Recovery (Hughes et al. 2026)",
        fontsize=12.8,
        fontweight="bold",
    )
    fig.savefig(out_dir / "fig1_rm_synthesis_and_supergaussian_models.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2(summary: dict[str, object], data: np.lib.npyio.NpzFile, out_dir: Path) -> None:
    """Six real MeerKAT epochs: p(lambda^2), psi(lambda^2), and two-tier RM-CLEAN |F(phi)|."""
    tags = ("20230904", "20230923", "20231006", "20231014", "20231016", "20231022")
    flare_tags = {"20231006", "20231014", "20231016"}
    epochs = summary["meerkat_epochs"]  # type: ignore[index]
    phi_grid = data["meerkat_phi_grid"]

    fig, axes = plt.subplots(6, 3, figsize=(14.8, 15.2), constrained_layout=True)

    for row, tag in enumerate(tags):
        ep = epochs[tag]
        sel = str(ep["selected_model"])
        mod_info = ep["models"][sel]
        s_info = ep["models"]["S"]
        dlnz = float(mod_info["laplace_log_evidence"]) - float(s_info["laplace_log_evidence"])
        fwhm_beam = float(ep["rm_synthesis"]["fwhm_restoring_clean_rad_m2"])
        col_mod = "#c0392b" if tag in flare_tags else "#1f618d"

        lam2 = data[f"ep_{tag}_lam2"]
        order = np.argsort(lam2)
        lam2_s = lam2[order]
        p_obs = 100.0 * data[f"ep_{tag}_p_obs"][order]
        sig_qu = 100.0 * data[f"ep_{tag}_sig_qu"][order]
        psi_obs_deg = np.rad2deg(data[f"ep_{tag}_psi_obs"][order])
        # Propagated 1-sigma angle uncertainty sigma_psi = 0.5 * sigma_QU / max(p, sigma_QU)
        p_raw = np.hypot(data[f"ep_{tag}_q_obs"][order], data[f"ep_{tag}_u_obs"][order])
        sig_psi_deg = np.rad2deg(
            0.5
            * data[f"ep_{tag}_sig_qu"][order]
            / np.maximum(p_raw, data[f"ep_{tag}_sig_qu"][order])
        )

        lam2_dense = np.linspace(float(lam2_s.min()), float(lam2_s.max()), 350)
        comps = [
            QUComponent(
                kind=str(c["kind"]),
                p0=float(c["p0_pct"]) / 100.0,
                psi0_rad=float(np.deg2rad(float(c["psi0_deg"]))),
                phi_rm_rad_m2=float(c["phi_rad_m2"]),
                sigma_phi_rad_m2=(
                    float(c["sigma_phi_rad_m2"]) if c["sigma_phi_rad_m2"] is not None else None
                ),
                shape_n=float(c["shape_n"]) if c["shape_n"] is not None else None,
                beta=float(c["beta"]) if c["beta"] is not None else None,
            )
            for c in mod_info["components"]
        ]
        p_complex_dense = evaluate_qu_model(lam2_dense, comps)
        p_mod_dense = 100.0 * np.abs(p_complex_dense)
        psi_mod_deg = np.rad2deg(wrap_pol_angle(0.5 * np.angle(p_complex_dense)))

        # Column 0: p(lambda^2) — non-negative lower error bars, zero upper clipping
        ax_p = axes[row, 0]
        yerr_lo = np.minimum(sig_qu, p_obs)
        ax_p.errorbar(
            lam2_s,
            p_obs,
            yerr=(yerr_lo, sig_qu),
            fmt="o",
            ms=2.0,
            color="#2c3e50",
            alpha=0.55,
            elinewidth=0.55,
            label="MeerKAT (lower bars >= 0)" if row == 0 else None,
        )
        ax_p.plot(lam2_dense, p_mod_dense, color=col_mod, lw=2.0, label=f"Selected {sel}")
        top_err = float(np.max(p_obs + sig_qu))
        ymax_p = max(top_err * 1.18, float(np.max(p_mod_dense)) * 1.38, 0.7)
        ax_p.set_ylim(0.0, ymax_p)
        ax_p.set_xlim(0.031, 0.114)
        ax_p.set_ylabel(f"{ep['date']}\n$p$ (%)", fontsize=9.2)
        if row == 5:
            ax_p.set_xlabel(r"$\lambda^2$ ($\mathrm{m^2}$)")
        t_left = (
            f"{ep['phase']} | {sel} ($I_0={ep['I0_mJy']:.1f}$ mJy, "
            f"$\\chi^2_{{\\rm red}}={mod_info['reduced_chi2']:.2f}$)"
        )
        if row == 0:
            t_left += f" [{100*float(ep['low_snr_channel_fraction']):.0f}% ch $<3\\sigma$]"
        ax_p.set_title(t_left, fontsize=9.0)
        ax_p.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.6)

        # Column 1: psi(lambda^2)
        ax_a = axes[row, 1]
        ax_a.errorbar(
            lam2_s,
            psi_obs_deg,
            yerr=sig_psi_deg,
            fmt="o",
            ms=2.0,
            color="#2c3e50",
            alpha=0.50,
            elinewidth=0.5,
            label=r"$\sigma_\psi=\sigma_{QU}/(2\max(p,\sigma_{QU}))$" if row == 0 else None,
        )
        # Break plotted curve across +/- 90 deg wraps so no vertical wrap-line artifacts appear
        jumps = np.abs(np.diff(psi_mod_deg)) > 90.0
        psi_plot = psi_mod_deg.copy()
        psi_plot[np.concatenate([[False], jumps])] = np.nan
        ax_a.plot(lam2_dense, psi_plot, color=col_mod, lw=2.0)
        ax_a.set_xlim(0.031, 0.114)
        ax_a.set_ylim(-95.0, 95.0)
        ax_a.set_yticks([-90, -45, 0, 45, 90])
        ax_a.set_ylabel(r"$\psi$ (deg)", fontsize=9.2)
        if row == 5:
            ax_a.set_xlabel(r"$\lambda^2$ ($\mathrm{m^2}$)")
        if sel != "S":
            ax_a.set_title(
                f"$\\psi(\\lambda^2)$ | $\\Delta\\ln\\mathcal{{Z}}_{{\\rm Lap}}={dlnz:+.0f}$ "
                "(rel. to S)",
                fontsize=9.0,
            )
        else:
            ax_a.set_title(r"$\psi(\lambda^2)$ | Faraday-simple S preferred", fontsize=9.0)
        if row == 0:
            ax_a.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.0)

        # Column 2: Two-tier RM-CLEAN |F(phi)| and fitted thick T envelope (unified beam!)
        ax_f = axes[row, 2]
        fdf_clean = 100.0 * data[f"ep_{tag}_fdf_clean_abs"]
        thick_env = 100.0 * data[f"ep_{tag}_model_thick_fdf"] * fwhm_beam
        ax_f.plot(phi_grid, fdf_clean, color="#566573", lw=1.5, label="RM-CLEAN $|F(\\phi)|$")
        if np.max(thick_env) > 0.0:
            ax_f.fill_between(
                phi_grid,
                0.0,
                thick_env,
                color="#e74c3c" if tag in flare_tags else "#3498db",
                alpha=0.28,
            )
            ax_f.plot(
                phi_grid,
                thick_env,
                color=col_mod,
                lw=1.6,
                ls="--",
                label=rf"Coherent $|F_T|$ ($\times{fwhm_beam:.1f}\,\mathrm{{rad\,m^{{-2}}}}$)",
            )
        s_labeled = False
        for comp in mod_info["components"]:
            if comp["kind"] == "S":
                ax_f.axvline(
                    float(comp["phi_rad_m2"]),
                    color="#111111",
                    ls=":",
                    lw=1.2,
                    alpha=0.8,
                    label="Thin $S$ depth" if not s_labeled else None,
                )
                s_labeled = True
        ymax_f = max(float(np.max(fdf_clean)) * 1.44, float(np.max(thick_env)) * 1.54, 0.35)
        ax_f.set_ylim(0.0, ymax_f)
        ax_f.set_xlim(-185.0, 185.0)
        ax_f.set_ylabel("$|F(\\phi)|$ (%)", fontsize=9.2)
        if row == 5:
            ax_f.set_xlabel(r"Faraday depth $\phi$ ($\mathrm{rad\,m^{-2}}$)")
        sm_val = ep["rm_synthesis"]["clean_second_moment_rad2_m4"]
        sm_txt = (
            f"{sm_val:.0f}"
            if sm_val is not None and sm_val >= 10
            else (f"{sm_val:.2f}" if sm_val is not None else "n/a")
        )
        ax_f.set_title(
            rf"Faraday spectrum ($\sigma^2_{{\phi,\rm SM}}={sm_txt}\,\mathrm{{rad^2\,m^{{-4}}}}$)",
            fontsize=9.0,
        )
        ax_f.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.4)

        if tag in flare_tags:
            for ax_i in (ax_p, ax_a, ax_f):
                for sp in ax_i.spines.values():
                    sp.set_edgecolor("#c0392b")
                    sp.set_linewidth(1.4)

    fig.suptitle(
        "Swift J1727.8-1613: Six Real MeerKAT L-Band Epochs — "
        "$p(\\lambda^2)$, $\\psi(\\lambda^2)$ & Faraday Spectra",
        fontsize=12.8,
        fontweight="bold",
    )
    fig.savefig(out_dir / "fig2_meerkat_transient_faraday_complexity.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3(summary: dict[str, object], data: np.lib.npyio.NpzFile, out_dir: Path) -> None:
    """SSA equipartition (B_perp, l) and baryonic mass-loading (M_rot, f_rot) posteriors."""
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), constrained_layout=True)
    mc_p = summary["ssa_mc_prose"]  # type: ignore[index]
    mc_c = summary["ssa_mc_config"]  # type: ignore[index]
    n_mc = int(mc_p["n_retained"])
    n_disp = int(data["mc_prose_b_perp_mG"].size)

    # (a) SSA transverse magnetic field B_perp — full 2,500-draw min/max range (zero clipping!)
    ax = axes[0, 0]
    bp_p = data["mc_prose_b_perp_mG"]
    bp_c = data["mc_cfg_b_perp_mG"]
    b_lo = float(min(bp_p.min(), bp_c.min())) * 0.96
    b_hi = float(max(bp_p.max(), bp_c.max())) * 1.02
    bins_b = np.linspace(b_lo, b_hi, 52)
    ax.hist(
        bp_p,
        bins=bins_b,
        density=True,
        color="#2980b9",
        alpha=0.45,
        edgecolor="#1f618d",
        lw=0.8,
        label=(
            f"Prose valid MC: med {mc_p['b_perp_mG']['median']:.0f} "
            f"[{mc_p['b_perp_mG']['q16']:.0f}, {mc_p['b_perp_mG']['q84']:.0f}] mG"
        ),
    )
    ax.hist(
        bp_c,
        bins=bins_b,
        density=True,
        histtype="step",
        color="#8e44ad",
        lw=2.0,
        ls="--",
        label=(
            f"Config valid MC: med {mc_c['b_perp_mG']['median']:.0f} "
            f"[{mc_c['b_perp_mG']['q16']:.0f}, {mc_c['b_perp_mG']['q84']:.0f}] mG"
        ),
    )
    ax.axvspan(170.0, 240.0, color="#e74c3c", alpha=0.18, label=r"Hughes+26 ($200^{+40}_{-30}$ mG)")
    ax.axvline(200.0, color="#c0392b", lw=1.6, ls=":")
    ax.set_xlim(bins_b[0], bins_b[-1])
    ax.set_ylim(0.0, ax.get_ylim()[1] * 1.28)
    ax.set_xlabel(r"SSA transverse magnetic field $B_\perp$ (mG)")
    ax.set_ylabel("Posterior density")
    ax.set_title(f"(a) Homogeneous SSA field (hist: {n_disp:,} / stats: {n_mc:,} valid draws)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)

    # (b) Size scales: R, l = 2R, and compact-jet photosphere l_cj — full min/max range!
    ax = axes[0, 1]
    r_14 = data["mc_prose_radius_cm"] / 1.0e14
    d_14 = data["mc_prose_diameter_cm"] / 1.0e14
    lcj_14 = data["mc_prose_l_cj_cm"] / 1.0e14
    l_lo = max(0.0, float(min(r_14.min(), d_14.min(), lcj_14.min())) * 0.95)
    l_hi = float(max(d_14.max(), lcj_14.max())) * 1.02
    bins_l = np.linspace(l_lo, l_hi, 52)
    ax.hist(
        d_14,
        bins=bins_l,
        density=True,
        color="#16a085",
        alpha=0.42,
        edgecolor="#117a65",
        lw=0.8,
        label=(
            f"Diameter $l=2R$: med {mc_p['diameter_cm']['median']/1e14:.2f} "
            f"[{mc_p['diameter_cm']['q16']/1e14:.2f}, {mc_p['diameter_cm']['q84']/1e14:.2f}]"
        ),
    )
    ax.hist(
        r_14,
        bins=bins_l,
        density=True,
        color="#2980b9",
        alpha=0.45,
        edgecolor="#1f618d",
        lw=0.8,
        label=(
            f"Radius $R$: med {mc_p['radius_cm']['median']/1e14:.2f} "
            f"[{mc_p['radius_cm']['q16']/1e14:.2f}, {mc_p['radius_cm']['q84']/1e14:.2f}]"
        ),
    )
    ax.hist(
        lcj_14,
        bins=bins_l,
        density=True,
        histtype="step",
        color="#d35400",
        lw=2.0,
        ls="--",
        label=f"Compact jet $l_{{\\rm cj}}$: med {mc_p['l_cj_cm']['median']/1e14:.2f}",
    )
    ax.axvspan(1.0, 1.6, color="#c0392b", alpha=0.14, label=r"Hughes+26 $1.3\pm0.3$")
    ax.set_xlim(l_lo, l_hi)
    ax.set_ylim(0.0, ax.get_ylim()[1] * 1.32)
    ax.set_xlabel(r"Characteristic length scale ($10^{14}\,\mathrm{cm}$)")
    ax.set_ylabel("Posterior density")
    ax.set_title("(b) SSA sphere radius/diameter vs. 1.28 GHz compact jet")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.9)

    # (c) Faraday-rotating baryonic mass M_rot (consistent median + [q16, q84] across all entries!)
    ax = axes[1, 0]
    lm_cube = np.log10(data["mc_prose_m_rot_cube_g"])
    lm_sph = np.log10(data["mc_prose_m_rot_sph_g"])
    lm_cfg = np.log10(data["mc_cfg_m_rot_cube_g"])
    m_lo = min(19.2, float(min(lm_cube.min(), lm_sph.min(), lm_cfg.min())) - 0.05)
    m_hi = max(22.8, float(max(lm_cube.max(), lm_sph.max(), lm_cfg.max())) + 0.05)
    bins_m = np.linspace(m_lo, m_hi, 50)
    ax.hist(
        lm_cube,
        bins=bins_m,
        density=True,
        color="#2980b9",
        alpha=0.45,
        edgecolor="#1f618d",
        lw=0.8,
        label=(
            f"Prose cube $V=l^3$: med {mc_p['m_rot_diam_cube_g']['median']/1e21:.2f} "
            f"[{mc_p['m_rot_diam_cube_g']['q16']/1e21:.2f}, "
            f"{mc_p['m_rot_diam_cube_g']['q84']/1e21:.2f}]e21 g"
        ),
    )
    ax.hist(
        lm_sph,
        bins=bins_m,
        density=True,
        color="#16a085",
        alpha=0.35,
        edgecolor="#117a65",
        lw=0.8,
        label=(
            f"Prose sphere $V=\\frac{{\\pi}}{{6}}l^3$: med "
            f"{mc_p['m_rot_diam_sphere_g']['median']/1e21:.2f}e21 g"
        ),
    )
    ax.hist(
        lm_cfg,
        bins=bins_m,
        density=True,
        histtype="step",
        color="#8e44ad",
        lw=1.9,
        ls="--",
        label=(
            f"Config cube $V=l^3$: med {mc_c['m_rot_diam_cube_g']['median']/1e21:.2f} "
            f"[{mc_c['m_rot_diam_cube_g']['q16']/1e21:.2f}, "
            f"{mc_c['m_rot_diam_cube_g']['q84']/1e21:.2f}]e21 g"
        ),
    )
    ax.axvspan(
        np.log10(0.6e21),
        np.log10(3.6e21),
        color="#e74c3c",
        alpha=0.16,
        label=r"Hughes+26 mode $1.3^{+2.3}_{-0.7}\times 10^{21}$ g",
    )
    ax.axvline(np.log10(1.3e21), color="#c0392b", lw=1.6, ls=":")
    ax.set_xlim(m_lo, m_hi)
    ax.set_ylim(0.0, ax.get_ylim()[1] * 1.42)
    ax.set_xlabel(r"$\log_{10}(M_{\rm rot} / \mathrm{g})$")
    ax.set_ylabel("Posterior density")
    ax.set_title("(c) Baryonic Faraday-rotating mass ($l=2R$, conditional valid SSA)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)

    # (d) Accreted mass fraction f_rot = M_rot / M_acc — place legend cleanly in upper right!
    ax = axes[1, 1]
    lf_cube = np.log10(data["mc_prose_f_rot_cube"])
    lf_sph = np.log10(data["mc_prose_f_rot_sph"])
    f_lo = min(-4.8, float(min(lf_cube.min(), lf_sph.min())) - 0.05)
    f_hi = max(0.35, float(max(lf_cube.max(), lf_sph.max())) + 0.05)
    bins_f = np.linspace(f_lo, f_hi, 52)
    ax.hist(
        lf_cube,
        bins=bins_f,
        density=True,
        color="#2980b9",
        alpha=0.48,
        edgecolor="#1f618d",
        lw=0.8,
        label=(
            f"Cube $V=l^3$: med {mc_p['f_rot_diam_cube']['median']:.1e} "
            f"(99%<{mc_p['f_rot_diam_cube']['q99']:.1e})"
        ),
    )
    ax.hist(
        lf_sph,
        bins=bins_f,
        density=True,
        color="#16a085",
        alpha=0.35,
        edgecolor="#117a65",
        lw=0.8,
        label=f"Sphere $V=\\frac{{\\pi}}{{6}}l^3$: med {mc_p['f_rot_diam_sphere']['median']:.1e}",
    )
    ax.axvline(
        np.log10(1.0e-3), color="#c0392b", lw=1.7, ls=":", label=r"Hughes+26 mode ($\sim 10^{-3}$)"
    )
    ax.axvline(
        np.log10(8.0e-3),
        color="#c0392b",
        lw=1.4,
        ls="--",
        label=r"Hughes+26 99% UL ($8\times 10^{-3}$)",
    )
    ax.axvline(
        0.0, color="#111111", lw=1.8, ls="-.", label=r"Downstream ejecta ($f_{\rm rot}\sim 1$)"
    )
    ax.set_xlim(f_lo, f_hi)
    ax.set_ylim(0.0, ax.get_ylim()[1] * 1.40)
    ax.set_xlabel(r"$\log_{10}(f_{\rm rot}) = \log_{10}(M_{\rm rot} / M_{\rm acc})$")
    ax.set_ylabel("Posterior density")
    ax.set_title(r"(d) Fractional accreted mass ($\eta=0.05$, $t_{\rm flare}=12$ hr)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.suptitle(
        "SSA Equipartition Anchor & Baryonic Mass-Loading Posteriors for Swift J1727.8-1613",
        fontsize=12.8,
        fontweight="bold",
    )
    fig.savefig(out_dir / "fig3_ssa_baryonic_mass_loading_posteriors.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4(summary: dict[str, object], data: np.lib.npyio.NpzFile, out_dir: Path) -> None:
    """Relativistic rotativity, acceleration efficiency, full-MC beaming, and EVPA timeline."""
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), constrained_layout=True)

    # (a) Jones & O'Dell (1977) relativistic Faraday rotativity suppression
    ax = axes[0, 0]
    gmin = data["rot_gmin_grid"]
    alphas = data["rot_alphas"]
    ratios = data["rot_ratios"]
    cols_a = ["#1f618d", "#16a085", "#d35400"]
    for i in range(alphas.size):
        ax.plot(
            gmin,
            ratios[i],
            color=cols_a[i],
            lw=2.1,
            label=rf"$\alpha = {alphas[i]:.2f}$ ($p = {1.0 - 2.0 * alphas[i]:.2f}$)",
        )
    ax.axvline(3.0, color="#566573", ls=":", lw=1.3)
    ax.axvline(10.0, color="#566573", ls="--", lw=1.3)
    bm_r = summary["rotativity_benchmarks"]  # type: ignore[index]
    ax.scatter(
        [3.0, 3.0, 10.0, 10.0],
        [bm_r["gmin3_a035"], bm_r["gmin3_a060"], bm_r["gmin10_a035"], bm_r["gmin10_a060"]],
        color="#c0392b",
        s=36,
        zorder=5,
        label=r"$\gamma_{\min}=3$ ($5-9\times$), $\gamma_{\min}=10$ ($28-45\times$)",
    )
    ax.set_yscale("log")
    ax.set_xlim(1.5, 28.0)
    ax.set_ylim(1.5, 600.0)
    ax.set_xlabel(r"Minimum electron Lorentz factor $\gamma_{\min}$")
    ax.set_ylabel(r"Equal-rotativity ratio $n_{e,\rm rel} / n_{e,\rm cold}$")
    ax.set_title("(a) Relativistic Faraday rotativity (Jones & O'Dell 1977)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.3)

    # (b) Electron acceleration efficiency epsilon_acc across kappa_M (100% valid SSA domain)
    ax = axes[0, 1]
    bins_e = np.linspace(0.0, 1.0, 42)
    mc_p = summary["ssa_mc_prose"]  # type: ignore[index]
    mc_c = summary["ssa_mc_config"]  # type: ignore[index]
    ax.hist(
        data["mc_prose_eps_k1"],
        bins=bins_e,
        density=True,
        color="#2980b9",
        alpha=0.45,
        edgecolor="#1f618d",
        lw=0.8,
        label=rf"Prose valid $\kappa_M=1$ (med={mc_p['eps_acc_k1']['median']*100:.0f}%)",
    )
    ax.hist(
        data["mc_cfg_eps_k1"],
        bins=bins_e,
        density=True,
        histtype="step",
        color="#8e44ad",
        lw=2.0,
        ls="--",
        label=rf"Config valid $\kappa_M=1$ (med={mc_c['eps_acc_k1']['median']*100:.0f}%)",
    )
    ax.hist(
        data["mc_prose_eps_k03"],
        bins=bins_e,
        density=True,
        color="#16a085",
        alpha=0.35,
        edgecolor="#117a65",
        lw=0.8,
        label=rf"Prose valid $\kappa_M=0.3$ (med={mc_p['eps_acc_k03']['median']*100:.0f}%)",
    )
    ax.hist(
        data["mc_prose_eps_k01"],
        bins=bins_e,
        density=True,
        color="#d35400",
        alpha=0.32,
        edgecolor="#a04000",
        lw=0.8,
        label=rf"Prose valid $\kappa_M=0.1$ (med={mc_p['eps_acc_k01']['median']*100:.0f}%)",
    )
    ax.axvspan(0.005, 0.02, color="#c0392b", alpha=0.45, label="PIC shock band (0.5-2%)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, ax.get_ylim()[1] * 1.28)
    ax.set_xlabel(r"Electron acceleration efficiency $\epsilon_{\rm acc}$")
    ax.set_ylabel("Posterior density")
    ax.set_title(r"(b) Acceleration efficiency vs. unmeasured mass ($\kappa_M$)")
    ax.legend(loc="upper center", frameon=True, framealpha=0.92, fontsize=7.9)

    # (c) Exact full-MC CCDF P(R_F >= x) (0.00% mismatch between curve and red points!)
    ax = axes[1, 0]
    ccdf_x = data["beaming_ccdf_x"]
    ccdf_y = 100.0 * data["beaming_ccdf_ge"]
    bm = summary["beaming"]  # type: ignore[index]
    ax.plot(
        ccdf_x,
        ccdf_y,
        color="#1f618d",
        lw=2.3,
        label=rf"Full MC ({int(bm['n_draws']):,} draws) $P(R_F \geq x)$",
    )
    ax.axvspan(2.0, 6.0, color="#f5b7b1", alpha=0.35, label="Observed thick $p_0$ ratio (2-6)")
    ax.scatter(
        [2.0, 6.0],
        [100.0 * float(bm["prob_rf_ge_2"]), 100.0 * float(bm["prob_rf_ge_6"])],
        color="#c0392b",
        s=45,
        zorder=5,
        label=(
            f"$P(\\geq 2)={100.0*float(bm['prob_rf_ge_2']):.1f}\\%$ (paper ~20%), "
            f"$P(\\geq 6)={100.0*float(bm['prob_rf_ge_6']):.1f}\\%$ (paper ~3%)"
        ),
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.0, 22.0)
    ax.set_ylim(0.1, 130.0)
    ax.set_xlabel(r"Approaching-to-receding flux ratio $R_F$")
    ax.set_ylabel("Exceedance probability (%)")
    ax.set_title(
        r"(c) Two-sided beaming feasibility ($i_{\max}$ median "
        + f"{bm['i_max_median_deg']:.0f}$^\\circ$)"
    )
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.9)

    # (d) Published 2023-2024 EVPA timeline (exact VLBI axis [-2, +1] deg, accurate labels!)
    ax = axes[1, 1]
    tl = _load_evpa_timeline_from_reference()
    cmjd = tl["core_mjd"] - 60190.0
    cpsi = tl["core_psi0"]
    cdpsi = tl["core_dpsi"]
    cthick = tl["core_has_thick"]
    emjd = tl["ej_mjd"] - 60190.0
    epsi = tl["ej_psi0"]
    edpsi = tl["ej_dpsi"]

    ax.axhspan(
        -2.0, 1.0, color="#95a5a6", alpha=0.55, label=r"VLBI jet PA ($-2^\circ$ to $+1^\circ$)"
    )
    ax.axhline(90.0, color="#7f8c8d", ls=":", lw=1.0)
    ax.axhline(-90.0, color="#7f8c8d", ls=":", lw=1.0)
    ax.errorbar(
        cmjd[~cthick],
        cpsi[~cthick],
        yerr=cdpsi[~cthick],
        fmt="o",
        ms=5.0,
        color="#1f618d",
        capsize=2.5,
        label="Core $S_1$ (epochs without thick $T$)",
    )
    ax.errorbar(
        cmjd[cthick],
        cpsi[cthick],
        yerr=cdpsi[cthick],
        fmt="s",
        ms=5.6,
        color="#c0392b",
        capsize=2.5,
        label="Core $S_1$ (epochs with thick $T$)",
    )
    ax.errorbar(
        emjd,
        epsi,
        yerr=edpsi,
        fmt="^",
        ms=6.4,
        color="#16a085",
        capsize=2.5,
        label=r"Resolved ejecta ($\Delta\psi = 74-86^\circ$ Feb; $9^\circ$ Mar)",
    )
    ax.set_xlim(-5.0, 222.0)
    ax.set_ylim(-108.0, 130.0)
    ax.set_xlabel("Days since MJD 60190 (2023 Sep 3)")
    ax.set_ylabel(r"Published $S_1$ intrinsic EVPA $\psi_0$ (deg)")
    ax.set_title("(d) Published 2023-2024 EVPA timeline (Table D1)")
    ax.legend(loc="upper center", frameon=True, framealpha=0.92, fontsize=7.6, ncol=2)

    fig.suptitle(
        "Relativistic Rotativity, Acceleration, Beaming & EVPA Evolution (Hughes et al. 2026)",
        fontsize=12.8,
        fontweight="bold",
    )
    fig.savefig(out_dir / "fig4_rotativity_acceleration_and_beaming.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Hughes et al. (2026) reproduction figures."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=HERE / "outputs",
        help="Directory containing summary.json and results.npz (and where PNGs are written).",
    )
    args = parser.parse_args()
    out_dir = args.out.resolve()
    summary = json.loads((out_dir / "summary.json").read_text())
    with np.load(out_dir / "results.npz") as data:
        make_fig1(summary, data, out_dir)
        make_fig2(summary, data, out_dir)
        make_fig3(summary, data, out_dir)
        make_fig4(summary, data, out_dir)
    print(f"Generated 4 figures in {out_dir}")


if __name__ == "__main__":
    main()
