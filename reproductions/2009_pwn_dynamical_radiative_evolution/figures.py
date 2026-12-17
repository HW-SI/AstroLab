"""Publication-quality 2x2 diagnostic figures for Gelfand, Slane & Zhang (2009).

Reads `outputs/results.npz` and overlays digitized benchmark curves from
`reference/*.csv` to produce four self-contained figures under `outputs/figures/`.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from astrolab._io import add_output_argument, output_directory

REPRO_DIR = Path(__file__).resolve().parent
REF_DIR = REPRO_DIR / "reference"

KEV_TO_ERG = 1.602176634e-9
GEV_TO_ERG = 1.0e6 * KEV_TO_ERG
H_ERG_S = 6.62607015e-27


def _load_ref(
    filename: str,
    vcol: str,
    *,
    curve: str | None = None,
    phase: str | None = None,
    band: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    with (REF_DIR / filename).open("r", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if curve is not None:
        rows = [r for r in rows if r["curve"] == curve]
    if phase is not None:
        rows = [r for r in rows if r["phase"] == phase]
    if band is not None:
        rows = [r for r in rows if r["band"] == band]
    ts = np.array([float(r["time_yr"]) for r in rows], dtype=np.float64)
    vs = np.array([float(r[vcol]) for r in rows], dtype=np.float64)
    return ts, vs


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 7.8,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": ":",
            "lines.linewidth": 1.6,
        }
    )


def _phase_lines(ax: plt.Axes, d: np.lib.npyio.NpzFile) -> None:
    for tk in ("paper_t_col_yr", "paper_t_comp1_yr", "paper_t_reexp_yr"):
        ax.axvline(float(d[tk]), color="0.45", ls=":", lw=0.9, zorder=1)


def make_fig1(d: np.lib.npyio.NpzFile, fig_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), constrained_layout=True)
    t_iso = d["iso_t_yr"]
    t_pap = d["paper_t_yr"]

    # (a) Radii evolution vs Fig. 2
    ax = axes[0, 0]
    _phase_lines(ax, d)
    ax.loglog(t_pap, d["paper_r_snr_pc"], color="#1f77b4", label=r"$R_{\rm snr}$ (TM99)")
    r_rs_plot = np.where(d["paper_r_rs_pc"] > 1e-4, d["paper_r_rs_pc"], np.nan)
    ax.loglog(t_pap, r_rs_plot, color="#2ca02c", label=r"$R_{\rm rs}$ (TM99)")
    ax.loglog(
        t_pap, d["paper_r_pwn_pc"], color="#d62728", lw=1.9, label=r"$R_{\rm pwn}$ (paper $8\pi$)"
    )
    ax.loglog(
        t_iso,
        d["iso_r_pwn_pc"],
        color="#ff7f0e",
        ls="--",
        lw=1.5,
        label=r"$R_{\rm pwn}$ (iso $24\pi$ + rel.)",
    )
    ax.loglog(t_pap, d["paper_r_psr_pc"], color="#9467bd", lw=1.2, label=r"$r_{\rm psr}$")
    r_ts_plot = np.where(d["paper_r_ts_pc"] > 1e-4, d["paper_r_ts_pc"], np.nan)
    ax.loglog(t_pap, r_ts_plot, color="#17becf", lw=1.1, label=r"$r_{\rm ts}$")
    for cname, col in [("R_snr", "#1f77b4"), ("R_rs", "#2ca02c"), ("R_pwn", "#d62728")]:
        tr, vr = _load_ref("fig2_radii.csv", "radius_pc", curve=cname)
        step = max(1, tr.size // 22)
        ax.plot(
            tr[::step],
            vr[::step],
            "o",
            ms=3.3,
            mfc="none",
            mec=col,
            mew=0.9,
            label="Paper Fig. 2" if cname == "R_pwn" else None,
        )
    ax.set_xlim(10.0, 1.05e5)
    ax.set_ylim(5e-3, 120.0)
    ax.set_xlabel("Age $t$ [yr]")
    ax.set_ylabel("Radius [pc]")
    ax.set_title("(a) SNR, Reverse Shock, PWN & Pulsar Radii (vs. Fig. 2)")
    ax.legend(loc="upper left", ncol=2, fontsize=7.4, framealpha=0.88)

    # (b) Pressures vs Fig. 3
    ax = axes[0, 1]
    _phase_lines(ax, d)
    ax.loglog(t_pap, d["paper_p_pwn"], color="#d62728", lw=1.9, label=r"$P_{\rm pwn}$ (paper)")
    ax.loglog(t_iso, d["iso_p_pwn"], color="#ff7f0e", ls="--", lw=1.5, label=r"$P_{\rm pwn}$ (iso)")
    m_ps = d["paper_p_snr"] > 0.0
    ax.loglog(
        t_pap[m_ps], d["paper_p_snr"][m_ps], color="#1f77b4", label=r"$P_{\rm snr}(R_{\rm pwn})$"
    )
    for cname, col in [("P_pwn", "#d62728"), ("P_snr", "#1f77b4")]:
        tr, vr = _load_ref("fig3_pressures.csv", "pressure_dyn_cm2", curve=cname)
        step = max(1, tr.size // 20)
        extra = []
        if cname == "P_pwn":
            # Explicitly retain the first-compression local pressure peak (19783.2 yr, idx 123)
            w_pk = (tr >= 15000.0) & (tr <= 25000.0)
            if np.any(w_pk):
                extra.append(int(np.where(w_pk)[0][int(np.argmax(vr[w_pk]))]))
        sel = sorted(set(range(0, tr.size, step)) | set(extra))
        ax.plot(
            tr[sel],
            vr[sel],
            "o",
            ms=3.3,
            mfc="none",
            mec=col,
            mew=0.9,
            label="Paper Fig. 3" if cname == "P_pwn" else None,
        )
    ax.set_xlim(1.0, 1.05e5)
    ax.set_ylim(1e-12, 10.0)
    ax.set_xlabel("Age $t$ [yr]")
    ax.set_ylabel(r"Pressure [$\mathrm{dyn\,cm^{-2}}$]")
    ax.set_title("(b) Internal PWN vs. Shocked SNR Pressure (vs. Fig. 3)")
    ax.legend(loc="upper right", framealpha=0.88)

    # (c) Swept-up ejecta mass vs Fig. 5
    ax = axes[1, 0]
    _phase_lines(ax, d)
    ax.semilogx(
        t_pap,
        d["paper_m_sw_msun"],
        color="#d62728",
        lw=1.9,
        label=r"$M_{\rm sw}$ (paper: Step 4 post-col)",
    )
    ax.semilogx(
        t_iso,
        d["iso_m_sw_msun"],
        color="#ff7f0e",
        ls="--",
        lw=1.6,
        label=r"$M_{\rm sw}$ (iso: exact relative flux)",
    )
    tm, vm = _load_ref("fig5_mswpwn.csv", "m_sw_msun")
    step = max(1, tm.size // 24)
    ax.plot(tm[::step], vm[::step], "o", ms=3.5, mfc="none", mec="k", mew=0.9, label="Paper Fig. 5")
    m_iso_10 = float(np.interp(1.0e4, t_iso, d["iso_m_sw_msun"]))
    m_pap_10 = float(np.interp(1.0e4, t_pap, d["paper_m_sw_msun"]))
    m_8r_10 = float(d["cross_8pi_rel_m_sw_10kyr"])
    m_24s_10 = float(d["cross_24pi_stat_m_sw_10kyr"])
    ax.text(
        0.03,
        0.56,
        f"2x2 ablation @ 10 kyr:\n"
        f"24$\\pi$/rel: {m_iso_10:.2f} $M_\\odot$ | 8$\\pi$/rel: {m_8r_10:.2f} $M_\\odot$\n"
        f"24$\\pi$/stat: {m_24s_10:.2f} $M_\\odot$ | 8$\\pi$/stat: {m_pap_10:.2f} $M_\\odot$",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "0.75", "alpha": 0.90},
    )
    ax.set_xlim(1.0, 1.05e5)
    ax.set_ylim(0.0, 3.8)
    ax.set_xlabel("Age $t$ [yr]")
    ax.set_ylabel(r"Swept-up Mass $M_{\rm sw,pwn}$ [$M_\odot$]")
    ax.set_title("(c) Swept-Up Ejecta Shell Mass: Post-Collision Flux Audit (vs. Fig. 5)")
    ax.legend(loc="upper left", framealpha=0.88)

    # (d) Magnetic field & magnetization vs Figs. 8 & 9
    ax = axes[1, 1]
    _phase_lines(ax, d)
    l1 = ax.loglog(
        t_pap, d["paper_b_pwn_ug"], color="#1f77b4", lw=1.9, label=r"$B_{\rm pwn}$ (paper)"
    )
    l2 = ax.loglog(
        t_iso, d["iso_b_pwn_ug"], color="#17becf", ls="--", lw=1.4, label=r"$B_{\rm pwn}$ (iso)"
    )
    tb, vb = _load_ref("fig8_bpwn.csv", "b_pwn_ug")
    step = max(1, tb.size // 22)
    l3 = ax.plot(
        tb[::step], vb[::step], "o", ms=3.3, mfc="none", mec="#1f77b4", mew=0.9, label="Fig. 8 $B$"
    )
    ax.set_xlim(1.0, 1.05e5)
    ax.set_ylim(0.5, 1.0e6)
    ax.set_xlabel("Age $t$ [yr]")
    ax.set_ylabel(r"Magnetic Field $B_{\rm pwn}$ [$\mu\mathrm{G}$]", color="#1f77b4")
    ax.tick_params(axis="y", colors="#1f77b4")

    ax2 = ax.twinx()
    ax2.grid(False)
    l4 = ax2.loglog(
        t_pap,
        d["paper_sigma"],
        color="#d62728",
        lw=1.5,
        alpha=0.88,
        label=r"$\sigma = E_B/E_p$ (paper)",
    )
    ts_e, vs_e = _load_ref("fig9_sigma.csv", "sigma", phase="early")
    ts_l, vs_l = _load_ref("fig9_sigma.csv", "sigma", phase="late")
    ts_all = np.concatenate([ts_e, ts_l])
    vs_all = np.concatenate([vs_e, vs_l])
    step_s = max(1, ts_all.size // 20)
    l5 = ax2.plot(
        ts_all[::step_s],
        vs_all[::step_s],
        "s",
        ms=3.0,
        mfc="none",
        mec="#d62728",
        mew=0.85,
        label=r"Fig. 9 $\sigma$",
    )
    ax2.set_ylim(5e-4, 2.0)
    ax2.set_ylabel(r"Magnetization $\sigma = E_B / E_p$", color="#d62728")
    ax2.tick_params(axis="y", colors="#d62728")
    ax.set_title(r"(d) Magnetic Field $B_{\rm pwn}$ & Magnetization $\sigma$ (vs. Figs. 8–9)")
    lines = l1 + l2 + l3 + l4 + l5
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", ncol=2, framealpha=0.88)

    fig.suptitle(
        "Gelfand, Slane & Zhang (2009) — Four-Phase Dynamical Evolution: "
        "Paper Fidelity vs. Consistent Closure",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(fig_dir / "fig1_dynamical_evolution_and_pressures.png", dpi=180)
    plt.close(fig)


def make_fig2(d: np.lib.npyio.NpzFile, fig_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), constrained_layout=True)
    t_iso = d["iso_t_yr"]
    t_pap = d["paper_t_yr"]
    sed_t = d["sed_t_yr"]

    # (a) Energy ledger vs Fig. 7
    ax = axes[0, 0]
    _phase_lines(ax, d)
    ax.loglog(
        t_pap, d["paper_e_pwn_e"] / 1e50, color="#2ca02c", lw=1.9, label=r"$E_{\rm pwn,p}$ (paper)"
    )
    ax.loglog(
        t_pap, d["paper_e_pwn_b"] / 1e50, color="#1f77b4", lw=1.9, label=r"$E_{\rm pwn,B}$ (paper)"
    )
    ax.loglog(
        t_iso,
        d["iso_e_pwn_e"] / 1e50,
        color="#2ca02c",
        ls="--",
        lw=1.2,
        alpha=0.8,
        label=r"$E_{\rm pwn,p}$ (iso)",
    )
    ax.loglog(
        t_iso,
        d["iso_e_pwn_b"] / 1e50,
        color="#1f77b4",
        ls="--",
        lw=1.2,
        alpha=0.8,
        label=r"$E_{\rm pwn,B}$ (iso)",
    )
    for cname, col in [("E_pwn_p", "#2ca02c"), ("E_pwn_B", "#1f77b4")]:
        tr, vr = _load_ref("fig7_epwn.csv", "energy_erg", curve=cname)
        step = max(1, tr.size // 20)
        ax.plot(
            tr[::step],
            vr[::step] / 1e50,
            "o",
            ms=3.3,
            mfc="none",
            mec=col,
            mew=0.9,
            label="Paper Fig. 7" if cname == "E_pwn_p" else None,
        )
    ax.set_xlim(1.0, 1.05e5)
    ax.set_ylim(1e-4, 0.6)
    ax.set_xlabel("Age $t$ [yr]")
    ax.set_ylabel(r"Internal Energy [$10^{50}\;\mathrm{erg}$]")
    ax.set_title("(a) Particle & Magnetic Energy Reservoirs (vs. Fig. 7)")
    ax.legend(loc="lower right", ncol=2, framealpha=0.88)

    # (b) Power channels (Fig. 6 analog)
    ax = axes[0, 1]
    _phase_lines(ax, d)
    l_psr_plot = np.where(d["paper_l_psr"] > 0.0, d["paper_l_psr"] / 1e40, np.nan)
    ax.loglog(
        t_pap,
        l_psr_plot,
        color="#1f77b4",
        ls="--",
        lw=1.8,
        label=r"$\dot{E}_{\rm psr}$",
    )
    ax.loglog(
        t_pap,
        np.maximum(d["paper_l_syn"], 1e30) / 1e40,
        color="#d62728",
        lw=1.7,
        label=r"$L_{\rm synch}$",
    )
    ax.loglog(
        t_pap,
        np.maximum(d["paper_l_ic"], 1e30) / 1e40,
        color="#ff7f0e",
        lw=1.5,
        label=r"$L_{\rm IC}$",
    )
    l_ad = d["paper_l_ad"]
    ax.loglog(
        t_pap,
        np.where(l_ad > 0, l_ad / 1e40, np.nan),
        color="#2ca02c",
        lw=1.4,
        label=r"$L_{\rm ad} > 0$ (exp.)",
    )
    ax.loglog(
        t_pap,
        np.where(l_ad < 0, -l_ad / 1e40, np.nan),
        color="#2ca02c",
        ls=":",
        lw=1.5,
        label=r"$|L_{\rm ad}|$ (comp.)",
    )
    ax.set_xlim(1.0, 1.05e5)
    ax.set_ylim(1e-7, 2.0)
    ax.set_xlabel("Age $t$ [yr]")
    ax.set_ylabel(r"Power [$10^{40}\;\mathrm{erg\,s^{-1}}$]")
    ax.set_title("(b) Energy Injection, Adiabatic Work & Radiative Power (Fig. 6)")
    ax.legend(loc="lower left", ncol=2, framealpha=0.88)

    # (c) Early multi-band light curves (10 - 4500 yr) vs Fig. 12 top
    ax = axes[1, 0]
    m_e = sed_t <= 4600.0
    band_styles = [
        ("radio", "Radio (10 MHz–100 GHz)", "#d62728"),
        ("mid_ir", "Mid-IR (3.6–160 $\\mu$m)", "#ff7f0e"),
        ("nir_opt", "NIR/Opt", "#bcbd22"),
        ("soft_xray", "Soft X-ray (0.5–10 keV)", "#2ca02c"),
        ("hard_xray", "Hard X-ray (15 keV–10 MeV)", "#1f77b4"),
        ("gev", "GeV (10 MeV–100 GeV)", "#17becf"),
        ("tev", "TeV (50 GeV–50 TeV)", "#9467bd"),
    ]
    for bkey, blab, bcol in band_styles:
        ax.loglog(
            sed_t[m_e], np.maximum(d[f"lum_{bkey}"][m_e], 1e29), color=bcol, lw=1.5, label=blab
        )
    for bkey, bcol in [
        ("radio", "#d62728"),
        ("soft_xray", "#2ca02c"),
        ("hard_xray", "#1f77b4"),
        ("tev", "#9467bd"),
    ]:
        tr, vr = _load_ref("fig12_luminosities.csv", "luminosity_erg_s", phase="early", band=bkey)
        step = max(1, tr.size // 12)
        ax.plot(
            tr[::step],
            vr[::step],
            "o",
            ms=3.2,
            mfc="none",
            mec=bcol,
            mew=0.9,
            label="Paper Fig. 12" if bkey == "radio" else None,
        )
    ax.set_xlim(10.0, 4600.0)
    ax.set_ylim(2e30, 1.5e40)
    ax.set_xlabel("Age $t$ [yr]")
    ax.set_ylabel(r"Band Luminosity [$\mathrm{erg\,s^{-1}}$]")
    ax.set_title("(c) Early Light Curves (iso, 10–4500 yr; vs. Fig. 12 Top)")
    ax.legend(loc="lower right", ncol=2, fontsize=6.9, framealpha=0.88)

    # (d) Late reverberation multi-band light curves (4.5 - 98 kyr) vs Fig. 12 bottom
    ax = axes[1, 1]
    _phase_lines(ax, d)
    m_l = sed_t >= 4400.0
    for bkey, blab, bcol in band_styles:
        ax.loglog(
            sed_t[m_l],
            np.maximum(d[f"paper_lum_{bkey}"][m_l], 1e27),
            color=bcol,
            lw=1.5,
            label=blab,
        )
    for bkey, bcol in [
        ("radio", "#d62728"),
        ("soft_xray", "#2ca02c"),
        ("hard_xray", "#1f77b4"),
        ("tev", "#9467bd"),
    ]:
        tr, vr = _load_ref("fig12_luminosities.csv", "luminosity_erg_s", phase="late", band=bkey)
        step = max(1, tr.size // 14)
        ax.plot(
            tr[::step],
            vr[::step],
            "o",
            ms=3.2,
            mfc="none",
            mec=bcol,
            mew=0.9,
            label="Paper Fig. 12" if bkey == "radio" else None,
        )
    ax.set_xlim(4500.0, 1.02e5)
    ax.set_ylim(1e29, 3e40)
    ax.set_xlabel("Age $t$ [yr]")
    ax.set_ylabel(r"Band Luminosity [$\mathrm{erg\,s^{-1}}$]")
    ax.set_title(r"(d) Reverberation Light Curves (paper $8\pi$ + Step 4; vs. Fig. 12 Bot.)")
    ax.legend(loc="upper right", ncol=2, fontsize=6.8, framealpha=0.90)

    fig.suptitle(
        "Gelfand, Slane & Zhang (2009) — Energetics & Seven-Band Radiative Evolution",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(fig_dir / "fig2_energy_budget_and_luminosities.png", dpi=180)
    plt.close(fig)


def make_fig3(d: np.lib.npyio.NpzFile, fig_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), constrained_layout=True)
    sed_t = d["sed_t_yr"]
    e_edges = d["e_edges_erg"]
    e_centers = d["e_centers_erg"]
    e_gev = e_centers / GEV_TO_ERG
    dln_e = float(np.log(e_edges[1] / e_edges[0]))
    nu = d["nu_grid_hz"]
    e_phot_ev = (H_ERG_S * nu) / (1.602176634e-12)

    epochs = [
        (100.0, "early", "#1f77b4"),
        (950.0, "Crab age", "#2ca02c"),
        (4400.0, "pre-col.", "#ff7f0e"),
        (15800.0, "near 1st comp.", "#d62728"),
        (35000.0, "re-exp.", "#9467bd"),
        (80000.0, "2nd comp.", "#8c564b"),
    ]
    idxs = [int(np.argmin(np.abs(sed_t - t_q))) for t_q, _, _ in epochs]

    def _fmt_age(age_yr: float) -> str:
        return f"{age_yr / 1e3:.2f} kyr" if age_yr >= 2000.0 else f"{age_yr:.0f} yr"

    # (a) Multi-epoch electron spectra E^2 dN/dE
    ax = axes[0, 0]
    for (_tq, role, col), k in zip(epochs, idxs):
        y = (e_centers * d["sed_n_e"][k] / dln_e) / 1e40
        m = y > 1e-4
        ax.loglog(e_gev[m], y[m], color=col, lw=1.6, label=f"{_fmt_age(float(sed_t[k]))} ({role})")
    ax.axvline(511.0e-6, color="0.4", ls=":", lw=1.0)
    ax.axvline(5.0e5, color="0.4", ls=":", lw=1.0)
    ax.set_xlim(1e-8, 2e6)
    ax.set_ylim(1e-2, 2e9)
    ax.set_xlabel("Electron Energy $E$ [GeV]")
    ax.set_ylabel(r"$E^2 \, dN_e / dE$ [$10^{40}\;\mathrm{erg}$]")
    ax.set_title("(a) Multi-Epoch Electron Spectra Across All 4 Phases (Fig. 10)")
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.88)

    # (b) Broadband SEDs: isotropic vs monochromatic synchrotron cutoff
    ax = axes[0, 1]
    for (tq, role, col), k in zip(epochs, idxs):
        tot = d["sed_syn"][k] + d["sed_ic"][k]
        m = tot > 1e27
        ax.loglog(
            e_phot_ev[m], tot[m], color=col, lw=1.6, label=f"{_fmt_age(float(sed_t[k]))} ({role})"
        )
        if abs(tq - 950.0) < 1.0 or abs(tq - 4400.0) < 1.0:
            mono = d["sed_syn_mono"][k] + d["sed_ic"][k]
            mm = mono > 1e27
            ax.loglog(
                e_phot_ev[mm],
                mono[mm],
                color=col,
                ls="--",
                lw=1.0,
                alpha=0.75,
                label="Monochromatic cutoff" if abs(tq - 950.0) < 1.0 else None,
            )
    ax.set_xlim(1e-7, 2e14)
    ax.set_ylim(1e29, 4e40)
    ax.set_xlabel("Photon Energy $h\\nu$ [eV]")
    ax.set_ylabel(r"$\nu L_\nu$ [$\mathrm{erg\,s^{-1}}$]")
    ax.set_title("(b) Broadband Synchrotron + CMB-IC SEDs (iso; Isotropic vs. Cutoff)")
    ax.legend(loc="upper left", ncol=2, fontsize=7.1, framealpha=0.88)

    # (c) Spectral indices alpha_radio, Gamma_X, Delta_alpha (Figs. 13-15)
    ax = axes[1, 0]
    m_r = d["alpha_radio"] != 0.0
    m_x05 = d["gamma_05_10"] > 0.0
    m_x2 = d["gamma_2_10"] > 0.0
    m_both = m_r & m_x05
    alpha_r_plot = np.where(m_r, d["alpha_radio"], np.nan)
    g05_plot = np.where(m_x05, d["gamma_05_10"], np.nan)
    g2_plot = np.where(m_x2, d["gamma_2_10"], np.nan)
    del_a_plot = np.where(m_both, d["alpha_radio"] - (1.0 - d["gamma_05_10"]), np.nan)
    ax.semilogx(
        sed_t,
        alpha_r_plot,
        "o-",
        ms=2.8,
        color="#d62728",
        label=r"$\alpha_{\rm radio}$",
    )
    ax.semilogx(
        sed_t,
        g05_plot,
        "s-",
        ms=2.8,
        color="#2ca02c",
        label=r"$\Gamma_{0.5-10\,\mathrm{keV}}$",
    )
    ax.semilogx(
        sed_t,
        g2_plot,
        "^--",
        ms=2.6,
        color="#1f77b4",
        label=r"$\Gamma_{2-10\,\mathrm{keV}}$",
    )
    ax.semilogx(
        sed_t,
        del_a_plot,
        "d:",
        ms=2.6,
        color="#9467bd",
        label=r"$\Delta\alpha = \alpha_{\rm r} - \alpha_{\rm X}$",
    )
    ax.axvline(950.0, color="0.35", ls="--", lw=0.9)
    ax.axhline(-0.3, color="#d62728", ls=":", lw=0.8, alpha=0.6)
    ax.axhline(1.8, color="#2ca02c", ls=":", lw=0.8, alpha=0.6)
    min_ar = float(np.nanmin(alpha_r_plot))
    max_g05 = float(np.nanmax(g05_plot))
    max_g2 = float(np.nanmax(g2_plot))
    ax.text(
        0.03,
        0.04,
        f"Off-scale compression spikes: $\\min\\,\\alpha_{{\\rm r}}={min_ar:.1f}$, "
        f"$\\max\\,\\Gamma_{{0.5\\text{{-}}10}}={max_g05:.1f}$, "
        f"$\\max\\,\\Gamma_{{2\\text{{-}}10}}={max_g2:.1f}$",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.9,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.78", "alpha": 0.88},
    )
    ax.set_xlim(10.0, 1.0e5)
    ax.set_ylim(-1.2, 4.5)
    ax.set_xlabel("Age $t$ [yr]")
    ax.set_ylabel("Spectral / Photon Index")
    ax.set_title("(c) Radio & X-Ray Spectral Evolution (iso; Figs. 13–15; Crab @ 950 yr)")
    ax.legend(loc="upper left", ncol=2, fontsize=7.5, framealpha=0.88)

    # (d) Chevalier (2005) minimum-energy bias (Figs. 16-17)
    ax = axes[1, 1]
    t_iso = d["iso_t_yr"]
    e_true = np.interp(sed_t, t_iso, d["iso_e_pwn_e"] + d["iso_e_pwn_b"])
    b_true = np.interp(sed_t, t_iso, d["iso_b_pwn_ug"])
    m_c = (d["e_min_chev"] > 0.0) & (d["b_min_chev_ug"] > 0.0)
    b_ratio = np.where(m_c, d["b_min_chev_ug"] / b_true, np.nan)
    e_ratio = np.where(m_c, d["e_min_chev"] / e_true, np.nan)
    ax.loglog(
        sed_t,
        b_ratio,
        "o-",
        ms=3.2,
        color="#1f77b4",
        label=r"$B_{\rm min} / B_{\rm true}$",
    )
    ax.loglog(
        sed_t,
        e_ratio,
        "s-",
        ms=3.2,
        color="#d62728",
        label=r"$E_{\rm min} / E_{\rm true}$",
    )
    ax.axhline(1.0, color="0.3", ls="--", lw=1.0, label="Unbiased (ratio = 1)")
    ax.set_xlim(10.0, 1.0e5)
    ax.set_ylim(1e-2, 50.0)
    ax.set_xlabel("Age $t$ [yr]")
    ax.set_ylabel("Inferred / True Ratio")
    ax.set_title("(d) Chevalier (2005) Minimum-Energy Bias (iso; Figs. 16–17)")
    ax.legend(loc="lower left", framealpha=0.88)

    fig.suptitle(
        "Gelfand, Slane & Zhang (2009) — Particle Spectra, Broadband SEDs "
        "& Equipartition Diagnostics",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(fig_dir / "fig3_broadband_seds_and_spectral_evolution.png", dpi=180)
    plt.close(fig)


def make_fig4(d: np.lib.npyio.NpzFile, fig_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), constrained_layout=True)
    t_iso = d["iso_t_yr"]
    t_pap = d["paper_t_yr"]

    # (a) Rayleigh-Taylor penetration depth vs Fig. 20
    ax = axes[0, 0]
    _phase_lines(ax, d)
    ax.loglog(t_pap, d["paper_r_pwn_pc"], color="#d62728", lw=1.8, label=r"$R_{\rm pwn}$ (paper)")
    h_pap_plot = np.where(d["paper_h_rt_pc"] > 1e-5, d["paper_h_rt_pc"], np.nan)
    ax.loglog(
        t_pap,
        h_pap_plot,
        color="#ff7f0e",
        lw=1.8,
        label=r"$h_{\rm rt}$ (paper)",
    )
    h_iso_plot = np.where(d["iso_h_rt_pc"] > 1e-5, d["iso_h_rt_pc"], np.nan)
    ax.loglog(
        t_iso,
        h_iso_plot,
        color="#1f77b4",
        ls="--",
        lw=1.3,
        label=r"$h_{\rm rt}$ (iso)",
    )
    th, vh = _load_ref("fig20_hrt.csv", "h_rt_pc")
    step = max(1, th.size // 20)
    ax.plot(
        th[::step],
        vh[::step],
        "o",
        ms=3.3,
        mfc="none",
        mec="#ff7f0e",
        mew=0.9,
        label="Paper Fig. 20",
    )
    ax.set_xlim(10.0, 1.05e5)
    ax.set_ylim(1e-4, 30.0)
    ax.set_xlabel("Age $t$ [yr]")
    ax.set_ylabel("Length Scale [pc]")
    ax.set_title("(a) Rayleigh–Taylor Bubble Penetration Depth (vs. Fig. 20)")
    ax.legend(loc="lower right", framealpha=0.88)

    # (b) Unstable RT angular scales (Fig. 18)
    ax = axes[0, 1]
    _phase_lines(ax, d)
    mc = d["paper_theta_crit_deg"] > 0.0
    th_c = np.where(mc, d["paper_theta_crit_deg"], np.nan)
    th_m = np.where(mc, d["paper_theta_max_deg"], np.nan)
    ax.loglog(t_pap, th_c, color="#d62728", lw=1.5, label=r"$\theta_{\rm crit}$ (min unstable)")
    ax.loglog(
        t_pap,
        th_m,
        color="#1f77b4",
        lw=1.5,
        label=r"$\theta_{\rm max} = 2\theta_{\rm crit}$ (fastest)",
    )
    ax.axhline(180.0, color="0.4", ls="--", lw=0.9, label=r"Global limit ($180^\circ$)")
    ax.set_xlim(1.0, 1.05e5)
    ax.set_ylim(1e-3, 1e3)
    ax.set_xlabel("Age $t$ [yr]")
    ax.set_ylabel("Angular Scale [deg]")
    ax.set_title("(b) Magnetized Rayleigh–Taylor Unstable Angular Scales (Fig. 18)")
    ax.legend(loc="lower left", framealpha=0.88)

    # (c) Klein-Nishina IC suppression factor f(E) (Fig. 1)
    ax = axes[1, 0]
    e_gev = d["e_centers_erg"] / GEV_TO_ERG
    f_kn = d["f_kn_grid"]
    m_rel = e_gev >= 0.1  # >= 100 MeV ultra-relativistic domain
    ax.loglog(
        e_gev[m_rel], f_kn[m_rel], color="#1f77b4", lw=2.0, label=r"Exact BG KN $f(E)$ on CMB"
    )
    ax.axhline(1.0, color="0.45", ls="--", lw=1.0, label="Thomson limit $f(E) = 1$")
    ax.axvline(5.0e5, color="#d62728", ls=":", lw=1.1, label=r"$E_{e,\max} = 500\;\mathrm{TeV}$")
    ax.set_xlim(0.1, 2.0e6)
    ax.set_ylim(1e-2, 1.5)
    ax.set_xlabel("Electron Energy $E$ [GeV]")
    ax.set_ylabel(r"$f(E) = P_{\rm IC}(E) / P_{\rm IC,Thomson}(E)$")
    ax.set_title("(c) Exact Blumenthal–Gould Klein–Nishina Suppression on CMB (Fig. 1)")
    ax.legend(loc="lower left", framealpha=0.88)

    # (d) Global conservation & convergence audit bar chart
    ax = axes[1, 1]
    time_conv = max(
        abs(float(d[f"iso_{k}"]) - float(d[f"coarse_{k}"])) / float(d[f"iso_{k}"])
        for k in ("t_col_yr", "t_comp1_yr", "t_reexp_yr")
    )
    peak_conv = max(
        abs(float(d[f"iso_{k}"]) - float(d[f"coarse_{k}"])) / float(d[f"iso_{k}"])
        for k in ("r_min1_pc", "b_max1_ug", "p_max1", "r_reexp_pc")
    )
    labels = [
        "Momentum resid (iso)",
        "Internal E resid (iso)",
        r"Mech. $P\,dV$ resid (iso $24\pi$)",
        r"Mech. $P\,dV$ defect (paper $8\pi$)",
        "Coarse/fine peak diff",
        "Coarse/fine time diff",
    ]
    vals = [
        max(float(d["iso_mom_resid"]), 1e-16),
        max(float(d["iso_e_int_resid"]), 1e-16),
        max(float(d["iso_e_mech_resid"]), 1e-16),
        max(float(d["paper_e_mech_resid"]), 1e-16),
        max(peak_conv, 1e-16),
        max(time_conv, 1e-16),
    ]
    cols = ["#2ca02c", "#2ca02c", "#1f77b4", "#d62728", "#ff7f0e", "#9467bd"]
    tols = [5.0e-3, 1.0e-4, 1.0e-2, None, 5.0e-2, 2.0e-2]
    ypos = np.arange(len(labels))
    bars = ax.barh(ypos, vals, color=cols, alpha=0.88, height=0.60)
    ax.set_xscale("log")
    ax.set_xlim(1e-17, 1e4)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels)
    tol_labeled = False
    for y_i, tol in zip(ypos, tols):
        if tol is not None:
            ax.plot(
                [tol, tol],
                [y_i - 0.36, y_i + 0.36],
                color="k",
                lw=1.8,
                label="Per-check tol." if not tol_labeled else None,
            )
            tol_labeled = True
    for bar, v, tol in zip(bars, vals, tols):
        anchor_x = max(v, tol) * 2.2 if tol is not None else v * 2.2
        suffix = f" (<{tol:.0e})" if tol is not None else " (audit)"
        ax.text(
            anchor_x,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:.1e}{suffix}",
            va="center",
            fontsize=7.3,
        )
    ax.set_xlabel("Relative Residual / Convergence Error")
    ax.set_title("(d) Global Conservation, Closure Audit & Grid Convergence")
    ax.legend(loc="lower right", framealpha=0.88)

    fig.suptitle(
        "Gelfand, Slane & Zhang (2009) — Rayleigh–Taylor Diagnostics, "
        "KN Cooling & Conservation Audit",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(fig_dir / "fig4_rayleigh_taylor_and_conservation_audit.png", dpi=180)
    plt.close(fig)


def generate_figures(out_dir: Path) -> None:
    _style()
    d = np.load(out_dir / "results.npz")
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    make_fig1(d, fig_dir)
    make_fig2(d, fig_dir)
    make_fig3(d, fig_dir)
    make_fig4(d, fig_dir)
    print(f"Wrote 4 figures to {fig_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out)
    generate_figures(out_dir)


if __name__ == "__main__":
    main()
