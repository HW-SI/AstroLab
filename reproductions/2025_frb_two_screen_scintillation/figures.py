"""Plotting suite for the Nimmo, Pleunis et al. (2025) FRB 20221022A reproduction.

Generates:
- outputs/fig3_emission_size.png             : Emission size vs host-screen distance (Fig. 3)
- outputs/figED4_galactic_lens.png           : Emission size vs Galactic distance (ED Fig. 4)
- outputs/fig2_scintillation_acf_scaling.png : Masked ACF, nu^alpha & m(nu) (Figs. 1 & 2)
- outputs/fig_diagnostics.png                : MC decoherence, Case b/c, channel & ED3 suite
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

REF_DIR = Path(__file__).resolve().parent / "reference"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "legend.fontsize": 8.4,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.linewidth": 1.1,
    }
)


def _load_ref_csv(
    path: Path, key_col: str, x_col: str, y_col: str
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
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


def plot_fig3(res: dict[str, np.ndarray], summary: dict[str, object], out_dir: Path) -> None:
    """Figure 3: Lateral emission region size R vs FRB-to-host-screen distance h."""
    fig, ax = plt.subplots(figsize=(8.2, 5.6), dpi=180)
    h = res["h_grid_kpc"]
    bmk = summary["benchmarks"]

    # Reference shock-maser & pulsar bands (in true physical coordinates).
    ax.axhspan(
        m.R_EM_SHOCK_KM[0],
        m.R_EM_SHOCK_KM[1],
        color="#f59e0b",
        alpha=0.28,
        label=r"Margalit et al. (2020) shock ($10^7\text{–}10^8\,\mathrm{km}$)",
    )
    ax.axhspan(
        100.0,
        m.PULSAR_23P5S_KM,
        color="#a855f7",
        alpha=0.20,
        label=r"23.5 s pulsar guide ($\lesssim 1.16\times 10^4\,\mathrm{km}$)",
    )
    ax.axhline(m.CRAB_BAND_KM[0], color="#1e293b", lw=1.0, ls="--", label="Crab (Lin et al. 2023)")
    ax.axhline(m.CRAB_BAND_KM[1], color="#1e293b", lw=1.0, ls="--")
    ax.axhline(m.VELA_SIZE_KM, color="#64748b", lw=1.0, ls="-", label="Vela (Gwinn et al. 2012)")

    # Excluded host-screen distance region (h > h_max_coh).
    h_coh = float(bmk["h_max_coh_v1_kpc"])
    ax.axvspan(
        h_coh, 600.0, facecolor="#e2e8f0", edgecolor="#1e293b", hatch="x", alpha=0.55, zorder=1
    )
    ax.axvline(m.H_HOST_DIAM_KPC, color="#0f766e", lw=2.2, label="Apparent host diameter (11 kpc)")
    lbl_coh = (
        rf"Two-screen bound ($d_{{\oplus s_1}}=0.64\,\mathrm{{kpc}}"
        rf" \Rightarrow {h_coh:.1f}\,\mathrm{{kpc}}$)"
    )
    ax.axvline(h_coh, color="#ec4899", lw=2.2, label=lbl_coh)

    # Paper Fig. 3 vector reference points if available.
    ref = _load_ref_csv(REF_DIR / "fig3_paper_curves.csv", "curve", "h_kpc", "r_km")
    if "central" in ref:
        ax.loglog(
            *ref["central"],
            "o",
            ms=3.2,
            color="#15803d",
            alpha=0.45,
            label="Paper Fig. 3 PDF reference",
            zorder=4,
        )

    ax.loglog(
        h,
        res["r_v1_central_km"],
        color="#22c55e",
        lw=2.5,
        label=r"v1: $\Delta\nu_{s_2}=124\pm8\,\mathrm{kHz}$, $m_{s_2}=0.78\pm0.07$",
        zorder=5,
    )
    ax.loglog(
        h,
        res["r_v1_lo3_km"],
        color="#22c55e",
        lw=1.1,
        ls="--",
        alpha=0.85,
        label=r"v1 $\pm 3\sigma$ bounds",
    )
    ax.loglog(h, res["r_v1_hi3_km"], color="#22c55e", lw=1.1, ls="--", alpha=0.85)
    ax.loglog(
        h,
        res["r_journal_central_km"],
        color="#0284c7",
        lw=1.3,
        ls=":",
        label=r"Journal: $\Delta\nu_{s_2}=128\,\mathrm{kHz}$",
        zorder=5,
    )

    r11_txt = (
        rf"At $11\,\mathrm{{kpc}}$: "
        rf"$R \simeq {bmk['r_at_11kpc_v1_km']/1e4:.2f}\times 10^4\,\mathrm{{km}}$"
    )
    ax.annotate(
        r11_txt,
        xy=(11.0, bmk["r_at_11kpc_v1_km"]),
        xytext=(0.06, 4.5e4),
        arrowprops={"arrowstyle": "->", "color": "#0f172a", "lw": 1.1},
        fontsize=8.8,
        fontweight="bold",
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "alpha": 0.9,
            "edgecolor": "#cbd5e1",
        },
    )

    ax.set_xlim(5e-6, 5e2)
    ax.set_ylim(1e2, 5e5)
    ax.set_xlabel("Distance between FRB source and extragalactic screen $h$ (kpc)")
    ax.set_ylabel(r"Lateral emission region size $R_{\mathrm{em}}$ (km)")
    ax.set_title(
        "Fig. 3: Two-Screen Scintillation Constraint on FRB 20221022A Emission Size", pad=10
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.38), ncol=2, frameon=True, fontsize=8.0)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_emission_size.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig_ed4(res: dict[str, np.ndarray], summary: dict[str, object], out_dir: Path) -> None:
    """Extended Data Figure 4: Lateral emission size vs Galactic screen distance g."""
    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=180)
    g = res["g_grid_kpc"]
    bmk = summary["benchmarks"]
    g_brk = float(bmk["g_break_v1_kpc"])

    ax.axhspan(
        m.R_EM_SHOCK_KM[0],
        m.R_EM_SHOCK_KM[1],
        color="#f59e0b",
        alpha=0.30,
        label="Margalit et al. (2020) shocks",
    )
    ax.axvspan(
        1e-2,
        g_brk,
        facecolor="#e2e8f0",
        edgecolor="#334155",
        hatch="x",
        alpha=0.45,
        label=rf"$P/g > 11\,\mathrm{{kpc}}$ ($g < {g_brk:.2f}\,\mathrm{{kpc}}$)",
    )
    ax.fill_between(
        g,
        1e2,
        res["r_ed4_clipped_km"],
        color="#22c55e",
        alpha=0.28,
        label=r"Host-capped allowed $R[\min(11\,\mathrm{kpc}, P/g)]$",
    )
    ax.loglog(g, res["r_ed4_clipped_km"], color="#15803d", lw=2.3)
    ax.loglog(
        g,
        res["r_ed4_unclipped_km"],
        color="#0f766e",
        lw=1.7,
        ls="--",
        label="Coherence-only envelope $R(P/g)$",
    )
    ax.axvline(
        m.G_NE2001_KPC, color="#111111", lw=2.2, label=f"NE2001 estimate ({m.G_NE2001_KPC} kpc)"
    )

    ax.set_xlim(1e-2, 5.0)
    ax.set_ylim(1e2, 1e6)
    ax.set_xlabel(r"Galactic screen distance $g = d_{\oplus s_1}$ (kpc)")
    ax.set_ylabel(r"Lateral emission region size $R_{\mathrm{em}}$ (km)")
    ax.set_title("ED Fig. 4: Dependence of Emission-Size Bound on Galactic Lens Distance")
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.9)
    fig.tight_layout()
    fig.savefig(out_dir / "figED4_galactic_lens.png")
    plt.close(fig)


def plot_fig2_acf(res: dict[str, np.ndarray], summary: dict[str, object], out_dir: Path) -> None:
    """Figures 1 & 2 synthetic estimator reproduction: masked ACF, nu^alpha & m(nu)."""
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), dpi=180)

    # Panel (a): Synthetic full-band two-screen + ripple masked ACF & Triple-Lorentzian fit.
    ax = axes[0, 0]
    u = res["fb_lags_khz"]
    u_sym = np.concatenate([-u[::-1], u])
    acf_sym = np.concatenate([res["fb_acf"][::-1], res["fb_acf"]])
    fit_sym = np.concatenate([res["fb_fit"][::-1], res["fb_fit"]])
    ax.plot(
        u_sym, acf_sym, color="#f59e0b", lw=1.2, alpha=0.85, label="Synthetic 2-screen + ripple ACF"
    )
    ax.plot(u_sym, fit_sym, color="#111111", lw=1.9, label="Triple-Lorentzian fit")
    g_fit = res["fb_gammas_khz"]
    m_fit = res["fb_mods"]
    l1 = m.sc.lorentzian_mixture(u_sym * m.sc.KHZ_TO_HZ, [g_fit[0] * m.sc.KHZ_TO_HZ], [m_fit[0]])
    l2 = m.sc.lorentzian_mixture(u_sym * m.sc.KHZ_TO_HZ, [g_fit[1] * m.sc.KHZ_TO_HZ], [m_fit[1]])
    ax.plot(
        u_sym,
        l1,
        color="#6366f1",
        lw=1.4,
        label=rf"Narrow: $\gamma_1={g_fit[0]:.2f}\,\mathrm{{kHz}}, m_1={m_fit[0]:.2f}$",
    )
    ax.plot(
        u_sym,
        l2,
        color="#0f8a8a",
        lw=1.4,
        label=rf"Broad: $\gamma_2={g_fit[1]:.1f}\,\mathrm{{kHz}}, m_2={m_fit[1]:.2f}$",
    )
    ax.set_xlim(-450.0, 450.0)
    ax.set_ylim(-0.1, 2.85)
    ax.set_xlabel("Frequency lag (kHz)")
    ax.set_ylabel("Autocorrelation power")
    ax.set_title("(a) Synthetic Full-Band Masked ACF & Cross-Term ($m_1 > 1$)")
    ax.legend(loc="upper right", frameon=True, fontsize=7.6)

    # Panel (b): Frequency-resolved broad bandwidth recovery vs nu^4 & observed slope.
    ax = axes[0, 1]
    nu = res["nu_grid_mhz"]
    f_sub = res["subband_freqs_mhz"]
    bw_med = np.median(res["rec_bw_masked_khz"], axis=0)
    bw_iqr = 0.5 * (
        np.percentile(res["rec_bw_masked_khz"], 84, axis=0)
        - np.percentile(res["rec_bw_masked_khz"], 16, axis=0)
    )
    ax.plot(
        nu,
        m.B2_V1_KHZ * ((nu / m.NU_REF_MHZ) ** 4),
        color="#0f8a8a",
        lw=2.0,
        label=r"Injected $\Delta\nu \propto \nu^4$",
    )
    ax.plot(
        nu,
        res["b2_nu_khz"],
        color="#dc2626",
        lw=1.7,
        ls="--",
        label=r"Paper v1 fit: $\nu^{3.1}$ ($124\,\mathrm{kHz}$)",
    )
    ax.errorbar(
        f_sub,
        bw_med,
        yerr=bw_iqr,
        fmt="o",
        ms=5,
        capsize=3,
        color="#111111",
        label="Masked synthetic recovery (median ± 1σ)",
    )
    ax.axhline(390.625, color="#d97706", lw=1.2, ls=":", label="CHIME coarse scallop (390.6 kHz)")
    ax.set_xlim(400.0, 800.0)
    ax.set_ylim(0.0, 430.0)
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel(r"Decorrelation bandwidth $\Delta\nu_{s_2}$ (kHz)")
    ax.set_title("(b) Broad-Component Bandwidth Scaling & Masked Recovery")
    ax.legend(loc="upper left", frameon=True, fontsize=7.6)

    # Panel (c): Partial-resolution bandwidth modification (Eqs. 25-27, local slopes 3.61 vs 2.83).
    ax = axes[1, 0]
    ax.loglog(
        nu,
        res["b0_nu4_khz"],
        color="#64748b",
        lw=1.5,
        ls=":",
        label=r"Unresolved intrinsic $B_0 \propto \nu^4$",
    )
    ax.loglog(
        nu,
        res["b_res_src_khz"],
        color="#15803d",
        lw=2.1,
        label=r"Source resolving (Eq. 26; slope $3.61$ at $600\,\mathrm{MHz}$)",
    )
    ax.loglog(
        nu,
        res["b_res_scr_khz"],
        color="#ec4899",
        lw=2.1,
        ls="--",
        label=r"Two screens resolving (Eq. 27; slope $2.83$ at $600\,\mathrm{MHz}$)",
    )
    ax.loglog(
        nu,
        res["b2_nu_khz"],
        color="#dc2626",
        lw=1.4,
        ls="-.",
        label=r"Observed v1 trend ($\nu^{3.1}$)",
    )
    ax.set_xlim(400.0, 800.0)
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("Apparent scintillation bandwidth (kHz)")
    ax.set_title("(c) Partial-Resolution Bandwidth Flattening (Eqs. 25–27)")
    ax.legend(loc="upper left", frameon=True, fontsize=7.5)

    # Panel (d): Frequency-dependent modulation index m_2(nu): Eq. 22 vs Eq. 24 + synthetic points.
    ax = axes[1, 1]
    m_med = np.median(res["rec_m_masked"], axis=0)
    m_iqr = 0.5 * (
        np.percentile(res["rec_m_masked"], 84, axis=0)
        - np.percentile(res["rec_m_masked"], 16, axis=0)
    )
    ax.plot(
        nu,
        res["m2_source_model"],
        color="#15803d",
        lw=2.3,
        label="Emission region resolving (Eq. 22)",
    )
    ax.plot(
        nu,
        res["m2_screen_model"],
        color="#ec4899",
        lw=2.3,
        ls="--",
        label="Two screens resolving (Eq. 24)",
    )
    ax.errorbar(
        f_sub,
        m_med,
        yerr=m_iqr,
        fmt="s",
        ms=4.8,
        capsize=3,
        color="#d97706",
        label=r"Constant-$m=0.78$ synthetic control",
    )
    ax.axhline(m.M2_V1, color="#64748b", lw=1.0, ls=":")
    ax.set_xlim(400.0, 800.0)
    ax.set_ylim(0.50, 1.02)
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel(r"Broad modulation index $m_{s_2}$")
    ax.set_title("(d) Competing Modulation Trends vs. Frequency (cf. Fig. 2)")
    ax.legend(loc="lower right", frameon=True, fontsize=7.8)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_scintillation_acf_scaling.png")
    plt.close(fig)


def plot_diagnostics(res: dict[str, np.ndarray], summary: dict[str, object], out_dir: Path) -> None:
    """4-panel diagnostics: MC decoherence, m_min sensitivity, channel attenuation, ED3."""
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6), dpi=180)

    # Panel (a): 2D isotropic vs 1D sheet Gaussian finite-source decoherence MC check.
    ax = axes[0, 0]
    rc = res["r_chi_grid"]
    ax.loglog(
        rc,
        res["m_2d_exact"],
        color="#0f8a8a",
        lw=2.2,
        label=r"2D isotropic: $(1 + 4R^2/\chi^2)^{-1/2}$",
    )
    ax.loglog(
        rc, res["m_2d_mc"], "o", ms=4.2, color="#0f8a8a", alpha=0.75, label="2D MC Gaussian pairs"
    )
    ax.loglog(
        rc,
        res["m_1d_exact"],
        color="#d97706",
        lw=2.2,
        ls="--",
        label=r"1D sheet: $(1 + 4R^2/\chi^2)^{-1/4}$",
    )
    ax.loglog(
        rc, res["m_1d_mc"], "s", ms=4.0, color="#d97706", alpha=0.75, label="1D MC Gaussian pairs"
    )
    ax.axvline(0.5, color="#64748b", lw=1.0, ls=":")
    ax.set_xlabel(r"Normalized source size $R / \chi$")
    ax.set_ylabel("Modulation index $m$")
    ax.set_title("(a) Finite-Source Decoherence: Analytic vs. Direct MC")
    ax.legend(loc="lower left", frameon=True, fontsize=7.6)

    # Panel (b): Unresolved Cases (b) & (c) sensitivity to threshold m_min (cf. ED Fig. 5).
    ax = axes[0, 1]
    mm = res["m_min_grid"]
    ax.semilogy(
        mm,
        res["h_shock_caseb_mpc"],
        color="#15803d",
        lw=2.2,
        label=r"Case (b): $124\,\mathrm{kHz}$ host (unresolved)",
    )
    ax.semilogy(
        mm,
        res["h_shock_casec_mpc"],
        color="#2563eb",
        lw=2.2,
        ls="--",
        label=r"Case (c): $6\,\mathrm{kHz}$ host (unresolved)",
    )
    ax.axhline(
        m.D_SOURCE_MPC,
        color="#dc2626",
        lw=1.5,
        ls=":",
        label=rf"Source distance $D = {m.D_SOURCE_MPC:.1f}\,\mathrm{{Mpc}}$",
    )
    ax.axvline(0.996, color="#64748b", lw=1.0, ls="-.")
    ax.text(0.985, 2.0, r"$m_{\min}=0.996$", rotation=90, fontsize=8.0, color="#475569")
    ax.set_xlim(0.90, 1.0)
    ax.set_ylim(0.1, 2e3)
    ax.set_xlabel(r"Assumed unresolved lower bound $m_{\min}$")
    ax.set_ylabel("Required host-screen distance for shocks (Mpc)")
    ax.set_title(r"(b) Case (b)/(c) Threshold Sensitivity ($R \geq 1.1\times 10^5\,\mathrm{km}$)")
    ax.legend(loc="upper left", frameon=True, fontsize=7.6)

    # Panel (c): Finite-channel top-hat averaging attenuation.
    ax = axes[1, 0]
    q = res["q_ch_grid"]
    ax.semilogx(
        q,
        np.sqrt(res["att_ch"]),
        color="#0f8a8a",
        lw=2.3,
        label=r"Exact $\sqrt{2\arctan q / q - \ln(1+q^2)/q^2}$",
    )
    q_lo = m.DF_CHIME_HZ / (0.202 * m.sc.KHZ_TO_HZ)
    q_600 = m.DF_CHIME_HZ / (6.0 * m.sc.KHZ_TO_HZ)
    ax.axvline(
        q_600,
        color="#15803d",
        lw=1.3,
        ls="--",
        label=rf"$6\,\mathrm{{kHz}}$ @ 600 MHz ($q={q_600:.2f}$)",
    )
    ax.axvline(
        q_lo,
        color="#dc2626",
        lw=1.3,
        ls=":",
        label=rf"$0.2\,\mathrm{{kHz}}$ @ 411 MHz ($q={q_lo:.1f}$, unresolved)",
    )
    ax.set_xlabel(r"Channel-to-bandwidth ratio $q = \delta\nu / \Delta\nu_{\mathrm{dc}}$")
    ax.set_ylabel("Apparent modulation factor $m_{\\mathrm{ch}}$")
    ax.set_title("(c) Finite-Channel Top-Hat Attenuation")
    ax.legend(loc="lower left", frameon=True, fontsize=7.6)

    # Panel (d): Masked vs unmasked synthetic ensemble recovery (cf. Journal ED Fig. 3).
    ax = axes[1, 1]
    ens = summary["synthetic_ensemble"]
    lbl_u = (
        f"Unmasked (med {ens['median_b600_unmasked_khz']:.1f} kHz, "
        f"α={ens['median_alpha_unmasked']:.2f})"
    )
    lbl_m = (
        f"RFI-masked (med {ens['median_b600_masked_khz']:.1f} kHz, "
        f"α={ens['median_alpha_masked']:.2f})"
    )
    ax.scatter(
        res["ens_b600_unmasked"],
        res["ens_alpha_unmasked"],
        s=28,
        alpha=0.75,
        color="#0f8a8a",
        label=lbl_u,
    )
    ax.scatter(
        res["ens_b600_masked"],
        res["ens_alpha_masked"],
        s=28,
        marker="s",
        alpha=0.75,
        color="#dc2626",
        label=lbl_m,
    )
    ax.axvline(m.B2_V1_KHZ, color="#111111", lw=1.2, ls="--")
    ax.axhline(
        4.0,
        color="#111111",
        lw=1.2,
        ls="--",
        label=r"True injected ($124\,\mathrm{kHz}$, $\alpha=4.0$)",
    )
    ax.set_xlabel(r"Recovered $\Delta\nu_{\mathrm{dc}}(600\,\mathrm{MHz})$ (kHz)")
    ax.set_ylabel(r"Recovered frequency exponent $\alpha$")
    ax.set_title("(d) Synthetic Ensemble Bias Control (cf. Journal ED Fig. 3)")
    ax.legend(loc="best", frameon=True, fontsize=7.4)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_diagnostics.png")
    plt.close(fig)


def generate_all_figures(out_dir: Path) -> None:
    """Load saved outputs and render all target and diagnostic figures."""
    with np.load(out_dir / "results.npz") as data:
        res = {k: data[k] for k in data.files}
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    plot_fig3(res, summary, out_dir)
    plot_fig_ed4(res, summary, out_dir)
    plot_fig2_acf(res, summary, out_dir)
    plot_diagnostics(res, summary, out_dir)
