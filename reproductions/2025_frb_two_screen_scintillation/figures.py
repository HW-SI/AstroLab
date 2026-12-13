"""Plotting suite for the Nimmo, Pleunis et al. (2025) FRB 20221022A reproduction.

Generates:
- outputs/fig3_emission_size.png             : Emission size vs host-screen distance (Fig. 3)
- outputs/figED4_galactic_lens.png           : Emission size vs Galactic distance (ED Fig. 4)
- outputs/fig2_scintillation_acf_scaling.png : 2-screen ACF ensemble, nu^alpha & m(nu) (Figs. 1 & 2)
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
        "legend.fontsize": 8.2,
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
    fig, ax = plt.subplots(figsize=(8.4, 5.8), dpi=180)
    h = res["h_grid_kpc"]
    bmk = summary["benchmarks"]

    # Reference shock-maser & pulsar bands (in true physical lateral-size coordinates).
    lbl_shock = (
        r"Margalit+ (2020) shocks: $r_{\rm sh}=10^7\text{–}10^8\,\mathrm{km}$ "
        r"($R_{\rm em}=1.10\text{–}3.46\times 10^5\,\mathrm{km}$)"
    )
    ax.axhspan(m.R_EM_SHOCK_KM[0], m.R_EM_SHOCK_KM[1], color="#f59e0b", alpha=0.28, label=lbl_shock)
    ax.axhspan(
        100.0,
        m.PULSAR_23P5S_KM,
        color="#a855f7",
        alpha=0.18,
        label=r"23.5 s pulsar guide ($\lesssim 1.16\times 10^4\,\mathrm{km}$)",
    )
    ax.axhline(m.CRAB_BAND_KM[0], color="#1e293b", lw=1.0, ls="--", label="Crab (Lin et al. 2023)")
    ax.axhline(m.CRAB_BAND_KM[1], color="#1e293b", lw=1.0, ls="--")
    ax.axhline(m.VELA_SIZE_KM, color="#64748b", lw=1.0, ls="-", label="Vela (Gwinn et al. 2012)")

    # Clearly distinguish host-diameter prior (h > 11 kpc) from two-screen bound (h > 13.7 kpc).
    h_coh = float(bmk["h_max_coh_v1_kpc"])
    ax.axvspan(m.H_HOST_DIAM_KPC, h_coh, facecolor="#cbd5e1", alpha=0.35, zorder=1)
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
            alpha=0.55,
            label="Paper Fig. 3 PDF reference",
            zorder=4,
        )

    ax.loglog(
        h,
        res["r_v1_central_km"],
        color="#22c55e",
        lw=2.4,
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
        label=r"Paper $\pm 3\sigma$ parameter-extreme envelope",
    )
    ax.loglog(h, res["r_v1_hi3_km"], color="#22c55e", lw=1.1, ls="--", alpha=0.85)
    ax.loglog(
        h,
        res["r_journal_central_km"],
        color="#0284c7",
        lw=1.3,
        ls=":",
        label=r"Journal: $\Delta\nu_{s_2}=128\,\mathrm{kHz}$ (+1.6%)",
        zorder=5,
    )

    r11_txt = (
        rf"At $11\,\mathrm{{kpc}}$: "
        rf"$R \simeq {bmk['r_at_11kpc_v1_km']/1e4:.2f}\times 10^4\,\mathrm{{km}}$"
    )
    ax.annotate(
        r11_txt,
        xy=(11.0, bmk["r_at_11kpc_v1_km"]),
        xytext=(0.04, 4.8e4),
        arrowprops={"arrowstyle": "->", "color": "#0f172a", "lw": 1.1},
        fontsize=8.6,
        fontweight="bold",
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "alpha": 0.92,
            "edgecolor": "#cbd5e1",
        },
    )

    # Residual inset: v1 vs PDF vector reference (ppm) and Journal (+1.60%) offset.
    if "central" in ref:
        ax_in = ax.inset_axes([0.55, 0.08, 0.30, 0.22])
        hx, ry = ref["central"]
        r_mod = np.exp(np.interp(np.log(hx), np.log(h), np.log(res["r_v1_central_km"])))
        r_jrn = np.exp(np.interp(np.log(hx), np.log(h), np.log(res["r_journal_central_km"])))
        ax_in.semilogx(hx, 100.0 * (r_mod / ry - 1.0), "o-", ms=2.4, lw=1.0, color="#15803d")
        ax_in.semilogx(hx, 100.0 * (r_jrn / ry - 1.0), "--", lw=1.1, color="#0284c7")
        ax_in.axhline(0.0, color="#94a3b8", lw=0.7)
        ax_in.set_ylim(-0.5, 2.7)
        ax_in.set_ylabel(r"$\Delta R/R$ (%)", fontsize=7.5)
        ax_in.text(
            0.5,
            0.84,
            "vs PDF (v1: 0%, Journal: +1.6%)",
            transform=ax_in.transAxes,
            ha="center",
            fontsize=6.9,
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "alpha": 0.9, "lw": 0.0},
        )
        ax_in.tick_params(labelsize=7.0)
        ax_in.set_facecolor("white")

    ax.set_xlim(5e-6, 5e2)
    ax.set_ylim(1e2, 5e5)
    ax.set_xlabel("Distance between FRB source and extragalactic screen $h$ (kpc)")
    ax.set_ylabel(r"Lateral emission region size $R_{\mathrm{em}}$ (km)")
    ax.set_title(
        "Fig. 3: Two-Screen Scintillation Constraint on FRB 20221022A Emission Size", pad=12
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.41), ncol=2, frameon=True, fontsize=7.8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_emission_size.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig_ed4(res: dict[str, np.ndarray], summary: dict[str, object], out_dir: Path) -> None:
    """Extended Data Figure 4: Lateral emission size vs Galactic screen distance g."""
    fig, ax = plt.subplots(figsize=(6.6, 5.5), dpi=180)
    g = res["g_grid_kpc"]
    bmk = summary["benchmarks"]
    g_brk = float(bmk["g_break_v1_kpc"])

    ax.axhspan(
        m.R_EM_SHOCK_KM[0],
        m.R_EM_SHOCK_KM[1],
        color="#f59e0b",
        alpha=0.30,
        label=r"Margalit+ (2020) shocks ($1.10\text{–}3.46\times 10^5\,\mathrm{km}$)",
    )
    lbl_prior = (
        rf"Host-depth prior exceeded: $P/g > 11\,\mathrm{{kpc}}$ "
        rf"($g < {g_brk:.2f}\,\mathrm{{kpc}}$)"
    )
    ax.axvspan(
        1e-2,
        g_brk,
        facecolor="#e2e8f0",
        edgecolor="#475569",
        hatch="/",
        alpha=0.40,
        label=lbl_prior,
    )
    # Paper unclipped green envelope vs our added host-capped region.
    ax.fill_between(
        g,
        res["r_ed4_clipped_km"],
        res["r_ed4_unclipped_km"],
        color="#86efac",
        alpha=0.22,
        label="Paper coherence-only region ($h = P/g$)",
    )
    ax.fill_between(
        g,
        1e2,
        res["r_ed4_clipped_km"],
        color="#22c55e",
        alpha=0.32,
        label=r"Added host-capped bound $R[\min(11\,\mathrm{kpc}, P/g)]$",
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
    ref = _load_ref_csv(REF_DIR / "figED4_paper_curves.csv", "curve", "g_kpc", "r_km")
    if "coherence_envelope" in ref:
        ax.loglog(
            *ref["coherence_envelope"],
            "o",
            ms=3.0,
            color="#0f766e",
            alpha=0.55,
            label="Paper ED Fig. 4 PDF reference",
        )
    ax.axvline(
        m.G_NE2001_KPC, color="#111111", lw=2.2, label=f"NE2001 estimate ({m.G_NE2001_KPC} kpc)"
    )

    ax.set_xlim(1e-2, 5.0)
    ax.set_ylim(1e2, 1e6)
    ax.set_xlabel(r"Galactic screen distance $g = d_{\oplus s_1}$ (kpc)")
    ax.set_ylabel(r"Lateral emission region size $R_{\mathrm{em}}$ (km)")
    ax.set_title("ED Fig. 4: Dependence of Emission-Size Bound on Galactic Lens Distance")
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_dir / "figED4_galactic_lens.png")
    plt.close(fig)


def plot_fig2_acf(res: dict[str, np.ndarray], summary: dict[str, object], out_dir: Path) -> None:
    """Figures 1 & 2 synthetic estimator reproduction: 2-screen ACF, nu^alpha & m(nu)."""
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.8), dpi=180)

    # Panel (a): Two-screen short-lag masked ACF ensemble median & 2-Lorentzian + baseline fit.
    ax = axes[0, 0]
    u = res["fb_lags_khz"]
    u_sym = np.concatenate([-u[::-1], u])
    acf_sym = np.concatenate([res["fb_acf"][::-1], res["fb_acf"]])
    q16_sym = np.concatenate([res["fb_acf_q16"][::-1], res["fb_acf_q16"]])
    q84_sym = np.concatenate([res["fb_acf_q84"][::-1], res["fb_acf_q84"]])
    fit_sym = np.concatenate([res["fb_fit"][::-1], res["fb_fit"]])
    ax.fill_between(
        u_sym, q16_sym, q84_sym, color="#f59e0b", alpha=0.22, label="2-screen ensemble (16–84%)"
    )
    ax.plot(u_sym, acf_sym, color="#d97706", lw=1.3, label="Ensemble-median masked ACF")
    ax.plot(u_sym, fit_sym, color="#111111", lw=1.9, label="2-Lorentzian + baseline fit")
    g_fit = res["fb_gammas_khz"]
    m_fit = res["fb_mods"]
    l1 = m.sc.lorentzian_mixture(u_sym * m.sc.KHZ_TO_HZ, [g_fit[0] * m.sc.KHZ_TO_HZ], [m_fit[0]])
    l2 = m.sc.lorentzian_mixture(u_sym * m.sc.KHZ_TO_HZ, [g_fit[1] * m.sc.KHZ_TO_HZ], [m_fit[1]])
    ax.plot(
        u_sym,
        l1,
        color="#6366f1",
        lw=1.4,
        label=rf"Narrow (inj 3.18): $\gamma_1={g_fit[0]:.2f}\,\mathrm{{kHz}}, m_1={m_fit[0]:.2f}$",
    )
    ax.plot(
        u_sym,
        l2,
        color="#0f8a8a",
        lw=1.4,
        label=rf"Broad (inj 60.3): $\gamma_2={g_fit[1]:.1f}\,\mathrm{{kHz}}, m_2={m_fit[1]:.2f}$",
    )
    ax.set_xlim(-450.0, 450.0)
    ax.set_ylim(-0.15, 2.75)
    ax.set_xlabel("Frequency lag (kHz)")
    ax.set_ylabel("Autocorrelation power")
    ax.set_title("(a) Short-Lag 2-Screen Masked ACF Ensemble ($m_1 > 1$ Cross-Term)")
    ax.legend(loc="upper right", frameon=True, fontsize=7.3)

    # Panel (b): Simplified 8-subband control (power-law fit on lowest 7; 8th excluded for scallop).
    ax = axes[0, 1]
    nu = res["nu_grid_mhz"]
    f_sub = res["subband_freqs_mhz"]
    bw_med = np.median(res["rec_bw_masked_khz"], axis=0)
    bw_q16 = np.percentile(res["rec_bw_masked_khz"], 16, axis=0)
    bw_q84 = np.percentile(res["rec_bw_masked_khz"], 84, axis=0)
    yerr_lo = np.maximum(bw_med - bw_q16, 0.0)
    yerr_hi = np.maximum(bw_q84 - bw_med, 0.0)

    ax.plot(
        nu,
        m.B2_V1_KHZ * ((nu / m.NU_REF_MHZ) ** 4),
        color="#0f8a8a",
        lw=2.0,
        label=r"Injected single-component $\Delta\nu \propto \nu^4$",
    )
    ax.plot(
        nu,
        res["b2_nu_khz"],
        color="#dc2626",
        lw=1.6,
        ls="--",
        label=r"Paper v1 observed fit: $\nu^{3.1}$ ($124\,\mathrm{kHz}$)",
    )
    ax.errorbar(
        f_sub[:7],
        bw_med[:7],
        yerr=[yerr_lo[:7], yerr_hi[:7]],
        fmt="o",
        ms=5,
        capsize=3,
        color="#111111",
        label="Masked 7-band fit (median & 16–84%)",
    )
    ax.errorbar(
        f_sub[7:],
        bw_med[7:],
        yerr=[yerr_lo[7:], yerr_hi[7:]],
        fmt="o",
        ms=5.5,
        mfc="white",
        mec="#111111",
        ecolor="#475569",
        capsize=3,
        label="8th subband (731 MHz, excluded from fit)",
    )
    ax.axhline(390.625, color="#d97706", lw=1.2, ls=":", label="CHIME coarse scallop (390.6 kHz)")
    ax.set_xlim(400.0, 800.0)
    ax.set_ylim(0.0, 440.0)
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel(r"Decorrelation bandwidth $\Delta\nu_{s_2}$ (kHz)")
    ax.set_title("(b) 8-Subband Simplified Control & Power-Law Recovery")
    ax.legend(loc="upper left", frameon=True, fontsize=7.3)

    # Panel (c): Self-consistent intrinsic nu^4 partial-resolution flattening (Eqs. 25-27).
    ax = axes[1, 0]
    ax.loglog(
        nu,
        res["b0_nu4_khz"],
        color="#64748b",
        lw=1.5,
        ls=":",
        label=r"Intrinsic $B_0(600)=96.7\,\mathrm{kHz} \propto \nu^4$",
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
    ax.set_title(r"(c) Intrinsic-$\nu^4$ Partial-Resolution Flattening (Eqs. 25–27)")
    ax.legend(loc="upper left", frameon=True, fontsize=7.3)

    # Panel (d): Anchored shape comparison m_2(nu) (Eq. 22 vs Eq. 24 anchored at 0.78 @ 600 MHz).
    ax = axes[1, 1]
    m_med = np.median(res["rec_m_masked"], axis=0)
    m_lo = np.maximum(m_med - np.percentile(res["rec_m_masked"], 16, axis=0), 0.0)
    m_hi = np.maximum(np.percentile(res["rec_m_masked"], 84, axis=0) - m_med, 0.0)
    ax.plot(
        nu,
        res["m2_source_model"],
        color="#15803d",
        lw=2.3,
        label="Source resolving (Eq. 22, obs. $B_2$)",
    )
    ax.plot(
        nu,
        res["m2_screen_model"],
        color="#ec4899",
        lw=2.3,
        ls="--",
        label=r"Two-screen shape (Eq. 24, anchored $m(600)=0.78$)",
    )
    ax.errorbar(
        f_sub[:7],
        m_med[:7],
        yerr=[m_lo[:7], m_hi[:7]],
        fmt="s",
        ms=4.8,
        capsize=3,
        color="#d97706",
        label=r"Constant-$m=0.78$ control (16–84%)",
    )
    ax.axhline(m.M2_V1, color="#64748b", lw=1.0, ls=":")
    ax.set_xlim(400.0, 800.0)
    ax.set_ylim(0.35, 1.02)
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel(r"Broad modulation index $m_{s_2}$")
    ax.set_title("(d) Anchored Modulation Shape Comparison vs. Frequency")
    ax.legend(loc="lower right", frameon=True, fontsize=7.4)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_scintillation_acf_scaling.png")
    plt.close(fig)


def plot_diagnostics(res: dict[str, np.ndarray], summary: dict[str, object], out_dir: Path) -> None:
    """4-panel diagnostics: MC decoherence, m_min sensitivity, channel attenuation, ED3."""
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.8), dpi=180)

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

    # Panel (b): Unresolved Cases (b) & (c) sensitivity to m_min (marking h > D extrapolation).
    ax = axes[0, 1]
    mm = res["m_min_grid"]
    hb = res["h_shock_caseb_mpc"]
    hc = res["h_shock_casec_mpc"]
    ax.axhspan(
        m.D_SOURCE_MPC,
        2e3,
        color="#fee2e2",
        alpha=0.45,
        label=r"Unphysical extrapolation ($h > D = 65.2\,\mathrm{Mpc}$)",
    )
    ax.semilogy(mm, hb, color="#15803d", lw=2.2, label=r"Case (b): $124\,\mathrm{kHz}$ unresolved")
    in_c = hc <= m.D_SOURCE_MPC
    ax.semilogy(
        mm[in_c],
        hc[in_c],
        color="#2563eb",
        lw=2.2,
        ls="--",
        label=r"Case (c): $6\,\mathrm{kHz}$ unresolved ($h \leq D$)",
    )
    ax.semilogy(mm[~in_c], hc[~in_c], color="#2563eb", lw=1.3, ls=":", alpha=0.7)
    ax.axhline(m.D_SOURCE_MPC, color="#dc2626", lw=1.5, ls="-")
    ax.axvline(0.996, color="#64748b", lw=1.1, ls="-.")
    ax.text(
        0.992, 0.22, r"$m_{\min}=0.996$", rotation=90, fontsize=7.8, color="#334155", ha="right"
    )
    ax.set_xlim(0.90, 1.0)
    ax.set_ylim(0.15, 2e3)
    ax.set_xlabel(r"Assumed unresolved lower bound $m_{\min}$")
    ax.set_ylabel("Required host-screen distance for shocks (Mpc)")
    ax.set_title(r"(b) Case (b)/(c) Threshold Sensitivity ($R \geq 1.1\times 10^5\,\mathrm{km}$)")
    ax.legend(loc="upper left", frameon=True, fontsize=7.2)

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
        label=rf"Illustrative unresolved ($0.2\,\mathrm{{kHz}}, q={q_lo:.1f}$)",
    )
    ax.set_xlabel(r"Channel-to-bandwidth ratio $q = \delta\nu / \Delta\nu_{\mathrm{dc}}$")
    ax.set_ylabel(r"Apparent modulation factor $m_{\mathrm{ch}}$")
    ax.set_title("(c) Finite-Channel Top-Hat Attenuation")
    ax.legend(loc="lower left", frameon=True, fontsize=7.5)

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
    ax.set_title("(d) Simplified Single-Component Ensemble Control")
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
