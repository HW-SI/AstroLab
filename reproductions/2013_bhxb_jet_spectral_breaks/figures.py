"""Generate 4 publication-grade diagnostic figures for Russell et al. (2013)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from astrolab import broken_powerlaw_sed as bps

ROOT = pathlib.Path(__file__).resolve().parent
REF_DIR = ROOT / "reference"
DEFAULT_OUT = ROOT / "outputs"


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 180,
            "savefig.dpi": 180,
            "savefig.bbox": "tight",
        }
    )


def _load_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _fig1_individual_seds_and_disc(
    summary: dict,
    sed_rows: list[dict[str, str]],
    lc_rows: list[dict[str, str]],
    fig_dir: pathlib.Path,
) -> None:
    """Fig. 1: Multi-wavelength broken power-law SED fits + 4U 1543-47 disc subtraction."""
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.8))
    fig.subplots_adjust(hspace=0.34, wspace=0.28)

    def _ep_pts(src: str, ep: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sub = [r for r in sed_rows if r["source"] == src and r["epoch_tag"] == ep]
        x = np.array([float(r["log_nu_hz"]) for r in sub])
        y = np.array([float(r["log_flux_mjy"]) for r in sub])
        el = np.array([float(r["err_lo_dex"]) for r in sub])
        eh = np.array([float(r["err_hi_dex"]) for r in sub])
        err = np.where(np.isfinite(el) & np.isfinite(eh), 0.5 * (el + eh), 0.0)
        return x, y, err

    # (a) V404 Cyg direct break (hard MJD 47728-9 vs soft MJD 47676)
    ax = axes[0, 0]
    x_h, y_h, e_h = _ep_pts("V404 Cyg", "hard_47728")
    x_s, y_s, e_s = _ep_pts("V404 Cyg", "soft_47676")
    ax.errorbar(
        x_s, y_s, yerr=e_s, fmt="^", ms=4.5, color="#7f8c8d", alpha=0.55, label="MJD 47676 (soft?)"
    )
    ax.errorbar(x_h, y_h, yerr=e_h, fmt="o", ms=5.5, color="#1f4e79", label="MJD 47728–9 (hard)")
    vf = summary["sed_fits"]["v404_89"]
    # Plot fitted radio, IR-flat, and optical-thin power laws
    xr = np.linspace(9.0, 14.3, 40)
    f_r = bps.fit_log_power_law(
        10 ** x_h[x_h < 11], 10 ** y_h[x_h < 11], log10_flux_err_dex=e_h[x_h < 11]
    )
    f_ir = bps.fit_log_power_law(
        10 ** x_h[(x_h > 13) & (x_h < 14.3)],
        10 ** y_h[(x_h > 13) & (x_h < 14.3)],
        log10_flux_err_dex=e_h[(x_h > 13) & (x_h < 14.3)],
    )
    f_op = bps.fit_log_power_law(
        10 ** x_h[x_h > 14.23], 10 ** y_h[x_h > 14.23], log10_flux_err_dex=e_h[x_h > 14.23]
    )
    ax.plot(
        xr,
        f_r.log10_norm + f_r.alpha * (xr - math.log10(f_r.nu_ref_hz)),
        "--",
        color="#1f4e79",
        lw=1.2,
        label=f"Radio $\\alpha={f_r.alpha:+.2f}$",
    )
    xir = np.linspace(13.6, 14.5, 20)
    ax.plot(
        xir,
        f_ir.log10_norm + f_ir.alpha * (xir - math.log10(f_ir.nu_ref_hz)),
        "-",
        color="#d35400",
        lw=1.6,
        label=f"IR $\\alpha={f_ir.alpha:+.2f}$",
    )
    xop = np.linspace(14.1, 14.9, 20)
    ax.plot(
        xop,
        f_op.log10_norm + f_op.alpha * (xop - math.log10(f_op.nu_ref_hz)),
        "-",
        color="#c0392b",
        lw=1.6,
        label=f"Opt $\\alpha={f_op.alpha:+.2f}$",
    )
    ax.axvline(vf["log_nub"], color="#c0392b", ls=":", lw=1.3)
    ax.axvspan(
        14.26 - 0.06,
        14.26 + 0.06,
        color="#c0392b",
        alpha=0.14,
        label=r"Paper $\log\nu_b=14.26\pm0.06$",
    )
    ax.set_title("(a) V404 Cyg (Direct Break & Curvature)")
    ax.set_ylabel(r"$\log_{10}(F_\nu\ /\ \mathrm{mJy})$")
    ax.set_xlim(8.8, 15.1)
    # Extra lower headroom keeps the bottom-right legend clear of MJD 47676 radio points
    ax.set_ylim(-0.05, 4.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.6, ncol=2)

    # (b) XTE J1118+480 (2000 vs 2005 break shift at similar L_X)
    ax = axes[0, 1]
    x0, y0, e0 = _ep_pts("XTE J1118+480", "hard_2000_51649")
    x5, y5, e5 = _ep_pts("XTE J1118+480", "hard_2005_53386")
    ax.errorbar(x0, y0, yerr=e0, fmt="o", ms=5.0, color="#c0392b", label="2000 (MJD 51649)")
    ax.errorbar(
        x5, y5, yerr=e5, fmt="s", ms=4.5, color="#2c3e50", alpha=0.8, label="2005 (MJD 53386)"
    )
    m0r = x0 < 11
    m0i = (x0 > 13.7) & (x0 < 14.48)
    fr0 = bps.fit_log_power_law(10 ** x0[m0r], 10 ** y0[m0r], log10_flux_err_dex=e0[m0r])
    fi0 = bps.fit_log_power_law(10 ** x0[m0i], 10 ** y0[m0i], log10_flux_err_dex=e0[m0i])
    xf = summary["sed_fits"]["xtej1118_00"]
    xg1 = np.linspace(9.0, xf["log_nub"] + 0.3, 30)
    xg2 = np.linspace(xf["log_nub"] - 0.3, 14.6, 30)
    ax.plot(
        xg1,
        fr0.log10_norm + fr0.alpha * (xg1 - math.log10(fr0.nu_ref_hz)),
        "-",
        color="#c0392b",
        lw=1.4,
    )
    ax.plot(
        xg2,
        fi0.log10_norm + fi0.alpha * (xg2 - math.log10(fi0.nu_ref_hz)),
        "-",
        color="#c0392b",
        lw=1.4,
    )
    ax.axvspan(
        xf["log_nub_env_lo"],
        xf["log_nub_env_hi"],
        color="#c0392b",
        alpha=0.14,
        label=f"2000 fit: {xf['log_nub']:.2f} (paper 13.43)",
    )
    ax.axvspan(
        12.65 - 0.08, 12.65 + 0.08, color="#2c3e50", alpha=0.18, label="2005 paper: 12.65±0.08"
    )
    ax.set_title("(b) XTE J1118+480 (1-dex Break Shift)")
    ax.set_xlim(8.8, 15.1)
    ax.set_ylim(-0.2, 2.9)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.2)

    # (c) 4U 1543-47 (2002 disc-subtracted hard state)
    ax = axes[0, 2]
    x4, y4, e4 = _ep_pts("4U 1543-47", "hard_52490")
    ax.errorbar(x4, y4, yerr=e4, fmt="o", ms=5.5, color="#1b6b3a", label="MJD 52490 (disc-sub)")
    f4r = bps.fit_log_power_law(
        10 ** x4[x4 < 11], 10 ** y4[x4 < 11], log10_flux_err_dex=e4[x4 < 11]
    )
    f4i = bps.fit_log_power_law(10 ** x4[x4 > 13], 10 ** y4[x4 > 13])
    s4 = summary["sed_fits"]["4u1543_02"]
    xg1 = np.linspace(9.3, s4["log_nub"] + 0.4, 30)
    xg2 = np.linspace(s4["log_nub"] - 0.4, 15.0, 30)
    ax.plot(
        xg1,
        f4r.log10_norm + f4r.alpha * (xg1 - math.log10(f4r.nu_ref_hz)),
        "-",
        color="#1b6b3a",
        lw=1.4,
        label=f"Thick $\\alpha={f4r.alpha:+.2f}$",
    )
    ax.plot(
        xg2,
        f4i.log10_norm + f4i.alpha * (xg2 - math.log10(f4i.nu_ref_hz)),
        "--",
        color="#1b6b3a",
        lw=1.4,
        label=f"Thin $\\alpha={f4i.alpha:+.2f}$",
    )
    ax.axvspan(
        s4["log_nub_env_lo"],
        s4["log_nub_env_hi"],
        color="#1b6b3a",
        alpha=0.14,
        label=f"Fit: {s4['log_nub']:.2f} (paper 13.98)",
    )
    ax.set_title("(c) 4U 1543–47 (Disc-Subtracted SED)")
    ax.set_xlim(9.2, 15.1)
    ax.set_ylim(-0.3, 1.4)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=7.2)

    # (d) XTE J1550-564 (2000) — unified weighted least-squares (WLS) fit for both branches
    ax = axes[1, 0]
    x15, y15, e15 = _ep_pts("XTE J1550-564", "hard_51697")
    ax.errorbar(x15, y15, yerr=e15, fmt="o", ms=5.5, color="#8e44ad", label="MJD 51697 (disc-sub)")
    f15r = bps.fit_log_power_law(
        10 ** x15[x15 < 11], 10 ** y15[x15 < 11], log10_flux_err_dex=e15[x15 < 11]
    )
    f15i = bps.fit_log_power_law(
        10 ** x15[x15 > 13], 10 ** y15[x15 > 13], log10_flux_err_dex=e15[x15 > 13]
    )
    s15 = summary["sed_fits"]["xtej1550_00"]
    xg1 = np.linspace(9.0, s15["log_nub"] + 0.4, 30)
    xg2 = np.linspace(s15["log_nub"] - 0.4, 15.0, 30)
    ax.plot(
        xg1,
        f15r.log10_norm + f15r.alpha * (xg1 - math.log10(f15r.nu_ref_hz)),
        "-",
        color="#8e44ad",
        lw=1.4,
        label=f"Thick (WLS) $\\alpha={f15r.alpha:+.2f}$",
    )
    ax.plot(
        xg2,
        f15i.log10_norm + f15i.alpha * (xg2 - math.log10(f15i.nu_ref_hz)),
        "--",
        color="#8e44ad",
        lw=1.4,
        label=f"Thin (WLS) $\\alpha={f15i.alpha:+.2f}$",
    )
    ax.axvspan(
        s15["log_nub_env_lo"],
        s15["log_nub_env_hi"],
        color="#8e44ad",
        alpha=0.14,
        label=f"WLS fit: {s15['log_nub']:.2f} (paper 13.68)",
    )
    ax.set_title("(d) XTE J1550–564 (2000 Hard Decline)")
    ax.set_xlabel(r"$\log_{10}(\nu\ /\ \mathrm{Hz})$")
    ax.set_ylabel(r"$\log_{10}(F_\nu\ /\ \mathrm{mJy})$")
    ax.set_xlim(8.8, 15.1)
    ax.set_ylim(-0.7, 2.0)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.0)

    # (e) A0620-00 (Quiescence) & V4641 Sgr (2003 lower limit)
    ax = axes[1, 1]
    xa, ya, ea = _ep_pts("A0620-00", "quiescence")
    xv, yv, ev = _ep_pts("V4641 Sgr", "hard_52857")
    ax.errorbar(xa, ya, yerr=ea, fmt="o", ms=5.0, color="#16a085", label="A0620–00 quiescence")
    ax.errorbar(xv, yv, yerr=ev, fmt="D", ms=5.0, color="#d35400", label="V4641 Sgr MJD 52857")
    fa = bps.fit_log_power_law(10 ** xa[xa < 14.0], 10 ** ya[xa < 14.0])
    fv = bps.fit_log_power_law(10**xv, 10**yv)
    xg = np.linspace(9.5, 14.3, 30)
    ax.plot(
        xg,
        fa.log10_norm + fa.alpha * (xg - math.log10(fa.nu_ref_hz)),
        "-",
        color="#16a085",
        lw=1.3,
        label=f"A0620 radio–MIR $\\alpha={fa.alpha:+.2f}$",
    )
    xgv = np.linspace(9.5, 14.9, 30)
    ax.plot(
        xgv,
        fv.log10_norm + fv.alpha * (xgv - math.log10(fv.nu_ref_hz)),
        "--",
        color="#d35400",
        lw=1.3,
        label=f"V4641 $\\alpha={fv.alpha:+.2f}$",
    )
    ax.axvspan(
        14.09 - 0.17,
        14.09 + 0.17,
        color="#16a085",
        alpha=0.14,
        label=r"A0620 paper break ($14.09\pm0.17$)",
    )
    ax.axvline(14.67, color="#d35400", ls=":", lw=1.3, label=r"V4641 $\log\nu_b > 14.67$")
    ax.set_title("(e) A0620–00 (Quies.) & V4641 Sgr (LL)")
    ax.set_xlabel(r"$\log_{10}(\nu\ /\ \mathrm{Hz})$")
    ax.set_xlim(9.2, 15.1)
    ax.set_ylim(-1.6, 3.3)
    ax.legend(loc="center left", frameon=True, framealpha=0.9, fontsize=6.7)

    # (f) Fig. 2: 4U 1543-47 soft-state exponential disc decay subtraction (K & B/V/I/J)
    ax = axes[1, 2]
    colors_lc = {"B": "#2980b9", "V": "#27ae60", "I": "#8e44ad", "J": "#e67e22", "K": "#c0392b"}
    disc_info = summary["disc_subtraction_4u1543"]
    t_line = np.linspace(52448.0, 52500.0, 40)
    for band in ("B", "V", "I", "J", "K"):
        sub = [r for r in lc_rows if r["band"] == band]
        tm = np.array([float(r["mjd"]) for r in sub])
        mg = np.array([float(r["mag"]) for r in sub])
        ax.scatter(
            tm,
            mg,
            s=10,
            color=colors_lc[band],
            alpha=0.55,
            label=f"{band} (disc {disc_info[band]['disc_fraction']*100:.0f}%)",
        )
        di = disc_info[band]
        m_ext = di["mag_disc_extrap"] + di["decay_rate_mag_day"] * (t_line - 52490.0)
        ax.plot(t_line, m_ext, "--", color=colors_lc[band], lw=1.1)
    ax.axvline(52490.0, color="k", ls=":", lw=1.2)
    ax.text(52491.5, 11.85, "Radio\nMJD 52490", fontsize=7.4, va="top")
    ax.invert_yaxis()
    ax.set_title("(f) 4U 1543–47 Soft-State Disc Subtraction")
    ax.set_xlabel("MJD")
    ax.set_ylabel("Apparent Magnitude")
    ax.set_xlim(52440, 52512)
    # Extra headroom at faint magnitudes keeps the bottom legend completely clear of B/V points
    ax.set_ylim(18.9, 11.6)
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.8, ncol=2)

    fig.savefig(fig_dir / "fig1_individual_seds_and_disc_subtraction.png")
    plt.close(fig)


def _fig2_break_frequency_vs_luminosity(
    summary: dict, res: dict[str, np.ndarray], f35_rows: list[dict[str, str]], fig_dir: pathlib.Path
) -> None:
    """Fig. 2: Global nu_b vs. L_nu_jet and L_X/L_Edd (Russell+2013 Fig. 3 + Eq. 6 audit)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), sharey=True)
    fig.subplots_adjust(wspace=0.10)

    pop = summary["population"]
    th = summary["theory_scaling"]

    x_lnu = res["bh15_log_lnu"]
    x_lnu_e = res["bh15_log_lnu_err"]
    x_lx = res["bh15_log_lx_ledd"]
    x_lx_e = res["bh15_log_lx_ledd_err"]
    y_nb = res["bh15_log_nub"]
    y_nb_e = res["bh15_log_nub_err"]
    cens = res["bh15_nub_cens"]

    det = cens == 0
    ul = cens == -1
    ll = cens == 1

    # Left panel: log10(nu_b) vs log10(L_nu_jet)
    xg = np.linspace(17.2, 22.8, 80)
    # HS03 theoretical band (0.53 +/- 0.08) anchored at median detection
    x_anc, y_anc = 21.0, 13.8
    y_lo = y_anc + (th["eq10_const_m_mid"] - th["eq10_const_m_hw"]) * (xg - x_anc)
    y_hi = y_anc + (th["eq10_const_m_mid"] + th["eq10_const_m_hw"]) * (xg - x_anc)
    ax1.fill_between(
        xg,
        np.minimum(y_lo, y_hi),
        np.maximum(y_lo, y_hi),
        color="#bdc3c7",
        alpha=0.45,
        label=r"Russell Eq. (10) ($p=2$ $L_\nu$): $0.53 \pm 0.08$",
    )
    ax1.plot(xg, y_anc + th["eq10_const_m_mid"] * (xg - x_anc), color="#7f8c8d", lw=1.4)

    # OLS fit (Eq. 13)
    y_ols = pop["eq13_intercept"] + pop["eq13_slope"] * (xg - pop["eq13_x_pivot"])
    ax1.plot(
        xg,
        y_ols,
        "k-",
        lw=1.8,
        label=(
            rf"OLS (11 det): $s = {pop['eq13_slope']:.2f} \pm {pop['eq13_slope_err']:.2f}$ "
            r"(paper $0.05 \pm 0.11$)"
        ),
    )
    ax1.plot(
        xg,
        pop["eq13_intercept"]
        + (pop["eq13_slope"] + pop["eq13_slope_err"]) * (xg - pop["eq13_x_pivot"]),
        "k:",
        lw=1.0,
    )
    ax1.plot(
        xg,
        pop["eq13_intercept"]
        + (pop["eq13_slope"] - pop["eq13_slope_err"]) * (xg - pop["eq13_x_pivot"]),
        "k:",
        lw=1.0,
    )

    # Plot BHXB detections + limits + NS 4U 0614+09
    ax1.errorbar(
        x_lnu[det],
        y_nb[det],
        xerr=x_lnu_e[det],
        yerr=y_nb_e[det],
        fmt="o",
        ms=6.0,
        color="#1f4e79",
        capsize=2.5,
        label="BHXB detections (11)",
    )
    ax1.errorbar(
        x_lnu[ul],
        y_nb[ul],
        xerr=x_lnu_e[ul],
        yerr=0.22,
        uplims=True,
        fmt="v",
        ms=6.0,
        color="#c0392b",
        label="BHXB upper limits (2)",
    )
    ax1.errorbar(
        x_lnu[ll],
        y_nb[ll],
        xerr=x_lnu_e[ll],
        yerr=0.22,
        lolims=True,
        fmt="^",
        ms=6.0,
        color="#1b6b3a",
        label="BHXB lower limits (2)",
    )
    ax1.errorbar(
        [math.log10(4.62e18)],
        [13.33],
        xerr=[2.09 / (4.62 * math.log(10.0))],
        yerr=[0.24],
        fmt="o",
        mfc="white",
        mec="k",
        ms=6.5,
        mew=1.4,
        label="NSXB 4U 0614+09",
    )

    # Overlay paper Fig. 3 left vector points (swapped axes in original: x=log_nub, y=log_Lnu)
    f3l = [r for r in f35_rows if r["panel"] == "fig3_left"]
    ax1.scatter(
        [float(r["y_val"]) for r in f3l],
        [float(r["x_val"]) for r in f3l],
        s=36,
        facecolors="none",
        edgecolors="#e67e22",
        lw=0.9,
        zorder=5,
        label="Paper Fig. 3 vector points",
    )

    ax1.text(
        0.03,
        0.04,
        (
            f"Censored Kendall (15 epochs / 11 BHs):\n"
            f"MC mean $\\tau_K = {pop['tau_nub_lnu_mean']:+.2f}$, $p = {pop['tau_nub_lnu_p']:.3f}$"
        ),
        transform=ax1.transAxes,
        fontsize=8.2,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "#95a5a6",
            "alpha": 0.92,
        },
    )
    ax1.set_xlabel(r"$\log_{10}(L_{\nu,\mathrm{jet}}\ /\ \mathrm{erg\,s^{-1}\,Hz^{-1}})$")
    ax1.set_ylabel(r"$\log_{10}(\nu_{\rm b}\ /\ \mathrm{Hz})$")
    ax1.set_title(r"(a) Break Frequency vs. Monochromatic Jet Luminosity")
    ax1.set_xlim(17.2, 22.8)
    ax1.set_ylim(11.85, 15.65)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.1, ncol=2)

    # Right panel: log10(nu_b) vs log10(L_X / L_Edd) + exact vs Eq. (6)-typo BH-mass scatter bar
    xg2 = np.linspace(-8.7, 0.2, 80)
    ax2.plot(
        xg2,
        14.3 + (1.0 / 3.0) * (xg2 - (-1.5)),
        color="#7f8c8d",
        lw=1.6,
        label=r"RIAF theory: $\nu_{\rm b} \propto L_{\rm X}^{1/3}$",
    )
    ax2.plot(
        xg2,
        14.3 + (2.0 / 3.0) * (xg2 - (-1.5)),
        "--",
        color="#95a5a6",
        lw=1.3,
        label=r"Rad. eff. / $R_{\rm FAZ}\propto R_{\rm disc}$: $L_{\rm X}^{2/3}$",
    )

    ax2.errorbar(
        x_lx[det],
        y_nb[det],
        xerr=x_lx_e[det],
        yerr=y_nb_e[det],
        fmt="o",
        ms=6.0,
        color="#1f4e79",
        capsize=2.5,
    )
    ax2.errorbar(
        x_lx[ul],
        y_nb[ul],
        xerr=x_lx_e[ul],
        yerr=0.22,
        uplims=True,
        fmt="v",
        ms=6.0,
        color="#c0392b",
    )
    ax2.errorbar(
        x_lx[ll],
        y_nb[ll],
        xerr=x_lx_e[ll],
        yerr=0.22,
        lolims=True,
        fmt="^",
        ms=6.0,
        color="#1b6b3a",
    )
    ax2.errorbar(
        [math.log10(2.05e-2)],
        [13.33],
        xerr=[0.63 / (2.05 * math.log(10.0))],
        yerr=[0.24],
        fmt="o",
        mfc="white",
        mec="k",
        ms=6.5,
        mew=1.4,
    )

    # Visual comparison of 3-30 M_sun mass scatter: exact HS03 (0.36 dex) vs Eq. (6) typo (0.71 dex)
    dex_exact = math.log10(th["mass_scatter_3_30_exact_p3"])
    dex_typo = math.log10(th["mass_scatter_3_30_eq6typo_p3"])
    ax2.errorbar(
        [-5.6],
        [12.70],
        yerr=[0.5 * dex_exact],
        fmt="none",
        ecolor="#1b6b3a",
        elinewidth=2.8,
        capsize=5,
        label=(
            rf"Exact HS03 $3\text{{–}}30\,M_\odot$: "
            rf"{th['mass_scatter_3_30_exact_p3']:.2f}$\times$ ({dex_exact:.2f} dex)"
        ),
    )
    ax2.errorbar(
        [-4.8],
        [12.70],
        yerr=[0.5 * dex_typo],
        fmt="none",
        ecolor="#c0392b",
        elinewidth=2.0,
        capsize=5,
        label=(
            rf"Eq. (6) typo $3\text{{–}}30\,M_\odot$: "
            rf"{th['mass_scatter_3_30_eq6typo_p3']:.2f}$\times$ ({dex_typo:.2f} dex)"
        ),
    )

    ax2.text(
        0.03,
        0.04,
        (
            f"Censored Kendall (15 epochs / 11 BHs):\n"
            f"MC mean $\\tau_K = {pop['tau_nub_lx_mean']:+.2f}$, $p = {pop['tau_nub_lx_p']:.3f}$"
        ),
        transform=ax2.transAxes,
        fontsize=8.2,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "#95a5a6",
            "alpha": 0.92,
        },
    )
    ax2.set_xlabel(r"$\log_{10}(L_{\rm X} / L_{\rm Edd})$")
    ax2.set_title(r"(b) Break Frequency vs. X-Ray Ratio & Mass Scatter")
    ax2.set_xlim(-8.7, 0.2)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)

    fig.savefig(fig_dir / "fig2_break_frequency_vs_luminosity.png")
    plt.close(fig)


def _fig3_luminosity_correlations_and_equipartition(
    summary: dict, res: dict[str, np.ndarray], f35_rows: list[dict[str, str]], fig_dir: pathlib.Path
) -> None:
    """Fig. 3: Fig. 4a/b jet-break luminosity correlations + one-zone equipartition B_eq, R_FAZ."""
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.8))
    fig.subplots_adjust(wspace=0.28)
    pop = summary["population"]

    # (a) Fig. 4a: L_nu_jet vs L_X / L_Edd
    ax = axes[0]
    x4 = res["bh15_log_lx_ledd"]
    y4 = res["bh15_log_lnu"]
    xe4 = res["bh15_log_lx_ledd_err"]
    ye4 = res["bh15_log_lnu_err"]
    ax.errorbar(
        x4,
        y4,
        xerr=xe4,
        yerr=ye4,
        fmt="o",
        ms=5.5,
        color="#1f4e79",
        capsize=2,
        label="BHXB epochs (15 / 11 BHs)",
    )
    ax.errorbar(
        [math.log10(2.05e-2)],
        [math.log10(4.62e18)],
        fmt="o",
        mfc="white",
        mec="k",
        ms=6.5,
        mew=1.4,
        label="NS 4U 0614+09",
    )
    f4u = [r for r in f35_rows if r["panel"] == "fig4_upper"]
    ax.scatter(
        [float(r["x_val"]) for r in f4u],
        [float(r["y_val"]) for r in f4u],
        s=38,
        facecolors="none",
        edgecolors="#e67e22",
        lw=0.9,
        zorder=5,
        label="Paper Fig. 4a points",
    )
    xg = np.linspace(-8.6, 0.1, 60)
    y_fit = pop["fig4a_intercept"] + pop["fig4a_slope"] * (xg - pop["fig4a_x_pivot"])
    ax.plot(
        xg,
        y_fit,
        "k-",
        lw=1.7,
        label=(
            rf"OLS: $s = {pop['fig4a_slope']:.2f} \pm {pop['fig4a_slope_err']:.2f}$ "
            r"(paper $0.56 \pm 0.05$)"
        ),
    )
    ax.plot(
        xg,
        pop["fig4a_intercept"] + 1.29 * (xg - pop["fig4a_x_pivot"]),
        ":",
        color="#c0392b",
        lw=1.3,
        label="Rad. eff. slope (1.29)",
    )
    ax.set_xlabel(r"$\log_{10}(L_{\rm X} / L_{\rm Edd})$")
    ax.set_ylabel(r"$\log_{10}(L_{\nu,\mathrm{jet}}\ /\ \mathrm{erg\,s^{-1}\,Hz^{-1}})$")
    ax.set_title("(a) Break Monochromatic Luminosity (Fig. 4a)")
    ax.set_xlim(-8.8, 0.2)
    ax.set_ylim(17.0, 23.0)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.1)

    # (b) Fig. 4b: nu_b * L_nu_jet vs L_X (radio-bright vs radio-faint)
    ax = axes[1]
    x_br = res["fig4b_bright_log_lx_paper"]
    y_br = res["fig4b_bright_log_ljet"]
    x_fa = res["fig4b_faint_log_lx_paper"]
    y_fa = res["fig4b_faint_log_ljet"]
    x_ns = res["fig4b_ns_log_lx_paper"]
    y_ns = res["fig4b_ns_log_ljet"]

    ax.scatter(x_br, y_br, s=42, color="#1f4e79", zorder=4, label="Radio-bright epochs (6 / 4 BHs)")
    ax.scatter(
        x_fa,
        y_fa,
        s=48,
        marker="x",
        color="#c0392b",
        lw=1.6,
        zorder=4,
        label="Radio-faint epochs (5 / 4 BHs)",
    )
    ax.scatter(
        x_ns,
        y_ns,
        s=48,
        facecolors="white",
        edgecolors="k",
        lw=1.4,
        zorder=4,
        label="NS 4U 0614+09",
    )
    f4l = [r for r in f35_rows if r["panel"] == "fig4_lower"]
    ax.scatter(
        [float(r["x_val"]) for r in f4l],
        [float(r["y_val"]) for r in f4l],
        s=58,
        facecolors="none",
        edgecolors="#e67e22",
        lw=0.9,
        zorder=5,
        label="Paper Fig. 4b points",
    )

    xg = np.linspace(30.3, 39.0, 60)
    y_br_fit = pop["fig4b_bright_intercept"] + pop["fig4b_bright_slope"] * (
        xg - pop["fig4b_bright_x_pivot"]
    )
    ax.plot(
        xg,
        y_br_fit,
        "k-",
        lw=1.7,
        label=(
            rf"Bright OLS: "
            rf"$s = {pop['fig4b_bright_slope']:.2f} \pm {pop['fig4b_bright_slope_err']:.2f}$"
        ),
    )
    ax.plot(
        xg,
        xg,
        ":",
        color="#7f8c8d",
        lw=1.3,
        label=r"$L_{\rm jet,peak} = L_{\rm X}$ ($10^{33.0}$ cross)",
    )
    ax.set_xlabel(
        r"$\log_{10}(L_{\rm X}\ /\ \mathrm{erg\,s^{-1}})$  [$L_{\rm Edd}=1.38\times 10^{38} M$]"
    )
    ax.set_ylabel(r"$\log_{10}(\nu_{\rm b} L_{\nu,\mathrm{jet}}\ /\ \mathrm{erg\,s^{-1}})$")
    ax.set_title("(b) Jet Peak Luminosity Tracks (Fig. 4b)")
    ax.set_xlim(30.3, 39.0)
    ax.set_ylim(30.6, 36.8)
    # Upper-left region above L_jet = L_X is empty, keeping NS 4U 0614+09 completely unobstructed
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.9)

    # (c) First-principles one-zone equipartition (B_eq vs R_FAZ/r_g)
    ax = axes[2]
    b_g = res["det_b_eq_g"]
    b_lo = res["det_b_eq_lo_g"]
    b_hi = res["det_b_eq_hi_g"]
    r_rg = res["det_r_faz_rg"]
    is_bh = res["det_is_bh"] == 1
    is_br = res["det_is_bright"] == 1
    ep_ids = [str(s) for s in res["det_epoch_id"]]

    m_br = is_bh & is_br
    m_fa = is_bh & (~is_br)
    m_ns = ~is_bh
    ax.errorbar(
        r_rg[m_br],
        b_g[m_br],
        yerr=[b_g[m_br] - b_lo[m_br], b_hi[m_br] - b_g[m_br]],
        fmt="o",
        ms=5.8,
        color="#1f4e79",
        capsize=2,
        label="Radio-bright BHXBs",
    )
    ax.errorbar(
        r_rg[m_fa],
        b_g[m_fa],
        yerr=[b_g[m_fa] - b_lo[m_fa], b_hi[m_fa] - b_g[m_fa]],
        fmt="s",
        ms=5.5,
        color="#c0392b",
        capsize=2,
        label="Radio-faint BHXBs",
    )
    ax.errorbar(
        r_rg[m_ns],
        b_g[m_ns],
        yerr=[b_g[m_ns] - b_lo[m_ns], b_hi[m_ns] - b_g[m_ns]],
        fmt="o",
        mfc="white",
        mec="k",
        ms=6.2,
        mew=1.4,
        label="NS 4U 0614+09",
    )
    ax.axhline(
        1.0e5, color="#7f8c8d", ls="--", lw=1.2, label=r"Casella & Pe'er $B_{\rm crit}\sim 10^5$ G"
    )

    # Clean non-overlapping labels well clear of 1e5 G dashed line and error bars
    label_offsets = {
        "a0620_q": (2.10, 1.55, "A0620 (q)"),
        "v404_89": (1.55, 1.25, "V404"),
        "gx339_10a": (0.85, 0.40, "GX 339 (2010)"),
        "xtej1118_05": (0.28, 1.55, "J1118 (05)"),
        "xtej1118_00": (1.25, 3.20, "J1118 (00)"),
    }
    for ep, r_v, b_v in zip(ep_ids, r_rg, b_g):
        if ep in label_offsets:
            fx, fy, txt = label_offsets[ep]
            ax.annotate(
                txt,
                (r_v, b_v),
                xytext=(r_v * fx, b_v * fy),
                fontsize=7.2,
                arrowprops={"arrowstyle": "-", "color": "#7f8c8d", "lw": 0.7},
            )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"First Acceleration Zone Radius $R_{\rm FAZ}\ /\ r_g$")
    ax.set_ylabel(r"Equipartition Magnetic Field $B_{\rm eq}\ (\mathrm{G})$")
    ax.set_title(r"(c) First-Principles Equipartition $(B_{\rm eq}, R_{\rm FAZ})$")
    ax.set_xlim(5.0, 2.5e4)
    # Extra lower headroom keeps the bottom-left legend completely clear of GRO J0422's error bar
    ax.set_ylim(3.5e2, 3.8e5)
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.7)

    fig.savefig(fig_dir / "fig3_luminosity_correlations_and_equipartition.png")
    plt.close(fig)


def _fig4_xray_prediction_cooling_break_and_audit(
    summary: dict, res: dict[str, np.ndarray], f35_rows: list[dict[str, str]], fig_dir: pathlib.Path
) -> None:
    """Fig. 4: Predicted jet X-ray luminosity (Fig. 5), inverted E_cool, and verification audit."""
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.0))
    fig.subplots_adjust(wspace=0.42)

    lx = res["fig5_lx_ledd"]
    p_ex = res["fig5_pred_2_10_ledd"]
    p_5b = res["fig5_pred_5x_box_ledd"]
    ec_bol = res["fig5_ecool_kev_bol5"]
    is_ll = res["fig5_is_lower"] == 1
    is_bh = res["fig5_is_bh"] == 1
    ep_ids = [str(s) for s in res["fig5_epoch_id"]]

    # (a) Fig. 5: Predicted jet X-ray luminosity vs Observed L_X / L_Edd
    ax = axes[0]
    m_bh_d = is_bh & (~is_ll)
    m_bh_l = is_bh & is_ll
    m_ns = ~is_bh

    ax.scatter(
        np.log10(lx[m_bh_d]),
        np.log10(p_5b[m_bh_d]),
        s=46,
        color="#1f4e79",
        zorder=4,
        label=r"5$\times$ bol. midpoint (Fig. 5 conv.)",
    )
    ax.scatter(
        np.log10(lx[m_bh_d]),
        np.log10(p_ex[m_bh_d]),
        s=34,
        marker="s",
        color="#16a085",
        alpha=0.85,
        zorder=3,
        label=r"Direct 2–10 keV integral ($\div 5.53$)",
    )
    ax.errorbar(
        np.log10(lx[m_bh_l]),
        np.log10(p_5b[m_bh_l]),
        yerr=0.30,
        lolims=True,
        fmt="^",
        ms=5.5,
        color="#1b6b3a",
        label="Lower limits (GS 1354, V4641)",
    )
    ax.scatter(
        np.log10(lx[m_ns]),
        np.log10(p_5b[m_ns]),
        s=48,
        facecolors="white",
        edgecolors="k",
        lw=1.4,
        zorder=4,
        label="NS 4U 0614+09",
    )
    f5 = [r for r in f35_rows if r["panel"] == "fig5"]
    ax.scatter(
        [float(r["x_val"]) for r in f5],
        [float(r["y_val"]) for r in f5],
        s=62,
        facecolors="none",
        edgecolors="#e67e22",
        lw=0.9,
        zorder=5,
        label="Paper Fig. 5 vector points",
    )

    xg = np.linspace(-8.8, 0.2, 40)
    ax.plot(xg, xg, "k-", lw=1.4, label=r"$L_{\rm X,jet} = L_{\rm X,obs}$ (100%)")
    ax.plot(xg, xg - 1.0, "k--", lw=1.0, alpha=0.7, label="10% X-ray contribution")
    ax.set_xlabel(r"Observed $\log_{10}(L_{\rm X} / L_{\rm Edd})$")
    ax.set_ylabel(r"Predicted Jet $\log_{10}(L_{\rm X,jet} / L_{\rm Edd})$")
    ax.set_title(r"(a) Extrapolated Jet X-Ray Luminosity ($\alpha=-0.8$, Fig. 5)")
    ax.set_xlim(-8.8, 0.2)
    # Extra lower headroom keeps the bottom-right legend completely clear of Cyg X-1 (green square)
    ax.set_ylim(-7.25, 0.3)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.8)

    # (b) Model-dependent cooling-break constraints E_cool vs L_X / L_Edd (alpha=-0.8, da=-0.5)
    ax = axes[1]
    added_finite = False
    added_nosol = False
    added_uncon = False
    for ep, lxv, ecv, bh in zip(ep_ids, lx, ec_bol, is_bh):
        if not bh:
            continue
        xl = math.log10(lxv)
        if math.isfinite(ecv):
            ax.errorbar(
                [xl],
                [ecv],
                yerr=[0.35 * ecv],
                uplims=True,
                fmt="o",
                ms=6.2,
                color="#c0392b",
                label=None if added_finite else r"Allowed $E_{\rm cool}$ upper bound",
            )
            added_finite = True
            dx_lbl = 0.25 if xl < -5 else (0.55 if ep == "xtej1118_00" else -2.30)
            dy_fac = 1.45 if ep == "xtej1118_00" else (0.38 if ep == "4u1543_02" else 1.55)
            lbl_map = {
                "groj0422_q": "GRO J0422\n(<8.8 eV)",
                "xtej1118_00": "J1118 (00)\n(<3.2 keV)",
                "4u1543_02": "4U 1543\n(<2.3 keV)",
            }
            ax.annotate(
                lbl_map.get(ep, ep),
                (xl, ecv),
                xytext=(xl + dx_lbl, ecv * dy_fac),
                fontsize=7.2,
                arrowprops={"arrowstyle": "-", "color": "#c0392b", "lw": 0.7},
            )
        elif math.isnan(ecv):
            # Even E_cool = E_break (0.509 eV) overshoots L_X by 5.46x -> no cooling solution
            eb_kev = (10.0**14.09) / bps.KEV_TO_HZ
            ax.scatter(
                [xl],
                [eb_kev],
                marker="X",
                s=64,
                color="#8e44ad",
                zorder=5,
                label=None if added_nosol else r"No cooling soln ($E_{\rm cool}\geq E_{\rm b}$)",
            )
            added_nosol = True
            ax.annotate(
                "A0620–00 (q)\nNo cooling soln\n(needs cutoff / steeper $\\alpha$)",
                (xl, eb_kev),
                xytext=(xl + 0.45, eb_kev * 1.9),
                fontsize=7.0,
                arrowprops={"arrowstyle": "-", "color": "#8e44ad", "lw": 0.7},
            )
        else:
            # Unbroken extrapolation already <= L_X -> unconstrained below 10 keV
            ax.scatter(
                [xl],
                [10.0],
                marker="s",
                s=34,
                facecolors="white",
                edgecolors="#1f4e79",
                lw=1.3,
                zorder=4,
                label=None if added_uncon else "No upper bound (shown at 10 keV)",
            )
            added_uncon = True

    ax.axhline(10.0, color="#1f4e79", ls=":", lw=0.9, alpha=0.6)
    ax.axhspan(0.003, 0.1, color="#8e44ad", alpha=0.10, label="UV band (3–100 eV)")
    ax.axhspan(2.0, 10.0, color="#1f4e79", alpha=0.10, label="X-ray band (2–10 keV)")
    ax.set_yscale("log")
    ax.set_xlabel(r"Observed $\log_{10}(L_{\rm X} / L_{\rm Edd})$")
    ax.set_ylabel(r"Allowed Cooling-Break Energy $E_{\rm cool}\ (\mathrm{keV})$")
    ax.set_title(r"(b) Model-Dependent Cooling-Break Bounds ($\Delta\alpha=-0.5$)")
    ax.set_xlim(-8.8, 0.2)
    ax.set_ylim(2.0e-4, 35.0)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.6)

    # (c) Uniform dimensionless multiplicative ratio comparison across conventions & physics
    ax = axes[2]
    pop = summary["population"]
    th = summary["theory_scaling"]
    v404_shift_fac = 10.0 ** abs(float(summary["sed_fits"]["v404_89"]["curvature_shift_dex"]))
    eq6_mass_ratio = float(th["mass_scatter_3_30_eq6typo_p3"]) / float(
        th["mass_scatter_3_30_exact_p3"]
    )
    labels = [
        "Eddington $C_{\\rm Edd}$\n(1.38 / 1.26e38)",
        "GRO J0422 $L_{\\rm X}$\n(Table 2 / §2.1 prose)",
        "Eq. (6) vs. HS03\nmass scatter ($p=3$)",
        "V404 Cyg $\\nu_{\\rm b}$ shift\n(direct / no-IR)",
        "Fig. 5 jet X-ray\n($5\\times$ box / 2–10 int)",
    ]
    ratios = [
        float(pop["edd_ratio_paper_to_pure_h"]),
        float(pop["groj0422_lx_ratio_table_to_prose"]),
        eq6_mass_ratio,
        v404_shift_fac,
        float(pop["fig5_box5_to_exact_ratio"]),
    ]
    colors = ["#2980b9", "#e67e22", "#c0392b", "#8e44ad", "#16a085"]
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, ratios, color=colors, height=0.56, alpha=0.88)
    ax.axvline(1.0, color="k", ls="--", lw=1.1, alpha=0.75, label="Exact equality (1.0×)")
    for bar, val in zip(bars, ratios):
        ax.text(
            val + 0.12,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.2f}$\\times$",
            va="center",
            fontsize=8.0,
            fontweight="bold",
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("Dimensionless Multiplicative Ratio")
    ax.set_title("(c) Key Scale & Convention Ratios")
    ax.set_xlim(0.0, 6.6)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.2)

    fig.savefig(fig_dir / "fig4_xray_prediction_cooling_break_and_audit.png")
    plt.close(fig)


def generate_figures(out_dir: pathlib.Path) -> None:
    _set_style()
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    res = dict(np.load(out_dir / "results.npz", allow_pickle=False))
    sed_rows = _load_csv(REF_DIR / "fig1_sed_points.csv")
    lc_rows = _load_csv(REF_DIR / "fig2_4u1543_lc.csv")
    f35_rows = _load_csv(REF_DIR / "fig3_to_5_vector_points.csv")

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _fig1_individual_seds_and_disc(summary, sed_rows, lc_rows, fig_dir)
    _fig2_break_frequency_vs_luminosity(summary, res, f35_rows, fig_dir)
    _fig3_luminosity_correlations_and_equipartition(summary, res, f35_rows, fig_dir)
    _fig4_xray_prediction_cooling_break_and_audit(summary, res, f35_rows, fig_dir)
    print(f"Generated 4 figures in {fig_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Russell+2013 figures.")
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    generate_figures(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
