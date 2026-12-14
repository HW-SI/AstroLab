"""Independent verification suite for Nimmo, Pleunis et al. (2025) FRB 20221022A reproduction.

Reads ``results.npz`` and ``summary.json`` from ``--out`` (default ``outputs/``)
and verifies 9 independent physical, Fourier, statistical, geometric, vector-PDF,
estimator, mutation-sensitive stored-array, and convergence checks.

Run:
    ./.conda/bin/python reproductions/2025_frb_two_screen_scintillation/verify.py [--out DIR]
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.fft import next_fast_len
from scipy.integrate import dblquad, quad

from astrolab import scintillation as sc
from astrolab import spectral_acf as sa
from astrolab._io import add_output_argument, output_directory

REF_DIR = Path(__file__).resolve().parent / "reference"
RESULTS: list[tuple[str, bool, str]] = []

# Independent paper v1 constants (hard-coded here so verify catches edits to main.py constants).
REF_D_MPC = 65.189
REF_G_KPC = 0.64
REF_H_HOST_KPC = 11.0
REF_NU_MHZ = 600.0
REF_B1_KHZ = 6.0
REF_B2_KHZ = 124.0
REF_B2_J_KHZ = 128.0
REF_M2 = 0.78
REF_ALPHA1 = 3.9
REF_ALPHA2 = 3.1
REF_G1_FB_KHZ = 3.18
REF_G2_FB_KHZ = 60.3


def record(name: str, ok: bool, detail: str) -> None:
    """Store and print one check outcome."""
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def _load_ref_csv(
    path: Path, x_col: str = "h_kpc", y_col: str = "r_km"
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    buckets: dict[str, list[tuple[float, float]]] = {}
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            buckets.setdefault(row["curve"], []).append((float(row[x_col]), float(row[y_col])))
    return {
        k: (np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
        for k, pts in buckets.items()
    }


def check_masked_acf_exact() -> None:
    """1. Exact masked ACF vs brute-force enumeration, invariance, gap NaN & bad-mask rejection."""
    s = np.array([1.0, 3.0, 9.0, 2.0])
    w = np.array([1, 1, 0, 1], dtype=bool)
    r = sa.masked_spectral_acf(s, df_hz=100.0, mask=w, off_mean=0.0, include_zero_lag=True)
    err_hand = float(np.max(np.abs(r["acf"] - np.array([1.0 / 6.0, -0.25, 0.0, 0.0]))))
    cnt_ok = bool(np.array_equal(r["pair_counts"], np.array([3, 1, 1, 1])))

    rng = np.random.default_rng(777)
    n = 80
    spec = rng.exponential(2.0, size=n) + 1.5
    msk = rng.random(n) > 0.35
    msk[0] = msk[-1] = True
    off = 0.6
    r_fft = sa.masked_spectral_acf(spec, 1e3, mask=msk, off_mean=off, include_zero_lag=True)
    r_sh = sa.masked_spectral_acf(
        spec + 4.2, 1e3, mask=msk, off_mean=off + 4.2, include_zero_lag=True
    )
    r_gn = sa.masked_spectral_acf(
        2.9 * spec, 1e3, mask=msk, off_mean=2.9 * off, include_zero_lag=True
    )

    s_bar = float(np.mean(spec[msk]))
    sig = s_bar - off
    max_bf = 0.0
    for k in range(n):
        vp = msk[: n - k] & msk[k:]
        c = int(np.sum(vp))
        if c > 0:
            ex = float(np.sum((spec[: n - k][vp] - s_bar) * (spec[k:][vp] - s_bar))) / (
                c * sig * sig
            )
            max_bf = max(max_bf, abs(float(r_fft["acf"][k]) - ex))

    v = r_fft["valid"]
    err_inv = max(
        float(np.max(np.abs(r_sh["acf"][v] - r_fft["acf"][v]))),
        float(np.max(np.abs(r_gn["acf"][v] - r_fft["acf"][v]))),
    )
    r_gap = sa.masked_spectral_acf(
        np.array([1.0, 0.0, 0.0, 5.0]),
        1.0,
        mask=np.array([1, 0, 0, 1], bool),
        include_zero_lag=True,
    )
    gap_ok = (not bool(r_gap["valid"][1])) and bool(np.isnan(r_gap["acf"][1]))

    # Reject NaN in mask explicitly.
    nan_rejected = False
    try:
        sa.masked_spectral_acf(np.array([1.0, 2.0, 3.0]), 1.0, mask=np.array([1.0, np.nan, 1.0]))
    except ValueError:
        nan_rejected = True

    ok = (
        cnt_ok
        and err_hand < 1e-12
        and max_bf < 1e-12
        and err_inv < 1e-12
        and gap_ok
        and nan_rejected
    )
    record(
        "1 masked ACF brute-force, invariance & mask validation",
        ok,
        f"hand={err_hand:.1e}, N=80 O(N^2)={max_bf:.1e}, inv={err_inv:.1e}, "
        f"gap_NaN={gap_ok}, nan_mask_rejected={nan_rejected}",
    )


def check_discrete_fft_covariance_and_channel_attenuation() -> None:
    """2. Discrete simulator grid covariance (anti-aliasing), causal FT & 2D top-hat quadrature."""
    # Direct test of simulator's discrete grid covariance at endpoint lag (N=1024, narrow 200 Hz)
    # and small-N wide-HWHM case (N=8, 12 kHz).
    max_disc_err = 0.0
    for n_c, df_c, g_c, lag_k in ((1024, 1.0e3, 200.0, 1023), (8, 1.0e3, 12.0e3, 5)):
        tau_c = 1.0 / (2.0 * np.pi * g_c)
        ov = max(1, int(np.ceil(12.0 * tau_c * df_c)))
        t_sp = ov / df_c
        m_c = int(next_fast_len(max(4 * ov * n_c, int(np.ceil(20.0 * t_sp / tau_c)))))
        dt_c = t_sp / m_c
        q_c = np.exp(-dt_c / tau_c)
        rho_disc = ((1.0 - q_c) ** 2) / (
            1.0 - 2.0 * q_c * np.cos(2.0 * np.pi * lag_k * ov / m_c) + q_c * q_c
        )
        rho_cont = 1.0 / (1.0 + ((lag_k * df_c) / g_c) ** 2)
        max_disc_err = max(max_disc_err, abs(rho_disc - rho_cont))

    # Independent causal Fourier transform check.
    tau = 1.0e-5
    gamma = 1.0 / (2.0 * np.pi * tau)
    max_ft_err = 0.0
    for u_val in (0.5 * gamma, gamma, 2.0 * gamma):
        re_i, _ = quad(
            lambda t: np.exp(-t / tau) / tau * np.cos(2.0 * np.pi * u_val * t),
            0.0,
            30.0 * tau,
            epsrel=1e-9,
        )
        im_i, _ = quad(
            lambda t: -np.exp(-t / tau) / tau * np.sin(2.0 * np.pi * u_val * t),
            0.0,
            30.0 * tau,
            epsrel=1e-9,
        )
        max_ft_err = max(
            max_ft_err, abs(re_i * re_i + im_i * im_i - 1.0 / (1.0 + (u_val / gamma) ** 2))
        )

    q_val = 1.5
    exact_2d, _ = dblquad(
        lambda a, b: 1.0 / (1.0 + (a - b) ** 2),
        0.0,
        q_val,
        lambda _: 0.0,
        lambda _: q_val,
        epsrel=1e-8,
    )
    err_ch = abs(float(sc.channel_averaging_attenuation(q_val, 1.0)) - exact_2d / (q_val * q_val))

    ok = max_disc_err < 2e-3 and max_ft_err < 1e-6 and err_ch < 1e-5
    record(
        "2 discrete FFT covariance, causal FT & channel quadrature",
        ok,
        f"disc_grid err={max_disc_err:.2e}, causal_FT={max_ft_err:.1e}, 2D_tophat={err_ch:.1e}",
    )


def check_simulator_statistics_and_cross_term() -> None:
    """3. Direct simulator exponential stats & raw 2-gain cross-term m_1 > 1 (no clamping)."""
    rng = np.random.default_rng(202509)
    # Test the actual simulator output directly (not independent random draws).
    means, sec_moms, tails = [], [], []
    for _ in range(16):
        s_sim = sc.simulate_scintillated_spectrum(16384, 762.94, 4.0e3, rng, n_patches=1)
        means.append(float(np.mean(s_sim)))
        sec_moms.append(float(np.mean(s_sim * s_sim)))
        tails.append(float(np.mean(s_sim > 1.0)))
    mean_err = abs(float(np.mean(means)) - 1.0)
    m2_err = abs(float(np.mean(sec_moms)) - 2.0)
    tail_err = abs(float(np.mean(tails)) - np.exp(-1.0))
    stats_ok = mean_err < 0.03 and m2_err < 0.08 and tail_err < 0.03

    # Independent two-screen gain product: zero-lag var = 1 + 2 m_2^2 => narrow = 1 + m_2^2.
    disc = 2.0 * REF_M2**2 - 1.0
    w_b = np.array([0.5 * (1.0 + np.sqrt(disc)), 0.5 * (1.0 - np.sqrt(disc))])
    raw_narrow_vars = []
    for _ in range(16):
        g1 = sc.simulate_scintillated_spectrum(16384, 762.94, 4.0e3, rng, n_patches=1)
        g2 = sc.simulate_scintillated_spectrum(
            16384, 762.94, 120.0e3, rng, n_patches=2, patch_weights=w_b
        )
        acf0 = float(
            sa.masked_spectral_acf(g1 * g2, 762.94, max_lag_bins=10, include_zero_lag=True)["acf"][
                0
            ]
        )
        raw_narrow_vars.append(acf0 - REF_M2 * REF_M2)
    raw_mean_var = float(np.mean(raw_narrow_vars))
    exact_var = 1.0 + REF_M2 * REF_M2
    err_var = abs(raw_mean_var - exact_var)

    ok = stats_ok and raw_mean_var > 1.0 and err_var < 0.18
    record(
        "3 simulator exponential stats & raw 2-gain cross-term",
        ok,
        f"sim mean_err={mean_err:.3f}, m2_err={m2_err:.3f}, tail_err={tail_err:.3f}; "
        f"raw narrow var={raw_mean_var:.3f} vs {exact_var:.3f}",
    )


def check_finite_source_quadrature_and_mc(res: dict[str, np.ndarray]) -> None:
    """4. Independent 2D/1D Gaussian source decoherence quadrature vs analytic & stored MC."""
    max_q_err = 0.0
    for r in (0.15, 0.5, 1.2, 3.0):
        v1, _ = quad(
            lambda u: np.exp(-0.5 * u * u / (2.0 * r * r) - u * u) / np.sqrt(4.0 * np.pi * r * r),
            -20.0 * r,
            20.0 * r,
            epsrel=1e-9,
        )
        m1 = float(sc.finite_source_modulation(r, 1.0, ndim=1))
        m2 = float(sc.finite_source_modulation(r, 1.0, ndim=2))
        max_q_err = max(max_q_err, abs(m1 * m1 - v1), abs(m2 * m2 - v1 * v1))

    # Independently recompute stored exact arrays too (catches array corruption).
    rc = res["r_chi_grid"]
    err_arr2 = float(np.max(np.abs(res["m_2d_exact"] - (1.0 + 4.0 * rc**2) ** (-0.5))))
    err_arr1 = float(np.max(np.abs(res["m_1d_exact"] - (1.0 + 4.0 * rc**2) ** (-0.25))))
    mc2_err = float(np.max(np.abs(res["m_2d_mc"] - res["m_2d_exact"])))
    mc1_err = float(np.max(np.abs(res["m_1d_mc"] - res["m_1d_exact"])))
    ok = (
        max_q_err < 1e-6
        and err_arr2 < 1e-12
        and err_arr1 < 1e-12
        and mc2_err < 0.06
        and mc1_err < 0.06
    )
    record(
        "4 finite-source 2D/1D quadrature & stored MC closure",
        ok,
        f"quad={max_q_err:.1e}, arr={max(err_arr1, err_arr2):.1e}, "
        f"MC 2D={mc2_err:.3f}, 1D={mc1_err:.3f}",
    )


def check_geometry_and_stored_analytic_arrays(
    res: dict[str, np.ndarray], summary: dict[str, object]
) -> None:
    """5. Two-screen finite-distance geometry + full-array check of ED4, Eq. 22, 24, 25-27."""
    bmk = summary["benchmarks"]
    d_m = REF_D_MPC * sc.MPC_TO_M
    p_v1_exact = (
        (d_m**2 * (REF_B1_KHZ * 1e3) * (REF_B2_KHZ * 1e3))
        / ((REF_NU_MHZ * 1e6) ** 2)
        / (sc.KPC_TO_M**2)
    )
    err_p_v1 = abs(float(bmk["p_v1_kpc2"]) / p_v1_exact - 1.0)

    # Exact finite-distance check distinguishable from g*h.
    geom_far = sc.two_screen_geometry(d_m, 0.2 * d_m, 0.5 * d_m, 600e6, 6e3, 124e3)
    ex_far = (0.2 * d_m) * (0.5 * d_m) * (0.8 / 0.5)
    err_far = abs(float(geom_far["l_eff_sq_m2"]) / ex_far - 1.0)

    # Full-array independent verification of ED Fig. 4 curves.
    g_kpc = res["g_grid_kpc"]
    h_unclip = p_v1_exact / g_kpc
    h_clip = np.minimum(h_unclip, REF_H_HOST_KPC)
    r_pref = (
        np.sqrt(
            sc.C_SI
            * sc.KPC_TO_M
            * (REF_B2_KHZ * 1e3)
            * (REF_M2 ** (-2) - 1.0)
            / (8.0 * np.pi * (REF_NU_MHZ * 1e6) ** 2)
        )
        / 1e3
    )
    err_ed4_u = float(
        np.max(np.abs(res["r_ed4_unclipped_km"] / (r_pref * np.sqrt(h_unclip)) - 1.0))
    )
    err_ed4_c = float(np.max(np.abs(res["r_ed4_clipped_km"] / (r_pref * np.sqrt(h_clip)) - 1.0)))

    # Full-array verification of m2_source_model (Eq. 22), m2_screen_model (Eq. 24),
    # and b_res_src_khz / b_res_scr_khz (Eqs. 25-27).
    nu = res["nu_grid_mhz"]
    nr = nu / REF_NU_MHZ
    b1_nu = REF_B1_KHZ * (nr**REF_ALPHA1)
    b2_nu = REF_B2_KHZ * (nr**REF_ALPHA2)
    r_11_m = r_pref * np.sqrt(REF_H_HOST_KPC) * 1e3
    chi2_nu = (1.0 / (nu * 1e6)) * np.sqrt(
        sc.C_SI * (REF_H_HOST_KPC * sc.KPC_TO_M) * (b2_nu * 1e3) / (2.0 * np.pi)
    )
    m2_src_ex = (1.0 + 4.0 * (r_11_m / chi2_nu) ** 2) ** (-0.5)
    c_ts = (REF_M2 ** (-2) - 1.0) * (REF_B1_KHZ * REF_B2_KHZ) / (REF_NU_MHZ**2)
    m2_scr_ex = (1.0 + c_ts * (nu**2) / (b1_nu * b2_nu)) ** (-0.5)
    b0 = REF_B2_KHZ * REF_M2 * (nr**4)
    sig0 = np.sqrt(REF_M2 ** (-2) - 1.0) / 2.0
    b_src_ex = b0 * np.sqrt(1.0 + 4.0 * (sig0 * nr ** (-1.0)) ** 2)
    b_scr_ex = b0 * np.sqrt(1.0 + 4.0 * (sig0 * nr ** (-3.0)) ** 2)

    err_m2_src = float(np.max(np.abs(res["m2_source_model"] - m2_src_ex)))
    err_m2_scr = float(np.max(np.abs(res["m2_screen_model"] - m2_scr_ex)))
    err_b_src = float(np.max(np.abs(res["b_res_src_khz"] / b_src_ex - 1.0)))
    err_b_scr = float(np.max(np.abs(res["b_res_scr_khz"] / b_scr_ex - 1.0)))
    err_m2_un = abs(float(bmk["m2_screen_unanchored_600"]) - 0.36723)

    ok = (
        err_p_v1 < 1e-6
        and err_far < 1e-12
        and err_ed4_u < 1e-10
        and err_ed4_c < 1e-10
        and err_m2_src < 1e-10
        and err_m2_scr < 1e-10
        and err_b_src < 1e-10
        and err_b_scr < 1e-10
        and err_m2_un < 1e-4
    )
    record(
        "5 geometry & full stored analytic arrays (ED4, Eq 22/24/25-27)",
        ok,
        f"P={p_v1_exact:.4f}, far={err_far:.1e}, ED4={max(err_ed4_u, err_ed4_c):.1e}, "
        f"m2={max(err_m2_src, err_m2_scr):.1e}, B_res={max(err_b_src, err_b_scr):.1e}",
    )


def check_frequency_slopes_on_stored_arrays(res: dict[str, np.ndarray]) -> None:
    """6. Partial-resolution local slopes measured directly on stored arrays & asymptotes."""
    nu = res["nu_grid_mhz"]
    i600 = int(np.argmin(np.abs(nu - REF_NU_MHZ)))
    # Central finite difference in log-log space on stored arrays around 600 MHz.
    dln_nu = np.log(nu[i600 + 1] / nu[i600 - 1])
    s_src = float(np.log(res["b_res_src_khz"][i600 + 1] / res["b_res_src_khz"][i600 - 1]) / dln_nu)
    s_scr = float(np.log(res["b_res_scr_khz"][i600 + 1] / res["b_res_scr_khz"][i600 - 1]) / dln_nu)
    ex_src = 4.0 - 1.0 * (1.0 - REF_M2 * REF_M2)  # 3.6084
    ex_scr = 4.0 - 3.0 * (1.0 - REF_M2 * REF_M2)  # 2.8252

    # High- and low-frequency analytic asymptotes.
    sig0 = float(np.sqrt(REF_M2 ** (-2) - 1.0) / 2.0)
    eps = 1e-4

    def _slope(p: float, nr: float) -> float:
        hi = float(
            sc.resolved_scintillation_bandwidth(
                (nr * (1 + eps)) ** 4, sig0 * (nr * (1 + eps)) ** (-p)
            )
        )
        lo = float(
            sc.resolved_scintillation_bandwidth(
                (nr * (1 - eps)) ** 4, sig0 * (nr * (1 - eps)) ** (-p)
            )
        )
        return float(np.log(hi / lo) / np.log((1 + eps) / (1 - eps)))

    a_hi, a_src_lo, a_scr_lo = _slope(1.0, 100.0), _slope(1.0, 0.005), _slope(3.0, 0.05)
    ok = (
        abs(s_src - ex_src) < 5e-3
        and abs(s_scr - ex_scr) < 5e-3
        and abs(a_hi - 4.0) < 1e-3
        and abs(a_src_lo - 3.0) < 1e-3
        and abs(a_scr_lo - 1.0) < 1e-3
    )
    record(
        "6 stored partial-resolution slopes & asymptotes",
        ok,
        f"stored @600MHz: src={s_src:.4f} ({ex_src:.4f}), scr={s_scr:.4f} ({ex_scr:.4f}); "
        f"asymp=({a_hi:.3f}, {a_src_lo:.3f}, {a_scr_lo:.3f})",
    )


def check_fig3_and_ed4_pdf_curves(
    m, res: dict[str, np.ndarray], summary: dict[str, object]
) -> None:
    """7. Quantitative Fig. 3 & ED Fig. 4 vector-PDF curve agreement & shock benchmarks."""
    bmk = summary["benchmarks"]
    err_r11_v1 = abs(float(bmk["r_at_11kpc_v1_km"]) - 29960.45) / 29960.45
    err_r11_j = abs(float(bmk["r_at_11kpc_journal_km"]) - 30439.85) / 30439.85
    err_gbrk = abs(float(bmk["g_break_v1_kpc"]) - 0.79841) / 0.79841

    r1kpc = float(m.emission_size_km(np.array([1.0]), REF_B2_KHZ, REF_M2)[0])
    err_shock_exact = abs(float(bmk["h_shock_lower_v1_kpc"]) - 146.952) / 146.952
    h_shock_round = (1.1e5 / r1kpc) ** 2
    err_shock_round = abs(h_shock_round - 148.28) / 148.28

    # Vector-extracted Fig. 3 curves.
    ref3 = _load_ref_csv(REF_DIR / "fig3_paper_curves.csv", "h_kpc", "r_km")
    pdf3_errs = {}
    for cname, arr_key in (
        ("central", "r_v1_central_km"),
        ("lower_bound", "r_v1_lo3_km"),
        ("upper_bound", "r_v1_hi3_km"),
    ):
        hx, ry = ref3[cname]
        interp_r = np.exp(np.interp(np.log(hx), np.log(res["h_grid_kpc"]), np.log(res[arr_key])))
        pdf3_errs[cname] = float(np.max(np.abs(interp_r / ry - 1.0)))

    # Vector-extracted ED Fig. 4 coherence envelope (differs by 0.10% from 0.8 kpc rounding).
    ref4 = _load_ref_csv(REF_DIR / "figED4_paper_curves.csv", "g_kpc", "r_km")
    gx, ry4 = ref4["coherence_envelope"]
    interp_ed4 = np.exp(
        np.interp(np.log(gx), np.log(res["g_grid_kpc"]), np.log(res["r_ed4_unclipped_km"]))
    )
    ed4_pdf_err = float(np.max(np.abs(interp_ed4 / ry4 - 1.0)))

    ok = (
        err_r11_v1 < 1e-4
        and err_r11_j < 1e-4
        and err_gbrk < 1e-4
        and err_shock_exact < 2e-3
        and err_shock_round < 2e-3
        and max(pdf3_errs.values()) < 5e-3
        and ed4_pdf_err < 2e-3
    )
    record(
        "7 Fig. 3 & ED Fig. 4 vector-PDF curves & shock benchmarks",
        ok,
        f"R(11kpc)={bmk['r_at_11kpc_v1_km']:.1f} km, "
        f"h_shock={bmk['h_shock_lower_v1_kpc']:.2f} kpc; "
        f"Fig3 PDF={max(pdf3_errs.values()):.2e}, ED4 PDF={ed4_pdf_err:.2e}",
    )


def check_ensembles_and_stored_consistency(
    m, res: dict[str, np.ndarray], summary: dict[str, object]
) -> None:
    """8. Stored-array recomputation of 2-screen & 8-subband ensembles, fitter guards & scallop."""
    # Recompute two-screen ensemble statistics directly from stored arrays (mutation-proof!).
    g_ts = res["two_scr_gammas_khz"]
    m_ts = res["two_scr_mods"]
    ts_sum = summary["two_screen_ensemble"]
    med_g1_arr, med_g2_arr = float(np.median(g_ts[:, 0])), float(np.median(g_ts[:, 1]))
    med_m1_arr, med_m2_arr = float(np.median(m_ts[:, 0])), float(np.median(m_ts[:, 1]))
    ts_sum_match = (
        abs(med_g1_arr - float(ts_sum["trial_median_gammas_khz"][0])) < 1e-9
        and abs(med_g2_arr - float(ts_sum["trial_median_gammas_khz"][1])) < 1e-9
        and abs(med_m1_arr - float(ts_sum["trial_median_mods"][0])) < 1e-9
        and abs(med_m2_arr - float(ts_sum["trial_median_mods"][1])) < 1e-9
        and float(np.mean(res["two_scr_ok"])) > 0.95
        and float(np.mean(res["two_scr_hit_bound"])) < 0.05
    )
    # Check stored fb_fit directly matches lorentzian_mixture on stored parameters.
    fb_recomp = sa.lorentzian_mixture(
        res["fb_lags_khz"], res["fb_gammas_khz"], res["fb_mods"], offset=float(res["fb_offset"][0])
    )
    fb_fit_err = float(np.max(np.abs(res["fb_fit"] - fb_recomp)))
    fb_g1_err = abs(float(res["fb_gammas_khz"][0]) / REF_G1_FB_KHZ - 1.0)
    fb_g2_err = abs(float(res["fb_gammas_khz"][1]) / REF_G2_FB_KHZ - 1.0)
    ts_g2_err = abs(med_g2_arr / REF_G2_FB_KHZ - 1.0)

    # Recompute 8-subband (7-band fit) ensemble directly from stored rec_bw_masked_khz arrays!
    ln_f = np.log(res["subband_freqs_mhz"][:7] / REF_NU_MHZ)
    re_b600_m, re_a_m, re_b600_u, re_a_u = [], [], [], []
    for row_m, row_u in zip(res["rec_bw_masked_khz"], res["rec_bw_unmasked_khz"]):
        sm, im = np.polyfit(ln_f, np.log(row_m[:7]), 1)
        su, iu = np.polyfit(ln_f, np.log(row_u[:7]), 1)
        re_b600_m.append(float(np.exp(im)))
        re_a_m.append(float(sm))
        re_b600_u.append(float(np.exp(iu)))
        re_a_u.append(float(su))

    ens = summary["synthetic_ensemble"]
    arr_sum_match = (
        abs(float(np.median(re_b600_m)) - float(ens["median_b600_masked_khz"])) < 1e-8
        and abs(float(np.median(re_a_m)) - float(ens["median_alpha_masked"])) < 1e-8
        and abs(float(np.median(re_b600_u)) - float(ens["median_b600_unmasked_khz"])) < 1e-8
        and abs(float(np.median(re_a_u)) - float(ens["median_alpha_unmasked"])) < 1e-8
        and int(res["subband_freqs_mhz"].size) == 8
    )

    err_b_m = abs(float(np.median(re_b600_m)) / REF_B2_KHZ - 1.0)
    err_b_u = abs(float(np.median(re_b600_u)) / REF_B2_KHZ - 1.0)
    err_a_m = abs(float(np.median(re_a_m)) - 4.0)
    err_a_u = abs(float(np.median(re_a_u)) - 4.0)
    err_m = abs(float(np.median(res["rec_m_masked"][:, :7])) - REF_M2)

    # Verify fitters explicitly raise ValueError on all-NaN input (no silent fallback to p0!).
    nan_guard_ok = False
    try:
        m.fit_single(np.array([1.0, 2.0]), np.array([np.nan, np.nan]))
    except ValueError:
        try:
            m.fit_two(np.array([1.0, 2.0]), np.array([np.nan, np.nan]))
        except ValueError:
            nan_guard_ok = True

    # Fixed-period instrumental scallop (390.625 kHz) stays fixed in lag.
    f_ch = np.arange(8192, dtype=np.float64) * m.DF_CHIME_HZ
    a_sc = sa.masked_spectral_acf(
        1.0 + 0.3 * np.cos(2.0 * np.pi * f_ch / 390625.0), m.DF_CHIME_HZ, max_lag_bins=600
    )
    i_pk = 250 + int(np.argmax(a_sc["acf"][250:]))
    lag_pk_khz = float(a_sc["lags_hz"][i_pk]) / sc.KHZ_TO_HZ

    # Scale-aware MC tolerance grounded in 1/sqrt(N_trials) median sampling error:
    # at N=24 (default): tol_b=12.1%, tol_a=0.37; at N=8 (test): tol_b=17.4%, tol_a=0.54.
    n_tr = max(1, int(res["rec_bw_masked_khz"].shape[0]))
    tol_b = 0.05 + 0.35 / np.sqrt(n_tr)
    tol_a = 0.15 + 1.10 / np.sqrt(n_tr)

    ok = (
        ts_sum_match
        and fb_fit_err < 1e-12
        and fb_g1_err < 0.15
        and fb_g2_err < 0.15
        and ts_g2_err < 0.18
        and arr_sum_match
        and err_b_m < tol_b
        and err_b_u < tol_b
        and err_a_m < tol_a
        and err_a_u < tol_a
        and err_m < 0.08
        and nan_guard_ok
        and abs(lag_pk_khz - 390.625) < 2.0
    )
    record(
        "8 stored 2-screen & 8-subband recovery, guards & scallop",
        ok,
        f"2-scr med=({med_g1_arr:.2f}, {med_g2_arr:.1f}) kHz [fit=({res['fb_gammas_khz'][0]:.2f}, "
        f"{res['fb_gammas_khz'][1]:.1f}), hit={float(np.mean(res['two_scr_hit_bound'])):.0%}]; "
        f"8-sb B600={np.median(re_b600_m):.1f} kHz, a={np.median(re_a_m):.2f}, "
        f"nan_guard={nan_guard_ok}",
    )


def check_positivity_and_scale_convergence(
    m, res: dict[str, np.ndarray], summary: dict[str, object]
) -> None:
    """9. Finiteness/positivity and genuine scale convergence (test vs default grid & MC)."""
    all_finite = all(bool(np.all(np.isfinite(arr))) for arr in res.values())
    pos_keys = ["r_v1_central_km", "r_ed4_clipped_km", "b_res_src_khz", "m2_source_model", "att_ch"]
    all_pos = all(float(np.min(res[k])) > 0.0 for k in pos_keys)

    cmp_scale = "default" if summary.get("scale") == "test" else "test"
    with tempfile.TemporaryDirectory() as tmp:
        sub = m.run_reproduction(cmp_scale, Path(tmp), make_plots=False)
        with np.load(Path(tmp) / "results.npz") as d_sub:
            sub_res = {k: d_sub[k] for k in d_sub.files}

    # Interpolated curve convergence across grid refinement (test 256 vs default 1024 nodes).
    r_interp = np.exp(
        np.interp(
            np.log(sub_res["h_grid_kpc"]),
            np.log(res["h_grid_kpc"]),
            np.log(res["r_v1_central_km"]),
        )
    )
    curve_diff = float(np.max(np.abs(r_interp / sub_res["r_v1_central_km"] - 1.0)))
    ens_diff_b = abs(
        float(sub["synthetic_ensemble"]["median_b600_masked_khz"])
        / float(summary["synthetic_ensemble"]["median_b600_masked_khz"])
        - 1.0
    )
    ts_diff_g2 = abs(
        float(sub["two_screen_ensemble"]["trial_median_gammas_khz"][1])
        / float(summary["two_screen_ensemble"]["trial_median_gammas_khz"][1])
        - 1.0
    )
    ok = all_finite and all_pos and curve_diff < 1e-4 and ens_diff_b < 0.15 and ts_diff_g2 < 0.20
    record(
        f"9 finiteness & scale convergence ({summary.get('scale')} vs {cmp_scale})",
        ok,
        f"finite={all_finite}, pos={all_pos}, grid_interp={curve_diff:.2e}, "
        f"B600_diff={ens_diff_b:.2%}, 2scr_g2_diff={ts_diff_g2:.2%}",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify Nimmo, Pleunis et al. (2025) FRB reproduction."
    )
    add_output_argument(parser)
    out = output_directory(parser, __file__, parser.parse_args().out)
    start = time.perf_counter()

    m = importlib.import_module("main")
    with np.load(out / "results.npz") as data:
        res = {k: data[k] for k in data.files}
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))

    check_masked_acf_exact()
    check_discrete_fft_covariance_and_channel_attenuation()
    check_simulator_statistics_and_cross_term()
    check_finite_source_quadrature_and_mc(res)
    check_geometry_and_stored_analytic_arrays(res, summary)
    check_frequency_slopes_on_stored_arrays(res)
    check_fig3_and_ed4_pdf_curves(m, res, summary)
    check_ensembles_and_stored_consistency(m, res, summary)
    check_positivity_and_scale_convergence(m, res, summary)

    failed = [name for name, ok, _ in RESULTS if not ok]
    elapsed = time.perf_counter() - start
    report = {
        "passed": len(RESULTS) - len(failed),
        "total": len(RESULTS),
        "elapsed_s": round(elapsed, 2),
        "checks": [{"name": name, "ok": ok, "detail": detail} for name, ok, detail in RESULTS],
    }
    (out / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed in {elapsed:.1f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
