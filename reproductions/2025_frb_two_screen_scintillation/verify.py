"""Independent verification suite for Nimmo, Pleunis et al. (2025) FRB 20221022A reproduction.

Reads ``results.npz`` and ``summary.json`` from ``--out`` (default ``outputs/``)
and verifies 9 independent physical, Fourier, statistical, geometric, vector-PDF,
estimator, and convergence checks. Writes ``verification.json``.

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
from scipy.integrate import dblquad, quad

from astrolab import scintillation as sc
from astrolab._io import add_output_argument, output_directory

REF_DIR = Path(__file__).resolve().parent / "reference"
RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str) -> None:
    """Store and print one check outcome."""
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def _load_ref_csv(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    buckets: dict[str, list[tuple[float, float]]] = {}
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            buckets.setdefault(row["curve"], []).append((float(row["h_kpc"]), float(row["r_km"])))
    return {
        k: (np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
        for k, pts in buckets.items()
    }


def check_masked_acf_exact() -> None:
    """1. Exact masked ACF vs brute-force pair enumeration, invariance & NaN gap handling."""
    s = np.array([1.0, 3.0, 9.0, 2.0])
    w = np.array([1, 1, 0, 1], dtype=bool)
    r = sc.masked_spectral_acf(s, df_hz=100.0, mask=w, off_mean=0.0, include_zero_lag=True)
    err_hand = float(np.max(np.abs(r["acf"] - np.array([1.0 / 6.0, -0.25, 0.0, 0.0]))))
    cnt_ok = bool(np.array_equal(r["pair_counts"], np.array([3, 1, 1, 1])))

    # Random irregular mask N=80 direct O(N^2) enumeration check + shift/gain invariance.
    rng = np.random.default_rng(777)
    n = 80
    spec = rng.exponential(2.0, size=n) + 1.5
    msk = rng.random(n) > 0.35
    msk[0] = msk[-1] = True
    off = 0.6
    r_fft = sc.masked_spectral_acf(spec, 1e3, mask=msk, off_mean=off, include_zero_lag=True)
    r_sh = sc.masked_spectral_acf(
        spec + 4.2, 1e3, mask=msk, off_mean=off + 4.2, include_zero_lag=True
    )
    r_gn = sc.masked_spectral_acf(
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
    # Gap lag returns NaN & valid=False.
    r_gap = sc.masked_spectral_acf(
        np.array([1.0, 0.0, 0.0, 5.0]),
        1.0,
        mask=np.array([1, 0, 0, 1], bool),
        include_zero_lag=True,
    )
    gap_ok = (not bool(r_gap["valid"][1])) and bool(np.isnan(r_gap["acf"][1]))

    ok = cnt_ok and err_hand < 1e-12 and max_bf < 1e-12 and err_inv < 1e-12 and gap_ok
    record(
        "1 masked ACF brute-force & invariance",
        ok,
        f"hand err={err_hand:.1e}, N=80 O(N^2) err={max_bf:.1e}, "
        f"shift/gain err={err_inv:.1e}, gap NaN={gap_ok}",
    )


def check_fourier_parseval_and_causal_lorentzian() -> None:
    """2. Parseval identity, causal delay Fourier transform, and 2D top-hat channel quadrature."""
    rng = np.random.default_rng(101)
    x = rng.standard_normal(512) + 1j * rng.standard_normal(512)
    xf = np.fft.fft(x)
    err_parseval = abs(
        float(np.sum(np.abs(x) ** 2)) / (float(np.sum(np.abs(xf) ** 2)) / x.size) - 1.0
    )

    # Independent numerical FT of causal p(t) = exp(-t/tau)/tau -> 1 / (1 + (2 pi tau u)^2).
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
        mod2 = re_i * re_i + im_i * im_i
        exact = 1.0 / (1.0 + (u_val / gamma) ** 2)
        max_ft_err = max(max_ft_err, abs(mod2 - exact))

    # Top-hat channel attenuation vs direct 2D quadrature at q = 1.5.
    q_val = 1.5
    exact_2d, _ = dblquad(
        lambda a, b: 1.0 / (1.0 + (a - b) ** 2),
        0.0,
        q_val,
        lambda _: 0.0,
        lambda _: q_val,
        epsrel=1e-8,
    )
    exact_2d /= q_val * q_val
    err_ch = abs(float(sc.channel_averaging_attenuation(q_val, 1.0)) - exact_2d)

    ok = err_parseval < 1e-12 and max_ft_err < 1e-6 and err_ch < 1e-5
    record(
        "2 Parseval, causal Lorentzian & channel attenuation",
        ok,
        f"Parseval err={err_parseval:.1e}, causal FT err={max_ft_err:.1e}, "
        f"2D top-hat err={err_ch:.1e}",
    )


def check_strong_scintillation_and_cross_term() -> None:
    """3. Exponential point-source stats & two-gain cross-term m_1 > 1."""
    rng = np.random.default_rng(202509)
    n_draws = 20000
    z = (rng.standard_normal(n_draws) + 1j * rng.standard_normal(n_draws)) / np.sqrt(2.0)
    i_exp = np.abs(z) ** 2
    mean_err = abs(float(np.mean(i_exp)) - 1.0)
    m2_err = abs(float(np.mean(i_exp**2)) - 2.0)
    tail_err = abs(float(np.mean(i_exp > 1.0)) - np.exp(-1.0))
    # 5-sigma analytic bounds for n_draws independent draws.
    stats_ok = (
        mean_err < 5.0 / np.sqrt(n_draws)
        and m2_err < 5.0 * np.sqrt(20.0 / n_draws)
        and tail_err < 5.0 / np.sqrt(n_draws)
    )

    # Independent two-screen gain product: narrow (m=1) * broad (m=0.78) -> A_tot = A1 + A2 + A1*A2
    # => apparent narrow peak variance = 1 + m_broad^2 => m_narrow_app = sqrt(1 + 0.78^2) = 1.26823.
    disc = 2.0 * 0.78**2 - 1.0
    w_b = np.array([0.5 * (1.0 + np.sqrt(disc)), 0.5 * (1.0 - np.sqrt(disc))])
    narrow_peaks = []
    for _ in range(12):
        g1 = sc.simulate_scintillated_spectrum(16384, 762.94, 4.0e3, rng, n_patches=1)
        g2 = sc.simulate_scintillated_spectrum(
            16384, 762.94, 120.0e3, rng, n_patches=2, patch_weights=w_b
        )
        acf = sc.masked_spectral_acf(g1 * g2, 762.94, max_lag_bins=30, include_zero_lag=True)["acf"]
        # Zero-lag total = 1 + 2*0.78^2, broad = 0.78^2 => narrow = 1 + 0.78^2.
        narrow_peaks.append(float(np.sqrt(max(acf[0] - 0.78**2, 0.0))))
    m_narrow_sim = float(np.mean(narrow_peaks))
    m_narrow_exact = float(np.sqrt(1.0 + 0.78**2))
    err_cross = abs(m_narrow_sim - m_narrow_exact)

    ok = stats_ok and err_cross < 0.08
    record(
        "3 strong scintillation & 2-gain cross-term",
        ok,
        f"exp stats ok={stats_ok} (mean err={mean_err:.3f}); "
        f"2-gain m_narrow={m_narrow_sim:.3f} vs {m_narrow_exact:.3f}",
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

    mc2_err = float(np.max(np.abs(res["m_2d_mc"] - res["m_2d_exact"])))
    mc1_err = float(np.max(np.abs(res["m_1d_mc"] - res["m_1d_exact"])))
    ok = max_q_err < 1e-6 and mc2_err < 0.06 and mc1_err < 0.06
    record(
        "4 finite-source 2D/1D quadrature & MC closure",
        ok,
        f"quad err={max_q_err:.1e}; max MC vs analytic err 2D={mc2_err:.3f}, 1D={mc1_err:.3f}",
    )


def check_geometric_closure(m, summary: dict[str, object]) -> None:
    """5. Two-screen geometric closure, exact finite-distance symmetry & 1D sheet limits."""
    bmk = summary["benchmarks"]
    err_p_v1 = abs(float(bmk["p_v1_kpc2"]) / 8.78251849 - 1.0)
    err_p_j = abs(float(bmk["p_journal_kpc2"]) / 9.06582554 - 1.0)

    d_m = m.D_SOURCE_MPC * sc.MPC_TO_M
    g_m, h_m = 0.64 * sc.KPC_TO_M, 11.0 * sc.KPC_TO_M
    g1 = sc.two_screen_geometry(d_m, g_m, h_m, 600e6, 6e3, 124e3)
    g2 = sc.two_screen_geometry(d_m, h_m, g_m, 600e6, 6e3, 124e3)
    err_recip = abs(float(g1["l_eff_sq_m2"]) * float(g2["l_eff_sq_m2"]) / ((g_m * h_m) ** 2) - 1.0)
    err_ratio = abs(
        (float(g1["l_cone_m"]) / float(g1["l_c_m"])) ** 2
        / (float(g1["l_eff_sq_m2"]) / float(g1["product_ceiling_m2"]))
        - 1.0
    )
    g_c2 = sc.two_screen_geometry(d_m, g_m, h_m, 600e6, 6e3, 124e3, c1=2.0, c2=2.0)
    err_c2 = abs(float(g_c2["product_ceiling_m2"]) / (0.25 * float(g1["product_ceiling_m2"])) - 1.0)

    # 1D sheet orientation bound: (x1/x2) cos^2(psi) <= P / D^2.
    p_over_d2 = float(g1["product_ceiling_m2"]) / (d_m * d_m)
    psi_crit_deg = float(np.degrees(np.arccos(np.sqrt(min(p_over_d2 / 0.1, 1.0)))))
    psi_off_90 = abs(90.0 - psi_crit_deg)

    ok = (
        err_p_v1 < 1e-6
        and err_p_j < 1e-6
        and err_recip < 1e-12
        and err_ratio < 1e-12
        and err_c2 < 1e-12
        and abs(psi_off_90 - 0.00823) < 5e-4
    )
    record(
        "5 two-screen geometry, reciprocity & sheet bound",
        ok,
        f"P_v1={bmk['p_v1_kpc2']:.4f}, P_j={bmk['p_journal_kpc2']:.4f} kpc^2; "
        f"recip err={err_recip:.1e}; sheet |90-psi|<={psi_off_90:.4f} deg",
    )


def check_frequency_scaling_and_local_slopes() -> None:
    """6. Frequency doubling laws & local logarithmic slopes 4 - p(1 - m^2) (Eqs. 25-27)."""
    m0 = 0.78
    sig0 = float(np.sqrt(m0 ** (-2) - 1.0) / 2.0)
    eps = 1e-4

    def _local_slope(p: float, nu_r: float) -> float:
        b_hi = float(
            sc.resolved_scintillation_bandwidth(
                (nu_r * (1.0 + eps)) ** 4, sig0 * (nu_r * (1.0 + eps)) ** (-p)
            )
        )
        b_lo = float(
            sc.resolved_scintillation_bandwidth(
                (nu_r * (1.0 - eps)) ** 4, sig0 * (nu_r * (1.0 - eps)) ** (-p)
            )
        )
        return float(np.log(b_hi / b_lo) / np.log((1.0 + eps) / (1.0 - eps)))

    s_src = _local_slope(1.0, 1.0)
    s_scr = _local_slope(3.0, 1.0)
    ex_src = 4.0 - 1.0 * (1.0 - m0 * m0)  # 3.6084
    ex_scr = 4.0 - 3.0 * (1.0 - m0 * m0)  # 2.8252

    # Asymptotes: high-nu -> 4; low-nu -> 3 (source) and 1 (screen).
    a_hi = _local_slope(1.0, 100.0)
    a_src_lo = _local_slope(1.0, 0.005)
    a_scr_lo = _local_slope(3.0, 0.05)

    ok = (
        abs(s_src - ex_src) < 1e-4
        and abs(s_scr - ex_scr) < 1e-4
        and abs(a_hi - 4.0) < 1e-3
        and abs(a_src_lo - 3.0) < 1e-3
        and abs(a_scr_lo - 1.0) < 1e-3
    )
    record(
        "6 partial-resolution local slopes & asymptotes",
        ok,
        f"m=0.78 slopes: src={s_src:.4f} ({ex_src:.4f}), scr={s_scr:.4f} ({ex_scr:.4f}); "
        f"asymptotes ({a_hi:.3f}, {a_src_lo:.3f}, {a_scr_lo:.3f})",
    )


def check_emission_size_and_pdf_curves(
    m, res: dict[str, np.ndarray], summary: dict[str, object]
) -> None:
    """7. Quantitative Fig. 3 / ED Fig. 4 benchmarks, angle-delay check & PDF curve agreement."""
    bmk = summary["benchmarks"]
    err_r11_v1 = abs(float(bmk["r_at_11kpc_v1_km"]) - 29960.45) / 29960.45
    err_r11_j = abs(float(bmk["r_at_11kpc_journal_km"]) - 30439.85) / 30439.85
    err_gbrk = abs(float(bmk["g_break_v1_kpc"]) - 0.79841) / 0.79841

    # Exact R_shock_lo = sqrt(2 c * 2 ms * 1e7 km) = 1.09506e5 km -> 146.952 kpc;
    # rounded guide 1.10e5 km -> 148.28 kpc.
    r1kpc = float(m.emission_size_km(np.array([1.0]), m.B2_V1_KHZ, m.M2_V1)[0])
    err_shock_exact = abs(float(bmk["h_shock_lower_v1_kpc"]) - 146.952) / 146.952
    h_shock_rounded = (1.1e5 / r1kpc) ** 2
    err_shock_round = abs(h_shock_rounded - 148.28) / 148.28

    # R = 1000 km -> h = 12.254 pc check.
    h_1000km_pc = 1000.0 * ((1000.0 / r1kpc) ** 2)
    err_h1000 = abs(h_1000km_pc - 12.254) / 12.254

    # Exact relativistic angle-delay: r_em * [1 - cos(1/Gamma)] / c vs small-angle at Gamma=25.
    gamma_l = 25.0
    r_em_m = 7.505e8
    dt_exact = r_em_m * (1.0 - np.cos(1.0 / gamma_l)) / sc.C_SI
    dt_small = r_em_m / (2.0 * sc.C_SI * gamma_l * gamma_l)
    err_angle = abs(dt_exact / dt_small - 1.0)

    # Compare stored central & +/-3sigma curves against vector-extracted Fig. 3 PDF curves.
    ref = _load_ref_csv(REF_DIR / "fig3_paper_curves.csv")
    pdf_errs = {}
    for cname, arr_key in (
        ("central", "r_v1_central_km"),
        ("lower_bound", "r_v1_lo3_km"),
        ("upper_bound", "r_v1_hi3_km"),
    ):
        hx, ry = ref[cname]
        interp_r = np.exp(np.interp(np.log(hx), np.log(res["h_grid_kpc"]), np.log(res[arr_key])))
        pdf_errs[cname] = float(np.max(np.abs(interp_r / ry - 1.0)))

    ok = (
        err_r11_v1 < 1e-4
        and err_r11_j < 1e-4
        and err_gbrk < 1e-4
        and err_shock_exact < 2e-3
        and err_shock_round < 2e-3
        and err_h1000 < 2e-3
        and err_angle < 2e-3
        and max(pdf_errs.values()) < 5e-3
    )
    record(
        "7 Fig. 3 / ED4 benchmarks & PDF curve match",
        ok,
        f"R(11kpc)={bmk['r_at_11kpc_v1_km']:.1f} km, g_brk={bmk['g_break_v1_kpc']:.4f} kpc, "
        f"h_shock={bmk['h_shock_lower_v1_kpc']:.2f} kpc (1.1e5 guide {h_shock_rounded:.2f}); "
        f"PDF diff cen={pdf_errs['central']:.2e}, lo3={pdf_errs['lower_bound']:.2e}, "
        f"hi3={pdf_errs['upper_bound']:.2e}",
    )


def check_synthetic_estimator_and_ripple_control(m, summary: dict[str, object]) -> None:
    """8. Masked synthetic ensemble recovery (124 kHz, alpha=4) & fixed-period ripple non-drift."""
    ens = summary["synthetic_ensemble"]
    err_b_m = abs(float(ens["median_b600_masked_khz"]) / m.B2_V1_KHZ - 1.0)
    err_b_u = abs(float(ens["median_b600_unmasked_khz"]) / m.B2_V1_KHZ - 1.0)
    err_a_m = abs(float(ens["median_alpha_masked"]) - 4.0)
    err_a_u = abs(float(ens["median_alpha_unmasked"]) - 4.0)
    err_m = abs(float(ens["median_m_masked"]) - m.M2_V1)

    # Fixed-period instrumental scallop (390.625 kHz) must remain frequency-independent.
    f_ch = np.arange(8192, dtype=np.float64) * m.DF_CHIME_HZ
    scallop = 1.0 + 0.3 * np.cos(2.0 * np.pi * f_ch / 390625.0)
    a_sc = sc.masked_spectral_acf(scallop, m.DF_CHIME_HZ, max_lag_bins=600)
    # First positive peak of cosine ACF sits at lag = period = 390.625 kHz.
    i_pk = 250 + int(np.argmax(a_sc["acf"][250:]))
    lag_pk_khz = float(a_sc["lags_hz"][i_pk]) / sc.KHZ_TO_HZ
    ripple_ok = abs(lag_pk_khz - 390.625) < 2.0

    ok = (
        err_b_m < 0.12
        and err_b_u < 0.12
        and err_a_m < 0.35
        and err_a_u < 0.35
        and err_m < 0.08
        and ripple_ok
    )
    record(
        "8 masked estimator recovery & fixed-ripple control",
        ok,
        f"masked B600={ens['median_b600_masked_khz']:.1f} kHz "
        f"(unmasked {ens['median_b600_unmasked_khz']:.1f}), "
        f"alpha={ens['median_alpha_masked']:.2f} (4.0), m={ens['median_m_masked']:.2f} (0.78); "
        f"scallop={lag_pk_khz:.1f} kHz",
    )


def check_positivity_and_scale_convergence(
    m, res: dict[str, np.ndarray], summary: dict[str, object]
) -> None:
    """9. Array finiteness/positivity and scale consistency (test vs default)."""
    all_finite = all(bool(np.all(np.isfinite(arr))) for arr in res.values())
    pos_keys = ["r_v1_central_km", "r_ed4_clipped_km", "b_res_src_khz", "m2_source_model", "att_ch"]
    all_pos = all(float(np.min(res[k])) > 0.0 for k in pos_keys)

    cmp_scale = "default" if summary.get("scale") == "test" else "test"
    with tempfile.TemporaryDirectory() as tmp:
        sub = m.run_reproduction(cmp_scale, Path(tmp), make_plots=False)

    err_ana = abs(
        float(sub["benchmarks"]["r_at_11kpc_v1_km"])
        / float(summary["benchmarks"]["r_at_11kpc_v1_km"])
        - 1.0
    )
    ens_diff_b = abs(
        float(sub["synthetic_ensemble"]["median_b600_masked_khz"])
        / float(summary["synthetic_ensemble"]["median_b600_masked_khz"])
        - 1.0
    )
    ok = all_finite and all_pos and err_ana < 1e-12 and ens_diff_b < 0.15
    record(
        f"9 finiteness & scale convergence ({summary.get('scale')} vs {cmp_scale})",
        ok,
        f"finite={all_finite}, pos={all_pos}, analytic diff={err_ana:.1e}, "
        f"ensemble B600 diff={ens_diff_b:.2%}",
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
    check_fourier_parseval_and_causal_lorentzian()
    check_strong_scintillation_and_cross_term()
    check_finite_source_quadrature_and_mc(res)
    check_geometric_closure(m, summary)
    check_frequency_scaling_and_local_slopes()
    check_emission_size_and_pdf_curves(m, res, summary)
    check_synthetic_estimator_and_ripple_control(m, summary)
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
