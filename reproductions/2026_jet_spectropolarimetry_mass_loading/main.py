"""Reproduction of Hughes et al. (2026), MNRAS 551, stag1283 (arXiv:2607.05182).

Spectropolarimetric detection of baryonic mass loading in a transient
relativistic jet: application to the black hole X-ray binary Swift J1727.8-1613.

Pipeline stages
---------------
1. Super-Gaussian Faraday-thick profiles, exact 99% containment widths W_{rm,99},
   and Fourier convergence to Gaussian (N=2) and Burn-slab (N->inf) limits.
2. Blind synthetic ST injection-recovery plus isolated pure-T RM-CLEAN scale-
   filtering measurement (zero S-component contamination).
3. Independent RFI flagging, Stokes I power-law fits, lambda_0^2 = 0 RM synthesis,
   two-tier masked 1D RM-CLEAN (with Re(RMSF) restoring beam), and blind multi-start
   disk-bounded Cartesian QU-fitting directly on 6 real MeerKAT L-band spectra,
   with independent model selection across S/T/P families.
4. Conditional-domain Monte Carlo SSA sphere equipartition (100% of retained draws
   satisfy gamma_min <= gamma_char <= gamma_max), ordered-plus-turbulent magnetic
   depolarisation, Faraday-rotating mass M_rot (cube vs. sphere; diameter vs.
   radius), and accretion fraction f_rot under both prose and config prior sets.
5. Jones & O'Dell (1977) relativistic rotativity, electron acceleration efficiency
   epsilon_acc(kappa_M), and approaching-receding beaming ratio R_F Monte Carlo.

Usage
-----
    python reproductions/2026_jet_spectropolarimetry_mass_loading/main.py --scale default
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import beta as beta_dist
from scipy.stats import gaussian_kde

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from astrolab._io import add_output_argument, output_directory  # noqa: E402
from astrolab.faraday_mass_loading import (  # noqa: E402
    K_RM_MG_PC,
    K_RM_RAD_M2_CGS,
    accreted_mass_budget,
    approaching_receding_flux_ratio,
    compact_jet_photosphere_diameter,
    electron_acceleration_efficiency,
    faraday_mass_fraction,
    faraday_rotating_density_and_mass,
    max_subluminal_inclination,
    relativistic_rotativity_ratio,
    ssa_sphere_equipartition,
    ssa_sphere_peak_tau,
    turbulent_depolarization_b_parallel,
)
from astrolab.faraday_spectropolarimetry import (  # noqa: E402
    QUComponent,
    evaluate_qu_model,
    fit_qu_model,
    flag_stokes_rfi_channels,
    frequency_to_lambda_sq,
    ricean_debias_linear_pol,
    rm_clean_1d,
    rm_synthesis,
    super_gaussian_bin_average,
    super_gaussian_characteristic_fn,
    super_gaussian_containment_width,
    super_gaussian_pdf,
    super_gaussian_thick_qu,
    wrap_pol_angle,
)
from astrolab.jet_synchrotron import equipartition_jet_base  # noqa: E402

REF_DIR = Path(__file__).resolve().parent / "reference"

SCALES: dict[str, dict[str, int]] = {
    "test": {"n_mc": 8_000, "n_starts": 6, "n_phi": 401, "max_nfev": 1600, "seed": 202607},
    "default": {"n_mc": 40_000, "n_starts": 12, "n_phi": 801, "max_nfev": 2000, "seed": 202607},
    "paper": {"n_mc": 100_000, "n_starts": 16, "n_phi": 801, "max_nfev": 2400, "seed": 202607},
}

MEERKAT_EPOCHS: tuple[dict[str, object], ...] = (
    {
        "tag": "20230904",
        "date": "2023-09-04",
        "mjd": 60191.664,
        "phase": "Pre-flare",
        "models": ("S", "SS", "P"),
        "paper_preferred_model": "S",
        "phi_bounds": (-150.0, 150.0),
        "s1_phi_bounds": (-8.0, 2.0),
    },
    {
        "tag": "20230923",
        "date": "2023-09-23",
        "mjd": 60210.646,
        "phase": "Early flare",
        "models": ("S", "SS", "SSS", "ST", "PP"),
        "paper_preferred_model": "ST",
        "phi_bounds": (-150.0, 150.0),
        "s1_phi_bounds": (-8.0, 0.0),
    },
    {
        "tag": "20231006",
        "date": "2023-10-06",
        "mjd": 60223.599,
        "phase": "Flare peak I",
        "models": ("S", "SSSSSS", "ST", "STT", "STTT", "PPP"),
        "paper_preferred_model": "STT",
        "phi_bounds": (-150.0, 150.0),
        "s1_phi_bounds": (-9.0, -2.0),
    },
    {
        "tag": "20231014",
        "date": "2023-10-14",
        "mjd": 60231.533,
        "phase": "Brightest peak",
        "models": ("S", "SSSS", "ST", "SSTT", "STTT", "PPPP"),
        "paper_preferred_model": "SSTT",
        "phi_bounds": (-250.0, 250.0),
        "s1_phi_bounds": (-9.0, 0.0),
    },
    {
        "tag": "20231016",
        "date": "2023-10-16",
        "mjd": 60233.665,
        "phase": "Fading flare",
        "models": ("S", "SS", "ST", "PP"),
        "paper_preferred_model": "ST",
        "phi_bounds": (-150.0, 150.0),
        "s1_phi_bounds": (-9.0, 0.0),
    },
    {
        "tag": "20231022",
        "date": "2023-10-22",
        "mjd": 60239.481,
        "phase": "Post-flare",
        "models": ("S", "SS", "P"),
        "paper_preferred_model": "S",
        "phi_bounds": (-150.0, 150.0),
        "s1_phi_bounds": (-8.0, 0.0),
    },
)

# Bounded Beta approximation to Burridge et al. (2025) distance posterior (Hughes+2026 Fig. 11)
BURRIDGE_BETA_A = 4.71696
BURRIDGE_BETA_B = 30.00000
BURRIDGE_BETA_LOC = 2.41143
BURRIDGE_BETA_SCALE = 23.79047


def summarize_posterior(samples: np.ndarray, *, log_kde: bool = False) -> dict[str, float]:
    """Return mode, 68.3% HDI, median, 16/84% quantiles, and 1%/99% bounds.

    Raises ``ValueError`` if any sample is non-finite (no silent dropping).
    """
    arr = np.asarray(samples, dtype=float)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Posterior sample array must be non-empty and strictly finite.")
    xs = np.sort(arr)
    n = xs.size
    k = max(1, int(np.floor(0.6827 * n)))
    widths = xs[k:] - xs[: n - k]
    idx = int(np.argmin(widths))
    hdi_lo = float(xs[idx])
    hdi_hi = float(xs[idx + k])

    if log_kde and np.all(xs > 0.0):
        lx = np.log10(xs)
        q01, q99 = float(np.percentile(lx, 1.0)), float(np.percentile(lx, 99.0))
        core = lx[(lx >= q01) & (lx <= q99)]
        grid = np.linspace(q01, q99, 600)
        mode = float(10.0 ** grid[int(np.argmax(gaussian_kde(core)(grid)))])
    else:
        q01, q98 = float(np.percentile(xs, 0.5)), float(np.percentile(xs, 98.5))
        core = xs[(xs >= q01) & (xs <= q98)]
        grid = np.linspace(q01, q98, 600)
        mode = float(grid[int(np.argmax(gaussian_kde(core)(grid)))])

    q01_v, q16_v, q50_v, q84_v, q99_v = [
        float(v) for v in np.percentile(xs, [1.0, 16.0, 50.0, 84.0, 99.0])
    ]
    return {
        "mode": mode,
        "mode_space": "log10" if log_kde else "linear",
        "hdi68_lo": hdi_lo,
        "hdi68_hi": hdi_hi,
        "median": q50_v,
        "q16": q16_v,
        "q84": q84_v,
        "q01": q01_v,
        "q99": q99_v,
    }


def fit_stokes_i_power_law(
    freq_hz: np.ndarray,
    stokes_i_jy: np.ndarray,
    sigma_i_jy: np.ndarray,
) -> tuple[float, float, float, float, np.ndarray]:
    """Fit ``I(nu) = I_0 (nu / 1.28 GHz)^alpha`` with chi2_red == 1 rescaled errors."""
    nu_rel = freq_hz / 1.28e9
    i_mjy = stokes_i_jy * 1.0e3
    di_mjy = sigma_i_jy * 1.0e3
    popt, pcov = curve_fit(
        lambda x, i0, alpha: i0 * (x**alpha),
        nu_rel,
        i_mjy,
        p0=[float(np.median(i_mjy)), -0.3],
        sigma=di_mjy,
        absolute_sigma=False,
    )
    perr = np.sqrt(np.diag(pcov))
    model_jy = (float(popt[0]) * (nu_rel ** float(popt[1]))) * 1.0e-3
    return float(popt[0]), float(perr[0]), float(popt[1]), float(perr[1]), model_jy


def serialize_components(comps: tuple[QUComponent, ...]) -> list[dict[str, float | str | None]]:
    out: list[dict[str, float | str | None]] = []
    for c in comps:
        w99 = (
            float(super_gaussian_containment_width(c.sigma_phi_rad_m2, c.shape_n, quantile=0.99))
            if c.kind == "T" and c.sigma_phi_rad_m2 is not None and c.shape_n is not None
            else None
        )
        out.append(
            {
                "kind": c.kind,
                "p0_pct": float(100.0 * c.p0),
                "psi0_deg": float(np.rad2deg(wrap_pol_angle(c.psi0_rad))),
                "phi_rad_m2": float(c.phi_rm_rad_m2),
                "sigma_phi_rad_m2": (
                    float(c.sigma_phi_rad_m2) if c.sigma_phi_rad_m2 is not None else None
                ),
                "shape_n": float(c.shape_n) if c.shape_n is not None else None,
                "w99_rad_m2": w99,
                "beta": float(c.beta) if c.beta is not None else None,
            }
        )
    return out


def select_best_model(
    models_out: dict[str, dict[str, object]],
    *,
    delta_lnz_threshold: float = 10.0,
    exclude_p_family: bool = True,
) -> str:
    """Independently select the preferred converged model via Occam-penalised Laplace ln Z.

    Follows Hughes et al. (2026) Section 2.3.1: requires ``success == True``,
    favours simpler models (fewer parameters, then fewer thick ``T`` components)
    unless a more complex model improves ``laplace_log_evidence`` by more than
    ``delta_lnz_threshold`` (10).
    """
    candidates = [
        (spec, md)
        for spec, md in models_out.items()
        if bool(md["success"]) and (not exclude_p_family or not spec.startswith("P"))
    ]
    if not candidates:
        raise RuntimeError("No converged candidate QU models available for selection.")

    # Sort by complexity: (n_params, n_thick_components, spec)
    candidates.sort(key=lambda item: (int(item[1]["n_params"]), item[0].count("T"), item[0]))
    best_spec, best_md = candidates[0]
    best_lnz = float(best_md["laplace_log_evidence"])  # type: ignore[arg-type]
    for spec, md in candidates[1:]:
        lnz = float(md["laplace_log_evidence"])  # type: ignore[arg-type]
        if int(md["n_params"]) == int(best_md["n_params"]):
            if lnz > best_lnz + delta_lnz_threshold:
                best_spec, best_md, best_lnz = spec, md, lnz
        elif lnz > best_lnz + delta_lnz_threshold:
            best_spec, best_md, best_lnz = spec, md, lnz
    return best_spec


def run_supergaussian_and_synthetic_stage(
    n_phi: int,
    n_starts: int,
    max_nfev: int,
    seed: int,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """Stage 1 & 2: Super-Gaussian profiles, W_{rm,99}, and blind synthetic ST & pure-T tests."""
    n_values_finite = np.array([2.0, 4.0, 8.0, 15.0, 50.0])
    n_values_all = list(n_values_finite) + [float("inf")]
    phi_demo = np.linspace(-80.0, 80.0, 641)
    sigma_demo = 25.0
    pdfs = np.vstack([super_gaussian_pdf(phi_demo, 0.0, sigma_demo, nv) for nv in n_values_all])
    w99_demo = np.array(
        [
            float(super_gaussian_containment_width(sigma_demo, nv, quantile=0.99))
            for nv in n_values_all
        ]
    )

    # Exact Fourier convergence checks
    k_grid = np.linspace(0.0, 20.0, 401)
    f_n2_err = float(
        np.max(np.abs(super_gaussian_characteristic_fn(k_grid, 2.0) - np.exp(-0.25 * k_grid**2)))
    )
    f_ninf_err = float(
        np.max(np.abs(super_gaussian_characteristic_fn(k_grid, np.inf) - np.sinc(k_grid / np.pi)))
    )
    f_n50_burn_diff = float(
        np.max(np.abs(super_gaussian_characteristic_fn(k_grid, 50.0) - np.sinc(k_grid / np.pi)))
    )

    # Table 1 parameter-to-W_{rm,99} analytical conversion benchmarks (Section 3.2.1)
    table1_thick = [
        ("2023-09-23_T1", 21.3, 4.0, (40.0, 80.0)),
        ("2023-10-06_T1", 20.8, 8.0, (40.0, 70.0)),
        ("2023-10-06_T2", 33.8, 4.6, (90.0, 130.0)),
        ("2023-10-14_T1", 48.6, 10.0, (100.0, 130.0)),
        ("2023-10-14_T2", 17.6, 2.3, (60.0, 120.0)),
        ("2023-10-16_T1", 13.4, 5.0, (25.0, 50.0)),
    ]
    w99_table1: dict[str, dict[str, float]] = {}
    for label, sig_v, n_v, (lo_p, hi_p) in table1_thick:
        w_val = float(super_gaussian_containment_width(sig_v, n_v, quantile=0.99))
        w99_table1[label] = {
            "sigma_phi": sig_v,
            "shape_n": n_v,
            "w99_from_table_params": w_val,
            "paper_range_lo": lo_p,
            "paper_range_hi": hi_p,
        }

    # Synthetic ST injection-recovery (blind multi-start, no truth seed!)
    rng = np.random.default_rng(seed)
    syn_freqs = np.linspace(0.89e9, 1.67e9, 250)
    syn_lam2 = frequency_to_lambda_sq(syn_freqs)
    truth = (
        QUComponent(kind="S", p0=0.012, psi0_rad=np.deg2rad(-10.0), phi_rm_rad_m2=-5.0),
        QUComponent(
            kind="T",
            p0=0.036,
            psi0_rad=np.deg2rad(35.0),
            phi_rm_rad_m2=55.0,
            sigma_phi_rad_m2=32.0,
            shape_n=5.0,
        ),
    )
    p_true = evaluate_qu_model(syn_lam2, truth)
    syn_sig = np.full_like(syn_lam2, 5.0e-4)
    syn_q = p_true.real + rng.normal(0.0, syn_sig)
    syn_u = p_true.imag + rng.normal(0.0, syn_sig)

    syn_phi = np.linspace(-200.0, 200.0, n_phi)
    syn_rm = rm_synthesis(syn_lam2, syn_q, syn_u, syn_sig, syn_sig, syn_phi, lambda_sq_0_m2=0.0)
    syn_clean = rm_clean_1d(
        syn_rm.phi_grid_rad_m2,
        syn_rm.fdf_dirty,
        syn_rm.phi_rmsf_rad_m2,
        syn_rm.rmsf,
        cutoff=3.0 * syn_rm.sigma_fdf,
        cutoff_blind=7.0 * syn_rm.sigma_fdf,
        gain=0.1,
        max_iter=2000,
    )

    # Isolated pure-T injection (same noise) to measure thick-component RM-CLEAN suppression
    # with ZERO S-component sidelobe/beam contamination!
    p_pure_t = evaluate_qu_model(syn_lam2, (truth[1],))
    syn_t_rm = rm_synthesis(
        syn_lam2, p_pure_t.real, p_pure_t.imag, syn_sig, syn_sig, syn_phi, lambda_sq_0_m2=0.0
    )
    syn_t_clean = rm_clean_1d(
        syn_t_rm.phi_grid_rad_m2,
        syn_t_rm.fdf_dirty,
        syn_t_rm.phi_rmsf_rad_m2,
        syn_t_rm.rmsf,
        cutoff=3.0 * syn_t_rm.sigma_fdf,
        cutoff_blind=7.0 * syn_t_rm.sigma_fdf,
        gain=0.1,
        max_iter=2000,
    )
    rm_clean_pure_t_peak_pct = float(100.0 * np.max(np.abs(syn_t_clean.fdf_clean)))

    syn_fit_s = fit_qu_model(
        syn_lam2,
        syn_q,
        syn_u,
        syn_sig,
        syn_sig,
        "S",
        n_random_starts=n_starts,
        seed=seed + 1,
        max_nfev=max_nfev,
    )
    # Blind multi-start ST recovery (NO truth seed!)
    syn_fit_st = fit_qu_model(
        syn_lam2,
        syn_q,
        syn_u,
        syn_sig,
        syn_sig,
        "ST",
        first_s_phi_bounds_rad_m2=(-15.0, 5.0),
        n_random_starts=max(n_starts, 12),
        seed=seed + 2,
        max_nfev=max_nfev,
    )
    if not syn_fit_st.success:
        raise RuntimeError("Synthetic blind ST fit failed to converge.")

    t_comp = truth[1]
    assert t_comp.sigma_phi_rad_m2 is not None and t_comp.shape_n is not None
    syn_true_fdf_t = t_comp.p0 * super_gaussian_pdf(
        syn_phi, t_comp.phi_rm_rad_m2, t_comp.sigma_phi_rad_m2, t_comp.shape_n
    )
    rec_t = syn_fit_st.components[1]
    assert rec_t.sigma_phi_rad_m2 is not None and rec_t.shape_n is not None
    syn_rec_fdf_t = rec_t.p0 * super_gaussian_pdf(
        syn_phi, rec_t.phi_rm_rad_m2, rec_t.sigma_phi_rad_m2, rec_t.shape_n
    )

    # MeerKAT L-band thick-component response vs W_{rm,99}: BOTH center |F(0)|/p_0 AND
    # full-spectrum peak max_phi |F(phi)|/p_0 (distinguishing central cancellation from edges)
    sigma_scan = np.linspace(1.0, 60.0, 100)
    w99_scan = super_gaussian_containment_width(sigma_scan, 5.0, quantile=0.99)
    center_recovery = np.empty_like(sigma_scan)
    full_peak_recovery = np.empty_like(sigma_scan)
    phi_scan = np.linspace(-150.0, 150.0, 301)
    phase_scan = np.exp(-2j * np.outer(phi_scan, syn_lam2)) / syn_lam2.size
    for i, sig_v in enumerate(sigma_scan):
        p_t = super_gaussian_thick_qu(syn_lam2, 1.0, 0.0, 0.0, float(sig_v), 5.0)
        center_recovery[i] = float(np.abs(np.mean(p_t)))
        full_peak_recovery[i] = float(np.max(np.abs(phase_scan @ p_t)))

    summary = {
        "fourier_n2_max_abs_err": f_n2_err,
        "fourier_ninf_max_abs_err": f_ninf_err,
        "fourier_n50_vs_burn_max_diff": f_n50_burn_diff,
        "demo_w99_sigma25": {
            "N2": float(w99_demo[0]),
            "N4": float(w99_demo[1]),
            "N8": float(w99_demo[2]),
            "N15": float(w99_demo[3]),
            "N50": float(w99_demo[4]),
            "Ninf": float(w99_demo[5]),
        },
        "table1_param_w99": w99_table1,
        "synthetic_st": {
            "fwhm_rmsf_rc23_rad_m2": syn_rm.metrics.fwhm_rmsf_rc23_rad_m2,
            "fwhm_restoring_clean_rad_m2": syn_clean.fwhm_restoring_rad_m2,
            "max_scale_rc23_rad_m2": syn_rm.metrics.max_scale_rc23_rad_m2,
            "truth": serialize_components(truth),
            "fit_s_chi2": syn_fit_s.chi2,
            "fit_s_success": syn_fit_s.success,
            "fit_st_chi2": syn_fit_st.chi2,
            "fit_st_reduced_chi2": syn_fit_st.reduced_chi2,
            "fit_st_success": syn_fit_st.success,
            "delta_ln_z_st_vs_s": syn_fit_st.laplace_log_evidence - syn_fit_s.laplace_log_evidence,
            "recovered_st": serialize_components(syn_fit_st.components),
            "rm_clean_pure_t_peak_pct": rm_clean_pure_t_peak_pct,
            "rm_clean_pure_t_ratio": rm_clean_pure_t_peak_pct / 3.6,
            "rm_clean_second_moment": (
                float(syn_clean.second_moment_rad2_m4)
                if np.isfinite(syn_clean.second_moment_rad2_m4)
                else None
            ),
        },
    }
    arrays = {
        "sg_phi_demo": phi_demo,
        "sg_n_values_finite": n_values_finite,
        "sg_pdfs_demo": pdfs,
        "sg_w99_demo": w99_demo,
        "syn_lam2": syn_lam2,
        "syn_q": syn_q,
        "syn_u": syn_u,
        "syn_sig": syn_sig,
        "syn_true_q": p_true.real,
        "syn_true_u": p_true.imag,
        "syn_fit_st_q": syn_fit_st.model_q,
        "syn_fit_st_u": syn_fit_st.model_u,
        "syn_phi": syn_phi,
        "syn_fdf_dirty_abs": np.abs(syn_rm.fdf_dirty),
        "syn_fdf_clean_abs": np.abs(syn_clean.fdf_clean),
        "syn_pure_t_clean_abs": np.abs(syn_t_clean.fdf_clean),
        "syn_rmsf_phi": syn_rm.phi_rmsf_rad_m2,
        "syn_rmsf_abs": np.abs(syn_rm.rmsf),
        "syn_true_fdf_t": syn_true_fdf_t,
        "syn_rec_fdf_t": syn_rec_fdf_t,
        "scale_w99_scan": w99_scan,
        "scale_center_recovery": center_recovery,
        "scale_full_peak_recovery": full_peak_recovery,
    }
    return summary, arrays


def run_meerkat_six_epochs(
    n_phi: int,
    n_starts: int,
    max_nfev: int,
    seed: int,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """Stage 3: Independent RM synthesis, two-tier RM-CLEAN, and blind QU-fitting on 6 epochs."""
    epochs_summary: dict[str, dict[str, object]] = {}
    arrays: dict[str, np.ndarray] = {}
    phi_grid = np.linspace(-250.0, 250.0, n_phi)
    arrays["meerkat_phi_grid"] = phi_grid

    for idx_ep, cfg in enumerate(MEERKAT_EPOCHS):
        tag = str(cfg["tag"])
        path = REF_DIR / f"meerkat_{tag}.txt"
        raw = np.loadtxt(path, comments="#")
        freq, si, sq, su, sv, di, dq, du, dv = raw.T

        keep, flag_stats = flag_stokes_rfi_channels(freq, si, sq, su, di, dq, du)
        f_k, i_k, q_k, u_k, v_k = freq[keep], si[keep], sq[keep], su[keep], sv[keep]
        di_k, dq_k, du_k, dv_k = di[keep], dq[keep], du[keep], dv[keep]

        i0_mjy, di0_mjy, alpha_nu, dalpha_nu, i_mod_jy = fit_stokes_i_power_law(f_k, i_k, di_k)
        q_frac = q_k / i_mod_jy
        u_frac = u_k / i_mod_jy
        sq_frac = dq_k / i_mod_jy
        su_frac = du_k / i_mod_jy
        lam2 = frequency_to_lambda_sq(f_k)
        p_deb, psi_obs, sig_qu = ricean_debias_linear_pol(q_frac, u_frac, sq_frac, su_frac)

        v_frac_rms = float(np.sqrt(np.mean((v_k / i_mod_jy) ** 2)))
        v_frac_3sig = float(3.0 * np.median(dv_k / i_mod_jy))
        low_snr_frac = float(np.mean(np.hypot(q_frac, u_frac) / sig_qu < 3.0))

        # Two-tier masked RM-CLEAN (Hughes et al. 2026 Section 2.2: 7-sigma blind -> 3-sigma masked
        # with empirical 1.5x thermal noise excess and Re(RMSF) restoring beam)
        rm_res = rm_synthesis(lam2, q_frac, u_frac, sq_frac, su_frac, phi_grid, lambda_sq_0_m2=0.0)
        emp_sigma = 1.5 * rm_res.sigma_fdf
        clean_res = rm_clean_1d(
            rm_res.phi_grid_rad_m2,
            rm_res.fdf_dirty,
            rm_res.phi_rmsf_rad_m2,
            rm_res.rmsf,
            cutoff=3.0 * emp_sigma,
            cutoff_blind=7.0 * emp_sigma,
            gain=0.1,
            max_iter=2000,
        )
        peak_i = int(np.argmax(np.abs(clean_res.fdf_clean)))
        peak_phi = float(phi_grid[peak_i])
        peak_amp = float(np.abs(clean_res.fdf_clean[peak_i]))

        # Fit all competing QU models blindly across two independent random-start
        # batches so global optimization convergence is audited across seeds.
        models_out: dict[str, dict[str, object]] = {}
        fits_by_spec = {}
        for m_i, m_spec in enumerate(cfg["models"]):  # type: ignore[arg-type]
            spec_str = str(m_spec)
            n_batch = max(n_starts // 2 + (3 if len(spec_str) >= 3 else 0), 4)
            batch_fits = []
            for b_idx in range(2):
                b_fit = fit_qu_model(
                    lam2,
                    q_frac,
                    u_frac,
                    sq_frac,
                    su_frac,
                    spec_str,
                    phi_bounds_rad_m2=cfg["phi_bounds"],  # type: ignore[arg-type]
                    first_s_phi_bounds_rad_m2=(
                        cfg["s1_phi_bounds"] if spec_str[0] != "P" else None  # type: ignore[arg-type]
                    ),
                    sigma_phi_bounds_rad_m2=(0.1, 50.0),
                    n_random_starts=n_batch,
                    seed=seed + 100 * idx_ep + 17 * m_i + 5003 * b_idx,
                    max_nfev=max_nfev,
                )
                batch_fits.append(b_fit)
            conv_batches = [bf for bf in batch_fits if bf.success]
            fit = min(conv_batches if conv_batches else batch_fits, key=lambda bf: bf.chi2)
            fits_by_spec[spec_str] = fit
            models_out[spec_str] = {
                "chi2": fit.chi2,
                "best_chi2_batch1": batch_fits[0].chi2,
                "best_chi2_batch2": batch_fits[1].chi2,
                "chi2_batch_spread": float(abs(batch_fits[0].chi2 - batch_fits[1].chi2)),
                "dof": fit.dof,
                "reduced_chi2": fit.reduced_chi2,
                "log_likelihood": fit.log_likelihood,
                "aic": fit.aic,
                "bic": fit.bic,
                "laplace_log_evidence": fit.laplace_log_evidence,
                "n_params": fit.n_params,
                "n_active_bounds": fit.n_active_bounds,
                "n_regularized_eigs": fit.n_regularized_eigs,
                "success": fit.success,
                "max_p0_pct": float(100.0 * max(c.p0 for c in fit.components)),
                "components": serialize_components(fit.components),
            }

        # Independent model selection (no hardcoding to paper_preferred_model!)
        selected_spec = select_best_model(
            models_out, delta_lnz_threshold=10.0, exclude_p_family=True
        )
        selected_all_spec = select_best_model(
            models_out, delta_lnz_threshold=10.0, exclude_p_family=False
        )
        sel_fit = fits_by_spec[selected_spec]
        if not sel_fit.success:
            raise RuntimeError(f"Selected model {selected_spec} on {tag} did not converge.")

        has_clean_comps = bool(np.isfinite(clean_res.second_moment_rad2_m4))
        epochs_summary[tag] = {
            "date": str(cfg["date"]),
            "mjd": float(cfg["mjd"]),
            "phase": str(cfg["phase"]),
            "paper_preferred_model": str(cfg["paper_preferred_model"]),
            "selected_model": selected_spec,
            "selected_model_including_p": selected_all_spec,
            "flag_stats": flag_stats,
            "low_snr_channel_fraction": low_snr_frac,
            "I0_mJy": i0_mjy,
            "dI0_mJy": di0_mjy,
            "alpha_nu": alpha_nu,
            "dalpha_nu": dalpha_nu,
            "v_frac_rms_pct": 100.0 * v_frac_rms,
            "v_frac_3sig_pct": 100.0 * v_frac_3sig,
            "rm_synthesis": {
                "fwhm_rmsf_rc23_rad_m2": rm_res.metrics.fwhm_rmsf_rc23_rad_m2,
                "fwhm_restoring_clean_rad_m2": clean_res.fwhm_restoring_rad_m2,
                "max_scale_rc23_rad_m2": rm_res.metrics.max_scale_rc23_rad_m2,
                "sigma_fdf_thermal": rm_res.sigma_fdf,
                "sigma_fdf_empirical": emp_sigma,
                "peak_phi_rad_m2": peak_phi,
                "peak_p_pct": 100.0 * peak_amp,
                "peak_snr": peak_amp / max(emp_sigma, 1e-12),
                "clean_n_iter": clean_res.n_iter,
                "clean_has_components": has_clean_comps,
                "clean_mean_phi_rad_m2": (
                    float(clean_res.mean_phi_rad_m2) if has_clean_comps else None
                ),
                "clean_second_moment_rad2_m4": (
                    float(clean_res.second_moment_rad2_m4) if has_clean_comps else None
                ),
            },
            "models": models_out,
        }

        arrays[f"ep_{tag}_lam2"] = lam2
        arrays[f"ep_{tag}_p_obs"] = p_deb
        arrays[f"ep_{tag}_psi_obs"] = psi_obs
        arrays[f"ep_{tag}_sig_qu"] = sig_qu
        arrays[f"ep_{tag}_q_obs"] = q_frac
        arrays[f"ep_{tag}_u_obs"] = u_frac
        arrays[f"ep_{tag}_sq_obs"] = sq_frac
        arrays[f"ep_{tag}_su_obs"] = su_frac
        arrays[f"ep_{tag}_mod_q"] = sel_fit.model_q
        arrays[f"ep_{tag}_mod_u"] = sel_fit.model_u
        arrays[f"ep_{tag}_fdf_dirty_abs"] = np.abs(rm_res.fdf_dirty)
        arrays[f"ep_{tag}_fdf_clean_abs"] = np.abs(clean_res.fdf_clean)
        arrays[f"ep_{tag}_keep_mask"] = keep.astype(np.int64)

        # Coherent complex thick Faraday spectrum |sum_k p_{0,k} g_bar_k(phi) e^{2 i psi_{0,k}}|
        # evaluated via exact analytical super-Gaussian CDF differences so narrow sub-pixel
        # components (sigma_phi << dphi, arbitrary N >= 1) strictly conserve flux on the grid.
        dphi_bin = float(phi_grid[1] - phi_grid[0])
        thick_complex = np.zeros(phi_grid.shape, dtype=np.complex128)
        for comp in sel_fit.components:
            if comp.kind == "T" and comp.sigma_phi_rad_m2 is not None and comp.shape_n is not None:
                pdf_bin_avg = super_gaussian_bin_average(
                    phi_grid,
                    comp.phi_rm_rad_m2,
                    comp.sigma_phi_rad_m2,
                    comp.shape_n,
                    dphi_rad_m2=dphi_bin,
                )
                thick_complex += comp.p0 * pdf_bin_avg * np.exp(2.0j * comp.psi0_rad)
        arrays[f"ep_{tag}_model_thick_fdf"] = np.abs(thick_complex)

    return epochs_summary, arrays


def _run_ssa_mc_prior_set(
    rng: np.random.Generator,
    n_mc: int,
    w_rm99_rad_m2: float,
    flux_peak_mjy: float,
    *,
    prior_mode: str,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """Run conditional-domain SSA + Faraday mass-loading MC (100% valid asymptotic domain).

    Uses rejection sampling on the exact synchrotron asymptotic validity domain
    ``gamma_min <= gamma_char <= gamma_max`` so every retained draw strictly
    obeys the underlying Rybicki & Lightman infinite-power-law assumption.
    """
    collected: dict[str, list[np.ndarray]] = {
        k: []
        for k in (
            "d_kpc",
            "p_idx",
            "f_mjy",
            "gmin",
            "gmax",
            "ratio_eb",
            "b_perp_g",
            "radius_cm",
            "diameter_cm",
            "n_e_rel_cm3",
            "gamma_char",
        )
    }
    n_have = 0
    n_proposed = 0
    n_total_valid = 0

    while n_have < n_mc:
        remaining = n_mc - n_have
        batch_size = max(n_mc, 2_000) if n_proposed == 0 else max(int(1.6 * remaining), 512)
        d_b = beta_dist.rvs(
            BURRIDGE_BETA_A,
            BURRIDGE_BETA_B,
            loc=BURRIDGE_BETA_LOC,
            scale=BURRIDGE_BETA_SCALE,
            size=batch_size,
            random_state=rng,
        )
        p_b = rng.uniform(2.0, 3.0, size=batch_size)
        f_b = np.maximum(rng.normal(flux_peak_mjy, 0.03 * flux_peak_mjy, size=batch_size), 10.0)
        if prior_mode == "prose":
            gmin_b = 10.0 ** rng.uniform(np.log10(3.0), np.log10(30.0), size=batch_size)
            gmax_b = 10.0 ** rng.uniform(3.0, 5.0, size=batch_size)
            eb_b = 10.0 ** rng.normal(0.0, np.log10(50.0) / 3.0, size=batch_size)
        elif prior_mode == "config":
            gmin_b = 10.0 ** rng.uniform(np.log10(3.0), np.log10(100.0), size=batch_size)
            gmax_b = 10.0 ** rng.uniform(3.0, 10.0, size=batch_size)
            eb_b = 10.0 ** rng.normal(0.0, 0.5, size=batch_size)
        else:
            raise ValueError(f"Unknown prior_mode {prior_mode!r}")

        ssa = ssa_sphere_equipartition(
            flux_mjy=f_b,
            nu_peak_hz=1.28e9,
            distance_kpc=d_b,
            p=p_b,
            gamma_min=gmin_b,
            gamma_max=gmax_b,
            equipartition_ratio=eb_b,
            tau_mode="uniform_slab",
            pitch_angle_averaged=False,
            kinetic_energy=False,
        )
        valid = ssa.asymptotic_domain_valid
        n_proposed += batch_size
        n_val_b = int(np.sum(valid))
        n_total_valid += n_val_b
        if n_val_b > 0:
            collected["d_kpc"].append(d_b[valid])
            collected["p_idx"].append(p_b[valid])
            collected["f_mjy"].append(f_b[valid])
            collected["gmin"].append(gmin_b[valid])
            collected["gmax"].append(gmax_b[valid])
            collected["ratio_eb"].append(eb_b[valid])
            collected["b_perp_g"].append(ssa.b_perp_g[valid])
            collected["radius_cm"].append(ssa.radius_cm[valid])
            collected["diameter_cm"].append(ssa.diameter_cm[valid])
            collected["n_e_rel_cm3"].append(ssa.n_e_rel_cm3[valid])
            collected["gamma_char"].append(ssa.gamma_char[valid])
            n_have += int(np.sum(valid))

    cat = {k: np.concatenate(v)[:n_mc] for k, v in collected.items()}
    d_kpc = cat["d_kpc"]
    p_idx = cat["p_idx"]
    gmin = cat["gmin"]
    gmax = cat["gmax"]
    b_perp_g = cat["b_perp_g"]
    radius_cm = cat["radius_cm"]
    diameter_cm = cat["diameter_cm"]
    n_e_rel = cat["n_e_rel_cm3"]
    gamma_char = cat["gamma_char"]

    if not bool(np.all((gmin <= gamma_char) & (gamma_char <= gmax))):
        raise RuntimeError("Conditional SSA rejection sampling violated asymptotic domain.")

    depol = rng.uniform(0.01, 0.10, size=n_mc)
    cos_th = rng.uniform(np.cos(np.deg2rad(80.0)), np.cos(np.deg2rad(10.0)), size=n_mc)
    theta_b = np.arccos(cos_th)
    _, b_par_g = turbulent_depolarization_b_parallel(b_perp_g, depol, theta_b)

    mass_diam_cube = faraday_rotating_density_and_mass(
        w_rm99_rad_m2, b_par_g, diameter_cm, geometry="cube"
    )
    mass_diam_sph = faraday_rotating_density_and_mass(
        w_rm99_rad_m2, b_par_g, diameter_cm, geometry="sphere"
    )
    mass_rad_cube = faraday_rotating_density_and_mass(
        w_rm99_rad_m2, b_par_g, radius_cm, geometry="cube"
    )

    m_acc = accreted_mass_budget(d_kpc, eta_rad=0.05, t_flare_s=12.0 * 3600.0)
    f_rot_cube = faraday_mass_fraction(mass_diam_cube.mass_g, m_acc)
    f_rot_sph = faraday_mass_fraction(mass_diam_sph.mass_g, m_acc)
    f_rot_rad_cube = faraday_mass_fraction(mass_rad_cube.mass_g, m_acc)

    z_ref_83 = rng.uniform(0.9e14, 1.8e14, size=n_mc)
    phi_j = np.deg2rad(rng.uniform(1.0, 10.0, size=n_mc))
    l_cj = compact_jet_photosphere_diameter(
        1.28e9, d_kpc, phi_j, z_ref_cm=z_ref_83, nu_ref_hz=8.3e9, d_ref_kpc=4.0
    )

    eps_k1 = electron_acceleration_efficiency(n_e_rel, mass_diam_cube.n_e_rot_cm3, kappa_m=1.0)
    eps_k03 = electron_acceleration_efficiency(n_e_rel, mass_diam_cube.n_e_rot_cm3, kappa_m=0.3)
    eps_k01 = electron_acceleration_efficiency(n_e_rel, mass_diam_cube.n_e_rot_cm3, kappa_m=0.1)

    # Per-sample relativistic rotativity feasibility check: fraction of valid draws where
    # n_{e,rel} >= (n_{e,rel}/n_{e,cold})_JO77 * n_{e,rot}
    alpha_thin = 0.5 * (1.0 - p_idx)
    jo77_ratio = relativistic_rotativity_ratio(gmin, alpha_thin)
    rel_alone_feasible = float(np.mean(n_e_rel >= jo77_ratio * mass_diam_cube.n_e_rot_cm3))

    summary = {
        "n_proposed": int(n_proposed),
        "n_valid": int(n_total_valid),
        "n_retained": int(n_mc),
        "n_unused_valid": int(n_total_valid - n_mc),
        "n_rejected": int(n_proposed - n_total_valid),
        "acceptance_fraction": float(n_total_valid / n_proposed),
        "asymptotic_domain_valid_fraction": 1.0,
        "rel_alone_feasible_fraction": rel_alone_feasible,
        "distance_kpc": summarize_posterior(d_kpc),
        "b_perp_mG": summarize_posterior(b_perp_g * 1.0e3),
        "radius_cm": summarize_posterior(radius_cm),
        "diameter_cm": summarize_posterior(diameter_cm),
        "l_cj_cm": summarize_posterior(l_cj),
        "b_parallel_mG": summarize_posterior(b_par_g * 1.0e3, log_kde=True),
        "n_e_rel_cm3": summarize_posterior(n_e_rel, log_kde=True),
        "n_e_rot_diam_cm3": summarize_posterior(mass_diam_cube.n_e_rot_cm3, log_kde=True),
        "m_rot_diam_cube_g": summarize_posterior(mass_diam_cube.mass_g, log_kde=True),
        "m_rot_diam_sphere_g": summarize_posterior(mass_diam_sph.mass_g, log_kde=True),
        "m_rot_rad_cube_g": summarize_posterior(mass_rad_cube.mass_g, log_kde=True),
        "m_acc_g": summarize_posterior(m_acc),
        "f_rot_diam_cube": summarize_posterior(f_rot_cube, log_kde=True),
        "f_rot_diam_sphere": summarize_posterior(f_rot_sph, log_kde=True),
        "f_rot_rad_cube": summarize_posterior(f_rot_rad_cube, log_kde=True),
        "eps_acc_k1": summarize_posterior(eps_k1),
        "eps_acc_k03": summarize_posterior(eps_k03),
        "eps_acc_k01": summarize_posterior(eps_k01),
    }
    samples = {
        "d_kpc": d_kpc,
        "p_idx": p_idx,
        "f_mjy": cat["f_mjy"],
        "gmin": gmin,
        "gmax": gmax,
        "ratio_eb": cat["ratio_eb"],
        "gamma_char": gamma_char,
        "b_perp_mG": b_perp_g * 1.0e3,
        "radius_cm": radius_cm,
        "diameter_cm": diameter_cm,
        "l_cj_cm": l_cj,
        "b_parallel_mG": b_par_g * 1.0e3,
        "n_e_rel_cm3": n_e_rel,
        "n_e_rot_cm3": mass_diam_cube.n_e_rot_cm3,
        "m_rot_cube_g": mass_diam_cube.mass_g,
        "m_rot_sph_g": mass_diam_sph.mass_g,
        "f_rot_cube": f_rot_cube,
        "f_rot_sph": f_rot_sph,
        "eps_k1": eps_k1,
        "eps_k03": eps_k03,
        "eps_k01": eps_k01,
    }
    return summary, samples


def run_beaming_and_rotativity(
    n_mc: int,
    seed: int,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """Stage 5: Approaching-receding beaming feasibility MC and Jones & O'Dell rotativity."""
    rng = np.random.default_rng(seed)
    d_kpc = beta_dist.rvs(
        BURRIDGE_BETA_A,
        BURRIDGE_BETA_B,
        loc=BURRIDGE_BETA_LOC,
        scale=BURRIDGE_BETA_SCALE,
        size=n_mc,
        random_state=rng,
    )
    mu_max = np.maximum(rng.normal(3.18, 0.10, size=n_mc), 0.5)
    i_max_rad = max_subluminal_inclination(mu_max, d_kpc)
    i_upper = np.minimum(np.deg2rad(74.0), i_max_rad)
    i_lower = np.deg2rad(20.0)
    valid = i_upper > i_lower
    cos_i = rng.uniform(np.cos(i_upper[valid]), np.cos(i_lower))
    inc_rad = np.arccos(cos_i)
    beta_jet = rng.uniform(0.10, 0.99, size=inc_rad.size)
    kappa = 10.0 ** rng.uniform(np.log10(0.10), np.log10(1.00), size=inc_rad.size)
    rf = approaching_receding_flux_ratio(beta_jet, inc_rad, kappa)

    # Precompute exact full-MC CCDF P(R_F >= x) on log-spaced grid including exact nodes 2.0 and 6.0
    rf_grid = np.unique(np.concatenate([np.geomspace(1.0, 22.0, 248), np.array([2.0, 6.0])]))
    rf_sorted = np.sort(rf)
    idx_ge = np.searchsorted(rf_sorted, rf_grid, side="left")
    ccdf_ge = (rf_sorted.size - idx_ge) / float(rf_sorted.size)

    gmin_grid = np.geomspace(1.5, 30.0, 200)
    alpha_curves = np.array([-0.35, -0.50, -0.60])
    rot_curves = np.vstack(
        [relativistic_rotativity_ratio(gmin_grid, float(a)) for a in alpha_curves]
    )

    summary = {
        "beaming": {
            "n_draws": int(rf.size),
            "valid_fraction": float(np.mean(valid)),
            "i_max_median_deg": float(np.rad2deg(np.median(i_max_rad))),
            "rf_median": float(np.median(rf)),
            "prob_rf_ge_2": float(np.mean(rf >= 2.0)),
            "prob_rf_ge_6": float(np.mean(rf >= 6.0)),
        },
        "rotativity_benchmarks": {
            "gmin3_a035": float(relativistic_rotativity_ratio(3.0, -0.35)),
            "gmin3_a060": float(relativistic_rotativity_ratio(3.0, -0.60)),
            "gmin10_a035": float(relativistic_rotativity_ratio(10.0, -0.35)),
            "gmin10_a060": float(relativistic_rotativity_ratio(10.0, -0.60)),
        },
    }
    arrays = {
        "beaming_rf_samples": rf[: min(rf.size, 2_500)],
        "beaming_imax_deg": np.rad2deg(i_max_rad[: min(i_max_rad.size, 2_500)]),
        "beaming_ccdf_x": rf_grid,
        "beaming_ccdf_ge": ccdf_ge,
        "rot_gmin_grid": gmin_grid,
        "rot_alphas": alpha_curves,
        "rot_ratios": rot_curves,
    }
    return summary, arrays


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce Hughes et al. (2026) spectropolarimetry."
    )
    parser.add_argument(
        "--scale",
        choices=tuple(SCALES.keys()),
        default="default",
        help="Sampling resolution scale ('test', 'default', or 'paper').",
    )
    add_output_argument(parser)
    args = parser.parse_args()

    out_dir = output_directory(parser, __file__, args.out, scale=args.scale)
    cfg = SCALES[args.scale]
    n_mc = cfg["n_mc"]
    n_starts = cfg["n_starts"]
    n_phi = cfg["n_phi"]
    max_nfev = cfg["max_nfev"]
    seed = cfg["seed"]

    sg_summary, sg_arrays = run_supergaussian_and_synthetic_stage(n_phi, n_starts, max_nfev, seed)
    mk_summary, mk_arrays = run_meerkat_six_epochs(n_phi, n_starts, max_nfev, seed + 1000)

    # Extract broadest thick W_{rm,99} strictly from the independently selected 2023-10-06 fit
    ep1006 = mk_summary["20231006"]
    sel_1006 = str(ep1006["selected_model"])
    sel_1006_mod = ep1006["models"][sel_1006]  # type: ignore[index]
    if not bool(sel_1006_mod["success"]):
        raise RuntimeError(f"2023-10-06 selected model {sel_1006} did not converge.")
    thick_w99s = [
        float(c["w99_rad_m2"])
        for c in sel_1006_mod["components"]
        if c["kind"] == "T" and c["w99_rad_m2"] is not None
    ]
    if not thick_w99s:
        raise RuntimeError(
            f"2023-10-06 selected model {sel_1006} has no thick component for mass inversion."
        )
    w99_1006_broadest = max(thick_w99s)
    i0_1006 = float(ep1006["I0_mJy"])  # type: ignore[arg-type]

    # Exact analytical benchmarks and astrolab.jet_synchrotron cross-check
    bm_cube = faraday_rotating_density_and_mass(100.0, 1.0e-3, 1.0e14, geometry="cube")
    bm_sph = faraday_rotating_density_and_mass(100.0, 1.0e-3, 1.0e14, geometry="sphere")
    ssa_asym = ssa_sphere_equipartition(
        200.0,
        1.28e9,
        5.5,
        2.5,
        10.0,
        1.0e4,
        tau_mode="asymptotic",
        pitch_angle_averaged=True,
    )
    jet_eq = equipartition_jet_base(
        200.0, 5.5, p=2.5, nu_break_hz=1.28e9, gamma_min=10.0, gamma_max=1.0e4, kinetic_energy=False
    )
    ssa_slab_fid = ssa_sphere_equipartition(
        i0_1006, 1.28e9, 5.5, 2.5, 10.0, 1.0e4, tau_mode="uniform_slab"
    )
    ssa_exact_fid = ssa_sphere_equipartition(
        i0_1006, 1.28e9, 5.5, 2.5, 10.0, 1.0e4, tau_mode="sphere_exact"
    )

    rng_prose = np.random.default_rng(seed + 2000)
    mc_prose_sum, mc_prose_arr = _run_ssa_mc_prior_set(
        rng_prose, n_mc, w99_1006_broadest, i0_1006, prior_mode="prose"
    )
    rng_cfg = np.random.default_rng(seed + 3000)
    mc_cfg_sum, mc_cfg_arr = _run_ssa_mc_prior_set(
        rng_cfg, n_mc, w99_1006_broadest, i0_1006, prior_mode="config"
    )

    beam_sum, beam_arr = run_beaming_and_rotativity(n_mc, seed + 4000)

    summary = {
        "scale": args.scale,
        "config": cfg,
        "analytical_benchmarks": {
            "k_rm_rad_m2_cgs": K_RM_RAD_M2_CGS,
            "k_rm_mg_pc": K_RM_MG_PC,
            "n_e_rot_ref_cm3": float(bm_cube.n_e_rot_cm3),
            "m_rot_cube_ref_g": float(bm_cube.mass_g),
            "m_rot_sphere_ref_g": float(bm_sph.mass_g),
            "sphere_to_cube_ratio": float(bm_sph.mass_g / bm_cube.mass_g),
            "tau_peak_p2": float(ssa_sphere_peak_tau(2.0, tau_mode="uniform_slab")),
            "tau_peak_p25": float(ssa_sphere_peak_tau(2.5, tau_mode="uniform_slab")),
            "tau_peak_p3": float(ssa_sphere_peak_tau(3.0, tau_mode="uniform_slab")),
            "jet_synchrotron_b_rel_diff": float(
                abs(float(ssa_asym.b_perp_g) - float(jet_eq.b_eq_g)) / float(jet_eq.b_eq_g)
            ),
            "jet_synchrotron_r_rel_diff": float(
                abs(float(ssa_asym.radius_cm) - float(jet_eq.r_transverse_cm))
                / float(jet_eq.r_transverse_cm)
            ),
            "fiducial_slab_b_mG": float(ssa_slab_fid.b_perp_g * 1.0e3),
            "fiducial_slab_r_cm": float(ssa_slab_fid.radius_cm),
            "fiducial_exact_sphere_b_mG": float(ssa_exact_fid.b_perp_g * 1.0e3),
            "fiducial_exact_sphere_r_cm": float(ssa_exact_fid.radius_cm),
            "selected_1006_model": sel_1006,
            "w99_used_for_mc_rad_m2": w99_1006_broadest,
            "i0_used_for_mc_mJy": i0_1006,
        },
        "supergaussian": sg_summary,
        "meerkat_epochs": mk_summary,
        "ssa_mc_prose": mc_prose_sum,
        "ssa_mc_config": mc_cfg_sum,
        **beam_sum,
    }

    # Save 2,500 paired MC draws per prior set (so results.npz stays ~1.1 MiB < 2 MiB
    # while enabling full per-sample verification in verify.py) plus exact full-MC histograms
    n_save = min(n_mc, 2_500)
    npz_payload: dict[str, np.ndarray] = {}
    npz_payload.update(sg_arrays)
    npz_payload.update(mk_arrays)
    for k, v in mc_prose_arr.items():
        npz_payload[f"mc_prose_{k}"] = np.asarray(v[:n_save], dtype=float)
    for k, v in mc_cfg_arr.items():
        npz_payload[f"mc_cfg_{k}"] = np.asarray(v[:n_save], dtype=float)
    npz_payload.update(beam_arr)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(out_dir / "results.npz", **npz_payload)

    print(f"[Hughes+2026] Completed scale={args.scale} -> {out_dir}")
    print(
        f"  2023-10-06 selected={sel_1006}, I0={i0_1006:.2f} mJy, "
        f"W_rm99={w99_1006_broadest:.1f} rad m^-2"
    )
    print(
        f"  Prose valid MC ({mc_prose_sum['acceptance_fraction']*100:.2f}% acc): "
        f"B_perp med={mc_prose_sum['b_perp_mG']['median']:.1f} mG, "
        f"M_rot(cube,2R) med={mc_prose_sum['m_rot_diam_cube_g']['median']/1e21:.2f}e21 g, "
        f"f_rot med={mc_prose_sum['f_rot_diam_cube']['median']:.2e}"
    )
    print(
        f"  Config valid MC ({mc_cfg_sum['acceptance_fraction']*100:.2f}% acc): "
        f"n_e_rel med={mc_cfg_sum['n_e_rel_cm3']['median']:.1f} cm^-3, "
        f"eps_acc(1) med={mc_cfg_sum['eps_acc_k1']['median']*100:.1f}%"
    )


if __name__ == "__main__":
    main()
