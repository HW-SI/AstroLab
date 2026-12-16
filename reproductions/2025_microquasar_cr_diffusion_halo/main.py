"""Cold reproduction of Ohira (2025): VHE gamma-rays from escaping microquasar CRs.

Paper:
    Yutaka Ohira (2025), "Very-high-energy gamma-rays from cosmic rays escaping from
    Galactic black hole binaries", MNRAS 541(3), 2434-2439
    (DOI: 10.1093/mnras/staf1176, arXiv:2410.22976v2).

Inputs / Outputs:
    * Strictly cold executable: reads NO files from `reference/` or external caches.
    * Writes compact numeric arrays to `<out>/results.npz` and summary diagnostics
      to `<out>/summary.json` (default `--scale default` writes to `outputs/`;
      non-default scales are isolated via `astrolab._io`).

Command:
    python reproductions/2025_microquasar_cr_diffusion_halo/main.py --scale default

Physics & Reusable Toolkits:
    * 3D finite-shell continuous cosmic-ray diffusion (`astrolab.cr_diffusion_3d`),
      including the corrected 3D Gaussian Green kernel (fixing Ohira Eq. 2's printed
      extra exponent square), exact Bohm diffusion baseline (`B = 10 uG`, `delta = 1`),
      and three-way verification (`time_u`, `radial`, `analytic`) of `M(t, p)`.
    * Hadronic `pp -> pi0 -> 2 gamma` convolution (`astrolab.hadronic_pp` Pythia 8,
      `astrolab.nuclear_enhancement`, `astrolab.hadronic_radiation`,
      `astrolab.cr_kinematics`) across the unified 5-microquasar model (`R_1 = 30 pc`,
      `R_2 = 60 pc`, `Q_esc(p) ~ p^-2`, `t = 1e5, 1e6, 1e7 yr`, shared cutoff-free
      baseline `T_p,max = 1e9 GeV`).
    * Optically thin 3D-to-2D spherical line-of-sight surface brightness projection
      (`astrolab.spherical_projection`), analytic limb-brightening checks, exact
      2D-to-3D and local-to-regional SED luminosity closure, and LHAASO angular
      containment comparison for MAXI J1820+070 and Cygnus X-1.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import numpy as np

from astrolab._io import DEFAULT_DIRS, add_output_argument, output_directory
from astrolab.cr_diffusion_3d import (
    PC_TO_CM,
    YEAR_TO_S,
    bohm_diffusion_coefficient,
    continuous_shell_density,
    continuous_shell_region_fraction,
    diffusion_break_momentum,
    diffusion_length_cm,
    point_green_density,
    shell_green_density,
    shell_region_fraction,
    uniform_ball_region_fraction,
)
from astrolab.cr_kinematics import (
    C_CGS,
    GEV_TO_ERG,
    M_PROTON_GEV,
    MB_TO_CM2,
    beta_from_momentum,
    momentum_per_nucleon_from_kinetic,
)
from astrolab.hadronic_pp import (
    PP_BREAKPOINTS_GEV,
    pp_gamma_differential_cross_section,
    pp_inelastic_cross_section,
    pp_pion_threshold,
)
from astrolab.hadronic_radiation import (
    gamma_emissivity_from_intensity,
    min_proton_kinetic_energy_for_gamma,
    piecewise_log_quadrature_nodes,
)
from astrolab.nuclear_enhancement import (
    nuclear_enhancement_coefficients,
    nuclear_enhancement_factor,
)
from astrolab.spherical_projection import (
    inverse_r_shell_projection,
    project_spherical_emissivity,
    projected_containment_radius,
    projected_luminosity_quadrature,
    uniform_shell_projection,
)

SCALES: dict[str, dict[str, int]] = {
    "test": {
        "n_cr": 121,
        "n_gamma": 45,
        "n_seg": 32,
        "n_seg_hi": 64,
        "n_b_half": 81,
        "n_z": 32,
        "n_b_quad": 24,
        "n_ball": 48,
    },
    "default": {
        "n_cr": 241,
        "n_gamma": 121,
        "n_seg": 48,
        "n_seg_hi": 96,
        "n_b_half": 121,
        "n_z": 48,
        "n_b_quad": 32,
        "n_ball": 64,
    },
    "paper": {
        "n_cr": 481,
        "n_gamma": 241,
        "n_seg": 64,
        "n_seg_hi": 128,
        "n_b_half": 241,
        "n_z": 64,
        "n_b_quad": 48,
        "n_ball": 96,
    },
}

# Unified model parameters (Ohira 2025, Sec. 2-3)
B_GAUSS = 10.0e-6
R1_PC = 30.0
R2_UNIFIED_PC = 60.0
# Shared cutoff-free upper proton kinetic energy limit for BOTH SED & morphology paths
TP_MAX_BASELINE_GEV = 1.0e9
FIG1_CONFIGS: list[tuple[str, float, float, float]] = [
    ("solid_black", 1.0e5, 30.0, 40.0),
    ("solid_red", 1.0e5, 30.0, 50.0),
    ("solid_blue", 1.0e5, 30.0, 60.0),
    ("dashed_black", 1.0e7, 30.0, 40.0),
    ("dashed_red", 1.0e7, 30.0, 50.0),
    ("dashed_blue", 1.0e7, 30.0, 60.0),
]
UNIFIED_AGES_YR = np.array([1.0e5, 1.0e6, 1.0e7], dtype=np.float64)
# Sensitivity factors corresponding to the paper's rounded gyroradius r_g ~ 0.1 pc at 1 PeV
# (0.1 pc / 0.10810 pc = 0.92506) and rounded D_B(1 PeV) = 3.0e27 (0.90 D_B).
RG_ROUNDED_FACTOR = (0.1 * PC_TO_CM * C_CGS / 3.0) / float(
    bohm_diffusion_coefficient(1.0e6, B_GAUSS, ultrarelativistic=True)
)
D_ROUNDED_FACTOR = 3.0e27 / float(
    bohm_diffusion_coefficient(1.0e6, B_GAUSS, ultrarelativistic=True)
)

# Standard local-ISM composition (Kafexhiu et al. 2014 Sec. IV; H, He, C, O, Fe)
_ISM_A = np.array([1.0, 4.0, 12.0, 16.0, 56.0], dtype=np.float64)
_ISM_Y = np.array([1.0, 0.096, 4.65e-4, 8.3e-4, 1.3e-4], dtype=np.float64)
_ISM_ENH_COEFFS = nuclear_enhancement_coefficients(_ISM_A, _ISM_Y, _ISM_A, _ISM_Y)


def _dsigma_pythia8(tp_gev: np.ndarray, eg_gev: np.ndarray) -> np.ndarray:
    return pp_gamma_differential_cross_section(tp_gev, eg_gev, model="pythia8")


def _ism_enhancement(tp_gev: np.ndarray) -> np.ndarray:
    return nuclear_enhancement_factor(
        tp_gev,
        _ISM_ENH_COEFFS,
        pp_inelastic_cross_section,
        low_energy_policy="clamp",
        min_valid_energy_gev=1.0,
    )


def _compute_regional_sed(
    eg_gev: np.ndarray,
    t_yr: float,
    *,
    r1_pc: float = R1_PC,
    r2_pc: float = R2_UNIFIED_PC,
    d_scale: float = 1.0,
    tp_max_gev: float = TP_MAX_BASELINE_GEV,
    tp_min_gev: float | None = None,
    n_per_segment: int = 48,
    use_nuclear_enhancement: bool = False,
    exact_kinematics: bool = True,
    explicit_beta_ratio: bool = False,
) -> np.ndarray:
    """Return unnormalized `E_gamma^2 dN_gamma / dE_gamma` [erg s^-1, arbitrary scale].

    For `Q_esc(p) ~ p^-2`, the total proton spectrum in `[R_1, R_2]` is
    `F_p(p) = Q_esc(p) * t * M(t, p) ~ p^-2 M(t, p)`.
    In kinetic energy `T_p`, `F_T(T_p) = F_p(p(T_p)) / beta_p`, so the hadronic flux weight
    satisfies `v_p F_T(T_p) = (beta_p c) * (F_p / beta_p) = c F_p(p(T_p))` identically.
    Setting `explicit_beta_ratio=True` evaluates `beta_p * (F_p / beta_p)` explicitly to verify
    exact Jacobian cancellation. Setting `exact_kinematics=False` evaluates the ultra-relativistic
    approximation `p = T_p`, `beta = 1` for direct comparison.
    """
    r1_cm = r1_pc * PC_TO_CM
    r2_cm = r2_pc * PC_TO_CM
    t_s = t_yr * YEAR_TO_S

    def _intensity_fn(tp: np.ndarray) -> np.ndarray:
        if exact_kinematics:
            p = momentum_per_nucleon_from_kinetic(tp, m_n_gev=M_PROTON_GEV)
            d_val = d_scale * bohm_diffusion_coefficient(p, B_GAUSS, ultrarelativistic=False)
            m_val = continuous_shell_region_fraction(
                r1_cm, r2_cm, r1_cm, d_val, t_s, method="analytic"
            )
            f_p = (p**-2.0) * m_val
            if explicit_beta_ratio:
                beta = beta_from_momentum(p, m_n_gev=M_PROTON_GEV)
                return beta * (f_p / beta)
            return f_p
        d_val = d_scale * bohm_diffusion_coefficient(tp, B_GAUSS, ultrarelativistic=True)
        m_val = continuous_shell_region_fraction(r1_cm, r2_cm, r1_cm, d_val, t_s, method="analytic")
        return (tp**-2.0) * m_val

    enh_fn = _ism_enhancement if use_nuclear_enhancement else None
    phi = gamma_emissivity_from_intensity(
        eg_gev,
        _intensity_fn,
        hydrogen_density_cm3=1.0,
        dsigma_fn=_dsigma_pythia8,
        tp_min_gev=tp_min_gev,
        tp_max_gev=tp_max_gev,
        n_per_segment=n_per_segment,
        enhancement_fn=enh_fn,
    )
    return (eg_gev**2) * phi * GEV_TO_ERG


def _compute_local_gamma_emissivity_at_radius(
    eg_gev: float,
    r_cm: np.ndarray,
    t_yr: float,
    *,
    r1_pc: float = R1_PC,
    tp_max_gev: float = TP_MAX_BASELINE_GEV,
    n_per_segment: int = 48,
) -> np.ndarray:
    """Compute local volumetric gamma-ray energy emissivity `E_gamma^2 q_gamma(E_gamma, r)`.

    Normalized identically to `_compute_regional_sed` (divided by `t_s` so that integrating
    `4 pi r^2 q_gamma(E_gamma, r)` over `[R_1, R_2]` equals `_compute_regional_sed(eg_gev, t_yr)`
    to quadrature precision).
    """
    r1_cm = r1_pc * PC_TO_CM
    t_s = t_yr * YEAR_TO_S
    t_th = pp_pion_threshold()
    t_min = max(t_th, float(min_proton_kinetic_energy_for_gamma(eg_gev)))
    tp_nodes, dt_w = piecewise_log_quadrature_nodes(
        t_min, tp_max_gev, breakpoints=PP_BREAKPOINTS_GEV, n_per_segment=n_per_segment
    )
    p_nodes = momentum_per_nucleon_from_kinetic(tp_nodes, m_n_gev=M_PROTON_GEV)
    d_nodes = bohm_diffusion_coefficient(p_nodes, B_GAUSS, ultrarelativistic=False)
    ds_vals = _dsigma_pythia8(tp_nodes, np.full_like(tp_nodes, eg_gev))

    pref = (4.0 * math.pi * MB_TO_CM2) * (eg_gev**2) * GEV_TO_ERG / t_s
    w_p = pref * ds_vals * dt_w * (p_nodes**-2.0)

    r_arr = np.asarray(r_cm, dtype=np.float64)
    f_grid = continuous_shell_density(r_arr[:, None], r1_cm, d_nodes[None, :], t_s)
    return f_grid @ w_p


def _segmented_nodes_weights(
    edges: list[float], n_per_seg: int = 96
) -> tuple[np.ndarray, np.ndarray]:
    gl_x, gl_w = np.polynomial.legendre.leggauss(n_per_seg)
    all_r = []
    all_w = []
    for a0, a1 in zip(edges[:-1], edges[1:]):
        half = 0.5 * (a1 - a0)
        mid = 0.5 * (a1 + a0)
        all_r.append(mid + half * gl_x)
        all_w.append(half * gl_w)
    return np.concatenate(all_r), np.concatenate(all_w)


def run(scale: str = "default", out_dir: pathlib.Path | None = None) -> None:
    if scale not in SCALES:
        raise ValueError(f"Unknown scale {scale!r}; expected one of {sorted(SCALES)}.")
    script_dir = pathlib.Path(__file__).resolve().parent
    protected = (script_dir / "outputs").resolve()
    if out_dir is None:
        out_dir = (script_dir / DEFAULT_DIRS.get(scale, f"{scale}_output")).resolve()
    else:
        out_dir = out_dir.resolve()
    if scale != "default" and (out_dir == protected or protected in out_dir.parents):
        raise ValueError(
            f"Non-default scale {scale!r} must not write inside protected directory "
            f"{str(protected)!r}."
        )
    cfg = SCALES[scale]
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    r1_cm = R1_PC * PC_TO_CM
    r2_cm = R2_UNIFIED_PC * PC_TO_CM

    # ------------------------------------------------------------------
    # 1. Green kernel radial samples for independent conservation checks
    # ------------------------------------------------------------------
    rd_test = 25.0 * PC_TO_CM
    r_green_pt, w_green_pt = _segmented_nodes_weights(
        [0.0, rd_test, 3.0 * rd_test, 6.0 * rd_test, 12.0 * rd_test], n_per_seg=96
    )
    g_pt_vals = point_green_density(r_green_pt, rd_test)

    r_green_sh, w_green_sh = _segmented_nodes_weights(
        [0.0, r1_cm, r1_cm + rd_test, r1_cm + 4.0 * rd_test, r1_cm + 12.0 * rd_test], n_per_seg=96
    )
    k_sh_vals = shell_green_density(r_green_sh, r1_cm, rd_test)

    d_check = float(bohm_diffusion_coefficient(1.0e5, B_GAUSS, ultrarelativistic=False))
    t_check = 1.0e6 * YEAR_TO_S
    rd_check = float(diffusion_length_cm(d_check, t_check))
    r_cont, w_cont = _segmented_nodes_weights(
        [0.0, r1_cm, r1_cm + rd_check, r1_cm + 4.0 * rd_check, r1_cm + 14.0 * rd_check],
        n_per_seg=96,
    )
    f_cont_vals = continuous_shell_density(r_cont, r1_cm, d_check, t_check)
    origin_f0 = float(continuous_shell_density(0.0, r1_cm, d_check, t_check))
    origin_f_tiny = float(continuous_shell_density(1.0e-10 * r1_cm, r1_cm, d_check, t_check))

    # ------------------------------------------------------------------
    # 2. Fig. 1 modification curves M(t, p) & three-way solver cross-check
    # ------------------------------------------------------------------
    e_cr_tev = np.geomspace(1.0, 1.0e4, cfg["n_cr"])
    p_cr_gev = e_cr_tev * 1.0e3
    d_bohm_exact = bohm_diffusion_coefficient(p_cr_gev, B_GAUSS, ultrarelativistic=False)
    d_bohm_rg01 = RG_ROUNDED_FACTOR * d_bohm_exact
    d_bohm_3e27 = D_ROUNDED_FACTOR * d_bohm_exact

    fig1_m_exact = np.empty((len(FIG1_CONFIGS), e_cr_tev.size), dtype=np.float64)
    fig1_m_rg01 = np.empty_like(fig1_m_exact)
    fig1_m_3e27 = np.empty_like(fig1_m_exact)

    for idx, (_name, t_yr, r1_p, r2_p) in enumerate(FIG1_CONFIGS):
        t_s = t_yr * YEAR_TO_S
        fig1_m_exact[idx] = continuous_shell_region_fraction(
            r1_p * PC_TO_CM, r2_p * PC_TO_CM, r1_p * PC_TO_CM, d_bohm_exact, t_s, method="analytic"
        )
        fig1_m_rg01[idx] = continuous_shell_region_fraction(
            r1_p * PC_TO_CM, r2_p * PC_TO_CM, r1_p * PC_TO_CM, d_bohm_rg01, t_s, method="analytic"
        )
        fig1_m_3e27[idx] = continuous_shell_region_fraction(
            r1_p * PC_TO_CM, r2_p * PC_TO_CM, r1_p * PC_TO_CM, d_bohm_3e27, t_s, method="analytic"
        )

    e_xcheck_tev = np.geomspace(1.0, 1.0e4, 25)
    d_xcheck = bohm_diffusion_coefficient(e_xcheck_tev * 1.0e3, B_GAUSS, ultrarelativistic=False)
    m_xcheck_u = continuous_shell_region_fraction(
        r1_cm, r2_cm, r1_cm, d_xcheck, 1.0e6 * YEAR_TO_S, method="time_u", n_quad=128
    )
    m_xcheck_r = continuous_shell_region_fraction(
        r1_cm, r2_cm, r1_cm, d_xcheck, 1.0e6 * YEAR_TO_S, method="radial", n_quad=128
    )
    m_xcheck_a = continuous_shell_region_fraction(
        r1_cm, r2_cm, r1_cm, d_xcheck, 1.0e6 * YEAR_TO_S, method="analytic"
    )

    # ------------------------------------------------------------------
    # 3. Asymptotic regimes, impulsive vs continuous, thin shell vs solid ball
    # ------------------------------------------------------------------
    rd_asymp_ratio = np.geomspace(1.0e-3, 3.0e2, 200)
    t_ref_s = 1.0e5 * YEAR_TO_S
    d_asymp = ((rd_asymp_ratio * r1_cm) ** 2) / (4.0 * t_ref_s)
    m_cont_thin = continuous_shell_region_fraction(
        r1_cm, 1.01 * r1_cm, r1_cm, d_asymp, t_ref_s, method="analytic"
    )
    m_cont_std = continuous_shell_region_fraction(
        r1_cm, r2_cm, r1_cm, d_asymp, t_ref_s, method="analytic"
    )
    m_imp_std = shell_region_fraction(r1_cm, r2_cm, r1_cm, rd_asymp_ratio * r1_cm)

    rd_ball_ratio = np.geomspace(5.0e-3, 1.0e2, 80)
    d_ball = ((rd_ball_ratio * r1_cm) ** 2) / (4.0 * t_ref_s)
    m_ball_std = uniform_ball_region_fraction(
        r1_cm, r2_cm, r1_cm, d_ball, t_ref_s, n_quad=cfg["n_ball"]
    )
    m_shell_on_ball_grid = continuous_shell_region_fraction(
        r1_cm, r2_cm, r1_cm, d_ball, t_ref_s, method="analytic"
    )

    pb_r1_1e5_tev = float(diffusion_break_momentum(r1_cm, 1.0e5 * YEAR_TO_S, B_GAUSS)) / 1.0e3
    pb_r2_ages_tev = np.array(
        [
            float(diffusion_break_momentum(r2_cm, t_y * YEAR_TO_S, B_GAUSS)) / 1.0e3
            for t_y in UNIFIED_AGES_YR
        ],
        dtype=np.float64,
    )

    # ------------------------------------------------------------------
    # 4. Unified 5-microquasar hadronic pp -> gamma SEDs & sensitivities
    # ------------------------------------------------------------------
    e_gamma_tev = np.geomspace(1.0, 1.0e3, cfg["n_gamma"])
    e_gamma_gev = e_gamma_tev * 1.0e3

    sed_unified_exact = np.empty((UNIFIED_AGES_YR.size, e_gamma_tev.size), dtype=np.float64)
    sed_unified_rg01 = np.empty_like(sed_unified_exact)
    sed_unified_3e27 = np.empty_like(sed_unified_exact)
    sed_unified_enh = np.empty_like(sed_unified_exact)
    sed_unified_tp1e7 = np.empty_like(sed_unified_exact)
    sed_unified_tp1e8 = np.empty_like(sed_unified_exact)
    sed_unified_tp1e10 = np.empty_like(sed_unified_exact)
    sed_unified_n96 = np.empty_like(sed_unified_exact)
    sed_unified_ur = np.empty_like(sed_unified_exact)
    sed_unified_beta_explicit = np.empty_like(sed_unified_exact)
    frac_above_1pev = np.empty_like(sed_unified_exact)

    n_seg = cfg["n_seg"]
    n_seg_hi = cfg["n_seg_hi"]
    for i_age, t_yr in enumerate(UNIFIED_AGES_YR):
        sed_base = _compute_regional_sed(
            e_gamma_gev, t_yr, d_scale=1.0, tp_max_gev=TP_MAX_BASELINE_GEV, n_per_segment=n_seg
        )
        sed_unified_exact[i_age] = sed_base
        sed_unified_rg01[i_age] = _compute_regional_sed(
            e_gamma_gev,
            t_yr,
            d_scale=RG_ROUNDED_FACTOR,
            tp_max_gev=TP_MAX_BASELINE_GEV,
            n_per_segment=n_seg,
        )
        sed_unified_3e27[i_age] = _compute_regional_sed(
            e_gamma_gev,
            t_yr,
            d_scale=D_ROUNDED_FACTOR,
            tp_max_gev=TP_MAX_BASELINE_GEV,
            n_per_segment=n_seg,
        )
        sed_unified_enh[i_age] = _compute_regional_sed(
            e_gamma_gev,
            t_yr,
            d_scale=1.0,
            tp_max_gev=TP_MAX_BASELINE_GEV,
            n_per_segment=n_seg,
            use_nuclear_enhancement=True,
        )
        sed_unified_tp1e7[i_age] = _compute_regional_sed(
            e_gamma_gev, t_yr, d_scale=1.0, tp_max_gev=1.0e7, n_per_segment=n_seg
        )
        sed_unified_tp1e8[i_age] = _compute_regional_sed(
            e_gamma_gev, t_yr, d_scale=1.0, tp_max_gev=1.0e8, n_per_segment=n_seg
        )
        sed_unified_tp1e10[i_age] = _compute_regional_sed(
            e_gamma_gev, t_yr, d_scale=1.0, tp_max_gev=1.0e10, n_per_segment=n_seg
        )
        sed_unified_n96[i_age] = _compute_regional_sed(
            e_gamma_gev,
            t_yr,
            d_scale=1.0,
            tp_max_gev=TP_MAX_BASELINE_GEV,
            n_per_segment=n_seg_hi,
        )
        sed_unified_ur[i_age] = _compute_regional_sed(
            e_gamma_gev,
            t_yr,
            d_scale=1.0,
            tp_max_gev=TP_MAX_BASELINE_GEV,
            n_per_segment=n_seg,
            exact_kinematics=False,
        )
        sed_unified_beta_explicit[i_age] = _compute_regional_sed(
            e_gamma_gev,
            t_yr,
            d_scale=1.0,
            tp_max_gev=TP_MAX_BASELINE_GEV,
            n_per_segment=n_seg,
            exact_kinematics=True,
            explicit_beta_ratio=True,
        )
        sed_gt_1pev = _compute_regional_sed(
            e_gamma_gev,
            t_yr,
            d_scale=1.0,
            tp_min_gev=1.0e6,
            tp_max_gev=TP_MAX_BASELINE_GEV,
            n_per_segment=n_seg,
        )
        frac_above_1pev[i_age] = np.clip(sed_gt_1pev / np.maximum(sed_base, 1.0e-300), 0.0, 1.0)

    # ------------------------------------------------------------------
    # 5. L4 Extension: 3D-to-2D Spherical Surface Brightness & Morphology
    # ------------------------------------------------------------------
    n_bh = cfg["n_b_half"]
    b_inner = np.linspace(0.0, R1_PC, n_bh)
    b_outer = np.linspace(R1_PC, R2_UNIFIED_PC, n_bh)[1:]
    b_beyond = np.array([62.0, 65.0, 75.0])
    b_pc = np.concatenate([b_inner, b_outer, b_beyond])
    b_cm = b_pc * PC_TO_CM

    sb_uniform_num = project_spherical_emissivity(
        b_cm,
        lambda r: np.ones_like(r),
        r2_cm,
        r_min_cm=r1_cm,
        n_per_segment=cfg["n_z"],
        per_steradian=True,
    )
    sb_uniform_ana = uniform_shell_projection(
        b_cm, r1_cm, r2_cm, emissivity=1.0, per_steradian=True
    )
    sb_invr_num = project_spherical_emissivity(
        b_cm,
        lambda r: r1_cm / r,
        r2_cm,
        r_min_cm=r1_cm,
        n_per_segment=cfg["n_z"],
        per_steradian=True,
    )
    sb_invr_ana = inverse_r_shell_projection(b_cm, r1_cm, r2_cm, scale_cm=r1_cm, per_steradian=True)

    morph_energies_tev = np.array([1.0, 10.0, 50.0, 100.0, 1000.0], dtype=np.float64)
    sed_at_morph_energies = np.empty(
        (UNIFIED_AGES_YR.size, morph_energies_tev.size), dtype=np.float64
    )
    sb_profiles = np.empty(
        (UNIFIED_AGES_YR.size, morph_energies_tev.size, b_pc.size), dtype=np.float64
    )
    r39_pc = np.empty((UNIFIED_AGES_YR.size, morph_energies_tev.size), dtype=np.float64)
    r68_pc = np.empty((UNIFIED_AGES_YR.size, morph_energies_tev.size), dtype=np.float64)
    r39_pc_coarse = np.empty_like(r39_pc)
    r68_pc_coarse = np.empty_like(r68_pc)
    l3d_morph = np.empty((UNIFIED_AGES_YR.size, morph_energies_tev.size), dtype=np.float64)
    l2d_morph = np.empty((UNIFIED_AGES_YR.size, morph_energies_tev.size), dtype=np.float64)

    r_3d_nodes, w_3d_nodes = _segmented_nodes_weights([r1_cm, r2_cm], n_per_seg=96)
    b_in_mask = b_pc <= R2_UNIFIED_PC
    b_pc_in = b_pc[b_in_mask]
    n_bh_c = max(31, (n_bh + 1) // 2)
    b_pc_coarse = np.concatenate(
        [np.linspace(0.0, R1_PC, n_bh_c), np.linspace(R1_PC, R2_UNIFIED_PC, n_bh_c)[1:]]
    )
    b_cm_coarse = b_pc_coarse * PC_TO_CM

    for i_age, t_yr in enumerate(UNIFIED_AGES_YR):
        sed_at_morph_energies[i_age] = _compute_regional_sed(
            morph_energies_tev * 1.0e3,
            t_yr,
            d_scale=1.0,
            tp_max_gev=TP_MAX_BASELINE_GEV,
            n_per_segment=n_seg,
        )
        for i_e, eg_t in enumerate(morph_energies_tev):
            eg_g = eg_t * 1.0e3

            def _q_local(
                r_arr: np.ndarray, _eg: float = eg_g, _ty: float = float(t_yr)
            ) -> np.ndarray:
                return _compute_local_gamma_emissivity_at_radius(
                    _eg, r_arr, _ty, tp_max_gev=TP_MAX_BASELINE_GEV, n_per_segment=n_seg
                )

            sb = project_spherical_emissivity(
                b_cm, _q_local, r2_cm, r_min_cm=r1_cm, n_per_segment=cfg["n_z"], per_steradian=True
            )
            sb_profiles[i_age, i_e] = sb
            r39_pc[i_age, i_e] = projected_containment_radius(b_pc_in, sb[b_in_mask], fraction=0.39)
            r68_pc[i_age, i_e] = projected_containment_radius(b_pc_in, sb[b_in_mask], fraction=0.68)

            sb_c = project_spherical_emissivity(
                b_cm_coarse,
                _q_local,
                r2_cm,
                r_min_cm=r1_cm,
                n_per_segment=max(16, cfg["n_z"] // 2),
                per_steradian=True,
            )
            r39_pc_coarse[i_age, i_e] = projected_containment_radius(
                b_pc_coarse, sb_c, fraction=0.39
            )
            r68_pc_coarse[i_age, i_e] = projected_containment_radius(
                b_pc_coarse, sb_c, fraction=0.68
            )

            l3d_morph[i_age, i_e] = float(
                np.dot(4.0 * math.pi * (r_3d_nodes**2) * _q_local(r_3d_nodes), w_3d_nodes)
            )
            l2d_morph[i_age, i_e] = projected_luminosity_quadrature(
                _q_local, r2_cm, r_min_cm=r1_cm, n_b=cfg["n_b_quad"], n_z=cfg["n_b_quad"]
            )

    r39_50tev_1e7_pc = float(r39_pc[2, 2])
    theta39_maxij1820_deg = math.degrees(r39_50tev_1e7_pc / 2960.0)
    theta39_cygx1_deg = math.degrees(r39_50tev_1e7_pc / 2200.0)

    flux_closure_rel_err = np.abs(l2d_morph - l3d_morph) / np.maximum(l3d_morph, 1e-300)
    sed_morph_rel_err = np.abs(l3d_morph - sed_at_morph_energies) / np.maximum(
        sed_at_morph_energies, 1e-300
    )

    np.savez_compressed(
        out_dir / "results.npz",
        # Raw Green kernel quadrature samples for independent verification
        rd_test_cm=np.array(rd_test),
        r_shell_test_cm=np.array(r1_cm),
        t_check_s=np.array(t_check),
        r_green_pt=r_green_pt,
        w_green_pt=w_green_pt,
        g_pt_vals=g_pt_vals,
        r_green_sh=r_green_sh,
        w_green_sh=w_green_sh,
        k_sh_vals=k_sh_vals,
        r_cont=r_cont,
        w_cont=w_cont,
        f_cont_vals=f_cont_vals,
        origin_f0=np.array(origin_f0),
        origin_f_tiny=np.array(origin_f_tiny),
        # Fig. 1
        e_cr_tev=e_cr_tev,
        fig1_m_exact=fig1_m_exact,
        fig1_m_rg01=fig1_m_rg01,
        fig1_m_3e27=fig1_m_3e27,
        rg_rounded_factor=np.array(RG_ROUNDED_FACTOR),
        d_rounded_factor=np.array(D_ROUNDED_FACTOR),
        e_xcheck_tev=e_xcheck_tev,
        m_xcheck_u=m_xcheck_u,
        m_xcheck_r=m_xcheck_r,
        m_xcheck_a=m_xcheck_a,
        # Asymptotic & geometry
        rd_asymp_ratio=rd_asymp_ratio,
        m_cont_thin=m_cont_thin,
        m_cont_std=m_cont_std,
        m_imp_std=m_imp_std,
        rd_ball_ratio=rd_ball_ratio,
        m_ball_std=m_ball_std,
        m_shell_on_ball_grid=m_shell_on_ball_grid,
        pb_r1_1e5_tev=np.array(pb_r1_1e5_tev),
        pb_r2_ages_tev=pb_r2_ages_tev,
        # Unified SEDs & sensitivities
        unified_ages_yr=UNIFIED_AGES_YR,
        e_gamma_tev=e_gamma_tev,
        sed_unified_exact=sed_unified_exact,
        sed_unified_rg01=sed_unified_rg01,
        sed_unified_3e27=sed_unified_3e27,
        sed_unified_enh=sed_unified_enh,
        sed_unified_tp1e7=sed_unified_tp1e7,
        sed_unified_tp1e8=sed_unified_tp1e8,
        sed_unified_tp1e10=sed_unified_tp1e10,
        sed_unified_n96=sed_unified_n96,
        sed_unified_ur=sed_unified_ur,
        sed_unified_beta_explicit=sed_unified_beta_explicit,
        frac_above_1pev=frac_above_1pev,
        # Morphology & projection
        b_pc=b_pc,
        sb_uniform_num=sb_uniform_num,
        sb_uniform_ana=sb_uniform_ana,
        sb_invr_num=sb_invr_num,
        sb_invr_ana=sb_invr_ana,
        morph_energies_tev=morph_energies_tev,
        sed_at_morph_energies=sed_at_morph_energies,
        sb_profiles=sb_profiles,
        r39_pc=r39_pc,
        r68_pc=r68_pc,
        r39_pc_coarse=r39_pc_coarse,
        r68_pc_coarse=r68_pc_coarse,
        l3d_morph=l3d_morph,
        l2d_morph=l2d_morph,
        theta39_maxij1820_deg=np.array(theta39_maxij1820_deg),
        theta39_cygx1_deg=np.array(theta39_cygx1_deg),
    )

    elapsed = time.perf_counter() - t0
    summary = {
        "paper": "Ohira (2025), MNRAS 541(3), 2434-2439 (arXiv:2410.22976v2)",
        "scale": scale,
        "elapsed_s": round(elapsed, 3),
        "tp_max_baseline_gev": TP_MAX_BASELINE_GEV,
        "bohm_1pev_10uG_ur_cm2_s": float(
            bohm_diffusion_coefficient(1.0e6, B_GAUSS, ultrarelativistic=True)
        ),
        "rg_rounded_factor": float(RG_ROUNDED_FACTOR),
        "pb_r1_1e5_tev": pb_r1_1e5_tev,
        "pb_r2_ages_tev": pb_r2_ages_tev.tolist(),
        "three_way_max_rel_diff": float(
            max(
                np.max(np.abs(m_xcheck_u - m_xcheck_a) / np.maximum(m_xcheck_a, 1e-30)),
                np.max(np.abs(m_xcheck_r - m_xcheck_a) / np.maximum(m_xcheck_a, 1e-30)),
            )
        ),
        "max_flux_closure_rel_err": float(np.max(flux_closure_rel_err)),
        "max_sed_morph_rel_err": float(np.max(sed_morph_rel_err)),
        "r39_50tev_1e7yr_pc": r39_50tev_1e7_pc,
        "theta39_maxij1820_deg": theta39_maxij1820_deg,
        "theta39_cygx1_deg": theta39_cygx1_deg,
        "frac_gt_1pev_100tev_v4641": float(np.interp(100.0, e_gamma_tev, frac_above_1pev[0])),
        "frac_gt_1pev_500tev_v4641": float(np.interp(500.0, e_gamma_tev, frac_above_1pev[0])),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Cold reproduction of Ohira (2025).")
    parser.add_argument("--scale", choices=sorted(SCALES), default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out, scale=args.scale)
    run(scale=args.scale, out_dir=out_dir)


if __name__ == "__main__":
    main()
