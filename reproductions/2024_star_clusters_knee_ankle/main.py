"""Reproduce Bhadra et al. (2024), arXiv:2312.06992: star-cluster cosmic rays at Earth.

Computes the OB-association surface density (Fig. 2 bottom), the propagated eight-species
star-cluster spectrum E^3 I(E) at Earth (Fig. 3) with the exact azimuthally averaged Hankel
kernel J0(kr)J0(kr'), and three diagnostics: the UV divergence of the printed Eq. (4) kernel
J0[k(r - r')], a Galactic SNR (Thoudam et al. 2016 reconstruction) + cluster synthesis with
<ln A>(E), and the species-weighting sensitivity (Mode B number weighting vs Mode A energy
weighting).  E is the kinetic energy per nucleus and I = v N_E / (4 pi).

Run:  ./.conda/bin/python reproductions/2024_star_clusters_knee_ankle/main.py [--scale test]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
from scipy.integrate import quad

from astrolab import cr_kinematics as ck
from astrolab._io import add_output_argument, output_directory
from astrolab.cr_composition import combine_all_particle_spectrum, mean_log_mass
from astrolab.cr_transport import axisymmetric_source_transform, solve_thin_disk_density

SCALES = {
    "test": {"n_r": 256, "n_k": 256, "n_p": 256, "k_max": 24.0, "n_e": 240},
    "default": {"n_r": 2048, "n_k": 1024, "n_p": 768, "k_max": 48.0, "n_e": 480},
    "paper": {"n_r": 4096, "n_k": 2048, "n_p": 1536, "k_max": 96.0, "n_e": 480},
}

# Galaxy, source census and transport (Bhadra et al. 2024, Sects. 3.1-3.5).
R_OBS_KPC = 8.5
R_PEAK_KPC = 0.55 * R_OBS_KPC
WIDTH_KPC = 3.0
SIGMA0_KPC2 = 14.0
R_DISK_KPC = 20.0
H_KPC = 5.0
D0_CGS, RHO0_GV, DELTA = 9.0e28, 3.0, 0.33
COLUMN_CM2 = 1.1 * 7.24e20  # H column density plus 10% for helium
S_REACC = 4.5
ZETA_KPC_PER_MYR = 1.02 * (4.0 * np.pi / 3.0) * 0.1**3 * 25.0  # eta * V(100 pc) * nu_SN
ZETA_CGS = ZETA_KPC_PER_MYR * ck.KPC_TO_CM / ck.SECONDS_PER_MYR
P0 = float(ck.momentum_per_nucleon_from_kinetic(0.1))  # 100 MeV/nucleon truncation
P_TOP = 1.0e12  # GeV/c per nucleon; covers E = 3e11 GeV for every species
E_RANGE = (1.0, 3.0e11)  # kinetic energy per nucleus [GeV]

# Star-cluster injection (Eq. 7, Eq. 17, Table 1).
F_CR = 0.05
L_W_QUOTED = 4.5e37  # erg/s, quoted <L_w>; the exact moment is reported separately
L_W_RANGE = (1.0e37, 1.0e39)
P_MAX_CLUSTER = 5.0e7
NAMES = ("Proton", "Helium", "Carbon", "Oxygen", "Neon", "Magnesium", "Silicon", "Iron")
MASS = np.array([1.0, 4.0, 12.0, 16.0, 20.0, 24.0, 28.0, 56.0])
CHARGE = np.array([1.0, 2.0, 6.0, 8.0, 10.0, 12.0, 14.0, 26.0])
Q_CLUSTER = np.array([2.25, 2.23, 2.20, 2.24, 2.24, 2.28, 2.24, 2.24])
F_WIND = np.array([0.86, 0.13, 3.32e-3, 8.51e-4, 8.83e-5, 3.62e-5, 3.42e-5, 3.72e-5])

# Ordinary SNR component reconstructed from Thoudam et al. (2016), Table 1.
P_MAX_SNR = 2.5e6
Q_SNR = np.array([2.24, 2.21, 2.21, 2.25, 2.25, 2.29, 2.25, 2.25])
EPS_SNR_ERG = 1e49 * np.array([6.95, 0.79, 0.0242, 0.0252, 0.00378, 0.00517, 0.00501, 0.00495])
NU_SN_PER_MYR_KPC2 = 25.0


def cluster_surface_density(r_kpc: np.ndarray) -> np.ndarray:
    """Eq. (2): OB-association surface density nu(r) [kpc^-2]."""
    return SIGMA0_KPC2 * np.exp(-(((np.asarray(r_kpc) - R_PEAK_KPC) / WIDTH_KPC) ** 2))


def inelastic_cross_section_mb(p: np.ndarray, mass: float) -> np.ndarray:
    """sigma(p) [mb]: Kelner+2006 Eq. 79 (p); Letaw+1983 with 0.8 He factor (A > 1)."""
    if mass == 1.0:
        e_p = np.sqrt(p**2 + ck.M_PROTON_GEV**2)
        ell = np.log(e_p / 1.0e3)
        threshold = np.where(e_p > 1.22, 1.0 - (1.22 / e_p) ** 4, 0.0) ** 2
        return (34.3 + 1.88 * ell + 0.25 * ell**2) * threshold
    e_mev = 1.0e3 * ck.kinetic_energy_per_nucleon(p)
    high = 45.0 * mass**0.7 * (1.0 + 0.016 * np.sin(5.3 - 2.63 * np.log(mass)))
    if mass == 4.0:
        high *= 0.8  # standard Letaw et al. (1983) / Thoudam & Hoerandel (2013) He correction
    return high * (1.0 - 0.62 * np.exp(-e_mev / 200.0) * np.sin(10.9 * e_mev**-0.28))


def transport_coefficients(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """D = D0 beta (rho/rho0)^delta [cm^2/s] and n v sigma [cm/s] per species, shape (8, N_p)."""
    beta = ck.beta_from_momentum(p)
    rho = MASS[:, None] * p / CHARGE[:, None]
    diffusion = D0_CGS * beta * (rho / RHO0_GV) ** DELTA
    sigma_mb = np.stack([inelastic_cross_section_mb(p, a) for a in MASS])
    return diffusion, COLUMN_CM2 * beta * ck.C_CGS * sigma_mb * ck.MB_TO_CM2


def injection_shapes(p: np.ndarray, index: np.ndarray, p_max: float) -> np.ndarray:
    """Unit-normalization Eq. (7) shapes (A p)^-q exp[-A p / (Z p_max)], shape (8, N_p)."""
    return np.stack(
        [ck.rigidity_cutoff_power_law(p, a, z, q, p_max) for a, z, q in zip(MASS, CHARGE, index)]
    )


def _log_quad(func, p_cut: float) -> float:
    """int_{P0}^{inf} func(p) dp evaluated in ln p (upper limit at 700 cutoff e-folds)."""
    lo, hi = np.log(P0), np.log(700.0 * p_cut)
    value, _ = quad(
        lambda x: func(np.exp(x)) * np.exp(x),
        lo,
        hi,
        points=[np.log(p_cut)],
        limit=400,
        epsabs=0.0,
        epsrel=1e-10,
    )
    return value


def injection_integrals(index: np.ndarray, p_max: float) -> tuple[np.ndarray, np.ndarray]:
    """Number and kinetic-energy [GeV] integrals above P0 of each unit-normalization shape."""
    number, energy = np.empty(MASS.size), np.empty(MASS.size)
    for i, (a, z, q) in enumerate(zip(MASS, CHARGE, index)):
        p_cut = z * p_max / a

        def shape(p, a=a, z=z, q=q):
            return float(ck.rigidity_cutoff_power_law(p, a, z, q, p_max))

        number[i] = _log_quad(shape, p_cut)
        energy[i] = _log_quad(lambda p: a * ck.kinetic_energy_per_nucleon(p) * shape(p), p_cut)
    return number, energy


def cluster_normalizations(number: np.ndarray, energy: np.ndarray) -> tuple[np.ndarray, ...]:
    """Q0 per cluster [s^-1 (GeV/c)^(q-1)] for Mode B, Mode A, and mass-to-number (f_i/A_i).

    Mode B (phenomenological baseline): int Q_i dp ~ f_i and sum_i int A_i T_n Q_i dp = f <L_w>.
    Mode A (energy-fraction diagnostic): int A_i T_n Q_i dp = f_i f <L_w> (sums to 0.9944 f <L_w>).
    Mode M (mass-to-number diagnostic): int Q_i dp ~ f_i / A_i, normalized to full f <L_w>.
    """
    budget_gev_s = F_CR * L_W_QUOTED / ck.GEV_TO_ERG
    mode_b = F_WIND / number * budget_gev_s / np.sum(F_WIND * energy / number)
    mode_a = F_WIND * budget_gev_s / energy
    n_weight = F_WIND / MASS
    mode_m = n_weight / number * budget_gev_s / np.sum(n_weight * energy / number)
    return mode_b, mode_a, mode_m


def make_grids(cfg: dict) -> tuple[np.ndarray, ...]:
    """Radial [kpc], low-k clustered wavenumber [kpc^-1], momentum [GeV/c] and energy [GeV]."""
    r = np.linspace(0.0, R_DISK_KPC, cfg["n_r"])
    k = cfg["k_max"] * np.linspace(0.0, 1.0, cfg["n_k"] + 1) ** 2
    p = np.geomspace(P0, P_TOP, cfg["n_p"])
    e = np.geomspace(*E_RANGE, cfg["n_e"])
    return r, k, p, e


def propagate(r, nu, k, p, q_p, coeffs, kernel: str = "azimuthal_average") -> np.ndarray:
    """Midplane density at Earth N_i(p) [cm^-3 (GeV/c)^-1] for stacked species sources."""
    diffusion, loss = coeffs
    return solve_thin_disk_density(
        r, nu, k, R_OBS_KPC, p, q_p, diffusion, H_KPC, loss, ZETA_CGS, S_REACC, kernel=kernel
    )


def intensity_at_earth(p, density, e_grid) -> tuple[np.ndarray, np.ndarray]:
    """I_i(E) = v N_E / (4 pi) [cm^-2 s^-1 sr^-1 GeV^-1] at kinetic energy per nucleus E."""
    v_cgs = ck.beta_from_momentum(p) * ck.C_CGS
    tables = []
    for a, n_p in zip(MASS, density):
        n_e = ck.convert_density_dp_to_de(n_p, p, a)
        tables.append((a * ck.kinetic_energy_per_nucleon(p), v_cgs * n_e / (4.0 * np.pi)))
    return combine_all_particle_spectrum(e_grid, tables)


def cluster_spectrum(cfg: dict) -> dict[str, np.ndarray]:
    """Mode-B star-cluster spectra at Earth on the common energy grid (shared with verify.py)."""
    r, k, p, e = make_grids(cfg)
    coeffs = transport_coefficients(p)
    number, energy = injection_integrals(Q_CLUSTER, P_MAX_CLUSTER)
    q0_b, q0_a, q0_m = cluster_normalizations(number, energy)
    q_p = q0_b[:, None] * injection_shapes(p, Q_CLUSTER, P_MAX_CLUSTER)
    density = propagate(r, cluster_surface_density(r), k, p, q_p, coeffs)
    per_species, total = intensity_at_earth(p, density, e)
    return {
        "p": p,
        "e": e,
        "density": density,
        "species": per_species,
        "total": total,
        "q0_b": q0_b,
        "q0_a": q0_a,
        "q0_m": q0_m,
        "energy_integral_gev": energy,
        "coeffs": coeffs,
        "q_p": q_p,
    }


def snr_spectrum(cfg: dict, p: np.ndarray, e: np.ndarray, coeffs) -> np.ndarray:
    """Thoudam et al. (2016)-style uniform-disk SNR spectra at Earth, shape (8, N_E)."""
    r, k, _, _ = make_grids(cfg)
    _, energy = injection_integrals(Q_SNR, P_MAX_SNR)
    q0_per_sn = EPS_SNR_ERG / ck.GEV_TO_ERG / energy
    q_p = (q0_per_sn / ck.SECONDS_PER_MYR)[:, None] * injection_shapes(p, Q_SNR, P_MAX_SNR)
    density = propagate(r, np.full_like(r, NU_SN_PER_MYR_KPC2), k, p, q_p, coeffs)
    return intensity_at_earth(p, density, e)[0]


def kernel_diagnostics(cfg: dict, model: dict) -> dict[str, np.ndarray]:
    """k S(k) for both kernels and the printed-kernel proton density versus k_max."""
    r_fine = np.linspace(0.0, R_DISK_KPC, 16001)  # node at r_obs, resolves k <= 256 kpc^-1
    nu_fine = cluster_surface_density(r_fine)
    k_line = np.geomspace(0.1, 256.0, 160)
    ks_printed = k_line * axisymmetric_source_transform(
        r_fine, nu_fine, k_line, R_OBS_KPC, "printed_difference"
    )
    ks_exact = k_line * axisymmetric_source_transform(r_fine, nu_fine, k_line, R_OBS_KPC)

    p = model["p"]
    proton_coeffs = tuple(c[:1] for c in model["coeffs"])
    r_dense = np.linspace(0.0, R_DISK_KPC, 8 * cfg["n_r"] + 1)
    nu_dense = cluster_surface_density(r_dense)
    dk = cfg["k_max"] / cfg["n_k"]
    k_max_list = cfg["k_max"] * np.array([0.25, 0.5, 1.0, 2.0])
    ratio = np.empty(k_max_list.size)
    log_p_ref = np.log(1.0e7)  # GeV/c per nucleon (proton E ~ 1e7 GeV)
    exact_ref = np.exp(np.interp(log_p_ref, np.log(p), np.log(model["density"][0])))
    for i, k_max in enumerate(k_max_list):
        k = np.linspace(0.0, k_max, int(round(k_max / dk)) + 1)
        n_printed = propagate(
            r_dense, nu_dense, k, p, model["q_p"][:1], proton_coeffs, "printed_difference"
        )[0]
        ratio[i] = np.exp(np.interp(log_p_ref, np.log(p), np.log(n_printed))) / exact_ref
    return {
        "kernel_k": k_line,
        "kernel_ks_printed": ks_printed,
        "kernel_ks_exact": ks_exact,
        "printed_k_max": k_max_list,
        "printed_to_exact_proton_1e7": ratio,
    }


def _at(e: np.ndarray, y: np.ndarray, energy: float) -> float:
    """Log-log interpolation of a positive curve at one energy."""
    pos = y > 0.0
    return float(np.exp(np.interp(np.log(energy), np.log(e[pos]), np.log(y[pos]))))


def run(cfg: dict) -> tuple[dict[str, np.ndarray], dict]:
    """Full pipeline: cluster (Mode B and A), SNR synthesis, kernel diagnostics, summary."""
    model = cluster_spectrum(cfg)
    p, e, per_b = model["p"], model["e"], model["species"]
    per_a = per_b * (model["q0_a"] / model["q0_b"])[:, None]  # transport is linear in Q
    per_m = per_b * (model["q0_m"] / model["q0_b"])[:, None]
    per_snr = snr_spectrum(cfg, p, e, model["coeffs"])
    diag = kernel_diagnostics(cfg, model)
    r_profile = np.linspace(0.0, 15.0, 601)

    e3 = e**3
    total_b = model["total"]
    results = {
        "r_profile_kpc": r_profile,
        "nu_over_sigma0": cluster_surface_density(r_profile) / SIGMA0_KPC2,
        "energy_gev": e,
        "p_grid_gev_c": p,
        "mass_number": MASS,
        "charge": CHARGE,
        "q0_mode_b": model["q0_b"],
        "q0_mode_a": model["q0_a"],
        "q0_mode_m": model["q0_m"],
        "cluster_e3i": e3 * per_b,
        "cluster_total_e3i": e3 * total_b,
        "cluster_mode_a_e3i": e3 * per_a,
        "cluster_mode_m_e3i": e3 * per_m,
        "snr_e3i": e3 * per_snr,
        "ln_a_cluster": mean_log_mass(per_b, MASS),
        "ln_a_cluster_mode_a": mean_log_mass(per_a, MASS),
        "ln_a_cluster_mode_m": mean_log_mass(per_m, MASS),
        "ln_a_galactic": mean_log_mass(per_b + per_snr, MASS),
        **diag,
    }

    def ratio_to_p(i: int, per: np.ndarray) -> float:
        return _at(e, per[i], 1.0e4) / _at(e, per[0], 1.0e4)

    window = (e >= 1.0e4) & (e <= 1.0e5)
    i_peak = int(np.argmax(total_b * e3))
    r_census = np.linspace(0.0, R_DISK_KPC, 20001)
    census = 2 * np.pi * r_census * cluster_surface_density(r_census)
    ref_energies = (1.0e7, 5.0e7, 1.0e8, 1.0e9, 2.0e9)
    budget_gev_s = F_CR * L_W_QUOTED / ck.GEV_TO_ERG
    q0_p_all = budget_gev_s / model["energy_integral_gev"][0]
    p_upper_50pev = _at(e, e3 * per_b[0] * (q0_p_all / model["q0_b"][0]), 5.0e7)
    summary = {
        "f_cr": F_CR,
        "l_w_quoted_erg_s": L_W_QUOTED,
        "l_w_exact_moment_erg_s": ck.power_law_mean(*L_W_RANGE, 2.0),
        "p0_gev_c": P0,
        "zeta_cgs": ZETA_CGS,
        "column_cm2": COLUMN_CM2,
        "cluster_count": float(np.trapezoid(census, r_census)),
        "power_budget_erg_s": float(
            np.sum(model["q0_b"] * model["energy_integral_gev"]) * ck.GEV_TO_ERG
        ),
        "cluster_total_e3i_at_ref_energies": {
            f"{energy:.0e}": _at(e, e3 * total_b, energy) for energy in ref_energies
        },
        "mode_m_total_e3i_at_5e7_1e9": {
            "5e+07": _at(e, e3 * per_m.sum(axis=0), 5.0e7),
            "1e+09": _at(e, e3 * per_m.sum(axis=0), 1.0e9),
        },
        "proton_100pct_budget_upper_bound_50pev": p_upper_50pev,
        "fig3_total_peak": {
            "energy_gev": float(e[i_peak]),
            "e3i": float(e3[i_peak] * total_b[i_peak]),
        },
        "mode_b_ratio_to_p_at_1e4_gev": {
            NAMES[i]: ratio_to_p(i, per_b) for i in range(1, MASS.size)
        },
        "mode_a_ratio_to_p_at_1e4_gev": {
            NAMES[i]: ratio_to_p(i, per_a) for i in range(1, MASS.size)
        },
        "proton_slope_1e4_1e5_gev": float(
            np.polyfit(np.log(e[window]), np.log(per_b[0][window]), 1)[0]
        ),
        "printed_kernel_limit_2r_nu": float(2 * R_OBS_KPC * cluster_surface_density(R_OBS_KPC)),
        "printed_kernel_ks_at_k256": float(diag["kernel_ks_printed"][-1]),
        "exact_kernel_max_abs_ks_k_ge_64": float(
            np.max(np.abs(diag["kernel_ks_exact"][diag["kernel_k"] >= 64.0]))
        ),
        "printed_to_exact_proton_1e7": {
            f"k_max={k:g}": float(v)
            for k, v in zip(diag["printed_k_max"], diag["printed_to_exact_proton_1e7"])
        },
    }
    return results, summary


def main() -> None:
    """Parse the CLI, run the selected scale, save results and draw figures."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scale", choices=sorted(SCALES), default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)

    start = time.perf_counter()
    results, summary = run(SCALES[args.scale])
    summary["scale"] = args.scale
    summary["grid"] = SCALES[args.scale]
    summary["compute_runtime_s"] = round(time.perf_counter() - start, 2)
    np.savez_compressed(out / "results.npz", **results)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    from figures import make_figures  # sibling module; plotting stays out of main.py

    make_figures(out)
    total = time.perf_counter() - start
    print(f"[{args.scale}] compute {summary['compute_runtime_s']:.1f} s, total {total:.1f} s")
    for key, val in summary["cluster_total_e3i_at_ref_energies"].items():
        print(f"  E={key} GeV: E^3 I = {val:.4g}")
    peak = summary["fig3_total_peak"]
    print(f"  peak: {peak['e3i']:.4g} at {peak['energy_gev']:.3g} GeV")
    p_upper = summary["proton_100pct_budget_upper_bound_50pev"]
    print(f"  proton 100%-budget upper bound at 50 PeV: {p_upper:.2f}")
    print(f"  printed/exact proton density at 1e7 GeV: {summary['printed_to_exact_proton_1e7']}")
    print(f"Outputs written to {out}")


if __name__ == "__main__":
    main()
