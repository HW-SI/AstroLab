"""Independent verification checks for the Bhadra et al. (2024) reproduction (plan.md Sect. 5).

Reads ``results.npz`` and ``summary.json`` written by main.py from ``--out`` (default
``outputs/``) and checks them against closed forms, direct scipy quadrature and grid
refinement.  Exits non-zero if any check fails.

Run:  ./.conda/bin/python reproductions/2024_star_clusters_knee_ankle/verify.py [--out DIR]
"""

from __future__ import annotations

import argparse
import importlib
import json
import time

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import erf, j0, j1

from astrolab import cr_kinematics as ck
from astrolab._io import add_output_argument, output_directory
from astrolab.cr_composition import ln_a_from_xmax, mean_log_mass
from astrolab.cr_transport import (
    axisymmetric_source_transform,
    reacceleration_source_term,
    solve_thin_disk_density,
)

E_CHARGE_ESU = 4.80320471e-10
PC_TO_CM = ck.KPC_TO_CM / 1.0e3
SURVEY_KS_PRINTED = {4.0: 46.36029, 16.0: 46.81341, 64.0: 46.83461, 256.0: 46.83556}
RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str) -> None:
    """Store and print one check outcome."""
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def small_problem(m):
    """Compact grids and proton inputs shared by the linearity and loss-only checks."""
    r = np.linspace(0.0, m.R_DISK_KPC, 201)
    k = np.linspace(0.0, 10.0, 129)
    p = np.geomspace(m.P0, 1.0e9, 64)
    diffusion, loss = (c[0] for c in m.transport_coefficients(p))
    q = ck.rigidity_cutoff_power_law(p, 1.0, 1.0, 2.25, m.P_MAX_CLUSTER)
    return r, m.cluster_surface_density(r), k, p, q, diffusion, loss


def check_census(m, res) -> None:
    """1. Closed-form erf cluster count, profile extrema and nu(8.5)."""
    b, w, s0, radius = m.R_PEAK_KPC, m.WIDTH_KPC, m.SIGMA0_KPC2, m.R_DISK_KPC

    def antiderivative(x):
        z = (x - b) / w
        return 0.5 * w * (np.sqrt(np.pi) * b * erf(z) - w * np.exp(-z * z))

    n_closed = 2 * np.pi * s0 * (antiderivative(radius) - antiderivative(0.0))
    n_quad = quad(
        lambda r: 2 * np.pi * r * m.cluster_surface_density(r), 0, radius, epsabs=0, epsrel=1e-12
    )[0]
    opts = {"bounds": (0.0, 15.0), "method": "bounded", "options": {"xatol": 1e-10}}
    peak = minimize_scalar(lambda r: -m.cluster_surface_density(r), **opts).x
    dndr_peak = minimize_scalar(lambda r: -r * m.cluster_surface_density(r), **opts).x
    dndr_analytic = 0.5 * (b + np.sqrt(b * b + 2 * w * w))
    nu_earth = float(m.cluster_surface_density(8.5) / s0)
    stored = np.allclose(
        res["nu_over_sigma0"], m.cluster_surface_density(res["r_profile_kpc"]) / s0, rtol=1e-12
    )
    ok = (
        abs(n_closed / n_quad - 1) < 1e-5
        and abs(n_closed - 2191.48) < 0.01
        and abs(peak - 4.675) < 1e-4
        and abs(dndr_peak - dndr_analytic) < 1e-4
        and abs(dndr_analytic - 5.4941) < 1e-4
        and abs(nu_earth - 0.196789) < 1e-6
        and stored
    )
    record(
        "1 cluster census",
        ok,
        f"N_c={n_closed:.4f} (quad {n_quad:.4f}), nu peak {peak:.5f}, dN/dr peak "
        f"{dndr_peak:.5f} (analytic {dndr_analytic:.5f}), nu(8.5)/S0={nu_earth:.6f}",
    )


def check_power(m, res) -> None:
    """2. Luminosity moment, pre-propagation CR power budget, Mode B weights, linearity."""
    l_exact = ck.power_law_mean(*m.L_W_RANGE, 2.0)
    l_closed = np.log(100.0) / (1e-37 - 1e-39)
    power_gev_s, numbers = 0.0, []
    for a, z, q, q0 in zip(m.MASS, m.CHARGE, m.Q_CLUSTER, res["q0_mode_b"]):
        x = np.linspace(np.log(m.P0), np.log(700.0 * z * m.P_MAX_CLUSTER / a), 200001)
        p = np.exp(x)
        dq_dx = q0 * ck.rigidity_cutoff_power_law(p, a, z, q, m.P_MAX_CLUSTER) * p
        power_gev_s += np.trapezoid(a * ck.kinetic_energy_per_nucleon(p) * dq_dx, x)
        numbers.append(np.trapezoid(dq_dx, x))
    budget = power_gev_s * ck.GEV_TO_ERG / (m.F_CR * m.L_W_QUOTED)
    weights = np.array(numbers) / m.F_WIND
    r, nu, k, p, q, diffusion, loss = small_problem(m)
    args = (diffusion, m.H_KPC, loss, m.ZETA_CGS, m.S_REACC)
    n1 = solve_thin_disk_density(r, nu, k, 8.5, p, q, *args)
    n2 = solve_thin_disk_density(r, nu, k, 8.5, p, 2.0 * q, *args)
    linear = np.max(np.abs(n2 / np.where(n1 > 0, n1, 1.0) - 2.0)[n1 > 0])
    ok = (
        abs(l_exact / l_closed - 1) < 1e-12
        and abs(l_exact / 4.651687e37 - 1) < 1e-6
        and abs(budget - 1) < 1e-4
        and np.ptp(weights) / weights.mean() < 1e-6
        and linear < 1e-12
    )
    record(
        "2 power budget & linearity",
        ok,
        f"<L_w>={l_exact:.7e} erg/s (quoted 4.5e37), sum A T_n Q / (f<L_w>) = {budget:.8f}, "
        f"number/f_i spread {np.ptp(weights) / weights.mean():.1e}, |N(2Q)/N(Q)-2|={linear:.1e}",
    )


def check_shocks(m) -> None:
    """3. Eqs. (9)-(12) benchmarks and the e^-1 rigidity cutoff."""
    b_c = 150.0 * (0.2 / 0.1) ** (1 / 3) * (1000.0 / 100.0) ** (2 / 9)  # muG at Eq. 11 refs
    e_wts_erg = 3.0 * E_CHARGE_ESU * b_c * 1e-6 * PC_TO_CM * (2.0e8 / ck.C_CGS)  # Eq. (10)
    e_wts_pev = e_wts_erg / ck.GEV_TO_ERG / 1.0e6
    e_snr_pev = [21.0 * (1.0 - ratio ** (-1 / 7)) for ratio in (5.0, 30.0)]
    cut = []
    for a, z, q in zip(m.MASS, m.CHARGE, m.Q_CLUSTER):
        p_cut = z * m.P_MAX_CLUSTER / a
        shape = ck.rigidity_cutoff_power_law(p_cut, a, z, q, m.P_MAX_CLUSTER)
        cut.append(float(shape) * (a * p_cut) ** q)
    fe_cluster, fe_snr = 26 * m.P_MAX_CLUSTER, 26 * m.P_MAX_SNR
    ok = (
        abs(b_c - 315.25) < 0.01
        and abs(e_wts_pev - 5.84) < 0.01
        and abs(e_snr_pev[0] - 4.31) < 0.005
        and abs(e_snr_pev[1] - 8.08) < 0.005
        and np.allclose(cut, np.exp(-1.0), rtol=1e-12)
        and fe_cluster == 1.3e9
        and fe_snr == 6.5e7
    )
    record(
        "3 shock E_max & cutoff",
        ok,
        f"B_c={b_c:.2f} muG, E_WTS={e_wts_pev:.3f} PeV, Eq.12 {e_snr_pev[0]:.3f}-"
        f"{e_snr_pev[1]:.3f} PeV, cutoff ratio {np.mean(cut):.6f}, Fe cut {fe_cluster:.2g} GeV",
    )


def check_spatial(m, res) -> None:
    """4. Uniform-disk transform, infinite-sheet limit, printed-kernel UV limit."""
    radius = m.R_DISK_KPC
    r = np.linspace(0.0, radius, 20001)
    k = np.array([0.05, 0.5, 2.0, 8.0])
    disk = axisymmetric_source_transform(r, np.ones_like(r), k, 0.0)
    disk_err = np.max(np.abs(disk - radius * j1(k * radius) / k)) / (0.5 * radius**2)

    d_cgs, nu_sheet, q_rate, r_big = 1.0e29, 2.0, 3.0, 80.0
    r_sheet = np.linspace(0.0, r_big, 8001)
    k_sheet = 40.0 * np.linspace(0.0, 1.0, 4001) ** 2
    p_two, q_two = np.array([1.0, 2.0]), np.full(2, q_rate)
    nu_flat = np.full_like(r_sheet, nu_sheet)
    n_sheet = solve_thin_disk_density(
        r_sheet, nu_flat, k_sheet, 8.5, p_two, q_two, d_cgs, m.H_KPC, 0.0, 0.0, m.S_REACC
    )
    sheet = nu_sheet / ck.KPC_TO_CM**2 * q_rate * m.H_KPC * ck.KPC_TO_CM / (2 * d_cgs)
    sheet_err = np.max(np.abs(n_sheet / sheet - 1))

    def ks_quad(kk: float, printed: bool) -> float:
        def integrand(x: float) -> float:
            kernel = j0(kk * (8.5 - x)) if printed else j0(kk * x) * j0(kk * 8.5)
            return x * m.cluster_surface_density(x) * kernel

        opts = {"limit": 5000, "epsabs": 1e-10, "epsrel": 1e-10}
        halves = quad(integrand, 0.0, 8.5, **opts)[0] + quad(integrand, 8.5, radius, **opts)[0]
        return kk * halves

    printed = {kk: ks_quad(kk, True) for kk in SURVEY_KS_PRINTED}
    exact_hi = max(abs(ks_quad(kk, False)) for kk in (64.0, 256.0))
    limit = 2 * 8.5 * m.cluster_surface_density(8.5)
    survey_err = max(abs(printed[kk] - v) for kk, v in SURVEY_KS_PRINTED.items())
    stored_err = abs(res["kernel_ks_printed"][-1] / printed[256.0] - 1)
    ok = (
        disk_err < 1e-4
        and sheet_err < 1e-3
        and abs(limit - 46.83570) < 1e-5
        and survey_err < 2e-4
        and abs(printed[256.0] / limit - 1) < 1e-5
        and stored_err < 1e-4
        and exact_hi < 1e-3
    )
    record(
        "4 spatial response & UV divergence",
        ok,
        f"disk err {disk_err:.1e}, sheet N/(Q H/2D)-1 = {sheet_err:.1e}, printed kS(256)="
        f"{printed[256.0]:.5f} -> 2r nu={limit:.5f}, survey dev {survey_err:.1e}, "
        f"stored dev {stored_err:.1e}, exact |kS|(k>=64) <= {exact_hi:.1e}",
    )


def check_reacceleration(m) -> None:
    """5. zeta = 0 loss-only limit and cumulative integrator vs nested quadrature."""
    r, nu, k, p, q, diffusion, loss = small_problem(m)
    n_solver = solve_thin_disk_density(r, nu, k, 8.5, p, q, diffusion, m.H_KPC, loss, 0.0, 4.5)
    s_k = j0(k * 8.5) * np.trapezoid(r * nu * j0(np.outer(k, r)), r, axis=1)
    x = k[:, None] * m.H_KPC  # k H is dimensionless in any length unit
    x_coth = np.where(x > 0, x / np.tanh(np.where(x > 0, x, 1.0)), 1.0)
    disk = 2 * diffusion * x_coth / (m.H_KPC * ck.KPC_TO_CM) + loss
    n_direct = np.trapezoid(k[:, None] * s_k[:, None] * q / disk, k, axis=0) / ck.KPC_TO_CM**2
    loss_only_err = np.max(np.abs(n_solver / n_direct - 1))

    k_cgs, h_cgs, zeta, s = 0.5 / ck.KPC_TO_CM, m.H_KPC * ck.KPC_TO_CM, m.ZETA_CGS, m.S_REACC

    def disk_rate(u: float) -> float:
        beta = u / np.hypot(u, ck.M_PROTON_GEV)
        d = m.D0_CGS * beta * (u / m.RHO0_GV) ** m.DELTA
        sig = float(m.inelastic_cross_section_mb(np.asarray(u), 1.0)) * ck.MB_TO_CM2
        escape = 2.0 * d * k_cgs / np.tanh(k_cgs * h_cgs)  # independent of astrolab
        return escape + m.COLUMN_CM2 * beta * ck.C_CGS * sig

    def trial_q(u: float) -> float:
        return u**-2.25 * np.exp(-u / m.P_MAX_CLUSTER)

    def a_rate(lu: float) -> float:
        return zeta * s / (disk_rate(np.exp(lu)) + zeta)

    def direct(pp: float) -> float:
        def outer(lu: float) -> float:
            exponent = quad(a_rate, lu, np.log(pp), epsrel=1e-11)[0]
            return (np.exp(lu) / pp) ** s * trial_q(np.exp(lu)) * a_rate(lu) * np.exp(exponent)

        return trial_q(pp) + quad(outer, np.log(m.P0), np.log(pp), limit=200, epsrel=1e-9)[0]

    grid = np.geomspace(m.P0, 1.0e4, 600)
    rates = np.array([disk_rate(u) for u in grid]) + zeta
    cumulative = reacceleration_source_term(grid, trial_q(grid), rates[None, :], zeta, s)[0]
    errs = []
    for target in (1.0, 10.0, 100.0, 1000.0):
        i = int(np.argmin(np.abs(grid - target)))
        errs.append(abs(cumulative[i] / direct(grid[i]) - 1))
    i_one = int(np.argmin(np.abs(grid - 1.0)))
    gain = cumulative[i_one] / trial_q(grid[i_one])
    ok = loss_only_err < 1e-10 and max(errs) < 1e-3
    record(
        "5 re-acceleration & loss limits",
        ok,
        f"zeta=0 vs direct loss-only {loss_only_err:.1e}; cumulative vs nested quad max "
        f"{max(errs):.1e} at p=1..1e3 GeV/c (k=0.5/kpc, B/Q at 1 GeV/c = {gain:.3f})",
    )


def check_spectral(m, res) -> None:
    """6. Diffusion-dominated proton slope, <ln A> bounds, Eq. (18) endpoints."""
    e = res["energy_gev"]
    window = (e >= 1.0e4) & (e <= 1.0e5)
    proton_i = res["cluster_e3i"][0] / e**3
    slope = np.polyfit(np.log(e[window]), np.log(proton_i[window]), 1)[0]
    expected = -(m.Q_CLUSTER[0] + m.DELTA)
    ln_a = np.concatenate([res["ln_a_cluster"], res["ln_a_cluster_mode_a"], res["ln_a_galactic"]])
    bounds = np.all(np.isfinite(ln_a)) and ln_a.min() >= 0.0 and ln_a.max() <= np.log(56.0)
    ends = ln_a_from_xmax(np.array([750.0, 650.0]), 750.0, 650.0)
    pure = mean_log_mass(np.array([[0.0], [2.0]]), np.array([1.0, 56.0]))[0]
    ok = (
        abs(slope - expected) < 0.05
        and bounds
        and np.allclose(ends, [0.0, np.log(56.0)], atol=1e-15)
        and abs(pure - np.log(56.0)) < 1e-15
    )
    record(
        "6 spectral slope & composition bounds",
        ok,
        f"proton slope(1e4-1e5 GeV)={slope:.4f} (expect {expected:.2f}), <lnA> in "
        f"[{ln_a.min():.3f}, {ln_a.max():.3f}] within [0, {np.log(56.0):.3f}]",
    )


def check_convergence(m, res, summary) -> None:
    """7. Refine N_r, N_k, N_p and k_max around the default scale."""
    base_cfg = dict(m.SCALES["default"])
    variants = {
        "n_r x2": {"n_r": 2 * base_cfg["n_r"]},
        "n_k x2": {"n_k": 2 * base_cfg["n_k"]},
        "n_p x2": {"n_p": 2 * base_cfg["n_p"]},
        "k_max x2": {"k_max": 2 * base_cfg["k_max"], "n_k": 2 * base_cfg["n_k"]},
    }
    base = m.cluster_spectrum(base_cfg)
    e = base["e"]
    window = (e >= 1.0e7) & (e <= 1.0e9)
    base_ln_a = mean_log_mass(base["species"], m.MASS)
    details, ok = [], True
    for name, change in variants.items():
        run = m.cluster_spectrum({**base_cfg, **change})
        d_flux = np.max(np.abs(run["total"][window] / base["total"][window] - 1))
        d_ln_a = np.max(np.abs(mean_log_mass(run["species"], m.MASS) - base_ln_a)[window])
        ok &= d_flux < 0.01 and d_ln_a < 0.02
        details.append(f"{name}: dI {d_flux:.1e}, dlnA {d_ln_a:.1e}")
    if summary["scale"] == "default":
        stored = np.max(np.abs(res["cluster_total_e3i"] / (e**3 * base["total"]) - 1))
        ok &= stored < 1e-10
        details.append(f"stored outputs reproduce to {stored:.1e}")
    record("7 resolution & k_max convergence (1e7-1e9 GeV)", ok, "; ".join(details))


def check_end_to_end_absolute_intensity(m, res) -> None:
    """8. Independent end-to-end E^3 I check for p and Fe + cross-section benchmarks."""
    # Cross-section benchmarks: Kelner threshold (1.22 GeV), Letaw He (0.8 factor), Letaw Fe
    sig_p_below = float(m.inelastic_cross_section_mb(np.asarray(0.5), 1.0))  # E_tot=1.063 GeV
    sig_p_1tev = float(m.inelastic_cross_section_mb(np.asarray(1.0e3), 1.0))
    sig_he_hi = float(m.inelastic_cross_section_mb(np.asarray(1.0e4), 4.0))
    sig_fe_hi = float(m.inelastic_cross_section_mb(np.asarray(1.0e4), 56.0))
    xs_ok = (
        sig_p_below == 0.0
        and abs(sig_p_1tev - 34.3) < 0.05
        and abs(sig_he_hi - 96.52) < 0.5
        and abs(sig_fe_hi - 750.0) < 25.0
    )

    # Independent end-to-end E^3 I at high energy (diffusion + loss, where zeta/L_k << 1)
    # Bypass intensity_at_earth() completely: I(E) = (c / (4 pi A)) * N_p(p = E / A).
    e_grid = res["energy_gev"]
    r_dense = np.linspace(0.0, m.R_DISK_KPC, 2001)
    nu_dense = m.cluster_surface_density(r_dense)

    def independent_e3i(species_idx: int, e_target_gev: float) -> float:
        a = float(m.MASS[species_idx])
        z = float(m.CHARGE[species_idx])
        q_idx = float(m.Q_CLUSTER[species_idx])
        q0 = float(res["q0_mode_b"][species_idx])
        p_t = e_target_gev / a  # ultra-relativistic: E_kin ~ A p
        q_val = q0 * (a * p_t) ** (-q_idx) * np.exp(-a * p_t / (z * m.P_MAX_CLUSTER))
        rho = a * p_t / z
        d_cgs = m.D0_CGS * (rho / m.RHO0_GV) ** m.DELTA
        sig_cm2 = float(m.inelastic_cross_section_mb(np.asarray(p_t), a)) * ck.MB_TO_CM2
        loss_cgs = m.COLUMN_CM2 * ck.C_CGS * sig_cm2
        h_cm = m.H_KPC * ck.KPC_TO_CM

        def k_integrand(k_kpc: float) -> float:
            s_k = float(np.trapezoid(r_dense * nu_dense * j0(k_kpc * r_dense), r_dense)) * float(
                j0(k_kpc * m.R_OBS_KPC)
            )
            k_cm = k_kpc / ck.KPC_TO_CM
            x = k_cm * h_cm
            esc = (2.0 * d_cgs / h_cm) * (1.0 + x * x / 3.0 if x < 1e-4 else x / np.tanh(x))
            return k_kpc * s_k / (esc + loss_cgs)

        spatial = quad(k_integrand, 0.0, 20.0, limit=300, epsabs=0.0, epsrel=1e-7)[0]
        n_p = (q_val / ck.KPC_TO_CM**2) * spatial
        i_e = (ck.C_CGS / (4.0 * np.pi * a)) * n_p
        return float(e_target_gev**3 * i_e)

    # Compare stored cluster_e3i against independent quad (re-accel adds <=1% above 1e7 GeV)
    def interp_pos(y: np.ndarray, target: float) -> float:
        pos = y > 0.0
        return float(np.exp(np.interp(np.log(target), np.log(e_grid[pos]), np.log(y[pos]))))

    stored_p = interp_pos(res["cluster_e3i"][0], 5.0e7)
    indep_p = independent_e3i(0, 5.0e7)
    err_p = abs(stored_p / indep_p - 1.0)

    stored_fe = interp_pos(res["cluster_e3i"][7], 5.0e8)
    indep_fe = independent_e3i(7, 5.0e8)
    err_fe = abs(stored_fe / indep_fe - 1.0)

    ok = xs_ok and err_p < 0.02 and err_fe < 0.02
    record(
        "8 end-to-end absolute E^3 I & cross-sections",
        ok,
        f"p@50PeV stored={stored_p:.3f} vs indep={indep_p:.3f} (diff {err_p:.2e}); "
        f"Fe@500PeV stored={stored_fe:.3f} vs indep={indep_fe:.3f} (diff {err_fe:.2e}); "
        f"sigma(p<th)={sig_p_below:.1f}, sigma_He={sig_he_hi:.2f} mb, sigma_Fe={sig_fe_hi:.1f} mb",
    )


def main() -> int:
    """Run all checks against the outputs in --out and report."""
    parser = argparse.ArgumentParser(description="Verify the Bhadra et al. (2024) reproduction.")
    add_output_argument(parser)
    out = output_directory(parser, __file__, parser.parse_args().out)
    start = time.perf_counter()
    m = importlib.import_module("main")  # sibling main.py of this reproduction
    with np.load(out / "results.npz") as data:
        res = {key: data[key] for key in data.files}
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))

    check_census(m, res)
    check_power(m, res)
    check_shocks(m)
    check_spatial(m, res)
    check_reacceleration(m)
    check_spectral(m, res)
    check_convergence(m, res, summary)
    check_end_to_end_absolute_intensity(m, res)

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
