"""Time-dependent one-zone relativistic electron evolution and broadband SED engine.

Provides conservative characteristic-based evolution of a relativistic lepton
population inside an expanding/contracting magnetized bubble with adiabatic
work, synchrotron radiation, and exact Blumenthal-Gould Klein-Nishina inverse
Compton cooling (reusing `astrolab.leptonic_radiation`).

All quantities use Gaussian CGS units (`erg`, `s`, `cm`, `G`, `Hz`).
"""

from __future__ import annotations

import math

import astropy.constants as const
import numpy as np
from numpy.typing import ArrayLike, NDArray

from astrolab import leptonic_radiation as lr

FloatArray = NDArray[np.float64]

C_CGS: float = lr.C_CGS
M_E_G: float = float(const.m_e.cgs.value)
M_E_C2_ERG: float = lr.M_E_ERG
E_CHARGE_ESU: float = lr.E_CHARGE_ESU
SIGMA_T_CM2: float = lr.SIGMA_T_CM2
H_PLANCK_ERG_S: float = lr.H_PLANCK_ERG_S
A_RAD_CGS: float = lr.A_RAD_CGS
KEV_TO_ERG: float = lr.KEV_TO_ERG
EV_TO_ERG: float = lr.EV_TO_ERG

# Pitch-angle-averaged synchrotron cooling prefactor b_syn / B^2:
# P_syn = (4/3) sigma_T c (B^2 / 8 pi) (E / m_e c^2)^2 = b_syn_pref * B^2 * E^2
SYN_COEFF_PER_G2: float = (4.0 / 3.0) * SIGMA_T_CM2 * C_CGS / (8.0 * math.pi * (M_E_C2_ERG**2))
IC_THOMSON_COEFF_PER_U: float = (4.0 / 3.0) * SIGMA_T_CM2 * C_CGS / (M_E_C2_ERG**2)
NU_CRIT_PREF: float = (
    (3.0 * E_CHARGE_ESU) / (4.0 * math.pi * (M_E_G**3) * (C_CGS**5)) * math.sqrt(2.0 / 3.0)
)


def _positive_scalar(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and positive; got {value!r}.")
    return val


def _validate_ic_table(
    ln_e_ic_grid: FloatArray | None,
    b_ic_grid: FloatArray | None,
) -> tuple[FloatArray, FloatArray] | None:
    """Validate optional `(ln_e_ic_grid, b_ic_grid)` KN cooling lookup table."""
    if (ln_e_ic_grid is None) != (b_ic_grid is None):
        raise ValueError("Provide both ln_e_ic_grid and b_ic_grid, or neither.")
    if ln_e_ic_grid is None or b_ic_grid is None:
        return None
    ln_e = np.asarray(ln_e_ic_grid, dtype=np.float64)
    b_ic = np.asarray(b_ic_grid, dtype=np.float64)
    if ln_e.ndim != 1 or ln_e.size < 2 or b_ic.shape != ln_e.shape:
        raise ValueError("ln_e_ic_grid and b_ic_grid must be matching 1D arrays of length >= 2.")
    if np.any(~np.isfinite(ln_e)) or np.any(np.diff(ln_e) <= 0.0):
        raise ValueError("ln_e_ic_grid must be finite and strictly increasing.")
    if np.any(~np.isfinite(b_ic)) or np.any(b_ic < 0.0):
        raise ValueError("b_ic_grid must be finite and non-negative.")
    return ln_e, b_ic


def power_law_injection_packets(
    e_min_erg: float,
    e_max_erg: float,
    index: float,
    n_bins: int,
    *,
    total_energy_erg: float = 1.0,
) -> tuple[FloatArray, FloatArray, float]:
    """Discretize power-law injection `Q(E) ~ E^(-index)` on exact `[e_min_erg, e_max_erg]`.

    Places log-spaced sub-interval boundaries directly on `[e_min_erg, e_max_erg]` so
    there is zero support-boundary quadrature bias: `sum(pkt_n) == N_exact` and
    `sum(pkt_n * pkt_e_erg) == total_energy_erg` to machine precision for all `index`.

    Returns `(pkt_e_erg, pkt_n, n_exact)`.
    """
    e_lo = _positive_scalar("e_min_erg", e_min_erg)
    e_hi = _positive_scalar("e_max_erg", e_max_erg)
    if e_hi <= e_lo:
        raise ValueError("Require e_max_erg > e_min_erg.")
    nb = int(n_bins)
    if nb < 2:
        raise ValueError("n_bins must be >= 2.")
    e_tot = float(total_energy_erg)
    if not math.isfinite(e_tot) or e_tot < 0.0:
        raise ValueError("total_energy_erg must be finite and non-negative.")

    n0, n_exact = power_law_injection_norm(e_tot, e_lo, e_hi, index)
    edges = np.geomspace(e_lo, e_hi, nb + 1)
    a_lo = edges[:-1]
    a_hi = edges[1:]
    g = float(index)

    if abs(g - 1.0) < 1.0e-8:
        dn = n0 * np.log(a_hi / a_lo)
    else:
        p1 = 1.0 - g
        dn = n0 * (np.power(a_hi, p1) - np.power(a_lo, p1)) / p1

    if abs(g - 2.0) < 1.0e-8:
        de = n0 * np.log(a_hi / a_lo)
    else:
        p2 = 2.0 - g
        de = n0 * (np.power(a_hi, p2) - np.power(a_lo, p2)) / p2

    e_mean = np.where(dn > 0.0, de / np.maximum(dn, 1.0e-300), np.sqrt(a_lo * a_hi))
    return e_mean, dn, float(n_exact)


def _simultaneous_ad_rad_step(
    e0: FloatArray,
    x_ad: FloatArray | float,
    s_dur: FloatArray | float,
    b_tot: FloatArray | float,
    *,
    e_rest: float = M_E_C2_ERG,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Exact solution of `dE/dt = -alpha E - b E^2` with radiative shutoff at `E = e_rest`.

    For `E_0 < e_rest` under expansion/fixed radius (`x_ad >= 0`) or weak compression that
    remains `<= e_rest`, or `E_0 == e_rest` with `x_ad >= 0`, or `b = 0`, evolves purely
    adiabatically with zero radiative loss. For `E_0 < e_rest` under compression (`x_ad < 0`)
    that crosses upward past `e_rest` (`E_0 exp(-x_ad) > e_rest`), integrates purely
    adiabatically to the exact upward crossing time `s_up = s_dur * ln(E_0 / e_rest) / x_ad`,
    then evolves the remainder from `e_rest`. For `E_0 > e_rest` (or `E_0 == e_rest` under
    compression `x_ad < 0`) with `b > 0`, if radiative cooling reaches `E = e_rest` inside
    `[0, s_dur]`, solves analytically for the exact crossing duration `s_*` where
    `E(s_*) = e_rest`: under expansion/fixed radius it stops radiating at `s_*` and continues
    adiabatically; under compression (`x_ad < 0` with `b e_rest >= |alpha|`) it remains in
    the exact time-step-invariant Filippov sliding mode `E(t) = e_rest` over `[s_*, s_dur]`.

    Guarantees `E_fin + W_ad + E_rad == E_0` to machine precision, `E_rad >= 0`, and at
    fixed radius (`x_ad == 0`) strictly enforces `E_fin >= e_rest` and
    `E_rad <= max(E_0 - e_rest, 0)` with zero time-step dependence.

    Returns `(e_fin, w_ad_per_particle, e_rad_per_particle)` with matching broadcast shape.
    """
    e0_a, x_a, s_a, b_a = np.broadcast_arrays(
        np.asarray(e0, dtype=np.float64),
        np.asarray(x_ad, dtype=np.float64),
        np.asarray(s_dur, dtype=np.float64),
        np.asarray(b_tot, dtype=np.float64),
    )
    exp_mx = np.exp(-x_a)
    one_m_ex = -np.expm1(-x_a)
    small_x = np.abs(x_a) < 1.0e-10
    x_safe = np.where(small_x, 1.0, x_a)
    s_eff = np.where(
        small_x, s_a * (1.0 - 0.5 * x_a + (x_a * x_a) / 6.0), s_a * (one_m_ex / x_safe)
    )

    can_rad = ((e0_a > e_rest) | ((e0_a == e_rest) & (x_a < 0.0))) & (b_a > 0.0)
    b_eff = np.where(can_rad, b_a, 0.0)
    z = b_eff * e0_a * s_eff
    e_fin = (exp_mx * e0_a) / (1.0 + z)
    g_z = np.where(
        z > 1.0e-5,
        np.log1p(z) / np.where(z > 1.0e-5, z, 1.0),
        1.0 - 0.5 * z + (z * z) / 3.0 - (z * z * z) / 4.0,
    )
    one_m_g = np.where(
        z > 1.0e-5,
        1.0 - g_z,
        0.5 * z - (z * z) / 3.0 + (z * z * z) / 4.0,
    )
    w_ad = e0_a * one_m_ex * g_z
    e_rad = e0_a * (exp_mx * (g_z - 1.0 / (1.0 + z)) + one_m_g)

    # Exact crossing treatment whenever an active relativistic particle reaches e_rest
    # during the step (monotone Riccati trajectory => unique s_* in [0, s]).
    cross = can_rad & (e_fin <= e_rest)
    if np.any(cross):
        e0_c = e0_a[cross]
        x_c = x_a[cross]
        s_c = s_a[cross]
        b_c = b_eff[cross]
        alpha_c = x_c / s_c
        sm_c = np.abs(x_c) < 1.0e-10
        # Exact crossing time s_star:
        #   alpha = 0: s_star = (1/e_rest - 1/e0) / b
        #   alpha != 0: exp(-alpha * s_star) = e_rest * (alpha + b*e0) / (e0 * (alpha + b*e_rest))
        s_star_0 = (1.0 / e_rest - 1.0 / e0_c) / b_c
        num_c = e_rest * (alpha_c + b_c * e0_c)
        den_c = e0_c * (alpha_c + b_c * e_rest)
        valid_log = (~sm_c) & (num_c > 0.0) & (den_c > 0.0)
        ratio_c = np.where(valid_log, num_c / np.where(valid_log, den_c, 1.0), 1.0)
        alpha_safe = np.where(valid_log, alpha_c, 1.0)
        s_star_nz = -np.log(ratio_c) / alpha_safe
        s_star = np.clip(np.where(valid_log, s_star_nz, s_star_0), 0.0, s_c)

        # Segment 1 [0, s_star]: radiative + adiabatic down to E(s_star) = e_rest
        x1 = alpha_c * s_star
        one_m_ex1 = -np.expm1(-x1)
        sm1 = np.abs(x1) < 1.0e-10
        x1_safe = np.where(sm1, 1.0, x1)
        s_eff1 = np.where(
            sm1, s_star * (1.0 - 0.5 * x1 + (x1 * x1) / 6.0), s_star * (one_m_ex1 / x1_safe)
        )
        z1 = b_c * e0_c * s_eff1
        g1 = np.where(
            z1 > 1.0e-5,
            np.log1p(z1) / np.where(z1 > 1.0e-5, z1, 1.0),
            1.0 - 0.5 * z1 + (z1 * z1) / 3.0 - (z1 * z1 * z1) / 4.0,
        )
        w_ad1 = e0_c * one_m_ex1 * g1

        # Segment 2 [s_star, s]:
        # - Expansion / fixed radius (x_c >= 0): adiabatic expansion pulls particle below e_rest
        #   with zero radiation: E_fin = exp(-x2) e_rest, W_ad2 = e_rest (1 - exp(-x2)), E_rad2 = 0.
        # - Compression (x_c < 0): since E_raw < e_rest => b e_rest > |alpha|, radiative cooling at
        #   e_rest+ strictly dominates adiabatic heating, pinning the particle in the exact
        #   time-step-invariant Filippov sliding mode E(t) = e_rest over [s_star, s] with
        #   W_ad2 = x2 * e_rest < 0 and E_rad2 = -x2 * e_rest > 0.
        x2 = x_c - x1
        comp_c = x_c < 0.0
        e_fin_c = np.where(comp_c, e_rest, np.exp(-x2) * e_rest)
        w_ad2 = np.where(comp_c, x2 * e_rest, e_rest * (-np.expm1(-x2)))
        w_ad_c = w_ad1 + w_ad2
        e_rad_c = np.maximum(e0_c - e_fin_c - w_ad_c, 0.0)

        e_fin = e_fin.copy()
        w_ad = w_ad.copy()
        e_rad = e_rad.copy()
        e_fin[cross] = e_fin_c
        w_ad[cross] = w_ad_c
        e_rad[cross] = e_rad_c

    # Exact upward-crossing treatment: initially sub-rest-energy particle (E0 < e_rest)
    # adiabatically compressed across E = e_rest into the radiative domain (x_a < 0, b_a > 0).
    up_cross = (e0_a < e_rest) & (x_a < 0.0) & (b_a > 0.0) & (exp_mx * e0_a > e_rest)
    if np.any(up_cross):
        e0_u = e0_a[up_cross]
        x_u = x_a[up_cross]
        s_u = s_a[up_cross]
        b_u = b_a[up_cross]
        # Segment 1 [0, s_up]: pure adiabatic compression from e0_u to e_rest
        x_up = np.log(e0_u / e_rest)
        s_up = s_u * (x_up / x_u)
        x_rem = x_u - x_up
        s_rem = np.maximum(s_u - s_up, 0.0)
        pos_rem = s_rem > 0.0
        # Segment 2 [s_up, s_u]: start at e_rest under remaining compression (max recursion depth 1)
        e_fin_2, w_ad_2, e_rad_2 = _simultaneous_ad_rad_step(
            np.full_like(e0_u, e_rest),
            np.where(pos_rem, x_rem, 0.0),
            np.where(pos_rem, s_rem, 1.0),
            b_u,
            e_rest=e_rest,
        )
        e_fin = e_fin.copy()
        w_ad = w_ad.copy()
        e_rad = e_rad.copy()
        e_fin[up_cross] = np.where(pos_rem, e_fin_2, e_rest)
        w_ad[up_cross] = (e0_u - e_rest) + np.where(pos_rem, w_ad_2, 0.0)
        e_rad[up_cross] = np.where(pos_rem, e_rad_2, 0.0)

    return e_fin, w_ad, e_rad


def _deposit_packets_linear_e(
    pkt_e_erg: FloatArray,
    pkt_n: FloatArray,
    e_edges_erg: FloatArray,
) -> tuple[FloatArray, float, float, float, float, float]:
    """Deposit `(pkt_e_erg, pkt_n)` onto `e_edges_erg` conserving both N and E identically.

    Works for arbitrary strictly increasing positive `e_edges_erg`. Strictly separates
    true out-of-grid escapes (`< edges[0]` and `> edges[-1]`, both non-negative) from
    signed half-bin center-projection adjustments `e_boundary_proj_erg` for particles
    that remain inside `[edges[0], edges[-1]]` outside `[centers[0], centers[-1]]`.

    Returns `(counts, n_below, e_below, n_above, e_above, e_boundary_proj)`.
    """
    edges = np.asarray(e_edges_erg, dtype=np.float64)
    n_b = edges.size - 1
    centers = np.sqrt(edges[:-1] * edges[1:])
    counts = np.zeros(n_b, dtype=np.float64)
    n_below = 0.0
    e_below = 0.0
    n_above = 0.0
    e_above = 0.0
    e_bproj = 0.0

    active = pkt_n > 0.0
    if not np.any(active):
        return counts, n_below, e_below, n_above, e_above, e_bproj

    e_act = pkt_e_erg[active]
    n_act = pkt_n[active]

    below = e_act < float(centers[0])
    if np.any(below):
        in_lo = below & (e_act >= float(edges[0]))
        if np.any(in_lo):
            counts[0] += float(np.sum(n_act[in_lo]))
            e_bproj += float(np.sum(n_act[in_lo] * (e_act[in_lo] - float(centers[0]))))
        out_lo = e_act < float(edges[0])
        if np.any(out_lo):
            n_below += float(np.sum(n_act[out_lo]))
            e_below += float(np.sum(n_act[out_lo] * e_act[out_lo]))

    above = e_act >= float(centers[-1])
    if np.any(above):
        in_hi = above & (e_act <= float(edges[-1]))
        if np.any(in_hi):
            counts[-1] += float(np.sum(n_act[in_hi]))
            e_bproj += float(np.sum(n_act[in_hi] * (e_act[in_hi] - float(centers[-1]))))
        out_hi = e_act > float(edges[-1])
        if np.any(out_hi):
            n_above += float(np.sum(n_act[out_hi]))
            e_above += float(np.sum(n_act[out_hi] * e_act[out_hi]))

    mid = (~below) & (~above)
    if np.any(mid):
        e_m = e_act[mid]
        n_m = n_act[mid]
        j = np.clip(np.searchsorted(centers, e_m, side="right") - 1, 0, n_b - 2)
        e_lo_j = centers[j]
        e_hi_j = centers[j + 1]
        w_hi = np.clip((e_m - e_lo_j) / (e_hi_j - e_lo_j), 0.0, 1.0)
        np.add.at(counts, j, n_m * (1.0 - w_hi))
        np.add.at(counts, j + 1, n_m * w_hi)

    return counts, float(n_below), float(e_below), float(n_above), float(e_above), float(e_bproj)


def _coalesce_packets_bin_mean(
    pkt_e_erg: FloatArray,
    pkt_n: FloatArray,
    e_edges_erg: FloatArray,
) -> tuple[FloatArray, FloatArray, float, float, float, float]:
    """Coalesce packets by bin into exact `(e_mean[j], n_sum[j])` with zero upward E^2 diffusion.

    For every packet inside `[edges[0], edges[-1]]`, preserves total particle number
    `sum(n_out) == sum(n_in)` AND total energy `sum(n_out * e_out) == sum(n_in * e_in)`
    identically to machine precision without splitting onto neighboring bin centers.
    Separately tracks below-grid (`< edges[0]`) and above-grid (`> edges[-1]`) particles.
    """
    edges = np.asarray(e_edges_erg, dtype=np.float64)
    n_b = edges.size - 1
    centers = np.sqrt(edges[:-1] * edges[1:])
    n_sum = np.zeros(n_b, dtype=np.float64)
    e_sum = np.zeros(n_b, dtype=np.float64)
    n_below = 0.0
    e_below = 0.0
    n_above = 0.0
    e_above = 0.0

    active = pkt_n > 0.0
    if not np.any(active):
        return centers.copy(), n_sum, n_below, e_below, n_above, e_above

    e_act = pkt_e_erg[active]
    n_act = pkt_n[active]

    out_lo = e_act < float(edges[0])
    if np.any(out_lo):
        n_below = float(np.sum(n_act[out_lo]))
        e_below = float(np.sum(n_act[out_lo] * e_act[out_lo]))

    out_hi = e_act > float(edges[-1])
    if np.any(out_hi):
        n_above = float(np.sum(n_act[out_hi]))
        e_above = float(np.sum(n_act[out_hi] * e_act[out_hi]))

    inside = (~out_lo) & (~out_hi)
    if np.any(inside):
        e_m = e_act[inside]
        n_m = n_act[inside]
        j = np.clip(np.searchsorted(edges, e_m, side="right") - 1, 0, n_b - 1)
        np.add.at(n_sum, j, n_m)
        np.add.at(e_sum, j, n_m * e_m)

    e_mean = np.where(n_sum > 0.0, e_sum / np.maximum(n_sum, 1.0e-300), centers)
    return e_mean, n_sum, n_below, e_below, n_above, e_above


def coalesce_lagrangian_packets(
    pkt_e_erg: FloatArray,
    pkt_n: FloatArray,
    e_edges_erg: FloatArray,
) -> tuple[FloatArray, FloatArray, float, float, float, float]:
    """Coalesce an arbitrary set of Lagrangian packets into exact bin-mean packets on `e_edges_erg`.

    Preserves both total particle number and total energy identically to machine
    precision for all packets within `[edges[0], edges[-1]]` with zero upward `E^2`
    rebinning diffusion, and returns `(pkt_e_out, pkt_n_out, n_below, e_below, n_above, e_above)`
    containing only occupied bins (`pkt_n_out > 0`).
    """
    edges = np.asarray(e_edges_erg, dtype=np.float64)
    e_in = np.asarray(pkt_e_erg, dtype=np.float64)
    n_in = np.asarray(pkt_n, dtype=np.float64)
    if edges.ndim != 1 or edges.size < 5 or np.any(np.diff(edges) <= 0.0) or edges[0] <= 0.0:
        raise ValueError("e_edges_erg must be a strictly increasing positive 1D array.")
    if e_in.ndim != 1 or n_in.shape != e_in.shape:
        raise ValueError("pkt_e_erg and pkt_n must be matching 1D arrays.")
    if e_in.size == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, 0.0, 0.0, 0.0, 0.0
    if np.any(~np.isfinite(e_in)) or np.any(e_in <= 0.0):
        raise ValueError("pkt_e_erg must be finite and strictly positive.")
    if np.any(~np.isfinite(n_in)) or np.any(n_in < 0.0):
        raise ValueError("pkt_n must be finite and non-negative.")

    e_mean, n_sum, n_lo, e_lo, n_hi, e_hi = _coalesce_packets_bin_mean(e_in, n_in, edges)
    nz = n_sum > 0.0
    return e_mean[nz].copy(), n_sum[nz].copy(), n_lo, e_lo, n_hi, e_hi


def power_law_injection_norm(
    edot_erg_s: float,
    e_min_erg: float,
    e_max_erg: float,
    index: float,
) -> tuple[float, float]:
    """Exact normalization `(n0, ndot)` for power-law injection `Q(E) = n0 * E^(-index)`.

    Satisfies `int_{e_min}^{e_max} E Q(E) dE = edot_erg_s` and
    `ndot = int_{e_min}^{e_max} Q(E) dE` with exact smooth limits at `index = 1, 2`.
    """
    edot = float(edot_erg_s)
    if not math.isfinite(edot) or edot < 0.0:
        raise ValueError(f"edot_erg_s must be finite and non-negative; got {edot_erg_s!r}.")
    e_lo = _positive_scalar("e_min_erg", e_min_erg)
    e_hi = _positive_scalar("e_max_erg", e_max_erg)
    if e_hi <= e_lo:
        raise ValueError(f"Require e_max_erg > e_min_erg; got ({e_lo:.3e}, {e_hi:.3e}).")
    g = float(index)
    if not math.isfinite(g):
        raise ValueError(f"index must be finite; got {index!r}.")
    if edot == 0.0:
        return 0.0, 0.0

    ratio = e_hi / e_lo
    ln_r = math.log(ratio)
    # Integral I_E = int E^(1-g) dE = e_lo^(2-g) * (ratio^(2-g) - 1) / (2 - g)
    if abs(g - 2.0) < 1.0e-8:
        i_e = ln_r
    else:
        a_e = 2.0 - g
        i_e = (e_lo**a_e) * math.expm1(a_e * ln_r) / a_e

    # Integral I_N = int E^(-g) dE = e_lo^(1-g) * (ratio^(1-g) - 1) / (1 - g)
    if abs(g - 1.0) < 1.0e-8:
        i_n = ln_r
    else:
        a_n = 1.0 - g
        i_n = (e_lo**a_n) * math.expm1(a_n * ln_r) / a_n

    n0 = edot / i_e
    ndot = n0 * i_n
    return float(n0), float(ndot)


def kn_ic_suppression_factor(
    e_grid_erg: ArrayLike,
    *,
    t_rad_k: float = 2.7255,
    energy_density_erg_cm3: float | None = None,
    n_eps: int = 160,
) -> tuple[FloatArray, FloatArray]:
    """Compute exact Klein-Nishina IC cooling rate `P_IC(E)` and Thomson ratio `f(E)`.

    Reuses `astrolab.leptonic_radiation.blackbody_photon_density` and `ic_loss_rate`.
    Returns `(p_ic_erg_s, f_kn)` where `f_kn = P_IC(E) / P_IC_Thomson(E)` in `(0, 1]`.
    """
    e_arr = np.asarray(e_grid_erg, dtype=np.float64)
    if e_arr.ndim != 1 or e_arr.size < 2 or np.any(~np.isfinite(e_arr)) or np.any(e_arr <= 0.0):
        raise ValueError("e_grid_erg must be a positive finite 1D array of length >= 2.")
    t_k = _positive_scalar("t_rad_k", t_rad_k)

    kbt = lr.K_B_ERG_K * t_k
    eps_grid = np.geomspace(1.0e-3 * kbt, 40.0 * kbt, n_eps)
    n_ph = lr.blackbody_photon_density(eps_grid, t_k, energy_density_erg_cm3=energy_density_erg_cm3)
    u_rad = (
        float(energy_density_erg_cm3)
        if energy_density_erg_cm3 is not None
        else float(A_RAD_CGS * (t_k**4))
    )
    p_ic = np.zeros_like(e_arr)
    f_kn = np.ones_like(e_arr)
    rel_m = e_arr >= M_E_C2_ERG
    if np.any(rel_m):
        p_rel = lr.ic_loss_rate(e_arr[rel_m], eps_grid, n_ph)
        p_th_rel = IC_THOMSON_COEFF_PER_U * u_rad * (e_arr[rel_m] ** 2)
        p_ic[rel_m] = p_rel
        f_kn[rel_m] = np.clip(p_rel / np.maximum(p_th_rel, 1e-300), 0.0, 1.0)
    if np.any(~rel_m):
        p_ic[~rel_m] = IC_THOMSON_COEFF_PER_U * u_rad * (e_arr[~rel_m] ** 2)
    return p_ic, f_kn


def build_log_energy_bins(
    e_min_erg: float, e_max_erg: float, n_bins: int
) -> tuple[FloatArray, FloatArray]:
    """Construct log-spaced cell edges `(n_bins + 1,)` and geometric centers `(n_bins,)`."""
    e_lo = _positive_scalar("e_min_erg", e_min_erg)
    e_hi = _positive_scalar("e_max_erg", e_max_erg)
    if e_hi <= e_lo or int(n_bins) < 4:
        raise ValueError("Require e_max_erg > e_min_erg and n_bins >= 4.")
    edges = np.geomspace(e_lo, e_hi, int(n_bins) + 1)
    centers = np.sqrt(edges[:-1] * edges[1:])
    return edges, centers


def evolve_electron_population_step(
    e_edges_erg: FloatArray,
    n_bin: FloatArray,
    r_old_cm: float,
    r_new_cm: float,
    b_gauss: float,
    dt_s: float,
    *,
    dn_inj_bin: FloatArray | None = None,
    p_ic_centers_erg_s: FloatArray | None = None,
    ssa_e_cut_erg: float | None = None,
    n_substeps: int = 1,
    n_rest_res: float = 0.0,
) -> dict[str, FloatArray | float]:
    """Conservatively advance binned relativistic electron counts across one step `dt_s`.

    Uses the exact closed-form simultaneous solution of `dE/dt = -alpha E - b E^2` with
    radiative shutoff at `E = m_e c^2`, paired with an explicit rest-energy reservoir
    `n_rest_res` (particles pinned at `E = m_e c^2`) and conservative linear-in-energy
    deposition onto fixed bins `e_edges_erg`. Callers chaining multiple steps should pass
    `n_rest_res=out["n_rest_res"]` so that total particle count (`sum(n_bin) + n_rest_res`)
    and energy (`e_tot_erg = sum(n_bin * centers) + n_rest_res * m_e c^2`) are strictly
    conserved and invariant under call grouping (`1x100 == 2x50 == 100x1`).

    Parameters
    ----------
    e_edges_erg : ndarray, shape `(N + 1,)`
        Strictly increasing positive log-spaced energy bin edges (`erg`).
    n_bin : ndarray, shape `(N,)`
        Non-negative electron count in each bin at the start of the step.
    r_old_cm, r_new_cm : float
        Bubble radius at start and end of the step (`cm`).
    b_gauss : float
        Uniform bubble magnetic field (`G`).
    dt_s : float
        Step duration (`s`).
    dn_inj_bin : ndarray, shape `(N,)`, optional
        Newly injected electron count per bin added during this step.
    p_ic_centers_erg_s : ndarray, shape `(N,)`, optional
        Precomputed Klein-Nishina IC cooling rate `P_IC(E_i)` (`erg s^-1`) at bin centers.
    ssa_e_cut_erg : float, optional
        If provided, electrons with `E < ssa_e_cut_erg` have synchrotron cooling
        suppressed (synchrotron self-absorption floor).
    n_substeps : int, optional
        Number of uniform sub-steps (default `1`).
    n_rest_res : float, optional
        Non-negative count of electrons sitting in the exact rest-energy reservoir at
        `E = m_e c^2` carried over from the previous step (default `0.0`).

    Returns
    -------
    dict
        `n_bin`: updated bin counts; `n_rest_res`: updated rest-energy reservoir count at
        `E = m_e c^2`; `e_tot_erg`: total electron energy after step (bins + reservoir);
        `e_rad_syn_erg`, `e_rad_ic_erg`: radiated synchrotron and IC energies;
        `e_ad_work_erg`: net adiabatic work done by electrons (`> 0` on expansion,
        `< 0` on compression); `n_below_grid`, `e_below_grid_erg`: particles/energy
        cooled below `e_edges_erg[0]` (explicitly tracked, never silently dropped).
    """
    edges = np.asarray(e_edges_erg, dtype=np.float64)
    counts = np.asarray(n_bin, dtype=np.float64).copy()
    if edges.ndim != 1 or edges.size < 5 or np.any(np.diff(edges) <= 0.0) or edges[0] <= 0.0:
        raise ValueError("e_edges_erg must be a strictly increasing positive 1D array (len >= 5).")
    n_b = edges.size - 1
    if counts.shape != (n_b,) or np.any(~np.isfinite(counts)) or np.any(counts < 0.0):
        raise ValueError("n_bin must be finite, non-negative, and match len(e_edges_erg) - 1.")
    r0 = _positive_scalar("r_old_cm", r_old_cm)
    r1 = _positive_scalar("r_new_cm", r_new_cm)
    dt = _positive_scalar("dt_s", dt_s)
    b_val = float(b_gauss)
    if not math.isfinite(b_val) or b_val < 0.0:
        raise ValueError("b_gauss must be finite and non-negative.")
    nsub = int(n_substeps)
    if nsub < 1:
        raise ValueError("n_substeps must be >= 1.")
    n_res = float(n_rest_res)
    if not math.isfinite(n_res) or n_res < 0.0:
        raise ValueError("n_rest_res must be finite and non-negative.")

    centers = np.sqrt(edges[:-1] * edges[1:])

    # Precompute effective quadratic cooling coefficient b_eff(E) = (P_syn + P_IC) / E^2
    b_syn_scalar = SYN_COEFF_PER_G2 * b_val * b_val
    b_syn = np.full(n_b, b_syn_scalar, dtype=np.float64)
    b_rest_syn = b_syn_scalar
    if ssa_e_cut_erg is not None and float(ssa_e_cut_erg) > 0.0:
        ssa_cut = float(ssa_e_cut_erg)
        b_syn = np.where(centers < ssa_cut, 0.0, b_syn)
        if M_E_C2_ERG < ssa_cut:
            b_rest_syn = 0.0

    if p_ic_centers_erg_s is not None:
        p_ic = np.asarray(p_ic_centers_erg_s, dtype=np.float64)
        if p_ic.shape != (n_b,) or np.any(~np.isfinite(p_ic)) or np.any(p_ic < 0.0):
            raise ValueError(
                "p_ic_centers_erg_s must be finite, non-negative, and match bin count."
            )
        b_ic = p_ic / (centers * centers)
        b_rest_ic = float(np.interp(math.log(M_E_C2_ERG), np.log(centers), b_ic))
    else:
        b_ic = np.zeros(n_b, dtype=np.float64)
        b_rest_ic = 0.0

    b_tot = b_syn + b_ic
    syn_frac = np.where(b_tot > 0.0, b_syn / np.maximum(b_tot, 1e-300), 0.0)
    ic_frac = np.where(b_tot > 0.0, b_ic / np.maximum(b_tot, 1e-300), 0.0)
    b_rest = b_rest_syn + b_rest_ic
    syn_frac_rest = b_rest_syn / b_rest if b_rest > 0.0 else 0.0
    ic_frac_rest = b_rest_ic / b_rest if b_rest > 0.0 else 0.0

    inj_sub = None
    if dn_inj_bin is not None:
        inj = np.asarray(dn_inj_bin, dtype=np.float64)
        if inj.shape != (n_b,) or np.any(~np.isfinite(inj)) or np.any(inj < 0.0):
            raise ValueError("dn_inj_bin must be finite, non-negative, and match bin count.")
        inj_sub = inj / float(nsub)

    dt_sub = dt / float(nsub)
    x_sub = math.log(r1 / r0) / float(nsub)
    has_straddle = bool(float(centers[0]) < M_E_C2_ERG < float(centers[-1]))
    j_above = int(np.searchsorted(centers, M_E_C2_ERG, side="right")) if has_straddle else -1
    e_above_c = float(centers[j_above]) if has_straddle else 0.0

    e_rad_syn_tot = 0.0
    e_rad_ic_tot = 0.0
    e_ad_work_tot = 0.0
    n_below_tot = 0.0
    e_below_tot = 0.0
    n_above_tot = 0.0
    e_above_tot = 0.0
    e_bproj_tot = 0.0

    for _ in range(nsub):
        # Strang-split injection (half before, half after simultaneous evolution step)
        if inj_sub is not None:
            counts += 0.5 * inj_sub

        # 1) Exact simultaneous adiabatic + radiative step on bin centers (with m_e c^2 floor)
        e_new, w_ad_p, e_rad_p = _simultaneous_ad_rad_step(centers, x_sub, dt_sub, b_tot)
        e_ad_work_tot += float(np.sum(counts * w_ad_p))
        de_rad = counts * e_rad_p
        e_rad_syn_tot += float(np.sum(de_rad * syn_frac))
        e_rad_ic_tot += float(np.sum(de_rad * ic_frac))

        # 2) Separate particles pinned at M_E_C2_ERG or straddling (M_E_C2_ERG, centers[j_above])
        #    so rest-energy particles stay in n_res instead of being re-projected above m_e c^2.
        dep_counts = counts.copy()
        at_rest = (dep_counts > 0.0) & (np.abs(e_new - M_E_C2_ERG) <= 1.0e-15 * M_E_C2_ERG)
        n_res_next = float(np.sum(dep_counts[at_rest])) if np.any(at_rest) else 0.0
        if np.any(at_rest):
            dep_counts[at_rest] = 0.0

        extra_above = 0.0
        if has_straddle:
            straddle = (dep_counts > 0.0) & (e_new > M_E_C2_ERG) & (e_new < e_above_c)
            if np.any(straddle):
                w_hi_s = (e_new[straddle] - M_E_C2_ERG) / (e_above_c - M_E_C2_ERG)
                c_s = dep_counts[straddle]
                n_res_next += float(np.sum(c_s * (1.0 - w_hi_s)))
                extra_above += float(np.sum(c_s * w_hi_s))
                dep_counts[straddle] = 0.0

        # 3) Evolve existing rest-energy reservoir at E = M_E_C2_ERG over the same substep
        rc = None
        if n_res > 0.0:
            e_r_arr, w_r_arr, rad_r_arr = _simultaneous_ad_rad_step(
                np.array([M_E_C2_ERG]), x_sub, dt_sub, b_rest
            )
            e_res_new = float(e_r_arr[0])
            e_ad_work_tot += n_res * float(w_r_arr[0])
            de_rad_res = n_res * float(rad_r_arr[0])
            e_rad_syn_tot += de_rad_res * syn_frac_rest
            e_rad_ic_tot += de_rad_res * ic_frac_rest
            if abs(e_res_new - M_E_C2_ERG) <= 1.0e-15 * M_E_C2_ERG:
                n_res_next += n_res
            elif has_straddle and M_E_C2_ERG < e_res_new < e_above_c:
                w_hi_r = (e_res_new - M_E_C2_ERG) / (e_above_c - M_E_C2_ERG)
                n_res_next += n_res * (1.0 - w_hi_r)
                extra_above += n_res * w_hi_r
            else:
                rc, rnl, rel, rnh, reh, rbp = _deposit_packets_linear_e(
                    np.array([e_res_new]), np.array([n_res]), edges
                )
                n_below_tot += rnl
                e_below_tot += rel
                n_above_tot += rnh
                e_above_tot += reh
                e_bproj_tot += rbp

        # 4) Energy- and number-conserving deposition separating true escapes from boundary proj
        new_counts, n_lo, e_lo, n_hi, e_hi, e_bp = _deposit_packets_linear_e(
            e_new, dep_counts, edges
        )
        if extra_above > 0.0:
            new_counts[j_above] += extra_above
        if rc is not None:
            new_counts += rc
        n_below_tot += n_lo
        e_below_tot += e_lo
        n_above_tot += n_hi
        e_above_tot += e_hi
        e_bproj_tot += e_bp

        counts = new_counts
        n_res = n_res_next
        if inj_sub is not None:
            counts += 0.5 * inj_sub

    return {
        "n_bin": counts,
        "n_rest_res": float(n_res),
        "e_tot_erg": float(np.sum(counts * centers) + n_res * M_E_C2_ERG),
        "e_rad_syn_erg": float(e_rad_syn_tot),
        "e_rad_ic_erg": float(e_rad_ic_tot),
        "e_ad_work_erg": float(e_ad_work_tot),
        "n_below_grid": float(n_below_tot),
        "e_below_grid_erg": float(e_below_tot),
        "n_above_grid": float(n_above_tot),
        "e_above_grid_erg": float(e_above_tot),
        "e_boundary_proj_erg": float(e_bproj_tot),
    }


def evolve_lagrangian_packets(
    pkt_e_erg: FloatArray,
    pkt_n: FloatArray,
    r_old_cm: float,
    r_new_cm: float,
    b_gauss: float,
    dt_s: float,
    *,
    ln_e_ic_grid: FloatArray | None = None,
    b_ic_grid: FloatArray | None = None,
    ssa_e_cut_erg: float | None = None,
) -> dict[str, FloatArray | float]:
    """Advance Lagrangian electron packets with zero rebinning diffusion.

    Applies the exact closed-form simultaneous solution of `dE/dt = -alpha E - b E^2`
    (with 2-stage midpoint evaluation of the energy-dependent Klein-Nishina IC
    coefficient `b_IC(E)` and energy-integrated synchrotron/IC branching) directly to
    packet total energies `pkt_e_erg` without rebinning onto a fixed grid. Radiative
    synchrotron/IC cooling is restricted to the relativistic domain `E >= m_e c^2`,
    matching `bubble_broadband_sed`; adiabatically cooled sub-relativistic packets
    (`E < m_e c^2`) evolve purely adiabatically with zero radiative loss.

    Parameters
    ----------
    pkt_e_erg : ndarray, shape `(M,)`
        Strictly positive packet energies (`erg`).
    pkt_n : ndarray, shape `(M,)`
        Non-negative electron counts per packet.
    r_old_cm, r_new_cm : float
        Bubble radius at start and end of the step (`cm`).
    b_gauss : float
        Uniform bubble magnetic field (`G`).
    dt_s : float
        Step duration (`s`).
    ln_e_ic_grid, b_ic_grid : ndarray, optional
        Precomputed `ln(E)` and effective quadratic KN-IC cooling coefficient
        `P_IC(E) / E^2` (`erg^-1 s^-1`) for fast log-linear interpolation.
    ssa_e_cut_erg : float, optional
        If provided, packets with `E < ssa_e_cut_erg` have synchrotron cooling
        suppressed (synchrotron self-absorption floor).

    Returns
    -------
    dict
        `pkt_e_erg`: updated packet energies; `e_tot_erg`: total electron energy
        after step; `e_rad_syn_erg`, `e_rad_ic_erg`: radiated synchrotron and IC
        energies; `e_ad_work_erg`: net adiabatic work done by electrons.
    """
    e_in = np.asarray(pkt_e_erg, dtype=np.float64)
    n_in = np.asarray(pkt_n, dtype=np.float64)
    if e_in.ndim != 1 or n_in.shape != e_in.shape:
        raise ValueError("pkt_e_erg and pkt_n must be matching 1D arrays.")
    if e_in.size == 0:
        return {
            "pkt_e_erg": e_in.copy(),
            "e_tot_erg": 0.0,
            "e_rad_syn_erg": 0.0,
            "e_rad_ic_erg": 0.0,
            "e_ad_work_erg": 0.0,
        }
    if np.any(~np.isfinite(e_in)) or np.any(e_in <= 0.0):
        raise ValueError("pkt_e_erg must be finite and strictly positive.")
    if np.any(~np.isfinite(n_in)) or np.any(n_in < 0.0):
        raise ValueError("pkt_n must be finite and non-negative.")

    r0 = _positive_scalar("r_old_cm", r_old_cm)
    r1 = _positive_scalar("r_new_cm", r_new_cm)
    dt = _positive_scalar("dt_s", dt_s)
    b_val = float(b_gauss)
    if not math.isfinite(b_val) or b_val < 0.0:
        raise ValueError("b_gauss must be finite and non-negative.")

    ic_table = _validate_ic_table(ln_e_ic_grid, b_ic_grid)

    # Exact closed-form simultaneous solution of dE/dt = -alpha E - b E^2 over [0, dt]
    # with exact radiative shutoff/entry at E = m_e c^2 (both downward and upward crossing).
    x_ad = math.log(r1 / r0)
    e_ad_end = e_in * math.exp(-x_ad)
    rel_mask = (e_in > M_E_C2_ERG) | (
        (x_ad < 0.0) & ((e_in == M_E_C2_ERG) | (e_ad_end > M_E_C2_ERG))
    )
    b_syn_scalar = SYN_COEFF_PER_G2 * b_val * b_val
    if ssa_e_cut_erg is not None and float(ssa_e_cut_erg) > 0.0:
        b_syn = np.where(
            rel_mask & (np.maximum(e_in, e_ad_end) >= float(ssa_e_cut_erg)), b_syn_scalar, 0.0
        )
    else:
        b_syn = np.where(rel_mask, b_syn_scalar, 0.0)

    if ic_table is not None:
        ln_ic, b_ic_arr = ic_table
        # 2-stage midpoint evaluation of energy-dependent KN b_IC(E) at half step
        b_ic_1 = np.where(
            rel_mask, np.interp(np.log(np.maximum(e_in, M_E_C2_ERG)), ln_ic, b_ic_arr), 0.0
        )
        e_mid, _, _ = _simultaneous_ad_rad_step(e_in, 0.5 * x_ad, 0.5 * dt, b_syn + b_ic_1)
        b_ic = np.where(
            rel_mask, np.interp(np.log(np.maximum(e_mid, M_E_C2_ERG)), ln_ic, b_ic_arr), 0.0
        )
    else:
        b_ic = 0.0

    b_tot = b_syn + b_ic
    e_new, w_ad_p, e_rad_p = _simultaneous_ad_rad_step(e_in, x_ad, dt, b_tot)
    e_ad_work = float(np.sum(n_in * w_ad_p))
    de_rad = n_in * e_rad_p

    if ic_table is not None:
        # Use 2-point Gauss-Legendre in E only when cooling shifts E by > 20% in one step;
        # otherwise midpoint b_ic is already O(dt^2)-accurate without extra table lookups.
        e_lo_g = np.minimum(e_in, e_new)
        e_hi_g = np.maximum(e_in, e_new)
        if bool(np.any(e_hi_g > 1.2 * e_lo_g)):
            e_c_g = 0.5 * (e_lo_g + e_hi_g)
            e_h_g = 0.2886751345948129 * (e_hi_g - e_lo_g)
            b_ic_g1 = np.interp(np.log(np.maximum(e_c_g - e_h_g, 1.0e-300)), ln_ic, b_ic_arr)
            b_ic_g2 = np.interp(np.log(np.maximum(e_c_g + e_h_g, 1.0e-300)), ln_ic, b_ic_arr)
            bt_1 = b_syn + b_ic_g1
            bt_2 = b_syn + b_ic_g2
            ic_f1 = np.where(bt_1 > 0.0, b_ic_g1 / np.where(bt_1 > 0.0, bt_1, 1.0), 0.0)
            ic_f2 = np.where(bt_2 > 0.0, b_ic_g2 / np.where(bt_2 > 0.0, bt_2, 1.0), 0.0)
            ic_frac = 0.5 * (ic_f1 + ic_f2)
            syn_frac = np.where((bt_1 > 0.0) | (bt_2 > 0.0), 1.0 - ic_frac, 0.0)
            e_rad_syn = float(np.sum(de_rad * syn_frac))
            e_rad_ic = float(np.sum(de_rad * ic_frac))
        else:
            pos = b_tot > 0.0
            b_safe = np.where(pos, b_tot, 1.0)
            e_rad_syn = float(np.sum(de_rad * np.where(pos, b_syn / b_safe, 0.0)))
            e_rad_ic = float(np.sum(de_rad * np.where(pos, b_ic / b_safe, 0.0)))
    elif b_syn_scalar > 0.0:
        e_rad_syn = float(np.sum(de_rad))
        e_rad_ic = 0.0
    else:
        e_rad_syn = 0.0
        e_rad_ic = 0.0

    return {
        "pkt_e_erg": e_new,
        "e_tot_erg": float(np.sum(n_in * e_new)),
        "e_rad_syn_erg": e_rad_syn,
        "e_rad_ic_erg": e_rad_ic,
        "e_ad_work_erg": e_ad_work,
    }


def continuous_injection_cooled_bins(
    cohort_edges_erg: FloatArray,
    de_inj_erg: float,
    e_min_erg: float,
    e_max_erg: float,
    index: float,
    r_old_cm: float,
    r_new_cm: float,
    b_gauss: float,
    dt_s: float,
    *,
    ln_e_ic_grid: FloatArray | None = None,
    b_ic_grid: FloatArray | None = None,
) -> dict[str, FloatArray | float]:
    """Conservative continuous-injection cooled electron cohort over a step `dt_s`.

    Integrates continuous power-law injection `Q(E) = (de_inj_erg / dt_s) n0_1 E^(-index)`
    over `[e_min_erg, e_max_erg]` across cooling age `s in [0, dt_s]` using exact
    support-aligned injection packets (`power_law_injection_packets`), composite
    log-age Gauss-Legendre quadrature resolving fast-cooling tails (`t_cool << dt_s`)
    all the way up to `e_max_erg`, and the exact closed-form simultaneous adiabatic +
    quadratic radiative cooling characteristic with 2-stage midpoint Klein-Nishina IC
    evaluation (radiative cooling restricted to `E >= m_e c^2`, matching SED kernels).

    Guarantees exact zero-loss limit (`B = 0`, zero IC over the full support, `r_old == r_new`)
    and conserves both particle number (`sum(pkt_n) + n_out == N_exact`) and total energy
    (`e_tot + e_rad_syn + e_rad_ic + e_ad_work + e_out == de_inj_erg`) to machine
    precision across all regimes.
    """
    edges = np.asarray(cohort_edges_erg, dtype=np.float64)
    if edges.ndim != 1 or edges.size < 5 or np.any(np.diff(edges) <= 0.0) or edges[0] <= 0.0:
        raise ValueError("cohort_edges_erg must be strictly increasing positive 1D array.")
    de_inj = float(de_inj_erg)
    if not math.isfinite(de_inj) or de_inj < 0.0:
        raise ValueError("de_inj_erg must be finite and non-negative.")
    ic_table = _validate_ic_table(ln_e_ic_grid, b_ic_grid)
    r0 = _positive_scalar("r_old_cm", r_old_cm)
    r1 = _positive_scalar("r_new_cm", r_new_cm)
    dt = _positive_scalar("dt_s", dt_s)
    b_val = float(b_gauss)
    if not math.isfinite(b_val) or b_val < 0.0:
        raise ValueError("b_gauss must be finite and non-negative.")

    centers = np.sqrt(edges[:-1] * edges[1:])
    if de_inj == 0.0:
        return {
            "pkt_e_erg": centers.copy(),
            "pkt_n": np.zeros_like(centers),
            "e_tot_erg": 0.0,
            "e_rad_syn_erg": 0.0,
            "e_rad_ic_erg": 0.0,
            "e_ad_work_erg": 0.0,
            "n_below_grid": 0.0,
            "e_below_grid_erg": 0.0,
            "n_above_grid": 0.0,
            "e_above_grid_erg": 0.0,
        }

    # Exact support-aligned power-law injection discretization on [e_min_erg, e_max_erg]
    # scales directly with cohort_edges_erg resolution -> zero support-boundary bias!
    n_inj_bins = max(32, edges.size - 1)
    e_inj, n_inj, _ = power_law_injection_packets(
        e_min_erg, e_max_erg, index, n_inj_bins, total_energy_erg=de_inj
    )

    # Evaluate radiative cooling rates across the ENTIRE injection support (not just e_max!)
    # including particles compressed upward across E = m_e c^2 during the step.
    e_ad_max = e_inj * (r0 / r1) if r1 < r0 else e_inj
    rel_inj = (e_inj > M_E_C2_ERG) | ((r1 < r0) & ((e_inj == M_E_C2_ERG) | (e_ad_max > M_E_C2_ERG)))
    b_syn_scalar = SYN_COEFF_PER_G2 * b_val * b_val
    b_syn_inj = np.where(rel_inj, b_syn_scalar, 0.0)
    if ic_table is not None:
        ln_ic, b_ic_arr = ic_table
        b_ic_inj = np.where(
            rel_inj, np.interp(np.log(np.maximum(e_inj, M_E_C2_ERG)), ln_ic, b_ic_arr), 0.0
        )
    else:
        ln_ic, b_ic_arr = None, None
        b_ic_inj = np.zeros_like(e_inj)
    rate_max = float(np.max(np.maximum(e_inj, e_ad_max) * (b_syn_inj + b_ic_inj)))

    # Exact analytical zero-loss limit (zero radiative cooling across full support & fixed radius)
    if rate_max == 0.0 and r0 == r1:
        e_mean, counts, n_lo, e_lo, n_hi, e_hi = _coalesce_packets_bin_mean(e_inj, n_inj, edges)
        return {
            "pkt_e_erg": e_mean,
            "pkt_n": counts,
            "e_tot_erg": float(np.sum(counts * e_mean)),
            "e_rad_syn_erg": 0.0,
            "e_rad_ic_erg": 0.0,
            "e_ad_work_erg": 0.0,
            "n_below_grid": n_lo,
            "e_below_grid_erg": e_lo,
            "n_above_grid": n_hi,
            "e_above_grid_erg": e_hi,
        }

    # Build composite cooling-age quadrature nodes (s_nodes, w_nodes) with sum(w_nodes) = 1.0
    # Particles injected at t = dt - s experience cooling age s in [0, dt] and radius ratio
    # (r0 / r1)^(s / dt).
    if rate_max > 0.0 and (dt * rate_max) > 0.5:
        t_min = 1.0 / rate_max
        s_start = min(0.05 * t_min, 0.25 * dt)
        # Geometric age shells with 2-pt Gauss-Legendre per shell (~2 nodes per energy bin)
        grid_step = float(np.median(edges[1:] / edges[:-1]))
        shell_ratio = max(1.18, min(1.35, grid_step))
        breaks = [0.0, s_start]
        cur = s_start
        while cur < dt:
            nxt = cur * shell_ratio
            if nxt >= 0.90 * dt:
                breaks.append(dt)
                break
            breaks.append(nxt)
            cur = nxt
        gl_x = np.array([-0.5773502691896257, 0.5773502691896257], dtype=np.float64)
        gl_w = np.array([1.0, 1.0], dtype=np.float64)
        s_list = []
        w_list = []
        for a_s, b_s in zip(breaks[:-1], breaks[1:]):
            mid = 0.5 * (a_s + b_s)
            half = 0.5 * (b_s - a_s)
            s_list.append(mid + half * gl_x)
            w_list.append((half / dt) * gl_w)
        s_nodes = np.concatenate(s_list)
        w_nodes = np.concatenate(w_list)
    else:
        # Slow cooling or pure adiabatic: 4-point Gauss-Legendre on [0, dt]
        gl4_x = np.array(
            [-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526],
            dtype=np.float64,
        )
        gl4_w = np.array(
            [0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538],
            dtype=np.float64,
        )
        s_nodes = 0.5 * dt * (1.0 + gl4_x)
        w_nodes = 0.5 * gl4_w

    # Exact closed-form simultaneous solution of dE/dt = -alpha E - b E^2 over cooling age s
    # with exact radiative shutoff whenever E reaches m_e c^2 (zero rest-energy radiation).
    s_col = s_nodes[:, None]
    ln_r_ratio = math.log(r1 / r0)
    x_ad = ln_r_ratio * (s_col / dt)  # shape (n_tau, 1)

    e0_mat = e_inj[None, :]
    n_mat = w_nodes[:, None] * n_inj[None, :]
    rel_mat = rel_inj[None, :]
    b_syn = b_syn_inj[None, :]

    if ln_ic is not None and b_ic_arr is not None:
        # 2-stage midpoint KN evaluation at half cooling age (restricted to E > m_e c^2)
        b_ic_1 = b_ic_inj[None, :]
        e_mid, _, _ = _simultaneous_ad_rad_step(e0_mat, 0.5 * x_ad, 0.5 * s_col, b_syn + b_ic_1)
        b_ic = np.where(
            rel_mat, np.interp(np.log(np.maximum(e_mid, M_E_C2_ERG)), ln_ic, b_ic_arr), 0.0
        )
    else:
        b_ic = 0.0

    b_tot = b_syn + b_ic
    e_fin, w_ad_p, e_rad_p = _simultaneous_ad_rad_step(e0_mat, x_ad, s_col, b_tot)
    e_ad_work = float(np.sum(n_mat * w_ad_p))
    de_rad = n_mat * e_rad_p

    if ln_ic is not None and b_ic_arr is not None:
        e_lo_g = np.minimum(e0_mat, e_fin)
        e_hi_g = np.maximum(e0_mat, e_fin)
        if bool(np.any(e_hi_g > 1.2 * e_lo_g)):
            e_c_g = 0.5 * (e_lo_g + e_hi_g)
            e_h_g = 0.2886751345948129 * (e_hi_g - e_lo_g)
            b_ic_g1 = np.interp(np.log(np.maximum(e_c_g - e_h_g, 1.0e-300)), ln_ic, b_ic_arr)
            b_ic_g2 = np.interp(np.log(np.maximum(e_c_g + e_h_g, 1.0e-300)), ln_ic, b_ic_arr)
            bt_1 = b_syn + b_ic_g1
            bt_2 = b_syn + b_ic_g2
            ic_f1 = np.where(bt_1 > 0.0, b_ic_g1 / np.where(bt_1 > 0.0, bt_1, 1.0), 0.0)
            ic_f2 = np.where(bt_2 > 0.0, b_ic_g2 / np.where(bt_2 > 0.0, bt_2, 1.0), 0.0)
            ic_frac = 0.5 * (ic_f1 + ic_f2)
            syn_frac = np.where((bt_1 > 0.0) | (bt_2 > 0.0), 1.0 - ic_frac, 0.0)
            e_rad_syn = float(np.sum(de_rad * syn_frac))
            e_rad_ic = float(np.sum(de_rad * ic_frac))
        else:
            pos = b_tot > 0.0
            b_safe = np.where(pos, b_tot, 1.0)
            e_rad_syn = float(np.sum(de_rad * np.where(pos, b_syn / b_safe, 0.0)))
            e_rad_ic = float(np.sum(de_rad * np.where(pos, b_ic / b_safe, 0.0)))
    elif b_syn_scalar > 0.0:
        e_rad_syn = float(np.sum(de_rad))
        e_rad_ic = 0.0
    else:
        e_rad_syn = 0.0
        e_rad_ic = 0.0

    e_mean, counts, n_lo, e_lo, n_hi, e_hi = _coalesce_packets_bin_mean(
        e_fin.ravel(), n_mat.ravel(), edges
    )
    e_tot_post = float(np.sum(counts * e_mean))
    return {
        "pkt_e_erg": e_mean,
        "pkt_n": counts,
        "e_tot_erg": e_tot_post,
        "e_rad_syn_erg": float(e_rad_syn),
        "e_rad_ic_erg": float(e_rad_ic),
        "e_ad_work_erg": float(e_ad_work),
        "n_below_grid": n_lo,
        "e_below_grid_erg": e_lo,
        "n_above_grid": n_hi,
        "e_above_grid_erg": e_hi,
    }


def project_packets_to_bins(
    pkt_e_erg: FloatArray,
    pkt_n: FloatArray,
    e_edges_erg: FloatArray,
) -> tuple[FloatArray, float, float]:
    """Conservatively project Lagrangian packets onto uniformly log-spaced bins `e_edges_erg`.

    Uses exact linear-in-energy splitting between adjacent bin geometric centers
    so both particle number and total energy are preserved identically for all
    packets within `[centers[0], centers[-1]]`. Particles outside `[edges[0], edges[-1]]`
    are explicitly reported in `(n_out_of_range, e_out_of_range_erg)` and never clamped.

    Returns `(n_bin, n_out_of_range, e_out_of_range_erg)`.
    """
    edges = np.asarray(e_edges_erg, dtype=np.float64)
    e_in = np.asarray(pkt_e_erg, dtype=np.float64)
    n_in = np.asarray(pkt_n, dtype=np.float64)
    if edges.ndim != 1 or edges.size < 5 or np.any(np.diff(edges) <= 0.0) or edges[0] <= 0.0:
        raise ValueError("e_edges_erg must be a strictly increasing positive 1D array.")
    ln_edges = np.log(edges)
    dln_arr = np.diff(ln_edges)
    dln_e = float(dln_arr[0])
    if not np.allclose(dln_arr, dln_e, rtol=1.0e-6, atol=0.0):
        raise ValueError("e_edges_erg must be uniformly spaced in log(E).")
    if e_in.ndim != 1 or n_in.shape != e_in.shape:
        raise ValueError("pkt_e_erg and pkt_n must be matching 1D arrays.")
    n_b = edges.size - 1
    counts = np.zeros(n_b, dtype=np.float64)
    if e_in.size == 0:
        return counts, 0.0, 0.0
    if np.any(~np.isfinite(e_in)) or np.any(e_in <= 0.0):
        raise ValueError("pkt_e_erg must be finite and strictly positive.")
    if np.any(~np.isfinite(n_in)) or np.any(n_in < 0.0):
        raise ValueError("pkt_n must be finite and non-negative.")

    centers = np.sqrt(edges[:-1] * edges[1:])
    ln_c0 = float(ln_edges[0] + 0.5 * dln_e)

    active = n_in > 0.0
    e_act = e_in[active]
    n_act = n_in[active]
    n_out = 0.0
    e_out = 0.0

    below = e_act < float(centers[0])
    if np.any(below):
        in_e0 = below & (e_act >= float(edges[0]))
        if np.any(in_e0):
            counts[0] += float(np.sum(n_act[in_e0]))
            e_out += float(np.sum(n_act[in_e0] * (e_act[in_e0] - float(centers[0]))))
        out_lo = e_act < float(edges[0])
        if np.any(out_lo):
            n_out += float(np.sum(n_act[out_lo]))
            e_out += float(np.sum(n_act[out_lo] * e_act[out_lo]))

    above = e_act >= float(centers[-1])
    if np.any(above):
        in_hi = above & (e_act <= float(edges[-1]))
        if np.any(in_hi):
            counts[-1] += float(np.sum(n_act[in_hi]))
            e_out += float(np.sum(n_act[in_hi] * (e_act[in_hi] - float(centers[-1]))))
        out_hi = e_act > float(edges[-1])
        if np.any(out_hi):
            n_out += float(np.sum(n_act[out_hi]))
            e_out += float(np.sum(n_act[out_hi] * e_act[out_hi]))

    mid = (~below) & (~above)
    if np.any(mid):
        e_m = e_act[mid]
        n_m = n_act[mid]
        pos = (np.log(e_m) - ln_c0) / dln_e
        j = np.clip(np.floor(pos).astype(np.int64), 0, n_b - 2)
        e_lo_j = centers[j]
        e_hi_j = centers[j + 1]
        w_hi = np.clip((e_m - e_lo_j) / (e_hi_j - e_lo_j), 0.0, 1.0)
        np.add.at(counts, j, n_m * (1.0 - w_hi))
        np.add.at(counts, j + 1, n_m * w_hi)

    return counts, float(n_out), float(e_out)


def bubble_broadband_sed(
    e_edges_erg: FloatArray,
    n_bin: FloatArray,
    b_gauss: float,
    nu_grid_hz: ArrayLike,
    *,
    t_rad_k: float = 2.7255,
    energy_density_erg_cm3: float | None = None,
    synchrotron_kernel: str = "isotropic",
    n_eps: int = 96,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Compute broadband synchrotron + CMB inverse-Compton `nu L_nu` (`erg s^-1`).

    Reuses `astrolab.leptonic_radiation.synchrotron_kernel_isotropic` and
    `ic_photon_kernel`. Also supports `synchrotron_kernel="monochromatic"` (delta
    approximation at `nu_crit(E, B)` matching Gelfand+2009 Eq. 20). Both kernels
    restrict radiative emission to relativistic electrons (`E >= m_e c^2`, where
    `E` denotes total relativistic electron energy).

    Returns `(nu_lnu_syn, nu_lnu_ic, nu_lnu_tot)` on `nu_grid_hz`.
    """
    edges = np.asarray(e_edges_erg, dtype=np.float64)
    counts = np.asarray(n_bin, dtype=np.float64)
    nu = np.asarray(nu_grid_hz, dtype=np.float64)
    if edges.ndim != 1 or edges.size < 2 or np.any(~np.isfinite(edges)) or edges[0] <= 0.0:
        raise ValueError("e_edges_erg must be a positive finite 1D array.")
    if counts.shape != (edges.size - 1,):
        raise ValueError("n_bin shape must equal len(e_edges_erg) - 1.")
    if np.any(~np.isfinite(counts)) or np.any(counts < 0.0):
        raise ValueError("n_bin must be finite and non-negative.")
    if (
        nu.ndim != 1
        or nu.size < 2
        or np.any(~np.isfinite(nu))
        or np.any(nu <= 0.0)
        or np.any(np.diff(nu) <= 0.0)
    ):
        raise ValueError("nu_grid_hz must be a strictly increasing positive finite 1D array.")
    b_val = _positive_scalar("b_gauss", b_gauss)
    t_k = _positive_scalar("t_rad_k", t_rad_k)

    centers = np.sqrt(edges[:-1] * edges[1:])
    e_gamma = H_PLANCK_ERG_S * nu
    rel = (centers >= M_E_C2_ERG) & (counts > 0.0)

    # 1. Synchrotron luminosity nu L_nu (erg s^-1)
    if synchrotron_kernel == "isotropic":
        nu_lnu_syn = np.zeros_like(nu)
        if np.any(rel):
            # synchrotron_kernel_isotropic: dN_gamma / (dt dE_gamma) in s^-1 erg^-1 per electron
            r_syn_mat = lr.synchrotron_kernel_isotropic(e_gamma, centers[rel], b_val)
            nu_lnu_syn = (e_gamma * e_gamma) * (r_syn_mat @ counts[rel])
    elif synchrotron_kernel == "monochromatic":
        # Conservative monochromatic bin projection restricted to relativistic bins (E >= m_e c^2)
        nu_edges = NU_CRIT_PREF * b_val * (edges * edges)
        dln_nu_bin = np.log(nu_edges[1:] / nu_edges[:-1])
        rel_counts = np.where(rel, counts, 0.0)
        bin_power = rel_counts * SYN_COEFF_PER_G2 * (b_val * b_val) * (centers * centers)
        nu_lnu_bin = bin_power / dln_nu_bin
        idx = np.searchsorted(nu_edges, nu, side="right") - 1
        in_band = (idx >= 0) & (idx < centers.size)
        nu_lnu_syn = np.zeros_like(nu)
        nu_lnu_syn[in_band] = nu_lnu_bin[idx[in_band]]
    else:
        raise ValueError(
            f"Unknown synchrotron_kernel {synchrotron_kernel!r}; "
            "expected 'isotropic' or 'monochromatic'."
        )

    # 2. Inverse-Compton luminosity nu L_nu (erg s^-1) on thermal seed field
    nu_lnu_ic = np.zeros_like(nu)
    if np.any(rel):
        kbt = lr.K_B_ERG_K * t_k
        eps_grid = np.geomspace(1.0e-3 * kbt, 35.0 * kbt, n_eps)
        n_ph = lr.blackbody_photon_density(
            eps_grid, t_k, energy_density_erg_cm3=energy_density_erg_cm3
        )
        q_ic_mat = lr.ic_photon_kernel(e_gamma, centers[rel], eps_grid, n_ph)
        nu_lnu_ic = (e_gamma * e_gamma) * (q_ic_mat @ counts[rel])

    return nu_lnu_syn, nu_lnu_ic, nu_lnu_syn + nu_lnu_ic


def band_luminosity(
    nu_grid_hz: ArrayLike,
    nu_lnu_erg_s: ArrayLike,
    nu_min_hz: float,
    nu_max_hz: float,
) -> float:
    """Integrate broadband luminosity `int_{nu_min}^{nu_max} L_nu dnu = int (nu L_nu) d(ln nu)`."""
    nu = np.asarray(nu_grid_hz, dtype=np.float64)
    y = np.asarray(nu_lnu_erg_s, dtype=np.float64)
    if (
        nu.ndim != 1
        or nu.size < 2
        or np.any(~np.isfinite(nu))
        or np.any(nu <= 0.0)
        or np.any(np.diff(nu) <= 0.0)
    ):
        raise ValueError("nu_grid_hz must be a strictly increasing positive finite 1D array.")
    if y.shape != nu.shape or np.any(~np.isfinite(y)) or np.any(y < 0.0):
        raise ValueError("nu_lnu_erg_s must be finite, non-negative, and match nu_grid_hz.")
    lo = _positive_scalar("nu_min_hz", nu_min_hz)
    hi = _positive_scalar("nu_max_hz", nu_max_hz)
    if hi <= lo:
        raise ValueError("Require nu_max_hz > nu_min_hz.")
    sub_nu = np.geomspace(lo, hi, 64)
    sub_y = np.interp(np.log(sub_nu), np.log(nu), y, left=0.0, right=0.0)
    return float(np.trapezoid(sub_y, np.log(sub_nu)))


def power_law_spectral_index(
    nu_grid_hz: ArrayLike,
    nu_lnu_erg_s: ArrayLike,
    nu_samples_hz: ArrayLike,
) -> tuple[float, float]:
    """Fit `L_nu = A * nu^alpha` in log-log space at `nu_samples_hz`.

    Returns `(alpha, log10_A)` where photon index is `Gamma = 1 - alpha`.
    Returns `(nan, nan)` if sampled fluxes are non-positive.
    """
    nu = np.asarray(nu_grid_hz, dtype=np.float64)
    y = np.asarray(nu_lnu_erg_s, dtype=np.float64)
    s_nu = np.asarray(nu_samples_hz, dtype=np.float64)
    if (
        nu.ndim != 1
        or nu.size < 2
        or np.any(~np.isfinite(nu))
        or np.any(nu <= 0.0)
        or np.any(np.diff(nu) <= 0.0)
    ):
        raise ValueError("nu_grid_hz must be a strictly increasing positive finite 1D array.")
    if y.shape != nu.shape or np.any(~np.isfinite(y)) or np.any(y < 0.0):
        raise ValueError("nu_lnu_erg_s must be finite, non-negative, and match nu_grid_hz.")
    l_nu = np.interp(np.log(s_nu), np.log(nu), y / np.maximum(nu, 1e-300))
    if np.any(l_nu <= 0.0):
        return float("nan"), float("nan")
    slope, intercept = np.polyfit(np.log10(s_nu), np.log10(l_nu), 1)
    return float(slope), float(intercept)


def chevalier_minimum_energy(
    r_cm: float,
    nu_break_hz: float,
    l_nu_break_erg_s_hz: float,
    alpha_low: float = -0.3,
    alpha_high: float = -1.1,
) -> tuple[float, float]:
    """Exact Chevalier (2005) Eqs. (45-46) equipartition minimum-energy `(E_min, B_min)`.

    Uses CGS units:
        E_min = 1e7 * [1/(2 - p_1) + 1/(p_2 - 2)]^(4/7) * nu_b^(2/7) * R^(9/7) * L_{nu_b}^(4/7)
        B_min = sqrt((24 pi / 7) * E_min / V)
    where `p_i = 1 - 2 * alpha_i` are the electron power-law indices below and above the
    synchrotron break, strictly requiring `p_1 < 2 < p_2` (`alpha_low > -0.5 > alpha_high`).
    """
    r = _positive_scalar("r_cm", r_cm)
    nu_b = _positive_scalar("nu_break_hz", nu_break_hz)
    l_nb = _positive_scalar("l_nu_break_erg_s_hz", l_nu_break_erg_s_hz)
    a_lo = float(alpha_low)
    a_hi = float(alpha_high)
    if not (math.isfinite(a_lo) and math.isfinite(a_hi)):
        raise ValueError("Spectral indices alpha_low and alpha_high must be finite.")
    p1 = 1.0 - 2.0 * a_lo
    p2 = 1.0 - 2.0 * a_hi
    if not (p1 < 2.0 < p2):
        raise ValueError(
            f"Chevalier (2005) Eq. (46) requires p1 < 2 < p2 (alpha_low > -0.5 > alpha_high); "
            f"got p1={p1:.4f}, p2={p2:.4f}."
        )
    spec_fac = (1.0 / (2.0 - p1)) + (1.0 / (p2 - 2.0))
    e_min = (
        1.0e7
        * (spec_fac ** (4.0 / 7.0))
        * (nu_b ** (2.0 / 7.0))
        * (r ** (9.0 / 7.0))
        * (l_nb ** (4.0 / 7.0))
    )
    vol = (4.0 * math.pi / 3.0) * (r**3)
    # Equipartition minimum energy has E_B = (3/7) E_min => B_min^2 V / (8 pi) = (3/7) E_min
    b_min = math.sqrt((24.0 * math.pi / 7.0) * e_min / vol)
    return float(e_min), float(b_min)
