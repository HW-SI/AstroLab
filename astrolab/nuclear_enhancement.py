"""Nucleus-nucleus reaction cross-sections and hadronic nuclear enhancement factor.

Implements the Glauber / wounded-nucleon nuclear enhancement formalism of
Kafexhiu et al. (2014, Phys. Rev. D 90, 123014, Sec. IV, Eqs. 16-24) using the
Sihver et al. (1993) geometric reaction cross-section and high-energy logarithmic
cross-section growth `G(T_p)`.

Units:
    * Kinetic energy per nucleon `T_p` in GeV/nucleon.
    * Cross-sections in millibarns (mb), with `1 fm^2 = 10 mb`.
    * Projectile and target abundances `Y_p`, `Y_t` as dimensionless number ratios
      relative to protons / hydrogen (`Y_H = 1.0`).

Physical applicability:
    The Glauber wounded-nucleon enhancement factor scales inversely with the `pp`
    inelastic cross-section and diverges as `T_p -> T_p^th` (`~0.28 GeV/nucleon`),
    where subthreshold nucleus-nucleus pion production invalidates a multiplicative
    enhancement factor. Callers must choose an explicit low-energy policy when
    evaluating below `~1 GeV/nucleon`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

SIHVER_R0_FM: float = 1.36
"""Sihver et al. (1993) nuclear radius parameter `r_0` in fm (`pi r_0^2 ~ 58.11 mb`)."""

PROTON_GEOMETRIC_RADIUS_FM: float = 1.0
"""Effective proton geometric radius `r_p = 1.0 fm` (`sigma_R^pp = 10 pi ~ 31.416 mb`)."""

FM2_TO_MB: float = 10.0
"""Exact conversion factor `1 fm^2 = 10 mb`."""


@dataclass(frozen=True)
class NuclearEnhancementCoefficients:
    """Energy-independent nuclear enhancement decomposition `(eps_c, eps_1, eps_2)`.

    Corresponds to Kafexhiu et al. (2014) Eqs. (21)-(24):
    `epsilon(T_p) = eps_c + (eps_1 + eps_2) * (sigma_r_pp_mb * G(T_p) / sigma_inel(T_p))`.

    Attributes:
        eps_c: Model-independent nucleon-counting constant (Eq. 21).
        eps_1: Proton-nucleus single-heavy-species contribution (Eq. 22).
        eps_2: Nucleus-nucleus heavy-on-heavy contribution (Eq. 23).
        sigma_r_pp_mb: Reference proton geometric cross-section `pi r_p^2` in mb.
    """

    eps_c: float
    eps_1: float
    eps_2: float
    sigma_r_pp_mb: float


def _positive_array(name: str, value: ArrayLike) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must be finite and strictly positive.")
    return arr


def _non_negative_array(name: str, value: ArrayLike) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError(f"{name} must be finite and non-negative.")
    return arr


def sihver_reaction_cross_section(
    projectile_a: ArrayLike,
    target_a: ArrayLike,
    *,
    radius_fm: float = SIHVER_R0_FM,
) -> FloatArray:
    """Return Sihver et al. (1993) geometric reaction cross-section `sigma_R(A_p, A_t)` [mb].

    Implements Kafexhiu et al. (2014) Eq. (17):
    `sigma_R = pi * r_0^2 * [A_p^(1/3) + A_t^(1/3) - beta_0 * (A_p^(-1/3) + A_t^(-1/3))]^2`,
    with `beta_0 = 2.247 - 0.915 * (1 + A_t^(-1/3))` for `A_p == 1` (proton projectile)
    and `beta_0 = 1.581 - 0.876 * (A_p^(-1/3) + A_t^(-1/3))` for `A_p != 1`.

    Args:
        projectile_a: Projectile mass number(s) `A_p >= 1`.
        target_a: Target mass number(s) `A_t >= 1`.
        radius_fm: Nuclear radius parameter `r_0` in fm (default `1.36`).

    Returns:
        Geometric reaction cross-section in mb (broadcast shape of `projectile_a` and
        `target_a`).
    """
    r0 = float(radius_fm)
    if not np.isfinite(r0) or r0 <= 0.0:
        raise ValueError("radius_fm must be finite and strictly positive.")
    ap = _positive_array("projectile_a", projectile_a)
    at = _positive_array("target_a", target_a)
    if np.any(ap < 1.0) or np.any(at < 1.0):
        raise ValueError("Mass numbers projectile_a and target_a must be >= 1.")
    ap_b, at_b = np.broadcast_arrays(ap, at)

    ap_cbrt = np.cbrt(ap_b)
    at_cbrt = np.cbrt(at_b)
    inv_ap = 1.0 / ap_cbrt
    inv_at = 1.0 / at_cbrt

    is_proton = np.isclose(ap_b, 1.0, rtol=0.0, atol=1e-12)
    beta_0 = np.where(
        is_proton,
        2.247 - 0.915 * (1.0 + inv_at),
        1.581 - 0.876 * (inv_ap + inv_at),
    )
    sigma_r0_mb = np.pi * (r0 * r0) * FM2_TO_MB
    bracket = ap_cbrt + at_cbrt - beta_0 * (inv_ap + inv_at)
    return sigma_r0_mb * (bracket * bracket)


def wounded_nucleon_factor(
    projectile_a: ArrayLike,
    target_a: ArrayLike,
    sigma_pa_mb: ArrayLike,
    sigma_pb_mb: ArrayLike,
    sigma_ab_mb: ArrayLike,
) -> FloatArray:
    """Return Glauber wounded-nucleon count `w_AB = (A sigma_pB + B sigma_pA) / sigma_AB`.

    Implements Bialas et al. (1976) / Kafexhiu et al. (2014) Eq. (16).

    Args:
        projectile_a: Projectile mass number `A >= 1`.
        target_a: Target mass number `B >= 1`.
        sigma_pa_mb: Proton-projectile inelastic cross-section `sigma_{pA}` in mb.
        sigma_pb_mb: Proton-target inelastic cross-section `sigma_{pB}` in mb.
        sigma_ab_mb: Nucleus-nucleus inelastic cross-section `sigma_{AB}` in mb.

    Returns:
        Dimensionless wounded-nucleon number `w_AB`.
    """
    a = _positive_array("projectile_a", projectile_a)
    b = _positive_array("target_a", target_a)
    s_pa = _positive_array("sigma_pa_mb", sigma_pa_mb)
    s_pb = _positive_array("sigma_pb_mb", sigma_pb_mb)
    s_ab = _positive_array("sigma_ab_mb", sigma_ab_mb)
    return (a * s_pb + b * s_pa) / s_ab


def high_energy_nuclear_growth(
    tp_gev_per_n: ArrayLike,
    pp_inelastic_fn: Callable[[FloatArray], FloatArray],
    *,
    reference_energy_gev: float = 1.0e3,
) -> FloatArray:
    """Return high-energy nuclear cross-section growth factor `G(T_p)` (Eq. 19).

    Computes `G(T_p) = 1 + ln(max(1, sigma_inel(T_p) / sigma_inel(T_p^0)))`.

    Args:
        tp_gev_per_n: Projectile kinetic energy per nucleon in GeV/nucleon.
        pp_inelastic_fn: Callable returning `pp` inelastic cross-section in mb.
        reference_energy_gev: Onset energy `T_p^0` in GeV/nucleon (default `1000.0`).

    Returns:
        Dimensionless growth factor `G(T_p) >= 1`.
    """
    tp = _positive_array("tp_gev_per_n", tp_gev_per_n)
    t0 = float(reference_energy_gev)
    if not np.isfinite(t0) or t0 <= 0.0:
        raise ValueError("reference_energy_gev must be finite and strictly positive.")
    sig0 = float(np.asarray(pp_inelastic_fn(np.array([t0], dtype=np.float64)), dtype=np.float64)[0])
    if not np.isfinite(sig0) or sig0 <= 0.0:
        raise ValueError("pp_inelastic_fn must return a finite positive value at reference_energy.")
    sig = np.asarray(pp_inelastic_fn(tp), dtype=np.float64)
    if not np.all(np.isfinite(sig)) or np.any(sig < 0.0):
        raise ValueError("pp_inelastic_fn returned invalid cross-section values.")
    ratio = np.maximum(1.0, sig / sig0)
    return 1.0 + np.log(ratio)


def _validate_species_table(
    name: str,
    mass_numbers: ArrayLike,
    abundances: ArrayLike,
) -> tuple[FloatArray, FloatArray]:
    a = np.atleast_1d(_positive_array(f"{name}_a", mass_numbers))
    y = np.atleast_1d(_non_negative_array(f"{name}_abundance", abundances))
    if a.ndim != 1 or y.ndim != 1 or a.shape != y.shape:
        raise ValueError(f"{name}_a and {name}_abundance must be 1D arrays of equal length.")
    if np.any(a < 1.0):
        raise ValueError(f"{name}_a mass numbers must be >= 1.")
    h_mask = np.isclose(a, 1.0, rtol=0.0, atol=1e-12)
    if np.count_nonzero(h_mask) != 1 or not np.isclose(y[h_mask][0], 1.0, rtol=0.0, atol=1e-12):
        raise ValueError(
            f"{name} table must include exactly one hydrogen/proton entry (A=1) with abundance 1.0."
        )
    return a, y


def nuclear_enhancement_coefficients(
    projectile_a: ArrayLike,
    projectile_abundance: ArrayLike,
    target_a: ArrayLike,
    target_abundance: ArrayLike,
    *,
    reaction_xs_fn: Callable[[FloatArray, FloatArray], FloatArray] | None = None,
    proton_radius_fm: float = PROTON_GEOMETRIC_RADIUS_FM,
) -> NuclearEnhancementCoefficients:
    """Compute energy-independent nuclear enhancement coefficients `(eps_c, eps_1, eps_2)`.

    Implements Kafexhiu et al. (2014) Eqs. (21)-(23). Both projectile and target tables
    must contain `A = 1` with abundance `1.0` (number ratios relative to `H`).

    Args:
        projectile_a: 1D array of projectile mass numbers (including `A = 1`).
        projectile_abundance: 1D array of projectile number ratios `Y_p^i = (n_i / n_p)`.
        target_a: 1D array of target mass numbers (including `A = 1`).
        target_abundance: 1D array of target number ratios `Y_t^j = (n_j / n_H)`.
        reaction_xs_fn: Callable `(A_p, A_t) -> sigma_R [mb]` (default: Sihver 1993).
        proton_radius_fm: Effective proton geometric radius `r_p` in fm (default `1.0`).

    Returns:
        `NuclearEnhancementCoefficients(eps_c, eps_1, eps_2, sigma_r_pp_mb)`.
    """
    rp = float(proton_radius_fm)
    if not np.isfinite(rp) or rp <= 0.0:
        raise ValueError("proton_radius_fm must be finite and strictly positive.")
    sigma_r_pp = float(np.pi * (rp * rp) * FM2_TO_MB)
    xs_fn = sihver_reaction_cross_section if reaction_xs_fn is None else reaction_xs_fn

    ap, yp = _validate_species_table("projectile", projectile_a, projectile_abundance)
    at, yt = _validate_species_table("target", target_a, target_abundance)

    heavy_p = ~np.isclose(ap, 1.0, rtol=0.0, atol=1e-12)
    heavy_t = ~np.isclose(at, 1.0, rtol=0.0, atol=1e-12)
    ap_h, yp_h = ap[heavy_p], yp[heavy_p]
    at_h, yt_h = at[heavy_t], yt[heavy_t]

    eps_c = 1.0 + 0.5 * float(np.sum(ap_h * yp_h)) + 0.5 * float(np.sum(at_h * yt_h))

    sig_p_proj = (
        np.asarray(xs_fn(np.ones_like(ap_h), ap_h), dtype=np.float64)
        if ap_h.size > 0
        else np.empty(0, dtype=np.float64)
    )
    sig_p_targ = (
        np.asarray(xs_fn(np.ones_like(at_h), at_h), dtype=np.float64)
        if at_h.size > 0
        else np.empty(0, dtype=np.float64)
    )

    eps_1 = 0.5 * float(np.sum(yp_h * sig_p_proj / sigma_r_pp)) + 0.5 * float(
        np.sum(yt_h * sig_p_targ / sigma_r_pp)
    )

    if ap_h.size > 0 and at_h.size > 0:
        term = (ap_h[:, None] * sig_p_targ[None, :] + at_h[None, :] * sig_p_proj[:, None]) / (
            2.0 * sigma_r_pp
        )
        eps_2 = float(np.sum((yp_h[:, None] * yt_h[None, :]) * term))
    else:
        eps_2 = 0.0

    return NuclearEnhancementCoefficients(
        eps_c=eps_c,
        eps_1=eps_1,
        eps_2=eps_2,
        sigma_r_pp_mb=sigma_r_pp,
    )


def nuclear_enhancement_factor(
    tp_gev_per_n: ArrayLike,
    coefficients: NuclearEnhancementCoefficients,
    pp_inelastic_fn: Callable[[FloatArray], FloatArray],
    *,
    reference_energy_gev: float = 1.0e3,
    include_growth: bool = True,
    min_valid_energy_gev: float | None = 1.0,
    low_energy_policy: str = "raise",
) -> FloatArray:
    """Evaluate nuclear enhancement factor `epsilon(T_p)` via Eq. (24).

    Computes `epsilon(T_p) = eps_c + (eps_1 + eps_2) * sigma_R^pp * G(T_p) / sigma_inel(T_p)`.

    By default (`low_energy_policy="raise"`, `min_valid_energy_gev=1.0`), raises `ValueError`
    for `T_p < 1 GeV/nucleon` so callers cannot silently integrate the non-integrable
    `(T_p - T_p^th)^(-3)` Glauber breakdown near threshold.

    Args:
        tp_gev_per_n: Kinetic energy per nucleon in GeV/nucleon.
        coefficients: Decomposed coefficients from `nuclear_enhancement_coefficients`.
        pp_inelastic_fn: Callable returning `pp` inelastic cross-section in mb.
        reference_energy_gev: High-energy growth onset `T_p^0` in GeV/nucleon.
        include_growth: If `True` (default), include `G(T_p)` from Eq. (19); if `False`,
            set `G(T_p) = 1`.
        min_valid_energy_gev: Lower energy bound in GeV/nucleon enforced by
            `low_energy_policy` (default `1.0` GeV/nucleon; required when
            `low_energy_policy` is `"raise"` or `"clamp"`).
        low_energy_policy: Handling of energies below `min_valid_energy_gev`:
            - `"raise"` (default): Raise `ValueError` if any `tp_gev_per_n < min_valid_energy_gev`.
            - `"raw"`: Evaluate Eq. (24) directly down to `T_p > T_p^th` (for diagnosing the
              low-energy divergence; raises `ValueError` if `sigma_inel <= 0`).
            - `"clamp"`: Evaluate `epsilon(max(T_p, min_valid_energy_gev))` explicitly
              (sensitivity/regularization helper; not an official formula of the paper).

    Returns:
        Dimensionless nuclear enhancement factor `epsilon(T_p)` (same shape as `tp_gev_per_n`).
    """
    if low_energy_policy not in ("raw", "raise", "clamp"):
        raise ValueError("low_energy_policy must be 'raw', 'raise', or 'clamp'.")
    tp_in = _positive_array("tp_gev_per_n", tp_gev_per_n)
    tp_eval = tp_in

    if low_energy_policy in ("raise", "clamp"):
        if (
            min_valid_energy_gev is None
            or not np.isfinite(min_valid_energy_gev)
            or min_valid_energy_gev <= 0.0
        ):
            raise ValueError(
                "min_valid_energy_gev must be a finite positive float when "
                f"low_energy_policy={low_energy_policy!r}."
            )
        if low_energy_policy == "raise" and np.any(tp_in < min_valid_energy_gev):
            raise ValueError(
                f"tp_gev_per_n contains values below min_valid_energy_gev={min_valid_energy_gev}."
            )
        if low_energy_policy == "clamp":
            tp_eval = np.maximum(tp_in, float(min_valid_energy_gev))

    sig_inel = np.asarray(pp_inelastic_fn(tp_eval), dtype=np.float64)
    if not np.all(np.isfinite(sig_inel)) or np.any(sig_inel <= 0.0):
        raise ValueError(
            "pp_inelastic_fn returned non-positive or non-finite cross-section; "
            "nuclear enhancement factor is undefined at or below the pp threshold."
        )

    if include_growth:
        g_factor = high_energy_nuclear_growth(
            tp_eval, pp_inelastic_fn, reference_energy_gev=reference_energy_gev
        )
    else:
        g_factor = np.ones_like(tp_eval, dtype=np.float64)

    return coefficients.eps_c + (coefficients.eps_1 + coefficients.eps_2) * (
        coefficients.sigma_r_pp_mb * g_factor / sig_inel
    )


def nuclear_enhancement_direct_sum(
    tp_gev_per_n: ArrayLike,
    projectile_a: ArrayLike,
    projectile_abundance: ArrayLike,
    target_a: ArrayLike,
    target_abundance: ArrayLike,
    pp_inelastic_fn: Callable[[FloatArray], FloatArray],
    *,
    reaction_xs_fn: Callable[[FloatArray, FloatArray], FloatArray] | None = None,
    reference_energy_gev: float = 1.0e3,
    include_growth: bool = True,
) -> FloatArray:
    """Evaluate nuclear enhancement factor directly via the double sum Eq. (20).

    Useful for exact closure tests against the fast decomposed Eq. (24) formula and for
    future extensions with energy-dependent abundances or energy-dependent `p-A`
    cross-sections.

    Args:
        tp_gev_per_n: Kinetic energy per nucleon in GeV/nucleon.
        projectile_a: 1D projectile mass numbers (including `A = 1`).
        projectile_abundance: 1D projectile number ratios `Y_p^i`.
        target_a: 1D target mass numbers (including `A = 1`).
        target_abundance: 1D target number ratios `Y_t^j`.
        pp_inelastic_fn: Callable returning `pp` inelastic cross-section in mb.
        reaction_xs_fn: Callable `(A_p, A_t) -> sigma_R [mb]` (default: Sihver 1993).
        reference_energy_gev: Growth onset `T_p^0` in GeV/nucleon (default `1000.0`).
        include_growth: Whether to multiply `p-A` reaction cross-sections by `G(T_p)`.

    Returns:
        Dimensionless nuclear enhancement factor `epsilon(T_p)` (same shape as `tp_gev_per_n`).
    """
    xs_fn = sihver_reaction_cross_section if reaction_xs_fn is None else reaction_xs_fn
    ap, yp = _validate_species_table("projectile", projectile_a, projectile_abundance)
    at, yt = _validate_species_table("target", target_a, target_abundance)

    tp_in = _positive_array("tp_gev_per_n", tp_gev_per_n)
    orig_shape = tp_in.shape
    tp = np.atleast_1d(tp_in).ravel()

    sig_pp = np.asarray(pp_inelastic_fn(tp), dtype=np.float64)
    if not np.all(np.isfinite(sig_pp)) or np.any(sig_pp <= 0.0):
        raise ValueError(
            "pp_inelastic_fn must be strictly positive and finite at all tp_gev_per_n."
        )
    g_val = (
        high_energy_nuclear_growth(tp, pp_inelastic_fn, reference_energy_gev=reference_energy_gev)
        if include_growth
        else np.ones_like(tp, dtype=np.float64)
    )

    # Precompute sigma(p, A, T_p) for every projectile and target species
    def _sigma_p_species(a_arr: FloatArray) -> FloatArray:
        out = np.empty((a_arr.size, tp.size), dtype=np.float64)
        for idx, a_val in enumerate(a_arr):
            if np.isclose(a_val, 1.0, rtol=0.0, atol=1e-12):
                out[idx] = sig_pp
            else:
                s_r = float(
                    np.asarray(
                        xs_fn(
                            np.array([1.0], dtype=np.float64), np.array([a_val], dtype=np.float64)
                        ),
                        dtype=np.float64,
                    )[0]
                )
                out[idx] = s_r * g_val
        return out

    sig_p_proj = _sigma_p_species(ap)  # (P, N_T)
    sig_p_targ = _sigma_p_species(at)  # (T, N_T)

    total = np.zeros_like(tp, dtype=np.float64)
    for i in range(ap.size):
        for j in range(at.size):
            weight = yp[i] * yt[j]
            total += weight * (ap[i] * sig_p_targ[j] + at[j] * sig_p_proj[i]) / (2.0 * sig_pp)
    return total.reshape(orig_shape)
