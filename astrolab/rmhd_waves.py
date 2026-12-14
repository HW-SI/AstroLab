"""Wave solutions, dispersion/causality audits, and PDE evolution solvers for one-form RMHD.

Clean-room Apache-2.0 wave-level layer of the BDNK-completed one-form resistive
RMHD formulation of Lier, Jain, Armas & Porth (2025, Phys. Rev. D 112, 083059,
arXiv:2501.04638), built on :mod:`astrolab.rmhd_constitutive` (tensors, state
conversion) and :mod:`astrolab.fv_schemes` (Koren/HLL, Tóth flux-CT, ARS(2,2,2)).

Conventions
-----------
Minkowski signature ``(-, +, +, +)``, Heaviside-Lorentz units with ``c = 1``
(``p_mag = b^2 / 2``), spatial four-velocity ``u^i``, comoving field ``b^i``, and
lab field ``B^i = J^{ti}``. Lengths and times are in arbitrary code units with
``c = 1``; ``r`` (resistivity) and ``tau`` (BDNK relaxation time) share the time
unit.

Contents
--------
- Exact rest-frame telegraph modes/amplitudes (overdamped, critical
  ``4 r tau k^2 = 1``, oscillatory) and exact Lorentz-boosted 1D and
  rotated-boosted 2D analytic one-form telegraph waves.
- Finite-``kappa`` Alfvén cubic roots, repaired Appendix B Eq. (B9)
  magnetosonic wavefront cubic (``chi = rho``) vs. printed typo (``chi = 1``),
  and an independent 6-variable generalized-eigenproblem causality audit.
- Reusable second-order finite-volume evolution solvers:
  :func:`evolve_telegraph_1d`, :func:`evolve_telegraph_2d_fct`,
  :func:`evolve_brio_wu_ideal`, :func:`evolve_brio_wu_oneform`, and
  :func:`evolve_brio_wu_imex`.

References
----------
- Lier, Jain, Armas & Porth (2025), Phys. Rev. D 112, 083059 (arXiv:2501.04638)
- Brio & Wu (1988), J. Comput. Phys. 75, 400 (shock-tube initial data)
- Komissarov (2007), MNRAS 382, 995; Palenzuela et al. (2009), MNRAS 394, 1727
  (Maxwell-Ohm resistive RMHD with implicit-explicit Runge-Kutta)
- Tóth (2000), J. Comput. Phys. 161, 605 (cell-centered flux-CT)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigvals

from astrolab.fv_schemes import (
    ARS222_DELTA,
    ARS222_GAMMA,
    corner_div_b,
    hll_flux,
    koren_reconstruct_1d,
    toth_fct_corner_emf,
    toth_fct_update_b,
)
from astrolab.rmhd_constitutive import (
    _require_finite_array,
    _require_finite_scalar,
    _require_gamma_hat,
    _require_nonnegative_scalar,
    _require_positive_scalar,
    conserved_to_primitive_3dui,
    magnetic_source_matrix,
    one_form_current,
    solve_magnetic_time_derivative,
)

__all__ = [
    "WavefrontAuditResult",
    "telegraph_modes",
    "telegraph_amplitude",
    "boosted_telegraph_1d",
    "rotated_boosted_telegraph_2d",
    "alfven_dispersion_roots",
    "magnetosonic_front_speeds",
    "linearized_front_eigenvalues",
    "brio_wu_initial_state",
    "evolve_telegraph_1d",
    "evolve_telegraph_2d_fct",
    "evolve_brio_wu_ideal",
    "evolve_brio_wu_oneform",
    "evolve_brio_wu_imex",
]


@dataclass(frozen=True)
class WavefrontAuditResult:
    """Linearized characteristic wavefront speeds and causality flags."""

    c_s: float
    v_a: float
    c_tel: float
    w_alfven: float
    w_ms_roots: np.ndarray  # sorted non-negative real front speeds (NaN if complex)
    max_speed: float
    is_real: bool
    is_causal: bool


def _require_cos_theta(cos_theta: float) -> float:
    ct = float(cos_theta)
    if not np.isfinite(ct) or abs(ct) > 1.0:
        raise ValueError("cos_theta must be finite and satisfy |cos_theta| <= 1.")
    return ct


def _sinhc(x: np.ndarray) -> np.ndarray:
    """Cancellation-free sinh(x) / x across small and moderate arguments."""
    ax = np.abs(x)
    x2 = x * x
    small = 1.0 + x2 * (1.0 / 6.0 + x2 * (1.0 / 120.0 + x2 / 5040.0))
    safe = np.where(ax >= 1.0e-3, x, 1.0)
    return np.where(ax >= 1.0e-3, np.sinh(safe) / safe, small)


def telegraph_modes(k: float, r: float, tau: float) -> tuple[complex, complex]:
    """Exact rest-frame telegraph eigenvalues s_+/- of tau s^2 + s + r k^2 = 0.

    Uses the cancellation-free form ``s_+ = -2 r k^2 / (1 + sqrt(1 - 4 r tau k^2))``
    in the overdamped regime so the slow diffusive limit ``s_+ -> -r k^2`` is
    accurate down to arbitrarily small ``k``, and returns exact real repeated
    roots at the critical boundary ``|1 - 4 r tau k^2| <= 1e-12``.
    """
    k_val = _require_finite_scalar(k, "k")
    r_val = _require_nonnegative_scalar(r, "r")
    tau_val = _require_positive_scalar(tau, "tau")

    disc = 1.0 - 4.0 * r_val * tau_val * (k_val * k_val)
    if abs(disc) <= 1.0e-12:
        root = complex(-0.5 / tau_val, 0.0)
        return root, root
    if disc > 0.0:
        rt = float(np.sqrt(disc))
        s_fast = complex((-1.0 - rt) / (2.0 * tau_val), 0.0)
        s_slow = complex((-2.0 * r_val * k_val * k_val) / (1.0 + rt), 0.0)
        return s_slow, s_fast
    theta = float(np.sqrt(-disc)) / (2.0 * tau_val)
    real_part = -0.5 / tau_val
    return complex(real_part, theta), complex(real_part, -theta)


def telegraph_amplitude(
    t: float | np.ndarray,
    k: float,
    r: float,
    tau: float,
    f0: float = 1.0,
    g0: float = 0.0,
) -> float | np.ndarray:
    """Exact real rest-frame solution f(t) of tau f'' + f' + r k^2 f = 0.

    Smoothly and accurately handles overdamped (4 r tau k^2 < 1), near-critical
    and repeated critical roots (4 r tau k^2 = 1), and oscillatory (4 r tau k^2 > 1)
    regimes without catastrophic cancellation.
    """
    t_arr = _require_finite_array(np.asarray(t, dtype=float), "t")
    is_scalar = t_arr.ndim == 0
    f0_v = _require_finite_scalar(f0, "f0")
    g0_v = _require_finite_scalar(g0, "g0")
    r_val = _require_nonnegative_scalar(r, "r")
    tau_val = _require_positive_scalar(tau, "tau")
    k_val = _require_finite_scalar(k, "k")

    disc = 1.0 - 4.0 * r_val * tau_val * (k_val * k_val)
    decay = np.exp(-t_arr / (2.0 * tau_val))
    c1 = g0_v + f0_v / (2.0 * tau_val)
    if abs(disc) <= 1.0e-12:
        out = (f0_v + c1 * t_arr) * decay
    elif disc > 0.0:
        alpha = float(np.sqrt(disc)) / (2.0 * tau_val)
        arg = alpha * t_arr
        # Near-critical or moderate |alpha * t|: use cancellation-free cosh/sinhc form
        near_mask = np.abs(arg) < 5.0
        out_near = decay * (
            f0_v * np.cosh(np.where(near_mask, arg, 0.0))
            + c1 * t_arr * _sinhc(np.where(near_mask, arg, 0.0))
        )
        # Large |alpha * t|: use separated exponentials to avoid cosh/sinh overflow
        s_slow, s_fast = telegraph_modes(k_val, r_val, tau_val)
        sp, sm = s_slow.real, s_fast.real
        t_far = np.where(near_mask, 0.0, t_arr)
        out_far = (
            (g0_v - sm * f0_v) * np.exp(sp * t_far) + (sp * f0_v - g0_v) * np.exp(sm * t_far)
        ) / (sp - sm)
        out = np.where(near_mask, out_near, out_far)
    else:
        theta = float(np.sqrt(-disc)) / (2.0 * tau_val)
        # np.sinc(x) = sin(pi x)/(pi x) avoids division by tiny theta near critical boundary
        out = decay * (f0_v * np.cos(theta * t_arr) + c1 * t_arr * np.sinc(theta * t_arr / np.pi))
    return float(out) if is_scalar else out


def _rest_wave_and_derivatives(
    x_star: np.ndarray, t_star: np.ndarray, k: float, r: float, tau: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate f = exp(-t_*/(2 tau)) sin(k x_* - Theta t_*) and its (t_*, x_*) derivatives."""
    k_val = _require_finite_scalar(k, "k")
    r_val = _require_positive_scalar(r, "r")
    tau_val = _require_positive_scalar(tau, "tau")
    disc = 4.0 * r_val * tau_val * (k_val * k_val) - 1.0
    if disc <= 0.0:
        raise ValueError("Oscillatory telegraph wave requires 4 * r * tau * k^2 > 1.")
    theta = float(np.sqrt(disc)) / (2.0 * tau_val)
    env = np.exp(-t_star / (2.0 * tau_val))
    phase = k_val * x_star - theta * t_star
    s = np.sin(phase)
    c = np.cos(phase)
    f = env * s
    f_t = env * (-s / (2.0 * tau_val) - theta * c)
    f_x = env * (k_val * c)
    return f, f_t, f_x


def boosted_telegraph_1d(
    x: np.ndarray,
    t: float,
    *,
    u_x: float = 1.0,
    k: float = float(2.0 * np.pi),
    r: float = 0.1,
    tau: float = 0.1,
) -> dict[str, np.ndarray]:
    """Exact Lorentz-boosted 1D one-form telegraph wave (Lier et al. 2025 Fig. 1).

    Boosts the rest-frame solution ``b_*^y = exp(-t_*/(2 tau)) sin(k x_* - Theta t_*)``
    along ``+x`` with spatial four-velocity ``u^x`` (``Gamma = sqrt(1 + (u^x)^2)``)
    and returns lab-frame ``b_y``, ``B_y = J^{ty}``, and ``J_xy``.
    """
    x_arr = _require_finite_array(x, "x")
    t_val = _require_finite_scalar(t, "t")
    ux_val = _require_finite_scalar(u_x, "u_x")
    r_val = _require_positive_scalar(r, "r")
    tau_val = _require_positive_scalar(tau, "tau")
    k_val = _require_finite_scalar(k, "k")
    gamma = float(np.sqrt(1.0 + ux_val * ux_val))
    t_star = gamma * t_val - ux_val * x_arr
    x_star = gamma * x_arr - ux_val * t_val
    f, f_t, f_x = _rest_wave_and_derivatives(x_star, t_star, k_val, r_val, tau_val)
    a_term = f + tau_val * f_t  # J_*^{ty}
    d_term = -r_val * f_x  # J_*^{xy}
    b_lab_y = gamma * a_term + ux_val * d_term
    j_lab_xy = ux_val * a_term + gamma * d_term
    return {"b_y": f, "B_y": b_lab_y, "J_xy": j_lab_xy}


def rotated_boosted_telegraph_2d(
    x: np.ndarray,
    y: np.ndarray,
    t: float,
    *,
    tan_alpha: float = 2.0,
    u_y: float = 0.5,
    k: float = float(2.0 * np.pi),
    r: float = 0.2,
    tau: float = 0.2,
) -> dict[str, np.ndarray]:
    """Exact rotated, boosted 2D one-form telegraph wave (Lier et al. 2025 Fig. 2).

    Evaluates the wave in rotated primed coordinates ``(x', y')`` with boost
    ``u'^y = u_y`` along ``y'``, then rotates vectors and two-form components
    back into the lab ``(x, y)`` frame. Satisfies ``div(B) = 0`` and
    ``d_t B^x - d_y J^{xy} = 0``, ``d_t B^y + d_x J^{xy} = 0`` identically.
    """
    x_arr, y_arr = np.broadcast_arrays(_require_finite_array(x, "x"), _require_finite_array(y, "y"))
    t_val = _require_finite_scalar(t, "t")
    ta_val = _require_finite_scalar(tan_alpha, "tan_alpha")
    uy_val = _require_finite_scalar(u_y, "u_y")
    r_val = _require_positive_scalar(r, "r")
    tau_val = _require_positive_scalar(tau, "tau")
    k_val = _require_finite_scalar(k, "k")
    alpha = float(np.arctan(ta_val))
    ca, sa = float(np.cos(alpha)), float(np.sin(alpha))
    xp = x_arr * ca + y_arr * sa
    yp = y_arr * ca - x_arr * sa

    gamma = float(np.sqrt(1.0 + uy_val * uy_val))
    t_star = gamma * t_val - uy_val * yp
    x_star = xp
    f, f_t, f_x = _rest_wave_and_derivatives(x_star, t_star, k_val, r_val, tau_val)
    a_term = f + tau_val * f_t  # J_*^{ty}
    d_term = -r_val * f_x  # J_*^{xy}

    # Boosted primed frame (boost along y')
    bp_t = uy_val * f
    bp_x = np.zeros_like(f)
    bp_y = gamma * f
    jp_tx = -uy_val * d_term
    jp_ty = a_term
    jp_xy = gamma * d_term  # scalar under 2D spatial rotation in xy plane

    # Rotate spatial vectors forward by +alpha from primed to lab frame:
    # v_x = v'_x cos(a) - v'_y sin(a), v_y = v'_x sin(a) + v'_y cos(a)
    b_x = bp_x * ca - bp_y * sa
    b_y = bp_x * sa + bp_y * ca
    big_bx = jp_tx * ca - jp_ty * sa
    big_by = jp_tx * sa + jp_ty * ca
    u_lab_x = -uy_val * sa
    u_lab_y = uy_val * ca
    return {
        "b_t": bp_t,
        "b_x": b_x,
        "b_y": b_y,
        "B_x": big_bx,
        "B_y": big_by,
        "J_xy": jp_xy,
        "u_x": np.full_like(f, u_lab_x),
        "u_y": np.full_like(f, u_lab_y),
    }


def alfven_dispersion_roots(
    rho: float,
    p: float,
    b0: float,
    cos_theta: float,
    kappa: float,
    gamma_hat: float,
    r: float,
    tau: float,
) -> np.ndarray:
    """Compute the 3 exact complex roots s_omega = -i omega of the Alfvén cubic.

    Solves ``(1 + tau s)(s^2 + a kappa^2) + r kappa^2 s = 0`` with
    ``a = v_A^2 cos^2(theta)`` via the companion matrix eigenvalues.
    """
    rho_v = _require_positive_scalar(rho, "rho")
    p_v = _require_positive_scalar(p, "p")
    b0_v = _require_finite_scalar(b0, "b0")
    cth = _require_cos_theta(cos_theta)
    kap_v = _require_finite_scalar(kappa, "kappa")
    gh = _require_gamma_hat(gamma_hat)
    r_v = _require_nonnegative_scalar(r, "r")
    tau_v = _require_positive_scalar(tau, "tau")
    w0 = rho_v + (gh / (gh - 1.0)) * p_v
    h_mag = b0_v * b0_v
    v_a2 = h_mag / (w0 + h_mag)
    a = v_a2 * (cth * cth)
    k2 = kap_v * kap_v
    comp = np.array(
        [
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-a * k2 / tau_v, -(a + r_v / tau_v) * k2, -1.0 / tau_v],
        ],
        dtype=float,
    )
    return eigvals(comp)


def magnetosonic_front_speeds(
    rho: float,
    p: float,
    b0: float,
    cos_theta: float,
    gamma_hat: float,
    r: float,
    tau: float,
    *,
    use_printed_typo: bool = False,
) -> WavefrontAuditResult:
    """Compute high-frequency Alfvén & magnetosonic wavefront speeds (Appendix B Eq. B9).

    By default uses the density-consistent repaired Eq. (B9d) (``chi = rho``);
    set ``use_printed_typo=True`` (``chi = 1``) only to reproduce the field-free
    scaling discrepancy in L838 of arXiv:2501.04638v2.
    """
    rho_v = _require_positive_scalar(rho, "rho")
    p_v = _require_positive_scalar(p, "p")
    b0_v = _require_finite_scalar(b0, "b0")
    cth = _require_cos_theta(cos_theta)
    gh = _require_gamma_hat(gamma_hat)
    r_v = _require_nonnegative_scalar(r, "r")
    tau_v = _require_positive_scalar(tau, "tau")

    m = gh - 1.0
    h_mag = b0_v * b0_v
    w0 = rho_v + (gh / m) * p_v
    c_s = float(np.sqrt(gh * p_v / w0))
    v_a = float(np.sqrt(h_mag / (w0 + h_mag)))
    r_ratio = r_v / tau_v
    c_tel = float(np.sqrt(r_ratio))
    c_sq = cth * cth
    s_sq = 1.0 - c_sq
    w_alfven = float(np.sqrt(v_a * v_a * c_sq + r_ratio))

    z = gh * p_v + m * rho_v
    chi = 1.0 if use_printed_typo else rho_v

    a0 = -(m**3) * (h_mag**2) * p_v * r_ratio * c_sq * s_sq
    a1 = m * (
        gh * gh * (p_v**3) * r_ratio
        + m * gh * (p_v**2) * (rho_v * r_ratio + h_mag * (c_sq + r_ratio * (2.0 * s_sq + 1.0)))
    ) + (m**2) * s_sq * (
        h_mag * p_v * r_ratio * (h_mag * (m * c_sq + gh) + 3.0 * m * rho_v)
        + m * (h_mag**2) * rho_v * r_ratio
    )
    a2 = -m * p_v * (
        h_mag * (gh * p_v * (m * c_sq + 1.0) + m * rho_v) + gh * p_v * z
    ) - r_ratio * z * (m * h_mag + gh * p_v + m * chi) * (m * h_mag * s_sq + p_v)
    a3 = p_v * z * (m * h_mag + z)

    x_roots = np.roots([a3, a2, a1, a0])
    is_real = bool(
        np.all(np.abs(np.imag(x_roots)) < 1.0e-10) and np.all(np.real(x_roots) >= -1.0e-11)
    )
    if is_real:
        w_ms = np.sort(np.sqrt(np.maximum(0.0, np.real(x_roots))))
        max_spd = float(max(w_alfven, float(np.max(w_ms))))
    else:
        w_ms = np.full(3, np.nan, dtype=float)
        max_spd = np.nan

    is_causal = bool(is_real and np.isfinite(max_spd) and max_spd <= 1.0 + 1.0e-12)
    return WavefrontAuditResult(
        c_s=c_s,
        v_a=v_a,
        c_tel=c_tel,
        w_alfven=w_alfven,
        w_ms_roots=w_ms,
        max_speed=max_spd,
        is_real=is_real,
        is_causal=is_causal,
    )


def linearized_front_eigenvalues(
    rho: float,
    p: float,
    b0: float,
    cos_theta: float,
    gamma_hat: float,
    r: float,
    tau: float,
) -> np.ndarray:
    """Independent 6-variable generalized eigenproblem for magnetosonic wavefronts W.

    Directly solves the linearized high-frequency system for
    ``(delta rho / rho, delta p, delta u_x, delta u_z, beta, q_1)`` (Survey Sec. 3.5),
    returning the 6 eigenvalues ``W`` (sorted by real part).
    """
    rho_v = _require_positive_scalar(rho, "rho")
    p_v = _require_positive_scalar(p, "p")
    b0_v = _require_finite_scalar(b0, "b0")
    cth = _require_cos_theta(cos_theta)
    gh = _require_gamma_hat(gamma_hat)
    r_v = _require_nonnegative_scalar(r, "r")
    tau_v = _require_positive_scalar(tau, "tau")
    m = gh - 1.0
    h_mag = b0_v * b0_v
    w0 = rho_v + (gh / m) * p_v
    r_ratio = r_v / tau_v
    sth = float(np.sqrt(max(0.0, 1.0 - cth * cth)))

    # A * W * v = B * v -> eigvals(B, A)
    a_mat = np.zeros((6, 6), dtype=float)
    b_mat = np.zeros((6, 6), dtype=float)
    # 0: W d = S U + C V
    a_mat[0, 0] = 1.0
    b_mat[0, 2] = sth
    b_mat[0, 3] = cth
    # 1: W (rho d + P1/m + b0 S beta) = (w+H) S U + w C V
    a_mat[1, 0] = rho_v
    a_mat[1, 1] = 1.0 / m
    a_mat[1, 4] = b0 * sth
    b_mat[1, 2] = (w0 + h_mag) * sth
    b_mat[1, 3] = w0 * cth
    # 2: W (w+H) U = S P1 + b0 beta
    a_mat[2, 2] = w0 + h_mag
    b_mat[2, 1] = sth
    b_mat[2, 4] = b0
    # 3: W w V = C P1
    a_mat[3, 3] = w0
    b_mat[3, 1] = cth
    # 4: W beta = b0 U + q1
    a_mat[4, 4] = 1.0
    b_mat[4, 2] = b0
    b_mat[4, 5] = 1.0
    # 5: W q1 = R [beta - b0 S (P1/p - d)]
    a_mat[5, 5] = 1.0
    b_mat[5, 0] = r_ratio * b0 * sth
    b_mat[5, 1] = -r_ratio * b0 * sth / p_v
    b_mat[5, 4] = r_ratio

    vals = eigvals(b_mat, a_mat)
    return vals[np.argsort(np.real(vals))]


def _validate_evolution_params(
    nx: int,
    *,
    t_end: float,
    cfl: float,
    s_max: float = 1.0,
    fixed_nsteps: int | None = None,
    min_nx: int = 8,
) -> None:
    """Validate finite, strictly positive time-integration and grid parameters."""
    if isinstance(nx, bool) or not isinstance(nx, (int, np.integer)) or int(nx) < min_nx:
        raise ValueError(f"nx must be an integer >= {min_nx}, got {nx!r}")
    _require_positive_scalar(t_end, "t_end")
    _require_positive_scalar(cfl, "cfl")
    _require_positive_scalar(s_max, "s_max")
    if fixed_nsteps is not None and (
        isinstance(fixed_nsteps, bool)
        or not isinstance(fixed_nsteps, (int, np.integer))
        or int(fixed_nsteps) < 1
    ):
        raise ValueError(f"fixed_nsteps must be a positive integer or None, got {fixed_nsteps!r}")


# ---------------------------------------------------------------------------
# Evolution solver 1: boosted 1D inert one-form telegraph wave (Lier+25 Fig. 1)
# ---------------------------------------------------------------------------
def evolve_telegraph_1d(
    nx: int,
    *,
    t_end: float = 0.4,
    cfl: float = 0.3,
    u_x: float = 1.0,
    k: float = float(2.0 * np.pi),
    r: float = 0.1,
    tau: float = 0.1,
) -> dict[str, np.ndarray]:
    """Evolve the boosted 1D inert one-form telegraph wave and compare to the exact solution.

    Solves the transverse one-form subsystem ``d_t B^y + d_x J^{xy} = 0`` with the
    relaxation source ``M b_dot = B - J'^t`` on a *prescribed* uniform background
    flow ``u = (u_x, 0, 0)`` (inert fluid: no hydrodynamic back-reaction), i.e. the
    setup of :func:`boosted_telegraph_1d`.

    Numerics: ``nx`` cells on ``x in [-0.5, 0.5]`` with 2 ghost cells per side
    filled from the exact boosted solution (Dirichlet), Koren reconstruction of
    ``(B^y, b^y, b_dot^y)``, centered face gradients ``d_x b^y``, HLL flux with
    ``s_L = -1, s_R = 1`` (``c = 1``), and Heun/SSP-RK2 time stepping with
    ``dt = min(cfl dx, 0.4 tau)``.

    Parameters
    ----------
    nx : int
        Number of interior cells.
    t_end, cfl : float
        Final code time and Courant number.
    u_x, k, r, tau : float
        Boost spatial four-velocity, rest-frame wavenumber, resistivity and BDNK
        relaxation time (oscillatory branch ``4 r tau k^2 > 1`` required).

    Returns
    -------
    dict
        Cell centers ``x``, initial/final numerical and exact ``b^y`` / ``B^y``,
        ``l1`` / ``linf`` errors of ``b^y`` at ``t_end``, and the step count.
    """
    _validate_evolution_params(nx, t_end=t_end, cfl=cfl)
    _require_positive_scalar(r, "r")
    _require_positive_scalar(tau, "tau")
    _require_positive_scalar(k, "k")
    _require_finite_scalar(u_x, "u_x")
    ng = 2
    dx = 1.0 / nx
    x_full = -0.5 + (np.arange(-ng, nx + ng, dtype=float) + 0.5) * dx
    x_int = x_full[ng:-ng]

    init = boosted_telegraph_1d(x_int, 0.0, u_x=u_x, k=k, r=r, tau=tau)
    big_b = init["B_y"].copy()
    small_b = init["b_y"].copy()

    u_cell = np.zeros((nx + 2 * ng, 3), dtype=float)
    u_cell[:, 0] = u_x
    u_face = np.zeros((nx + 1, 3), dtype=float)
    u_face[:, 0] = u_x
    zero_du_c = np.zeros((nx + 2 * ng, 4, 3), dtype=float)
    zero_dt_c = np.zeros((nx + 2 * ng, 4), dtype=float)
    zero_du_f = np.zeros((nx + 1, 4, 3), dtype=float)
    zero_dt_f = np.zeros((nx + 1, 4), dtype=float)

    def _fill_ghosts(
        b_lab: np.ndarray, b_com: np.ndarray, t_val: float
    ) -> tuple[np.ndarray, np.ndarray]:
        bf = np.empty(nx + 2 * ng, dtype=float)
        sf = np.empty(nx + 2 * ng, dtype=float)
        bf[ng:-ng] = b_lab
        sf[ng:-ng] = b_com
        gl = boosted_telegraph_1d(x_full[:ng], t_val, u_x=u_x, k=k, r=r, tau=tau)
        gr = boosted_telegraph_1d(x_full[-ng:], t_val, u_x=u_x, k=k, r=r, tau=tau)
        bf[:ng], sf[:ng] = gl["B_y"], gl["b_y"]
        bf[-ng:], sf[-ng:] = gr["B_y"], gr["b_y"]
        return bf, sf

    def _rhs(b_lab: np.ndarray, b_com: np.ndarray, t_val: float) -> tuple[np.ndarray, np.ndarray]:
        bf, sf = _fill_ghosts(b_lab, b_com, t_val)
        # Centered spatial gradient d_x b^y at all cells (using 1-sided at outer ghost edge)
        dbx_c = np.zeros(nx + 2 * ng, dtype=float)
        dbx_c[1:-1] = (sf[2:] - sf[:-2]) / (2.0 * dx)
        dbx_c[0] = (sf[1] - sf[0]) / dx
        dbx_c[-1] = (sf[-1] - sf[-2]) / dx

        b_vec_c = np.zeros((nx + 2 * ng, 3), dtype=float)
        b_vec_c[:, 1] = sf
        db_dmu_c = np.zeros((nx + 2 * ng, 4, 3), dtype=float)
        db_dmu_c[:, 1, 1] = dbx_c  # d_x b^y
        j_prime_c = one_form_current(u_cell, b_vec_c, zero_du_c, db_dmu_c, zero_dt_c, r, tau)
        rhs_b = np.zeros((nx + 2 * ng, 3), dtype=float)
        rhs_b[:, 1] = bf - j_prime_c[:, 0, 2]
        b_dot_c = solve_magnetic_time_derivative(u_cell, rhs_b, r, tau)[:, 1]

        # Reconstruct (B^y, b^y, b_dot^y) to the nx+1 interior faces (i=ng-1..nx+ng-2)
        b_l, b_r = koren_reconstruct_1d(bf)
        s_l, s_r = koren_reconstruct_1d(sf)
        bd_l, bd_r = koren_reconstruct_1d(b_dot_c)
        # Exact centered spatial gradient at face i+1/2
        dbx_f = (sf[ng : ng + nx + 1] - sf[ng - 1 : ng + nx]) / dx

        def _face_jxy(s_f: np.ndarray, bd_f: np.ndarray) -> np.ndarray:
            bv = np.zeros((nx + 1, 3), dtype=float)
            bv[:, 1] = s_f
            dbm = np.zeros((nx + 1, 4, 3), dtype=float)
            dbm[:, 0, 1] = bd_f
            dbm[:, 1, 1] = dbx_f
            return one_form_current(u_face, bv, zero_du_f, dbm, zero_dt_f, r, tau)[:, 1, 2]

        f_l = _face_jxy(s_l, bd_l)
        f_r = _face_jxy(s_r, bd_r)
        flux = hll_flux(b_l, b_r, f_l, f_r, s_l=-1.0, s_r=1.0)
        dB_dt = -(flux[1:] - flux[:-1]) / dx
        return dB_dt, b_dot_c[ng:-ng]

    t = 0.0
    dt_nom = min(cfl * dx, 0.4 * tau)
    steps = 0
    while t < t_end - 1.0e-14:
        dt = min(dt_nom, t_end - t)
        k1_b, k1_s = _rhs(big_b, small_b, t)
        b1 = big_b + dt * k1_b
        s1 = small_b + dt * k1_s
        k2_b, k2_s = _rhs(b1, s1, t + dt)
        big_b = 0.5 * (big_b + b1 + dt * k2_b)
        small_b = 0.5 * (small_b + s1 + dt * k2_s)
        t += dt
        steps += 1

    exact = boosted_telegraph_1d(x_int, t_end, u_x=u_x, k=k, r=r, tau=tau)
    err_b = small_b - exact["b_y"]
    return {
        "x": x_int,
        "b_y_init": init["b_y"],
        "b_y_num": small_b,
        "b_y_exact": exact["b_y"],
        "B_y_num": big_b,
        "B_y_exact": exact["B_y"],
        "l1": np.array(float(np.mean(np.abs(err_b))), dtype=float),
        "linf": np.array(float(np.max(np.abs(err_b))), dtype=float),
        "steps": np.array(steps, dtype=int),
    }


# ---------------------------------------------------------------------------
# Evolution solver 2: rotated, boosted 2D one-form telegraph wave + Tóth FCT (Fig. 2)
# ---------------------------------------------------------------------------
def evolve_telegraph_2d_fct(
    nx: int,
    *,
    t_end: float = 0.8,
    cfl: float = 0.3,
    tan_alpha: float = 2.0,
    u_y_rot: float = 0.5,
    k: float = float(2.0 * np.pi),
    r: float = 0.2,
    tau: float = 0.2,
) -> dict[str, np.ndarray]:
    """Evolve the rotated, boosted 2D inert one-form wave with Tóth (2000) flux-CT.

    Solves ``d_t B^x - d_y J^{xy} = 0``, ``d_t B^y + d_x J^{xy} = 0`` plus the
    relaxation source ``M b_dot = B - J'^t`` on the *prescribed* constant lab flow
    of :func:`rotated_boosted_telegraph_2d` (inert fluid, ``b^z = B^z = 0``).
    Because ``u`` and the temperature are uniform, ``J^{mu nu}`` is linear in
    ``(b, d_t b, d_x b, d_y b)``; its constant coefficients are extracted once
    by probing :func:`~astrolab.rmhd_constitutive.one_form_current`.

    Numerics: ``nx x nx/2`` cells on ``[-0.5, 0.5] x [-0.25, 0.25]`` with 3 exact
    (Dirichlet) ghost layers, Koren face states, side-local cell-centered
    gradients in the dissipative flux, HLL (``s = +/-1``), Tóth corner-EMF
    constrained transport (:func:`~astrolab.fv_schemes.toth_fct_corner_emf`,
    :func:`~astrolab.fv_schemes.toth_fct_update_b`), and Heun/SSP-RK2 with
    stage-consistent ghost values ``U_exact(t) + dt dU_exact/dt``
    (``dt = min(cfl min(dx, dy), 0.4 tau)``).

    Returns
    -------
    dict
        Cell-center axes, final numerical and exact ``b^{x,y}`` / ``B^{x,y}``,
        ``l1_b`` / ``linf_b`` of the comoving vector error
        ``hypot(delta b^x, delta b^y)``, ``l1_Bx`` / ``linf_Bx``, the corner
        ``|div B|`` at ``t = 0`` and ``t_end`` (``div_init``, ``div_final``), the
        maximum per-stage corner-divergence drift ``div_drift`` (should stay at
        round-off), and the step count.
    """
    _validate_evolution_params(nx, t_end=t_end, cfl=cfl)
    _require_positive_scalar(r, "r")
    _require_positive_scalar(tau, "tau")
    _require_positive_scalar(k, "k")
    _require_finite_scalar(tan_alpha, "tan_alpha")
    _require_finite_scalar(u_y_rot, "u_y_rot")
    ny = nx // 2
    if ny < 4:
        raise ValueError(f"nx // 2 must be >= 4 for 2D FCT grid, got nx={nx}")
    ng = 3
    dx = 1.0 / nx
    dy = 0.5 / ny
    x_full = -0.5 + (np.arange(-ng, nx + ng, dtype=float) + 0.5) * dx
    y_full = -0.25 + (np.arange(-ng, ny + ng, dtype=float) + 0.5) * dy
    xf, yf = np.meshgrid(x_full, y_full, indexing="ij")
    xi, yi = xf[ng:-ng, ng:-ng], yf[ng:-ng, ng:-ng]

    init = rotated_boosted_telegraph_2d(
        xi, yi, 0.0, tan_alpha=tan_alpha, u_y=u_y_rot, k=k, r=r, tau=tau
    )
    bx_lab = init["B_x"].copy()
    by_lab = init["B_y"].copy()
    bx_com = init["b_x"].copy()
    by_com = init["b_y"].copy()

    # Constant lab spatial four-velocity u = (u_x, u_y, 0)
    ux_val = float(init["u_x"][0, 0])
    uy_val = float(init["u_y"][0, 0])
    # Exact constant 2D algebraic specialization of one_form_current:
    # Since u = (ux, uy, 0) and T are constant:
    #   b_t = (ux*bx + uy*by)/G, J_(0)^{mu nu} = u^mu b^nu - u^nu b^mu
    # Precompute constant in-plane block of M^{-1} via constitutive layer's positive-definiteness
    # check (enforces alpha_M = tau + (tau - r) |u|^2 > 0 identically to rmhd_constitutive).
    u3 = np.array([ux_val, uy_val, 0.0], dtype=float)
    _, lam_par, lam_perp = magnetic_source_matrix(u3, r, tau)
    if float(lam_par) <= 0.0 or float(lam_perp) <= 0.0:
        raise ValueError(
            "Relaxation source matrix M is not positive-definite for the given (u, r, tau): "
            f"lam_par={float(lam_par):.3e}, lam_perp={float(lam_perp):.3e}"
        )
    m_inv_2x2 = np.column_stack(
        [
            solve_magnetic_time_derivative(u3, np.array([1.0, 0.0, 0.0]), r, tau)[:2],
            solve_magnetic_time_derivative(u3, np.array([0.0, 1.0, 0.0]), r, tau)[:2],
        ]
    )

    # Precompute constant linear coefficients of (bx, by, dbx_dt, dby_dt,
    # dbx_dx, dby_dx, dbx_dy, dby_dy) by probing one_form_current on basis vectors.
    def _extract_linear_coeffs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract exact linear map from 8 features to (J^{tx}, J^{ty}, J^{xy})."""
        zero_du = np.zeros((4, 3), dtype=float)
        zero_dt = np.zeros(4, dtype=float)
        # Basis: 0:bx, 1:by, 2:dbx_dt, 3:dby_dt, 4:dbx_dx, 5:dby_dx, 6:dbx_dy, 7:dby_dy
        c_tx = np.zeros(8, dtype=float)
        c_ty = np.zeros(8, dtype=float)
        c_xy = np.zeros(8, dtype=float)
        for idx_f in range(8):
            b3 = np.zeros(3, dtype=float)
            db4 = np.zeros((4, 3), dtype=float)
            if idx_f == 0:
                b3[0] = 1.0
            elif idx_f == 1:
                b3[1] = 1.0
            elif idx_f == 2:
                db4[0, 0] = 1.0
            elif idx_f == 3:
                db4[0, 1] = 1.0
            elif idx_f == 4:
                db4[1, 0] = 1.0
            elif idx_f == 5:
                db4[1, 1] = 1.0
            elif idx_f == 6:
                db4[2, 0] = 1.0
            elif idx_f == 7:
                db4[2, 1] = 1.0
            j = one_form_current(u3, b3, zero_du, db4, zero_dt, r, tau)
            c_tx[idx_f] = j[0, 1]
            c_ty[idx_f] = j[0, 2]
            c_xy[idx_f] = j[1, 2]
        return c_tx, c_ty, c_xy

    c_tx, c_ty, c_xy = _extract_linear_coeffs()

    # Precompute ghost-only coordinates so analytic boundary evaluations skip the interior
    ghost_mask = np.ones((nx + 2 * ng, ny + 2 * ng), dtype=bool)
    ghost_mask[ng:-ng, ng:-ng] = False
    xg = xf[ghost_mask]
    yg = yf[ghost_mask]
    bxf_buf = np.empty((nx + 2 * ng, ny + 2 * ng), dtype=float)
    byf_buf = np.empty((nx + 2 * ng, ny + 2 * ng), dtype=float)
    sxf_buf = np.empty((nx + 2 * ng, ny + 2 * ng), dtype=float)
    syf_buf = np.empty((nx + 2 * ng, ny + 2 * ng), dtype=float)

    def _fill_ghosts(
        bxl: np.ndarray,
        byl: np.ndarray,
        bxc: np.ndarray,
        byc: np.ndarray,
        t_val: float,
        dt_stage1: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ex = rotated_boosted_telegraph_2d(
            xg, yg, t_val, tan_alpha=tan_alpha, u_y=u_y_rot, k=k, r=r, tau=tau
        )
        if dt_stage1 > 0.0:
            # Carpenter-Kennedy RK2 Stage-1 ghost compatibility:
            # U_ghost^(1) = U_exact(t) + dt * dU_exact/dt(t) removes O(dt^2/dx) boundary jump!
            eps_t = 1.0e-6
            ep = rotated_boosted_telegraph_2d(
                xg, yg, t_val + eps_t, tan_alpha=tan_alpha, u_y=u_y_rot, k=k, r=r, tau=tau
            )
            em = rotated_boosted_telegraph_2d(
                xg, yg, t_val - eps_t, tan_alpha=tan_alpha, u_y=u_y_rot, k=k, r=r, tau=tau
            )
            bxf_buf[ghost_mask] = ex["B_x"] + dt_stage1 * (ep["B_x"] - em["B_x"]) / (2.0 * eps_t)
            byf_buf[ghost_mask] = ex["B_y"] + dt_stage1 * (ep["B_y"] - em["B_y"]) / (2.0 * eps_t)
            sxf_buf[ghost_mask] = ex["b_x"] + dt_stage1 * (ep["b_x"] - em["b_x"]) / (2.0 * eps_t)
            syf_buf[ghost_mask] = ex["b_y"] + dt_stage1 * (ep["b_y"] - em["b_y"]) / (2.0 * eps_t)
        else:
            bxf_buf[ghost_mask] = ex["B_x"]
            byf_buf[ghost_mask] = ex["B_y"]
            sxf_buf[ghost_mask] = ex["b_x"]
            syf_buf[ghost_mask] = ex["b_y"]
        bxf_buf[ng:-ng, ng:-ng] = bxl
        byf_buf[ng:-ng, ng:-ng] = byl
        sxf_buf[ng:-ng, ng:-ng] = bxc
        syf_buf[ng:-ng, ng:-ng] = byc
        return bxf_buf, byf_buf, sxf_buf, syf_buf

    def _rhs(
        bxl: np.ndarray,
        byl: np.ndarray,
        bxc: np.ndarray,
        byc: np.ndarray,
        t_val: float,
        dt_stage1: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        bxf, byf, sxf, syf = _fill_ghosts(bxl, byl, bxc, byc, t_val, dt_stage1=dt_stage1)

        # Centered spatial gradients at all cells (interior + 1 ghost ring)
        dsx_dx = np.zeros_like(sxf)
        dsy_dx = np.zeros_like(syf)
        dsx_dy = np.zeros_like(sxf)
        dsy_dy = np.zeros_like(syf)
        dsx_dx[1:-1, :] = (sxf[2:, :] - sxf[:-2, :]) / (2.0 * dx)
        dsy_dx[1:-1, :] = (syf[2:, :] - syf[:-2, :]) / (2.0 * dx)
        dsx_dy[:, 1:-1] = (sxf[:, 2:] - sxf[:, :-2]) / (2.0 * dy)
        dsy_dy[:, 1:-1] = (syf[:, 2:] - syf[:, :-2]) / (2.0 * dy)
        # One-sided at outermost ghost row/col (never enters interior, keeps finite)
        dsx_dx[0, :], dsx_dx[-1, :] = (sxf[1, :] - sxf[0, :]) / dx, (sxf[-1, :] - sxf[-2, :]) / dx
        dsy_dx[0, :], dsy_dx[-1, :] = (syf[1, :] - syf[0, :]) / dx, (syf[-1, :] - syf[-2, :]) / dx
        dsx_dy[:, 0], dsx_dy[:, -1] = (sxf[:, 1] - sxf[:, 0]) / dy, (sxf[:, -1] - sxf[:, -2]) / dy
        dsy_dy[:, 0], dsy_dy[:, -1] = (syf[:, 1] - syf[:, 0]) / dy, (syf[:, -1] - syf[:, -2]) / dy

        # J'^{tx}, J'^{ty} (with b_dot = 0)
        jpx = (
            c_tx[0] * sxf
            + c_tx[1] * syf
            + c_tx[4] * dsx_dx
            + c_tx[5] * dsy_dx
            + c_tx[6] * dsx_dy
            + c_tx[7] * dsy_dy
        )
        jpy = (
            c_ty[0] * sxf
            + c_ty[1] * syf
            + c_ty[4] * dsx_dx
            + c_ty[5] * dsy_dx
            + c_ty[6] * dsx_dy
            + c_ty[7] * dsy_dy
        )
        rx = bxf - jpx
        ry = byf - jpy
        bdx = m_inv_2x2[0, 0] * rx + m_inv_2x2[0, 1] * ry
        bdy = m_inv_2x2[1, 0] * rx + m_inv_2x2[1, 1] * ry

        # X-faces: (nx+1) faces along x and (ny+2) rows along y (1 ghost row/side for FCT corners)
        ys = slice(ng - 1, ng + ny + 1)  # length ny+2
        x_in = slice(ng - 2, ng + nx + 2)  # exact 2-ghost window around interior -> nx+1 faces
        byl_x, byr_x = koren_reconstruct_1d(byf[x_in, ys], axis=0)
        sxl_x, sxr_x = koren_reconstruct_1d(sxf[x_in, ys], axis=0)
        syl_x, syr_x = koren_reconstruct_1d(syf[x_in, ys], axis=0)

        def _jxy_eval(sx, sy, bdx_a, bdy_a, dx_sx, dx_sy, dy_sx, dy_sy):
            return (
                c_xy[0] * sx
                + c_xy[1] * sy
                + c_xy[2] * bdx_a
                + c_xy[3] * bdy_a
                + c_xy[4] * dx_sx
                + c_xy[5] * dx_sy
                + c_xy[6] * dy_sx
                + c_xy[7] * dy_sy
            )

        # Side-local cell-centered gradients for L/R dissipative fluxes: avoids
        # coupling a 2-point face gradient to the wide 3-point source stencil in FCT.
        xl_s = slice(ng - 1, ng + nx)
        xr_s = slice(ng, ng + nx + 1)
        fx_l = _jxy_eval(
            sxl_x,
            syl_x,
            bdx[xl_s, ys],
            bdy[xl_s, ys],
            dsx_dx[xl_s, ys],
            dsy_dx[xl_s, ys],
            dsx_dy[xl_s, ys],
            dsy_dy[xl_s, ys],
        )
        fx_r = _jxy_eval(
            sxr_x,
            syr_x,
            bdx[xr_s, ys],
            bdy[xr_s, ys],
            dsx_dx[xr_s, ys],
            dsy_dx[xr_s, ys],
            dsx_dy[xr_s, ys],
            dsy_dy[xr_s, ys],
        )
        # HLL flux for F^x(B^y) = J^{xy}, shape (nx+1, ny+2)
        fx_hll = hll_flux(byl_x, byr_x, fx_l, fx_r, s_l=-1.0, s_r=1.0)

        # --- Y-faces: need (nx+2) cols along x, and (ny+1) faces along y ---
        xs = slice(ng - 1, ng + nx + 1)  # length nx+2
        y_in = slice(ng - 2, ng + ny + 2)  # exact 2-ghost window around interior -> ny+1 faces
        bxl_y, bxr_y = koren_reconstruct_1d(bxf[xs, y_in], axis=1)
        sxl_y, sxr_y = koren_reconstruct_1d(sxf[xs, y_in], axis=1)
        syl_y, syr_y = koren_reconstruct_1d(syf[xs, y_in], axis=1)
        yl_s = slice(ng - 1, ng + ny)
        yr_s = slice(ng, ng + ny + 1)

        # Remember F^y(B^x) = J^{yx} = -J^{xy}!
        fy_l = -_jxy_eval(
            sxl_y,
            syl_y,
            bdx[xs, yl_s],
            bdy[xs, yl_s],
            dsx_dx[xs, yl_s],
            dsy_dx[xs, yl_s],
            dsx_dy[xs, yl_s],
            dsy_dy[xs, yl_s],
        )
        fy_r = -_jxy_eval(
            sxr_y,
            syr_y,
            bdx[xs, yr_s],
            bdy[xs, yr_s],
            dsx_dx[xs, yr_s],
            dsy_dx[xs, yr_s],
            dsx_dy[xs, yr_s],
            dsy_dy[xs, yr_s],
        )
        # HLL flux for F^y(B^x) = J^{yx}, shape (nx+2, ny+1)
        fy_hll = hll_flux(bxl_y, bxr_y, fy_l, fy_r, s_l=-1.0, s_r=1.0)

        # Tóth (2000) Flux-CT shared corner EMF Omega_{i+1/2, j+1/2}, shape (nx+1, ny+1)
        omega = toth_fct_corner_emf(fx_hll, fy_hll)
        dBx_dt, dBy_dt = toth_fct_update_b(omega, dx, dy)
        return dBx_dt, dBy_dt, bdx[ng:-ng, ng:-ng], bdy[ng:-ng, ng:-ng]

    div_field_0 = corner_div_b(bx_lab, by_lab, dx, dy)
    div_init = float(np.max(np.abs(div_field_0)))
    div_drift_max = 0.0
    t = 0.0
    dt_nom = min(cfl * min(dx, dy), 0.4 * tau)
    steps = 0
    while t < t_end - 1.0e-14:
        dt = min(dt_nom, t_end - t)
        k1_bx, k1_by, k1_sx, k1_sy = _rhs(bx_lab, by_lab, bx_com, by_com, t, dt_stage1=0.0)
        bx1, by1 = bx_lab + dt * k1_bx, by_lab + dt * k1_by
        sx1, sy1 = bx_com + dt * k1_sx, by_com + dt * k1_sy
        # Check Stage-1 per-corner discrete divergence drift
        div_drift_max = max(
            div_drift_max, float(np.max(np.abs(corner_div_b(bx1, by1, dx, dy) - div_field_0)))
        )
        k2_bx, k2_by, k2_sx, k2_sy = _rhs(bx1, by1, sx1, sy1, t, dt_stage1=dt)
        bx_lab = 0.5 * (bx_lab + bx1 + dt * k2_bx)
        by_lab = 0.5 * (by_lab + by1 + dt * k2_by)
        bx_com = 0.5 * (bx_com + sx1 + dt * k2_sx)
        by_com = 0.5 * (by_com + sy1 + dt * k2_sy)
        # Check Stage-2 per-corner discrete divergence drift at EVERY step
        div_drift_max = max(
            div_drift_max,
            float(np.max(np.abs(corner_div_b(bx_lab, by_lab, dx, dy) - div_field_0))),
        )
        t += dt
        steps += 1

    exact = rotated_boosted_telegraph_2d(
        xi, yi, t_end, tan_alpha=tan_alpha, u_y=u_y_rot, k=k, r=r, tau=tau
    )
    err_bx = bx_com - exact["b_x"]
    err_by = by_com - exact["b_y"]
    err_vec = np.hypot(err_bx, err_by)
    err_Bx = bx_lab - exact["B_x"]
    div_final = float(np.max(np.abs(corner_div_b(bx_lab, by_lab, dx, dy))))
    return {
        "x": xi[:, 0],
        "y": yi[0, :],
        "b_x_num": bx_com,
        "b_y_num": by_com,
        "B_x_num": bx_lab,
        "B_y_num": by_lab,
        "b_x_exact": exact["b_x"],
        "b_y_exact": exact["b_y"],
        "B_x_exact": exact["B_x"],
        "B_y_exact": exact["B_y"],
        "l1_b": np.array(float(np.mean(err_vec)), dtype=float),
        "linf_b": np.array(float(np.max(err_vec)), dtype=float),
        "l1_Bx": np.array(float(np.mean(np.abs(err_Bx))), dtype=float),
        "linf_Bx": np.array(float(np.max(np.abs(err_Bx))), dtype=float),
        "div_init": np.array(div_init, dtype=float),
        "div_final": np.array(div_final, dtype=float),
        "div_drift": np.array(div_drift_max, dtype=float),
        "steps": np.array(steps, dtype=int),
    }


# ---------------------------------------------------------------------------
# Evolution solvers 3-5: transverse relativistic Brio-Wu shock tube (Lier+25 Fig. 3)
# ---------------------------------------------------------------------------
# Common limits for evolve_brio_wu_{ideal,oneform,imex}: planar 1D on x in [-0.5, 0.5],
# purely transverse field (B^x = 0, B = B^y e_y, b^t = 0, u = u^x e_x), ideal gas with
# gamma_hat = 2 hard-wired in the closed-form state maps (w = rho + 2 p), zero-gradient
# (outflow) ghost cells unless stated, Koren + HLL fluxes, and c = 1.
def brio_wu_initial_state(
    nx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Transverse relativistic Brio-Wu Riemann data on ``nx`` cells of ``[-0.5, 0.5]``.

    Returns ``(x, rho, p, u^x, B^y)`` with left state ``(1, 1, 0, +0.5)`` and right
    state ``(0.125, 0.1, 0, -0.5)``, discontinuity at ``x = 0`` (``B^x = 0``;
    at rest ``b^y = B^y``).
    """
    dx = 1.0 / nx
    x = -0.5 + (np.arange(nx, dtype=float) + 0.5) * dx
    left = x < 0.0
    rho = np.where(left, 1.0, 0.125)
    p = np.where(left, 1.0, 0.1)
    ux = np.zeros(nx, dtype=float)
    by = np.where(left, 0.5, -0.5)
    return x, rho, p, ux, by


def _pad_const(arr: np.ndarray, ng: int = 2) -> np.ndarray:
    return np.pad(arr, (ng, ng), mode="edge")


def _hydro_1d_rec(
    D: np.ndarray, mx: np.ndarray, E_fl: np.ndarray, gamma_hat: float, ux_init: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, float]:
    """Fast 1D relativistic hydrodynamic primitive recovery (zero B) for IMEX stage."""
    n = len(D)
    m_vec = np.zeros((n, 3), dtype=float)
    m_vec[:, 0] = mx
    b_zero = np.zeros((n, 3), dtype=float)
    u0 = np.zeros((n, 3), dtype=float)
    u0[:, 0] = ux_init
    rec = conserved_to_primitive_3dui(D, m_vec, E_fl, b_zero, gamma_hat, u_init=u0, tol=1.0e-13)
    return (
        rec.rho,
        rec.p,
        rec.u_vec[:, 0],
        bool(np.all(rec.converged)),
        float(np.max(rec.recon_residual)),
    )


def evolve_brio_wu_ideal(
    nx: int,
    *,
    t_end: float = 0.4,
    cfl: float = 0.3,
    initial_state: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Ideal RMHD transverse 1D shock tube (``B^x = 0``, ``gamma_hat = 2``).

    Defaults to the relativistic Brio-Wu initial state (:func:`brio_wu_initial_state`),
    or accepts custom initial primitive arrays ``initial_state = (rho, p, ux, By)``
    of length ``nx`` on ``x in [-0.5, 0.5]`` with zero-gradient boundaries.

    Evolves ``U = (D, m^x, E, B^y)`` with flux-freezing ``b^y = B^y / Gamma``,
    Koren-reconstructed primitives ``(rho, p, u^x, B^y)``, Lax-Friedrichs/HLL
    (``s = +/-1``) fluxes, Heun/SSP-RK2 with ``dt = cfl dx``, and a closed-form 1D
    Newton conservative-to-primitive inversion (raises ``RuntimeError`` if any cell
    fails positivity or the ``1e-11`` residual/reconstitution tolerance).

    Returns
    -------
    dict
        ``x``, final ``rho``, ``p``, ``ux``, ``By``; integrated conserved totals
        ``U0_int`` / ``U_end_int``, accumulated boundary flux ``flux_acc`` (so that
        ``U_end_int - U0_int + flux_acc = 0`` to round-off, reported as
        ``cons_err``), and ``max_recon_err`` of the inversions.
    """
    _validate_evolution_params(nx, t_end=t_end, cfl=cfl)
    dx = 1.0 / nx
    if initial_state is None:
        x, rho, p, ux, By = brio_wu_initial_state(nx)
    else:
        x = -0.5 + (np.arange(nx, dtype=float) + 0.5) * dx
        rho, p, ux, By = (np.array(a, dtype=float, copy=True) for a in initial_state)
        if not all(a.shape == (nx,) for a in (rho, p, ux, By)):
            raise ValueError(f"initial_state arrays must each have shape ({nx},)")

    def _p2c(r_a, p_a, u_a, B_a):
        g = np.sqrt(1.0 + u_a * u_a)
        b_com = B_a / g
        w = r_a + 2.0 * p_a
        wt = w + b_com * b_com
        D = r_a * g
        mx = wt * g * u_a
        E = wt * g * g - (p_a + 0.5 * b_com * b_com)
        return np.stack([D, mx, E, B_a], axis=0)

    def _flux(r_a, p_a, u_a, B_a):
        g = np.sqrt(1.0 + u_a * u_a)
        b_com = B_a / g
        w = r_a + 2.0 * p_a
        wt = w + b_com * b_com
        pt = p_a + 0.5 * b_com * b_com
        return np.stack([r_a * u_a, wt * u_a * u_a + pt, wt * g * u_a, (u_a / g) * B_a], axis=0)

    def _c2p(U_a, u_guess):
        # Exact 1D transverse ideal RMHD Newton solver: b_y = B_y / Gamma, b^t = 0
        D, mx, E, B_a = U_a[0], U_a[1], U_a[2], U_a[3]
        u = u_guess.copy()
        m_scale = np.maximum(np.abs(mx), np.abs(E))
        res_rel = np.ones_like(u)
        for _ in range(30):
            g = np.sqrt(1.0 + u * u)
            g2 = g * g
            b2 = (B_a * B_a) / g2
            p_v = (E - D * g - (g2 - 0.5) * b2) / (2.0 * g2 - 1.0)
            res = (D + (2.0 * p_v + b2) * g) * u - mx
            res_rel = np.abs(res) / np.maximum(m_scale, 1.0e-300)
            if float(np.max(res_rel)) < 1.0e-13:
                break
            du_eps = 1.0e-7
            up = u + du_eps
            gp = np.sqrt(1.0 + up * up)
            gp2 = gp * gp
            b2p = (B_a * B_a) / gp2
            pp = (E - D * gp - (gp2 - 0.5) * b2p) / (2.0 * gp2 - 1.0)
            resp = (D + (2.0 * pp + b2p) * gp) * up - mx
            dres = (resp - res) / du_eps
            u = u - res / np.where(np.abs(dres) > 1.0e-14, dres, 1.0)
        g = np.sqrt(1.0 + u * u)
        b2 = (B_a * B_a) / (g * g)
        p_v = (E - D * g - (g * g - 0.5) * b2) / (2.0 * g * g - 1.0)
        rho_v = D / g
        U_rec = _p2c(rho_v, p_v, u, B_a)
        recon_err = float(
            np.max(np.abs(U_rec - U_a) / np.maximum(np.abs(U_a), np.maximum(E[None, :], 1.0e-300)))
        )
        ok = bool(
            np.all(np.isfinite(rho_v))
            and np.all(np.isfinite(p_v))
            and np.all(rho_v > 0.0)
            and np.all(p_v > 0.0)
            and float(np.max(res_rel)) < 1.0e-11
            and recon_err < 1.0e-11
        )
        if not ok:
            raise RuntimeError(
                f"Ideal RMHD c2p failed: max_res={np.max(res_rel):.2e}, min_p={np.min(p_v):.2e}"
            )
        return rho_v, p_v, u, recon_err

    U = _p2c(rho, p, ux, By)
    U0_int = np.sum(U, axis=1) * dx
    flux_acc = np.zeros(4, dtype=float)
    max_recon_err = 0.0
    t = 0.0
    dt_nom = cfl * dx
    while t < t_end - 1.0e-14:
        dt = min(dt_nom, t_end - t)
        # Stage 1
        rl, rr = koren_reconstruct_1d(_pad_const(rho))
        pl, pr = koren_reconstruct_1d(_pad_const(p))
        ul, ur = koren_reconstruct_1d(_pad_const(ux))
        Bl, Br = koren_reconstruct_1d(_pad_const(By))
        F1 = hll_flux(
            _p2c(rl, pl, ul, Bl), _p2c(rr, pr, ur, Br), _flux(rl, pl, ul, Bl), _flux(rr, pr, ur, Br)
        )
        U1 = U - (dt / dx) * (F1[:, 1:] - F1[:, :-1])
        r1, p1, u1, e1 = _c2p(U1, ux)
        B1 = U1[3]
        # Stage 2
        rl, rr = koren_reconstruct_1d(_pad_const(r1))
        pl, pr = koren_reconstruct_1d(_pad_const(p1))
        ul, ur = koren_reconstruct_1d(_pad_const(u1))
        Bl, Br = koren_reconstruct_1d(_pad_const(B1))
        F2 = hll_flux(
            _p2c(rl, pl, ul, Bl), _p2c(rr, pr, ur, Br), _flux(rl, pl, ul, Bl), _flux(rr, pr, ur, Br)
        )
        U = 0.5 * (U + U1 - (dt / dx) * (F2[:, 1:] - F2[:, :-1]))
        flux_acc += 0.5 * dt * ((F1[:, -1] - F1[:, 0]) + (F2[:, -1] - F2[:, 0]))
        rho, p, ux, e2 = _c2p(U, u1)
        By = U[3]
        max_recon_err = max(max_recon_err, e1, e2)
        t += dt

    U_end_int = np.sum(U, axis=1) * dx
    cons_err = float(np.max(np.abs((U_end_int - U0_int) + flux_acc)))
    return {
        "x": x,
        "rho": rho,
        "p": p,
        "ux": ux,
        "By": By,
        "U0_int": U0_int,
        "U_end_int": U_end_int,
        "flux_acc": flux_acc,
        "cons_err": np.array(cons_err, dtype=float),
        "max_recon_err": np.array(max_recon_err, dtype=float),
    }


def evolve_brio_wu_oneform(
    nx: int,
    r: float,
    tau: float,
    *,
    t_end: float = 0.4,
    cfl: float = 0.3,
    s_max: float = 1.0,
    periodic_ic: bool = False,
    fixed_nsteps: int | None = None,
    initial_state: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Explicit 1D transverse one-form resistive RMHD (no Ampère law, no stiff source).

    Evolves ``U = (D, m^x, E, B^y)`` together with the comoving field ``b^y``
    (``d_t b^y = b_dot``) for isotropic resistivity ``r`` and BDNK relaxation
    time ``tau`` (``gamma_hat = 2``). Defaults to the Brio-Wu initial state, or
    accepts custom ``initial_state = (rho, p, ux, By)`` arrays of length ``nx``
    (with initial ``by = By / Gamma``). At every RK2 stage the coupled 4x4 linear
    system for the instantaneous ``(d_t rho, d_t p, d_t u^x, b_dot)`` is solved
    exactly from the hydrodynamic flux divergence and ``M b_dot = B - J'^t``, so
    the dissipative face flux ``J^{xy}`` (via
    :func:`~astrolab.rmhd_constitutive.one_form_current`) uses consistent time
    derivatives and the scheme stays second order in time.

    Numerics: Koren + HLL with signal speeds ``+/- s_max`` (``s_max = 1`` is the
    light-cone bound; larger values probe HLL sensitivity), Heun/SSP-RK2 with
    ``dt = min(cfl dx / s_max, 0.35 tau)`` (or ``t_end / fixed_nsteps``), and the
    Appendix F ``3Dui`` inversion; raises ``RuntimeError`` if any cell fails to
    invert. The explicit relaxation step limits ``dt`` to ``O(tau)``.

    Parameters
    ----------
    nx : int
        Number of cells on ``[-0.5, 0.5]``.
    r, tau : float
        Resistivity and BDNK relaxation time (code time units, ``tau > 0``).
    t_end, cfl, s_max : float
        Final time, Courant number, HLL signal-speed bound.
    periodic_ic : bool
        Replace the Brio-Wu data by a smooth periodic state (periodic ghosts) for
        temporal convergence studies.
    fixed_nsteps : int or None
        If given, take exactly this many equal steps to ``t_end``.
    initial_state : tuple of 4 ndarrays or None
        Optional custom ``(rho, p, ux, By)`` arrays of shape ``(nx,)``; mutually
        exclusive with ``periodic_ic=True``.

    Returns
    -------
    dict
        Final primitives (``rho``, ``p``, ``ux``, ``By``, comoving ``by``),
        conservation audit (``U0_int``, ``U_end_int``, ``flux_acc``, ``cons_err``),
        ``max_recon_err``, ``superlum_frac`` (fraction of cells whose
        perpendicular linear wavefront speed exceeds ``c``), ``converged`` and
        ``steps``.
    """
    _validate_evolution_params(nx, t_end=t_end, cfl=cfl, s_max=s_max, fixed_nsteps=fixed_nsteps)
    _require_positive_scalar(r, "r")
    _require_positive_scalar(tau, "tau")
    if periodic_ic and initial_state is not None:
        raise ValueError("periodic_ic=True and initial_state cannot both be set")
    gh = 2.0
    dx = 1.0 / nx
    if periodic_ic:
        x = -0.5 + (np.arange(nx, dtype=float) + 0.5) * dx
        ph = 2.0 * np.pi * x
        rho = 1.0 + 0.2 * np.sin(ph)
        p = 0.8 + 0.15 * np.cos(ph)
        ux = 0.3 * np.sin(ph)
        by_com = 0.4 + 0.1 * np.cos(ph)
        By = np.sqrt(1.0 + ux * ux) * by_com
    elif initial_state is not None:
        x = -0.5 + (np.arange(nx, dtype=float) + 0.5) * dx
        rho, p, ux, By = (np.array(a, dtype=float, copy=True) for a in initial_state)
        if not all(a.shape == (nx,) for a in (rho, p, ux, By)):
            raise ValueError(f"initial_state arrays must each have shape ({nx},)")
        by_com = By / np.sqrt(1.0 + ux * ux)
    else:
        x, rho, p, ux, By = brio_wu_initial_state(nx)
        by_com = By.copy()  # static initial state -> b^y = B^y

    def _pad(arr: np.ndarray, ng: int = 2) -> np.ndarray:
        if periodic_ic:
            return np.concatenate([arr[-ng:], arr, arr[:ng]])
        return np.pad(arr, (ng, ng), mode="edge")

    def _p2c_4(r_a, p_a, u_a, B_a, b_a):
        g = np.sqrt(1.0 + u_a * u_a)
        wt = r_a + 2.0 * p_a + b_a * b_a
        return np.stack([r_a * g, wt * g * u_a, wt * g * g - (p_a + 0.5 * b_a * b_a), B_a], axis=0)

    def _c2p_1d(U4, b_a, u_guess):
        n = len(b_a)
        m3 = np.zeros((n, 3), dtype=float)
        m3[:, 0] = U4[1]
        b3 = np.zeros((n, 3), dtype=float)
        b3[:, 1] = b_a
        u0 = np.zeros((n, 3), dtype=float)
        u0[:, 0] = u_guess
        rec = conserved_to_primitive_3dui(U4[0], m3, U4[2], b3, gh, u_init=u0, tol=1.0e-13)
        if not bool(np.all(rec.converged)):
            max_r = float(np.max(rec.max_residual))
            max_rc = float(np.max(rec.recon_residual))
            raise RuntimeError(
                f"One-Form c2p failed on {int(np.sum(~rec.converged))} cells "
                f"(max_res={max_r:.2e}, max_recon={max_rc:.2e})."
            )
        return rec.rho, rec.p, rec.u_vec[:, 0], float(np.max(rec.recon_residual))

    def _stage_rhs(r_a, p_a, u_a, B_a, b_a):
        ng = 2
        rf, pf, uf, Bf, bf = (_pad(z, ng) for z in (r_a, p_a, u_a, B_a, b_a))

        # 1. Hydrodynamic fluxes depend ONLY on instantaneous (rho, p, u, b) (zero time derivs!)
        rl, rr = koren_reconstruct_1d(rf)
        pl, pr = koren_reconstruct_1d(pf)
        ul, ur = koren_reconstruct_1d(uf)
        Bl, Br = koren_reconstruct_1d(Bf)
        bl, br = koren_reconstruct_1d(bf)

        def _hydro_u_and_f(ra, pa, ua, ba):
            gv = np.sqrt(1.0 + ua * ua)
            wt = ra + 2.0 * pa + ba * ba
            pt = pa + 0.5 * ba * ba
            u3_h = np.stack([ra * gv, wt * gv * ua, wt * gv * gv - pt], axis=0)
            f3_h = np.stack([ra * ua, wt * ua * ua + pt, wt * gv * ua], axis=0)
            return u3_h, f3_h

        u3l, f3l = _hydro_u_and_f(rl, pl, ul, bl)
        u3r, f3r = _hydro_u_and_f(rr, pr, ur, br)
        F_hyd = hll_flux(u3l, u3r, f3l, f3r, s_l=-s_max, s_r=s_max)
        div_hyd = -(F_hyd[:, 1:] - F_hyd[:, :-1]) / dx  # exact instantaneous (dD/dt, dm/dt, dE/dt)

        # 2. Exact instantaneous 4x4 linear solve for (drho_dt, dp_dt, du_dt, b_dot) at each cell
        lnt_f = np.log(pf / rf)
        du_dx = (uf[2:] - uf[:-2]) / (2.0 * dx)
        db_dx = (bf[2:] - bf[:-2]) / (2.0 * dx)
        dlnt_dx = (lnt_f[2:] - lnt_f[:-2]) / (2.0 * dx)
        # Interior slices matching cell centers [ng:-ng]
        du_dx_i = du_dx[ng - 1 : ng - 1 + nx]
        db_dx_i = db_dx[ng - 1 : ng - 1 + nx]
        dlnt_dx_i = dlnt_dx[ng - 1 : ng - 1 + nx]

        g_i = np.sqrt(1.0 + u_a * u_a)
        wt_i = r_a + 2.0 * p_a + b_a * b_a
        # Compute J'^{ty}(du_dt=0, dlnt_dt=0, b_dot=0) via one_form_current
        u3_i = np.zeros((nx, 3), dtype=float)
        u3_i[:, 0] = u_a
        b3_i = np.zeros((nx, 3), dtype=float)
        b3_i[:, 1] = b_a
        du4_i = np.zeros((nx, 4, 3), dtype=float)
        du4_i[:, 1, 0] = du_dx_i
        db4_i = np.zeros((nx, 4, 3), dtype=float)
        db4_i[:, 1, 1] = db_dx_i
        dl4_i = np.zeros((nx, 4), dtype=float)
        dl4_i[:, 1] = dlnt_dx_i
        jp_zero_t = one_form_current(u3_i, b3_i, du4_i, db4_i, dl4_i, r, tau)[:, 0, 2]

        # Exact 4x4 system A * [drho_dt, dp_dt, du_dt, b_dot]^T = [dD_dt, dm_dt, dE_dt, B - J'_0]
        a4 = np.zeros((nx, 4, 4), dtype=float)
        a4[:, 0, 0] = g_i
        a4[:, 0, 2] = r_a * u_a / g_i
        a4[:, 1, 0] = g_i * u_a
        a4[:, 1, 1] = 2.0 * g_i * u_a
        a4[:, 1, 2] = wt_i * (g_i + u_a * u_a / g_i)
        a4[:, 1, 3] = 2.0 * b_a * g_i * u_a
        a4[:, 2, 0] = g_i * g_i
        a4[:, 2, 1] = 2.0 * g_i * g_i - 1.0
        a4[:, 2, 2] = 2.0 * wt_i * g_i * u_a
        a4[:, 2, 3] = b_a * (2.0 * g_i * g_i - 1.0)
        a4[:, 3, 0] = -r * u_a * u_a * b_a / r_a
        a4[:, 3, 1] = r * u_a * u_a * b_a / p_a
        a4[:, 3, 2] = tau * u_a * b_a
        a4[:, 3, 3] = tau + (tau - r) * u_a * u_a
        rhs4 = np.stack([div_hyd[0], div_hyd[1], div_hyd[2], B_a - jp_zero_t], axis=-1)
        sol4 = np.linalg.solve(a4, rhs4[..., None])[..., 0]
        du_dt = sol4[:, 2]
        dlnt_dt = sol4[:, 1] / p_a - sol4[:, 0] / r_a
        b_dot = sol4[:, 3]

        # 3. Magnetic flux J^{xy} at faces with reconstructed states & instantaneous derivs
        b_dot_f = _pad(b_dot, ng)
        du_dt_f = _pad(du_dt, ng)
        dlnt_dt_f = _pad(dlnt_dt, ng)
        bdl, bdr = koren_reconstruct_1d(b_dot_f)
        dudt_l, dudt_r = koren_reconstruct_1d(du_dt_f)
        dlt_l, dlt_r = koren_reconstruct_1d(dlnt_dt_f)

        du_dx_f = (uf[ng : ng + nx + 1] - uf[ng - 1 : ng + nx]) / dx
        db_dx_f = (bf[ng : ng + nx + 1] - bf[ng - 1 : ng + nx]) / dx
        dlnt_dx_f = (lnt_f[ng : ng + nx + 1] - lnt_f[ng - 1 : ng + nx]) / dx

        def _jxy_face(ua, ba, bda, dudta, dlta):
            nf = len(ua)
            u3f = np.zeros((nf, 3), dtype=float)
            u3f[:, 0] = ua
            b3f = np.zeros((nf, 3), dtype=float)
            b3f[:, 1] = ba
            du4f = np.zeros((nf, 4, 3), dtype=float)
            du4f[:, 0, 0] = dudta
            du4f[:, 1, 0] = du_dx_f
            db4f = np.zeros((nf, 4, 3), dtype=float)
            db4f[:, 0, 1] = bda
            db4f[:, 1, 1] = db_dx_f
            dl4f = np.zeros((nf, 4), dtype=float)
            dl4f[:, 0] = dlta
            dl4f[:, 1] = dlnt_dx_f
            return one_form_current(u3f, b3f, du4f, db4f, dl4f, r, tau)[:, 1, 2]

        jxy_l = _jxy_face(ul, bl, bdl, dudt_l, dlt_l)
        jxy_r = _jxy_face(ur, br, bdr, dudt_r, dlt_r)
        F_B = hll_flux(Bl, Br, jxy_l, jxy_r, s_l=-s_max, s_r=s_max)
        F_all = np.vstack([F_hyd, F_B[None, :]])
        return F_all, b_dot

    U = _p2c_4(rho, p, ux, By, by_com)
    U0_int = np.sum(U, axis=1) * dx
    flux_acc = np.zeros(4, dtype=float)
    max_recon_err = 0.0
    t = 0.0
    dt_nom = (
        (t_end / fixed_nsteps) if fixed_nsteps is not None else min(cfl * dx / s_max, 0.35 * tau)
    )
    steps = 0
    while (steps < fixed_nsteps) if fixed_nsteps is not None else (t < t_end - 1.0e-14):
        dt = (t_end / fixed_nsteps) if fixed_nsteps is not None else min(dt_nom, t_end - t)
        F1, bd1 = _stage_rhs(rho, p, ux, By, by_com)
        U1 = U - (dt / dx) * (F1[:, 1:] - F1[:, :-1])
        b1 = by_com + dt * bd1
        r1, p1, u1, e1 = _c2p_1d(U1, b1, ux)
        B1 = U1[3]

        F2, bd2 = _stage_rhs(r1, p1, u1, B1, b1)
        U = 0.5 * (U + U1 - (dt / dx) * (F2[:, 1:] - F2[:, :-1]))
        by_com = 0.5 * (by_com + b1 + dt * bd2)
        flux_acc += 0.5 * dt * ((F1[:, -1] - F1[:, 0]) + (F2[:, -1] - F2[:, 0]))
        rho, p, ux, e2 = _c2p_1d(U, by_com, u1)
        By = U[3]
        max_recon_err = max(max_recon_err, e1, e2)
        t += dt
        steps += 1

    # Audit fraction of final cells whose comoving perpendicular wavefront exceeds c
    w_perp2 = np.maximum(
        (2.0 * p + by_com * by_com) / (rho + 2.0 * p + by_com * by_com),
        (r / tau) * (1.0 + (by_com * by_com) / p),
    )
    superlum_frac = float(np.mean(w_perp2 > 1.0 + 1.0e-12))
    U_end_int = np.sum(U, axis=1) * dx
    cons_err = float(np.max(np.abs((U_end_int - U0_int) + flux_acc)))
    return {
        "x": x,
        "rho": rho,
        "p": p,
        "ux": ux,
        "By": By,
        "by": by_com,
        "U0_int": U0_int,
        "U_end_int": U_end_int,
        "flux_acc": flux_acc,
        "cons_err": np.array(cons_err, dtype=float),
        "max_recon_err": np.array(max_recon_err, dtype=float),
        "superlum_frac": np.array(superlum_frac, dtype=float),
        "converged": np.array(1, dtype=np.int8),
        "steps": np.array(steps, dtype=int),
    }


def evolve_brio_wu_imex(
    nx: int,
    eta: float,
    *,
    t_end: float = 0.4,
    cfl: float = 0.3,
    initial_state: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Traditional Maxwell-Ohm resistive RMHD 1D tube with ARS(2,2,2) IMEX-RK2.

    Defaults to the Brio-Wu initial state (:func:`brio_wu_initial_state`), or
    accepts custom ``initial_state = (rho, p, ux, By)`` arrays of length ``nx``
    (``gamma_hat = 2``, initial ``E^z = -v^x B^y`` for moving initial data).

    Evolves ``U = (D, m^x, E, B^y, E^z)`` (lab electric field ``E^z``, total
    energy/momentum including the electromagnetic ``(B^2 + E^2)/2`` and Poynting
    ``-E^z B^y`` terms) with Faraday/Ampère fluxes and the stiff, charge-free
    scalar Ohm source ``d_t E^z = ... - sigma Gamma (E^z + v^x B^y)`` with
    ``sigma = 1 / eta``. Hyperbolic fluxes (Koren + HLL, ``s = +/-1``) are
    explicit and the Ohm source is implicit using the stiffly accurate, L-stable
    :func:`~astrolab.fv_schemes.ars222_tableau` (``ARS222_GAMMA``,
    ``ARS222_DELTA``), so ``dt = cfl dx`` is independent of ``eta``.

    Each implicit stage is solved by a damped fixed-point iteration coupling the
    closed-form ``E^z`` update to the zero-field ``3Dui`` hydrodynamic inversion;
    it raises ``RuntimeError`` if the stage leaves the physical energy cone or the
    residual does not drop below ``1e-12`` within 80 iterations (no clipping).

    Returns
    -------
    dict
        Final ``rho``, ``p``, ``ux``, ``By``, ``Ez``; conservation audit of
        ``(D, m^x, E, B^y)`` (``U0_int``, ``U_end_int``, ``flux_acc``,
        ``cons_err``); ``max_imp_res``, ``max_recon_err`` and ``steps``.
    """
    _validate_evolution_params(nx, t_end=t_end, cfl=cfl)
    _require_positive_scalar(eta, "eta")
    gh = 2.0
    sigma = 1.0 / eta
    dx = 1.0 / nx
    if initial_state is None:
        x, rho, p, ux, By = brio_wu_initial_state(nx)
        Ez = np.zeros(nx, dtype=float)
    else:
        x = -0.5 + (np.arange(nx, dtype=float) + 0.5) * dx
        rho, p, ux, By = (np.array(a, dtype=float, copy=True) for a in initial_state)
        if not all(a.shape == (nx,) for a in (rho, p, ux, By)):
            raise ValueError(f"initial_state arrays must each have shape ({nx},)")
        Ez = -(ux / np.sqrt(1.0 + ux * ux)) * By

    def _p2c_5(r_a, p_a, u_a, B_a, E_a):
        g = np.sqrt(1.0 + u_a * u_a)
        w = r_a + 2.0 * p_a
        D = r_a * g
        mx = w * g * u_a - E_a * B_a
        En = w * g * g - p_a + 0.5 * (B_a * B_a + E_a * E_a)
        return np.stack([D, mx, En, B_a, E_a], axis=0)

    def _flux_5(r_a, p_a, u_a, B_a, E_a):
        g = np.sqrt(1.0 + u_a * u_a)
        w = r_a + 2.0 * p_a
        return np.stack(
            [
                r_a * u_a,
                w * u_a * u_a + p_a + 0.5 * (B_a * B_a + E_a * E_a),
                w * g * u_a - E_a * B_a,
                -E_a,
                -B_a,
            ],
            axis=0,
        )

    def _solve_implicit_stage(U5_star, dt_imp, u_guess):
        """Tightly solve E_z = E_z* - dt_imp*sigma*Gamma*(E_z + v_x*B_y) without silent clipping."""
        D, mx_tot, E_tot, B_a, Ez_star = U5_star
        u_cur = u_guess.copy()
        Ez_cur = Ez_star.copy()
        r_new = np.empty_like(D)
        p_new = np.empty_like(D)
        imp_res = np.inf
        recon_err = np.inf
        converged = False
        for _ in range(80):
            g = np.sqrt(1.0 + u_cur * u_cur)
            vx = u_cur / g
            fac = dt_imp * sigma * g
            Ez_new = (Ez_star - fac * vx * B_a) / (1.0 + fac)
            mx_fl = mx_tot + Ez_new * B_a
            E_fl = E_tot - 0.5 * (B_a * B_a + Ez_new * Ez_new)
            if np.any(E_fl <= D) or np.any(np.abs(mx_fl) >= E_fl):
                raise RuntimeError("IMEX implicit stage exited physical fluid energy cone.")
            r_new, p_new, u_new, ok_h, recon_err = _hydro_1d_rec(D, mx_fl, E_fl, gh, u_cur)
            if not ok_h:
                raise RuntimeError(f"IMEX hydro recovery failed (recon_err={recon_err:.2e}).")
            # Evaluate exact implicit stage residual on (u_new, Ez_new)
            g_n = np.sqrt(1.0 + u_new * u_new)
            vx_n = u_new / g_n
            res_ez = Ez_new - Ez_star + dt_imp * sigma * g_n * (Ez_new + vx_n * B_a)
            ez_scale = np.maximum(1.0, np.abs(Ez_star) + dt_imp * sigma * g_n * np.abs(B_a))
            imp_res = float(np.max(np.abs(res_ez) / ez_scale))
            step_du = float(np.max(np.abs(u_new - u_cur)))
            step_ez = float(np.max(np.abs(Ez_new - Ez_cur)))
            if imp_res < 1.0e-12 and step_du < 1.0e-12 and step_ez < 1.0e-12:
                Ez_cur, u_cur = Ez_new, u_new
                converged = True
                break
            u_cur = u_cur + 0.75 * (u_new - u_cur)
            Ez_cur = Ez_new
        if not converged:
            raise RuntimeError(f"IMEX implicit stage did not converge (imp_res={imp_res:.2e}).")
        g = np.sqrt(1.0 + u_cur * u_cur)
        source_ez = -sigma * g * (Ez_cur + (u_cur / g) * B_a)
        return r_new, p_new, u_cur, Ez_cur, source_ez, imp_res, recon_err

    def _explicit_div(r_a, p_a, u_a, B_a, E_a):
        rl, rr = koren_reconstruct_1d(_pad_const(r_a))
        pl, pr = koren_reconstruct_1d(_pad_const(p_a))
        ul, ur = koren_reconstruct_1d(_pad_const(u_a))
        Bl, Br = koren_reconstruct_1d(_pad_const(B_a))
        El, Er = koren_reconstruct_1d(_pad_const(E_a))
        return hll_flux(
            _p2c_5(rl, pl, ul, Bl, El),
            _p2c_5(rr, pr, ur, Br, Er),
            _flux_5(rl, pl, ul, Bl, El),
            _flux_5(rr, pr, ur, Br, Er),
        )

    # Stiffly accurate L-stable ARS(2,2,2) IMEX-RK2 (Ascher, Ruuth & Spiteri 1997)
    gam_im = ARS222_GAMMA
    delta_im = ARS222_DELTA
    U = _p2c_5(rho, p, ux, By, Ez)
    U0_int = np.sum(U[:4], axis=1) * dx
    flux_acc = np.zeros(4, dtype=float)
    max_imp_res = 0.0
    max_recon_err = 0.0
    t = 0.0
    dt_nom = cfl * dx
    steps = 0
    while t < t_end - 1.0e-14:
        dt = min(dt_nom, t_end - t)
        F0 = _explicit_div(rho, p, ux, By, Ez)
        div0 = -(F0[:, 1:] - F0[:, :-1]) / dx

        U1_star = U + gam_im * dt * div0
        r1, p1, u1, E1, S1, ir1, er1 = _solve_implicit_stage(U1_star, gam_im * dt, ux)
        B1 = U1_star[3]
        F1 = _explicit_div(r1, p1, u1, B1, E1)
        div1 = -(F1[:, 1:] - F1[:, :-1]) / dx

        U2_star = U + dt * (delta_im * div0 + (1.0 - delta_im) * div1)
        U2_star[4] += (1.0 - gam_im) * dt * S1
        rho, p, ux, Ez, S2, ir2, er2 = _solve_implicit_stage(U2_star, gam_im * dt, u1)
        U = U2_star.copy()
        U[4] = Ez
        By = U[3]
        flux_acc += dt * (
            delta_im * (F0[:4, -1] - F0[:4, 0]) + (1.0 - delta_im) * (F1[:4, -1] - F1[:4, 0])
        )
        max_imp_res = max(max_imp_res, ir1, ir2)
        max_recon_err = max(max_recon_err, er1, er2)
        t += dt
        steps += 1

    U_end_int = np.sum(U[:4], axis=1) * dx
    cons_err = float(np.max(np.abs((U_end_int - U0_int) + flux_acc)))
    return {
        "x": x,
        "rho": rho,
        "p": p,
        "ux": ux,
        "By": By,
        "Ez": Ez,
        "U0_int": U0_int,
        "U_end_int": U_end_int,
        "flux_acc": flux_acc,
        "cons_err": np.array(cons_err, dtype=float),
        "max_imp_res": np.array(max_imp_res, dtype=float),
        "max_recon_err": np.array(max_recon_err, dtype=float),
        "steps": np.array(steps, dtype=int),
    }
