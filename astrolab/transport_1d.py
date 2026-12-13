"""Conservative 1D advection-diffusion-cooling PDE transport and PSF projection.

Solves the 1D Fokker-Planck conservation law for cross-section-integrated
line density `N(E, z, t) = d^2 N / (dz dE)` in `cm^-1 erg^-1`:

    dN/dt + d/dz [v(z) N - D(E) dN/dz] + d/dE [-b(E) N] = Q(E, z, t)

using Strang operator splitting:
- Spatial advection-diffusion: implicit backward-Euler finite-volume scheme with
  Scharfetter-Gummel (exponentially fitted) face fluxes, pre-factorized once per
  run via `scipy.sparse.linalg.splu`. Unconditionally non-negative (M-matrix) for
  all Peclet numbers, second-order centered when Pe << 1, and exact upwind as D -> 0.
- Continuous energy cooling: exact conservative semi-Lagrangian characteristic
  backtracking remap along `tau(E) = int_E^{E_top} dE' / b(E')`, yielding a
  sparse column-stochastic matrix with zero CFL restriction and exact tracking
  of low-energy outflow below `E_min`.

Also provides flux-conserving 1D Gaussian PSF bin integration and spatial moments.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import csc_matrix, csr_matrix, diags, eye
from scipy.sparse.linalg import splu
from scipy.special import ndtr

FloatArray = NDArray[np.float64]

_INV_SQRT_2PI: float = 1.0 / np.sqrt(2.0 * np.pi)


def bernoulli_function(x: ArrayLike) -> FloatArray:
    """Overflow- and cancellation-safe Bernoulli function `B(x) = x / (exp(x) - 1)`.

    Properties:
    - `B(0) = 1`, `B(-x) - B(x) = x`, `B(x) > 0` for all finite real `x`.
    - `B(x) -> 0` as `x -> +inf`, `B(x) ~ -x` as `x -> -inf`.
    """
    arr = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("x must contain finite values")

    out = np.empty_like(arr, dtype=np.float64)
    small = np.abs(arr) < 1e-4
    large_pos = arr > 500.0
    large_neg = arr < -500.0
    mid = ~(small | large_pos | large_neg)

    xs = arr[small]
    out[small] = 1.0 - 0.5 * xs + (xs * xs) / 12.0 - (xs**4) / 720.0
    out[large_pos] = 0.0
    out[large_neg] = -arr[large_neg]
    xm = arr[mid]
    out[mid] = xm / np.expm1(xm)
    return out


def _piecewise_cooling_tau(
    energy_edges_erg: FloatArray,
    loss_rate_edges_erg_s: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Compute exact piecewise power-law cooling time `tau(E)` from `E[-1]` downward."""
    ln_e = np.log(energy_edges_erg)
    dln_e = np.diff(ln_e)
    p_b = np.log(loss_rate_edges_erg_s[1:] / loss_rate_edges_erg_s[:-1]) / dln_e

    dtau = np.empty_like(dln_e)
    near_one = np.abs(p_b - 1.0) < 1e-7
    dtau[near_one] = (
        energy_edges_erg[:-1][near_one] / loss_rate_edges_erg_s[:-1][near_one]
    ) * dln_e[near_one]
    om_p = 1.0 - p_b[~near_one]
    ratio_e = energy_edges_erg[1:][~near_one] / energy_edges_erg[:-1][~near_one]
    dtau[~near_one] = (
        (energy_edges_erg[:-1][~near_one] / loss_rate_edges_erg_s[:-1][~near_one])
        * (ratio_e**om_p - 1.0)
        / om_p
    )

    tau = np.zeros_like(energy_edges_erg)
    tau[:-1] = np.cumsum(dtau[::-1])[::-1]
    return tau, p_b, ln_e


def build_cooling_remap_matrix(
    energy_edges_erg: ArrayLike,
    loss_rate_edges_erg_s: ArrayLike,
    dt_s: float,
) -> tuple[csr_matrix, FloatArray]:
    """Build exact conservative sparse cooling remap matrix `R(dt)` and outflow vector.

    For cell particle inventories `M` on `N_E` energy cells, one pure cooling step
    of duration `dt_s` maps `M_new = R @ M` while `outflow_frac @ M` exits through
    the lower boundary `E_0`.

    Constructed directly in the cooling-time coordinate `tau(E) = int_E^{E_top} dE'/b(E')`,
    where continuous cooling is exact unit-speed translation `tau -> tau + dt_s`.
    Source cell `i` spans `[tau_{i+1}, tau_i]` with width `dtau_i = tau_i - tau_{i+1}`
    and maps onto target cells via exact interval overlap in `tau`. Every column `i`
    satisfies `sum(R[:, i]) + outflow_frac[i] == 1.0` to machine precision, with
    `R >= 0`, exact cell-center cooling rate scaling `dtau_i = dE_i / b(E_c)` for
    quadratic losses, and zero CFL restriction.
    """
    edges = np.asarray(energy_edges_erg, dtype=np.float64)
    b_edges = np.asarray(loss_rate_edges_erg_s, dtype=np.float64)
    dt = float(dt_s)
    if edges.ndim != 1 or edges.size < 2 or not np.all(np.diff(edges) > 0.0):
        raise ValueError("energy_edges_erg must be a strictly increasing 1D array (len >= 2)")
    if np.any(edges <= 0.0) or not np.all(np.isfinite(edges)):
        raise ValueError("energy_edges_erg must be finite and strictly positive")
    if b_edges.shape != edges.shape or not np.all(np.isfinite(b_edges)) or np.any(b_edges < 0.0):
        raise ValueError("loss_rate_edges_erg_s must match energy_edges_erg and be >= 0")
    if not np.isfinite(dt) or dt < 0.0:
        raise ValueError("dt_s must be finite and non-negative")

    n_e = edges.size - 1
    if dt == 0.0 or np.all(b_edges == 0.0):
        return eye(n_e, format="csr", dtype=np.float64), np.zeros(n_e, dtype=np.float64)
    if np.any(b_edges <= 0.0):
        raise ValueError("loss_rate_edges_erg_s must be either all zero or strictly positive")

    tau_edges, _, _ = _piecewise_cooling_tau(edges, b_edges)
    # Source cell i occupies [lo_src[i], hi_src[i]] = [tau[i+1], tau[i]] (decreasing with i).
    lo_src = tau_edges[1:]
    hi_src = tau_edges[:-1]
    dtau = hi_src - lo_src

    # Outflow below E_0 (tau > tau_0) originates from source tau in [tau_0 - dt, tau_0].
    out_lo = tau_edges[0] - dt
    out_overlap = np.maximum(0.0, np.minimum(hi_src, tau_edges[0]) - np.maximum(lo_src, out_lo))
    outflow_frac = np.clip(out_overlap / dtau, 0.0, 1.0)

    # Target cell m occupies [tau[m+1], tau[m]], with pre-image [tau[m+1] - dt, tau[m] - dt].
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []

    for m in range(n_e):
        t_lo = float(tau_edges[m + 1]) - dt
        t_hi = float(tau_edges[m]) - dt
        if t_hi <= 0.0:
            continue
        t_lo = max(t_lo, 0.0)
        overlap = np.maximum(0.0, np.minimum(hi_src, t_hi) - np.maximum(lo_src, t_lo))
        nz = np.flatnonzero(overlap > 0.0)
        for i in nz:
            rows.append(m)
            cols.append(int(i))
            data.append(float(overlap[i] / dtau[i]))

    remap = csr_matrix((data, (rows, cols)), shape=(n_e, n_e), dtype=np.float64)
    return remap, outflow_frac


def _build_spatial_operator(
    n_z: int,
    dz_cm: float,
    velocity_faces_cm_s: FloatArray,
    diffusion_cm2_s: FloatArray,
    dt_s: float,
    z_boundary: str,
) -> tuple[csc_matrix, FloatArray, FloatArray]:
    """Assemble block-diagonal implicit spatial matrix `I + dt * L_z` for all `N_E`.

    Returns `(matrix_csc, left_outflow_rate, right_outflow_rate)` where outflow
    rates have shape `(N_E,)` in `s^-1`.
    """
    if z_boundary != "open":
        raise ValueError(f"unsupported z_boundary={z_boundary!r}; expected 'open'")

    n_e = diffusion_cm2_s.size
    n_tot = n_e * n_z

    # Face flux coefficients c_plus[i, f] (left->right) and c_minus[i, f] (right->left) in s^-1.
    c_plus = np.zeros((n_e, n_z + 1), dtype=np.float64)
    c_minus = np.zeros((n_e, n_z + 1), dtype=np.float64)

    pos_d = diffusion_cm2_s > 0.0
    if np.any(pos_d):
        d_pos = diffusion_cm2_s[pos_d][:, None]
        pe = (velocity_faces_cm_s[None, :] * dz_cm) / d_pos
        scale = d_pos / (dz_cm * dz_cm)
        c_plus[pos_d, :] = scale * bernoulli_function(-pe)
        c_minus[pos_d, :] = scale * bernoulli_function(pe)

    zero_d = ~pos_d
    if np.any(zero_d):
        v_pos = np.maximum(velocity_faces_cm_s, 0.0) / dz_cm
        v_neg = np.maximum(-velocity_faces_cm_s, 0.0) / dz_cm
        c_plus[zero_d, :] = v_pos[None, :]
        c_minus[zero_d, :] = v_neg[None, :]

    # Open exterior boundaries (ghost density = 0 outside domain):
    # Left face (f=0): outflow to left is c_minus[:, 0] * M[:, 0] (zero inflow).
    # Right face (f=n_z): outflow to right is c_plus[:, n_z] * M[:, n_z-1] (zero inflow).
    left_out_rate = c_minus[:, 0].copy()
    right_out_rate = c_plus[:, n_z].copy()

    # For each energy block i, tridiagonal operator L_z acting on M[i, :] satisfies:
    # (L_z M)_j = (c_plus_{j+1} + c_minus_j) M_j - c_plus_j M_{j-1} - c_minus_{j+1} M_{j+1}
    # with c_plus_0 M_{-1} = 0 and c_minus_{n_z} M_{n_z} = 0 at exterior boundaries.
    diag_main = 1.0 + dt_s * (c_plus[:, 1:] + c_minus[:, :-1])  # (n_e, n_z)
    diag_lower = -dt_s * c_plus[:, 1:n_z]  # (n_e, n_z - 1) connects j -> j-1
    diag_upper = -dt_s * c_minus[:, 1:n_z]  # (n_e, n_z - 1) connects j -> j+1

    main_flat = diag_main.reshape(n_tot)
    lower_flat = np.zeros(n_tot - 1, dtype=np.float64)
    upper_flat = np.zeros(n_tot - 1, dtype=np.float64)

    # Fill intra-block off-diagonals while leaving inter-block entries strictly zero.
    idx_e = np.arange(n_e)[:, None]
    idx_j = np.arange(n_z - 1)[None, :]
    flat_pos = (idx_e * n_z + idx_j).ravel()
    lower_flat[flat_pos] = diag_lower.ravel()
    upper_flat[flat_pos] = diag_upper.ravel()

    mat = diags([lower_flat, main_flat, upper_flat], offsets=[-1, 0, 1], format="csc")
    return mat, left_out_rate, right_out_rate


def solve_advection_diffusion_cooling_1d(
    z_edges_cm: ArrayLike,
    energy_edges_erg: ArrayLike,
    velocity_faces_cm_s: ArrayLike,
    diffusion_cm2_s: ArrayLike,
    loss_rate_edges_erg_s: ArrayLike,
    source_rate_per_cell: ArrayLike,
    total_time_s: float,
    n_steps: int,
    z_boundary: str = "open",
    splitting: str = "strang",
    initial_cell_number: ArrayLike | None = None,
) -> dict[str, object]:
    """Solve finite-age 1D advection-diffusion-cooling transport conservatively.

    Parameters
    ----------
    z_edges_cm : array_like, shape `(N_z + 1,)`
        Uniformly spaced spatial cell edges in cm.
    energy_edges_erg : array_like, shape `(N_E + 1,)`
        Strictly increasing energy cell edges in erg (typically log-spaced).
    velocity_faces_cm_s : array_like, shape `(N_z + 1,)`
        Advection velocity `v(z)` evaluated on spatial faces in `cm s^-1`.
    diffusion_cm2_s : array_like, shape `(N_E,)`
        Spatially uniform diffusion coefficient `D(E) >= 0` per energy cell in `cm^2 s^-1`.
    loss_rate_edges_erg_s : array_like, shape `(N_E + 1,)`
        Continuous radiative/adiabatic loss rate `b(E) = -dE/dt >= 0` at energy edges in `erg s^-1`.
    source_rate_per_cell : array_like, shape `(N_E, N_z)`
        Constant injection rate per cell in `s^-1` (`int_{cell} Q(E, z) dE dz`).
    total_time_s : float
        Total evolution duration `T > 0` in seconds.
    n_steps : int
        Number of uniform time steps (`>= 1`).
    z_boundary : str, optional
        Spatial boundary condition (currently `"open"` absorbing exterior).
    splitting : str, optional
        Operator splitting scheme: `"strang"` (second-order) or `"lie"` (first-order).
    initial_cell_number : array_like or None, optional
        Optional initial particle counts per `(E, z)` cell (`shape (N_E, N_z)`).

    Returns
    -------
    dict
        Contains `density` (`cm^-1 erg^-1`), `cell_number`, `z_centers_cm`,
        `energy_centers_erg`, `energy_mean_erg`, and `ledger` (exact number &
        energy conservation diagnostics).
    """
    z_edges = np.asarray(z_edges_cm, dtype=np.float64)
    e_edges = np.asarray(energy_edges_erg, dtype=np.float64)
    v_faces = np.asarray(velocity_faces_cm_s, dtype=np.float64)
    d_arr = np.asarray(diffusion_cm2_s, dtype=np.float64)
    b_edges = np.asarray(loss_rate_edges_erg_s, dtype=np.float64)
    src = np.asarray(source_rate_per_cell, dtype=np.float64)

    if z_edges.ndim != 1 or z_edges.size < 2 or not np.all(np.diff(z_edges) > 0.0):
        raise ValueError("z_edges_cm must be strictly increasing with length >= 2")
    dz_arr = np.diff(z_edges)
    dz = float(dz_arr[0])
    if not np.allclose(dz_arr, dz, rtol=1e-6, atol=0.0):
        raise ValueError("z_edges_cm must be uniformly spaced")

    if e_edges.ndim != 1 or e_edges.size < 2 or not np.all(np.diff(e_edges) > 0.0):
        raise ValueError("energy_edges_erg must be strictly increasing with length >= 2")
    if np.any(e_edges <= 0.0):
        raise ValueError("energy_edges_erg must be strictly positive")

    n_z = z_edges.size - 1
    n_e = e_edges.size - 1

    if v_faces.shape != (n_z + 1,) or not np.all(np.isfinite(v_faces)):
        raise ValueError("velocity_faces_cm_s must have shape (N_z + 1,) and be finite")
    if d_arr.shape != (n_e,) or not np.all(np.isfinite(d_arr)) or np.any(d_arr < 0.0):
        raise ValueError("diffusion_cm2_s must have shape (N_E,) and be finite >= 0")
    if b_edges.shape != (n_e + 1,) or not np.all(np.isfinite(b_edges)) or np.any(b_edges < 0.0):
        raise ValueError("loss_rate_edges_erg_s must have shape (N_E + 1,) and be finite >= 0")
    if src.shape != (n_e, n_z) or not np.all(np.isfinite(src)) or np.any(src < 0.0):
        raise ValueError("source_rate_per_cell must have shape (N_E, N_z) and be finite >= 0")

    t_tot = float(total_time_s)
    steps = int(n_steps)
    if not np.isfinite(t_tot) or t_tot <= 0.0:
        raise ValueError("total_time_s must be finite and strictly positive")
    if steps < 1:
        raise ValueError("n_steps must be >= 1")
    if splitting not in ("strang", "lie"):
        raise ValueError("splitting must be 'strang' or 'lie'")

    if initial_cell_number is None:
        m_state = np.zeros((n_e, n_z), dtype=np.float64)
    else:
        m_state = np.array(initial_cell_number, dtype=np.float64, copy=True)
        if m_state.shape != (n_e, n_z) or not np.all(np.isfinite(m_state)) or np.any(m_state < 0.0):
            raise ValueError("initial_cell_number must have shape (N_E, N_z) and be finite >= 0")

    dt = t_tot / steps
    de_arr = np.diff(e_edges)
    dln_e = np.diff(np.log(e_edges))
    # Exact mean energy of a uniform-in-ln(E) distribution in each cell.
    e_mean = de_arr / dln_e
    e_centers = np.sqrt(e_edges[:-1] * e_edges[1:])
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
    e_min = float(e_edges[0])

    # Pre-factorize spatial operator once.
    spatial_mat, left_out_rate, right_out_rate = _build_spatial_operator(
        n_z=n_z,
        dz_cm=dz,
        velocity_faces_cm_s=v_faces,
        diffusion_cm2_s=d_arr,
        dt_s=dt,
        z_boundary=z_boundary,
    )
    spatial_lu = splu(spatial_mat)

    # Precompute cooling remap matrix once.
    dt_cool = 0.5 * dt if splitting == "strang" else dt
    remap_cool, outflow_cool = build_cooling_remap_matrix(e_edges, b_edges, dt_cool)

    # Also evaluate cell-center loss rate for independent continuous radiation estimate.
    b_centers = (
        np.sqrt(b_edges[:-1] * b_edges[1:])
        if np.all(b_edges > 0.0)
        else 0.5 * (b_edges[:-1] + b_edges[1:])
    )

    n_initial = float(np.sum(m_state))
    e_initial = float(np.sum(e_mean[:, None] * m_state))
    n_injected = float(np.sum(src) * t_tot)
    e_injected = float(np.sum(e_mean[:, None] * src) * t_tot)

    n_esc_left = 0.0
    n_esc_right = 0.0
    n_cooled_out = 0.0
    e_esc_spatial = 0.0
    e_cooled_out = 0.0
    e_radiated_discrete = 0.0
    e_radiated_continuous = 0.0

    half_src = 0.5 * dt * src
    full_src = dt * src

    def _apply_cooling(state: FloatArray) -> FloatArray:
        nonlocal n_cooled_out, e_cooled_out, e_radiated_discrete, e_radiated_continuous
        sum_before = np.sum(state, axis=1)
        e_before = float(np.dot(e_mean, sum_before))
        p_before = float(np.dot(b_centers, sum_before))
        out_n_per_e = outflow_cool * sum_before
        dn_out = float(np.sum(out_n_per_e))
        next_state = remap_cool @ state
        sum_after = np.sum(next_state, axis=1)
        e_after = float(np.dot(e_mean, sum_after))
        p_after = float(np.dot(b_centers, sum_after))
        de_out = e_min * dn_out
        n_cooled_out += dn_out
        e_cooled_out += de_out
        e_radiated_discrete += max(e_before - e_after - de_out, 0.0)
        e_radiated_continuous += 0.5 * dt_cool * (p_before + p_after)
        return next_state

    def _apply_spatial(state: FloatArray) -> FloatArray:
        nonlocal n_esc_left, n_esc_right, e_esc_spatial
        sol_flat = spatial_lu.solve(state.ravel())
        next_state = sol_flat.reshape((n_e, n_z))
        # Guard only against sub-machine-epsilon negative roundoff from sparse LU.
        min_val = float(np.min(next_state))
        if min_val < -1e-12 * max(float(np.max(next_state)), 1.0):
            raise RuntimeError(
                f"spatial solve produced significant negative density: {min_val:.3e}"
            )
        if min_val < 0.0:
            next_state = np.maximum(next_state, 0.0)

        dn_left_vec = dt * left_out_rate * next_state[:, 0]
        dn_right_vec = dt * right_out_rate * next_state[:, -1]
        n_esc_left += float(np.sum(dn_left_vec))
        n_esc_right += float(np.sum(dn_right_vec))
        e_esc_spatial += float(np.dot(e_mean, dn_left_vec + dn_right_vec))
        return next_state

    for _ in range(steps):
        if splitting == "strang":
            m_state = _apply_cooling(m_state)
            m_state = m_state + half_src
            m_state = _apply_spatial(m_state)
            m_state = m_state + half_src
            m_state = _apply_cooling(m_state)
        else:
            m_state = m_state + full_src
            m_state = _apply_cooling(m_state)
            m_state = _apply_spatial(m_state)

    n_stored = float(np.sum(m_state))
    e_stored = float(np.sum(e_mean[:, None] * m_state))

    n_budget = n_initial + n_injected
    n_accounted = n_stored + n_esc_left + n_esc_right + n_cooled_out
    rel_n_err = abs(n_accounted - n_budget) / n_budget if n_budget > 0.0 else 0.0

    e_budget = e_initial + e_injected
    e_accounted_discrete = e_stored + e_radiated_discrete + e_esc_spatial + e_cooled_out
    e_accounted_cont = e_stored + e_radiated_continuous + e_esc_spatial + e_cooled_out
    rel_e_err_discrete = abs(e_accounted_discrete - e_budget) / e_budget if e_budget > 0.0 else 0.0
    rel_e_err_cont = abs(e_accounted_cont - e_budget) / e_budget if e_budget > 0.0 else 0.0

    density = m_state / (de_arr[:, None] * dz)

    return {
        "density": density,
        "cell_number": m_state,
        "z_centers_cm": z_centers,
        "energy_centers_erg": e_centers,
        "energy_mean_erg": e_mean,
        "ledger": {
            "n_initial": n_initial,
            "n_injected": n_injected,
            "n_stored": n_stored,
            "n_escaped_left": n_esc_left,
            "n_escaped_right": n_esc_right,
            "n_cooled_below_emin": n_cooled_out,
            "relative_number_error": rel_n_err,
            "e_initial": e_initial,
            "e_injected": e_injected,
            "e_stored": e_stored,
            "e_radiated_discrete": e_radiated_discrete,
            "e_radiated_continuous": e_radiated_continuous,
            "e_escaped_spatial": e_esc_spatial,
            "e_cooled_below_emin": e_cooled_out,
            "relative_energy_discrete_error": rel_e_err_discrete,
            "relative_energy_continuous_error": rel_e_err_cont,
        },
    }


def _gaussian_cdf_antiderivative(delta: FloatArray, sigma: float) -> FloatArray:
    """Evaluate `H(delta; sigma) = sigma * [u * ndtr(u) + phi(u)]` with `u = delta / sigma`.

    Satisfies `dH/d(delta) = ndtr(delta / sigma)` and reduces cleanly to
    `max(delta, 0)` as `sigma -> 0` or `|delta / sigma| > 35`.
    """
    u = delta / sigma
    out = np.empty_like(u, dtype=np.float64)
    pos_tail = u > 35.0
    neg_tail = u < -35.0
    mid = ~(pos_tail | neg_tail)

    out[pos_tail] = delta[pos_tail]
    out[neg_tail] = 0.0
    um = u[mid]
    out[mid] = sigma * (um * ndtr(um) + _INV_SQRT_2PI * np.exp(-0.5 * um * um))
    return out


def convolve_profile_gaussian_bins(
    x_edges: ArrayLike,
    profile_density: ArrayLike,
    bin_edges: ArrayLike,
    sigma_psf: float,
) -> FloatArray:
    """Exact flux-conserving Gaussian PSF convolution integrated over target bins.

    Given a piecewise-constant line density `profile_density` (flux per unit `x`)
    on cells bounded by `x_edges`, computes the exact bin-integrated flux:
        F_k = int_{b_k}^{b_{k+1}} (G_{sigma} * p)(y) dy
    using the closed-form rectangle integral of a Gaussian kernel.

    Conserves total flux to machine precision when `bin_edges` spans the support
    and handles `sigma_psf == 0` via exact geometric cell-bin overlap.
    """
    xe = np.asarray(x_edges, dtype=np.float64)
    prof = np.asarray(profile_density, dtype=np.float64)
    be = np.asarray(bin_edges, dtype=np.float64)
    sigma = float(sigma_psf)

    if xe.ndim != 1 or xe.size < 2 or not np.all(np.diff(xe) > 0.0):
        raise ValueError("x_edges must be strictly increasing with length >= 2")
    if be.ndim != 1 or be.size < 2 or not np.all(np.diff(be) > 0.0):
        raise ValueError("bin_edges must be strictly increasing with length >= 2")
    if prof.shape != (xe.size - 1,) or not np.all(np.isfinite(prof)):
        raise ValueError("profile_density must match x_edges cell count and be finite")
    if not np.isfinite(sigma) or sigma < 0.0:
        raise ValueError("sigma_psf must be finite and non-negative")

    a = xe[:-1][None, :]  # (1, N_x)
    b = xe[1:][None, :]
    c = be[:-1][:, None]  # (N_bin, 1)
    d = be[1:][:, None]

    if sigma == 0.0:
        overlap = np.maximum(0.0, np.minimum(b, d) - np.maximum(a, c))
        return overlap @ prof

    # When c >= b (entire bin to the right of source cell), all four arguments are >= 0;
    # using H(delta) = delta + H(-delta) cancels the linear delta term identically and
    # avoids 1e-16 floating-point cancellation in the far positive Gaussian tail.
    right_tail = c >= b
    d_da = np.where(right_tail, -(d - a), d - a)
    d_ca = np.where(right_tail, -(c - a), c - a)
    d_db = np.where(right_tail, -(d - b), d - b)
    d_cb = np.where(right_tail, -(c - b), c - b)

    kernel_rect = (
        _gaussian_cdf_antiderivative(d_da, sigma)
        - _gaussian_cdf_antiderivative(d_ca, sigma)
        - _gaussian_cdf_antiderivative(d_db, sigma)
        + _gaussian_cdf_antiderivative(d_cb, sigma)
    )
    # Guard only against sub-machine-epsilon negative roundoff in overlap boundaries.
    kernel_rect = np.maximum(kernel_rect, 0.0)
    return kernel_rect @ prof


def profile_spatial_moments(
    x_centers: ArrayLike,
    profile_density: ArrayLike,
    outward_sign: float = 1.0,
) -> dict[str, float | int | None]:
    """Compute spatial moments, mode, and downstream `1/e` scale of a 1D profile.

    Parameters
    ----------
    x_centers : array_like
        Strictly increasing spatial coordinates.
    profile_density : array_like
        Non-negative profile density (flux per unit `x` or per uniform bin).
    outward_sign : float, optional
        `+1.0` to search downstream toward increasing `x`, `-1.0` toward decreasing `x`.
    """
    xc = np.asarray(x_centers, dtype=np.float64)
    prof = np.asarray(profile_density, dtype=np.float64)
    if xc.ndim != 1 or xc.size < 2 or not np.all(np.diff(xc) > 0.0):
        raise ValueError("x_centers must be strictly increasing with length >= 2")
    if prof.shape != xc.shape or not np.all(np.isfinite(prof)) or np.any(prof < 0.0):
        raise ValueError("profile_density must match x_centers and be finite >= 0")
    if outward_sign not in (1.0, -1.0):
        raise ValueError("outward_sign must be +1.0 or -1.0")

    dx = np.diff(xc)
    w = np.zeros_like(xc)
    w[0] = 0.5 * dx[0]
    w[-1] = 0.5 * dx[-1]
    if xc.size > 2:
        w[1:-1] = 0.5 * (dx[:-1] + dx[1:])

    total = float(np.sum(w * prof))
    if total <= 0.0:
        raise ValueError("profile_density must have strictly positive total integral")

    centroid = float(np.sum(w * prof * xc) / total)
    var = max(float(np.sum(w * prof * ((xc - centroid) ** 2)) / total), 0.0)
    std = float(np.sqrt(var))

    peak_idx = int(np.argmax(prof))
    mode = float(xc[peak_idx])
    peak_val = float(prof[peak_idx])
    target = peak_val / np.e

    # Order coordinates outward from the mode.
    if outward_sign > 0.0:
        x_out = xc[peak_idx:]
        p_out = prof[peak_idx:]
    else:
        x_out = xc[: peak_idx + 1][::-1]
        p_out = prof[: peak_idx + 1][::-1]

    crossings: list[float] = []
    for k in range(p_out.size - 1):
        p0, p1 = float(p_out[k]), float(p_out[k + 1])
        if (p0 >= target and p1 < target) or (p0 > target and p1 <= target):
            frac = (target - p0) / (p1 - p0) if p1 != p0 else 0.0
            x_cross = float(x_out[k] + frac * (x_out[k + 1] - x_out[k]))
            crossings.append(abs(x_cross - mode))

    return {
        "total_flux": total,
        "centroid": centroid,
        "std": std,
        "mode": mode,
        "peak_value": peak_val,
        "downstream_e_fold": crossings[0] if crossings else None,
        "n_e_fold_crossings": len(crossings),
    }
