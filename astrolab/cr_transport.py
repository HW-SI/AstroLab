"""Steady-state cosmic-ray transport in a thin source disk embedded in a diffusive halo.

Model (Thoudam & Hoerandel 2014 class): cylindrical geometry, homogeneous diffusion
coefficient ``D(p)`` in a halo bounded by absorbing planes ``z = +-H``, and sources,
catastrophic losses and weak-shock re-acceleration confined to the plane ``z = 0``:

    div(D grad N) - [n v sigma + zeta] delta(z) N
        + [zeta s p^-s int_{p0}^p N(u) u^(s-1) du] delta(z) = -nu(r) Q(p) delta(z).

With a 2D Hankel transform in the plane, each radial wavenumber ``k`` obeys a
one-dimensional momentum problem with the disk response

    L_k(p) = 2 D k coth(k H) + n v sigma(p) + zeta              [cm s^-1],

and the midplane density at radius ``r`` is

    N(r, p) = int_0^inf k dk S(k) B_k(p) / L_k(p),
    S(k)    = int_0^R r' nu(r') K(k, r, r') dr'.

The 2 pi of ``d^2r' = 2 pi r' dr'`` cancels the ``(2 pi)^-1`` left after the angular
integral of the 2D inverse Fourier transform, so no explicit ``2 pi`` appears.

Units: radii in kpc, wavenumbers in kpc^-1, surface source density ``nu`` in kpc^-2,
``D`` in cm^2 s^-1, rates ``n v sigma`` and ``zeta`` in cm s^-1, momentum per nucleon in
GeV/c, and the per-source injection ``Q(p)`` in s^-1 (GeV/c)^-1.  The returned density is
in cm^-3 (GeV/c)^-1; the only conversion is ``nu -> nu / KPC_TO_CM**2`` because the
``k dk r' dr'`` measure is dimensionless.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import j0

from astrolab.cr_kinematics import KPC_TO_CM

FloatArray = NDArray[np.float64]
KERNELS = ("azimuthal_average", "printed_difference")
_SMALL_KH = 1.0e-4


def _array(name: str, value: ArrayLike, *, positive: bool = False) -> FloatArray:
    """Return a finite float64 array, non-negative (or strictly positive)."""
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite.")
    if positive and np.any(arr <= 0.0):
        raise ValueError(f"{name} must be strictly positive.")
    if not positive and np.any(arr < 0.0):
        raise ValueError(f"{name} must be non-negative.")
    return arr


def _grid(name: str, value: ArrayLike, *, positive: bool = False) -> FloatArray:
    """Return a one-dimensional strictly increasing grid."""
    arr = _array(name, value, positive=positive)
    if arr.ndim != 1 or arr.size < 2 or np.any(np.diff(arr) <= 0.0):
        raise ValueError(f"{name} must be one-dimensional, strictly increasing, >= 2 nodes.")
    return arr


def _trapezoid_weights(x: FloatArray) -> FloatArray:
    """Composite trapezoid quadrature weights on an arbitrary increasing grid."""
    dx = np.diff(x)
    w = np.zeros_like(x)
    w[:-1] += 0.5 * dx
    w[1:] += 0.5 * dx
    return w


def thin_disk_escape_rate(
    diffusion_cgs: ArrayLike, k_cgs: ArrayLike, halo_height_cgs: float
) -> FloatArray:
    """Diffusive escape response ``2 D k coth(k H)`` of a thin disk [cm s^-1].

    Parameters broadcast against each other (e.g. ``k[:, None]`` against ``D[None, :]``).
    For ``k H < 1e-4`` the series ``x coth x = 1 + x^2/3`` is used, so ``k -> 0`` returns
    the leaky-box limit ``2 D / H`` exactly; for ``k H >> 1`` the result tends to ``2 D k``.

    Parameters
    ----------
    diffusion_cgs : spatial diffusion coefficient ``D`` [cm^2 s^-1], > 0.
    k_cgs : radial wavenumber [cm^-1], >= 0.
    halo_height_cgs : halo half-height ``H`` [cm], > 0.
    """
    d = _array("diffusion_cgs", diffusion_cgs, positive=True)
    k = _array("k_cgs", k_cgs)
    h = float(_array("halo_height_cgs", halo_height_cgs, positive=True))
    x = k * h
    small = x < _SMALL_KH
    x_safe = np.where(small, 1.0, x)
    x_coth = np.where(small, 1.0 + x * x / 3.0, x_safe / np.tanh(x_safe))
    return 2.0 * d * x_coth / h


def axisymmetric_source_transform(
    r_grid: ArrayLike,
    nu_r: ArrayLike,
    k_grid: ArrayLike,
    r_obs: float,
    kernel: str = "azimuthal_average",
    k_chunk_size: int = 256,
) -> FloatArray:
    """Radial source transform ``S(k) = int r' nu(r') K(k, r_obs, r') dr'`` (trapezoid).

    Kernels
    -------
    ``"azimuthal_average"``
        ``K = J0(k r_obs) J0(k r')``: the exact azimuthal average of the planar Green
        kernel ``J0(k |x - x'|)`` (Graf's addition theorem).  ``S(k)`` decays at large k.
    ``"printed_difference"``
        ``K = J0[k (r_obs - r')]``: the literal off-axis expression printed in some papers.
        It agrees with the exact kernel only at ``r_obs = 0``; off axis
        ``k S(k) -> 2 r_obs nu(r_obs)``, which makes the k integral of the thin-disk solution
        diverge logarithmically.  Provided for diagnostics only.

    ``r_grid`` and ``k_grid`` must use reciprocal length units (e.g. kpc and kpc^-1); the
    result has units of ``nu * r^2`` (dimensionless for ``nu`` in kpc^-2).  The radial
    integral runs over ``[r_grid[0], r_grid[-1]]``; the grid must resolve ``2 pi / k_max``.
    """
    if kernel not in KERNELS:
        raise ValueError(f"kernel must be one of {KERNELS}, got {kernel!r}.")
    r = _grid("r_grid", r_grid)
    nu = _array("nu_r", nu_r)
    if nu.shape != r.shape:
        raise ValueError("nu_r must have the same shape as r_grid.")
    k = _array("k_grid", k_grid)
    if k.ndim != 1:
        raise ValueError("k_grid must be one-dimensional.")
    r0 = float(_array("r_obs", r_obs))
    weights = _trapezoid_weights(r) * r * nu
    out = np.empty_like(k)
    for start in range(0, k.size, max(1, int(k_chunk_size))):
        kc = k[start : start + k_chunk_size]
        if kernel == "azimuthal_average":
            out[start : start + kc.size] = j0(kc * r0) * (j0(np.outer(kc, r)) @ weights)
        else:
            out[start : start + kc.size] = j0(np.outer(kc, r0 - r)) @ weights
    return out


def _log_mean(u: FloatArray, v: FloatArray) -> FloatArray:
    """Logarithmic mean ``(v - u) / ln(v / u)``; arithmetic mean if either is <= 0."""
    out = 0.5 * (u + v)
    pos = (u > 0.0) & (v > 0.0)
    log_ratio = np.zeros_like(out)
    with np.errstate(divide="ignore", invalid="ignore"):
        np.log(v / u, out=log_ratio, where=pos)
    use = pos & (np.abs(log_ratio) > 1.0e-6)
    np.divide(v - u, log_ratio, out=out, where=use)
    return out


def reacceleration_source_term(
    p_grid: ArrayLike,
    q_p: ArrayLike,
    loss_rate_kp: ArrayLike,
    zeta_cgs: float,
    reaccel_index: float,
) -> FloatArray:
    """Causal weak-shock re-acceleration source ``B_k(p)`` on a log-spaced momentum grid.

        B_k(p) = Q(p) + zeta s p^-s int_{p0}^p p'^s Q(p') A_k(p')
                        exp( zeta s int_{p'}^p A_k(u) du ) dp',     A_k = 1 / (p L_k).

    With ``x = ln p`` and ``a = zeta s / L_k`` (dimensionless because ``zeta`` and ``L_k``
    are both in cm s^-1) the history term is ``J(x) = int Q a exp[Phi(x) - Phi(x')] dx'``
    with ``Phi = int a dx - s x``.  Because ``L_k >= zeta`` we have ``a <= s`` and
    ``Phi`` is non-increasing, so the panel recurrence

        J_{j+1} = exp(Phi_{j+1} - Phi_j) J_j + int_{x_j}^{x_{j+1}} Q a exp(Phi_{j+1} - Phi) dx'

    only ever multiplies by factors in ``(0, 1]`` (locally rescaled: no overflow or
    underflow of ``exp(C(p) - C(p'))``).  Each panel is integrated exactly for an
    exponential-in-x integrand (logarithmic mean), so pure power laws with constant
    ``L_k`` are reproduced to rounding error.  Cost is ``O(N_k N_p)``.

    Parameters
    ----------
    p_grid : momentum per nucleon [GeV/c], strictly increasing (log spacing recommended).
        ``p_grid[0]`` is the lower bound ``p0`` of the causal integral.
    q_p : injection spectrum ``Q(p)`` on ``p_grid`` (any units; ``B`` has the same units).
    loss_rate_kp : full disk response ``L_k(p)`` [cm s^-1] of shape ``(..., N_p)``; it must
        already include the ``zeta`` term, so ``L_k >= zeta`` is enforced.
    zeta_cgs : re-acceleration rate ``zeta`` [cm s^-1], >= 0 (``0`` returns ``Q``).
    reaccel_index : re-accelerated spectral index ``s`` (> 0).

    Returns
    -------
    ``B_k(p)`` broadcast to the shape of ``loss_rate_kp``.
    """
    p = _grid("p_grid", p_grid, positive=True)
    q = _array("q_p", q_p)
    loss = _array("loss_rate_kp", loss_rate_kp, positive=True)
    zeta = float(_array("zeta_cgs", zeta_cgs))
    s = float(_array("reaccel_index", reaccel_index, positive=True))
    if q.shape != p.shape or loss.shape[-1] != p.size:
        raise ValueError("q_p must match p_grid and loss_rate_kp must end with len(p_grid).")
    if zeta == 0.0:
        return np.broadcast_to(q, loss.shape).copy()
    if np.any(loss < zeta * (1.0 - 1.0e-12)):
        raise ValueError("loss_rate_kp must include zeta (L_k >= zeta_cgs).")

    h = np.diff(np.log(p))
    a = zeta * s / loss
    decay = np.exp((0.5 * (a[..., :-1] + a[..., 1:]) - s) * h)
    panel = h * _log_mean(q[:-1] * a[..., :-1] * decay, q[1:] * a[..., 1:])
    history = np.zeros_like(a)
    for j in range(p.size - 1):
        history[..., j + 1] = decay[..., j] * history[..., j] + panel[..., j]
    return q + history


def solve_thin_disk_density(
    r_grid_kpc: ArrayLike,
    nu_kpc2: ArrayLike,
    k_grid_kpc_inv: ArrayLike,
    r_obs_kpc: float,
    p_grid_gev_c: ArrayLike,
    q_p: ArrayLike,
    diffusion_cgs: ArrayLike,
    halo_height_kpc: float,
    disk_loss_rate_cgs: ArrayLike,
    zeta_cgs: float,
    reaccel_index: float,
    *,
    kernel: str = "azimuthal_average",
    k_chunk_size: int = 256,
) -> FloatArray:
    """Midplane steady-state density ``N(r_obs, z=0, p)`` [cm^-3 (GeV/c)^-1].

    Evaluates ``N = int_0^{k_max} k dk S(k) B_k(p) / L_k(p)`` by the trapezoid rule on
    ``k_grid_kpc_inv`` with ``L_k = 2 D k coth(kH) + n v sigma + zeta`` evaluated in cgs
    (``k_cgs = k / KPC_TO_CM``, ``H_cgs = H * KPC_TO_CM``) and ``nu`` converted to cm^-2.

    Parameters
    ----------
    r_grid_kpc, nu_kpc2 : radial source grid [kpc] and source surface density [kpc^-2]
        (number of sources per unit disk area; zero outside the grid).
    k_grid_kpc_inv : radial wavenumbers [kpc^-1], strictly increasing from exactly 0.
    r_obs_kpc : galactocentric radius of the observer [kpc].
    p_grid_gev_c : momentum per nucleon [GeV/c], strictly increasing; ``p_grid[0] = p0``.
    q_p : per-source injection ``Q(p)`` [s^-1 (GeV/c)^-1], shape ``(..., N_p)``; leading
        axes (e.g. species) share the source transform ``S(k)``.
    diffusion_cgs : ``D(p)`` [cm^2 s^-1], broadcastable to ``q_p``.
    halo_height_kpc : halo half-height ``H`` [kpc].
    disk_loss_rate_cgs : catastrophic loss rate ``n v sigma`` [cm s^-1] (surface column
        density times velocity times cross-section), broadcastable to ``q_p``.
    zeta_cgs : re-acceleration rate ``zeta`` [cm s^-1] (``0`` disables re-acceleration).
    reaccel_index : re-accelerated spectral index ``s``.
    kernel : see :func:`axisymmetric_source_transform`.
    k_chunk_size : wavenumbers processed per block (memory ~ 6 * chunk * N_p doubles).
    """
    k = _grid("k_grid_kpc_inv", k_grid_kpc_inv)
    if k[0] != 0.0:
        raise ValueError("k_grid_kpc_inv must start at exactly 0 (the Hankel integral does).")
    p = _grid("p_grid_gev_c", p_grid_gev_c, positive=True)
    q = _array("q_p", q_p)
    if q.shape[-1:] != p.shape:
        raise ValueError("q_p must have a trailing axis of length len(p_grid_gev_c).")
    diff = np.broadcast_to(_array("diffusion_cgs", diffusion_cgs, positive=True), q.shape)
    loss = np.broadcast_to(_array("disk_loss_rate_cgs", disk_loss_rate_cgs), q.shape)
    zeta = float(_array("zeta_cgs", zeta_cgs))
    h_cgs = float(_array("halo_height_kpc", halo_height_kpc, positive=True)) * KPC_TO_CM

    s_k = axisymmetric_source_transform(
        r_grid_kpc, nu_kpc2, k, r_obs_kpc, kernel=kernel, k_chunk_size=k_chunk_size
    )
    k_weight = _trapezoid_weights(k) * k * s_k / KPC_TO_CM**2
    k_cgs = k / KPC_TO_CM
    chunk = max(1, int(k_chunk_size))

    density = np.zeros(q.shape, dtype=np.float64)
    for idx in np.ndindex(q.shape[:-1]):
        for start in range(0, k.size, chunk):
            sl = slice(start, start + chunk)
            disk = thin_disk_escape_rate(diff[idx][None, :], k_cgs[sl, None], h_cgs)
            disk += loss[idx][None, :] + zeta
            source = reacceleration_source_term(p, q[idx], disk, zeta, reaccel_index)
            density[idx] += k_weight[sl] @ (source / disk)
    return density
