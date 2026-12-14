"""Generic finite-volume building blocks for hyperbolic balance laws.

Physics-agnostic numerical primitives shared by AstroLab conservative solvers:

- Second-order TVD Koren face reconstruction along any array axis.
- HLL interface flux (reduces to local Lax-Friedrichs / Rusanov for
  ``s_L = -s_R``).
- Tóth (2000) cell-centered Flux-Constrained Transport (flux-CT) for a 2D
  in-plane solenoidal field ``(B^x, B^y)``: shared corner EMF, constrained
  face-flux update, and the corner divergence it preserves to round-off.
- Ascher, Ruuth & Spiteri (1997) ARS(2,2,2) stiffly accurate, L-stable
  IMEX-RK2 Butcher tableaux.

Conventions
-----------
- Cell-centered arrays; interfaces indexed ``i + 1/2`` between cells ``i`` and
  ``i + 1``. Grid spacings ``dx``, ``dy`` share the units of the coordinates.
- Fluxes enter conservative updates as ``dU/dt = -(F_{i+1/2} - F_{i-1/2}) / dx``.

References
----------
- Koren (1993), in *Numerical Methods for Advection-Diffusion Problems*, 117
- Harten, Lax & van Leer (1983), SIAM Rev. 25, 35 (HLL)
- Tóth (2000), J. Comput. Phys. 161, 605 (cell-centered flux-CT)
- Ascher, Ruuth & Spiteri (1997), Appl. Numer. Math. 25, 151 (ARS(2,2,2))
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "ARS222_GAMMA",
    "ARS222_DELTA",
    "ars222_tableau",
    "koren_reconstruct_1d",
    "hll_flux",
    "toth_fct_corner_emf",
    "toth_fct_update_b",
    "corner_div_b",
]

#: ARS(2,2,2) implicit diagonal ``gamma = 1 - 1/sqrt(2)`` (L-stable SDIRK coefficient).
ARS222_GAMMA: float = float(1.0 - 1.0 / np.sqrt(2.0))
#: ARS(2,2,2) explicit weight ``delta = 1 - 1/(2 gamma)``.
ARS222_DELTA: float = float(1.0 - 1.0 / (2.0 * ARS222_GAMMA))


def ars222_tableau() -> dict[str, np.ndarray]:
    """Return the 3-stage ARS(2,2,2) IMEX-RK2 Butcher tableaux.

    Explicit part ``(A_hat, b_hat, c)`` and implicit part ``(A, b, c)`` with
    ``gamma = ARS222_GAMMA`` and ``delta = ARS222_DELTA``::

        c | A_hat                 c | A
        0 | 0      0      0       0 | 0  0          0
        g | g      0      0       g | 0  g          0
        1 | d      1 - d  0       1 | 0  1 - g      g
          | d      1 - d  0         | 0  1 - g      g

    Both parts are second-order accurate; the implicit part is stiffly
    accurate (``b = A[-1]``) and L-stable, so the final stage is the step
    result. One step of ``y' = f_E(y) + f_I(y)`` with stage values ``Y_k`` is
    ``Y_k = y + dt sum_j (A_hat[k, j] f_E(Y_j) + A[k, j] f_I(Y_j))`` and
    ``y_new = Y_2``.
    """
    g, d = ARS222_GAMMA, ARS222_DELTA
    return {
        "A_explicit": np.array([[0.0, 0.0, 0.0], [g, 0.0, 0.0], [d, 1.0 - d, 0.0]]),
        "b_explicit": np.array([d, 1.0 - d, 0.0]),
        "A_implicit": np.array([[0.0, 0.0, 0.0], [0.0, g, 0.0], [0.0, 1.0 - g, g]]),
        "b_implicit": np.array([0.0, 1.0 - g, g]),
        "c": np.array([0.0, g, 1.0]),
    }


def _koren_phi(r_ratio: np.ndarray) -> np.ndarray:
    """Koren TVD slope limiter phi(r) = max(0, min(2r, (2 + r)/3, 2))."""
    return np.maximum(0.0, np.minimum(np.minimum(2.0 * r_ratio, (2.0 + r_ratio) / 3.0), 2.0))


def koren_reconstruct_1d(q: np.ndarray, *, axis: int = -1) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct left/right interface states along ``axis`` with Koren TVD limiter.

    Given an array ``q`` with ``N >= 4`` cells along ``axis`` (including at least
    2 ghost cells on each end), returns ``(q_L, q_R)`` at the ``N - 3`` interior
    interfaces between cells ``i`` and ``i + 1`` for ``i = 1 .. N - 3``.
    Exact for linear data; reduces to first order at extrema.
    """
    arr = np.moveaxis(np.asarray(q, dtype=float), axis, 0)
    if arr.shape[0] < 4:
        raise ValueError("Need at least 4 cells along reconstruction axis (including ghosts).")
    eps = 1.0e-30
    dq = np.diff(arr, axis=0)  # dq[i] = arr[i+1] - arr[i], length N-1
    # For interface i+1/2 (between cell i and cell i+1), i = 1 .. N-3:
    # Left state from cell i uses forward slope dq[i] and backward slope dq[i-1]
    dq_b = dq[:-2]  # dq[i-1]
    dq_f = dq[1:-1]  # dq[i]
    dq_n = dq[2:]  # dq[i+1]

    r_l = np.where(np.abs(dq_f) > eps, dq_b / np.where(np.abs(dq_f) > eps, dq_f, 1.0), 0.0)
    q_l = arr[1:-2] + 0.5 * _koren_phi(r_l) * dq_f

    # Right state from cell i+1 uses backward slope dq[i] and forward slope dq[i+1]
    r_r = np.where(np.abs(dq_f) > eps, dq_n / np.where(np.abs(dq_f) > eps, dq_f, 1.0), 0.0)
    q_r = arr[2:-1] - 0.5 * _koren_phi(r_r) * dq_f

    return np.moveaxis(q_l, 0, axis), np.moveaxis(q_r, 0, axis)


def hll_flux(
    u_l: np.ndarray,
    u_r: np.ndarray,
    f_l: np.ndarray,
    f_r: np.ndarray,
    *,
    s_l: float | np.ndarray = -1.0,
    s_r: float | np.ndarray = 1.0,
) -> np.ndarray:
    """Exact HLL numerical interface flux (reduces to Lax-Friedrichs at s_L=-1, s_R=1).

    ``s_l < s_r`` are the bounding signal speeds (``c = 1`` units for
    relativistic systems); states and fluxes broadcast elementwise.
    """
    sl = np.asarray(s_l, dtype=float)
    sr = np.asarray(s_r, dtype=float)
    if np.any(sr <= sl):
        raise ValueError("Require s_r > s_l for HLL flux.")
    f_hll = (sr * f_l - sl * f_r + sl * sr * (u_r - u_l)) / (sr - sl)
    return np.where(sl >= 0.0, f_l, np.where(sr <= 0.0, f_r, f_hll))


def toth_fct_corner_emf(fx_by: np.ndarray, fy_bx: np.ndarray) -> np.ndarray:
    """Tóth (2000) flux-CT shared corner EMF ``Omega_{i+1/2, j+1/2}``.

    Parameters
    ----------
    fx_by : shape ``(nx + 1, ny + 2)``
        Upwind x-face flux of ``B^y`` (``F^x(B^y)``) on all ``nx + 1`` x-faces,
        including one ghost row on each side in ``y``.
    fy_bx : shape ``(nx + 2, ny + 1)``
        Upwind y-face flux of ``B^x`` (``F^y(B^x) = -F^x(B^y)`` for an
        antisymmetric induction flux) on all ``ny + 1`` y-faces, including one
        ghost column on each side in ``x``.

    Returns
    -------
    omega : shape ``(nx + 1, ny + 1)``
        ``Omega = (F^x_{i+1/2,j} + F^x_{i+1/2,j+1} - F^y_{i,j+1/2} - F^y_{i+1,j+1/2}) / 4``.
    """
    return 0.25 * (fx_by[:, :-1] + fx_by[:, 1:] - fy_bx[:-1, :] - fy_bx[1:, :])


def toth_fct_update_b(omega: np.ndarray, dx: float, dy: float) -> tuple[np.ndarray, np.ndarray]:
    """Constrained-transport time derivatives ``(dB^x/dt, dB^y/dt)`` from corner EMFs.

    Replaces the upwind face fluxes by the corner-averaged fluxes
    ``F^x = (Omega_{j-1/2} + Omega_{j+1/2}) / 2`` and
    ``F^y = -(Omega_{i-1/2} + Omega_{i+1/2}) / 2``, so that the corner
    divergence :func:`corner_div_b` of the update vanishes identically.

    Parameters
    ----------
    omega : shape ``(nx + 1, ny + 1)``
        Corner EMFs from :func:`toth_fct_corner_emf`.
    dx, dy : float
        Uniform cell widths.

    Returns
    -------
    dBx_dt, dBy_dt : shape ``(nx, ny)``
        Cell-centered time derivatives of ``B^x`` and ``B^y``.
    """
    fx_fct = 0.5 * (omega[:, :-1] + omega[:, 1:])  # shape (nx+1, ny)
    fy_fct = -0.5 * (omega[:-1, :] + omega[1:, :])  # shape (nx, ny+1)
    dBy_dt = -(fx_fct[1:, :] - fx_fct[:-1, :]) / dx
    dBx_dt = -(fy_fct[:, 1:] - fy_fct[:, :-1]) / dy
    return dBx_dt, dBy_dt


def corner_div_b(bx: np.ndarray, by: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Cell-corner divergence of a cell-centered 2D field preserved by Tóth flux-CT.

    Returns the ``(nx - 1, ny - 1)`` array of
    ``[(B^x_{i+1,j} + B^x_{i+1,j+1}) - (B^x_{i,j} + B^x_{i,j+1})] / (2 dx)
    + [(B^y_{i,j+1} + B^y_{i+1,j+1}) - (B^y_{i,j} + B^y_{i+1,j})] / (2 dy)``.
    """
    return ((bx[1:, :-1] + bx[1:, 1:]) - (bx[:-1, :-1] + bx[:-1, 1:])) / (2.0 * dx) + (
        (by[:-1, 1:] + by[1:, 1:]) - (by[:-1, :-1] + by[1:, :-1])
    ) / (2.0 * dy)
