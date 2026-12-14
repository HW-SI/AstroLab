"""Independent unit tests for astrolab.fv_schemes."""

from __future__ import annotations

import numpy as np
import pytest

from astrolab.fv_schemes import (
    ARS222_DELTA,
    ARS222_GAMMA,
    ars222_tableau,
    corner_div_b,
    hll_flux,
    koren_reconstruct_1d,
    toth_fct_corner_emf,
    toth_fct_update_b,
)


def test_koren_and_hll_primitives() -> None:
    """Verify Koren linear exactness, TVD monotonicity, and HLL consistency."""
    x = np.linspace(0.0, 1.0, 20)
    q_lin = 3.0 * x + 1.5
    ql, qr = koren_reconstruct_1d(q_lin)
    x_face = 0.5 * (x[1:-2] + x[2:-1])
    np.testing.assert_allclose(ql, 3.0 * x_face + 1.5, atol=1e-13)
    np.testing.assert_allclose(qr, 3.0 * x_face + 1.5, atol=1e-13)

    # HLL consistency: equal states return exact physical flux
    u = np.array([1.0, 0.2, 2.0])
    f = np.array([0.2, 1.1, 0.5])
    np.testing.assert_allclose(hll_flux(u, u, f, f, s_l=-1.0, s_r=1.0), f, atol=1e-15)
    # Invalid wave speeds raise
    with pytest.raises(ValueError):
        hll_flux(u, u, f, f, s_l=1.0, s_r=1.0)
    with pytest.raises(ValueError):
        koren_reconstruct_1d(np.zeros(3))


def test_koren_tvd_step_and_axis_handling() -> None:
    """Face states of a step stay within neighbouring cell bounds; axis argument is consistent."""
    q = np.where(np.arange(16) < 8, 1.0, -0.5)
    ql, qr = koren_reconstruct_1d(q)
    lo = np.minimum(q[1:-2], q[2:-1])
    hi = np.maximum(q[1:-2], q[2:-1])
    assert np.all(ql >= lo - 1e-15) and np.all(ql <= hi + 1e-15)
    assert np.all(qr >= lo - 1e-15) and np.all(qr <= hi + 1e-15)

    rng = np.random.default_rng(3)
    q2 = rng.normal(size=(9, 5))
    ql0, qr0 = koren_reconstruct_1d(q2, axis=0)
    for j in range(q2.shape[1]):
        ql_j, qr_j = koren_reconstruct_1d(q2[:, j])
        np.testing.assert_array_equal(ql0[:, j], ql_j)
        np.testing.assert_array_equal(qr0[:, j], qr_j)


def test_hll_upwinding_and_lax_friedrichs_limit() -> None:
    """Supersonic HLL picks the upwind flux; symmetric speeds give Rusanov flux."""
    u_l, u_r = np.array([1.0, 2.0]), np.array([0.5, -1.0])
    f_l, f_r = np.array([0.3, 0.1]), np.array([-0.2, 0.7])
    np.testing.assert_array_equal(hll_flux(u_l, u_r, f_l, f_r, s_l=0.2, s_r=1.0), f_l)
    np.testing.assert_array_equal(hll_flux(u_l, u_r, f_l, f_r, s_l=-1.0, s_r=-0.1), f_r)
    rusanov = 0.5 * (f_l + f_r) - 0.5 * 1.3 * (u_r - u_l)
    np.testing.assert_allclose(hll_flux(u_l, u_r, f_l, f_r, s_l=-1.3, s_r=1.3), rusanov)


def test_toth_fct_preserves_corner_divergence_for_arbitrary_fluxes() -> None:
    """Any face fluxes produce an update with identically zero corner divergence."""
    rng = np.random.default_rng(11)
    nx, ny, dx, dy = 12, 7, 0.1, 0.07
    fx = rng.normal(size=(nx + 1, ny + 2))
    fy = rng.normal(size=(nx + 2, ny + 1))
    omega = toth_fct_corner_emf(fx, fy)
    assert omega.shape == (nx + 1, ny + 1)
    np.testing.assert_allclose(
        omega, 0.25 * (fx[:, :-1] + fx[:, 1:] - fy[:-1, :] - fy[1:, :]), rtol=0, atol=0
    )
    dbx, dby = toth_fct_update_b(omega, dx, dy)
    assert dbx.shape == (nx, ny) and dby.shape == (nx, ny)
    div_rate = corner_div_b(dbx, dby, dx, dy)
    assert float(np.max(np.abs(div_rate))) < 1e-12 * float(np.max(np.abs(omega))) / dx / dy

    # A full explicit step keeps the initial corner divergence to round-off
    bx = rng.normal(size=(nx, ny))
    by = rng.normal(size=(nx, ny))
    drift = corner_div_b(bx + 0.01 * dbx, by + 0.01 * dby, dx, dy) - corner_div_b(bx, by, dx, dy)
    assert float(np.max(np.abs(drift))) < 1e-12

    # Uniform corner EMF produces no change
    zx, zy = toth_fct_update_b(np.full((nx + 1, ny + 1), 2.5), dx, dy)
    np.testing.assert_array_equal(zx, 0.0)
    np.testing.assert_array_equal(zy, 0.0)


def test_corner_div_b_exact_for_linear_fields() -> None:
    """Corner divergence is exact for linear fields on a uniform mesh."""
    dx, dy = 0.05, 0.02
    xc = (np.arange(10) + 0.5) * dx
    yc = (np.arange(6) + 0.5) * dy
    xg, yg = np.meshgrid(xc, yc, indexing="ij")
    np.testing.assert_allclose(corner_div_b(3.0 * xg, -3.0 * yg, dx, dy), 0.0, atol=1e-12)
    np.testing.assert_allclose(corner_div_b(2.0 * xg + yg, 0.5 * yg, dx, dy), 2.5, rtol=1e-12)


def test_ars222_tableau_order_stiff_accuracy_and_l_stability() -> None:
    """ARS(2,2,2) satisfies 2nd-order conditions, stiff accuracy, and R(-inf) = 0."""
    tab = ars222_tableau()
    g, dlt = ARS222_GAMMA, ARS222_DELTA
    assert g == pytest.approx(1.0 - 1.0 / np.sqrt(2.0), rel=1e-15)
    assert dlt == pytest.approx(1.0 - 1.0 / (2.0 * g), rel=1e-15)
    c = tab["c"]
    for a_key, b_key in (("A_explicit", "b_explicit"), ("A_implicit", "b_implicit")):
        a_mat, b_vec = tab[a_key], tab[b_key]
        np.testing.assert_allclose(a_mat.sum(axis=1), c, atol=1e-15)
        assert float(np.sum(b_vec)) == pytest.approx(1.0, abs=1e-15)
        assert float(b_vec @ c) == pytest.approx(0.5, abs=1e-15)
        np.testing.assert_array_equal(a_mat[-1], b_vec)  # stiffly accurate rows
    assert np.allclose(np.triu(tab["A_explicit"]), 0.0)

    # L-stability of the implicit DIRK part (singular first row handled by its zero weight)
    a_i, b_i = tab["A_implicit"][1:, 1:], tab["b_implicit"][1:]
    for z in (-1.0e8, -1.0e12):
        stab = 1.0 + z * b_i @ np.linalg.solve(np.eye(2) - z * a_i, np.ones(2))
        assert abs(stab) < 1e-6


def test_ars222_imex_second_order_on_split_linear_ode() -> None:
    """IMEX step of y' = a y + lam y (explicit a, implicit lam) converges at 2nd order."""
    tab = ars222_tableau()
    a_e, a_i = tab["A_explicit"], tab["A_implicit"]
    a_rate, lam, t_end = -0.7, -3.0, 1.0

    def _solve(n_steps: int) -> float:
        dt = t_end / n_steps
        y = 1.0
        for _ in range(n_steps):
            stages = np.zeros(3)
            for k in range(3):
                rhs = y + dt * sum(
                    a_e[k, j] * a_rate * stages[j] + a_i[k, j] * lam * stages[j] for j in range(k)
                )
                stages[k] = rhs / (1.0 - dt * a_i[k, k] * lam)
            y = stages[-1]  # stiffly accurate
        return y

    exact = np.exp((a_rate + lam) * t_end)
    errs = [abs(_solve(n) - exact) for n in (20, 40, 80)]
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(orders > 1.9)
