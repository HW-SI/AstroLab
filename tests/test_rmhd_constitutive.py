"""Independent unit tests for astrolab.rmhd_constitutive."""

from __future__ import annotations

import numpy as np
import pytest

from astrolab.rmhd_constitutive import (
    ETA_METRIC,
    conserved_to_primitive_3dui,
    conserved_to_primitive_scalar,
    ideal_stress_energy,
    lorentz_from_u,
    magnetic_four_vector,
    magnetic_source_matrix,
    one_form_current,
    primitive_to_conserved,
    solve_magnetic_time_derivative,
)


def test_tensor_current_source_matrix_and_dual_primitive_inversions() -> None:
    """Verify M = dJ^{ti}/d(b_dot^j), Sherman-Morrison inverse, and both Appendix F solvers."""
    rng = np.random.default_rng(42)
    u = np.array([0.7, -0.4, 0.9])
    b = np.array([0.3, 1.1, -0.5])
    du = rng.normal(0.0, 0.2, (4, 3))
    db = rng.normal(0.0, 0.2, (4, 3))
    dlnt = rng.normal(0.0, 0.2, (4,))
    r, tau = 0.05, 0.12

    j_full = one_form_current(u, b, du, db, dlnt, r, tau)
    # Exact antisymmetry J^{mu nu} = -J^{nu mu}
    np.testing.assert_allclose(j_full + j_full.T, 0.0, atol=1e-14)

    # Differentiate J^{ti} w.r.t. db[0, j] = b_dot^j and match magnetic_source_matrix M!
    m_mat, lam_par, lam_perp = magnetic_source_matrix(u, r, tau)
    eps = 1.0e-7
    m_fd = np.zeros((3, 3), dtype=float)
    for j in range(3):
        db_p = db.copy()
        db_m = db.copy()
        db_p[0, j] += eps
        db_m[0, j] -= eps
        jp = one_form_current(u, b, du, db_p, dlnt, r, tau)[0, 1:]
        jm = one_form_current(u, b, du, db_m, dlnt, r, tau)[0, 1:]
        m_fd[:, j] = (jp - jm) / (2.0 * eps)
    np.testing.assert_allclose(m_fd, m_mat, rtol=1e-8, atol=1e-9)

    # Analytic eigenvalues and Sherman-Morrison inverse
    eigs = np.sort(np.linalg.eigvalsh(m_mat))
    expected_eigs = np.sort([float(lam_par), float(lam_perp), float(lam_perp)])
    np.testing.assert_allclose(eigs, expected_eigs, rtol=1e-13)

    rhs = np.array([1.2, -0.7, 0.4])
    b_dot = solve_magnetic_time_derivative(u, rhs, r, tau)
    np.testing.assert_allclose(m_mat @ b_dot, rhs, rtol=1e-13)

    # Verify exact Brio-Wu initial conserved densities (Survey Sec. 4.3)
    st_l = ideal_stress_energy(
        np.array([1.0]), np.array([1.0]), np.zeros((1, 3)), np.array([[0.0, 0.5, 0.0]]), 2.0
    )
    st_r = ideal_stress_energy(
        np.array([0.125]), np.array([0.1]), np.zeros((1, 3)), np.array([[0.0, -0.5, 0.0]]), 2.0
    )
    assert float(st_l["E"][0]) == pytest.approx(2.125, rel=1e-14)
    assert float(st_l["T"][0, 1, 1]) == pytest.approx(1.125, rel=1e-14)
    assert float(st_r["E"][0]) == pytest.approx(0.35, rel=1e-14)
    assert float(st_r["T"][0, 1, 1]) == pytest.approx(0.225, rel=1e-14)

    # Dual primitive inversion round-trip across diverse moving, oblique, strongly magnetized states
    n_test = 12
    rho_in = rng.uniform(0.05, 5.0, n_test)
    p_in = rng.uniform(0.02, 4.0, n_test)
    u_in = rng.normal(0.0, 1.2, (n_test, 3))
    b_in = rng.normal(0.0, 1.5, (n_test, 3))
    b_in[0] = 0.0  # pure hydro limit
    u_in[1] = 0.0  # rest frame
    u_cons = primitive_to_conserved(rho_in, p_in, u_in, b_in, b_in, 4.0 / 3.0)
    d_in, m_in, e_in = u_cons[:, 0], u_cons[:, 1:4], u_cons[:, 4]

    rec_3d = conserved_to_primitive_3dui(d_in, m_in, e_in, b_in, 4.0 / 3.0)
    rec_sc = conserved_to_primitive_scalar(d_in, m_in, e_in, b_in, 4.0 / 3.0)
    assert np.all(rec_3d.converged)
    assert np.all(rec_sc.converged)
    np.testing.assert_allclose(rec_3d.rho, rho_in, rtol=1e-11)
    np.testing.assert_allclose(rec_3d.p, p_in, rtol=1e-11)
    np.testing.assert_allclose(rec_3d.u_vec, u_in, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(rec_sc.rho, rho_in, rtol=1e-11)
    np.testing.assert_allclose(rec_sc.p, p_in, rtol=1e-11)
    np.testing.assert_allclose(rec_sc.u_vec, u_in, rtol=1e-11, atol=1e-11)


def test_four_vectors_stress_energy_invariants_and_state_packing() -> None:
    """Check u.u = -1, u.b = 0, T^{mu nu} trace/symmetry, and the 11-component U layout."""
    u = np.array([[1.2, -0.7, 0.5], [0.0, 0.0, 0.0]])
    b = np.array([[0.4, 0.8, -0.3], [0.0, 0.5, 0.0]])
    gamma = lorentz_from_u(u)
    np.testing.assert_allclose(gamma, [np.sqrt(1.0 + 1.44 + 0.49 + 0.25), 1.0], rtol=1e-15)
    g4, b_t, b_sq = magnetic_four_vector(u, b)
    np.testing.assert_allclose(g4, gamma, rtol=0, atol=0)
    u4 = np.concatenate([gamma[:, None], u], axis=-1)
    b4 = np.concatenate([b_t[:, None], b], axis=-1)
    np.testing.assert_allclose(np.einsum("ni,ij,nj->n", u4, ETA_METRIC, u4), -1.0, rtol=1e-14)
    np.testing.assert_allclose(np.einsum("ni,ij,nj->n", u4, ETA_METRIC, b4), 0.0, atol=1e-14)
    np.testing.assert_allclose(np.einsum("ni,ij,nj->n", b4, ETA_METRIC, b4), b_sq, rtol=1e-14)

    rho, p, gh = np.array([1.7, 0.3]), np.array([2.3, 0.1]), 4.0 / 3.0
    st = ideal_stress_energy(rho, p, u, b, gh)
    np.testing.assert_allclose(st["T"], np.swapaxes(st["T"], -2, -1), atol=1e-14)
    trace = np.einsum("ij,nij->n", ETA_METRIC, st["T"])
    np.testing.assert_allclose(trace, -(rho + p / (gh - 1.0)) + 3.0 * p, rtol=1e-13)

    big_b = np.array([[0.1, 0.2, 0.3], [0.0, 0.5, 0.0]])
    u_cons = primitive_to_conserved(rho, p, u, big_b, b, gh)
    assert u_cons.shape == (2, 11)
    np.testing.assert_array_equal(u_cons[:, 0], st["D"])
    np.testing.assert_array_equal(u_cons[:, 1:4], st["m_vec"])
    np.testing.assert_array_equal(u_cons[:, 4], st["E"])
    np.testing.assert_array_equal(u_cons[:, 5:8], big_b)
    np.testing.assert_array_equal(u_cons[:, 8:11], b)


def test_inversion_counterexamples_and_scale_invariance() -> None:
    """Reject ill-conditioned magnetization and preserve exact scale invariance (H1)."""
    # Counterexample A: Gamma=100, sigma_M=1e6 -> float64 cannot identify thermal pressure
    u_a = np.array([[np.sqrt(9999.0), 0.0, 0.0]])
    b_a = np.array([[0.0, np.sqrt(3.0e6), 0.0]])
    u_cons_a = primitive_to_conserved(np.array([1.0]), np.array([1.0]), u_a, b_a, b_a, 2.0)
    r3_a = conserved_to_primitive_3dui(u_cons_a[:, 0], u_cons_a[:, 1:4], u_cons_a[:, 4], b_a, 2.0)
    rs_a = conserved_to_primitive_scalar(u_cons_a[:, 0], u_cons_a[:, 1:4], u_cons_a[:, 4], b_a, 2.0)
    assert not bool(r3_a.converged[0])
    assert not bool(rs_a.converged[0])

    # Counterexample B: rho=p=1e-15, Gamma=10, sigma_M=1 oblique + pure fluid 1e-14
    scale = 1.0e-15
    u_b = np.array([[np.sqrt(99.0), 0.0, 0.0]])
    b_b = np.array([[np.sqrt(3.0 * scale) * 0.6, np.sqrt(3.0 * scale) * 0.8, 0.0]])
    u_cons_b = primitive_to_conserved(np.array([scale]), np.array([scale]), u_b, b_b, b_b, 2.0)
    r3_b = conserved_to_primitive_3dui(u_cons_b[:, 0], u_cons_b[:, 1:4], u_cons_b[:, 4], b_b, 2.0)
    rs_b = conserved_to_primitive_scalar(u_cons_b[:, 0], u_cons_b[:, 1:4], u_cons_b[:, 4], b_b, 2.0)
    assert bool(r3_b.converged[0]) and bool(rs_b.converged[0])
    assert r3_b.p[0] == pytest.approx(scale, rel=1e-10, abs=0.0)
    assert rs_b.p[0] == pytest.approx(scale, rel=1e-10, abs=0.0)
    assert r3_b.gamma[0] == pytest.approx(10.0, rel=1e-10)
    assert rs_b.gamma[0] == pytest.approx(10.0, rel=1e-10)

    s_fl = 1.0e-14
    z3 = np.zeros((1, 3))
    u_fl = primitive_to_conserved(np.array([s_fl]), np.array([s_fl]), u_b, z3, z3, 2.0)
    r3_fl = conserved_to_primitive_3dui(u_fl[:, 0], u_fl[:, 1:4], u_fl[:, 4], z3, 2.0)
    rs_fl = conserved_to_primitive_scalar(u_fl[:, 0], u_fl[:, 1:4], u_fl[:, 4], z3, 2.0)
    assert bool(r3_fl.converged[0]) and bool(rs_fl.converged[0])
    assert r3_fl.p[0] == pytest.approx(s_fl, rel=1e-11, abs=0.0)
    assert rs_fl.p[0] == pytest.approx(s_fl, rel=1e-11, abs=0.0)


def test_source_matrix_rejects_non_positive_definite_relaxation() -> None:
    """Sherman-Morrison solve refuses tau + (tau - r) u^2 <= 0 (r > tau at large u)."""
    u = np.array([3.0, 0.0, 0.0])
    _, lam_par, lam_perp = magnetic_source_matrix(u, 0.5, 0.05)
    assert float(lam_par) == pytest.approx(0.05)
    assert float(lam_perp) < 0.0
    with pytest.raises(ValueError):
        solve_magnetic_time_derivative(u, np.ones(3), 0.5, 0.05)


def test_invalid_inputs_rejected() -> None:
    """Verify all public interfaces reject NaN, Inf, and out-of-domain inputs (M6)."""
    with pytest.raises(ValueError):
        primitive_to_conserved(
            np.array([np.nan]),
            np.array([1.0]),
            np.zeros((1, 3)),
            np.zeros((1, 3)),
            np.zeros((1, 3)),
            2.0,
        )
    with pytest.raises(ValueError):
        primitive_to_conserved(
            np.array([1.0]),
            np.array([1.0]),
            np.zeros((1, 3)),
            np.array([[np.inf, 0.0, 0.0]]),
            np.zeros((1, 3)),
            2.0,
        )
    with pytest.raises(ValueError):
        one_form_current(
            np.zeros(3),
            np.zeros(3),
            np.zeros((4, 3)),
            np.zeros((4, 3)),
            np.array([np.nan, 0.0, 0.0, 0.0]),
            0.1,
            0.1,
        )
    with pytest.raises(ValueError):
        solve_magnetic_time_derivative(np.zeros(3), np.array([np.nan, 0.0, 0.0]), 0.1, 0.1)
    with pytest.raises(ValueError):
        magnetic_four_vector(np.array([1.0, 2.0]), np.zeros(3))
    with pytest.raises(ValueError):
        ideal_stress_energy(
            np.array([1.0]), np.array([1.0]), np.zeros((1, 3)), np.zeros((1, 3)), 1.0
        )
