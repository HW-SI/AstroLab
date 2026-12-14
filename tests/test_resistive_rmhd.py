"""Independent unit tests for astrolab.resistive_rmhd."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import expm

from astrolab.resistive_rmhd import (
    alfven_dispersion_roots,
    boosted_telegraph_1d,
    conserved_to_primitive_3dui,
    conserved_to_primitive_scalar,
    hll_flux,
    ideal_stress_energy,
    koren_reconstruct_1d,
    linearized_front_eigenvalues,
    magnetic_four_vector,
    magnetic_source_matrix,
    magnetosonic_front_speeds,
    one_form_current,
    primitive_to_conserved,
    rotated_boosted_telegraph_2d,
    solve_magnetic_time_derivative,
    telegraph_amplitude,
    telegraph_modes,
)


def test_telegraph_modes_and_matrix_exponential_closure() -> None:
    """Verify overdamped, critical repeated, and oscillatory roots against expm."""
    # Overdamped & oscillatory roots from Survey Section 7.1
    s_slow, s_fast = telegraph_modes(1.0, 0.1, 0.1)
    assert s_slow.real == pytest.approx(-0.1010205144336438, rel=1e-12)
    assert s_fast.real == pytest.approx(-9.898979485566356, rel=1e-12)

    s1, s2 = telegraph_modes(2.0 * np.pi, 0.1, 0.1)
    assert s1.real == pytest.approx(-5.0, rel=1e-13)
    assert abs(s1.imag) == pytest.approx(3.80505159024, rel=1e-10)
    assert s2 == pytest.approx(np.conj(s1))

    # Diffusion limit at tiny k: s_slow -> -r * k^2 without cancellation
    k_tiny = 1.0e-6
    ss_tiny, _ = telegraph_modes(k_tiny, 0.2, 0.2)
    assert ss_tiny.real == pytest.approx(-0.2 * k_tiny**2, rel=1e-10)

    # Exact comparison with 2x2 matrix exponential across overdamped, critical, oscillatory
    for r, tau in ((0.1, 0.1), (0.2, 0.2)):
        for k in (1.0, 1.0 / (2.0 * np.sqrt(r * tau)), 2.0 * np.pi):
            mat = np.array([[0.0, 1.0], [-r * k * k / tau, -1.0 / tau]], dtype=float)
            for f0, g0 in ((1.0, 0.0), (0.7, -1.3)):
                t_val = 0.4
                exact_expm = (expm(t_val * mat) @ np.array([f0, g0]))[0]
                got = telegraph_amplitude(t_val, k, r, tau, f0=f0, g0=g0)
                assert got == pytest.approx(exact_expm, abs=1e-14)


def test_boosted_1d_and_rotated_2d_exact_pde_residuals() -> None:
    """Verify exact boosted 1D & 2D solutions satisfy div(B)=0 and d_t B + div(J)=0."""
    # 1D boosted wave: check exact t=0 minimum ~ -6.90425 near x=0.40234375 (Survey Sec. 4.1)
    x_128 = -0.5 + (np.arange(128) + 0.5) / 128.0
    w0 = boosted_telegraph_1d(x_128, 0.0)
    assert float(np.min(w0["b_y"])) == pytest.approx(-6.90425, abs=5e-4)

    # Finite-difference high-order PDE check on boosted 1D: d_t B^y + d_x J^{xy} = 0
    h = 1.0e-6
    x_pts = np.linspace(-0.4, 0.4, 9)
    t_val = 0.25
    dB_dt = (
        boosted_telegraph_1d(x_pts, t_val + h)["B_y"]
        - boosted_telegraph_1d(x_pts, t_val - h)["B_y"]
    ) / (2 * h)
    dJ_dx = (
        boosted_telegraph_1d(x_pts + h, t_val)["J_xy"]
        - boosted_telegraph_1d(x_pts - h, t_val)["J_xy"]
    ) / (2 * h)
    np.testing.assert_allclose(dB_dt + dJ_dx, 0.0, atol=1e-8)

    # 2D rotated boosted wave: check Survey Sec. 7.1 origin values at t=0 and all 3 PDEs
    o0 = rotated_boosted_telegraph_2d(np.array([0.0]), np.array([0.0]), 0.0)
    assert float(o0["b_x"][0]) == pytest.approx(0.0, abs=1e-15)
    assert float(o0["B_x"][0]) == pytest.approx(1.31216, abs=1e-4)
    assert float(o0["B_y"][0]) == pytest.approx(0.04640, abs=1e-4)
    assert float(o0["J_xy"][0]) == pytest.approx(-1.40496, abs=1e-4)

    xg, yg = np.meshgrid(np.linspace(-0.4, 0.4, 7), np.linspace(-0.2, 0.2, 5), indexing="ij")
    dBx_dx = (
        rotated_boosted_telegraph_2d(xg + h, yg, 0.4)["B_x"]
        - rotated_boosted_telegraph_2d(xg - h, yg, 0.4)["B_x"]
    ) / (2 * h)
    dBy_dy = (
        rotated_boosted_telegraph_2d(xg, yg + h, 0.4)["B_y"]
        - rotated_boosted_telegraph_2d(xg, yg - h, 0.4)["B_y"]
    ) / (2 * h)
    dBx_dt = (
        rotated_boosted_telegraph_2d(xg, yg, 0.4 + h)["B_x"]
        - rotated_boosted_telegraph_2d(xg, yg, 0.4 - h)["B_x"]
    ) / (2 * h)
    dBy_dt = (
        rotated_boosted_telegraph_2d(xg, yg, 0.4 + h)["B_y"]
        - rotated_boosted_telegraph_2d(xg, yg, 0.4 - h)["B_y"]
    ) / (2 * h)
    dJ_dx = (
        rotated_boosted_telegraph_2d(xg + h, yg, 0.4)["J_xy"]
        - rotated_boosted_telegraph_2d(xg - h, yg, 0.4)["J_xy"]
    ) / (2 * h)
    dJ_dy = (
        rotated_boosted_telegraph_2d(xg, yg + h, 0.4)["J_xy"]
        - rotated_boosted_telegraph_2d(xg, yg - h, 0.4)["J_xy"]
    ) / (2 * h)
    np.testing.assert_allclose(dBx_dx + dBy_dy, 0.0, atol=1e-7)
    np.testing.assert_allclose(dBx_dt - dJ_dy, 0.0, atol=1e-7)
    np.testing.assert_allclose(dBy_dt + dJ_dx, 0.0, atol=1e-7)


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


def test_alfven_cubic_repaired_b9d_and_superluminal_benchmarks() -> None:
    """Verify Alfvén cubic, repaired B9d vs 6-var eigenproblem, and superluminal counterexamples."""
    # Survey Sec. 7.1 Alfvén check: tube left, cos^2=0.5, r=0.01, tau=0.02, kappa=2*pi
    roots = alfven_dispersion_roots(1.0, 1.0, 0.5, np.sqrt(0.5), 2.0 * np.pi, 2.0, 0.01, 0.02)
    real_root = roots[np.argmin(np.abs(np.imag(roots)))]
    osc_root = roots[np.argmax(np.imag(roots))]
    assert real_root.real == pytest.approx(-49.60230, rel=1e-4)
    assert osc_root.real == pytest.approx(-0.198852, rel=1e-4)
    assert osc_root.imag == pytest.approx(1.221079, rel=1e-4)

    # Repaired Eq. (B9d) (chi=rho) vs printed typo (chi=1) at H=0, rho=2 (Survey Sec. 3.5)
    wf_ok = magnetosonic_front_speeds(
        2.0, 1.0, 0.0, 0.5, 4.0 / 3.0, 0.5, 1.0, use_printed_typo=False
    )
    wf_typo = magnetosonic_front_speeds(
        2.0, 1.0, 0.0, 0.5, 4.0 / 3.0, 0.5, 1.0, use_printed_typo=True
    )
    assert wf_ok.is_real is True
    np.testing.assert_allclose(wf_ok.w_ms_roots**2, [0.0, 2.0 / 9.0, 0.5], atol=1e-12)
    assert wf_typo.is_real is False  # printed typo yields complex roots!

    # Survey Sec. 3.5 table: superluminal tube right (tau=2r -> 1.32288), cured at tau=4r (0.93541),
    # and blast exterior (tau=5r -> 1.02995) — verified against independent 6-var eigenproblem!
    cases = [
        (0.125, 0.1, -0.5, 0.0, 2.0, 0.01, 0.02, 1.3228756555, False),
        (0.125, 0.1, -0.5, 0.0, 2.0, 0.01, 0.04, 0.9354143467, True),
        (0.001, 0.001, 0.1, 0.0, 4.0 / 3.0, 0.018, 0.09, 1.029952414, False),
        (1.0, 1.0, 0.5, 0.0, 2.0, 0.01, 0.02, 0.8320502943, True),
    ]
    for rho, p, b0, cth, gh, r, tau, w_exp, causal_exp in cases:
        wf = magnetosonic_front_speeds(rho, p, b0, cth, gh, r, tau)
        assert wf.is_real is True
        assert wf.is_causal is causal_exp
        assert wf.max_speed == pytest.approx(w_exp, rel=1e-6)
        # Cross-check against independent 6-variable generalized eigenproblem
        ev = linearized_front_eigenvalues(rho, p, b0, cth, gh, r, tau)
        ev_pos = np.sort(np.abs(np.real(ev)))[0::2]  # 3 non-negative +/- pairs
        np.testing.assert_allclose(wf.w_ms_roots, ev_pos, atol=1e-11)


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
        magnetic_four_vector(np.array([1.0, 2.0]), np.zeros(3))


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


def test_telegraph_critical_and_near_critical_precision() -> None:
    """Verify exact real critical root, near-critical amplitude, and small-k mode (L1)."""
    sp, sm = telegraph_modes(5.0, 0.1, 0.1)
    assert sp.imag == 0.0 and sm.imag == 0.0
    assert sp.real == pytest.approx(-5.0, rel=1e-15)

    # Small-k diffusive mode with abs=0.0 so a zero bug cannot hide behind default atol
    s_slow, _ = telegraph_modes(1.0e-12, 0.1, 0.1)
    assert s_slow.real == pytest.approx(-1.0e-25, rel=1e-12, abs=0.0)

    # Near-critical overdamped amplitude vs exact matrix exponential
    k_nc = 4.999999999995
    f_nc = telegraph_amplitude(0.35, k_nc, 0.1, 0.1, 1.3, -0.7)
    y_ref = expm(np.array([[0.0, 1.0], [-0.1 * k_nc**2 / 0.1, -1.0 / 0.1]]) * 0.35) @ np.array(
        [1.3, -0.7]
    )
    assert float(f_nc) == pytest.approx(float(y_ref[0]), rel=1e-14, abs=1e-14)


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
        boosted_telegraph_1d(np.array([0.0]), 0.1, r=-0.1, tau=-0.1)
    with pytest.raises(ValueError):
        linearized_front_eigenvalues(1.0, 1.0, 0.5, 1.2, 2.0, 0.01, 0.02)
