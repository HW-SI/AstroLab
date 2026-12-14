"""Independent unit tests for astrolab.rmhd_waves."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import expm

from astrolab.rmhd_waves import (
    alfven_dispersion_roots,
    boosted_telegraph_1d,
    evolve_brio_wu_ideal,
    evolve_brio_wu_imex,
    evolve_brio_wu_oneform,
    evolve_telegraph_1d,
    evolve_telegraph_2d_fct,
    linearized_front_eigenvalues,
    magnetosonic_front_speeds,
    rotated_boosted_telegraph_2d,
    telegraph_amplitude,
    telegraph_modes,
)


def test_telegraph_modes_and_matrix_exponential_closure() -> None:
    """Verify overdamped, critical repeated, and oscillatory roots against expm."""
    s_slow, s_fast = telegraph_modes(1.0, 0.1, 0.1)
    assert s_slow.real == pytest.approx(-0.1010205144336438, rel=1e-12)
    assert s_fast.real == pytest.approx(-9.898979485566356, rel=1e-12)

    s1, s2 = telegraph_modes(2.0 * np.pi, 0.1, 0.1)
    assert s1.real == pytest.approx(-5.0, rel=1e-13)
    assert abs(s1.imag) == pytest.approx(3.80505159024, rel=1e-10)
    assert s2 == pytest.approx(np.conj(s1))

    k_tiny = 1.0e-6
    ss_tiny, _ = telegraph_modes(k_tiny, 0.2, 0.2)
    assert ss_tiny.real == pytest.approx(-0.2 * k_tiny**2, rel=1e-10)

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
    x_128 = -0.5 + (np.arange(128) + 0.5) / 128.0
    w0 = boosted_telegraph_1d(x_128, 0.0)
    assert float(np.min(w0["b_y"])) == pytest.approx(-6.90425, abs=5e-4)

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


def test_alfven_cubic_repaired_b9d_and_superluminal_benchmarks() -> None:
    """Verify Alfvén cubic, repaired B9d vs 6-var eigenproblem, and superluminal counterexamples."""
    roots = alfven_dispersion_roots(1.0, 1.0, 0.5, np.sqrt(0.5), 2.0 * np.pi, 2.0, 0.01, 0.02)
    real_root = roots[np.argmin(np.abs(np.imag(roots)))]
    osc_root = roots[np.argmax(np.imag(roots))]
    assert real_root.real == pytest.approx(-49.60230, rel=1e-4)
    assert osc_root.real == pytest.approx(-0.198852, rel=1e-4)
    assert osc_root.imag == pytest.approx(1.221079, rel=1e-4)

    wf_ok = magnetosonic_front_speeds(
        2.0, 1.0, 0.0, 0.5, 4.0 / 3.0, 0.5, 1.0, use_printed_typo=False
    )
    wf_typo = magnetosonic_front_speeds(
        2.0, 1.0, 0.0, 0.5, 4.0 / 3.0, 0.5, 1.0, use_printed_typo=True
    )
    assert wf_ok.is_real is True
    np.testing.assert_allclose(wf_ok.w_ms_roots**2, [0.0, 2.0 / 9.0, 0.5], atol=1e-12)
    assert wf_typo.is_real is False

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
        ev = linearized_front_eigenvalues(rho, p, b0, cth, gh, r, tau)
        ev_pos = np.sort(np.abs(np.real(ev)))[0::2]
        np.testing.assert_allclose(wf.w_ms_roots, ev_pos, atol=1e-11)


def test_telegraph_critical_and_near_critical_precision() -> None:
    """Verify exact real critical root, near-critical amplitude, and small-k mode."""
    sp, sm = telegraph_modes(5.0, 0.1, 0.1)
    assert sp.imag == 0.0 and sm.imag == 0.0
    assert sp.real == pytest.approx(-5.0, rel=1e-15)

    s_slow, _ = telegraph_modes(1.0e-12, 0.1, 0.1)
    assert s_slow.real == pytest.approx(-1.0e-25, rel=1e-12, abs=0.0)

    k_nc = 4.999999999995
    f_nc = telegraph_amplitude(0.35, k_nc, 0.1, 0.1, 1.3, -0.7)
    y_ref = expm(np.array([[0.0, 1.0], [-0.1 * k_nc**2 / 0.1, -1.0 / 0.1]]) * 0.35) @ np.array(
        [1.3, -0.7]
    )
    assert float(f_nc) == pytest.approx(float(y_ref[0]), rel=1e-14, abs=1e-14)


def test_liberated_telegraph_and_brio_wu_solvers() -> None:
    """Smoke-test the liberated 1D/2D telegraph and Brio-Wu evolution solvers on coarse grids."""
    res1 = evolve_telegraph_1d(32, t_end=0.1)
    assert res1["l1"] < 5.0e-3
    assert np.all(np.isfinite(res1["b_y_num"]))

    res2 = evolve_telegraph_2d_fct(32, t_end=0.1)
    assert res2["l1_b"] < 1.0e-2
    assert res2["div_drift"] < 1.0e-10

    id_res = evolve_brio_wu_ideal(48, t_end=0.08)
    of_res = evolve_brio_wu_oneform(48, r=0.01, tau=0.02, t_end=0.08)
    im_res = evolve_brio_wu_imex(48, eta=0.01, t_end=0.08)
    for out in (id_res, of_res, im_res):
        assert np.all(np.isfinite(out["By"]))
        assert np.all(out["p"] > 0.0)
        assert float(out["cons_err"]) < 1.0e-11
    assert float(im_res["max_imp_res"]) < 1.0e-11


def test_invalid_wave_inputs_rejected() -> None:
    """Verify wave, wavefront, and evolution interfaces reject invalid physical inputs."""
    with pytest.raises(ValueError):
        boosted_telegraph_1d(np.array([0.0]), 0.1, r=-0.1, tau=-0.1)
    with pytest.raises(ValueError):
        linearized_front_eigenvalues(1.0, 1.0, 0.5, 1.2, 2.0, 0.01, 0.02)
    # High #1: reject zero/negative CFL, negative fixed_nsteps, non-positive t_end
    with pytest.raises(ValueError):
        evolve_telegraph_1d(16, cfl=0.0)
    with pytest.raises(ValueError):
        evolve_telegraph_2d_fct(16, t_end=0.0)
    with pytest.raises(ValueError):
        evolve_brio_wu_oneform(16, 0.01, 0.02, fixed_nsteps=-1)
    with pytest.raises(ValueError):
        evolve_brio_wu_ideal(16, cfl=-0.1)
    with pytest.raises(ValueError):
        evolve_brio_wu_imex(16, eta=0.01, t_end=-0.1)
    # High #2: 2D solver enforces alpha_M = tau + (tau - r)|u|^2 > 0 like constitutive layer
    for bad_r in (1.0, 1.2):
        with pytest.raises(ValueError):
            evolve_telegraph_2d_fct(16, t_end=0.01, u_y_rot=0.5, r=bad_r, tau=0.2)
    # Medium #10: custom initial_state arrays work across all 3 1D RMHD solvers
    rho0 = np.full(24, 1.0)
    p0 = np.full(24, 0.5)
    ux0 = np.zeros(24)
    by0 = np.full(24, 0.2)
    out_of = evolve_brio_wu_oneform(24, 0.01, 0.02, t_end=0.02, initial_state=(rho0, p0, ux0, by0))
    assert int(out_of["steps"]) > 0
    np.testing.assert_allclose(out_of["rho"], 1.0, atol=1e-12)
    # Periodic smooth initial-condition branch stays runnable and conservative
    out_per = evolve_brio_wu_oneform(24, 0.01, 0.04, t_end=0.02, periodic_ic=True, fixed_nsteps=4)
    assert int(out_per["steps"]) == 4 and float(out_per["cons_err"]) < 1.0e-12
