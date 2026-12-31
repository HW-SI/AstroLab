"""Joint AGN population demographics: bolometric, SMF, XLF, ERDF, and smoothing.

Implements reusable building blocks for constructing joint comoving AGN number
densities ``d^2 rho_AGN / (d log10 L_X d log10 lambda_Edd)`` [Mpc^-3 dex^-2]
from host-galaxy stellar mass functions (SMF), specific X-ray accretion-rate
distributions (sARDF), black-hole-to-stellar mass relations with analytic
Jacobians, hard X-ray luminosity functions (XLF), and curvature-penalized
cubic B-spline smoothing.

Units & conventions
-------------------
- ``L_X`` : intrinsic rest-frame 2-10 keV luminosity [erg s^-1]
- ``L_bol`` : bolometric luminosity [erg s^-1]
- ``lambda_Edd`` : bolometric Eddington ratio ``L_bol / L_Edd`` (dimensionless),
  distinct from broadband X-ray Eddington ratio ``L_{0.1-100 keV} / L_Edd``
- ``M_star`` : host-galaxy stellar mass [M_sun]
- ``M_bh`` : black-hole mass [M_sun]
- ``lambda_X`` : specific X-ray accretion rate ``L_X / M_star`` [erg s^-1 M_sun^-1]
- Densities per dex carry units [Mpc^-3 dex^-1] (1D) or [Mpc^-3 dex^-2] (2D).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import interpolate, optimize

FloatArray = NDArray[np.float64]

L_SUN_ERG_S: float = 3.828e33
L_EDD_PER_MSUN_ERG_S: float = 1.26e38
LN10: float = float(np.log(10.0))


@dataclass(frozen=True)
class JointAGNPopulation:
    """Container for a constructed 3D joint AGN population density."""

    log_lx_grid: FloatArray  # shape (N_x,)
    log_lambda_grid: FloatArray  # shape (N_u,)
    z_grid: FloatArray  # shape (N_z,)
    rho_raw: FloatArray  # shape (N_z, N_x, N_u), unsmoothed XLF-normalized [Mpc^-3 dex^-2]
    rho_joint: FloatArray  # shape (N_z, N_x, N_u), smoothed & XLF-normalized [Mpc^-3 dex^-2]
    cerpdf_per_dex: FloatArray  # shape (N_z, N_x, N_u), (ln 10) lambda P_lambda [dex^-1]
    xlf_input: FloatArray  # shape (N_z, N_x), input hard XLF [Mpc^-3 dex^-1]


def bolometric_correction_duras(
    l_x_erg_s: ArrayLike,
    *,
    l_sun_erg_s: float = L_SUN_ERG_S,
) -> FloatArray:
    """Solve Duras et al. (2020) implicit 2-10 keV bolometric correction k_X(L_bol).

    Solves ``L_bol = k_X(L_bol) * L_X`` with
    ``k_X = 10.96 * [1 + (log10(L_bol / L_sun) / 11.93)^17.79]``.
    """
    lx = np.asarray(l_x_erg_s, dtype=np.float64)
    flat = np.atleast_1d(lx).ravel()
    out = np.empty_like(flat)
    for i, val in enumerate(flat):
        if val <= 0.0:
            raise ValueError("l_x_erg_s must be strictly positive.")
        log_lx = float(np.log10(val))

        def resid(log_lbol: float) -> float:
            ratio = (log_lbol - np.log10(l_sun_erg_s)) / 11.93
            kx = 10.96 * (1.0 + max(ratio, 0.0) ** 17.79)
            return float(np.log10(kx) + log_lx - log_lbol)

        sol = optimize.brentq(resid, log_lx + 0.5, log_lx + 6.0, xtol=1e-12)
        out[i] = 10.0 ** (sol - log_lx)
    return out.reshape(lx.shape)


def bolometric_correction_hopkins(
    l_x_erg_s: ArrayLike,
    *,
    l_sun_erg_s: float = L_SUN_ERG_S,
) -> FloatArray:
    """Solve Hopkins et al. (2007) implicit 2-10 keV bolometric correction k_X(L_bol).

    Solves ``L_bol = k_X(L_bol) * L_X`` with
    ``k_X = 10.83 * (L_bol / (10^10 L_sun))^0.28 + 6.08 * (L_bol / (10^10 L_sun))^-0.02``.
    """
    lx = np.asarray(l_x_erg_s, dtype=np.float64)
    flat = np.atleast_1d(lx).ravel()
    out = np.empty_like(flat)
    scale = 1.0e10 * l_sun_erg_s
    for i, val in enumerate(flat):
        if val <= 0.0:
            raise ValueError("l_x_erg_s must be strictly positive.")
        log_lx = float(np.log10(val))

        def resid(log_lbol: float) -> float:
            b = (10.0**log_lbol) / scale
            kx = 10.83 * (b**0.28) + 6.08 * (b ** (-0.02))
            return float(np.log10(kx) + log_lx - log_lbol)

        sol = optimize.brentq(resid, log_lx + 0.5, log_lx + 6.0, xtol=1e-12)
        out[i] = 10.0 ** (sol - log_lx)
    return out.reshape(lx.shape)


def bolometric_correction_hybrid(
    l_x_erg_s: ArrayLike,
    *,
    switch_lx_erg_s: float = 1.0e45,
    l_sun_erg_s: float = L_SUN_ERG_S,
) -> FloatArray:
    """Hybrid Duras+2020 (L_X <= 1e45) / Hopkins+2007 (L_X > 1e45) correction.

    Preserves the ~5.4% branch discontinuity at ``L_X = 1e45 erg s^-1`` from
    Wei et al. (2026) Eqs. (2)-(3).
    """
    lx = np.asarray(l_x_erg_s, dtype=np.float64)
    flat = np.atleast_1d(lx).ravel()
    out = np.empty_like(flat)
    lo = flat <= switch_lx_erg_s
    if np.any(lo):
        out[lo] = bolometric_correction_duras(flat[lo], l_sun_erg_s=l_sun_erg_s)
    if np.any(~lo):
        out[~lo] = bolometric_correction_hopkins(flat[~lo], l_sun_erg_s=l_sun_erg_s)
    return out.reshape(lx.shape)


def black_hole_mass_rv15_luminosity(
    m_star_msun: ArrayLike,
    l_x_erg_s: ArrayLike,
    *,
    a_m_msun: float = 1.29e7,
    beta_m: float = 0.83,
    rv15_norm_msun: float = 10.0**7.45,
    rv15_slope: float = 1.05,
) -> FloatArray:
    """Reines & Volonteri (2015) relation plus additive power-law Delta M(L_X).

    ``M_BH(M_star, L_X) = 10^7.45 (M_star / 10^11)^1.05 + A_M (L_X / 10^44)^beta_M`` [M_sun].
    """
    m_star = np.asarray(m_star_msun, dtype=np.float64)
    lx = np.asarray(l_x_erg_s, dtype=np.float64)
    delta_m = a_m_msun * np.power(lx / 1.0e44, beta_m)
    return rv15_norm_msun * np.power(m_star / 1.0e11, rv15_slope) + delta_m


def invert_stellar_mass_from_bh(
    m_bh_msun: ArrayLike,
    l_x_erg_s: ArrayLike,
    *,
    a_m_msun: float = 1.29e7,
    beta_m: float = 0.83,
    rv15_norm_msun: float = 10.0**7.45,
    rv15_slope: float = 1.05,
) -> FloatArray:
    """Invert ``M_BH(M_star, L_X)`` to obtain ``log10(M_star / M_sun)``.

    Returns ``np.nan`` where ``M_BH <= Delta M(L_X)`` (outside physical support).
    """
    m_bh = np.asarray(m_bh_msun, dtype=np.float64)
    lx = np.asarray(l_x_erg_s, dtype=np.float64)
    delta_m = a_m_msun * np.power(lx / 1.0e44, beta_m)
    diff = m_bh - delta_m
    out = np.full(np.broadcast(m_bh, lx).shape, np.nan, dtype=np.float64)
    valid = diff > 0.0
    if np.any(valid):
        out[valid] = 11.0 + np.log10(diff[valid] / rv15_norm_msun) / rv15_slope
    return out


def log_stellar_mass_jacobian(
    m_bh_msun: ArrayLike,
    l_x_erg_s: ArrayLike,
    *,
    a_m_msun: float = 1.29e7,
    beta_m: float = 0.83,
    rv15_slope: float = 1.05,
) -> FloatArray:
    """Analytic Jacobian ``J = |d(log10 M_star, log10 lam_X) / d(log10 L_X, log10 lam_Edd)|``.

    Since ``log10 lambda_X = log10 L_X - log10 M_star``, the 2x2 determinant
    reduces to ``|d log10 M_star / d log10 lambda_Edd|_{L_X} = M_BH / [slope * (M_BH - Delta M)]``.
    Returns ``0.0`` where ``M_BH <= Delta M``.
    """
    m_bh = np.asarray(m_bh_msun, dtype=np.float64)
    lx = np.asarray(l_x_erg_s, dtype=np.float64)
    delta_m = a_m_msun * np.power(lx / 1.0e44, beta_m)
    diff = m_bh - delta_m
    out = np.zeros(np.broadcast(m_bh, lx).shape, dtype=np.float64)
    valid = diff > 0.0
    if np.any(valid):
        m_b = np.broadcast_to(m_bh, out.shape)
        out[valid] = m_b[valid] / (rv15_slope * diff[valid])
    return out


def double_schechter_smf_wright18(
    log_m_star: ArrayLike,
    z: ArrayLike,
) -> FloatArray:
    """Total galaxy stellar mass function ``d rho_gal / d log10 M_star`` [Mpc^-3 dex^-1].

    Uses the Wright et al. (2018) Table A3 two-component Schechter quadratic
    redshift regressions from combined GAMA + G10-COSMOS + 3D-HST.
    """
    m = np.asarray(log_m_star, dtype=np.float64)
    zv = np.asarray(z, dtype=np.float64)
    m_star = 10.831 + 0.153 * zv - 0.033 * zv**2
    alpha1 = -0.579 + 0.048 * zv + 0.022 * zv**2
    alpha2 = -1.489 - 0.087 * zv + 0.016 * zv**2
    phi1 = np.power(10.0, -2.312 - 0.658 * zv + 0.016 * zv**2)
    phi2 = np.power(10.0, -3.326 - 0.158 * zv - 0.002 * zv**2)
    x = np.power(10.0, m - m_star)
    return LN10 * np.exp(-x) * (phi1 * np.power(x, alpha1 + 1.0) + phi2 * np.power(x, alpha2 + 1.0))


def ueda14_hard_xlf(
    log_lx: ArrayLike,
    z: ArrayLike,
    *,
    a_norm: float = 2.91e-6,
) -> FloatArray:
    """Intrinsic 2-10 keV AGN X-ray luminosity function ``d rho_AGN / d log10 L_X`` [Mpc^-3 dex^-1].

    Implements the Ueda et al. (2014) Table 4 luminosity-dependent density
    evolution (LDDE) model (``h = 0.7`` convention).
    """
    x = np.asarray(log_lx, dtype=np.float64)
    zv = np.asarray(z, dtype=np.float64)
    lx = np.power(10.0, x)
    l_star = 10.0**43.97
    phi0 = a_norm / (np.power(lx / l_star, 0.96) + np.power(lx / l_star, 2.71))

    p1 = 4.78 + 0.84 * (x - 44.0)
    zc1 = np.where(x <= 44.61, 1.86 * np.power(lx / (10.0**44.61), 0.29), 1.86)
    zc2 = np.where(x <= 44.0, 3.0 * np.power(lx / (10.0**44.0), -0.1), 3.0)

    e_z = np.where(
        zv <= zc1,
        np.power(1.0 + zv, p1),
        np.where(
            zv <= zc2,
            np.power(1.0 + zc1, p1) * np.power((1.0 + zv) / (1.0 + zc1), -1.5),
            np.power(1.0 + zc1, p1)
            * np.power((1.0 + zc2) / (1.0 + zc1), -1.5)
            * np.power((1.0 + zv) / (1.0 + zc2), -6.2),
        ),
    )
    return phi0 * e_z


def boxcox_log_shape(
    log_lambda_x: ArrayLike,
    mu: float,
    *,
    sigma: float = 1.0,
    xi: float = -4.67,
) -> FloatArray:
    """Log unnormalized Box-Cox shape in ``v = log10(lambda_X)`` (Zou et al. 2025 Eq. 5)."""
    v = np.asarray(log_lambda_x, dtype=np.float64)
    ratio = v / mu
    z_val = (mu / (xi * sigma)) * (np.power(ratio, xi) - 1.0)
    return (xi - 1.0) * np.log(ratio) - 0.5 * z_val**2


def solve_hybrid_accretion_parameters(
    log_a: float,
    log_lambda_c: float,
    gamma1: float,
    gamma2: float,
    *,
    v_min: float = 27.0,
    v_join: float = 31.5,
    sigma: float = 1.0,
    xi: float = -4.67,
    n_quad: int = 240,
) -> tuple[float, float, float]:
    """Solve Box-Cox ``(mu, log_amp, I_hi)`` matching Zou+2024 broken-PL at ``v_join``.

    Enforces continuity ``p_lo(v_join) = p_hi(v_join)`` and unit normalization
    ``int_{v_min}^{inf} p_hybrid(v) dv = 1``.
    """
    amp_hi = 10.0**log_a
    if log_lambda_c > v_join:
        i_hi = amp_hi * (10.0 ** (-gamma1 * (v_join - log_lambda_c)) - 1.0) / (
            gamma1 * LN10
        ) + amp_hi / (gamma2 * LN10)
        p_join = amp_hi * 10.0 ** (-gamma1 * (v_join - log_lambda_c))
    else:
        i_hi = amp_hi * 10.0 ** (-gamma2 * (v_join - log_lambda_c)) / (gamma2 * LN10)
        p_join = amp_hi * 10.0 ** (-gamma2 * (v_join - log_lambda_c))

    target_lo = max(1.0 - i_hi, 1.0e-6)
    v_grid = np.linspace(v_min, v_join, n_quad)

    def resid(mu: float) -> float:
        lf = boxcox_log_shape(v_grid, mu, sigma=sigma, xi=xi) - float(
            boxcox_log_shape(v_join, mu, sigma=sigma, xi=xi)
        )
        peak = float(np.max(lf))
        area = float(np.trapezoid(np.exp(lf - peak), v_grid))
        log_area = float(np.log(p_join)) + peak + float(np.log(max(area, 1.0e-300)))
        return log_area - float(np.log(target_lo))

    mu_lo, mu_hi = v_min, 42.0
    r_lo = resid(mu_lo)
    r_hi = resid(mu_hi)
    if r_lo * r_hi < 0.0:
        mu_sol = float(optimize.brentq(resid, mu_lo, mu_hi, xtol=1e-9))
    else:
        grid_mu = np.linspace(v_min, 38.0, 80)
        vals = np.array([resid(float(m)) for m in grid_mu])
        idx_max = int(np.argmax(vals))
        if vals[idx_max] > 0.0 and r_hi < 0.0:
            mu_sol = float(optimize.brentq(resid, float(grid_mu[idx_max]), mu_hi, xtol=1e-9))
        else:
            raise RuntimeError(
                "No valid Box-Cox location parameter mu satisfies continuity and unit "
                f"normalization for (logA={log_a:.3f}, loglc={log_lambda_c:.3f}, "
                f"g1={gamma1:.3f}, g2={gamma2:.3f}, I_hi={i_hi:.4f})."
            )

    log_amp = float(np.log(p_join)) - float(boxcox_log_shape(v_join, mu_sol, sigma=sigma, xi=xi))
    return mu_sol, log_amp, float(i_hi)


def _refine_hybrid_mu_vectorized(
    mu_init: FloatArray,
    p_join: FloatArray,
    target_lo: FloatArray,
    *,
    v_min: float = 27.0,
    v_join: float = 31.5,
    sigma: float = 1.0,
    xi: float = -4.67,
    n_quad: int = 120,
    n_iter: int = 6,
) -> tuple[FloatArray, FloatArray]:
    """Vectorized damped Newton/secant refinement of Box-Cox ``(mu, log_amp)``.

    Eliminates interpolation drift in the nonlinear continuity + normalization
    constraints at every evaluated ``(M_star, z)`` point.
    """
    v_grid = np.linspace(v_min, v_join, n_quad)[None, :]  # (1, Q)
    mu = np.asarray(mu_init, dtype=np.float64).copy()
    log_pj = np.log(np.maximum(p_join, 1.0e-300))
    log_tlo = np.log(np.maximum(target_lo, 1.0e-300))

    def _eval_resid(mu_vec: FloatArray) -> FloatArray:
        m2 = mu_vec[:, None]
        lf = boxcox_log_shape(v_grid, m2, sigma=sigma, xi=xi) - boxcox_log_shape(
            v_join, m2, sigma=sigma, xi=xi
        )
        peak = np.max(lf, axis=1, keepdims=True)
        area = np.trapezoid(np.exp(lf - peak), v_grid[0], axis=1)
        return log_pj + peak[:, 0] + np.log(np.maximum(area, 1.0e-300)) - log_tlo

    eps = 1.0e-4
    for _ in range(n_iter):
        f0 = _eval_resid(mu)
        if float(np.max(np.abs(f0))) < 1.0e-7:
            break
        fp = _eval_resid(mu + eps)
        deriv = (fp - f0) / eps
        step = np.where(np.abs(deriv) > 1.0e-12, f0 / deriv, 0.0)
        mu = np.clip(mu - np.clip(step, -1.0, 1.0), v_min, 42.0)

    log_amp = log_pj - boxcox_log_shape(v_join, mu, sigma=sigma, xi=xi)
    return mu, log_amp


def smooth_1d_penalized_bspline(
    x: ArrayLike,
    y: ArrayLike,
    *,
    target_edf: float = 8.0,
    max_interior_knots: int = 20,
) -> FloatArray:
    """1D curvature-penalized cubic B-spline smoother tuned to ``target_edf``.

    Minimizes ``||B c - y||^2 + lambda ||D_2 c||^2`` where ``lambda >= 0`` is
    selected by root-finding ``tr((B^T B + lambda P)^{-1} B^T B) = target_edf``.
    """
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    n = xv.size
    if n <= 4:
        return yv.copy()

    degree = 3
    n_int = min(max(n - 4, 2), max_interior_knots)
    # Uniform interior knots on [xv[0], xv[-1]] prevent tiny knot spans & ill-conditioning
    t_int = np.linspace(xv[0], xv[-1], n_int + 2)[1:-1]
    knots = np.concatenate([np.repeat(xv[0], degree + 1), t_int, np.repeat(xv[-1], degree + 1)])
    design = interpolate.BSpline.design_matrix(xv, knots, degree).toarray()
    nb = design.shape[1]

    # True integrated squared curvature penalty P_ij = int B_i''(x) B_j''(x) dx
    # (exact 2-point Gauss-Legendre per unique knot span, exact for piecewise linear B_i'')
    u_knots = np.unique(knots)
    gl_xi = np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)], dtype=np.float64)
    quad_x = []
    quad_w = []
    for a_k, b_k in zip(u_knots[:-1], u_knots[1:]):
        half = 0.5 * (b_k - a_k)
        mid = 0.5 * (a_k + b_k)
        quad_x.append(mid + half * gl_xi)
        quad_w.append(np.array([half, half], dtype=np.float64))
    qx = np.concatenate(quad_x)
    qw = np.concatenate(quad_w)
    b2 = np.empty((qx.size, nb), dtype=np.float64)
    for j in range(nb):
        c_j = np.zeros(nb, dtype=np.float64)
        c_j[j] = 1.0
        b2[:, j] = interpolate.BSpline(knots, c_j, degree).derivative(2)(qx)
    penalty = (b2.T * qw) @ b2
    btb = design.T @ design
    bty = design.T @ yv

    # Trace-normalize penalty so lambda ~ O(1) regardless of domain span or knot count
    tr_btb = float(np.trace(btb))
    tr_pen = float(np.trace(penalty))
    if tr_pen > 0.0:
        penalty = penalty * (tr_btb / tr_pen)

    edf_max = min(float(nb), float(n))
    eye_nb = np.eye(nb, dtype=np.float64)
    ridge = 1.0e-12 * max(tr_btb / nb, 1.0)
    if target_edf >= edf_max - 0.05:
        lam = 1.0e-10
    else:

        def edf_resid(log_lam: float) -> float:
            lam_val = 10.0**log_lam
            mat = btb + lam_val * penalty + ridge * eye_nb
            hat = np.linalg.solve(mat, btb)
            return float(np.trace(hat)) - target_edf

        lo, hi = -10.0, 8.0
        f_lo, f_hi = edf_resid(lo), edf_resid(hi)
        if f_lo * f_hi < 0.0:
            lam = 10.0 ** float(optimize.brentq(edf_resid, lo, hi, xtol=1e-4))
        else:
            lam = 10.0 ** lo if abs(f_lo) < abs(f_hi) else 10.0**hi

    coeffs = np.linalg.solve(btb + lam * penalty + ridge * eye_nb, bty)
    return np.asarray(design @ coeffs, dtype=np.float64)


def construct_joint_agn_population(
    log_lx_grid: ArrayLike,
    log_lambda_grid: ArrayLike,
    z_grid: ArrayLike,
    zou24_maps: dict[str, FloatArray],
    *,
    a_m_msun: float = 1.29e7,
    beta_m: float = 0.83,
    log_m_bounds: tuple[float, float] = (9.5, 12.0),
    z_floor: float = 0.05,
    boxcox_sigma: float = 1.0,
    boxcox_xi: float = -4.67,
    smooth: bool = True,
    target_edf: float = 8.0,
    n_m_tab: int = 41,
) -> JointAGNPopulation:
    """Construct the 3D joint AGN population density ``tilde_rho_AGN(x, u; z)``.

    Parameters
    ----------
    log_lx_grid : array-like
        Grid in ``x = log10(L_X / [erg s^-1])``.
    log_lambda_grid : array-like
        Grid in ``u = log10(lambda_Edd)``.
    z_grid : array-like
        Redshift grid (``0 <= z <= 4``); for ``z < z_floor`` the ``z_floor``
        host-galaxy and accretion-rate shape is adopted per Wei et al. (2026).
    zou24_maps : dict
        Dictionary containing ``logm_grid``, ``log1pz_grid``, ``logA``,
        ``loglambdac``, ``gamma1``, ``gamma2`` from Zou et al. (2024).
    """
    x_grid = np.asarray(log_lx_grid, dtype=np.float64)
    u_grid = np.asarray(log_lambda_grid, dtype=np.float64)
    zv_grid = np.asarray(z_grid, dtype=np.float64)
    nz, nx, nu = zv_grid.size, x_grid.size, u_grid.size

    logm_g = np.asarray(zou24_maps["logm_grid"], dtype=np.float64)
    log1pz_g = np.asarray(zou24_maps["log1pz_grid"], dtype=np.float64)
    interps = {
        key: interpolate.RegularGridInterpolator(
            (logm_g, log1pz_g),
            np.asarray(zou24_maps[key], dtype=np.float64),
            bounds_error=False,
            fill_value=None,
        )
        for key in ("logA", "loglambdac", "gamma1", "gamma2")
    }

    lx_arr = np.power(10.0, x_grid)
    kx_arr = bolometric_correction_hybrid(lx_arr)
    lbol_arr = kx_arr * lx_arr
    lam_edd_arr = np.power(10.0, u_grid)

    m_lo, m_hi = log_m_bounds
    m_tab = np.linspace(m_lo, m_hi, n_m_tab)

    xlf_input = np.empty((nz, nx), dtype=np.float64)
    rho_raw = np.zeros((nz, nx, nu), dtype=np.float64)
    log_cer = np.full((nz, nx, nu), -np.inf, dtype=np.float64)

    # Cache Box-Cox parameters for repeated z_eff (e.g., z <= 0.05)
    z_cache: dict[float, FloatArray] = {}
    for iz, z_val in enumerate(zv_grid):
        z_eff = max(float(z_val), z_floor)
        if z_eff not in z_cache:
            l1pz = float(np.log10(1.0 + z_eff))
            pts = np.column_stack([m_tab, np.full(n_m_tab, l1pz)])
            log_a_arr = interps["logA"](pts)
            log_lc_arr = interps["loglambdac"](pts)
            g1_arr = interps["gamma1"](pts)
            g2_arr = interps["gamma2"](pts)
            params = np.empty((n_m_tab, 6), dtype=np.float64)
            for im in range(n_m_tab):
                mu_s, log_amp_s, _ = solve_hybrid_accretion_parameters(
                    float(log_a_arr[im]),
                    float(log_lc_arr[im]),
                    float(g1_arr[im]),
                    float(g2_arr[im]),
                    sigma=boxcox_sigma,
                    xi=boxcox_xi,
                )
                params[im] = (
                    10.0 ** float(log_a_arr[im]),
                    float(log_lc_arr[im]),
                    float(g1_arr[im]),
                    float(g2_arr[im]),
                    mu_s,
                    log_amp_s,
                )
            z_cache[z_eff] = params
        params = z_cache[z_eff]

        raw_slice = np.zeros((nx, nu), dtype=np.float64)
        for ix in range(nx):
            m_bh = lbol_arr[ix] / (L_EDD_PER_MSUN_ERG_S * lam_edd_arr)
            m_val = invert_stellar_mass_from_bh(m_bh, lx_arr[ix], a_m_msun=a_m_msun, beta_m=beta_m)
            in_dom = np.isfinite(m_val) & (m_val >= m_lo) & (m_val <= m_hi)
            if not np.any(in_dom):
                continue
            mv = m_val[in_dom]
            jac = log_stellar_mass_jacobian(
                m_bh[in_dom], lx_arr[ix], a_m_msun=a_m_msun, beta_m=beta_m
            )
            smf = double_schechter_smf_wright18(mv, z_eff)
            v_val = x_grid[ix] - mv
            # Evaluate Zou+2024 broken-PL parameters directly at mv and refine Box-Cox
            # (mu, log_amp) to preserve exact continuity at v=31.5 and unit integral on [27, inf)
            pts_mv = np.column_stack([mv, np.full(mv.size, float(np.log10(1.0 + z_eff)))])
            a_v = np.power(10.0, interps["logA"](pts_mv))
            lc_v = interps["loglambdac"](pts_mv)
            g1_v = interps["gamma1"](pts_mv)
            g2_v = interps["gamma2"](pts_mv)

            p_hi = np.where(
                v_val <= lc_v,
                a_v * np.power(10.0, -g1_v * (v_val - lc_v)),
                a_v * np.power(10.0, -g2_v * (v_val - lc_v)),
            )
            p_lo = np.zeros_like(v_val)
            need_lo = (v_val >= 27.0) & (v_val < 31.5)
            if np.any(need_lo):
                a_l, lc_l, g1_l, g2_l = a_v[need_lo], lc_v[need_lo], g1_v[need_lo], g2_v[need_lo]
                i_hi_l = np.where(
                    lc_l > 31.5,
                    a_l * (np.power(10.0, -g1_l * (31.5 - lc_l)) - 1.0) / (g1_l * LN10)
                    + a_l / (g2_l * LN10),
                    a_l * np.power(10.0, -g2_l * (31.5 - lc_l)) / (g2_l * LN10),
                )
                p_join_l = np.where(
                    lc_l > 31.5,
                    a_l * np.power(10.0, -g1_l * (31.5 - lc_l)),
                    a_l * np.power(10.0, -g2_l * (31.5 - lc_l)),
                )
                mu_init = np.interp(mv[need_lo], m_tab, params[:, 4])
                mu_ref, lamp_ref = _refine_hybrid_mu_vectorized(
                    mu_init,
                    p_join_l,
                    np.maximum(1.0 - i_hi_l, 1.0e-6),
                    sigma=boxcox_sigma,
                    xi=boxcox_xi,
                )
                lf_lo = lamp_ref + boxcox_log_shape(
                    v_val[need_lo], mu_ref, sigma=boxcox_sigma, xi=boxcox_xi
                )
                p_lo[need_lo] = np.exp(np.clip(lf_lo, -700.0, 50.0))

            p_hyb = np.where(v_val >= 31.5, p_hi, p_lo)
            raw_slice[ix, in_dom] = jac * smf * p_hyb

        xlf_z = ueda14_hard_xlf(x_grid, z_val)
        xlf_input[iz] = xlf_z
        norm = np.trapezoid(raw_slice, u_grid, axis=1)
        cer_z = np.where(norm[:, None] > 0.0, raw_slice / np.maximum(norm, 1.0e-300)[:, None], 0.0)
        rho_raw[iz] = cer_z * xlf_z[:, None]
        pos = cer_z > 0.0
        log_cer[iz, pos] = np.log(cer_z[pos])

    if smooth:
        lp = log_cer.copy()
        # 1. Along log10 L_X
        for iz in range(nz):
            for iu in range(nu):
                m = np.isfinite(lp[iz, :, iu])
                if int(np.sum(m)) >= 5:
                    lp[iz, m, iu] = smooth_1d_penalized_bspline(
                        x_grid[m], lp[iz, m, iu], target_edf=target_edf
                    )
        # 2. Along log10 lambda_Edd
        for iz in range(nz):
            for ix in range(nx):
                m = np.isfinite(lp[iz, ix, :])
                if int(np.sum(m)) >= 5:
                    lp[iz, ix, m] = smooth_1d_penalized_bspline(
                        u_grid[m], lp[iz, ix, m], target_edf=target_edf
                    )
        # 3. Along log10(1 + z)
        l1pz_grid = np.log10(1.0 + zv_grid)
        for ix in range(nx):
            for iu in range(nu):
                m = np.isfinite(lp[:, ix, iu])
                if int(np.sum(m)) >= 5:
                    lp[m, ix, iu] = smooth_1d_penalized_bspline(
                        l1pz_grid[m], lp[m, ix, iu], target_edf=target_edf
                    )
    else:
        lp = log_cer

    cerpdf_per_dex = np.zeros_like(rho_raw)
    rho_joint = np.zeros_like(rho_raw)
    for iz in range(nz):
        cer = np.where(np.isfinite(lp[iz]), np.exp(np.clip(lp[iz], -700.0, 50.0)), 0.0)
        norm = np.trapezoid(cer, u_grid, axis=1)
        cer_norm = np.where(norm[:, None] > 0.0, cer / np.maximum(norm, 1.0e-300)[:, None], 0.0)
        cerpdf_per_dex[iz] = cer_norm
        rho_joint[iz] = cer_norm * xlf_input[iz][:, None]

    return JointAGNPopulation(
        log_lx_grid=x_grid,
        log_lambda_grid=u_grid,
        z_grid=zv_grid,
        rho_raw=rho_raw,
        rho_joint=rho_joint,
        cerpdf_per_dex=cerpdf_per_dex,
        xlf_input=xlf_input,
    )


def marginalize_erdf_xlf(
    pop: JointAGNPopulation,
    *,
    log_lx_range: tuple[float, float] | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Compute marginalized ERDF(z, u) and XLF(z, x) from a ``JointAGNPopulation``."""
    x = pop.log_lx_grid
    if log_lx_range is not None:
        mask = (x >= log_lx_range[0] - 1.0e-12) & (x <= log_lx_range[1] + 1.0e-12)
        erdf = np.trapezoid(pop.rho_joint[:, mask, :], x[mask], axis=1)
    else:
        erdf = np.trapezoid(pop.rho_joint, x, axis=1)
    xlf = np.trapezoid(pop.rho_joint, pop.log_lambda_grid, axis=2)
    return np.asarray(erdf, dtype=np.float64), np.asarray(xlf, dtype=np.float64)


def effective_eddington_ratio_mode(
    pop: JointAGNPopulation,
    *,
    subgrid_parabolic: bool = True,
) -> FloatArray:
    """Mode ``lambda_Edd^eff(z, L_X) = argmax_lambda tilde_rho_AGN`` (Eq. 11)."""
    u = pop.log_lambda_grid
    rho = pop.rho_joint
    nz, nx, nu = rho.shape
    u_mode = np.empty((nz, nx), dtype=np.float64)
    for iz in range(nz):
        for ix in range(nx):
            col = rho[iz, ix]
            k = int(np.argmax(col))
            if subgrid_parabolic and 0 < k < nu - 1 and col[k] > 0.0:
                y0, y1, y2 = np.log(np.maximum(col[k - 1 : k + 2], 1.0e-300))
                denom = y0 - 2.0 * y1 + y2
                if denom < -1.0e-12:
                    shift = np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)
                    du = u[k + 1] - u[k]
                    u_mode[iz, ix] = u[k] + shift * du
                    continue
            u_mode[iz, ix] = u[k]
    return np.power(10.0, u_mode)


def effective_eddington_ratio_fit_wei26(l_x_erg_s: ArrayLike) -> FloatArray:
    """Broken-power-law fit to local ``lambda_Edd^eff(L_X, z=0)`` (Wei+2026 Eq. 12)."""
    lx = np.asarray(l_x_erg_s, dtype=np.float64)
    kx = bolometric_correction_hybrid(lx)
    lx_b = 1.4e43
    branch = np.where(lx <= lx_b, np.power(lx / lx_b, 0.97), np.power(lx / lx_b, 0.53))
    return 0.11 * (kx / 20.0) * branch


def effective_eddington_ratio_mayers18(l_x_erg_s: ArrayLike) -> FloatArray:
    """Mayers et al. (2018) updated ``lambda_Edd^eff(L_X)`` relation (Murase+2026 Eq. 35)."""
    lx = np.asarray(l_x_erg_s, dtype=np.float64)
    kx = bolometric_correction_hybrid(lx)
    return 0.089 * (kx / 20.0) * np.power(20.0 * lx / 1.0e44, 0.42)


def effective_eddington_ratio_shen20(l_x_erg_s: ArrayLike) -> FloatArray:
    """Shen et al. (2020) ``lambda_Edd^eff(L_X)`` relation (Murase+2026 Eq. 36)."""
    lx = np.asarray(l_x_erg_s, dtype=np.float64)
    kx = bolometric_correction_hybrid(lx)
    lbol = kx * lx
    return 0.015 * np.power(lbol / 1.0e44, 0.469)
