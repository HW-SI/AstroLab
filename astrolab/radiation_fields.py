"""Spatially resolved interstellar radiation fields on cylindrical `(r, z)` grids.

Provides wavelength-space spectral energy densities `u_lambda(r, z, lambda)`, their exact
conversion to photon-energy space for inverse-Compton kernels, band integrals and
energy-weighted mean photon energies, a bilinear `(r, z)` interpolator with explicit
large-height extrapolation, and a builder for multi-component greybody fields.

Units and conventions:
    * Wavelengths in micrometres (`um`); photon energies in eV unless a function states erg.
    * Spectral energy density `u_lambda` in `eV cm^-3 um^-1`, so that the energy density is
      `u = integral u_lambda d(lambda)` in `eV cm^-3`.
    * Change of variables `eps = h c / lambda`: `u_eps = u_lambda * lambda^2 / (h c)` and the
      differential photon number density is `n(eps) = u_eps / eps = u_lambda lambda^3 / (h c)^2`
      in `cm^-3 eV^-1` (or `cm^-3 erg^-1`).
    * Band integrals treat `lambda * u_lambda` as piecewise linear in `ln(lambda)`, so
      adjacent bands add up exactly to the integral over their union.
    * Positions are Galactocentric cylindrical `(r, z)` in kpc; fields are assumed symmetric
      about the `z = 0` plane and are evaluated at `|z|`.

Applicability limits:
    * `SpatialISRFGrid` never extrapolates in radius: positions outside the tabulated `r`
      range raise `ValueError`. Above the highest tabulated `z` the field is continued as a
      power law in `z` anchored at the last node (see `SpatialISRFGrid`).
    * Greybody components built by `composite_isrf_grid` are normalized to the full Planck
      integral; a finite wavelength grid therefore holds slightly less than the requested
      energy density wherever it truncates the Planck curve.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import astropy.constants as const
import astropy.units as u
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import trapezoid

FloatArray = NDArray[np.float64]

HC_EV_UM: float = float((const.h * const.c).to_value(u.eV * u.um))
"""Planck constant times speed of light, `h c ~ 1.23984 eV um`."""

K_B_EV_K: float = float(const.k_B.to_value(u.eV / u.K))
"""Boltzmann constant in `eV K^-1`."""

EV_TO_ERG: float = 1.602176634e-12
"""Exact electron-volt to erg conversion."""

A_RAD_EV_CM3_K4: float = float((4.0 * const.sigma_sb / const.c).to_value(u.eV / u.cm**3 / u.K**4))
"""Radiation constant `a = 4 sigma_SB / c` in `eV cm^-3 K^-4`."""

_UM3_PER_CM3: float = 1.0e12
_X_MAX_EXP: float = 700.0


def _positive_scalar(name: str, value: float) -> float:
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return val


def _wavelength_grid(wavelength_um: ArrayLike) -> FloatArray:
    lam = np.asarray(wavelength_um, dtype=np.float64)
    if lam.ndim != 1 or lam.size < 2:
        raise ValueError("wavelength_um must be a 1D array with at least 2 points.")
    if not np.all(np.isfinite(lam)) or lam[0] <= 0.0 or np.any(np.diff(lam) <= 0.0):
        raise ValueError("wavelength_um must be finite, positive, and strictly increasing.")
    return lam


def _spectrum_on_grid(lam: FloatArray, u_lambda: ArrayLike) -> FloatArray:
    spec = np.asarray(u_lambda, dtype=np.float64)
    if spec.ndim < 1 or spec.shape[-1] != lam.size:
        raise ValueError("The last axis of u_lambda must match wavelength_um.")
    if not np.all(np.isfinite(spec)) or np.any(spec < 0.0):
        raise ValueError("u_lambda must be finite and non-negative.")
    return spec


def _interp_last_axis(x_grid: FloatArray, y: FloatArray, x_query: ArrayLike) -> FloatArray:
    """Linearly interpolate `y[..., :]` tabulated on `x_grid` at `x_query` (scalar or 1D)."""
    xq = np.asarray(x_query, dtype=np.float64)
    j = np.clip(np.searchsorted(x_grid, xq, side="right") - 1, 0, x_grid.size - 2)
    t = (xq - x_grid[j]) / (x_grid[j + 1] - x_grid[j])
    return (1.0 - t) * y[..., j] + t * y[..., j + 1]


def photon_energy_ev(wavelength_um: ArrayLike) -> FloatArray:
    """Photon energy `eps = h c / lambda` in eV for wavelengths in micrometres."""
    lam = np.asarray(wavelength_um, dtype=np.float64)
    if not np.all(np.isfinite(lam)) or np.any(lam <= 0.0):
        raise ValueError("wavelength_um must be finite and strictly positive.")
    return HC_EV_UM / lam


def blackbody_u_lambda(wavelength_um: ArrayLike, temp_k: float) -> FloatArray:
    """Planck spectral energy density `u_lambda` in `eV cm^-3 um^-1`.

    Evaluates `u_lambda = (8 pi h c / lambda^5) / (exp(h c / (lambda k_B T)) - 1)`, whose
    integral over all wavelengths is the Stefan-Boltzmann energy density `a T^4`.

    Args:
        wavelength_um: Wavelengths `lambda > 0` in micrometres.
        temp_k: Blackbody temperature in Kelvin (> 0).
    """
    lam = np.asarray(wavelength_um, dtype=np.float64)
    if not np.all(np.isfinite(lam)) or np.any(lam <= 0.0):
        raise ValueError("wavelength_um must be finite and strictly positive.")
    temp = _positive_scalar("temp_k", temp_k)
    x = HC_EV_UM / (lam * K_B_EV_K * temp)
    out = np.zeros(lam.shape, dtype=np.float64)
    active = x < _X_MAX_EXP
    prefactor = 8.0 * np.pi * HC_EV_UM * _UM3_PER_CM3
    out[active] = prefactor / (lam[active] ** 5 * np.expm1(x[active]))
    return out


def greybody_u_lambda(
    wavelength_um: ArrayLike, temp_k: float, energy_density_ev_cm3: float
) -> FloatArray:
    """Diluted Planck spectrum carrying total energy density `energy_density_ev_cm3`.

    Returns `u_lambda` in `eV cm^-3 um^-1` with the spectral shape of a blackbody at
    `temp_k` rescaled by the dilution factor `energy_density_ev_cm3 / (a T^4)`.
    """
    u_total = float(energy_density_ev_cm3)
    if not np.isfinite(u_total) or u_total < 0.0:
        raise ValueError("energy_density_ev_cm3 must be finite and non-negative.")
    temp = _positive_scalar("temp_k", temp_k)
    return blackbody_u_lambda(wavelength_um, temp) * (u_total / (A_RAD_EV_CM3_K4 * temp**4))


def photon_number_density(
    wavelength_um: ArrayLike, u_lambda: ArrayLike, *, energy_unit: str = "erg"
) -> tuple[FloatArray, FloatArray]:
    """Convert `u_lambda` to a differential photon number density on an energy grid.

    Applies `n(eps) = u_lambda * lambda^3 / (h c)^2` and reverses the spectral axis so the
    returned photon energies are strictly increasing, ready for inverse-Compton kernels.

    Args:
        wavelength_um: Strictly increasing wavelengths in micrometres, shape `(N,)`.
        u_lambda: Spectral energy density in `eV cm^-3 um^-1`, shape `(..., N)`.
        energy_unit: `"erg"` (default; Gaussian cgs) or `"eV"`.

    Returns:
        Tuple `(photon_energy, density)`: energies of shape `(N,)` in the requested unit and
        `n(eps)` of shape `(..., N)` in `cm^-3 erg^-1` or `cm^-3 eV^-1`.
    """
    if energy_unit not in ("erg", "eV"):
        raise ValueError("energy_unit must be 'erg' or 'eV'.")
    lam = _wavelength_grid(wavelength_um)
    spec = _spectrum_on_grid(lam, u_lambda)
    eps_ev = (HC_EV_UM / lam)[::-1]
    n_ev = (spec * lam**3 / HC_EV_UM**2)[..., ::-1]
    if energy_unit == "eV":
        return eps_ev.copy(), n_ev.copy()
    return eps_ev * EV_TO_ERG, n_ev / EV_TO_ERG


def band_subgrid(
    wavelength_um: ArrayLike,
    u_lambda: ArrayLike,
    lam_lo_um: float | None = None,
    lam_hi_um: float | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Restrict a spectrum to the band `[lam_lo_um, lam_hi_um]`, adding exact edge nodes.

    Edge values are obtained by interpolating `lambda * u_lambda` linearly in `ln(lambda)`,
    the same interpolant used by `band_energy_density`.

    Returns:
        Tuple `(wavelength_sub_um, u_lambda_sub)` with shapes `(M,)` and `(..., M)`.
    """
    lam = _wavelength_grid(wavelength_um)
    spec = _spectrum_on_grid(lam, u_lambda)
    lo = float(lam[0]) if lam_lo_um is None else float(lam_lo_um)
    hi = float(lam[-1]) if lam_hi_um is None else float(lam_hi_um)
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        raise ValueError("Band limits must be finite with lam_hi_um > lam_lo_um.")
    if lo < lam[0] or hi > lam[-1]:
        raise ValueError("Band limits must lie inside the tabulated wavelength range.")
    interior = (lam > lo) & (lam < hi)
    lam_sub = np.concatenate([[lo], lam[interior], [hi]])
    ln_lam = np.log(lam)
    weighted = spec * lam
    edge_lo = np.asarray(_interp_last_axis(ln_lam, weighted, np.log(lo)) / lo)
    edge_hi = np.asarray(_interp_last_axis(ln_lam, weighted, np.log(hi)) / hi)
    u_sub = np.concatenate([edge_lo[..., None], spec[..., interior], edge_hi[..., None]], axis=-1)
    return lam_sub, u_sub


def band_energy_density(
    wavelength_um: ArrayLike,
    u_lambda: ArrayLike,
    lam_lo_um: float | None = None,
    lam_hi_um: float | None = None,
) -> FloatArray:
    """Energy density `integral u_lambda d(lambda)` over a wavelength band in `eV cm^-3`.

    Integrates `lambda * u_lambda` with the trapezoidal rule in `ln(lambda)`; omitted limits
    default to the ends of the tabulated grid. Returns an array of shape `u_lambda.shape[:-1]`.
    """
    lam_sub, u_sub = band_subgrid(wavelength_um, u_lambda, lam_lo_um, lam_hi_um)
    return np.asarray(trapezoid(u_sub * lam_sub, np.log(lam_sub), axis=-1), dtype=np.float64)


def band_mean_photon_energy(
    wavelength_um: ArrayLike,
    u_lambda: ArrayLike,
    lam_lo_um: float | None = None,
    lam_hi_um: float | None = None,
) -> FloatArray:
    """Energy-weighted mean photon energy of a band in eV.

    Evaluates `<eps> = integral eps u_lambda d(lambda) / integral u_lambda d(lambda)` with
    `eps = h c / lambda`. Returns NaN where the band holds no energy (the mean is undefined).
    """
    lam_sub, u_sub = band_subgrid(wavelength_um, u_lambda, lam_lo_um, lam_hi_um)
    ln_lam = np.log(lam_sub)
    energy = np.asarray(trapezoid(u_sub * lam_sub, ln_lam, axis=-1), dtype=np.float64)
    moment = np.asarray(trapezoid(u_sub * HC_EV_UM, ln_lam, axis=-1), dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(energy > 0.0, moment / energy, np.nan)


def power_law_tail(
    x: ArrayLike, y: ArrayLike, x_new: ArrayLike, *, n_fit: int = 3
) -> tuple[FloatArray, FloatArray]:
    """Extrapolate a spectrum with a power law fitted to its last `n_fit` points.

    Performs a least-squares fit of `ln y` against `ln x` over the last `n_fit` samples and
    evaluates the fitted law `y = C x^p` (not anchored to the final sample) at `x_new`.

    Args:
        x: Strictly increasing positive abscissae, shape `(N,)`.
        y: Strictly positive ordinates over the fitted points, shape `(..., N)`.
        x_new: Positive abscissae at which to evaluate the fitted law, shape `(M,)`.
        n_fit: Number of trailing points used in the fit (>= 2).

    Returns:
        Tuple `(y_new, slope)` with shapes `(..., M)` and `(...,)`.
    """
    xg = np.asarray(x, dtype=np.float64)
    yg = np.asarray(y, dtype=np.float64)
    xn = np.atleast_1d(np.asarray(x_new, dtype=np.float64))
    if n_fit < 2 or xg.ndim != 1 or xg.size < n_fit or yg.shape[-1] != xg.size:
        raise ValueError("Need n_fit >= 2 and matching x, y with at least n_fit points.")
    if not (np.all(np.isfinite(xg)) and np.all(np.isfinite(xn))):
        raise ValueError("x and x_new must be finite.")
    if np.any(xg <= 0.0) or np.any(np.diff(xg) <= 0.0) or np.any(xn <= 0.0):
        raise ValueError("x and x_new must be positive and x strictly increasing.")
    tail = yg[..., -n_fit:]
    if not np.all(np.isfinite(tail)) or np.any(tail <= 0.0):
        raise ValueError("The fitted points of y must be finite and strictly positive.")
    ln_x = np.log(xg[-n_fit:])
    ln_y = np.log(tail)
    dx = ln_x - ln_x.mean()
    slope = np.asarray((ln_y @ dx) / float(dx @ dx), dtype=np.float64)
    intercept = np.asarray(ln_y.mean(axis=-1) - slope * ln_x.mean(), dtype=np.float64)
    y_new = np.exp(intercept[..., None] + slope[..., None] * np.log(xn))
    return y_new, slope


def merge_starlight_and_dust(
    star_wavelength_um: ArrayLike,
    star_u_lambda: ArrayLike,
    dust_wavelength_um: ArrayLike,
    dust_u_lambda: ArrayLike,
    *,
    n_fit: int = 3,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Place tabulated starlight and dust spectra on one wavelength grid without a gap.

    The starlight table is interpolated log-log inside its range and continued beyond its
    longest wavelength with `power_law_tail` (a power law fitted to its last `n_fit`
    points); it is zero shortward of its first wavelength. The dust table is interpolated
    linearly in `ln(lambda)` and is zero outside its range.

    Args:
        star_wavelength_um: Starlight wavelengths, shape `(Ns,)` (strictly increasing).
        star_u_lambda: Strictly positive starlight `u_lambda`, shape `(..., Ns)`.
        dust_wavelength_um: Dust wavelengths, shape `(Nd,)` (strictly increasing).
        dust_u_lambda: Non-negative dust `u_lambda`, shape `(..., Nd)`.
        n_fit: Trailing starlight points used for the long-wavelength power law.

    Returns:
        Tuple `(wavelength_um, star_u_lambda, dust_u_lambda)` on the sorted union grid, with
        spectra in `eV cm^-3 um^-1`; their sum is the total starlight-plus-dust field.
    """
    lam_s = _wavelength_grid(star_wavelength_um)
    lam_d = _wavelength_grid(dust_wavelength_um)
    star = _spectrum_on_grid(lam_s, star_u_lambda)
    dust = _spectrum_on_grid(lam_d, dust_u_lambda)
    if np.any(star <= 0.0):
        raise ValueError("star_u_lambda must be strictly positive for log-log interpolation.")
    lam = np.union1d(lam_s, lam_d)

    star_out = np.zeros((*star.shape[:-1], lam.size), dtype=np.float64)
    inside = (lam >= lam_s[0]) & (lam <= lam_s[-1])
    star_out[..., inside] = np.exp(
        _interp_last_axis(np.log(lam_s), np.log(star), np.log(lam[inside]))
    )
    beyond = lam > lam_s[-1]
    if np.any(beyond):
        star_out[..., beyond], _ = power_law_tail(lam_s, star, lam[beyond], n_fit=n_fit)

    dust_out = np.zeros((*dust.shape[:-1], lam.size), dtype=np.float64)
    inside = (lam >= lam_d[0]) & (lam <= lam_d[-1])
    dust_out[..., inside] = _interp_last_axis(np.log(lam_d), dust, np.log(lam[inside]))
    return lam, star_out, dust_out


@dataclass(frozen=True)
class ISRFComponent:
    """One spectral component of a radiation field at a single position or sightline.

    Attributes:
        name: Component label.
        wavelength_um: Wavelength grid of this component [um], shape `(M,)`.
        u_lambda: Spectral energy density [`eV cm^-3 um^-1`], shape `(..., M)`.
        energy_density_ev_cm3: Integrated energy density [`eV cm^-3`], shape `(...,)`.
        mean_photon_energy_ev: Energy-weighted mean photon energy [eV], shape `(...,)`.
    """

    name: str
    wavelength_um: FloatArray
    u_lambda: FloatArray
    energy_density_ev_cm3: FloatArray
    mean_photon_energy_ev: FloatArray


def _component(name: str, lam: FloatArray, spec: FloatArray) -> ISRFComponent:
    return ISRFComponent(
        name=name,
        wavelength_um=lam,
        u_lambda=spec,
        energy_density_ev_cm3=band_energy_density(lam, spec),
        mean_photon_energy_ev=band_mean_photon_energy(lam, spec),
    )


def split_isrf_components(
    wavelength_um: ArrayLike,
    u_lambda: ArrayLike,
    *,
    star_max_um: float = 3.0,
    dust_max_um: float = 300.0,
    cmb_temperature_k: float | None = 2.73,
    n_cmb: int = 240,
) -> dict[str, ISRFComponent]:
    """Split a starlight-plus-dust field by wavelength and append a blackbody CMB.

    Components:
        * `"starlight"`: `lambda < star_max_um`.
        * `"dust"`: `star_max_um <= lambda <= dust_max_um`.
        * `"far_tail"`: `lambda > dust_max_um` (only if the grid extends beyond it), kept so
          that `starlight + dust + far_tail` closes exactly on the input field's energy.
        * `"cmb"`: undiluted blackbody at `cmb_temperature_k` on its own logarithmic grid
          spanning `h c / (lambda k_B T)` from 40 down to `1e-3` (omitted if `None`).

    Args:
        wavelength_um: Strictly increasing wavelengths [um] covering `star_max_um` and
            `dust_max_um`, shape `(N,)`.
        u_lambda: Starlight-plus-dust `u_lambda` (without CMB) [`eV cm^-3 um^-1`],
            shape `(..., N)`.
        star_max_um: Starlight/dust dividing wavelength [um].
        dust_max_um: Long-wavelength limit of the dust band [um].
        cmb_temperature_k: CMB temperature [K], or `None` to skip the CMB component.
        n_cmb: Number of logarithmic wavelength samples of the CMB component.

    Returns:
        Dictionary mapping component names to `ISRFComponent` records.
    """
    lam = _wavelength_grid(wavelength_um)
    spec = _spectrum_on_grid(lam, u_lambda)
    split = _positive_scalar("star_max_um", star_max_um)
    dust_max = _positive_scalar("dust_max_um", dust_max_um)
    if not lam[0] < split < dust_max <= lam[-1]:
        raise ValueError(
            "wavelength_um must cover star_max_um and dust_max_um with star_max_um < dust_max_um."
        )
    out = {
        "starlight": _component("starlight", *band_subgrid(lam, spec, None, split)),
        "dust": _component("dust", *band_subgrid(lam, spec, split, dust_max)),
    }
    if dust_max < lam[-1]:
        out["far_tail"] = _component("far_tail", *band_subgrid(lam, spec, dust_max, None))
    if cmb_temperature_k is not None:
        temp = _positive_scalar("cmb_temperature_k", cmb_temperature_k)
        if n_cmb < 16:
            raise ValueError("n_cmb must be >= 16.")
        lam_cmb = HC_EV_UM / (K_B_EV_K * temp * np.geomspace(40.0, 1.0e-3, n_cmb))
        out["cmb"] = _component("cmb", lam_cmb, blackbody_u_lambda(lam_cmb, temp))
    return out


@dataclass(frozen=True)
class SpatialISRFGrid:
    """Spectral energy density `u_lambda(r, z, lambda)` on a cylindrical grid.

    Inside the grid the field is bilinearly interpolated in `(r, |z|)`. Above the highest
    tabulated height `z_max` each radial column is continued as
    `u_lambda(r_i, z) = u_lambda(r_i, z_max) * (z / z_max)^p_i(lambda)` and then interpolated
    linearly in `r`, where

        * for `r_i < r_split_kpc`, `p_i(lambda)` is the least-squares log-log slope through
          the last `n_fit` height nodes (anchored at the last node, so the field stays
          continuous at `z_max`), and
        * for `r_i >= r_split_kpc`, or wherever the fitted nodes are not strictly positive,
          `p_i(lambda) = -1`.

    Attributes:
        r_kpc: Strictly increasing cylindrical radii [kpc], shape `(Nr,)`.
        z_kpc: Strictly increasing heights starting at `0` [kpc], shape `(Nz,)`.
        wavelength_um: Strictly increasing wavelengths [um], shape `(Nl,)`.
        u_lambda: Spectral energy density [`eV cm^-3 um^-1`], shape `(Nr, Nz, Nl)`.
        r_split_kpc: Radius separating fitted from fixed `z^-1` vertical extrapolation [kpc].
        n_fit: Number of top height nodes used for the power-law fit (>= 2).
        z_extrapolation_slope: Derived slopes `p_i(lambda)`, shape `(Nr, Nl)`.
    """

    r_kpc: FloatArray
    z_kpc: FloatArray
    wavelength_um: FloatArray
    u_lambda: FloatArray
    r_split_kpc: float = 4.0
    n_fit: int = 3
    z_extrapolation_slope: FloatArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        r = np.asarray(self.r_kpc, dtype=np.float64)
        z = np.asarray(self.z_kpc, dtype=np.float64)
        lam = _wavelength_grid(self.wavelength_um)
        spec = np.asarray(self.u_lambda, dtype=np.float64)
        for name, axis in (("r_kpc", r), ("z_kpc", z)):
            if axis.ndim != 1 or axis.size < 2 or not np.all(np.isfinite(axis)):
                raise ValueError(f"{name} must be a finite 1D array with at least 2 nodes.")
            if axis[0] < 0.0 or np.any(np.diff(axis) <= 0.0):
                raise ValueError(f"{name} must be non-negative and strictly increasing.")
        if z[0] != 0.0:
            raise ValueError("z_kpc must start at 0 (the field is symmetric about the plane).")
        if self.n_fit < 2 or z.size < self.n_fit + 1:
            raise ValueError("n_fit must be >= 2 and leave at least one node below the fit.")
        if spec.shape != (r.size, z.size, lam.size):
            raise ValueError("u_lambda must have shape (len(r_kpc), len(z_kpc), len(lambda)).")
        if not np.all(np.isfinite(spec)) or np.any(spec < 0.0):
            raise ValueError("u_lambda must be finite and non-negative.")
        _positive_scalar("r_split_kpc", self.r_split_kpc)

        tail = spec[:, -self.n_fit :, :]
        fit_ok = np.all(tail > 0.0, axis=1) & (r < self.r_split_kpc)[:, None]
        ln_z = np.log(z[-self.n_fit :])
        dz = ln_z - ln_z.mean()
        ln_u = np.log(np.where(tail > 0.0, tail, 1.0))
        fitted = np.tensordot(dz, ln_u, axes=([0], [1])) / float(dz @ dz)
        slope = np.where(fit_ok, fitted, -1.0)
        for name, value in (
            ("r_kpc", r),
            ("z_kpc", z),
            ("wavelength_um", lam),
            ("u_lambda", spec),
            ("z_extrapolation_slope", slope),
        ):
            object.__setattr__(self, name, value)

    def u_lambda_at(self, r_kpc: ArrayLike, z_kpc: ArrayLike) -> FloatArray:
        """Interpolate `u_lambda` [`eV cm^-3 um^-1`] at positions `(r, z)` [kpc].

        `r_kpc` and `z_kpc` broadcast; heights enter as `|z|`. Returns an array of shape
        `broadcast(r, z).shape + (Nl,)`. Raises `ValueError` outside the tabulated radii.
        """
        r_b, z_b = np.broadcast_arrays(
            np.asarray(r_kpc, dtype=np.float64), np.asarray(z_kpc, dtype=np.float64)
        )
        shape = r_b.shape
        r = r_b.ravel()
        z = np.abs(z_b.ravel())
        if not (np.all(np.isfinite(r)) and np.all(np.isfinite(z))):
            raise ValueError("r_kpc and z_kpc must be finite.")
        r_grid, z_grid, spec = self.r_kpc, self.z_kpc, self.u_lambda
        if np.any(r < r_grid[0]) or np.any(r > r_grid[-1]):
            raise ValueError("r_kpc lies outside the tabulated radial range of the grid.")

        ir = np.clip(np.searchsorted(r_grid, r, side="right") - 1, 0, r_grid.size - 2)
        tr = ((r - r_grid[ir]) / (r_grid[ir + 1] - r_grid[ir]))[:, None]
        z_top = z_grid[-1]
        z_in = np.minimum(z, z_top)
        iz = np.clip(np.searchsorted(z_grid, z_in, side="right") - 1, 0, z_grid.size - 2)
        tz = ((z_in - z_grid[iz]) / (z_grid[iz + 1] - z_grid[iz]))[:, None]

        inner = (1.0 - tz) * spec[ir, iz] + tz * spec[ir, iz + 1]
        outer = (1.0 - tz) * spec[ir + 1, iz] + tz * spec[ir + 1, iz + 1]
        above = z > z_top
        if np.any(above):
            ln_ratio = np.log(z[above] / z_top)[:, None]
            inner[above] *= np.exp(self.z_extrapolation_slope[ir[above]] * ln_ratio)
            outer[above] *= np.exp(self.z_extrapolation_slope[ir[above] + 1] * ln_ratio)
        out = (1.0 - tr) * inner + tr * outer
        return out.reshape(*shape, spec.shape[-1])

    def energy_density_at(
        self,
        r_kpc: ArrayLike,
        z_kpc: ArrayLike,
        lam_lo_um: float | None = None,
        lam_hi_um: float | None = None,
    ) -> FloatArray:
        """Band-integrated energy density [`eV cm^-3`] at positions `(r, z)` [kpc]."""
        return band_energy_density(
            self.wavelength_um, self.u_lambda_at(r_kpc, z_kpc), lam_lo_um, lam_hi_um
        )


@dataclass(frozen=True)
class GreybodyComponent:
    """Diluted-blackbody radiation component with a spatially varying energy density.

    Attributes:
        name: Component label (e.g. `"starlight"`, `"cold dust"`).
        temperature_k: Colour temperature of the Planck spectral shape [K].
        energy_density_fn: Vectorized callable `(r_kpc, z_kpc) -> u` returning the
            component's total energy density [`eV cm^-3`] at each position (`z >= 0`).
    """

    name: str
    temperature_k: float
    energy_density_fn: Callable[[FloatArray, FloatArray], FloatArray]


def composite_isrf_grid(
    r_kpc: ArrayLike,
    z_kpc: ArrayLike,
    wavelength_um: ArrayLike,
    components: Sequence[GreybodyComponent],
    *,
    r_split_kpc: float = 4.0,
    n_fit: int = 3,
) -> SpatialISRFGrid:
    """Tabulate a sum of greybody components on a cylindrical `(r, z, lambda)` grid.

    Builds `u_lambda(r, z, lambda) = sum_c U_c(r, z) * B_lambda(T_c) / (a T_c^4)`, where
    `B_lambda` is the Planck spectral energy density and `U_c(r, z)` the component energy
    density. A spatially uniform blackbody such as the CMB is deliberately not part of the
    grid (it must not be extrapolated in height); add it with `blackbody_u_lambda`.

    Args:
        r_kpc: Strictly increasing radii [kpc], shape `(Nr,)`.
        z_kpc: Strictly increasing heights starting at `0` [kpc], shape `(Nz,)`.
        wavelength_um: Strictly increasing wavelengths [um], shape `(Nl,)`.
        components: Greybody components to sum (at least one).
        r_split_kpc: Passed to `SpatialISRFGrid`.
        n_fit: Passed to `SpatialISRFGrid`.

    Returns:
        `SpatialISRFGrid` holding the summed field in `eV cm^-3 um^-1`.
    """
    if len(components) == 0:
        raise ValueError("components must contain at least one greybody component.")
    r = np.asarray(r_kpc, dtype=np.float64)
    z = np.asarray(z_kpc, dtype=np.float64)
    lam = _wavelength_grid(wavelength_um)
    if r.ndim != 1 or z.ndim != 1:
        raise ValueError("r_kpc and z_kpc must be 1D arrays.")
    rr, zz = np.meshgrid(r, z, indexing="ij")
    total = np.zeros((r.size, z.size, lam.size), dtype=np.float64)
    for comp in components:
        temp = _positive_scalar(f"temperature_k of '{comp.name}'", comp.temperature_k)
        energy = np.asarray(comp.energy_density_fn(rr, zz), dtype=np.float64)
        if energy.shape != rr.shape or not np.all(np.isfinite(energy)) or np.any(energy < 0.0):
            raise ValueError(
                f"energy_density_fn of '{comp.name}' must return finite non-negative values "
                "with the shape of its inputs."
            )
        shape_lam = blackbody_u_lambda(lam, temp) / (A_RAD_EV_CM3_K4 * temp**4)
        total += energy[:, :, None] * shape_lam[None, None, :]
    return SpatialISRFGrid(
        r_kpc=r, z_kpc=z, wavelength_um=lam, u_lambda=total, r_split_kpc=r_split_kpc, n_fit=n_fit
    )
