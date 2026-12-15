"""Censored rank correlation, asymmetric-error propagation, and permutation significance.

General-purpose small-sample statistics for astronomical data sets that mix detections
with upper and lower limits (left- and right-censored values) on either axis:

- Generalized Kendall rank correlation for doubly censored data supporting both:
  * ``normalization="comparable"`` (default): divides by informative (mutually
    comparable, untied) pairs ``n_concordant + n_discordant`` (used by Olivera-Nieto
    et al. 2026).
  * ``normalization="all_pairs"``: divides by all ``n (n - 1) / 2`` pairs, matching
    the original Akritas & Siebert (1996, §2.2) estimator.
- Equal-mass two-piece Gaussian Monte-Carlo sampling of asymmetric 1-sigma uncertainties.
- Conditional permutation p-values (excluding undefined zero-informative-pair
  permutations from the denominator) and exact Gaussian equivalent significances.
- Illustrative small-sample significance-vs-N curves for idealized linear relations.

Conventions
-----------
Censoring flags are integers per value: ``0`` = detection, ``-1`` = upper limit (the
true value is at or below the quoted number), ``+1`` = lower limit (the true value is at
or above the quoted number). A pair ``(i, j)`` is ordered on one axis only when the
feasible intervals of the two true values do not overlap and do not touch
(``lower_i > upper_j`` or ``upper_i < lower_j``).

For uncensored data without ties both normalizations reduce to classic Kendall tau-a = tau-b.
Rank statistics are invariant under strictly increasing transforms, so values may be
passed in linear or logarithmic units interchangeably (limits must be transformed
consistently).

Failure boundaries
------------------
Under ``normalization="comparable"``, ``tau`` is ``NaN`` when no informative pair exists.
Permutations with zero informative pairs are counted in ``n_perm_undefined`` and excluded
from the conditional permutation denominator ``n_perm_valid`` (never silently treated as
non-exceedances). A permutation p-value resolved with ``n_perm_valid`` defined
permutations cannot be smaller than ``1 / n_perm_valid``; ``(count + 1) / (n_perm_valid + 1)``
is always finite and conservative. The asymptotic Kendall null variance used by
``kendall_null_std`` assumes uncensored data without ties.

References
----------
- Kendall (1938), Biometrika 30, 81
- Isobe, Feigelson & Nelson (1986), ApJ 306, 490
- Akritas & Siebert (1996), MNRAS 278, 919
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtri

NormalizationMode = Literal["comparable", "all_pairs"]

__all__ = [
    "CensoredKendallResult",
    "akritas_siebert_tau",
    "sample_asymmetric_errors",
    "normal_sigma_from_p",
    "kendall_null_std",
    "censored_kendall_permutation",
    "sample_size_significance_curve",
]

_MAX_BATCH_ELEMENTS = 8_000_000  # int8 elements per permutation batch (memory bound)


@dataclass(frozen=True)
class CensoredKendallResult:
    """Outcome of ``censored_kendall_permutation``.

    Attributes:
        n: Number of paired values.
        tau_point: Estimator on the quoted central values (no error sampling).
        n_conc: Concordant pairs for ``tau_point``.
        n_disc: Discordant pairs for ``tau_point``.
        n_inf: Informative (ordered on both axes) pairs for ``tau_point``.
        tau_mean: Mean of the estimator over the Monte-Carlo realizations; this is the
            statistic used by the permutation test.
        tau_std: Standard deviation of the estimator over the realizations.
        p_value: Two-sided permutation p-value ``count / n_perm`` where ``count`` is the
            number of permutations with ``|tau_perm| >= |tau_mean|``. May be exactly 0.
        p_value_plus1: Conservative finite variant ``(count + 1) / (n_perm + 1)``.
        n_exceed: The permutation exceedance ``count``.
        sigma: Two-sided Gaussian-equivalent significance of ``p_value`` (``inf`` if 0).
        sigma_plus1: Two-sided Gaussian-equivalent significance of ``p_value_plus1``.
        n_mc: Number of Monte-Carlo realizations.
        n_perm: Number of permutations.
        tau_mc: Estimator for each realization, shape ``(n_mc,)``.
        tau_perm: Permuted statistic for each permutation, shape ``(n_perm,)``.
    """

    n: int
    tau_point: float
    n_conc: int
    n_disc: int
    n_inf: int
    tau_mean: float
    tau_std: float
    p_value: float
    p_value_plus1: float
    n_exceed: int
    n_perm_valid: int
    n_perm_undefined: int
    normalization: str
    sigma: float
    sigma_plus1: float
    n_mc: int
    n_perm: int
    tau_mc: np.ndarray
    tau_perm: np.ndarray


def _values_and_flags(
    values: ArrayLike, cens: ArrayLike | None, name: str
) -> tuple[np.ndarray, np.ndarray]:
    """Validate a 1D finite value array and its censoring flags."""
    v = np.asarray(values, dtype=float)
    if v.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.all(np.isfinite(v)):
        raise ValueError(f"{name} must be finite (drop missing values before calling)")
    if cens is None:
        c = np.zeros(v.shape, dtype=np.int8)
    else:
        c = np.asarray(cens)
        if c.shape != v.shape:
            raise ValueError(f"{name} censoring flags must match the shape of {name}")
        if not np.all(np.isin(c, (-1, 0, 1))):
            raise ValueError(f"{name} censoring flags must be -1, 0 or +1")
        c = c.astype(np.int8)
    return v, c


def _bounds(values: np.ndarray, cens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Feasible interval [lower, upper] of each true value (broadcasts over leading axes)."""
    lower = np.where(cens == -1, -np.inf, values)
    upper = np.where(cens == 1, np.inf, values)
    return lower, upper


def _order_signs(lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Pairwise definite-order matrix ``s[..., i, j]`` in {-1, 0, +1} as int8."""
    greater = lower[..., :, None] > upper[..., None, :]
    smaller = upper[..., :, None] < lower[..., None, :]
    return greater.astype(np.int8) - smaller.astype(np.int8)


def akritas_siebert_tau(
    x: ArrayLike,
    y: ArrayLike,
    x_cens: ArrayLike | None = None,
    y_cens: ArrayLike | None = None,
    *,
    normalization: NormalizationMode = "comparable",
) -> tuple[float, int, int, int]:
    """Generalized Kendall rank correlation for doubly censored data.

    Each pair ``i < j`` is scored concordant (+1) when both axes order it the same way,
    discordant (-1) when they order it oppositely, and 0 when either axis cannot order
    it (tie or overlapping censored intervals).

    Args:
        x: Values on the first axis, shape ``(n,)``, any monotone unit.
        y: Values on the second axis, shape ``(n,)``.
        x_cens: Censoring flags for ``x`` (``0`` detection, ``-1`` upper limit,
            ``+1`` lower limit); ``None`` means all detections.
        y_cens: Censoring flags for ``y``.
        normalization: ``"comparable"`` (default) divides by ``n_conc + n_disc``
            (incomparable pairs excluded, matching Olivera-Nieto et al. 2026);
            ``"all_pairs"`` divides by ``n (n - 1) / 2`` (Akritas & Siebert 1996 §2.2).

    Returns:
        ``(tau, n_conc, n_disc, n_inf)`` with ``n_inf = n_conc + n_disc``. Under
        ``"comparable"``, ``tau`` is ``NaN`` when ``n_inf == 0``; under ``"all_pairs"``,
        ``tau`` is ``0.0`` when ``n_inf == 0`` and ``n >= 2``.

    Raises:
        ValueError: On shape mismatch, non-finite values, invalid flags, or unknown
            normalization mode.
    """
    if normalization not in ("comparable", "all_pairs"):
        raise ValueError("normalization must be 'comparable' or 'all_pairs'")
    xv, xc = _values_and_flags(x, x_cens, "x")
    yv, yc = _values_and_flags(y, y_cens, "y")
    if xv.shape != yv.shape:
        raise ValueError("x and y must have the same length")
    sx = _order_signs(*_bounds(xv, xc))
    sy = _order_signs(*_bounds(yv, yc))
    iu = np.triu_indices(xv.size, k=1)
    prod = sx[iu].astype(np.int64) * sy[iu]
    n_conc = int(np.count_nonzero(prod > 0))
    n_disc = int(np.count_nonzero(prod < 0))
    n_inf = n_conc + n_disc
    if normalization == "all_pairs":
        n_total = xv.size * (xv.size - 1) // 2
        tau = (n_conc - n_disc) / n_total if n_total else float("nan")
    else:
        tau = (n_conc - n_disc) / n_inf if n_inf else float("nan")
    return float(tau), n_conc, n_disc, n_inf


def sample_asymmetric_errors(
    val: ArrayLike,
    err_neg: ArrayLike,
    err_pos: ArrayLike,
    n_draws: int,
    rng: np.random.Generator,
    *,
    positive: bool = False,
) -> np.ndarray:
    """Draw Monte-Carlo realizations of values with asymmetric 1-sigma uncertainties.

    Uses the equal-mass two-piece Gaussian: a standard normal deviate ``z`` is scaled by
    ``err_pos`` when ``z >= 0`` and by ``err_neg`` otherwise. The quoted value is then
    the median and ``val - err_neg`` / ``val + err_pos`` are the 15.87 / 84.13
    percentiles, i.e. the usual reading of an asymmetric 1-sigma interval. Entries with
    zero errors on both sides are returned exactly.

    Args:
        val: Central values, shape ``(n,)``.
        err_neg: Non-negative lower 1-sigma errors, broadcastable to ``val``.
        err_pos: Non-negative upper 1-sigma errors, broadcastable to ``val``.
        n_draws: Number of realizations.
        rng: NumPy random generator.
        positive: If ``True``, draws ``<= 0`` are redrawn (rejection sampling), i.e. the
            two-piece Gaussian is truncated to ``(0, inf)``. This is an explicit
            physical prior for strictly positive quantities (fluxes, luminosities);
            it raises the mean of entries whose lower tail reaches zero and is never
            applied silently.

    Returns:
        Array of shape ``(n_draws, n)``.

    Raises:
        ValueError: On negative or non-finite errors, non-positive central values with
            ``positive=True``, or failure of the rejection loop.
    """
    v = np.atleast_1d(np.asarray(val, dtype=float))
    lo = np.broadcast_to(np.asarray(err_neg, dtype=float), v.shape)
    hi = np.broadcast_to(np.asarray(err_pos, dtype=float), v.shape)
    if not (np.all(np.isfinite(v)) and np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError("values and errors must be finite")
    if np.any(lo < 0.0) or np.any(hi < 0.0):
        raise ValueError("errors must be non-negative")
    if positive and np.any(v <= 0.0):
        raise ValueError("positive=True requires strictly positive central values")

    z = rng.standard_normal((int(n_draws), v.size))
    out = v + z * np.where(z >= 0.0, hi, lo)
    if positive:
        for _ in range(1000):
            bad_r, bad_c = np.nonzero(out <= 0.0)
            if bad_r.size == 0:
                break
            z = rng.standard_normal(bad_r.size)
            out[bad_r, bad_c] = v[bad_c] + z * np.where(z >= 0.0, hi[bad_c], lo[bad_c])
        else:
            raise ValueError("rejection sampling for positive values did not converge")
    return out


def normal_sigma_from_p(p: float | ArrayLike, *, two_sided: bool = True) -> float | np.ndarray:
    """Gaussian-equivalent significance of a p-value.

    ``sigma = Phi^-1(1 - p / 2)`` (two-sided) or ``Phi^-1(1 - p)`` (one-sided), evaluated
    as ``-ndtri(p / 2)`` / ``-ndtri(p)`` for accuracy at small ``p``. ``p = 0`` (e.g. no
    permutation exceeded the observed statistic) maps to ``inf``; quote the
    ``(count + 1) / (n_perm + 1)`` bound instead when a finite value is needed.

    Args:
        p: p-value(s) in ``[0, 1]``.
        two_sided: Two-sided (default) or one-sided conversion.

    Returns:
        Significance in units of the standard normal deviation (float for scalar input).

    Raises:
        ValueError: If any ``p`` lies outside ``[0, 1]`` or is not finite.
    """
    pa = np.asarray(p, dtype=float)
    if not np.all(np.isfinite(pa)) or np.any(pa < 0.0) or np.any(pa > 1.0):
        raise ValueError("p must lie in [0, 1]")
    q = 0.5 * pa if two_sided else pa
    with np.errstate(divide="ignore"):
        sig = np.where(q > 0.0, -ndtri(np.where(q > 0.0, q, 0.5)), np.inf) + 0.0
    return float(sig) if sig.ndim == 0 else sig


def kendall_null_std(n: int | ArrayLike) -> float | np.ndarray:
    """Asymptotic null standard deviation of Kendall tau for ``n`` untied, uncensored pairs.

    ``sqrt(2 (2n + 5) / (9 n (n - 1)))`` (Kendall 1938); ``tau / kendall_null_std(n)``
    is the large-sample normal z-score.
    """
    na = np.asarray(n, dtype=float)
    if np.any(na < 2):
        raise ValueError("n must be at least 2")
    out = np.sqrt(2.0 * (2.0 * na + 5.0) / (9.0 * na * (na - 1.0)))
    return float(out) if out.ndim == 0 else out


def _mc_realizations(
    values: np.ndarray,
    cens: np.ndarray,
    err: tuple[ArrayLike, ArrayLike] | None,
    n_mc: int,
    rng: np.random.Generator,
    positive: bool,
) -> np.ndarray:
    """Monte-Carlo realizations with censored limits held fixed at their quoted values."""
    if err is None:
        return np.broadcast_to(values, (n_mc, values.size))
    e_neg = np.broadcast_to(np.asarray(err[0], dtype=float), values.shape)
    e_pos = np.broadcast_to(np.asarray(err[1], dtype=float), values.shape)
    detected = cens == 0
    return sample_asymmetric_errors(
        values,
        np.where(detected, e_neg, 0.0),
        np.where(detected, e_pos, 0.0),
        n_mc,
        rng,
        positive=positive,
    )


def censored_kendall_permutation(
    x: ArrayLike,
    y: ArrayLike,
    *,
    x_cens: ArrayLike | None = None,
    y_cens: ArrayLike | None = None,
    x_err: tuple[ArrayLike, ArrayLike] | None = None,
    y_err: tuple[ArrayLike, ArrayLike] | None = None,
    n_mc: int = 500,
    n_perm: int = 4000,
    seed: int = 0,
    positive: bool = False,
    normalization: NormalizationMode = "comparable",
) -> CensoredKendallResult:
    """Monte-Carlo-averaged censored Kendall tau with a conditional permutation test.

    Steps:

    1. Draw ``n_mc`` realizations of ``x`` and ``y`` from their asymmetric errors
       (``sample_asymmetric_errors``); censored limits are held fixed.
    2. The test statistic is the mean of ``akritas_siebert_tau`` over realizations with
       defined values.
    3. The null distribution permutes the pairing of ``(y, y_cens)`` relative to
       ``(x, x_cens)``; permutations yielding zero informative pairs across all
       realizations are recorded in ``n_perm_undefined`` and excluded from the
       conditional permutation denominator ``n_perm_valid``.

    Args:
        x: Values on the first axis, shape ``(n,)``.
        y: Values on the second axis, shape ``(n,)``.
        x_cens: Censoring flags for ``x`` (see module docstring).
        y_cens: Censoring flags for ``y``.
        x_err: ``(err_neg, err_pos)`` 1-sigma errors on ``x`` or ``None``.
        y_err: ``(err_neg, err_pos)`` 1-sigma errors on ``y`` or ``None``.
        n_mc: Number of Monte-Carlo realizations (``>= 1``).
        n_perm: Number of permutations (``>= 1``).
        seed: Seed for ``numpy.random.default_rng``.
        positive: Truncate error draws to strictly positive values (see
            ``sample_asymmetric_errors``).
        normalization: ``"comparable"`` (default) or ``"all_pairs"`` (Akritas & Siebert
            1996 §2.2).

    Returns:
        ``CensoredKendallResult`` with point estimate, Monte-Carlo mean/std, raw and
        ``+1``-regularized two-sided conditional permutation p-values, and significances.
    """
    if normalization not in ("comparable", "all_pairs"):
        raise ValueError("normalization must be 'comparable' or 'all_pairs'")
    xv, xc = _values_and_flags(x, x_cens, "x")
    yv, yc = _values_and_flags(y, y_cens, "y")
    n = xv.size
    if yv.size != n or n < 2:
        raise ValueError("x and y must have the same length >= 2")
    if n_mc < 1 or n_perm < 1:
        raise ValueError("n_mc and n_perm must be positive")
    tau_point, n_conc, n_disc, n_inf = akritas_siebert_tau(
        xv, yv, xc, yc, normalization=normalization
    )

    rng = np.random.default_rng(seed)
    x_mc = _mc_realizations(xv, xc, x_err, n_mc, rng, positive)
    y_mc = _mc_realizations(yv, yc, y_err, n_mc, rng, positive)
    iu, ju = np.triu_indices(n, k=1)
    n_total_pairs = iu.size
    sx = _order_signs(*_bounds(x_mc, xc))[:, iu, ju]  # (n_mc, n_pairs)
    sy_flat = _order_signs(*_bounds(y_mc, yc)).reshape(n_mc, n * n)

    def statistic(perms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-realization tau (n_mc, B) and its realization mean (B,) for B permutations."""
        idx = perms[:, iu] * n + perms[:, ju]  # (B, n_pairs)
        prod = sx[:, None, :] * sy_flat[:, idx]  # (n_mc, B, n_pairs) int8
        num = prod.sum(axis=-1, dtype=np.int64)
        if normalization == "all_pairs":
            tau = num / float(n_total_pairs)
            return tau, tau.mean(axis=0)
        den = np.abs(prod).sum(axis=-1, dtype=np.int64)
        tau = np.where(den > 0, num / np.maximum(den, 1), np.nan)
        n_ok = np.count_nonzero(den > 0, axis=0)
        total = np.where(den > 0, tau, 0.0).sum(axis=0)
        return tau, np.where(n_ok > 0, total / np.maximum(n_ok, 1), np.nan)

    tau_mc, tau_obs = statistic(np.arange(n)[None, :])
    tau_mc = tau_mc[:, 0]
    tau_obs = float(tau_obs[0])
    if not np.isfinite(tau_obs):
        raise ValueError("no informative pair in any realization; tau is undefined")

    perms = np.argsort(rng.random((n_perm, n)), axis=1)
    batch = max(1, _MAX_BATCH_ELEMENTS // (n_mc * iu.size))
    tau_perm = np.concatenate([statistic(perms[k : k + batch])[1] for k in range(0, n_perm, batch)])
    valid_mask = np.isfinite(tau_perm)
    n_perm_valid = int(np.count_nonzero(valid_mask))
    n_perm_undefined = int(n_perm - n_perm_valid)
    if n_perm_valid == 0:
        raise ValueError("no permutation produced an informative pair")
    count = int(np.count_nonzero(np.abs(tau_perm[valid_mask]) >= abs(tau_obs) - 1e-12))
    p_raw = count / n_perm_valid
    p_plus1 = (count + 1) / (n_perm_valid + 1)
    return CensoredKendallResult(
        n=n,
        tau_point=tau_point,
        n_conc=n_conc,
        n_disc=n_disc,
        n_inf=n_inf,
        tau_mean=tau_obs,
        tau_std=float(np.nanstd(tau_mc)),
        p_value=p_raw,
        p_value_plus1=p_plus1,
        n_exceed=count,
        n_perm_valid=n_perm_valid,
        n_perm_undefined=n_perm_undefined,
        normalization=normalization,
        sigma=float(normal_sigma_from_p(p_raw)),
        sigma_plus1=float(normal_sigma_from_p(p_plus1)),
        n_mc=int(n_mc),
        n_perm=int(n_perm),
        tau_mc=tau_mc,
        tau_perm=tau_perm,
    )


def sample_size_significance_curve(
    n_values: ArrayLike,
    *,
    rel_err: float = 0.10,
    n_mc: int = 200,
    n_perm: int = 4000,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Illustrative significance versus sample size for an idealized linear relation.

    Note: this evaluates the single-dataset significance of ``x = y = 1, ..., N`` with
    fractional 1-sigma error ``rel_err`` (reproducing the illustrative detectability check
    in Olivera-Nieto et al. 2026 §6), rather than a Monte-Carlo detection-rate power
    curve across noisy alternative draws. Three significances are returned explicitly:
    asymptotic normal z-score ``tau_mean / kendall_null_std(N)``, finite-permutation
    ``+1`` significance (capped by ``n_perm``), and the exact untied permutation ceiling
    ``2 / N!``.

    Args:
        n_values: Sample sizes (integers ``>= 3``).
        rel_err: Fractional 1-sigma error applied to every value.
        n_mc: Monte-Carlo realizations per sample size.
        n_perm: Permutations per sample size.
        seed: Base seed; sample size ``N`` uses ``seed + N``.

    Returns:
        Dict of arrays keyed ``n``, ``tau_mean``, ``tau_std``, ``p_value``,
        ``p_value_plus1``, ``sigma_perm``, ``sigma_perm_plus1``, ``sigma_normal``,
        ``exact_min_p`` (``2 / N!``, the smallest two-sided p attainable by an exact
        permutation test) and ``sigma_exact_floor`` (its significance).
    """
    ns = np.asarray(n_values, dtype=int)
    if np.any(ns < 3):
        raise ValueError("sample sizes must be >= 3")
    keys = ("tau_mean", "tau_std", "p_value", "p_value_plus1", "sigma_perm", "sigma_perm_plus1")
    out: dict[str, list[float]] = {k: [] for k in keys}
    for n in ns:
        vals = np.arange(1.0, n + 1.0)
        err = rel_err * vals
        res = censored_kendall_permutation(
            vals,
            vals,
            x_err=(err, err),
            y_err=(err, err),
            n_mc=n_mc,
            n_perm=n_perm,
            seed=seed + int(n),
            positive=True,
        )
        out["tau_mean"].append(res.tau_mean)
        out["tau_std"].append(res.tau_std)
        out["p_value"].append(res.p_value)
        out["p_value_plus1"].append(res.p_value_plus1)
        out["sigma_perm"].append(res.sigma)
        out["sigma_perm_plus1"].append(res.sigma_plus1)
    result = {k: np.asarray(v, dtype=float) for k, v in out.items()}
    result["n"] = ns
    result["sigma_normal"] = result["tau_mean"] / kendall_null_std(ns)
    log_fact = np.array([np.sum(np.log(np.arange(1.0, n + 1.0))) for n in ns])
    result["exact_min_p"] = np.minimum(1.0, 2.0 * np.exp(-log_fact))
    result["sigma_exact_floor"] = np.asarray(normal_sigma_from_p(result["exact_min_p"]))
    return result
