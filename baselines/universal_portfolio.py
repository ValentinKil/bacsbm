from collections.abc import Iterator
from typing import Literal, Optional

import numpy as np
import scipy.special as sc

from csbm.utils import get_running_intersection, maybe_tqdm

# Exact universal portfolio behind precise_co96


def _validate_common(
    x: np.ndarray,
    k: int,
    prior_a: float,
    prior_b: float,
    c_trunc: Optional[float],
) -> tuple[np.ndarray, float, float, float]:
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("x must be a one-dimensional array.")
    if x.size == 0:
        raise ValueError("x must contain at least one observation.")
    if not np.all(np.isfinite(x)):
        raise ValueError("x must contain only finite values.")
    if np.any((x < 0.0) | (x > 1.0)):
        raise ValueError("x must contain only values in [0, 1].")

    if k is not None:
        if not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer.")
        k = int(k)

    prior_a = float(prior_a)
    prior_b = float(prior_b)
    if not np.isfinite(prior_a) or not np.isfinite(prior_b):
        raise ValueError("prior_a and prior_b must be finite.")
    if prior_a <= 0.0 or prior_b <= 0.0:
        raise ValueError("prior_a and prior_b must be strictly positive.")

    if c_trunc is None:
        c = 1.0
    else:
        c = float(c_trunc)
        if not np.isfinite(c) or not (0.0 < c <= 1.0):
            raise ValueError("c_trunc must satisfy 0 < c_trunc <= 1.")

    return x, prior_a, prior_b, c


def cs_universal_portfolio(
    x: np.ndarray,  # [n]
    *,
    alpha: float = 0.1,
    grid_size: int = 1000,
    running_intersection: bool = True,
    k: Optional[int] = None,
    prior_a: float = 0.5,
    prior_b: float = 0.5,
    c_trunc: Optional[float] = None,
    inversion: Literal["grid", "interval"] = "grid",
    root_tol: float = 1e-10,
    verbose: bool = False,
) -> np.ndarray:
    x, prior_a, prior_b, c = _validate_common(x, k, prior_a, prior_b, c_trunc)
    alpha = float(alpha)
    if not np.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError("alpha must satisfy 0 < alpha < 1.")
    if not isinstance(grid_size, int) or grid_size < 2:
        raise ValueError("grid_size must be an integer at least 2.")
    grid_size = int(grid_size)
    if inversion not in ("grid", "interval"):
        raise ValueError("inversion must be either 'grid' or 'interval'.")
    root_tol = float(root_tol)
    if not np.isfinite(root_tol) or not (0.0 < root_tol < 1.0):
        raise ValueError("root_tol must be finite and satisfy 0 < root_tol < 1.")

    if inversion == "interval":
        if c != 1.0:
            raise ValueError("interval inversion requires c_trunc=1.")
        if k is not None:
            raise ValueError("k is only supported for grid inversion.")
        return _cs_universal_portfolio_interval(
            x,
            alpha=alpha,
            running_intersection=running_intersection,
            prior_a=prior_a,
            prior_b=prior_b,
            root_tol=root_tol,
        )

    n = len(x)

    step = 1 / grid_size
    m_grid = np.linspace(step, 1 - step, grid_size - 1)  # so that step is 1 / grid_size

    log_eprocess = stable_universal_cumulative_log_wealth(
        x,
        m_grid,
        k,
        prior_a=prior_a,
        prior_b=prior_b,
        c_trunc=c,
        verbose=verbose,
    )
    if not np.all(np.isfinite(log_eprocess)):
        raise ValueError(
            "universal portfolio construction produced non-finite log wealth."
        )
    in_region = log_eprocess <= -np.log(alpha)  # [n, grid_size - 1]

    cs = np.tile(np.array([1.0, 0.0]), (n, 1))  # [n, 2]
    for j in range(n):
        cs_ = m_grid[in_region[j]]
        if cs_.size > 0:
            cs[j, 0] = np.maximum(0.0, cs_[0] - step)  # lower bound
            cs[j, 1] = np.minimum(1.0, cs_[-1] + step)  # upper bound

    if not np.all(np.isfinite(cs)):
        raise ValueError("confidence sequence construction produced invalid bounds.")

    if running_intersection:
        return get_running_intersection(cs)

    return cs  # [n, 2]


def _log_beta_mixture_terms(
    x: np.ndarray,
    prior_a: float,
    prior_b: float,
) -> Iterator[np.ndarray]:
    """Yield exact log coefficients of the beta-mixture wealth at each time."""
    log_coeff = np.array([0.0])
    log_beta_0 = sc.betaln(prior_a, prior_b)

    for t, x_t in enumerate(x, start=1):
        log_x = -np.inf if x_t == 0.0 else np.log(x_t)
        log_one_minus_x = -np.inf if x_t == 1.0 else np.log1p(-x_t)

        next_log_coeff = np.full(t + 1, -np.inf)
        next_log_coeff[:-1] = log_coeff + log_one_minus_x
        next_log_coeff[1:] = np.logaddexp(next_log_coeff[1:], log_coeff + log_x)
        log_coeff = next_log_coeff

        successes = np.arange(t + 1, dtype=float)
        log_prior_moment = (
            sc.betaln(prior_a + successes, prior_b + t - successes) - log_beta_0
        )
        yield log_coeff + log_prior_moment


def exact_universal_cumulative_log_wealth(
    x: np.ndarray,
    m: np.ndarray,
    *,
    prior_a: float = 0.5,
    prior_b: float = 0.5,
) -> np.ndarray:
    """Compute the exact c=1 beta-mixture log wealth by dynamic recurrence."""
    x, prior_a, prior_b, _ = _validate_common(x, None, prior_a, prior_b, c_trunc=1.0)
    m = np.asarray(m, dtype=float)
    if m.ndim != 1:
        raise ValueError("m must be a one-dimensional array.")
    if m.size == 0:
        raise ValueError("m must contain at least one candidate mean.")
    if not np.all(np.isfinite(m)):
        raise ValueError("m must contain only finite values.")
    if np.any((m <= 0.0) | (m >= 1.0)):
        raise ValueError("m values must be strictly between 0 and 1.")

    log_m = np.log(m)
    log_one_minus_m = np.log1p(-m)
    out = np.empty((len(x), len(m)))
    for t, log_terms in enumerate(
        _log_beta_mixture_terms(x, prior_a, prior_b), start=1
    ):
        successes = np.arange(t + 1, dtype=float)
        out[t - 1] = sc.logsumexp(
            log_terms[:, None]
            - successes[:, None] * log_m[None, :]
            - (t - successes)[:, None] * log_one_minus_m[None, :],
            axis=0,
        )
    return out


def _log_wealth_at_mean(log_terms: np.ndarray, mean: float) -> float:
    t = len(log_terms) - 1
    successes = np.arange(t + 1, dtype=float)
    return float(
        sc.logsumexp(
            log_terms - successes * np.log(mean) - (t - successes) * np.log1p(-mean)
        )
    )


def _conservative_interval(
    log_terms: np.ndarray,
    empirical_mean: float,
    threshold: float,
    root_tol: float,
) -> tuple[float, float]:
    if empirical_mean == 0.0:
        lower = 0.0
    else:
        rejected, accepted = 0.0, empirical_mean
        while accepted - rejected > root_tol:
            midpoint = 0.5 * (rejected + accepted)
            if _log_wealth_at_mean(log_terms, midpoint) <= threshold:
                accepted = midpoint
            else:
                rejected = midpoint
        lower = rejected

    if empirical_mean == 1.0:
        upper = 1.0
    else:
        accepted, rejected = empirical_mean, 1.0
        while rejected - accepted > root_tol:
            midpoint = 0.5 * (accepted + rejected)
            if _log_wealth_at_mean(log_terms, midpoint) <= threshold:
                accepted = midpoint
            else:
                rejected = midpoint
        upper = rejected

    return lower, upper


def _cs_universal_portfolio_interval(
    x: np.ndarray,
    *,
    alpha: float,
    running_intersection: bool,
    prior_a: float,
    prior_b: float,
    root_tol: float,
) -> np.ndarray:
    threshold = -np.log(alpha)
    cumulative_sum = 0.0
    cs = np.empty((len(x), 2))

    for t, (x_t, log_terms) in enumerate(
        zip(x, _log_beta_mixture_terms(x, prior_a, prior_b)), start=1
    ):
        cumulative_sum += x_t
        empirical_mean = cumulative_sum / t
        if 0.0 < empirical_mean < 1.0:
            center_log_wealth = _log_wealth_at_mean(log_terms, empirical_mean)
            if center_log_wealth > threshold:
                raise ValueError(
                    "universal portfolio interval failed to contain the empirical mean."
                )
        cs[t - 1] = _conservative_interval(
            log_terms, empirical_mean, threshold, root_tol
        )

    if running_intersection:
        cs = get_running_intersection(cs)
    if not np.all(np.isfinite(cs)) or np.any((cs < 0.0) | (cs > 1.0)):
        raise ValueError("confidence sequence construction produced invalid bounds.")
    return cs


def stable_universal_cumulative_log_wealth(
    x: np.ndarray,  # [n]
    m: np.ndarray,  # [p]
    k: Optional[int] = None,
    verbose: bool = False,
    *,
    prior_a: float = 0.5,
    prior_b: float = 0.5,
    c_trunc: Optional[float] = None,
) -> np.ndarray:
    """
    Compute cumulative log wealth for the universal-portfolio beta mixture.

    The beta mixture over constant portfolio weights is evaluated by
    Gauss-Jacobi quadrature. A k-node rule is exact for the continuous beta
    mixture through time 2*k - 1; after that, it remains a valid finite
    discrete-mixture e-process.

    Args:
        x: array-like, data sequence in [0, 1]
        m: candidate means in (0, 1)
        k: number of grid points (higher = more precise integration).
           default is (len(x) + 2) // 2.
        prior_a: beta prior shape for the alternative mean/portfolio weight.
        prior_b: beta prior shape for the alternative mean/portfolio weight.
        c_trunc: None for c=1, or a value in (0, 1] shrinking the betting range.
    """
    x, prior_a, prior_b, c = _validate_common(x, k, prior_a, prior_b, c_trunc)
    m = np.asarray(m, dtype=float)
    if m.ndim != 1:
        raise ValueError("m must be a one-dimensional array.")
    if m.size == 0:
        raise ValueError("m must contain at least one candidate mean.")
    if not np.all(np.isfinite(m)):
        raise ValueError("m must contain only finite values.")
    if np.any((m <= 0.0) | (m >= 1.0)):
        raise ValueError("m values must be strictly between 0 and 1.")

    logm = np.log(m)
    log1mm = np.log1p(-m)

    n = len(x)
    p = len(m)

    if k is None:
        k = (len(x) + 2) // 2

    z_grid, weights = sc.roots_jacobi(k, prior_b - 1.0, prior_a - 1.0)
    b_grid = (z_grid + 1.0) / 2.0
    weights = weights / weights.sum()
    with np.errstate(divide="ignore"):
        log_weights = np.log(weights)
    logb_grid = np.log(b_grid)
    log1mb_grid = np.log1p(-b_grid)

    # compute cumulative log returns for grid
    logS = np.zeros((p, k))
    cumulative_log_wealth = np.empty((n, p))
    log_c = np.log(c)
    log1m_c = np.log1p(-c) if c < 1.0 else -np.inf

    for t in maybe_tqdm(range(n), use_tqdm=verbose):
        x_t = x[t]  # []

        with np.errstate(divide="ignore"):
            # stock 1 (u): u = x / mu
            log_u_t = np.log(x_t) - logm  # [p]

            # stock 2 (v): v = (1-x) / (1-mu)
            log_v_t = np.log1p(-x_t) - log1mm  # [p]

        # compute log of the c=1 factor: b*u_t + (1-b)*v_t
        logterm_c1 = np.logaddexp(
            log_u_t[:, None] + logb_grid[None, :],  # [p, k]
            log_v_t[:, None] + log1mb_grid[None, :],  # [p, k]
        )
        logterm = logterm_c1 if c == 1.0 else np.logaddexp(log1m_c, log_c + logterm_c1)

        # log-wealth for each specific portfolio b over time
        logS += logterm  # [p, k]

        # Gauss-Jacobi beta mixture aggregation.
        cumulative_log_wealth[t] = sc.logsumexp(
            logS + log_weights[None, :], axis=-1
        )  # [p]

    return cumulative_log_wealth
