from typing import Optional

import numpy as np
import scipy.optimize.elementwise as oe
import scipy.special as sc
import scipy.stats as stats

from ...grads.empirical import _grad_empirical_weighted
from ...utils import maybe_tqdm
from ..agrapa import bs_agrapa_from_moments, weighted_predictive_moments
from ..utils import (
    finalize_lam_star,
    lambda_bounds,
    root_or_boundary_fallback,
    validate_m_grid,
    validate_x,
)


def bs_betel(
    m_grid: np.ndarray,
    x: np.ndarray,  # [n]
    prior: stats._distn_infrastructure.rv_frozen,
    *,
    c_trunc: Optional[float] = 0.5,
    x_clip_eps: bool = False,
    verbose: bool = False,
    num_samples: int = 1000,
) -> np.ndarray:
    m_grid = validate_m_grid(m_grid)
    x = validate_x(x)
    grid_size = len(m_grid)
    n = len(x)
    if num_samples < 3:
        raise ValueError("num_samples must be at least 3.")
    eps = np.finfo(np.float64).eps

    lam_l, lam_u, _ = lambda_bounds(
        m_grid,
        c_trunc,
        allow_none_untruncated=True,
        allow_one=True,
    )

    lam_star = np.empty((n, grid_size))

    if x_clip_eps:
        x = np.clip(x, eps, 1.0 - eps)

    x_min, x_max = 1.0, 0.0

    for t in maybe_tqdm(range(n), verbose):
        # At each time t, use the data observed so far.
        x_ = x[:t]

        if t > 0:
            x_min = min(x_min, x_[-1])
            x_max = max(x_max, x_[-1])

        if t == 0 or x_max <= x_min + eps:
            # if no observations or observations identical, no betting
            lam_star[t, :] = 0.0
            continue

        theta_grid = np.linspace(x_min + eps, x_max - eps, num_samples)  # [p]
        predictive = _betel_predictive_weights(x_, theta_grid, prior)
        if predictive is None:
            lam_star[t, :] = 0.0
            continue

        grad_l = _grad_empirical_weighted(lam_l, m_grid, x_, predictive)
        grad_u = _grad_empirical_weighted(lam_u, m_grid, x_, predictive)

        # concave objective: derivatives decreases in lambda
        left_opt = grad_l <= 0
        right_opt = grad_u >= 0

        # NOTE: ~left_opt not necessary, but used for deterministic behavior
        # in case of numerical issues
        lam_star[t, left_opt] = lam_l[left_opt]
        lam_star[t, right_opt & ~left_opt] = lam_u[right_opt & ~left_opt]

        # Interior root exists iff grad_l > 0 and grad_u < 0
        interior = ~(left_opt | right_opt)

        if np.any(interior):
            res = oe.find_root(
                lambda lam, m: _grad_empirical_weighted(lam, m, x_, predictive),
                (lam_l[interior], lam_u[interior]),
                args=(m_grid[interior],),
            )

            lam_star[t, interior] = root_or_boundary_fallback(
                res,
                grad_l[interior],
                grad_u[interior],
                lam_l[interior],
                lam_u[interior],
                strategy_name="bs_betel",
            )

    return finalize_lam_star(
        lam_star,
        n=n,
        m_grid=m_grid,
        c_trunc=c_trunc,
        strategy_name="bs_betel",
        allow_none_untruncated=c_trunc is None,
    )


def bs_betel_agrapa(
    m_grid: np.ndarray,
    x: np.ndarray,  # [n]
    prior: stats._distn_infrastructure.rv_frozen,
    *,
    c_trunc: Optional[float] = 0.5,
    x_clip_eps: bool = False,
    verbose: bool = False,
    num_samples: int = 1000,
) -> np.ndarray:
    m_grid = validate_m_grid(m_grid)
    x = validate_x(x)
    n = len(x)
    if num_samples < 3:
        raise ValueError("num_samples must be at least 3.")
    eps = np.finfo(np.float64).eps

    if x_clip_eps:
        x = np.clip(x, eps, 1.0 - eps)

    mean = np.full(n, np.nan)
    variance = np.full(n, np.nan)
    no_bet = np.zeros(n, dtype=bool)
    x_min, x_max = 1.0, 0.0

    for t in maybe_tqdm(range(n), verbose):
        x_ = x[:t]

        if t > 0:
            x_min = min(x_min, x_[-1])
            x_max = max(x_max, x_[-1])

        if t == 0 or x_max <= x_min + eps:
            mean[t] = 0.5
            variance[t] = 0.25
            no_bet[t] = True
            continue

        theta_grid = np.linspace(x_min + eps, x_max - eps, num_samples)
        predictive = _betel_predictive_weights(x_, theta_grid, prior)
        if predictive is None:
            mean[t] = 0.5
            variance[t] = 0.25
            no_bet[t] = True
            continue

        mean[t], variance[t] = weighted_predictive_moments(x_, predictive)

    return bs_agrapa_from_moments(
        m_grid,
        mean,
        variance,
        c_trunc=c_trunc,
        strategy_name="bs_betel_agrapa",
        no_bet=no_bet,
        allow_none_untruncated=c_trunc is None,
    )


def _betel_predictive_weights(
    x: np.ndarray,
    theta_grid: np.ndarray,
    prior: stats._distn_infrastructure.rv_frozen,
) -> Optional[np.ndarray]:
    kappa_opt = _solve_kappa_betel(theta_grid, x)  # [p]

    valid_mask = np.isfinite(kappa_opt)  # [p']
    theta_valid = theta_grid[valid_mask]  # [p']
    kappa_valid = kappa_opt[valid_mask]  # [p']

    if theta_valid.size < 2:
        return None

    log_prior = prior.logpdf(theta_valid)  # [p']
    finite_prior = np.isfinite(log_prior)
    if not np.any(finite_prior):
        return None

    theta_valid = theta_valid[finite_prior]
    kappa_valid = kappa_valid[finite_prior]
    log_prior = log_prior[finite_prior]

    if theta_valid.size < 2:
        return None

    log_w_unnorm = kappa_valid * (x[:, None] - theta_valid)  # [n, p']
    log_Z = sc.logsumexp(log_w_unnorm, axis=0)  # [p']

    log_w = log_w_unnorm - log_Z  # [n, p']
    w = np.exp(log_w)  # [n, p']

    log_likelihood = np.sum(log_w, axis=0)  # [p']
    log_posterior_unnorm = log_prior + log_likelihood  # [p']

    # NOTE: normalising the posterior is not necessary,
    # but may help with numerical stability
    log_Z_post = sc.logsumexp(
        np.log(np.diff(theta_valid))
        - np.log(2.0)
        + np.logaddexp(
            log_posterior_unnorm[:-1],
            log_posterior_unnorm[1:],
        )
    )
    if not np.isfinite(log_Z_post):
        return None

    log_posterior = log_posterior_unnorm - log_Z_post
    posterior = np.exp(log_posterior)  # posterior density on theta_valid

    predictive = np.trapz(
        w * posterior,  # [n, p']
        x=theta_valid,  # [p']
        axis=1,
    )  # [n]

    predictive = np.maximum(predictive, 0.0)
    predictive_sum = predictive.sum()
    if not np.isfinite(predictive_sum) or predictive_sum <= 0.0:
        return None

    predictive = predictive / predictive_sum
    if not np.all(np.isfinite(predictive)):
        return None

    return predictive


def _solve_kappa_betel(
    theta: np.ndarray,  # [m]
    x: np.ndarray,  # [n]
) -> np.ndarray:  # [m]
    """
    Solves for the Lagrange multiplier kappa for a given theta and data history.
    Objective: minimize sum(exp(kappa * (x - theta)))
    """
    theta = np.asarray(theta, dtype=float)
    x = np.asarray(x, dtype=float)
    kappa_opt = np.full_like(theta, np.nan, dtype=float)  # [m]

    x_min, x_max = np.min(x), np.max(x)
    in_hull = (theta > x_min) & (theta < x_max)  # [m]
    if not np.any(in_hull):
        return kappa_opt

    theta_valid = theta[in_hull]

    # shifting is for numerical stability: it does not change the solution since it is
    # strictly positive
    def residual(kappa, theta_arg):
        g = x[:, None] - theta_arg[None, :]
        log_terms = kappa[None, :] * g
        shift = np.max(log_terms, axis=0)
        return np.sum(g * np.exp(log_terms - shift), axis=0)

    xl0 = np.full_like(theta_valid, -1.0)
    xr0 = np.full_like(theta_valid, 1.0)
    bracket = oe.bracket_root(
        residual,
        xl0,
        xr0,
        args=(theta_valid,),
    )

    roots = np.full_like(theta_valid, np.nan, dtype=float)
    if np.any(bracket.success):
        solve = oe.find_root(
            residual,
            (bracket.bracket[0][bracket.success], bracket.bracket[1][bracket.success]),
            args=(theta_valid[bracket.success],),
            tolerances={"xatol": 1e-10, "xrtol": 1e-10, "fatol": 1e-12},
        )
        solved_idx = np.flatnonzero(bracket.success)[solve.success]
        roots[solved_idx] = solve.x[solve.success]

    kappa_opt[in_hull] = roots

    return kappa_opt
