from typing import Callable, Optional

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


def bs_retel(
    m_grid: np.ndarray,
    x: np.ndarray,  # [n]
    prior: stats._distn_infrastructure.rv_frozen,
    regulariser: str = "Two-points",
    *,
    c_trunc: Optional[float] = 0.5,
    x_clip_eps: bool = False,
    verbose: bool = False,
    num_samples: int = 1000,
    tau_n_const: float = 1.0,
    tau_n_func: Optional[Callable[[int], float]] = None,
) -> np.ndarray:
    m_grid = validate_m_grid(m_grid)
    x = validate_x(x)
    grid_size = len(m_grid)
    n = len(x)
    if num_samples < 3:
        raise ValueError("num_samples must be at least 3.")
    if tau_n_const <= 0.0 or not np.isfinite(tau_n_const):
        raise ValueError("tau_n_const must be positive and finite.")
    eps = np.finfo(np.float64).eps

    lam_l, lam_u, _ = lambda_bounds(
        m_grid,
        c_trunc,
        allow_none_untruncated=True,
        allow_one=True,
    )

    lam_star = np.empty((n, grid_size))
    theta_grid = np.linspace(eps, 1.0 - eps, num_samples)  # [p]
    log_prior_pdf = prior.logpdf(theta_grid)  # [p]

    if x_clip_eps:
        x = np.clip(x, eps, 1.0 - eps)

    if tau_n_func is None:
        tau_n_func = lambda n: 1.0

    for t in maybe_tqdm(range(n), verbose):
        if t == 0:
            # if no observations or observations identical, no betting
            lam_star[t, :] = 0.0
            continue

        # At each time t, use the data observed so far.
        x_ = x[:t]

        if t <= 2:
            tau_n = tau_n_const
        else:
            tau_n = tau_n_const * tau_n_func(t)
        if tau_n <= 0.0 or not np.isfinite(tau_n):
            raise ValueError("tau_n_func must return positive finite values.")

        predictive_dist = _retel_predictive_distribution(
            x_,
            theta_grid,
            log_prior_pdf,
            tau_n=tau_n,
            regulariser=regulariser,
        )
        if predictive_dist is None:
            lam_star[t, :] = 0.0
            continue
        support, predictive = predictive_dist

        grad_l = _grad_empirical_weighted(lam_l, m_grid, support, predictive)
        grad_u = _grad_empirical_weighted(lam_u, m_grid, support, predictive)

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
                lambda lam, m: _grad_empirical_weighted(lam, m, support, predictive),
                (lam_l[interior], lam_u[interior]),
                args=(m_grid[interior],),
            )

            lam_star[t, interior] = root_or_boundary_fallback(
                res,
                grad_l[interior],
                grad_u[interior],
                lam_l[interior],
                lam_u[interior],
                strategy_name="bs_retel",
            )

    return finalize_lam_star(
        lam_star,
        n=n,
        m_grid=m_grid,
        c_trunc=c_trunc,
        strategy_name="bs_retel",
        allow_none_untruncated=c_trunc is None,
    )


def bs_retel_agrapa(
    m_grid: np.ndarray,
    x: np.ndarray,  # [n]
    prior: stats._distn_infrastructure.rv_frozen,
    regulariser: str = "Two-points",
    *,
    c_trunc: Optional[float] = 0.5,
    x_clip_eps: bool = False,
    verbose: bool = False,
    num_samples: int = 1000,
    tau_n_const: float = 1.0,
    tau_n_func: Optional[Callable[[int], float]] = None,
) -> np.ndarray:
    m_grid = validate_m_grid(m_grid)
    x = validate_x(x)
    n = len(x)
    if num_samples < 3:
        raise ValueError("num_samples must be at least 3.")
    if tau_n_const <= 0.0 or not np.isfinite(tau_n_const):
        raise ValueError("tau_n_const must be positive and finite.")
    eps = np.finfo(np.float64).eps

    if x_clip_eps:
        x = np.clip(x, eps, 1.0 - eps)

    if tau_n_func is None:
        tau_n_func = lambda n: 1.0

    theta_grid = np.linspace(eps, 1.0 - eps, num_samples)
    log_prior_pdf = prior.logpdf(theta_grid)
    mean = np.full(n, np.nan)
    variance = np.full(n, np.nan)
    no_bet = np.zeros(n, dtype=bool)

    for t in maybe_tqdm(range(n), verbose):
        if t == 0:
            mean[t] = 0.5
            variance[t] = 0.25
            no_bet[t] = True
            continue

        if t <= 2:
            tau_n = tau_n_const
        else:
            tau_n = tau_n_const * tau_n_func(t)
        if tau_n <= 0.0 or not np.isfinite(tau_n):
            raise ValueError("tau_n_func must return positive finite values.")

        predictive_dist = _retel_predictive_distribution(
            x[:t],
            theta_grid,
            log_prior_pdf,
            tau_n=tau_n,
            regulariser=regulariser,
        )
        if predictive_dist is None:
            mean[t] = 0.5
            variance[t] = 0.25
            no_bet[t] = True
            continue
        support, predictive = predictive_dist
        mean[t], variance[t] = weighted_predictive_moments(support, predictive)

    return bs_agrapa_from_moments(
        m_grid,
        mean,
        variance,
        c_trunc=c_trunc,
        strategy_name="bs_retel_agrapa",
        no_bet=no_bet,
        allow_none_untruncated=c_trunc is None,
    )


def _retel_predictive_distribution(
    x: np.ndarray,
    theta_grid: np.ndarray,
    log_prior_pdf: np.ndarray,
    *,
    tau_n: float,
    regulariser: str,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    if regulariser != "Two-points":
        raise ValueError(
            f"Unsupported regulariser '{regulariser}'."
            "Only Two-points is currently supported."
        )

    kappa_opt = _solve_kappa_retel(
        theta_grid,
        x,
        tau_n=tau_n,
        regulariser=regulariser,
    )

    valid_mask = ~np.isnan(kappa_opt)
    theta_valid = theta_grid[valid_mask]
    kappa_valid = kappa_opt[valid_mask]
    log_prior_valid = log_prior_pdf[valid_mask]
    finite_prior = np.isfinite(log_prior_valid)
    theta_valid = theta_valid[finite_prior]
    kappa_valid = kappa_valid[finite_prior]
    log_prior_valid = log_prior_valid[finite_prior]
    if theta_valid.size < 2:
        return None

    log_w_unnorm = kappa_valid * (x[:, None] - theta_valid)
    log_tau_term = (
        np.log(tau_n)
        - kappa_valid * theta_valid
        + np.logaddexp(0.0, kappa_valid)
        - np.log(2.0)
    )

    log_sum_emp = sc.logsumexp(log_w_unnorm, axis=0)
    log_Z = np.logaddexp(log_sum_emp, log_tau_term)
    log_w_star = log_w_unnorm - log_Z
    w_star = np.exp(log_w_star)
    log_w_reg = log_tau_term - log_Z
    w_reg = np.exp(log_w_reg)
    p_n = sc.expit(kappa_valid)

    log_likelihood_terms = log_w_star.copy()
    if np.any(x == 0.0):
        log_likelihood_terms[x == 0.0] = np.logaddexp(
            log_likelihood_terms[x == 0.0],
            log_w_reg - np.logaddexp(0.0, kappa_valid),
        )
    if np.any(x == 1.0):
        log_likelihood_terms[x == 1.0] = np.logaddexp(
            log_likelihood_terms[x == 1.0],
            log_w_reg - np.logaddexp(0.0, -kappa_valid),
        )
    log_likelihood = np.sum(log_likelihood_terms, axis=0)

    log_posterior_unnorm = log_prior_valid + log_likelihood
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
    posterior = np.exp(log_posterior)

    predictive = np.trapz(
        w_star * posterior,
        x=theta_valid,
        axis=1,
    )
    predictive_0 = np.trapz(
        (1 - p_n) * w_reg * posterior,
        x=theta_valid,
    )
    predictive_1 = np.trapz(
        p_n * w_reg * posterior,
        x=theta_valid,
    )

    predictive = np.concatenate([predictive, [predictive_0, predictive_1]])
    support = np.concatenate((x, [0.0, 1.0]))
    predictive = predictive / (predictive.sum() + 1e-300)
    if not np.all(np.isfinite(predictive)) or predictive.sum() <= 0.0:
        return None

    return support, predictive


def _solve_kappa_retel(
    theta: np.ndarray,  # [m]
    x: np.ndarray,  # [n]
    tau_n: float,
    regulariser: str = "Two-points",
) -> np.ndarray:  # [m]
    """Solve the RETEL moment equation for kappa."""
    if regulariser == "Two-points":
        return _solve_kappa_retel_twopoints(theta, x, tau_n)
    else:
        raise ValueError(
            f"Unsupported regulariser '{regulariser}'."
            "Only Two-points is currently supported."
        )


def _solve_kappa_retel_twopoints(
    theta: np.ndarray,  # [m]
    x: np.ndarray,  # [n]
    tau_n: float,
) -> np.ndarray:  # [m]
    """Solve the two-point regularised moment equation with elementwise bracketing."""
    theta = np.asarray(theta, dtype=float)
    x = np.asarray(x, dtype=float)
    kappa_opt = np.full_like(theta, np.nan, dtype=float)

    valid_theta = (0.0 < theta) & (theta < 1.0)
    if not np.any(valid_theta):
        return kappa_opt

    theta_valid = theta[valid_theta]
    log_x = np.log(x, where=x > 0, out=np.full_like(x, -np.inf))
    log_tau_half = np.log(tau_n) - np.log(2.0)

    def residual(kappa, theta_arg):
        kappa = np.asarray(kappa, dtype=float)
        log_emp = x[:, None] * kappa[None, :]
        log_reg_0 = np.log(tau_n) - np.log(2.0)
        log_reg_1 = log_tau_half + kappa
        log_den = sc.logsumexp(
            np.concatenate(
                [
                    log_emp,
                    np.broadcast_to(log_reg_0, (1, kappa.size)),
                    log_reg_1[None, :],
                ],
                axis=0,
            ),
            axis=0,
        )
        log_num = sc.logsumexp(
            np.concatenate([log_x[:, None] + log_emp, log_reg_1[None, :]], axis=0),
            axis=0,
        )
        return np.exp(log_num - log_den) - theta_arg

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

    kappa_opt[valid_theta] = roots

    return kappa_opt
