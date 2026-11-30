from typing import Any, Callable, Optional

import numpy as np
import scipy.optimize.elementwise as oe

from ...grads.beta import _grad_closed_form_avg, _grad_dirichlet
from ...utils import maybe_tqdm
from ..agrapa import (
    beta_predictive_moments,
    bs_agrapa_from_moments,
    mixture_moments,
    weighted_predictive_moments,
)
from ..parametric.beta_mcmc import _param_from_posterior
from ..utils import (
    finalize_lam_star,
    lambda_bounds,
    root_or_boundary_fallback,
    validate_m_grid,
    validate_x,
)


def bs_dirichlet(
    m_grid: np.ndarray,
    x: np.ndarray,  # [n]
    prior: Callable,
    *,
    c_trunc: Optional[float] = None,
    x_clip_eps: bool = False,
    verbose: bool = False,
    alpha_prior: float = 100.0,
    num_samples: int = 1000,
    **prior_kwargs: Any,
):
    """Base distribution is a Beta distribution"""

    m_grid = validate_m_grid(m_grid)
    x = validate_x(x)
    grid_size = len(m_grid)
    n = len(x)
    if alpha_prior < 0.0 or not np.isfinite(alpha_prior):
        raise ValueError("alpha_prior must be nonnegative and finite.")
    if num_samples < 2:
        raise ValueError("num_samples must be at least 2.")
    eps = np.finfo(np.float64).eps

    lam_l, lam_u, _ = lambda_bounds(m_grid, c_trunc)

    lam_star = np.full((n, grid_size), np.nan)

    if x_clip_eps:
        x = np.clip(x, eps, 1.0 - eps)

    for t in maybe_tqdm(range(n), verbose):
        if t == 0:
            grad_func = lambda lam, m, a, b, alpha_prior, x: _grad_closed_form_avg(
                lam, m, a, b
            )
        else:
            grad_func = _grad_dirichlet

        x_ = x[:t]  # [t]
        a_samples, b_samples = _param_from_posterior(
            prior, x_, num_samples=num_samples, **prior_kwargs
        )  # [ns], [ns]

        grad_l = grad_func(lam_l, m_grid, a_samples, b_samples, alpha_prior, x_)
        grad_u = grad_func(lam_u, m_grid, a_samples, b_samples, alpha_prior, x_)

        left_opt = grad_l <= 0
        right_opt = grad_u >= 0

        lam_star[t, left_opt] = lam_l[left_opt]
        lam_star[t, right_opt & ~left_opt] = lam_u[right_opt & ~left_opt]

        interior = ~(left_opt | right_opt)

        if np.any(interior):
            res = oe.find_root(
                lambda lam, m: grad_func(lam, m, a_samples, b_samples, alpha_prior, x_),
                (lam_l[interior], lam_u[interior]),
                args=(m_grid[interior],),
            )

            lam_star[t, interior] = root_or_boundary_fallback(
                res,
                grad_l[interior],
                grad_u[interior],
                lam_l[interior],
                lam_u[interior],
                strategy_name="bs_dirichlet",
            )

    return finalize_lam_star(
        lam_star,
        n=n,
        m_grid=m_grid,
        c_trunc=c_trunc,
        strategy_name="bs_dirichlet",
    )


def bs_dirichlet_agrapa(
    m_grid: np.ndarray,
    x: np.ndarray,  # [n]
    prior: Callable,
    *,
    c_trunc: Optional[float] = None,
    x_clip_eps: bool = False,
    verbose: bool = False,
    alpha_prior: float = 100.0,
    num_samples: int = 1000,
    **prior_kwargs: Any,
):
    m_grid = validate_m_grid(m_grid)
    x = validate_x(x)
    n = len(x)
    if alpha_prior < 0.0 or not np.isfinite(alpha_prior):
        raise ValueError("alpha_prior must be nonnegative and finite.")
    if num_samples < 2:
        raise ValueError("num_samples must be at least 2.")
    eps = np.finfo(np.float64).eps

    if x_clip_eps:
        x = np.clip(x, eps, 1.0 - eps)

    mean = np.full(n, np.nan)
    variance = np.full(n, np.nan)

    for t in maybe_tqdm(range(n), verbose):
        a_samples, b_samples = _param_from_posterior(
            prior, x[:t], num_samples=num_samples, **prior_kwargs
        )
        k_samples = np.maximum(a_samples + b_samples, eps)
        m_samples = np.clip(a_samples / k_samples, 0.0, 1.0)
        bayes_mean, bayes_var = beta_predictive_moments(m_samples, k_samples)

        if t == 0:
            mean[t], variance[t] = bayes_mean, bayes_var
        else:
            emp_mean, emp_var = weighted_predictive_moments(x[:t], np.ones(t))
            w_bayes = alpha_prior / (alpha_prior + t)
            mean[t], variance[t] = mixture_moments(
                bayes_mean,
                bayes_var,
                emp_mean,
                emp_var,
                w_bayes,
            )

    return bs_agrapa_from_moments(
        m_grid,
        mean,
        variance,
        c_trunc=c_trunc,
        strategy_name="bs_dirichlet_agrapa",
    )
