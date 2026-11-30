from typing import Any, Callable, Optional

import numpy as np
import pymc as pm
import scipy.optimize.elementwise as oe

from ...grads.beta import _grad_closed_form_avg
from ...utils import maybe_tqdm
from ..agrapa import beta_predictive_moments, bs_agrapa_from_moments
from ..utils import (
    finalize_lam_star,
    lambda_bounds,
    root_or_boundary_fallback,
    validate_m_grid,
    validate_x,
)


def bs_param_bayes(
    m_grid: np.ndarray,
    x: np.ndarray,  # [n]
    prior: Callable,
    *,
    c_trunc: Optional[float] = None,
    x_clip_eps: bool = False,
    verbose: bool = False,
    num_samples: int = 1000,
    **prior_kwargs: Any,
):
    m_grid = validate_m_grid(m_grid)
    x = validate_x(x)
    grid_size = len(m_grid)
    n = len(x)
    if num_samples < 2:
        raise ValueError("num_samples must be at least 2.")
    eps = np.finfo(np.float64).eps

    lam_l, lam_u, _ = lambda_bounds(m_grid, c_trunc)

    lam_l_ = lam_l.copy()
    lam_u_ = lam_u.copy()

    lam_star = np.full((n, grid_size), np.nan)

    if x_clip_eps:
        x = np.clip(x, eps, 1.0 - eps)

    for t in maybe_tqdm(range(n), verbose):
        x_ = x[:t]
        a_samples, b_samples = _param_from_posterior(
            prior, x_, num_samples=num_samples, **prior_kwargs
        )

        grad_0 = np.mean(a_samples / (a_samples + b_samples)) - m_grid
        pos = grad_0 > 0  # root (if any) must be in (0, lam_u)
        neg = grad_0 < 0  # root (if any) must

        lam_l = np.where(pos, 0.0, lam_l_)
        lam_u = np.where(neg, 0.0, lam_u_)

        grad_l = _grad_closed_form_avg(lam_l, m_grid, a_samples, b_samples)
        grad_u = _grad_closed_form_avg(lam_u, m_grid, a_samples, b_samples)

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
                lambda lam, m: _grad_closed_form_avg(lam, m, a_samples, b_samples),
                (lam_l[interior], lam_u[interior]),
                args=(m_grid[interior],),
            )

            lam_star[t, interior] = root_or_boundary_fallback(
                res,
                grad_l[interior],
                grad_u[interior],
                lam_l[interior],
                lam_u[interior],
                strategy_name="bs_param_bayes",
            )

    return finalize_lam_star(
        lam_star,
        n=n,
        m_grid=m_grid,
        c_trunc=c_trunc,
        strategy_name="bs_param_bayes",
    )


def bs_param_bayes_agrapa(
    m_grid: np.ndarray,
    x: np.ndarray,  # [n]
    prior: Callable,
    *,
    c_trunc: Optional[float] = None,
    x_clip_eps: bool = False,
    verbose: bool = False,
    num_samples: int = 1000,
    **prior_kwargs: Any,
):
    m_grid = validate_m_grid(m_grid)
    x = validate_x(x)
    n = len(x)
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
        mean[t], variance[t] = beta_predictive_moments(m_samples, k_samples)

    return bs_agrapa_from_moments(
        m_grid,
        mean,
        variance,
        c_trunc=c_trunc,
        strategy_name="bs_param_bayes_agrapa",
    )


# TODO: clean up prior handling
def _param_from_posterior(
    prior: Callable,
    x: np.ndarray,
    num_samples: int = 2000,
    **prior_kwargs: Any,
) -> np.ndarray:
    """Draw posterior samples of the beta shape parameters."""
    with pm.Model() as beta_model:  # noqa: F841
        # Call the prior function (e.g., pm.Uniform)
        mean, concentration = prior(**prior_kwargs)

        a = mean * concentration
        b = (1 - mean) * concentration

        likelihood = pm.Beta("likelihood", alpha=a, beta=b, observed=x)  # noqa: F841

        # Run MCMC sampler
        trace = pm.sample(
            num_samples // 2, tune=num_samples // 4, cores=2, progressbar=False
        )
        mean_samples = trace.posterior["mean"].values.flatten()
        concentration_samples = trace.posterior["concentration"].values.flatten()

        a_samples = mean_samples * concentration_samples
        b_samples = (1 - mean_samples) * concentration_samples

        return a_samples, b_samples
