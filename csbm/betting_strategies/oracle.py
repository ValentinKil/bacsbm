from typing import Optional, Tuple

import numpy as np
import scipy.optimize.elementwise as oe

from ..grads.beta import _grad_closed_form, _grad_quadrature
from .agrapa import bs_agrapa_from_moments
from .utils import (
    finalize_lam_star,
    lambda_bounds,
    root_or_boundary_fallback,
    validate_m_grid,
)

__all__ = [
    "bs_oracle_bernoulli",
    "bs_oracle_beta",
    "bs_oracle_beta_mixture",
    "bs_oracle_agrapa",
]


def bs_oracle_bernoulli(
    m_grid: np.ndarray,
    *,
    oracle_arg: float,
    c_trunc: Optional[float] = None,
):
    """ """
    m_grid = validate_m_grid(m_grid)
    oracle_arg = float(oracle_arg)
    if not np.isfinite(oracle_arg) or not (0.0 < oracle_arg < 1.0):
        raise ValueError("oracle_arg must satisfy 0 < oracle_arg < 1.")

    lam_star = (oracle_arg - m_grid) / (m_grid * (1 - m_grid))
    lam_l, lam_u, _ = lambda_bounds(
        m_grid,
        c_trunc,
        allow_none_untruncated=True,
    )
    lam_star = np.clip(lam_star, lam_l, lam_u)

    return finalize_lam_star(
        lam_star,
        n=1,
        m_grid=m_grid,
        c_trunc=c_trunc,
        strategy_name="bs_oracle_bernoulli",
        allow_time_constant=True,
        allow_none_untruncated=True,
    )[0]


def bs_oracle_beta(
    m_grid: np.ndarray,
    *,
    oracle_args: Tuple[float, float],
    c_trunc: Optional[float] = None,
    use_quadrature: bool = False,
):
    """
    Computes the optimal lambda* for each value in m_grid.

    This is the oracle betting strategy, which uses knowledge
    of the true data generating distribution (Beta(a,b)) to find the optimal
    lambda for the E-process.

    Args:
        m_grid: A numpy array representing the grid of possible mean values.
        oracle_args: A tuple (a, b) of the shape parameters of the true
            Beta distribution.
        use_quadrature: If True, use numerical quadrature to compute the
            gradient. Otherwise, use the closed-form solution.

    Returns:
        A numpy array of the same size as m_grid containing the optimal lambda* values.
    """
    m_grid = validate_m_grid(m_grid)
    lam_l, lam_u, _ = lambda_bounds(m_grid, c_trunc)

    lam_star = np.full_like(m_grid, np.nan)

    if use_quadrature:
        _grad = _grad_quadrature
    else:
        _grad = _grad_closed_form

    if len(oracle_args) != 2:
        raise ValueError("oracle_args must be a tuple (a, b).")
    a, b = oracle_args
    if not np.all(np.isfinite([a, b])) or a <= 0.0 or b <= 0.0:
        raise ValueError("oracle_args must contain positive finite Beta parameters.")

    grad_0 = a / (a + b) - m_grid

    # pick the side where a root could exist (since grad is decreasing)
    pos = grad_0 > 0  # root (if any) must be in (0, lam_u)
    neg = grad_0 < 0  # root (if any) must be in (lam_l, 0)

    lam_l = np.where(pos, 0.0, lam_l)
    lam_u = np.where(neg, 0.0, lam_u)

    # Evaluate the gradient at the boundaries of the lambda domain
    grad_l = _grad(lam_l, m_grid, *oracle_args)
    grad_u = _grad(lam_u, m_grid, *oracle_args)

    # concave objective: derivatives decreases in lambda
    left_opt = grad_l <= 0
    right_opt = grad_u >= 0

    # NOTE: ~left_opt not necessary, but used for deterministic behavior
    # in case of numerical issues
    lam_star[left_opt] = lam_l[left_opt]
    lam_star[right_opt & ~left_opt] = lam_u[right_opt & ~left_opt]

    # Interior root exists iff grad_l > 0 and grad_u < 0
    interior = ~(left_opt | right_opt)

    # For the cases where a root exists, find it numerically.
    if np.any(interior):
        res = oe.find_root(
            lambda lam, m: _grad(lam, m, *oracle_args),
            (lam_l[interior], lam_u[interior]),
            args=(m_grid[interior],),
        )

        lam_star[interior] = root_or_boundary_fallback(
            res,
            grad_l[interior],
            grad_u[interior],
            lam_l[interior],
            lam_u[interior],
            strategy_name="bs_oracle_beta",
        )

    return finalize_lam_star(
        lam_star,
        n=1,
        m_grid=m_grid,
        c_trunc=c_trunc,
        strategy_name="bs_oracle_beta",
        allow_time_constant=True,
    )[0]


def bs_oracle_beta_mixture(
    m_grid: np.ndarray,
    *,
    oracle_args: Tuple[float, ...],
    c_trunc: Optional[float] = None,
    use_quadrature: bool = False,
):
    m_grid = validate_m_grid(m_grid)
    lam_l, lam_u, _ = lambda_bounds(m_grid, c_trunc)

    lam_star = np.full_like(m_grid, np.nan)

    if use_quadrature:
        _grad = _grad_quadrature
    else:
        _grad = _grad_closed_form

    if len(oracle_args) == 4:
        a1, b1, a2, b2 = oracle_args
        w1, w2 = 0.5, 0.5
    elif len(oracle_args) == 6:
        a1, b1, a2, b2, w1, w2 = oracle_args
    else:
        raise ValueError("oracle_args must have length 4 or 6.")

    params = np.array([a1, b1, a2, b2, w1, w2], dtype=float)
    if not np.all(np.isfinite(params)):
        raise ValueError("oracle_args must contain only finite values.")
    if min(a1, b1, a2, b2) <= 0.0:
        raise ValueError("Beta mixture shape parameters must be positive.")
    if w1 < 0.0 or w2 < 0.0 or w1 + w2 <= 0.0:
        raise ValueError("Beta mixture weights must be nonnegative with positive sum.")
    w_sum = w1 + w2
    w1, w2 = w1 / w_sum, w2 / w_sum

    grad_0 = w1 * a1 / (a1 + b1) + w2 * a2 / (a2 + b2) - m_grid

    def _grad_weighted(lam, m):
        grad1 = _grad(lam, m, a1, b1)
        grad2 = _grad(lam, m, a2, b2)
        return w1 * grad1 + w2 * grad2

    # pick the side where a root could exist (since grad is decreasing)
    pos = grad_0 > 0  # root (if any) must be in (0, lam_u)
    neg = grad_0 < 0  # root (if any) must be in (lam_l, 0)

    lam_l = np.where(pos, 0.0, lam_l)
    lam_u = np.where(neg, 0.0, lam_u)

    # Evaluate the gradient at the boundaries of the lambda domain
    grad_l = _grad_weighted(lam_l, m_grid)
    grad_u = _grad_weighted(lam_u, m_grid)

    # concave objective: derivatives decreases in lambda
    left_opt = grad_l <= 0
    right_opt = grad_u >= 0

    # NOTE: ~left_opt not necessary, but used for deterministic behavior
    # in case of numerical issues
    lam_star[left_opt] = lam_l[left_opt]
    lam_star[right_opt & ~left_opt] = lam_u[right_opt & ~left_opt]

    # Interior root exists iff grad_l > 0 and grad_u < 0
    interior = ~(left_opt | right_opt)

    # For the cases where a root exists, find it numerically.
    if np.any(interior):
        res = oe.find_root(
            lambda lam, m: _grad_weighted(lam, m),
            (lam_l[interior], lam_u[interior]),
            args=(m_grid[interior],),
        )

        lam_star[interior] = root_or_boundary_fallback(
            res,
            grad_l[interior],
            grad_u[interior],
            lam_l[interior],
            lam_u[interior],
            strategy_name="bs_oracle_beta_mixture",
        )

    return finalize_lam_star(
        lam_star,
        n=1,
        m_grid=m_grid,
        c_trunc=c_trunc,
        strategy_name="bs_oracle_beta_mixture",
        allow_time_constant=True,
    )[0]


def bs_oracle_agrapa(
    m_grid: np.ndarray,
    *,
    mean: float,
    variance: float,
    c_trunc: Optional[float] = None,
):
    m_grid = validate_m_grid(m_grid)

    return bs_agrapa_from_moments(
        m_grid,
        np.asarray([mean]),
        np.asarray([variance]),
        c_trunc=c_trunc,
        strategy_name="bs_oracle_agrapa",
        allow_none_untruncated=True,
    )[0]
