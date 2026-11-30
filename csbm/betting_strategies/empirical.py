from typing import Optional

import numpy as np
import scipy.optimize.elementwise as oe

from ..grads.empirical import _grad_empirical
from ..utils import maybe_tqdm
from .agrapa import bs_agrapa_from_moments, predictable_empirical_moments
from .utils import (
    finalize_lam_star,
    lambda_bounds,
    root_or_boundary_fallback,
    validate_m_grid,
    validate_x,
)

__all__ = [
    "bs_empirical",
    "bs_agrapa",
]


def bs_empirical(
    m_grid: np.ndarray,
    x: np.ndarray,  # [n]
    *,
    c_trunc: Optional[float] = None,
    verbose: bool = False,
) -> np.ndarray:
    """Computes the betting strategy based on the empirical distribution of the data.

    For each time step `t`, this function calculates the optimal `lambda` for each
    point `m` in `m_grid` by solving for the root of the gradient of the
    log-moment generating function, where the expectation is taken with respect
    to the empirical distribution of the data `x[:t]`.

    Args:
        m_grid: A numpy array representing the grid of possible mean values.
        x: A numpy array of observations, where each element is in [0, 1].
        verbose: If True, displays a progress bar over the time steps.

    Returns:
        A numpy array of shape (n, grid_size) containing the optimal lambda values
        for each time step and each `m` in `m_grid`.
    """
    m_grid = validate_m_grid(m_grid)
    x = validate_x(x)
    grid_size = len(m_grid)
    n = len(x)

    lam_l, lam_u, _ = lambda_bounds(m_grid, c_trunc)

    lam_star = np.full((n, grid_size), np.nan)

    for t in maybe_tqdm(range(n), verbose):
        if t == 0:
            lam_star[t, :] = 0.0  # at time 0, no betting
            continue

        # At each time t, use the data observed so far.
        x_ = x[:t]

        # Evaluate the gradient at the boundaries of the lambda domain.
        grad_l = _grad_empirical(lam_l, m_grid, x_)
        grad_u = _grad_empirical(lam_u, m_grid, x_)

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
                lambda lam, m: _grad_empirical(lam, m, x_),
                (lam_l[interior], lam_u[interior]),
                args=(m_grid[interior],),
            )

            lam_star[t, interior] = root_or_boundary_fallback(
                res,
                grad_l[interior],
                grad_u[interior],
                lam_l[interior],
                lam_u[interior],
                strategy_name="bs_empirical",
            )

    return finalize_lam_star(
        lam_star,
        n=n,
        m_grid=m_grid,
        c_trunc=c_trunc,
        strategy_name="bs_empirical",
    )


def bs_agrapa(
    m_grid: np.ndarray,
    x: np.ndarray,
    *,
    c_trunc: float = 0.5,
    verbose: bool = False,
) -> np.ndarray:
    del verbose
    m_grid = validate_m_grid(m_grid)
    mean, variance = predictable_empirical_moments(x)

    return bs_agrapa_from_moments(
        m_grid,
        mean,
        variance,
        c_trunc=c_trunc,
        strategy_name="bs_agrapa",
    )
