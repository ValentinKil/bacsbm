from typing import Optional

import numpy as np
from particles import distributions as dists

from ...utils import maybe_tqdm
from ..oracle import bs_oracle_bernoulli
from ..utils import (
    finalize_lam_star,
    lambda_bounds,
    validate_c_trunc,
    validate_m_grid,
    validate_x,
)


def bs_beta_bernoulli(
    m_grid: np.ndarray,
    x: np.ndarray,  # [n]
    prior: dists.Beta,
    *,
    c_trunc: Optional[float] = None,
    verbose: bool = False,
):
    m_grid = validate_m_grid(m_grid)
    x = validate_x(x)
    grid_size = len(m_grid)
    n = len(x)
    validate_c_trunc(c_trunc, allow_none=True)

    lam_star = np.full((n, grid_size), np.nan)

    a_t, b_t = prior.a, prior.b

    for t in maybe_tqdm(range(n), verbose):
        p_t = a_t / (a_t + b_t)
        lam_star[t] = bs_oracle_bernoulli(m_grid, oracle_arg=p_t)

        x_t = x[t]
        a_t += x_t
        b_t += 1 - x_t

    if c_trunc is not None:
        lam_l, lam_u, _ = lambda_bounds(m_grid, c_trunc)
        lam_star = np.clip(lam_star, lam_l, lam_u)

    return finalize_lam_star(
        lam_star,
        n=n,
        m_grid=m_grid,
        c_trunc=c_trunc,
        strategy_name="bs_beta_bernoulli",
        allow_none_untruncated=c_trunc is None,
    )
