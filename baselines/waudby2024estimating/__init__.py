import numpy as np
from confseq.betting import hedged_cs

from csbm.cs import Construction, cs_lambda

from .betting_strategies import bs_agrapa

__all__ = ["cs_hedged_kelly", "cs_agrapa"]


def cs_hedged_kelly(
    x: np.ndarray,  # [n]
    *,
    alpha: float = 0.1,
    grid_size: int = 1000,
    theta: float = 0.5,
    c_trunc: float = 0.5,
    prior_mean: float = 0.5,
    prior_variance: float = 0.25,
    running_intersection: bool = True,
    parallel: bool = False,
):
    return np.stack(
        hedged_cs(
            x,
            alpha=alpha,
            breaks=grid_size,
            running_intersection=running_intersection,
            parallel=parallel,
            theta=theta,
            trunc_scale=c_trunc,
            prior_mean=prior_mean,
            prior_variance=prior_variance,
        ),
        axis=-1,
    )  # [n, 2]


def cs_agrapa(
    x: np.ndarray,  # [n]
    *,
    alpha: float = 0.1,
    grid_size: int = 1000,
    c_trunc: float = 0.5,
    running_intersection: bool,
    construction: Construction = "pointwise",
):
    return cs_lambda(
        x,
        bs_agrapa,
        alpha=alpha,
        grid_size=grid_size,
        running_intersection=running_intersection,
        c_trunc=c_trunc,
        construction=construction,
    )
