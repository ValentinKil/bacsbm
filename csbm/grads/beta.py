from functools import lru_cache
from typing import Optional

import numpy as np
import scipy.special as sc

from .empirical import _grad_empirical
from .utils import beta_score


def _grad_closed_form(
    lam: np.ndarray,  # [p]
    m: np.ndarray,  # [p]
    a: float,
    b: float,
) -> np.ndarray:  # [p]
    """
    Computes the gradient of the log-moment generating function in closed form.

    This is E[(X - m)/(1 + lambda * (X - m))] where X ~ Beta(a, b).
    The expectation is computed using the Gaussian hypergeometric function 2F1.

    Args:
        lam: The lambda parameter.
        m: The mean parameter.
        a: The 'a' shape parameter of the Beta distribution.
        b: The 'b' shape parameter of the Beta distribution.

    Returns:
        The value of the expectation.
    """
    return beta_score(lam, m, a, b)


def _grad_closed_form_avg(
    lam: np.ndarray,  # [p]
    m: np.ndarray,  # [p]
    a_samples: np.ndarray,  # [ns]
    b_samples: np.ndarray,  # [ns]
    w: Optional[np.ndarray] = None,  # [ns]
) -> np.ndarray:  # [p]
    return np.average(
        _grad_closed_form(lam[:, None], m[:, None], a_samples, b_samples),
        axis=-1,
        weights=w,
    )


def _grad_dirichlet(
    lam: np.ndarray,  # [p]
    m: np.ndarray,  # [p]
    a_samples: np.ndarray,  # [ns]
    b_samples: np.ndarray,  # [ns]
    alpha: float,  # []
    x: np.ndarray,  # [t]
    w: Optional[np.ndarray] = None,  # [ns]
) -> np.ndarray:  # [p]
    empirical_term = _grad_empirical(lam, m, x)

    if alpha == 0.0:
        return empirical_term

    bayes_term = _grad_closed_form_avg(lam, m, a_samples, b_samples, w)

    t = len(x)
    w_bayes = alpha / (alpha + t)

    return w_bayes * bayes_term + (1.0 - w_bayes) * empirical_term


def _grad_quadrature(
    lam,
    m,
    a: float,
    b: float,
    n_quad: int = 128,
):
    """
    Computes the gradient of the log-moment generating function via quadrature.

    This is E[(X - m)/(1 + lambda * (X - m))] where X ~ Beta(a, b).
    The expectation is approximated using Gauss-Jacobi quadrature.

    Args:
        lam: The lambda parameter.
        m: The mean parameter.
        a: The 'a' shape parameter of the Beta distribution.
        b: The 'b' shape parameter of the Beta distribution.
        n_quad: The number of quadrature nodes to use.

    Returns:
        The value of the expectation.
    """
    x, W = _beta_quadrature_nodes(float(a), float(b), int(n_quad))
    y = x[:, None] - m
    return np.sum(W[:, None] * (y / (1.0 + lam * y)), axis=0)


@lru_cache(maxsize=None)
def _beta_quadrature_nodes(
    a: float, b: float, n_quad: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generates Gauss-Jacobi quadrature nodes and weights for Beta(a,b) expectation.

    This function is memoized using lru_cache to avoid recomputing for the
    same parameters.

    Args:
        a: The 'a' shape parameter of the Beta distribution.
        b: The 'b' shape parameter of the Beta distribution.
        n_quad: The number of quadrature nodes to generate.

    Returns:
        A tuple containing the quadrature nodes (x) and weights (W).
    """
    t, w = sc.roots_jacobi(n_quad, b - 1.0, a - 1.0)
    x = 0.5 * (t + 1.0)
    W = (0.5) ** (a + b - 1.0) * w / sc.beta(a, b)
    return x, W
