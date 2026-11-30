import numpy as np


def _grad_empirical(
    lam: np.ndarray,  # [m]
    m: np.ndarray,  # [m]
    x: np.ndarray,  # [n]
) -> np.ndarray:
    """Computes the gradient with respect to the empirical distribution of `x`.

    This function calculates the expectation E[(X - m)/(1 + lambda * (X - m))]
    where X is a random variable following the empirical distribution of the
    data `x`. This is equivalent to the sample mean of the expression.

    Args:
        lam: The lambda parameter.
        m: The mean parameter.
        x: A numpy array of observations.

    Returns:
        The value of the expectation (gradient).
    """
    y = x[:, None] - m
    denom = 1.0 + lam * y

    if np.any(denom <= 0):
        return np.full_like(m, np.nan, dtype=float)

    return np.mean(y / denom, axis=0)  # [m]


# TODO: stabilize
def _grad_empirical_weighted(
    lam: np.ndarray,  # [m]
    m: np.ndarray,  # [m]
    x: np.ndarray,  # [n]
    w: np.ndarray,  # [n]
) -> np.ndarray:
    return np.sum(
        w[:, None] * (x[:, None] - m) / (1 + lam * (x[:, None] - m)),
        axis=0,
    )  # [m]


def _grad_continuous(
    lam: np.ndarray,  # Shape: [m]
    m: np.ndarray,  # Shape: [m]
    theta: np.ndarray,  # Shape: [p]
    posterior: np.ndarray,  # Shape: [p]
    w_reg: np.array,  # Shape: [p]
    htilde: callable,
    Nb_sample_x: int = 100,
) -> np.ndarray:
    # 1. Sample x uniformly in [0, 1]
    # x shape: [N]
    x = np.random.uniform(0, 1, size=Nb_sample_x)

    # 2. Evaluate htilde: h(x, mu)
    # [p, N]
    # (Each row corresponds to a theta_i, each column to a sample x_i)
    h_val = htilde(x, theta)

    # 3. Compute the core gradient term: (x - m) / (1 + lam * (x - m))
    # [N, 1] - [1, m] -> [N, m]
    diff = x[:, None] - m[None, :]
    term = diff / (1 + lam[None, :] * diff)

    # 4. Multiply by htilde and integrate over x
    # h_val[:, :, None] is [p, N, 1]
    # term[None, :, :] is [1, N, m]
    # Result of multiplication is [p, N, m]
    integrand = h_val[:, :, None] * term[None, :, :]

    # Mean over axis 1 (the N samples) approximates the integral over x
    # inner_integral shape: [p, m]
    inner_integral = np.mean(integrand, axis=1) * w_reg[:, None]

    # 5. Final weighted sum over the posterior (mu dimension)
    # weights=posterior applies the pi(dmu) part
    # toreturn shape: [m]
    toreturn = np.average(inner_integral, axis=0, weights=posterior)

    return toreturn
