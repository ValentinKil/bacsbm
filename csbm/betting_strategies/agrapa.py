from typing import Optional

import numpy as np

from .utils import finalize_lam_star, lambda_bounds, validate_x


def predictable_empirical_moments(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = validate_x(x)
    ns = np.arange(1, len(x) + 1)

    mean = (0.5 + np.cumsum(x)) / (ns + 1)
    variance = (0.25 + np.cumsum(np.square(x - mean))) / (ns + 1)

    mean[1:] = mean[:-1]
    mean[0] = 0.5

    variance[1:] = variance[:-1]
    variance[0] = 0.25

    return mean, variance


def bs_agrapa_from_moments(
    m_grid: np.ndarray,
    mean: np.ndarray,
    variance: np.ndarray,
    *,
    c_trunc: Optional[float],
    strategy_name: str,
    no_bet: Optional[np.ndarray] = None,
    allow_none_untruncated: bool = False,
) -> np.ndarray:
    mean = _validate_moments(mean, name="mean")
    variance = _validate_moments(variance, name="variance")
    if mean.shape != variance.shape:
        raise ValueError("mean and variance must have the same shape.")
    if np.any((mean < 0.0) | (mean > 1.0)):
        raise ValueError("mean values must lie in [0, 1].")
    if np.any(variance < -1e-12):
        raise ValueError("variance values must be nonnegative.")
    variance = np.maximum(variance, 0.0)

    denom = variance[:, None] + np.square(m_grid - mean[:, None])
    numer = mean[:, None] - m_grid
    lam_star = np.divide(
        numer,
        denom,
        out=np.zeros_like(denom, dtype=float),
        where=denom > 0.0,
    )
    if no_bet is not None:
        no_bet = np.asarray(no_bet, dtype=bool)
        if no_bet.shape != mean.shape:
            raise ValueError("no_bet must have the same shape as mean.")
        lam_star[no_bet] = 0.0

    lam_l, lam_u, _ = lambda_bounds(
        m_grid,
        c_trunc,
        allow_none_untruncated=allow_none_untruncated,
    )
    lam_star = np.clip(lam_star, lam_l, lam_u)

    return finalize_lam_star(
        lam_star,
        n=len(mean),
        m_grid=m_grid,
        c_trunc=c_trunc,
        strategy_name=strategy_name,
        allow_none_untruncated=allow_none_untruncated,
    )


def beta_predictive_moments(
    mean_samples: np.ndarray,
    concentration_samples: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> tuple[float, float]:
    mean_samples = np.asarray(mean_samples, dtype=float)
    concentration_samples = np.asarray(concentration_samples, dtype=float)
    if mean_samples.shape != concentration_samples.shape:
        raise ValueError(
            "mean_samples and concentration_samples must have the same shape."
        )
    if mean_samples.ndim != 1 or mean_samples.size == 0:
        raise ValueError("mean_samples must be a nonempty one-dimensional array.")
    if not np.all(np.isfinite(mean_samples)) or not np.all(
        np.isfinite(concentration_samples)
    ):
        raise ValueError("Beta predictive samples must be finite.")
    if np.any((mean_samples < 0.0) | (mean_samples > 1.0)):
        raise ValueError("Beta mean samples must lie in [0, 1].")
    if np.any(concentration_samples <= 0.0):
        raise ValueError("Beta concentration samples must be positive.")

    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != mean_samples.shape:
            raise ValueError("weights must have the same shape as samples.")
        if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
            raise ValueError("weights must be finite and nonnegative.")
        if weights.sum() <= 0.0:
            raise ValueError("weights must have positive sum.")

    first = float(np.average(mean_samples, weights=weights))
    second_samples = mean_samples * (
        (mean_samples * concentration_samples + 1.0) / (concentration_samples + 1.0)
    )
    second = float(np.average(second_samples, weights=weights))
    variance = max(second - first * first, 0.0)
    return first, variance


def weighted_predictive_moments(
    support: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, float]:
    support = np.asarray(support, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if support.ndim != 1 or weights.ndim != 1 or support.shape != weights.shape:
        raise ValueError(
            "support and weights must be one-dimensional arrays of equal shape."
        )
    if support.size == 0:
        raise ValueError("support must be nonempty.")
    if not np.all(np.isfinite(support)) or not np.all(np.isfinite(weights)):
        raise ValueError("support and weights must be finite.")
    if np.any((support < 0.0) | (support > 1.0)):
        raise ValueError("support values must lie in [0, 1].")
    if np.any(weights < 0.0):
        raise ValueError("weights must be nonnegative.")
    weight_sum = weights.sum()
    if weight_sum <= 0.0:
        raise ValueError("weights must have positive sum.")

    weights = weights / weight_sum
    first = float(np.sum(weights * support))
    second = float(np.sum(weights * np.square(support)))
    variance = max(second - first * first, 0.0)
    return first, variance


def mixture_moments(
    mean_a: float,
    variance_a: float,
    mean_b: float,
    variance_b: float,
    weight_a: float,
) -> tuple[float, float]:
    values = np.asarray([mean_a, variance_a, mean_b, variance_b, weight_a], dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("mixture moment inputs must be finite.")
    if not (0.0 <= weight_a <= 1.0):
        raise ValueError("weight_a must lie in [0, 1].")
    if variance_a < -1e-12 or variance_b < -1e-12:
        raise ValueError("variances must be nonnegative.")

    variance_a = max(float(variance_a), 0.0)
    variance_b = max(float(variance_b), 0.0)
    weight_b = 1.0 - weight_a
    mean = weight_a * mean_a + weight_b * mean_b
    second = weight_a * (variance_a + mean_a * mean_a) + weight_b * (
        variance_b + mean_b * mean_b
    )
    return mean, max(second - mean * mean, 0.0)


def _validate_moments(values: np.ndarray, *, name: str) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array.")
    if values.size == 0:
        raise ValueError(f"{name} must be nonempty.")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values.")
    return values
