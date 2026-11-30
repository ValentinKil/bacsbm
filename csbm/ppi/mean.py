from typing import Callable, Optional, Tuple

import numpy as np


def ppi_mean_cs_split(
    y: np.ndarray,  # [n]
    yhat: np.ndarray,  # [n]
    yhat_unlabeled: np.ndarray,  # [N]
    cs_func: Callable[[np.ndarray, float], np.ndarray],
    *,
    alpha: float = 0.1,
    point_estimate: bool = False,
    bounds: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    if not point_estimate:
        raise NotImplementedError()

    if bounds is None:
        a, b = 0.0, 1.0
    else:
        try:
            a, b = bounds
        except (TypeError, ValueError) as exc:
            raise ValueError("bounds must contain exactly two values") from exc

    if not np.isfinite(a) or not np.isfinite(b) or a >= b:
        raise ValueError("bounds must be finite and satisfy lower < upper")
    if not np.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be finite and lie strictly between 0 and 1")

    arrays = {}
    for name, value in (
        ("y", y),
        ("yhat", yhat),
        ("yhat_unlabeled", yhat_unlabeled),
    ):
        array = np.asarray(value, dtype=float)
        if array.ndim != 1:
            raise ValueError(f"{name} must be a one-dimensional array")
        if array.size == 0:
            raise ValueError(f"{name} must be nonempty")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must contain only finite values")
        if np.any(array < a) or np.any(array > b):
            raise ValueError(f"{name} must lie within bounds [{a}, {b}]")
        arrays[name] = array

    y = arrays["y"]
    yhat = arrays["yhat"]
    yhat_unlabeled = arrays["yhat_unlabeled"]
    if y.shape != yhat.shape:
        raise ValueError("y and yhat must have the same length")

    imputed_mean = np.mean(yhat_unlabeled)  # assume no uncertainty in imputed mean
    rectifiers = y - yhat  # [n] in [a - b, b - a]

    rectifiers_scaled = (rectifiers - (a - b)) / (b - a) * 0.5  # [n] in [0, 1]
    cs_rectifier_scaled = np.asarray(
        cs_func(rectifiers_scaled, alpha), dtype=float
    )  # [n, 2] in [0, 1]
    if cs_rectifier_scaled.shape != (len(y), 2):
        raise ValueError(
            "cs_func must return a confidence sequence with shape (len(y), 2)"
        )
    if not np.all(np.isfinite(cs_rectifier_scaled)):
        raise ValueError("cs_func must return only finite confidence bounds")
    if np.any(cs_rectifier_scaled < 0.0) or np.any(cs_rectifier_scaled > 1.0):
        raise ValueError("cs_func must return confidence bounds within [0, 1]")
    cs_rectifier = cs_rectifier_scaled * (b - a) * 2 + (
        a - b
    )  # [n, 2] in [a - b, b - a]

    cs = cs_rectifier + imputed_mean  # [n, 2]

    return np.clip(cs, a, b)  # [n, 2]
