import numpy as np

from .precise import precise_co96

# https://github.com/bremen79/precise/

__all__ = ["cs_precise_co96"]


def cs_precise_co96(
    x: np.ndarray,  # [n]
    *,
    alpha: float = 0.1,
) -> np.ndarray:
    return np.stack(
        precise_co96(
            x,
            alpha,
        ),
        axis=-1,
    )
