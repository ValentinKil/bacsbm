import numpy as np
from tqdm.auto import tqdm


def maybe_tqdm(iterable, use_tqdm: bool):
    return tqdm(iterable) if use_tqdm else iterable


def get_running_intersection(
    cs: np.ndarray,  # [n, 2]
) -> np.ndarray:
    cs = np.asarray(cs, dtype=float)
    if cs.ndim != 2 or cs.shape[1] != 2:
        raise ValueError("cs must have shape (n, 2).")
    if not np.all(np.isfinite(cs)):
        raise ValueError("cs must contain only finite values.")
    if np.any((cs < 0.0) | (cs > 1.0)):
        raise ValueError("cs bounds must lie in [0, 1].")

    cs[:, 0] = np.maximum.accumulate(cs[:, 0])
    cs[:, 1] = np.minimum.accumulate(cs[:, 1])

    return cs
