from collections.abc import Iterable
from typing import Any, Dict, Optional, Sequence

import numpy as np


def summarize_empty_rates(result: str, rates: Iterable[float]) -> dict:
    values = np.asarray(list(rates), dtype=float)
    return {
        "result": result,
        "n_conditions": len(values),
        "max_empty_rate": float(values.max()),
        "mean_empty_rate": float(values.mean()),
    }


def _check_cs_array(cs: np.ndarray, n: int) -> Dict[str, Any]:
    if not isinstance(cs, np.ndarray):
        raise TypeError(f"cs must be np.ndarray, got {type(cs)}")
    if cs.shape != (n, 2):
        raise ValueError(f"cs must have shape (n,2)=({n},2), got {cs.shape}")

    lo = cs[:, 0]
    hi = cs[:, 1]

    out = {
        "has_nan": bool(np.isnan(cs).any()),
        "has_inf": bool(np.isinf(cs).any()),
        "lo_le_hi_all": bool(np.all(lo <= hi)),
    }

    return out


def summarize_cs(
    cs: np.ndarray,
    mu: float,
    checkpoints: Sequence[int],  # where to save width
) -> Dict[str, Any]:
    """
    Summaries for a confidence sequence represented as an (n,2) array.
    """
    n = cs.shape[0]

    chk = np.array(checkpoints, dtype=int)
    chk = chk[(chk >= 1) & (chk <= n)]
    if chk.size == 0:
        raise ValueError("No valid checkpoints inside [1,n].")

    lo = cs[:, 0]
    hi = cs[:, 1]
    empty = lo > hi
    width = np.where(empty, 0.0, hi - lo)

    # anytime coverage
    inside = (~empty) & (lo <= mu) & (mu <= hi)
    covers_all = bool(np.all(inside))
    first_miss_t = int(np.argmax(~inside) + 1) if not covers_all else None

    # checkpoint summaries
    idx = chk - 1
    width_chk = width[idx]
    inside_chk = inside[idx]
    empty_chk = empty[idx]
    nonempty_width = width[~empty]
    first_empty_t = int(np.argmax(empty) + 1) if np.any(empty) else None

    out: Dict[str, Any] = {
        "covers_all": covers_all,
        "first_miss_t": first_miss_t,
        "ever_empty": bool(np.any(empty)),
        "first_empty_t": first_empty_t,
        "final_empty": bool(empty[-1]),
        "final_width": float(width[-1]),
        "mean_width": float(np.mean(width)),
        "median_width": float(np.median(width)),
        "mean_width_nonempty": (
            float(np.mean(nonempty_width)) if nonempty_width.size else None
        ),
    }

    # store arrays as lists for easy parquet/csv
    out["checkpoints"] = chk.tolist()
    out["width_at_checkpoints"] = [float(w) for w in width_chk]
    out["lo_at_checkpoints"] = [float(v) for v in lo[idx]]
    out["hi_at_checkpoints"] = [float(v) for v in hi[idx]]
    out["inside_at_checkpoints"] = [bool(v) for v in inside_chk]
    out["empty_at_checkpoints"] = [bool(v) for v in empty_chk]

    # sanity checks
    out.update(_check_cs_array(cs, n))

    return out


def default_checkpoints(n: int, k: Optional[int] = None) -> list[int]:
    """
    Log-ish spaced checkpoints + n.
    """
    if k is None:
        return np.arange(1, n + 1).tolist()

    if n <= 1:
        return [1]

    # log-spaced unique ints
    grid = np.unique(np.geomspace(1, n, num=k).astype(int)).tolist()

    return grid
