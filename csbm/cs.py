from typing import Any, Callable, Literal, Optional, Tuple

import numpy as np

from .betting_strategies.oracle import (
    bs_oracle_agrapa,
    bs_oracle_bernoulli,
    bs_oracle_beta,
    bs_oracle_beta_mixture,
)
from .betting_strategies.utils import check_lam_star, validate_c_trunc, validate_x
from .utils import get_running_intersection

Construction = Literal["pointwise", "cellwise"]


def _validate_cs_inputs(x: np.ndarray, alpha: float, grid_size: int) -> np.ndarray:
    x = validate_x(x)

    alpha = float(alpha)
    if not np.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError("alpha must satisfy 0 < alpha < 1.")

    if not isinstance(grid_size, int) or grid_size < 4:
        raise ValueError("grid_size must be an integer at least 4.")

    return x


def _validate_construction(construction: Construction) -> Construction:
    if construction not in ("pointwise", "cellwise"):
        raise ValueError("construction must be either 'pointwise' or 'cellwise'.")
    return construction


def _m_grid(grid_size: int) -> tuple[float, np.ndarray]:
    step = 1 / grid_size
    return step, np.linspace(step, 1 - step, grid_size - 1)


def _mean_cells(grid_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    edges = np.linspace(0.0, 1.0, grid_size + 1)
    left = edges[:-1]
    right = edges[1:]
    mid = 0.5 * (left + right)
    return left, right, mid


def _cell_lambda_bounds(
    left: np.ndarray,
    right: np.ndarray,
    c_trunc: Optional[float],
) -> tuple[np.ndarray, np.ndarray]:
    c_trunc = validate_c_trunc(c_trunc, allow_none=True)
    scale = 1.0 if c_trunc is None else c_trunc

    lam_l = -scale / (1.0 - left)
    lam_u = scale / right

    if c_trunc is None or c_trunc == 1.0:
        lam_l = np.nextafter(lam_l, 0.0)
        lam_u = np.nextafter(lam_u, 0.0)

    return lam_l, lam_u


def _cs_from_lam_star(
    x: np.ndarray,
    lam_star: np.ndarray,
    m_grid: np.ndarray,
    step: float,
    *,
    alpha: float,
    running_intersection: bool,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    increments = lam_star * (x[:, None] - m_grid)
    if np.any(1.0 + increments <= 0.0):
        raise ValueError("betting strategy produced invalid log increments.")

    eprocess = np.cumsum(np.log1p(increments), axis=0)
    if not np.all(np.isfinite(eprocess)):
        raise ValueError("betting strategy produced non-finite e-process values.")

    in_region = eprocess <= -np.log(alpha)
    # [1, 0] is the canonical finite representation of an empty subset of [0, 1].
    cs = np.tile(np.array([1.0, 0.0]), (len(x), 1))
    for j in range(in_region.shape[0]):
        cs_ = m_grid[in_region[j]]

        if cs_.size > 0:
            cs[j, 0] = np.maximum(0.0, cs_[0] - step)
            cs[j, 1] = np.minimum(1.0, cs_[-1] + step)

    if not np.all(np.isfinite(cs)) or np.any((cs < 0.0) | (cs > 1.0)):
        raise ValueError("confidence sequence construction produced invalid bounds.")

    raw_in_region = in_region
    if running_intersection:
        cs = get_running_intersection(cs)

    if not np.all(np.isfinite(cs)):
        raise ValueError("confidence sequence construction produced invalid bounds.")

    if not return_diagnostics:
        return cs

    exact_in_region = (
        np.logical_and.accumulate(raw_in_region, axis=0)
        if running_intersection
        else raw_in_region
    )
    accepted_count = exact_in_region.sum(axis=1)
    component_count = exact_in_region[:, 0].astype(int) + np.sum(
        exact_in_region[:, 1:] & ~exact_in_region[:, :-1], axis=1
    )
    disconnected = component_count > 1
    exact_empty = accepted_count == 0
    hull_empty = cs[:, 0] > cs[:, 1]
    hull_width = np.where(hull_empty, 0.0, cs[:, 1] - cs[:, 0])
    grid_measure = accepted_count * step
    first_disconnected = np.flatnonzero(disconnected)
    diagnostics: dict[str, Any] = {
        "pointwise_mask_shape": [int(v) for v in raw_in_region.shape],
        "pointwise_mask_bitorder": "little",
        "pointwise_acceptance_mask_packed": np.packbits(
            raw_in_region, bitorder="little"
        ).tobytes(),
        "pointwise_running_acceptance_mask_packed": np.packbits(
            exact_in_region, bitorder="little"
        ).tobytes(),
        "exact_grid_accepted_count_by_time": accepted_count.astype(int).tolist(),
        "exact_grid_accepted_fraction_by_time": (accepted_count * step)
        .astype(float)
        .tolist(),
        "exact_grid_measure_by_time": grid_measure.astype(float).tolist(),
        "exact_grid_component_count_by_time": component_count.astype(int).tolist(),
        "exact_grid_disconnected_by_time": disconnected.astype(bool).tolist(),
        "exact_grid_empty_by_time": exact_empty.astype(bool).tolist(),
        "hull_width_by_time": hull_width.astype(float).tolist(),
        "hull_minus_grid_measure_by_time": np.maximum(
            hull_width - grid_measure, 0.0
        ).tolist(),
        "ever_disconnected": bool(np.any(disconnected)),
        "first_disconnected_t": (
            int(first_disconnected[0] + 1) if first_disconnected.size else None
        ),
        "final_disconnected": bool(disconnected[-1]),
    }
    return cs, diagnostics


def _cs_from_cell_lam_star(
    x: np.ndarray,
    lam_star: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    *,
    alpha: float,
    running_intersection: bool,
) -> np.ndarray:
    left_increments = lam_star * (x[:, None] - left)
    right_increments = lam_star * (x[:, None] - right)
    if np.any(1.0 + left_increments < 0.0) or np.any(1.0 + right_increments < 0.0):
        raise ValueError("betting strategy produced invalid log increments.")

    left_eprocess = np.cumsum(np.log1p(left_increments), axis=0)
    right_eprocess = np.cumsum(np.log1p(right_increments), axis=0)
    if not np.all(np.isfinite(left_eprocess)) or not np.all(
        np.isfinite(right_eprocess)
    ):
        raise ValueError("betting strategy produced non-finite e-process values.")

    in_region = np.minimum(left_eprocess, right_eprocess) <= -np.log(alpha)
    cs = np.tile(np.array([1.0, 0.0]), (len(x), 1))
    for j in range(in_region.shape[0]):
        accepted = np.flatnonzero(in_region[j])

        if accepted.size > 0:
            cs[j, 0] = left[accepted[0]]
            cs[j, 1] = right[accepted[-1]]

    if not np.all(np.isfinite(cs)) or np.any((cs < 0.0) | (cs > 1.0)):
        raise ValueError("confidence sequence construction produced invalid bounds.")

    if running_intersection:
        cs = get_running_intersection(cs)

    if not np.all(np.isfinite(cs)):
        raise ValueError("confidence sequence construction produced invalid bounds.")

    return cs


def _clip_to_cell_bounds(
    lam_star: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    c_trunc: Optional[float],
) -> np.ndarray:
    lam_l, lam_u = _cell_lambda_bounds(left, right, c_trunc)
    return np.clip(lam_star, lam_l, lam_u)


def cs_lambda(
    x: np.ndarray,  # [n]
    bs_func: Callable,
    *,
    alpha: float = 0.1,
    grid_size: int = 1000,
    running_intersection: bool = True,
    c_trunc: Optional[float] = None,
    construction: Construction = "pointwise",
    return_diagnostics: bool = False,
    **bs_kwargs: Any,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """
    Constructs a time-uniform confidence sequence for the mean of a bounded given a
    betting strategy.
    """
    x = _validate_cs_inputs(x, alpha, grid_size)
    validate_c_trunc(c_trunc, allow_none=True)
    construction = _validate_construction(construction)
    n = len(x)

    if construction == "cellwise":
        if return_diagnostics:
            raise ValueError("pointwise diagnostics require pointwise construction.")
        left, right, m_grid = _mean_cells(grid_size)
    else:
        step, m_grid = _m_grid(grid_size)

    lam_star = bs_func(
        m_grid,
        x,
        c_trunc=c_trunc,
        **bs_kwargs,
    )  # [n, grid_size]
    lam_star = check_lam_star(lam_star, n=n, m_grid=m_grid, c_trunc=c_trunc)

    if construction == "cellwise":
        lam_star = _clip_to_cell_bounds(lam_star, left, right, c_trunc)
        return _cs_from_cell_lam_star(
            x,
            lam_star,
            left,
            right,
            alpha=alpha,
            running_intersection=running_intersection,
        )

    return _cs_from_lam_star(
        x,
        lam_star,
        m_grid,
        step,
        alpha=alpha,
        running_intersection=running_intersection,
        return_diagnostics=return_diagnostics,
    )


def cs_oracle_bernoulli(
    x: np.ndarray,  # [n]
    *,
    oracle_arg: float,
    alpha: float = 0.1,
    c_trunc: Optional[float] = None,
    grid_size: int = 1000,
    running_intersection: bool = True,
    construction: Construction = "pointwise",
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """ """
    x = _validate_cs_inputs(x, alpha, grid_size)
    validate_c_trunc(c_trunc, allow_none=True)
    construction = _validate_construction(construction)
    if not np.isfinite(oracle_arg) or not (0.0 < oracle_arg < 1.0):
        raise ValueError("oracle_arg must satisfy 0 < oracle_arg < 1.")
    n = len(x)

    if construction == "cellwise":
        if return_diagnostics:
            raise ValueError("pointwise diagnostics require pointwise construction.")
        left, right, m_grid = _mean_cells(grid_size)
    else:
        step, m_grid = _m_grid(grid_size)

    lam_star = bs_oracle_bernoulli(
        m_grid,
        oracle_arg=oracle_arg,
        c_trunc=c_trunc,
    )
    lam_star = check_lam_star(
        lam_star, n=n, m_grid=m_grid, c_trunc=c_trunc, allow_time_constant=True
    )

    if construction == "cellwise":
        lam_star = _clip_to_cell_bounds(lam_star, left, right, c_trunc=c_trunc)
        return _cs_from_cell_lam_star(
            x,
            lam_star,
            left,
            right,
            alpha=alpha,
            running_intersection=running_intersection,
        )

    return _cs_from_lam_star(
        x,
        lam_star,
        m_grid,
        step,
        alpha=alpha,
        running_intersection=running_intersection,
        return_diagnostics=return_diagnostics,
    )


def cs_oracle_beta(
    x: np.ndarray,  # [n]
    *,
    oracle_args: Tuple[float, float],
    alpha: float = 0.1,
    c_trunc: Optional[float] = None,
    grid_size: int = 1000,
    running_intersection: bool = True,
    construction: Construction = "pointwise",
    use_quadrature: bool = False,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """
    Constructs a time-uniform confidence sequence for the mean of a bounded
    random variable, assuming oracle knowledge of the data-generating distribution.

    This function assumes the data is drawn from a Beta(a, b) distribution,
    where `a` and `b` are provided via `oracle_args`.

    Args:
        x: A numpy array of observations, where each element is in [0, 1].
        oracle_args: A tuple (a, b) of the shape parameters of the true
            Beta distribution generating the data.
        alpha: The desired significance level for the confidence sequence.
        grid_size: The number of points in the grid for the mean parameter `m`.
        return_interval: If True, returns a numpy array of shape (n, 2)
            representing the lower and upper bounds of the confidence intervals.
            If False, returns a list of tuples.
        use_quadrature: If True, use numerical quadrature to compute the
            gradient. Otherwise, use the closed-form solution.
    """
    x = _validate_cs_inputs(x, alpha, grid_size)
    validate_c_trunc(c_trunc, allow_none=True)
    construction = _validate_construction(construction)
    n = len(x)

    if construction == "cellwise":
        if return_diagnostics:
            raise ValueError("pointwise diagnostics require pointwise construction.")
        left, right, m_grid = _mean_cells(grid_size)
    else:
        step, m_grid = _m_grid(grid_size)

    lam_star = bs_oracle_beta(
        m_grid,
        oracle_args=oracle_args,
        c_trunc=c_trunc,
        use_quadrature=use_quadrature,
    )
    lam_star = check_lam_star(
        lam_star, n=n, m_grid=m_grid, c_trunc=c_trunc, allow_time_constant=True
    )

    if construction == "cellwise":
        lam_star = _clip_to_cell_bounds(lam_star, left, right, c_trunc)
        return _cs_from_cell_lam_star(
            x,
            lam_star,
            left,
            right,
            alpha=alpha,
            running_intersection=running_intersection,
        )

    return _cs_from_lam_star(
        x,
        lam_star,
        m_grid,
        step,
        alpha=alpha,
        running_intersection=running_intersection,
        return_diagnostics=return_diagnostics,
    )


def cs_oracle_beta_mixture(
    x: np.ndarray,  # [n]
    *,
    oracle_args: Tuple[float, ...],
    alpha: float = 0.1,
    c_trunc: Optional[float] = None,
    grid_size: int = 1000,
    running_intersection: bool = True,
    construction: Construction = "pointwise",
    use_quadrature: bool = False,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    x = _validate_cs_inputs(x, alpha, grid_size)
    validate_c_trunc(c_trunc, allow_none=True)
    construction = _validate_construction(construction)
    n = len(x)

    if construction == "cellwise":
        if return_diagnostics:
            raise ValueError("pointwise diagnostics require pointwise construction.")
        left, right, m_grid = _mean_cells(grid_size)
    else:
        step, m_grid = _m_grid(grid_size)

    lam_star = bs_oracle_beta_mixture(
        m_grid,
        oracle_args=oracle_args,
        c_trunc=c_trunc,
        use_quadrature=use_quadrature,
    )
    lam_star = check_lam_star(
        lam_star, n=n, m_grid=m_grid, c_trunc=c_trunc, allow_time_constant=True
    )

    if construction == "cellwise":
        lam_star = _clip_to_cell_bounds(lam_star, left, right, c_trunc)
        return _cs_from_cell_lam_star(
            x,
            lam_star,
            left,
            right,
            alpha=alpha,
            running_intersection=running_intersection,
        )

    return _cs_from_lam_star(
        x,
        lam_star,
        m_grid,
        step,
        alpha=alpha,
        running_intersection=running_intersection,
        return_diagnostics=return_diagnostics,
    )


def cs_oracle_agrapa(
    x: np.ndarray,  # [n]
    *,
    mean: float,
    variance,
    alpha: float = 0.1,
    c_trunc: Optional[float] = None,
    grid_size: int = 1000,
    running_intersection: bool = True,
    construction: Construction = "pointwise",
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """ """
    x = _validate_cs_inputs(x, alpha, grid_size)
    construction = _validate_construction(construction)
    n = len(x)

    if construction == "cellwise":
        if return_diagnostics:
            raise ValueError("pointwise diagnostics require pointwise construction.")
        left, right, m_grid = _mean_cells(grid_size)
    else:
        step, m_grid = _m_grid(grid_size)

    lam_star = bs_oracle_agrapa(
        m_grid,
        mean=mean,
        variance=variance,
        c_trunc=c_trunc,
    )
    lam_star = check_lam_star(
        lam_star, n=n, m_grid=m_grid, c_trunc=c_trunc, allow_time_constant=True
    )

    if construction == "cellwise":
        lam_star = _clip_to_cell_bounds(lam_star, left, right, c_trunc=c_trunc)
        return _cs_from_cell_lam_star(
            x,
            lam_star,
            left,
            right,
            alpha=alpha,
            running_intersection=running_intersection,
        )

    return _cs_from_lam_star(
        x,
        lam_star,
        m_grid,
        step,
        alpha=alpha,
        running_intersection=running_intersection,
        return_diagnostics=return_diagnostics,
    )
