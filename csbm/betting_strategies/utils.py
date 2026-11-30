from typing import Optional

import numpy as np


def validate_x(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("x must be a one-dimensional array.")
    if x.size == 0:
        raise ValueError("x must contain at least one observation.")
    if not np.all(np.isfinite(x)):
        raise ValueError("x must contain only finite values.")
    if np.any((x < 0.0) | (x > 1.0)):
        raise ValueError("x must contain only values in [0, 1].")
    return x


def validate_m_grid(m_grid: np.ndarray) -> np.ndarray:
    m_grid = np.asarray(m_grid, dtype=float)
    if m_grid.ndim != 1:
        raise ValueError("m_grid must be a one-dimensional array.")
    if m_grid.size < 3:
        raise ValueError("m_grid must contain at least three points.")
    if not np.all(np.isfinite(m_grid)):
        raise ValueError("m_grid must contain only finite values.")
    if np.any((m_grid <= 0.0) | (m_grid >= 1.0)):
        raise ValueError("m_grid values must be strictly between 0 and 1.")
    if np.any(np.diff(m_grid) <= 0.0):
        raise ValueError("m_grid must be strictly increasing.")
    return m_grid


def validate_c_trunc(
    c_trunc: Optional[float],
    *,
    default: float = 1.0 - 1e-6,
    allow_none: bool = False,
    allow_one: bool = True,
) -> Optional[float]:
    if c_trunc is None:
        return None if allow_none else default

    c_trunc = float(c_trunc)
    if not np.isfinite(c_trunc):
        raise ValueError("c_trunc must be finite.")

    upper_ok = c_trunc <= 1.0 if allow_one else c_trunc < 1.0
    if not (0.0 < c_trunc and upper_ok):
        upper = "<= 1" if allow_one else "< 1"
        raise ValueError(f"c_trunc must satisfy 0 < c_trunc {upper}.")

    return c_trunc


def lambda_bounds(
    m_grid: np.ndarray,
    c_trunc: Optional[float],
    *,
    default: float = 1.0 - 1e-6,
    allow_none_untruncated: bool = False,
    allow_one: bool = True,
) -> tuple[np.ndarray, np.ndarray, Optional[float]]:
    c_trunc = validate_c_trunc(
        c_trunc,
        default=default,
        allow_none=allow_none_untruncated,
        allow_one=allow_one,
    )

    lam_l = -1.0 / (1.0 - m_grid)
    lam_u = 1.0 / m_grid

    if c_trunc is None or c_trunc == 1.0:
        lam_l = np.nextafter(lam_l, 0.0)
        lam_u = np.nextafter(lam_u, 0.0)
    else:
        lam_l = c_trunc * lam_l
        lam_u = c_trunc * lam_u

    return lam_l, lam_u, c_trunc


def check_lam_star(
    lam_star: np.ndarray,
    *,
    n: int,
    m_grid: np.ndarray,
    c_trunc: Optional[float],
    allow_time_constant: bool = False,
) -> np.ndarray:
    lam_star = np.asarray(lam_star, dtype=float)
    expected_shape = (n, m_grid.size)
    if allow_time_constant and lam_star.shape == (m_grid.size,):
        lam_star = np.broadcast_to(lam_star, expected_shape)
    elif lam_star.shape != expected_shape:
        raise ValueError(
            "betting strategy returned lam_star with shape "
            f"{lam_star.shape}; expected {expected_shape}."
        )

    if not np.all(np.isfinite(lam_star)):
        raise ValueError("betting strategy returned non-finite lambda values.")

    lam_l, lam_u, _ = lambda_bounds(
        m_grid,
        c_trunc,
        allow_none_untruncated=c_trunc is None,
    )
    tol = 1e-12
    if np.any(lam_star < lam_l - tol) or np.any(lam_star > lam_u + tol):
        raise ValueError(
            "betting strategy returned lambda values outside the betting domain."
        )

    return np.asarray(lam_star, dtype=float)


def finalize_lam_star(
    lam_star: np.ndarray,
    *,
    n: int,
    m_grid: np.ndarray,
    c_trunc: Optional[float],
    strategy_name: str,
    allow_time_constant: bool = False,
    allow_none_untruncated: bool = False,
    allow_one: bool = True,
) -> np.ndarray:
    lam_star = np.asarray(lam_star, dtype=float)
    expected_shape = (n, m_grid.size)
    if allow_time_constant and lam_star.shape == (m_grid.size,):
        lam_star = np.broadcast_to(lam_star, expected_shape)
    elif lam_star.shape != expected_shape:
        raise ValueError(
            f"{strategy_name} returned lam_star with shape "
            f"{lam_star.shape}; expected {expected_shape}."
        )

    if not np.all(np.isfinite(lam_star)):
        raise ValueError(f"{strategy_name} returned non-finite lambda values.")

    lam_l, lam_u, _ = lambda_bounds(
        m_grid,
        c_trunc,
        allow_none_untruncated=allow_none_untruncated,
        allow_one=allow_one,
    )
    tol = 1e-12
    if np.any(lam_star < lam_l - tol) or np.any(lam_star > lam_u + tol):
        raise ValueError(
            f"{strategy_name} returned lambda values outside the betting domain."
        )

    return np.array(lam_star, dtype=float, copy=True)


def root_or_boundary_fallback(
    res,
    grad_l: np.ndarray,
    grad_u: np.ndarray,
    lam_l: np.ndarray,
    lam_u: np.ndarray,
    *,
    strategy_name: str,
) -> np.ndarray:
    success = np.asarray(res.success, dtype=bool)
    roots = np.asarray(res.x, dtype=float)
    grad_l = np.asarray(grad_l, dtype=float)
    grad_u = np.asarray(grad_u, dtype=float)
    lam_l = np.asarray(lam_l, dtype=float)
    lam_u = np.asarray(lam_u, dtype=float)

    if roots.shape != success.shape or grad_l.shape != success.shape:
        raise ValueError(f"{strategy_name} root solver returned inconsistent shapes.")
    if (
        grad_u.shape != success.shape
        or lam_l.shape != success.shape
        or lam_u.shape != success.shape
    ):
        raise ValueError(
            f"{strategy_name} root fallback inputs have inconsistent shapes."
        )

    lam = np.empty_like(roots, dtype=float)
    if np.any(success):
        if not np.all(np.isfinite(roots[success])):
            raise ValueError(f"{strategy_name} root solver returned non-finite roots.")
        lam[success] = roots[success]

    failed = ~success
    if np.any(failed):
        if not np.all(np.isfinite(grad_l[failed])) or not np.all(
            np.isfinite(grad_u[failed])
        ):
            raise ValueError(
                f"{strategy_name} root solver failed "
                "with non-finite boundary gradients."
            )
        lam[failed] = np.where(grad_l[failed] > 0.0, lam_u[failed], lam_l[failed])

    tol = 1e-12
    if not np.all(np.isfinite(lam)):
        raise ValueError(f"{strategy_name} root fallback produced non-finite lambdas.")
    if np.any(lam < lam_l - tol) or np.any(lam > lam_u + tol):
        raise ValueError(
            f"{strategy_name} root fallback produced out-of-domain lambdas."
        )

    return lam
