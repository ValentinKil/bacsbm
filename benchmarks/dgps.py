from dataclasses import dataclass
from typing import Any, Callable, Dict

import numpy as np


@dataclass(frozen=True)
class DGPResult:
    x: np.ndarray  # observed data [n]
    mu: float  # true mean []
    meta: Dict[str, Any]  # metadata


def bernoulli(rng: np.random.Generator, n: int, p: float) -> DGPResult:
    x = rng.binomial(1, p, size=n).astype(float)
    mu = float(p)
    return DGPResult(x=x, mu=mu, meta={"dgp": "bernoulli", "p": mu})


def beta(rng: np.random.Generator, n: int, a: float, b: float) -> DGPResult:
    x = rng.beta(a, b, size=n).astype(float)
    mu = float(a / (a + b))
    return DGPResult(x=x, mu=mu, meta={"dgp": "beta", "a": float(a), "b": float(b)})


def beta_mixture(
    rng: np.random.Generator,
    n: int,
    w: float = 0.25,
    a1: float = 5.0,
    b1: float = 15.0,
    a2: float = 15.0,
    b2: float = 5.0,
) -> DGPResult:
    z = rng.binomial(1, w, size=n).astype(bool)

    x = np.empty(n, dtype=float)

    n1 = int(z.sum())
    if n1 > 0:
        x[z] = rng.beta(a1, b1, size=n1)

    n2 = n - n1
    if n2 > 0:
        x[~z] = rng.beta(a2, b2, size=n2)

    mu1 = a1 / (a1 + b1)
    mu2 = a2 / (a2 + b2)
    mu = float(w * mu1 + (1.0 - w) * mu2)

    return DGPResult(
        x=x,
        mu=mu,
        meta={
            "dgp": "beta_mixture",
            "w": float(w),
            "a1": float(a1),
            "b1": float(b1),
            "a2": float(a2),
            "b2": float(b2),
        },
    )


DGP_REGISTRY: Dict[str, Callable[..., DGPResult]] = {
    "bernoulli": bernoulli,
    "beta": beta,
    "beta_mixture": beta_mixture,
}
