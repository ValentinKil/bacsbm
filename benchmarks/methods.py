import random
from dataclasses import dataclass
from typing import Any, Callable, Dict

import numpy as np


@dataclass(frozen=True)
class MethodOutput:
    cs: np.ndarray
    meta: Dict[str, Any]


class TempSeed:
    """
    Best-effort temporary seeding for code that uses numpy global RNG / python random.
    """

    def __init__(self, seed: int):
        self.seed = int(seed)
        self._np_state = None
        self._py_state = None

    def __enter__(self):
        self._np_state = np.random.get_state()
        self._py_state = random.getstate()
        np.random.seed(self.seed)
        random.seed(self.seed)

    def __exit__(self, exc_type, exc, tb):
        if self._np_state is not None:
            np.random.set_state(self._np_state)
        if self._py_state is not None:
            random.setstate(self._py_state)
        return False


def _default_seed(rng: np.random.Generator) -> int:
    return int(rng.integers(0, 2**31 - 1))  # safe for np.random.seed


def _method_seed(cfg: Dict[str, Any], rng: np.random.Generator) -> int:
    if "seed_method" in cfg:
        return int(cfg["seed_method"])
    return _default_seed(rng)


def _call_cs_lambda(
    x: np.ndarray,
    alpha: float,
    bs_func: Callable[..., Any],
    cfg: Dict[str, Any],
    *,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, Dict[str, Any]]:
    """
    Calls cs_lambda with standardized cfg.
    """
    from csbm.cs import cs_lambda

    kwargs = dict(
        bs_func=bs_func,
        alpha=alpha,
        grid_size=cfg.get("grid_size", 500),
        running_intersection=cfg.get("running_intersection", True),
        c_trunc=cfg.get("c_trunc", 0.95),
        construction=cfg.get("construction", "pointwise"),
        verbose=cfg.get("verbose", False),
    )

    # other method-specific kwargs
    passthrough_keys = [
        "x_clip_eps",
        "prior",
        "alpha_prior",
        "num_particles",
        "len_chain",
        "num_samples",
        "regulariser",
        "tau_n_const",
        "tau_n_func",
    ]
    for k in passthrough_keys:
        if k in cfg:
            kwargs[k] = cfg[k]

    result = cs_lambda(x, return_diagnostics=return_diagnostics, **kwargs)
    if return_diagnostics:
        cs, diagnostics = result
        return np.asarray(cs, dtype=float), dict(diagnostics)
    return np.asarray(result, dtype=float)


def _lambda_output(
    result: np.ndarray | tuple[np.ndarray, Dict[str, Any]],
    *,
    seed_method: int | None = None,
) -> MethodOutput:
    if isinstance(result, tuple):
        cs, diagnostics = result
    else:
        cs, diagnostics = result, {}
    meta: Dict[str, Any] = dict(diagnostics)
    if seed_method is not None:
        meta["seed_method"] = seed_method
    return MethodOutput(cs=np.asarray(cs, dtype=float), meta=meta)


def empirical(
    x: np.ndarray,
    alpha: float,
    cfg: Dict[str, Any],
    rng_method: np.random.Generator,
) -> MethodOutput:
    from csbm.betting_strategies.empirical import bs_empirical

    seed_method = _method_seed(cfg, rng_method)
    with TempSeed(seed_method):
        result = _call_cs_lambda(
            x,
            alpha,
            bs_empirical,
            cfg,
            return_diagnostics=cfg.get("audit_pointwise", False),
        )
    return _lambda_output(result, seed_method=seed_method)


def param_smc(
    x: np.ndarray,
    alpha: float,
    cfg: Dict[str, Any],
    rng_method: np.random.Generator,
) -> MethodOutput:
    from csbm.betting_strategies.parametric.beta_smc import bs_param_bayes_smc

    seed_method = _method_seed(cfg, rng_method)
    with TempSeed(seed_method):
        result = _call_cs_lambda(
            x,
            alpha,
            bs_param_bayes_smc,
            cfg,
            return_diagnostics=cfg.get("audit_pointwise", False),
        )
    return _lambda_output(result, seed_method=seed_method)


def betel(
    x: np.ndarray,
    alpha: float,
    cfg: Dict[str, Any],
    rng_method: np.random.Generator,
) -> MethodOutput:
    from csbm.betting_strategies.etel import bs_betel

    seed_method = _method_seed(cfg, rng_method)
    with TempSeed(seed_method):
        result = _call_cs_lambda(
            x,
            alpha,
            bs_betel,
            cfg,
            return_diagnostics=cfg.get("audit_pointwise", False),
        )
    return _lambda_output(result, seed_method=seed_method)


def retel(
    x: np.ndarray,
    alpha: float,
    cfg: Dict[str, Any],
    rng_method: np.random.Generator,
) -> MethodOutput:
    from csbm.betting_strategies.etel import bs_retel

    seed_method = _method_seed(cfg, rng_method)
    with TempSeed(seed_method):
        result = _call_cs_lambda(
            x,
            alpha,
            bs_retel,
            cfg,
            return_diagnostics=cfg.get("audit_pointwise", False),
        )
    return _lambda_output(result, seed_method=seed_method)


def dirichlet_smc(
    x: np.ndarray,
    alpha: float,
    cfg: Dict[str, Any],
    rng_method: np.random.Generator,
) -> MethodOutput:
    from csbm.betting_strategies.dirichlet.dirichlet_smc import bs_dirichlet_smc

    seed_method = _method_seed(cfg, rng_method)
    with TempSeed(seed_method):
        result = _call_cs_lambda(
            x,
            alpha,
            bs_dirichlet_smc,
            cfg,
            return_diagnostics=cfg.get("audit_pointwise", False),
        )
    return _lambda_output(result, seed_method=seed_method)


def universal_portfolio(
    x: np.ndarray,
    alpha: float,
    cfg: Dict[str, Any],
    rng_method: np.random.Generator,
) -> MethodOutput:
    from baselines.universal_portfolio import cs_universal_portfolio

    seed_method = _method_seed(cfg, rng_method)
    with TempSeed(seed_method):
        cs = cs_universal_portfolio(
            x,
            alpha=alpha,
            grid_size=cfg.get("grid_size", 500),
            running_intersection=cfg.get("running_intersection", True),
            k=cfg.get("k", None),
            prior_a=cfg.get("prior_a", 0.5),
            prior_b=cfg.get("prior_b", 0.5),
            c_trunc=cfg.get("c_trunc", None),
            inversion=cfg.get("inversion", "grid"),
            root_tol=cfg.get("root_tol", 1e-10),
            verbose=cfg.get("verbose", False),
        )
    return MethodOutput(cs=np.asarray(cs, float), meta={"seed_method": seed_method})


def precise_co96(
    x: np.ndarray,
    alpha: float,
    cfg: Dict[str, Any],
    rng_method: np.random.Generator,
) -> MethodOutput:
    from baselines.orabona2023tight import cs_precise_co96

    cs = cs_precise_co96(x, alpha=alpha)
    return MethodOutput(cs=np.asarray(cs, float), meta={})


def hedged_kelly(
    x: np.ndarray,
    alpha: float,
    cfg: Dict[str, Any],
    rng_method: np.random.Generator,
) -> MethodOutput:
    from baselines.waudby2024estimating import cs_hedged_kelly

    seed_method = _method_seed(cfg, rng_method)
    with TempSeed(seed_method):
        cs = cs_hedged_kelly(
            x,
            alpha=alpha,
            grid_size=cfg.get("grid_size", 500),
            theta=cfg.get("theta", 0.5),
            c_trunc=cfg.get("c_trunc", 0.5),
            prior_mean=cfg.get("prior_mean", 0.5),
            prior_variance=cfg.get("prior_variance", 0.25),
            running_intersection=cfg.get("running_intersection", True),
            parallel=cfg.get("parallel", False),
        )
    return MethodOutput(cs=np.asarray(cs, float), meta={"seed_method": seed_method})


def oracle_beta(
    x: np.ndarray,
    alpha: float,
    cfg: Dict[str, Any],
    rng_method: np.random.Generator,
) -> MethodOutput:
    from csbm.cs import cs_oracle_beta

    a = float(cfg["a"])
    b = float(cfg["b"])
    result = cs_oracle_beta(
        x,
        oracle_args=(a, b),
        alpha=alpha,
        c_trunc=cfg.get("c_trunc", 0.95),
        grid_size=cfg.get("grid_size", 500),
        running_intersection=cfg.get("running_intersection", True),
        construction=cfg.get("construction", "pointwise"),
        use_quadrature=cfg.get("use_quadrature", True),
        return_diagnostics=cfg.get("audit_pointwise", False),
    )
    return _lambda_output(result)


def oracle_beta_mixture(
    x: np.ndarray,
    alpha: float,
    cfg: Dict[str, Any],
    rng_method: np.random.Generator,
) -> MethodOutput:
    from csbm.cs import cs_oracle_beta_mixture

    a1 = float(cfg["a1"])
    b1 = float(cfg["b1"])
    a2 = float(cfg["a2"])
    b2 = float(cfg["b2"])
    w1 = float(cfg["w1"])
    w2 = float(cfg["w2"])
    result = cs_oracle_beta_mixture(
        x,
        oracle_args=(a1, b1, a2, b2, w1, w2),
        alpha=alpha,
        c_trunc=cfg.get("c_trunc", 0.95),
        grid_size=cfg.get("grid_size", 500),
        running_intersection=cfg.get("running_intersection", True),
        construction=cfg.get("construction", "pointwise"),
        use_quadrature=cfg.get("use_quadrature", True),
        return_diagnostics=cfg.get("audit_pointwise", False),
    )
    return _lambda_output(result)


def oracle_bernoulli(
    x: np.ndarray,
    alpha: float,
    cfg: Dict[str, Any],
    rng_method: np.random.Generator,
) -> MethodOutput:
    from csbm.cs import cs_oracle_bernoulli

    p = float(cfg["p"])
    result = cs_oracle_bernoulli(
        x,
        oracle_arg=p,
        alpha=alpha,
        c_trunc=cfg.get("c_trunc", None),
        grid_size=cfg.get("grid_size", 500),
        running_intersection=cfg.get("running_intersection", True),
        construction=cfg.get("construction", "pointwise"),
        return_diagnostics=cfg.get("audit_pointwise", False),
    )
    return _lambda_output(result)


METHOD_REGISTRY: Dict[
    str,
    Callable[[np.ndarray, float, Dict[str, Any], np.random.Generator], MethodOutput],
] = {
    "empirical": empirical,
    "param_smc": param_smc,
    "dirichlet_smc": dirichlet_smc,
    "betel": betel,
    "retel": retel,
    "universal_portfolio": universal_portfolio,
    "precise_co96": precise_co96,
    "hedged_kelly": hedged_kelly,
    "oracle_beta": oracle_beta,
    "oracle_beta_mixture": oracle_beta_mixture,
    "oracle_bernoulli": oracle_bernoulli,
}
