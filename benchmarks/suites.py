import hashlib
from typing import Any, Dict, List

SCENARIO_SEED_IDS = {
    "bernoulli_p0.1": 101,
    "bernoulli_p0.5": 102,
    "beta_a1.0_b1.0": 201,
    "beta_a10.0_b30.0": 202,
    "beta_a0.5_b0.5": 203,
    "beta_mixture_default": 301,
}

PAPER_VARIANTS = {
    "empirical",
    "empirical_default",
    "hedged_kelly",
    "hedged_kelly_default",
    "universal_portfolio",
    "precise_co96",
    "param_smc_good",
    *(
        f"{method}_{prior}"
        for method in ("dirichlet_smc", "betel", "retel")
        for prior in ("good", "bad", "noninf")
    ),
}


def stable_method_seed_id(name: str) -> int:
    """Stable, order-independent uint32 identifier for a method variant."""
    return int.from_bytes(
        hashlib.blake2s(name.encode("utf-8"), digest_size=4, person=b"csbmv1").digest(),
        "little",
    )


def _prior_spec(
    m_a: float,
    m_b: float,
    k_a: float | None = None,
    k_b: float | None = None,
) -> Dict[str, Any]:
    spec: Dict[str, Any] = {"m": {"distribution": "beta", "a": m_a, "b": m_b}}
    if k_a is not None and k_b is not None:
        spec["k"] = {"distribution": "gamma", "a": k_a, "b": k_b}
    return spec


def default_suite() -> List[Dict[str, Any]]:
    """
    Standard benchmark suite: Bernoulli, Beta, and Beta-mixture.
    """
    import scipy.stats as stats
    from particles import distributions as dists

    suite: List[Dict[str, Any]] = []

    # Data
    n = 1000

    # CS
    alpha = 0.1
    running_intersection = True

    # Methods
    c_trunc = 0.95
    grid_size = 500
    num_particles = 20
    len_chain = 50
    alpha_prior = 50.0
    num_samples = num_particles * len_chain
    tau_n_const = 1.0
    tau_n_func = lambda t: 1.0

    def cellwise_variant(variant: Dict[str, Any], group: str) -> Dict[str, Any]:
        cfg = dict(variant.get("cfg", {}))
        cfg["construction"] = "cellwise"
        return {
            **variant,
            "name": f"{variant['name']}_cellwise",
            "cfg": cfg,
            "group": group,
        }

    def interval_up_variant(variant: Dict[str, Any]) -> Dict[str, Any]:
        cfg = dict(variant.get("cfg", {}))
        cfg.update(
            {
                "c_trunc": 1.0,
                "inversion": "interval",
                "prior_a": cfg.get("prior_a", 0.5),
                "prior_b": cfg.get("prior_b", 0.5),
                "root_tol": 1e-10,
            }
        )
        return {
            **variant,
            "name": f"{variant['name']}_interval",
            "cfg": cfg,
            "seed_pairing_key": variant["name"],
        }

    # Default variants
    default_variants = [
        {
            "name": "empirical",
            "method": "empirical",
            "cfg": {
                "grid_size": grid_size,
                "c_trunc": c_trunc,
                "running_intersection": running_intersection,
            },
            "group": "local",
        },
        {
            "name": "empirical_default",
            "method": "empirical",
            "cfg": {
                "grid_size": grid_size,
                "c_trunc": 0.5,
                "running_intersection": running_intersection,
            },
            "group": "local",
        },
        {
            "name": "hedged_kelly",
            "method": "hedged_kelly",
            "cfg": {
                "grid_size": grid_size,
                "c_trunc": c_trunc,
                "running_intersection": running_intersection,
            },
            "group": "local",
        },
        {
            "name": "hedged_kelly_default",
            "method": "hedged_kelly",
            "cfg": {
                "grid_size": grid_size,
                "c_trunc": 0.5,
                "running_intersection": running_intersection,
            },
            "group": "local",
        },
        {
            "name": "universal_portfolio",
            "method": "universal_portfolio",
            "cfg": {
                "grid_size": grid_size,
                "running_intersection": running_intersection,
            },
            "group": "local_up",
        },
        {
            "name": "precise_co96",
            "method": "precise_co96",
            "cfg": {},
            "group": "local_up",
        },
    ]
    default_variants.append(
        interval_up_variant(
            next(
                variant
                for variant in default_variants
                if variant["name"] == "universal_portfolio"
            )
        )
    )
    default_cellwise_variants = [
        cellwise_variant(v, "local_cellwise")
        for v in default_variants
        if v["method"] == "empirical"
    ]

    # Bernoulli
    for p in [0.1, 0.5]:
        method_variants = default_variants.copy()
        method_variants.extend(default_cellwise_variants)
        oracle_variant = {
            "name": "oracle_bernoulli",
            "method": "oracle_bernoulli",
            "cfg": {
                "p": p,
                "grid_size": grid_size,
                "c_trunc": c_trunc,
                "running_intersection": running_intersection,
            },
            "group": "local",
        }
        method_variants.append(oracle_variant)
        method_variants.append(cellwise_variant(oracle_variant, "local_cellwise"))

        strength = 500
        good_prior = dists.StructDist(
            {
                "m": dists.Beta(p * strength, (1 - p) * strength),
                "k": dists.Gamma(1.0, 100.0),
            }
        )
        good_prior_spec = _prior_spec(p * strength, (1 - p) * strength, 1.0, 100.0)

        wrong_mean = 0.1 if p == 0.5 else 0.5
        bad_prior = dists.StructDist(
            {
                "m": dists.Beta(wrong_mean * strength, (1 - wrong_mean) * strength),
                "k": dists.Gamma(7.5, 1.0),
            }
        )
        bad_prior_spec = _prior_spec(
            wrong_mean * strength, (1 - wrong_mean) * strength, 7.5, 1.0
        )
        non_informative_prior = dists.StructDist(
            {
                "m": dists.Beta(1.0, 1.0),
                "k": dists.Gamma(1.5, 1.0),
            }
        )
        non_informative_prior_spec = _prior_spec(1.0, 1.0, 1.5, 1.0)

        for prior_name, prior, prior_spec in zip(
            ["good", "bad", "noninf"],
            [good_prior, bad_prior, non_informative_prior],
            [good_prior_spec, bad_prior_spec, non_informative_prior_spec],
        ):
            param_variant = {
                "name": f"param_smc_{prior_name}",
                "method": "param_smc",
                "cfg": {
                    "grid_size": grid_size,
                    "c_trunc": c_trunc,
                    "running_intersection": running_intersection,
                    "x_clip_eps": True,  # TODO: should test different eps?
                    "prior": prior,
                    "prior_spec": prior_spec,
                    "num_particles": num_particles,
                    "len_chain": len_chain,
                },
                "group": "slurm",
            }
            dirichlet_variant = {
                "name": f"dirichlet_smc_{prior_name}",
                "method": "dirichlet_smc",
                "cfg": {
                    "grid_size": grid_size,
                    "c_trunc": c_trunc,
                    "running_intersection": running_intersection,
                    "x_clip_eps": True,  # TODO: should test different eps?
                    "prior": prior,
                    "prior_spec": prior_spec,
                    "alpha_prior": alpha_prior,
                    "num_particles": num_particles,
                    "len_chain": len_chain,
                },
                "group": "slurm",
            }
            method_variants.append(param_variant)
            method_variants.append(cellwise_variant(param_variant, "slurm_cellwise"))
            method_variants.append(dirichlet_variant)
            method_variants.append(
                cellwise_variant(dirichlet_variant, "slurm_cellwise")
            )

        good_prior_m = stats.beta(p * strength, (1 - p) * strength)
        bad_prior_m = stats.beta(wrong_mean * strength, (1 - wrong_mean) * strength)
        non_inf_prior_m = stats.beta(1.0, 1.0)

        for prior_name, prior in zip(
            ["good", "bad", "noninf"],
            [good_prior_m, bad_prior_m, non_inf_prior_m],
        ):
            prior_a, prior_b = prior.args

            betel_variant = {
                "name": f"betel_{prior_name}",
                "method": "betel",
                "cfg": {
                    "grid_size": grid_size,
                    "c_trunc": c_trunc,
                    "running_intersection": running_intersection,
                    "prior": prior,
                    "prior_spec": _prior_spec(prior_a, prior_b),
                    "num_samples": num_samples,
                },
                "group": "slurm",
            }
            retel_variant = {
                "name": f"retel_{prior_name}",
                "method": "retel",
                "cfg": {
                    "grid_size": grid_size,
                    "c_trunc": c_trunc,
                    "running_intersection": running_intersection,
                    "prior": prior,
                    "prior_spec": _prior_spec(prior_a, prior_b),
                    "num_samples": num_samples,
                    "tau_n_const": tau_n_const,
                    "tau_n_func": tau_n_func,
                    "tau_n_func_name": "constant_one",
                },
                "group": "slurm",
            }
            baup_variant = {
                "name": f"universal_portfolio_ba_{prior_name}",
                "method": "universal_portfolio",
                "cfg": {
                    "grid_size": grid_size,
                    "running_intersection": running_intersection,
                    "prior_a": prior_a,
                    "prior_b": prior_b,
                },
                "group": "local_up",
            }
            method_variants.append(betel_variant)
            method_variants.append(cellwise_variant(betel_variant, "slurm_cellwise"))
            method_variants.append(retel_variant)
            method_variants.append(
                cellwise_variant(retel_variant, "slurm_cellwise_retel")
            )
            method_variants.append(baup_variant)

        suite.append(
            {
                "scenario_id": f"bernoulli_p{p}",
                "dgp": "bernoulli",
                "dgp_params": {"p": p},
                "n": n,
                "alpha": alpha,
                "method_variants": method_variants,
            }
        )

    # Beta
    beta_params = [
        (1.0, 1.0),
        (10.0, 30.0),
        (0.5, 0.5),
    ]

    strength = 500
    good_prior_list = [
        dists.StructDist(
            {
                "m": dists.Beta(0.5 * strength, (1 - 0.5) * strength),
                "k": dists.Gamma(7.5, 1.0),
            }
        ),
        dists.StructDist(
            {
                "m": dists.Beta(0.25 * strength, (1 - 0.25) * strength),
                "k": dists.Gamma(2.0, 0.1),
            }
        ),
        dists.StructDist(
            {
                "m": dists.Beta(0.5 * strength, (1 - 0.5) * strength),
                "k": dists.Gamma(2.0, 1.0),
            }
        ),
    ]
    bad_prior_list = [
        dists.StructDist(
            {
                "m": dists.Beta(0.9 * strength, (1 - 0.9) * strength),
                "k": dists.Gamma(7.5, 1.0),
            }
        ),
        dists.StructDist(
            {
                "m": dists.Beta(0.9 * strength, (1 - 0.9) * strength),
                "k": dists.Gamma(2.0, 0.1),
            }
        ),
        dists.StructDist(
            {
                "m": dists.Beta(0.9 * strength, (1 - 0.9) * strength),
                "k": dists.Gamma(2.0, 1.0),
            }
        ),
    ]
    non_informative_prior = dists.StructDist(
        {
            "m": dists.Beta(1.0, 1.0),
            "k": dists.Gamma(1.5, 1.0),
        }
    )

    good_prior_m_list = [
        stats.beta(0.5 * strength, (1 - 0.5) * strength),
        stats.beta(0.25 * strength, (1 - 0.25) * strength),
        stats.beta(0.5 * strength, (1 - 0.5) * strength),
    ]
    bad_prior_m_list = [
        stats.beta(0.9 * strength, (1 - 0.9) * strength),
        stats.beta(0.9 * strength, (1 - 0.9) * strength),
        stats.beta(0.9 * strength, (1 - 0.9) * strength),
    ]
    non_inf_prior_m = stats.beta(1.0, 1.0)
    beta_k_params = [(7.5, 1.0), (2.0, 0.1), (2.0, 1.0)]

    for i, (a, b) in enumerate(beta_params):
        method_variants = default_variants.copy()
        method_variants.extend(default_cellwise_variants)
        oracle_variant = {
            "name": "oracle_beta",
            "method": "oracle_beta",
            "cfg": {
                "a": a,
                "b": b,
                "grid_size": grid_size,
                "c_trunc": c_trunc,
                "running_intersection": running_intersection,
                "use_quadrature": False,
            },
            "group": "local",
        }
        method_variants.append(oracle_variant)
        method_variants.append(cellwise_variant(oracle_variant, "local_cellwise"))

        good_prior = good_prior_list[i]
        bad_prior = bad_prior_list[i]
        mean = a / (a + b)
        k_a, k_b = beta_k_params[i]
        good_prior_spec = _prior_spec(mean * strength, (1 - mean) * strength, k_a, k_b)
        bad_prior_spec = _prior_spec(0.9 * strength, 0.1 * strength, k_a, k_b)
        non_informative_prior_spec = _prior_spec(1.0, 1.0, 1.5, 1.0)

        for prior_name, prior, prior_spec in zip(
            ["good", "bad", "noninf"],
            [good_prior, bad_prior, non_informative_prior],
            [good_prior_spec, bad_prior_spec, non_informative_prior_spec],
        ):
            param_variant = {
                "name": f"param_smc_{prior_name}",
                "method": "param_smc",
                "cfg": {
                    "grid_size": grid_size,
                    "c_trunc": c_trunc,
                    "running_intersection": running_intersection,
                    "prior": prior,
                    "prior_spec": prior_spec,
                    "num_particles": num_particles,
                    "len_chain": len_chain,
                },
                "group": "slurm",
            }
            dirichlet_variant = {
                "name": f"dirichlet_smc_{prior_name}",
                "method": "dirichlet_smc",
                "cfg": {
                    "grid_size": grid_size,
                    "c_trunc": c_trunc,
                    "running_intersection": running_intersection,
                    "prior": prior,
                    "prior_spec": prior_spec,
                    "alpha_prior": alpha_prior,
                    "num_particles": num_particles,
                    "len_chain": len_chain,
                },
                "group": "slurm",
            }
            method_variants.append(param_variant)
            method_variants.append(cellwise_variant(param_variant, "slurm_cellwise"))
            method_variants.append(dirichlet_variant)
            method_variants.append(
                cellwise_variant(dirichlet_variant, "slurm_cellwise")
            )

        good_prior_m = good_prior_m_list[i]
        bad_prior_m = bad_prior_m_list[i]

        for prior_name, prior in zip(
            ["good", "bad", "noninf"],
            [good_prior_m, bad_prior_m, non_inf_prior_m],
        ):
            prior_a, prior_b = prior.args

            betel_variant = {
                "name": f"betel_{prior_name}",
                "method": "betel",
                "cfg": {
                    "grid_size": grid_size,
                    "c_trunc": c_trunc,
                    "running_intersection": running_intersection,
                    "prior": prior,
                    "prior_spec": _prior_spec(prior_a, prior_b),
                    "num_samples": num_samples,
                },
                "group": "slurm",
            }
            retel_variant = {
                "name": f"retel_{prior_name}",
                "method": "retel",
                "cfg": {
                    "grid_size": grid_size,
                    "c_trunc": c_trunc,
                    "running_intersection": running_intersection,
                    "prior": prior,
                    "prior_spec": _prior_spec(prior_a, prior_b),
                    "num_samples": num_samples,
                    "tau_n_const": tau_n_const,
                    "tau_n_func": tau_n_func,
                    "tau_n_func_name": "constant_one",
                },
                "group": "slurm",
            }
            baup_variant = {
                "name": f"universal_portfolio_ba_{prior_name}",
                "method": "universal_portfolio",
                "cfg": {
                    "grid_size": grid_size,
                    "running_intersection": running_intersection,
                    "prior_a": prior_a,
                    "prior_b": prior_b,
                },
                "group": "local_up",
            }
            method_variants.append(betel_variant)
            method_variants.append(cellwise_variant(betel_variant, "slurm_cellwise"))
            method_variants.append(retel_variant)
            method_variants.append(
                cellwise_variant(retel_variant, "slurm_cellwise_retel")
            )
            method_variants.append(baup_variant)

        suite.append(
            {
                "scenario_id": f"beta_a{a}_b{b}",
                "dgp": "beta",
                "dgp_params": {"a": a, "b": b},
                "n": n,
                "alpha": alpha,
                "method_variants": method_variants,
            }
        )

    # Beta mixture: 0.25 Beta(5,15) + 0.75 Beta(15,5)
    method_variants = default_variants.copy()
    method_variants.extend(default_cellwise_variants)

    w = 0.25
    mu = w * (5 / (5 + 15)) + (1 - w) * (15 / (15 + 5))  # = 0.625

    oracle_variant = {
        "name": "oracle_beta_mixture",
        "method": "oracle_beta_mixture",
        "cfg": {
            "a1": 5,
            "b1": 15,
            "a2": 15,
            "b2": 5,
            "w1": w,
            "w2": 1 - w,
            "grid_size": grid_size,
            "c_trunc": c_trunc,
            "running_intersection": running_intersection,
            "use_quadrature": False,
        },
        "group": "local",
    }
    method_variants.append(oracle_variant)
    method_variants.append(cellwise_variant(oracle_variant, "local_cellwise"))

    strength = 500
    good_prior = dists.StructDist(
        {
            "m": dists.Beta(mu * strength, (1 - mu) * strength),
            "k": dists.Gamma(2.0, 2.0),
        }
    )
    bad_prior = dists.StructDist(
        {
            "m": dists.Beta(0.1 * strength, (1 - 0.1) * strength),
            "k": dists.Gamma(2.0, 2.0),
        }
    )
    non_informative_prior = dists.StructDist(
        {
            "m": dists.Beta(1.0, 1.0),
            "k": dists.Gamma(1.5, 1.0),
        }
    )
    good_prior_spec = _prior_spec(mu * strength, (1 - mu) * strength, 2.0, 2.0)
    bad_prior_spec = _prior_spec(0.1 * strength, 0.9 * strength, 2.0, 2.0)
    non_informative_prior_spec = _prior_spec(1.0, 1.0, 1.5, 1.0)

    for prior_name, prior, prior_spec in zip(
        ["good", "bad", "noninf"],
        [good_prior, bad_prior, non_informative_prior],
        [good_prior_spec, bad_prior_spec, non_informative_prior_spec],
    ):
        param_variant = {
            "name": f"param_smc_{prior_name}",
            "method": "param_smc",
            "cfg": {
                "grid_size": grid_size,
                "c_trunc": c_trunc,
                "running_intersection": running_intersection,
                "prior": prior,
                "prior_spec": prior_spec,
                "num_particles": num_particles,
                "len_chain": len_chain,
            },
            "group": "slurm",
        }
        dirichlet_variant = {
            "name": f"dirichlet_smc_{prior_name}",
            "method": "dirichlet_smc",
            "cfg": {
                "grid_size": grid_size,
                "c_trunc": c_trunc,
                "running_intersection": running_intersection,
                "prior": prior,
                "prior_spec": prior_spec,
                "alpha_prior": alpha_prior,
                "num_particles": num_particles,
                "len_chain": len_chain,
            },
            "group": "slurm",
        }
        method_variants.append(param_variant)
        method_variants.append(cellwise_variant(param_variant, "slurm_cellwise"))
        method_variants.append(dirichlet_variant)
        method_variants.append(cellwise_variant(dirichlet_variant, "slurm_cellwise"))

    good_prior_m = stats.beta(mu * strength, (1 - mu) * strength)
    bad_prior_m = stats.beta(0.1 * strength, (1 - 0.1) * strength)
    non_inf_prior_m = stats.beta(1.0, 1.0)

    for prior_name, prior in zip(
        ["good", "bad", "noninf"],
        [good_prior_m, bad_prior_m, non_inf_prior_m],
    ):
        prior_a, prior_b = prior.args

        betel_variant = {
            "name": f"betel_{prior_name}",
            "method": "betel",
            "cfg": {
                "grid_size": grid_size,
                "c_trunc": c_trunc,
                "running_intersection": running_intersection,
                "prior": prior,
                "prior_spec": _prior_spec(prior_a, prior_b),
                "num_samples": num_samples,
            },
            "group": "slurm",
        }
        retel_variant = {
            "name": f"retel_{prior_name}",
            "method": "retel",
            "cfg": {
                "grid_size": grid_size,
                "c_trunc": c_trunc,
                "running_intersection": running_intersection,
                "prior": prior,
                "prior_spec": _prior_spec(prior_a, prior_b),
                "num_samples": num_samples,
                "tau_n_const": tau_n_const,
                "tau_n_func": tau_n_func,
                "tau_n_func_name": "constant_one",
            },
            "group": "slurm",
        }
        baup_variant = {
            "name": f"universal_portfolio_ba_{prior_name}",
            "method": "universal_portfolio",
            "cfg": {
                "grid_size": grid_size,
                "running_intersection": running_intersection,
                "prior_a": prior_a,
                "prior_b": prior_b,
            },
            "group": "local_up",
        }
        method_variants.append(betel_variant)
        method_variants.append(cellwise_variant(betel_variant, "slurm_cellwise"))
        method_variants.append(retel_variant)
        method_variants.append(cellwise_variant(retel_variant, "slurm_cellwise_retel"))
        method_variants.append(baup_variant)

    suite.append(
        {
            "scenario_id": "beta_mixture_default",
            "dgp": "beta_mixture",
            "dgp_params": {"w": 0.25, "a1": 5.0, "b1": 15.0, "a2": 15.0, "b2": 5.0},
            "n": n,
            "alpha": alpha,
            "method_variants": method_variants,
        }
    )

    for scenario in suite:
        scenario_id = scenario["scenario_id"]
        scenario["seed_id"] = SCENARIO_SEED_IDS[scenario_id]
        for variant in scenario["method_variants"]:
            groups = [variant.get("group", "local")]
            if variant["name"] in PAPER_VARIANTS or variant["name"] in {
                "oracle_bernoulli",
                "oracle_beta",
                "oracle_beta_mixture",
            }:
                groups.append("paper")
            variant["groups"] = groups
            variant["seed_id"] = stable_method_seed_id(variant["name"])

    return suite


def _manifest_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    out = {
        key: value
        for key, value in cfg.items()
        if key not in {"prior", "prior_spec", "tau_n_func", "verbose"}
    }
    if "prior_spec" in cfg:
        out["prior"] = cfg["prior_spec"]
    if "tau_n_func_name" in cfg:
        out["tau_n_func"] = cfg["tau_n_func_name"]
        out.pop("tau_n_func_name", None)
    return out


def suite_manifest() -> List[Dict[str, Any]]:
    """Return the exact experiment specification using JSON-native values only."""
    manifest = []
    for scenario in default_suite():
        manifest.append(
            {key: value for key, value in scenario.items() if key != "method_variants"}
            | {
                "grid_divisions": 500,
                "grid_step": 1 / 500,
                "num_candidate_means": 499,
                "method_variants": [
                    {key: value for key, value in variant.items() if key != "cfg"}
                    | {"cfg": _manifest_cfg(variant.get("cfg", {}))}
                    for variant in scenario["method_variants"]
                ],
            }
        )
    return manifest
