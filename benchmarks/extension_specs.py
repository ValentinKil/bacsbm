"""Serializable specifications for synthetic appendix experiments."""

from __future__ import annotations

import argparse
from copy import deepcopy
from typing import Any

from benchmarks.suites import PAPER_VARIANTS, suite_manifest

TRUNCATION_EXPERIMENT_ID = "truncation"
TRUNCATION_SCENARIO_INDICES = (1, 3, 5)
TRUNCATION_SETTINGS = (
    ("c_0p5", 0.5),
    ("c_0p75", 0.75),
    ("c_0p9", 0.9),
    ("c_0p95", 0.95),
    ("c_0p99", 0.99),
)
TRUNCATION_FAMILIES = {
    "fast": (
        "empirical",
        "hedged_kelly",
        "{oracle}",
        "betel_good",
        "betel_bad",
        "betel_noninf",
        "retel_good",
        "retel_bad",
        "retel_noninf",
    ),
    "parametric": ("param_smc_good", "param_smc_bad", "param_smc_noninf"),
    "mdp": (
        "dirichlet_smc_good",
        "dirichlet_smc_bad",
        "dirichlet_smc_noninf",
    ),
}

KAPPA_EXPERIMENT_ID = "kappa"
KAPPA_SCENARIO_INDICES = (1, 3, 5)
KAPPA_SETTINGS = (
    ("kappa_5", 5.0, "new"),
    ("kappa_20", 20.0, "new"),
    ("kappa_50", 50.0, "canonical_reference"),
    ("kappa_200", 200.0, "new"),
)
KAPPA_FAMILIES = {
    "mdp": (
        "dirichlet_smc_good",
        "dirichlet_smc_bad",
        "dirichlet_smc_noninf",
    )
}

CELLWISE_EXPERIMENT_ID = "cellwise"
CELLWISE_SCENARIO_INDICES = tuple(range(6))
CELLWISE_SETTING_ID = "certified"
CELLWISE_FAMILIES = {
    "fast": (
        "empirical_cellwise",
        "empirical_default_cellwise",
        "{oracle}_cellwise",
        "universal_portfolio_interval",
    ),
    "parametric_cellwise": (
        "param_smc_good_cellwise",
        "param_smc_bad_cellwise",
        "param_smc_noninf_cellwise",
    ),
    "parametric_pointwise": ("param_smc_bad", "param_smc_noninf"),
    "mdp_cellwise": (
        "dirichlet_smc_good_cellwise",
        "dirichlet_smc_bad_cellwise",
        "dirichlet_smc_noninf_cellwise",
    ),
    "betel_cellwise": (
        "betel_good_cellwise",
        "betel_bad_cellwise",
        "betel_noninf_cellwise",
    ),
    "retel_good_cellwise": ("retel_good_cellwise",),
    "retel_bad_cellwise": ("retel_bad_cellwise",),
    "retel_noninf_cellwise": ("retel_noninf_cellwise",),
}


UP_PRIOR_EXPERIMENT_ID = "up_prior"
UP_SCENARIO_INDICES = tuple(range(6))
UP_SETTING_ID = "grid_c1"
UP_PRIOR_FAMILIES = {
    "prior": (
        "universal_portfolio_ba_good",
        "universal_portfolio_ba_bad",
        "universal_portfolio_ba_noninf",
    )
}


def cellwise_reference_variant_names(scenario_id: str) -> list[str]:
    """Canonical pointwise rows reused by the cellwise experiment."""
    return sorted(
        {
            "empirical",
            "empirical_default",
            "universal_portfolio",
            "param_smc_good",
            _oracle_name(scenario_id),
            *(
                f"{method}_{prior}"
                for method in ("dirichlet_smc", "betel", "retel")
                for prior in ("good", "bad", "noninf")
            ),
        }
    )


def kappa_reference_variant_names(scenario_id: str) -> list[str]:
    """Canonical controls and the existing kappa=50 MDP rows."""
    return sorted(
        {
            "empirical",
            _oracle_name(scenario_id),
            *KAPPA_FAMILIES["mdp"],
        }
    )


def _oracle_name(scenario_id: str) -> str:
    if scenario_id.startswith("bernoulli_"):
        return "oracle_bernoulli"
    if scenario_id.startswith("beta_a"):
        return "oracle_beta"
    if scenario_id == "beta_mixture_default":
        return "oracle_beta_mixture"
    raise ValueError(f"No oracle registered for scenario {scenario_id!r}")


def truncation_variant_names(scenario_id: str, family_id: str) -> list[str]:
    try:
        names = TRUNCATION_FAMILIES[family_id]
    except KeyError as error:
        raise ValueError(f"Unknown truncation family {family_id!r}") from error
    oracle = _oracle_name(scenario_id)
    return sorted(name.replace("{oracle}", oracle) for name in names)


def _setting(setting_id: str) -> dict[str, Any]:
    for candidate, c_trunc in TRUNCATION_SETTINGS:
        if candidate == setting_id:
            return {"setting_id": candidate, "c_trunc": c_trunc}
    raise ValueError(f"Unknown truncation setting {setting_id!r}")


def _scenario_by_index(
    scenario_idx: int, allowed: tuple[int, ...], experiment_id: str
) -> dict[str, Any]:
    suite = suite_manifest()
    if scenario_idx not in allowed:
        raise ValueError(f"Scenario {scenario_idx} is not part of {experiment_id}")
    return suite[scenario_idx]


def resolve_extension_task(
    experiment_id: str,
    family_id: str,
    setting_id: str,
    scenario_idx: int,
) -> dict[str, Any]:
    """Resolve one worker task without duplicating suite method configurations."""
    if experiment_id == TRUNCATION_EXPERIMENT_ID:
        scenario = _scenario_by_index(
            scenario_idx, TRUNCATION_SCENARIO_INDICES, experiment_id
        )
        return _resolve_truncation_task(
            experiment_id, family_id, setting_id, scenario_idx, scenario
        )
    if experiment_id == CELLWISE_EXPERIMENT_ID:
        scenario = _scenario_by_index(
            scenario_idx, CELLWISE_SCENARIO_INDICES, experiment_id
        )
        return _resolve_cellwise_task(
            experiment_id, family_id, setting_id, scenario_idx, scenario
        )
    if experiment_id == KAPPA_EXPERIMENT_ID:
        scenario = _scenario_by_index(
            scenario_idx, KAPPA_SCENARIO_INDICES, experiment_id
        )
        return _resolve_kappa_task(
            experiment_id, family_id, setting_id, scenario_idx, scenario
        )
    if experiment_id == UP_PRIOR_EXPERIMENT_ID:
        scenario = _scenario_by_index(scenario_idx, UP_SCENARIO_INDICES, experiment_id)
        return _resolve_up_task(
            experiment_id, family_id, setting_id, scenario_idx, scenario
        )
    raise ValueError(f"Unknown extension experiment {experiment_id!r}")


def _resolve_up_task(
    experiment_id: str,
    family_id: str,
    setting_id: str,
    scenario_idx: int,
    scenario: dict[str, Any],
) -> dict[str, Any]:
    if setting_id != UP_SETTING_ID:
        raise ValueError(f"Unknown UP setting {setting_id!r}")
    try:
        names = UP_PRIOR_FAMILIES[family_id]
    except KeyError as error:
        raise ValueError(f"Unknown {experiment_id} family {family_id!r}") from error
    available = {variant["name"]: variant for variant in scenario["method_variants"]}
    missing = sorted(set(names) - set(available))
    if missing:
        raise ValueError(
            f"Suite is missing variants for {scenario['scenario_id']}: {missing}"
        )

    variants = []
    for name in sorted(names):
        variant = deepcopy(available[name])
        if variant["method"] != "universal_portfolio":
            raise ValueError(f"Variant {name!r} is not a universal-portfolio method")
        variant["cfg"].update({"c_trunc": 1.0, "inversion": "grid", "grid_size": 500})
        variant["seed_pairing_key"] = name
        variants.append(variant)
    return {
        "experiment_id": experiment_id,
        "family_id": family_id,
        "setting_id": setting_id,
        "c_trunc": 1.0,
        "scenario_idx": scenario_idx,
        "scenario_id": scenario["scenario_id"],
        "variants": variants,
    }


def _resolve_truncation_task(
    experiment_id: str,
    family_id: str,
    setting_id: str,
    scenario_idx: int,
    scenario: dict[str, Any],
) -> dict[str, Any]:
    setting = _setting(setting_id)
    names = truncation_variant_names(scenario["scenario_id"], family_id)
    available = {variant["name"]: variant for variant in scenario["method_variants"]}
    missing = sorted(set(names) - set(available))
    if missing:
        raise ValueError(
            f"Suite is missing variants for {scenario['scenario_id']}: {missing}"
        )

    variants = []
    for name in names:
        variant = deepcopy(available[name])
        if "c_trunc" not in variant["cfg"]:
            raise ValueError(f"Variant {name!r} does not expose c_trunc")
        variant["cfg"]["c_trunc"] = setting["c_trunc"]
        variant["seed_pairing_key"] = name
        variants.append(variant)
    return {
        "experiment_id": experiment_id,
        "family_id": family_id,
        **setting,
        "scenario_idx": scenario_idx,
        "scenario_id": scenario["scenario_id"],
        "variants": variants,
    }


def _resolve_kappa_task(
    experiment_id: str,
    family_id: str,
    setting_id: str,
    scenario_idx: int,
    scenario: dict[str, Any],
) -> dict[str, Any]:
    if family_id not in KAPPA_FAMILIES:
        raise ValueError(f"Unknown kappa family {family_id!r}")
    try:
        _, kappa, source = next(
            setting for setting in KAPPA_SETTINGS if setting[0] == setting_id
        )
    except StopIteration as error:
        raise ValueError(f"Unknown kappa setting {setting_id!r}") from error
    if source != "new":
        raise ValueError(f"Setting {setting_id!r} is supplied by the reference run")

    names = KAPPA_FAMILIES[family_id]
    available = {variant["name"]: variant for variant in scenario["method_variants"]}
    variants = []
    for name in sorted(names):
        variant = deepcopy(available[name])
        if variant["method"] != "dirichlet_smc":
            raise ValueError(f"Variant {name!r} is not an MDP method")
        if variant["cfg"].get("c_trunc") != 0.95:
            raise ValueError(f"Variant {name!r} does not use c_trunc=0.95")
        variant["cfg"]["alpha_prior"] = kappa
        variant["seed_pairing_key"] = name
        variants.append(variant)
    return {
        "experiment_id": experiment_id,
        "family_id": family_id,
        "setting_id": setting_id,
        "dirichlet_kappa": kappa,
        "c_trunc": 0.95,
        "scenario_idx": scenario_idx,
        "scenario_id": scenario["scenario_id"],
        "variants": variants,
    }


def cellwise_variant_names(scenario_id: str, family_id: str) -> list[str]:
    try:
        names = CELLWISE_FAMILIES[family_id]
    except KeyError as error:
        raise ValueError(f"Unknown cellwise family {family_id!r}") from error
    oracle = _oracle_name(scenario_id)
    return sorted(name.replace("{oracle}", oracle) for name in names)


def _resolve_cellwise_task(
    experiment_id: str,
    family_id: str,
    setting_id: str,
    scenario_idx: int,
    scenario: dict[str, Any],
) -> dict[str, Any]:
    if setting_id != CELLWISE_SETTING_ID:
        raise ValueError(f"Unknown cellwise setting {setting_id!r}")
    names = cellwise_variant_names(scenario["scenario_id"], family_id)
    available = {variant["name"]: variant for variant in scenario["method_variants"]}
    missing = sorted(set(names) - set(available))
    if missing:
        raise ValueError(
            f"Suite is missing variants for {scenario['scenario_id']}: {missing}"
        )

    variants = []
    for name in names:
        variant = deepcopy(available[name])
        if name.endswith("_cellwise"):
            if variant["cfg"].get("construction") != "cellwise":
                raise ValueError(f"Variant {name!r} is not cellwise")
            pairing_key = name.removesuffix("_cellwise")
        elif name == "universal_portfolio_interval":
            if variant["cfg"].get("inversion") != "interval":
                raise ValueError("Certified UP must use interval inversion")
            pairing_key = "universal_portfolio"
        else:
            pairing_key = name
        variant["seed_pairing_key"] = pairing_key
        variants.append(variant)
    return {
        "experiment_id": experiment_id,
        "family_id": family_id,
        "setting_id": setting_id,
        "scenario_idx": scenario_idx,
        "scenario_id": scenario["scenario_id"],
        "variants": variants,
    }


def extension_manifest(
    experiment_id: str,
    replicates: int | None = None,
    global_seed: int = 12345,
) -> dict[str, Any]:
    if experiment_id == TRUNCATION_EXPERIMENT_ID:
        if replicates is None:
            replicates = 100
        return _truncation_manifest(replicates, global_seed)
    if experiment_id == CELLWISE_EXPERIMENT_ID:
        if replicates is None:
            replicates = 100
        return _cellwise_manifest(replicates, global_seed)
    if experiment_id == KAPPA_EXPERIMENT_ID:
        if replicates is None:
            replicates = 100
        return _kappa_manifest(replicates, global_seed)
    if experiment_id == UP_PRIOR_EXPERIMENT_ID:
        if replicates is None:
            replicates = 100
        return _up_manifest(experiment_id, replicates, global_seed)
    raise ValueError(f"Unknown extension experiment {experiment_id!r}")


def _up_manifest(
    experiment_id: str, replicates: int, global_seed: int
) -> dict[str, Any]:
    if replicates < 1:
        raise ValueError("replicates must be positive")
    suite = suite_manifest()
    jobs = []
    for family_id in UP_PRIOR_FAMILIES:
        for scenario_idx in UP_SCENARIO_INDICES:
            task = _resolve_up_task(
                experiment_id,
                family_id,
                UP_SETTING_ID,
                scenario_idx,
                suite[scenario_idx],
            )
            jobs.append(
                {
                    **{key: value for key, value in task.items() if key != "variants"},
                    "method_variants": task["variants"],
                    "replicate_start": 0,
                    "replicate_stop": replicates - 1,
                }
            )

    scenarios = [
        {key: value for key, value in suite[index].items() if key != "method_variants"}
        | {"scenario_idx": index}
        for index in UP_SCENARIO_INDICES
    ]
    reference_names = {
        scenario["scenario_id"]: sorted(
            {_oracle_name(scenario["scenario_id"])}
            | (PAPER_VARIANTS - {"empirical_default", "hedged_kelly"})
        )
        for scenario in scenarios
    }
    return {
        "experiment_id": experiment_id,
        "replicates": replicates,
        "global_seed": global_seed,
        "n": 1000,
        "alpha": 0.1,
        "grid_divisions": 500,
        "grid_step": 1 / 500,
        "num_candidate_means": 499,
        "seed_pairing": "stable scenario, replicate, and method identifiers",
        "scenarios": scenarios,
        "settings": [
            {"setting_id": UP_SETTING_ID, "c_trunc": 1.0, "inversion": "grid"}
        ],
        "families": [
            {"family_id": family_id, "method_count": len(names)}
            for family_id, names in UP_PRIOR_FAMILIES.items()
        ],
        "jobs": jobs,
        "reference_method_variants": reference_names,
        "reference_variant_configs": {
            scenario["scenario_id"]: [
                deepcopy(variant)
                for variant in suite[scenario["scenario_idx"]]["method_variants"]
                if variant["name"] in reference_names[scenario["scenario_id"]]
            ]
            for scenario in scenarios
        },
        "expected_rows": sum(len(job["method_variants"]) * replicates for job in jobs),
    }


def _truncation_manifest(replicates: int, global_seed: int) -> dict[str, Any]:
    if replicates < 1:
        raise ValueError("replicates must be positive")

    suite = suite_manifest()
    jobs = []
    for family_id in TRUNCATION_FAMILIES:
        for scenario_idx in TRUNCATION_SCENARIO_INDICES:
            for setting_id, _ in TRUNCATION_SETTINGS:
                task = _resolve_truncation_task(
                    TRUNCATION_EXPERIMENT_ID,
                    family_id,
                    setting_id,
                    scenario_idx,
                    suite[scenario_idx],
                )
                jobs.append(
                    {
                        **{
                            key: value
                            for key, value in task.items()
                            if key != "variants"
                        },
                        "method_variants": task["variants"],
                        "replicate_start": 0,
                        "replicate_stop": replicates - 1,
                    }
                )

    return {
        "experiment_id": TRUNCATION_EXPERIMENT_ID,
        "replicates": replicates,
        "global_seed": global_seed,
        "n": 1000,
        "alpha": 0.1,
        "grid_divisions": 500,
        "grid_step": 1 / 500,
        "num_candidate_means": 499,
        "seed_pairing": "method_variant across truncation settings",
        "scenarios": [
            {
                key: value
                for key, value in suite[index].items()
                if key != "method_variants"
            }
            | {"scenario_idx": index}
            for index in TRUNCATION_SCENARIO_INDICES
        ],
        "settings": [
            {"setting_id": setting_id, "c_trunc": c_trunc}
            for setting_id, c_trunc in TRUNCATION_SETTINGS
        ],
        "families": [
            {"family_id": family_id, "method_count": len(names)}
            for family_id, names in TRUNCATION_FAMILIES.items()
        ],
        "jobs": jobs,
        "expected_rows": sum(len(job["method_variants"]) * replicates for job in jobs),
    }


def _kappa_manifest(replicates: int, global_seed: int) -> dict[str, Any]:
    if replicates < 1:
        raise ValueError("replicates must be positive")
    suite = suite_manifest()
    jobs = []
    for family_id in KAPPA_FAMILIES:
        for scenario_idx in KAPPA_SCENARIO_INDICES:
            for setting_id, _, source in KAPPA_SETTINGS:
                if source != "new":
                    continue
                task = _resolve_kappa_task(
                    KAPPA_EXPERIMENT_ID,
                    family_id,
                    setting_id,
                    scenario_idx,
                    suite[scenario_idx],
                )
                jobs.append(
                    {
                        **{
                            key: value
                            for key, value in task.items()
                            if key != "variants"
                        },
                        "method_variants": task["variants"],
                        "replicate_start": 0,
                        "replicate_stop": replicates - 1,
                    }
                )

    scenarios = [
        {key: value for key, value in suite[index].items() if key != "method_variants"}
        | {"scenario_idx": index}
        for index in KAPPA_SCENARIO_INDICES
    ]
    reference_names = {
        scenario["scenario_id"]: kappa_reference_variant_names(scenario["scenario_id"])
        for scenario in scenarios
    }
    return {
        "experiment_id": KAPPA_EXPERIMENT_ID,
        "replicates": replicates,
        "global_seed": global_seed,
        "n": 1000,
        "alpha": 0.1,
        "grid_divisions": 500,
        "grid_step": 1 / 500,
        "num_candidate_means": 499,
        "seed_pairing": "MDP prior variant across kappa settings",
        "scenarios": scenarios,
        "settings": [
            {
                "setting_id": setting_id,
                "dirichlet_kappa": kappa,
                "source": source,
            }
            for setting_id, kappa, source in KAPPA_SETTINGS
        ],
        "families": [{"family_id": "mdp", "method_count": 3}],
        "jobs": jobs,
        "reference_method_variants": reference_names,
        "reference_variant_configs": {
            scenario["scenario_id"]: [
                deepcopy(variant)
                for variant in suite[scenario["scenario_idx"]]["method_variants"]
                if variant["name"] in reference_names[scenario["scenario_id"]]
            ]
            for scenario in scenarios
        },
        "reference_kappa_setting_id": "kappa_50",
        "expected_rows": sum(len(job["method_variants"]) * replicates for job in jobs),
        "expected_combined_rows": 14 * len(scenarios) * replicates,
    }


def _cellwise_manifest(replicates: int, global_seed: int) -> dict[str, Any]:
    if replicates < 1:
        raise ValueError("replicates must be positive")
    suite = suite_manifest()
    jobs = []
    for family_id in CELLWISE_FAMILIES:
        for scenario_idx in CELLWISE_SCENARIO_INDICES:
            task = _resolve_cellwise_task(
                CELLWISE_EXPERIMENT_ID,
                family_id,
                CELLWISE_SETTING_ID,
                scenario_idx,
                suite[scenario_idx],
            )
            jobs.append(
                {
                    **{key: value for key, value in task.items() if key != "variants"},
                    "method_variants": task["variants"],
                    "replicate_start": 0,
                    "replicate_stop": replicates - 1,
                }
            )

    scenarios = [
        {key: value for key, value in suite[index].items() if key != "method_variants"}
        | {"scenario_idx": index}
        for index in CELLWISE_SCENARIO_INDICES
    ]
    return {
        "experiment_id": CELLWISE_EXPERIMENT_ID,
        "replicates": replicates,
        "global_seed": global_seed,
        "n": 1000,
        "alpha": 0.1,
        "grid_divisions": 500,
        "grid_step": 1 / 500,
        "num_candidate_means": 499,
        "seed_pairing": "certified variant with its pointwise base variant",
        "scenarios": scenarios,
        "settings": [{"setting_id": CELLWISE_SETTING_ID}],
        "families": [
            {"family_id": family_id, "method_count": len(names)}
            for family_id, names in CELLWISE_FAMILIES.items()
        ],
        "jobs": jobs,
        "reference_method_variants": {
            scenario["scenario_id"]: cellwise_reference_variant_names(
                scenario["scenario_id"]
            )
            for scenario in scenarios
        },
        "reference_variant_configs": {
            scenario["scenario_id"]: [
                deepcopy(variant)
                for variant in suite[scenario["scenario_idx"]]["method_variants"]
                if variant["name"]
                in cellwise_reference_variant_names(scenario["scenario_id"])
            ]
            for scenario in scenarios
        },
        "expected_rows": sum(len(job["method_variants"]) * replicates for job in jobs),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-id", default=TRUNCATION_EXPERIMENT_ID)
    parser.add_argument("--list-tasks", action="store_true")
    args = parser.parse_args()
    if not args.list_tasks:
        parser.error("--list-tasks is required")
    manifest = extension_manifest(args.experiment_id)
    for job in manifest["jobs"]:
        print(job["family_id"], job["scenario_idx"], job["setting_id"])


if __name__ == "__main__":
    main()
