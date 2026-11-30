"""Validation of canonical runs reused by synthetic extensions."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd

from benchmarks.run_benchmark import (
    METHOD_SEED_NAMESPACE,
    SCHEMA_VERSION,
)
from benchmarks.suites import stable_method_seed_id


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reference_file(reference_dir: str, scenario_idx: int, replicate: int) -> str:
    return os.path.join(
        reference_dir,
        "raw",
        f"scenario_{scenario_idx}",
        f"replicate_{replicate}.parquet",
    )


def validate_reference_run(
    reference_dir: str,
    experiment_manifest: dict[str, Any],
    *,
    include_dataset_checksums: bool = False,
) -> dict[str, Any]:
    """Validate stored reference results and their recorded checksums."""
    errors: list[str] = []
    warnings: list[str] = []
    manifest_path = os.path.join(reference_dir, "run_manifest.json")
    if not os.path.exists(manifest_path):
        return {
            "valid": False,
            "errors": [f"missing reference manifest: {manifest_path}"],
            "warnings": [],
            "checked_datasets": 0,
        }
    try:
        with open(manifest_path, encoding="utf-8") as file:
            reference_manifest = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        return {
            "valid": False,
            "errors": [f"unreadable reference manifest: {error}"],
            "warnings": [],
            "checked_datasets": 0,
        }

    if reference_manifest.get("schema_version") != SCHEMA_VERSION:
        errors.append("reference schema version is incompatible")
    expected_seed = experiment_manifest["global_seed"]
    if reference_manifest.get("global_seed") != expected_seed:
        errors.append("reference global seed is incompatible")
    required_replicates = experiment_manifest["replicates"]
    if reference_manifest.get("replicates_per_scenario", 0) < required_replicates:
        errors.append("reference replicate range is incomplete")

    reference_scenarios = {
        scenario.get("scenario_id"): scenario
        for scenario in reference_manifest.get("suite", [])
    }
    for scenario in experiment_manifest["scenarios"]:
        reference = reference_scenarios.get(scenario["scenario_id"])
        if reference is None:
            errors.append(f"reference is missing scenario {scenario['scenario_id']}")
            continue
        for key in ("seed_id", "dgp", "dgp_params", "n", "alpha"):
            if reference.get(key) != scenario.get(key):
                errors.append(
                    f"reference {scenario['scenario_id']} has incompatible {key}"
                )
        required_configs = {
            variant["name"]: variant
            for variant in experiment_manifest.get("reference_variant_configs", {}).get(
                scenario["scenario_id"], []
            )
        }
        reference_configs = {
            variant["name"]: variant for variant in reference.get("method_variants", [])
        }
        for name, expected_config in required_configs.items():
            if reference_configs.get(name) != expected_config:
                errors.append(
                    f"reference {scenario['scenario_id']} has incompatible "
                    f"method configuration for {name}"
                )

    checked = 0
    checksum_examples = []
    dataset_checksums: dict[tuple[str, int], str] = {}
    for scenario in experiment_manifest["scenarios"]:
        scenario_idx = scenario["scenario_idx"]
        for replicate in range(required_replicates):
            path = _reference_file(reference_dir, scenario_idx, replicate)
            if not os.path.exists(path):
                errors.append(
                    f"missing reference data for scenario {scenario_idx}, "
                    f"replicate {replicate}"
                )
                continue
            required_variants = experiment_manifest.get(
                "reference_method_variants", {}
            ).get(scenario["scenario_id"], [])
            required_configs = {
                variant["name"]: variant
                for variant in experiment_manifest.get(
                    "reference_variant_configs", {}
                ).get(scenario["scenario_id"], [])
            }
            columns = [
                "schema_version",
                "scenario_id",
                "scenario_seed_id",
                "replicate",
                "global_seed",
                "data_sha256",
                "n",
                "alpha",
            ]
            if required_variants:
                columns.extend(
                    [
                        "method_variant",
                        "ok",
                        "method_seed_words",
                        "c_trunc",
                        "dirichlet_kappa",
                    ]
                )
            try:
                frame = pd.read_parquet(
                    path,
                    columns=columns,
                )
            except (OSError, ValueError, KeyError) as error:
                errors.append(f"unreadable reference result {path}: {error}")
                continue
            expected_values = {
                "schema_version": SCHEMA_VERSION,
                "scenario_id": scenario["scenario_id"],
                "scenario_seed_id": scenario["seed_id"],
                "replicate": replicate,
                "global_seed": expected_seed,
                "n": scenario["n"],
                "alpha": scenario["alpha"],
            }
            incompatible = [
                key
                for key, value in expected_values.items()
                if frame.empty or not frame[key].eq(value).all()
            ]
            hashes = frame["data_sha256"].dropna().unique().tolist()
            if incompatible:
                errors.append(
                    f"reference metadata mismatch for scenario {scenario_idx}, "
                    f"replicate {replicate}: {incompatible}"
                )
                continue
            if len(hashes) != 1:
                errors.append(
                    f"reference has inconsistent data checksums for scenario "
                    f"{scenario_idx}, replicate {replicate}"
                )
                continue
            if required_variants:
                required = frame[frame["method_variant"].isin(required_variants)]
                counts = required["method_variant"].value_counts().to_dict()
                missing_or_duplicate = [
                    name for name in required_variants if counts.get(name) != 1
                ]
                if missing_or_duplicate:
                    errors.append(
                        f"reference has missing or duplicate methods for scenario "
                        f"{scenario_idx}, replicate {replicate}: "
                        f"{missing_or_duplicate}"
                    )
                if not required["ok"].all():
                    errors.append(
                        f"reference has failed required methods for scenario "
                        f"{scenario_idx}, replicate {replicate}"
                    )
                bad_seeds = []
                bad_configs = []
                for row in required.itertuples(index=False):
                    expected_words = (
                        expected_seed,
                        METHOD_SEED_NAMESPACE,
                        scenario["seed_id"],
                        replicate,
                        stable_method_seed_id(row.method_variant),
                    )
                    if tuple(row.method_seed_words) != expected_words:
                        bad_seeds.append(row.method_variant)
                    expected_cfg = required_configs[row.method_variant]["cfg"]
                    expected_c = expected_cfg.get("c_trunc")
                    if expected_c is not None and (
                        pd.isna(row.c_trunc)
                        or not np.isclose(
                            float(row.c_trunc), expected_c, rtol=0.0, atol=1e-14
                        )
                    ):
                        bad_configs.append(row.method_variant)
                    expected_kappa = expected_cfg.get("alpha_prior")
                    if expected_kappa is not None and (
                        pd.isna(row.dirichlet_kappa)
                        or not np.isclose(
                            float(row.dirichlet_kappa),
                            expected_kappa,
                            rtol=0.0,
                            atol=1e-14,
                        )
                    ):
                        bad_configs.append(row.method_variant)
                if bad_seeds:
                    errors.append(
                        f"reference has incompatible method seeds for scenario "
                        f"{scenario_idx}, replicate {replicate}: {bad_seeds}"
                    )
                if bad_configs:
                    errors.append(
                        f"reference has incompatible method settings for scenario "
                        f"{scenario_idx}, replicate {replicate}: "
                        f"{sorted(set(bad_configs))}"
                    )

            dataset_checksums[(scenario["scenario_id"], replicate)] = hashes[0]
            checked += 1
            if len(checksum_examples) < 10:
                checksum_examples.append(
                    {
                        "scenario_id": scenario["scenario_id"],
                        "replicate": replicate,
                        "data_sha256": hashes[0],
                    }
                )

    error_counts: dict[str, int] = {}
    error_examples: dict[str, list[str]] = {}
    if len(errors) > 100:

        def category(message: str) -> str:
            if "checksum mismatch" in message:
                return "reference data checksum mismatch"
            if "failed required methods" in message:
                return "reference has failed required methods"
            if "missing or duplicate methods" in message:
                return "reference has missing or duplicate methods"
            if "incompatible method seeds" in message:
                return "reference has incompatible method seeds"
            return message.split(" for scenario", 1)[0]

        counts = Counter(category(message) for message in errors)
        examples: dict[str, list[str]] = defaultdict(list)
        for message in errors:
            key = category(message)
            if len(examples[key]) < 10:
                examples[key].append(message)
        error_counts = dict(sorted(counts.items()))
        error_examples = dict(examples)
        errors = [f"{key}: {count}" for key, count in error_counts.items()]

    report = {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "error_counts": error_counts,
        "error_examples": error_examples,
        "reference_dir": os.path.abspath(reference_dir),
        "reference_run_id": reference_manifest.get("run_id"),
        "reference_git_commit": reference_manifest.get("git_commit"),
        "reference_manifest_sha256": _file_sha256(manifest_path),
        "checked_datasets": checked,
        "expected_datasets": len(experiment_manifest["scenarios"])
        * required_replicates,
        "checksum_examples": checksum_examples,
        "checksum_validation_mode": "stored_hash_consistency",
    }
    if include_dataset_checksums:
        report["_dataset_checksums"] = dataset_checksums
    return report
