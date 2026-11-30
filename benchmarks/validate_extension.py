"""Manifest-driven validation for synthetic appendix experiments."""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Any

import numpy as np
import pandas as pd

from benchmarks.aggregate_results import summarize_results
from benchmarks.io_utils import write_dataframe, write_json
from benchmarks.reference_runs import validate_reference_run
from benchmarks.run_benchmark import SCHEMA_VERSION

KEY_COLUMNS = [
    "experiment_id",
    "family_id",
    "setting_id",
    "scenario_id",
    "replicate",
    "method_variant",
]


def load_manifest(run_dir: str) -> dict[str, Any]:
    path = os.path.join(run_dir, "run_manifest.json")
    try:
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError as error:
        raise ValueError(f"Missing run manifest: {path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Unreadable run manifest: {path}") from error


def load_extension_run(run_dir: str) -> pd.DataFrame:
    paths = sorted(
        glob.glob(os.path.join(run_dir, "raw", "**", "*.parquet"), recursive=True)
    )
    if not paths:
        return pd.DataFrame()
    return pd.concat((pd.read_parquet(path) for path in paths), ignore_index=True)


def expected_keys(manifest: dict[str, Any]) -> set[tuple[Any, ...]]:
    specification = manifest["specification"]
    keys = set()
    for job in specification["jobs"]:
        for replicate in range(job["replicate_start"], job["replicate_stop"] + 1):
            for variant in job["method_variants"]:
                keys.add(
                    (
                        specification["experiment_id"],
                        job["family_id"],
                        job["setting_id"],
                        job["scenario_id"],
                        replicate,
                        variant["name"],
                    )
                )
    return keys


def reference_checksum_mismatches(
    frame: pd.DataFrame,
    reference_checksums: dict[tuple[str, int], str],
) -> int:
    mismatches = 0
    for (scenario_id, replicate), rows in frame.groupby(["scenario_id", "replicate"]):
        hashes = rows["data_sha256"].dropna().unique().tolist()
        expected = reference_checksums.get((scenario_id, int(replicate)))
        if len(hashes) != 1 or expected is None or hashes[0] != expected:
            mismatches += 1
    return mismatches


def validate_dataframe(frame: pd.DataFrame, manifest: dict[str, Any]) -> dict[str, Any]:
    required = set(
        KEY_COLUMNS
        + [
            "schema_version",
            "ok",
            "error",
            "data_sha256",
            "seed_pairing_key",
            "method_seed_words",
            "c_trunc",
            "run_id",
            "global_seed",
        ]
    )
    missing_columns = sorted(required - set(frame.columns))
    if missing_columns:
        return {
            "valid": False,
            "errors": [f"missing columns: {missing_columns}"],
            "warnings": [],
            "expected_rows": len(expected_keys(manifest)),
            "actual_rows": len(frame),
        }

    errors = []
    warnings = []
    duplicates = int(frame.duplicated(KEY_COLUMNS).sum())
    if duplicates:
        errors.append(f"duplicate result keys: {duplicates}")
    actual = set(frame[KEY_COLUMNS].itertuples(index=False, name=None))
    expected = expected_keys(manifest)
    missing = expected - actual
    unexpected = actual - expected
    if missing:
        errors.append(f"missing result keys: {len(missing)}")
    if unexpected:
        errors.append(f"unexpected result keys: {len(unexpected)}")
    schema_versions = sorted(frame["schema_version"].dropna().unique().tolist())
    if schema_versions != [SCHEMA_VERSION]:
        errors.append(f"schema versions {schema_versions}, expected [{SCHEMA_VERSION}]")
    failed = frame.loc[~frame["ok"], KEY_COLUMNS + ["error"]]
    if not failed.empty:
        errors.append(f"failed method runs: {len(failed)}")

    specification = manifest["specification"]
    if not frame["run_id"].eq(manifest["run_id"]).all():
        errors.append("result rows contain an incompatible run_id")
    if not frame["global_seed"].eq(specification["global_seed"]).all():
        errors.append("result rows contain an incompatible global_seed")

    variant_by_key = {
        (
            job["family_id"],
            job["setting_id"],
            job["scenario_id"],
            variant["name"],
        ): variant
        for job in specification["jobs"]
        for variant in job["method_variants"]
    }
    config_columns = {
        "c_trunc": "c_trunc",
        "construction": "construction",
        "inversion": "inversion",
        "root_tol": "root_tol",
        "prior_a": "prior_a",
        "prior_b": "prior_b",
        "alpha_prior": "dirichlet_kappa",
        "audit_pointwise": "audit_pointwise",
    }
    config_mismatches = []
    for cfg_key, column in config_columns.items():
        expects_key = any(
            cfg_key in variant.get("cfg", {}) for variant in variant_by_key.values()
        )
        if not expects_key:
            continue
        if column not in frame.columns:
            config_mismatches.append(f"missing {column}")
            continue
        mismatch = False
        for row in frame.itertuples(index=False):
            key = (
                row.family_id,
                row.setting_id,
                row.scenario_id,
                row.method_variant,
            )
            cfg = variant_by_key.get(key, {}).get("cfg", {})
            if cfg_key not in cfg:
                continue
            actual = getattr(row, column)
            expected_value = cfg[cfg_key]
            if isinstance(expected_value, float):
                equal = pd.notna(actual) and np.isclose(
                    float(actual), expected_value, rtol=0.0, atol=1e-14
                )
            else:
                equal = pd.notna(actual) and actual == expected_value
            if not equal:
                mismatch = True
                break
        if mismatch:
            config_mismatches.append(column)
    if config_mismatches:
        errors.append(
            "result rows contain incompatible resolved configuration: "
            f"{sorted(config_mismatches)}"
        )
    pairing_by_key = {
        (
            job["family_id"],
            job["setting_id"],
            job["scenario_id"],
            variant["name"],
        ): variant.get("seed_pairing_key", variant["name"])
        for job in specification["jobs"]
        for variant in job["method_variants"]
    }
    expected_pairing = frame.apply(
        lambda row: pairing_by_key.get(
            (
                row["family_id"],
                row["setting_id"],
                row["scenario_id"],
                row["method_variant"],
            )
        ),
        axis=1,
    )
    if not frame["seed_pairing_key"].eq(expected_pairing).all():
        errors.append("result rows contain an incompatible seed pairing key")

    checksum_errors = 0
    for _, rows in frame.groupby(["scenario_id", "replicate"]):
        if rows["data_sha256"].isna().any() or rows["data_sha256"].nunique() != 1:
            checksum_errors += 1
    if checksum_errors:
        errors.append(f"inconsistent stored data checksums: {checksum_errors}")

    seed_mismatches = 0
    for _, rows in frame.groupby(
        ["scenario_id", "replicate", "seed_pairing_key"], dropna=False
    ):
        normalized = rows["method_seed_words"].map(lambda value: tuple(value))
        if normalized.nunique() != 1:
            seed_mismatches += 1
    if seed_mismatches:
        errors.append(f"incompatible paired method seeds: {seed_mismatches}")

    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "expected_rows": len(expected),
        "actual_rows": len(frame),
        "duplicates": duplicates,
        "missing_count": len(missing),
        "unexpected_count": len(unexpected),
        "failed_count": len(failed),
        "missing_examples": [list(key) for key in sorted(missing)[:20]],
        "unexpected_examples": [list(key) for key in sorted(unexpected)[:20]],
        "failed_examples": failed.head(20).to_dict(orient="records"),
    }


def validate_sidecars(run_dir: str, manifest: dict[str, Any]) -> dict[str, Any]:
    errors = []
    warnings = []
    paths = sorted(
        glob.glob(os.path.join(run_dir, "raw", "**", "*.parquet"), recursive=True)
    )
    specification = manifest["specification"]
    jobs = {
        (job["family_id"], job["setting_id"], job["scenario_id"]): job
        for job in specification["jobs"]
    }
    missing = 0
    incompatible = 0
    worker_git_commits = set()
    commit_mismatches = 0
    dirty_mismatches = 0
    for path in paths:
        sidecar_path = os.path.splitext(path)[0] + ".meta.json"
        if not os.path.exists(sidecar_path):
            missing += 1
            continue
        try:
            with open(sidecar_path, encoding="utf-8") as file:
                sidecar = json.load(file)
        except (OSError, json.JSONDecodeError):
            incompatible += 1
            continue
        worker_git_commit = sidecar.get("git_commit")
        if not isinstance(worker_git_commit, str) or not worker_git_commit:
            incompatible += 1
            continue
        worker_git_commits.add(worker_git_commit)
        if worker_git_commit != manifest.get("git_commit"):
            commit_mismatches += 1
        if sidecar.get("git_dirty") != manifest.get("git_dirty"):
            dirty_mismatches += 1
        job = jobs.get(
            (
                sidecar.get("family_id"),
                sidecar.get("setting_id"),
                sidecar.get("scenario_id"),
            )
        )
        compatible = (
            job is not None
            and sidecar.get("schema_version") == SCHEMA_VERSION
            and sidecar.get("run_id") == manifest["run_id"]
            and sidecar.get("experiment_id") == specification["experiment_id"]
            and sidecar.get("global_seed") == specification["global_seed"]
            and sidecar.get("replicates") == 1
            and sidecar.get("shards") == specification["replicates"]
            and sidecar.get("method_variants") == job["method_variants"]
            and sidecar.get("c_trunc") == job.get("c_trunc")
            and sidecar.get("dirichlet_kappa") == job.get("dirichlet_kappa")
        )
        if not compatible:
            incompatible += 1
    if missing:
        errors.append(f"missing worker manifests: {missing}")
    if incompatible:
        errors.append(f"incompatible worker manifests: {incompatible}")
    if commit_mismatches:
        errors.append(
            f"worker git commit differs from the run manifest: {commit_mismatches}"
        )
    if dirty_mismatches:
        warnings.append(
            "worker git dirty state differs from the run manifest for compatible "
            f"sidecars: {dirty_mismatches}"
        )
    return {
        "errors": errors,
        "warnings": warnings,
        "worker_git_commits": sorted(worker_git_commits),
        "worker_commit_mismatch_count": commit_mismatches,
        "worker_dirty_mismatch_count": dirty_mismatches,
    }


def validate_run(
    run_dir: str,
    *,
    reference_run_dir: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    manifest = load_manifest(run_dir)
    frame = load_extension_run(run_dir)
    if frame.empty:
        report = {
            "valid": False,
            "errors": ["no parquet outputs found"],
            "warnings": [],
            "expected_rows": len(expected_keys(manifest)),
            "actual_rows": 0,
        }
    else:
        report = validate_dataframe(frame, manifest)
        sidecars = validate_sidecars(run_dir, manifest)
        report["errors"].extend(sidecars["errors"])
        report["warnings"].extend(sidecars["warnings"])
        report.update(
            {
                key: value
                for key, value in sidecars.items()
                if key not in {"errors", "warnings"}
            }
        )

    reference_dir = reference_run_dir or manifest.get("reference", {}).get(
        "reference_dir"
    )
    report["reference_dir"] = os.path.abspath(reference_dir) if reference_dir else None
    report["reference_dir_source"] = (
        "override" if reference_run_dir is not None else "manifest"
    )
    if reference_dir:
        reference = validate_reference_run(
            reference_dir,
            manifest["specification"],
            include_dataset_checksums=True,
        )
    else:
        reference = {
            "valid": False,
            "errors": ["missing reference-run identity"],
            "warnings": [],
        }
    reference_checksums = reference.pop("_dataset_checksums", {})
    report["reference"] = reference
    report["warnings"].extend(
        f"reference: {warning}" for warning in reference.get("warnings", [])
    )
    if not reference["valid"]:
        report["errors"].append("reference-run validation failed")
    elif not frame.empty:
        checksum_mismatches = reference_checksum_mismatches(frame, reference_checksums)
        if checksum_mismatches:
            report["errors"].append(
                "extension/reference stored data checksum mismatches: "
                f"{checksum_mismatches}"
            )
    report["valid"] = not report["errors"]
    return frame, report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--reference-run-dir")
    args = parser.parse_args()
    try:
        frame, report = validate_run(
            args.run_dir, reference_run_dir=args.reference_run_dir
        )
    except Exception as error:
        frame = pd.DataFrame()
        report = {
            "valid": False,
            "errors": [f"validation could not read the run: {error!r}"],
            "warnings": [],
        }
    write_json(report, os.path.join(args.run_dir, "validation.json"))
    if not frame.empty:
        write_dataframe(
            summarize_results(frame),
            os.path.join(args.run_dir, "runtime_summary.parquet"),
        )
    if not report["valid"] and not args.allow_incomplete:
        raise SystemExit("Extension run is incomplete or invalid; see validation.json")


if __name__ == "__main__":
    main()
