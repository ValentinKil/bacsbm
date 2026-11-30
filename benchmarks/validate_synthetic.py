import argparse
import glob
import json
import os
from typing import Any

import pandas as pd

from benchmarks.aggregate_results import summarize_results
from benchmarks.io_utils import write_dataframe, write_json
from benchmarks.run_benchmark import SCHEMA_VERSION
from benchmarks.suites import default_suite, suite_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser.parse_args()


def expected_keys(
    replicates: int, suite: list[dict[str, Any]] | None = None
) -> set[tuple[str, int, str]]:
    keys = set()
    for scenario in suite if suite is not None else default_suite():
        variants = [v for v in scenario["method_variants"] if "paper" in v["groups"]]
        for replicate in range(replicates):
            keys.update(
                (scenario["scenario_id"], replicate, variant["name"])
                for variant in variants
            )
    return keys


def validate_dataframe(
    df: pd.DataFrame,
    replicates: int,
    suite: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    key_columns = ["scenario_id", "replicate", "method_variant"]
    missing_columns = sorted(
        set(key_columns + ["schema_version", "ok", "error"]) - set(df.columns)
    )
    if missing_columns:
        return {
            "valid": False,
            "errors": [f"missing columns: {missing_columns}"],
            "warnings": [],
        }

    errors = []
    duplicates = int(df.duplicated(key_columns).sum())
    if duplicates:
        errors.append(f"duplicate result keys: {duplicates}")

    schema_versions = sorted(df["schema_version"].dropna().unique().tolist())
    if schema_versions != [SCHEMA_VERSION]:
        errors.append(f"schema versions {schema_versions}, expected [{SCHEMA_VERSION}]")

    actual = set(df[key_columns].itertuples(index=False, name=None))
    expected = expected_keys(replicates, suite)
    missing = expected - actual
    unexpected = actual - expected
    if missing:
        errors.append(f"missing result keys: {len(missing)}")
    if unexpected:
        errors.append(f"unexpected result keys: {len(unexpected)}")

    failed = df.loc[~df["ok"], key_columns + ["error"]]
    if not failed.empty:
        errors.append(f"failed method runs: {len(failed)}")

    return {
        "valid": not errors,
        "errors": errors,
        "warnings": [],
        "expected_rows": len(expected),
        "actual_rows": len(df),
        "duplicates": duplicates,
        "missing_count": len(missing),
        "unexpected_count": len(unexpected),
        "failed_count": len(failed),
        "missing_examples": [list(key) for key in sorted(missing)[:20]],
        "unexpected_examples": [list(key) for key in sorted(unexpected)[:20]],
        "failed_examples": failed.head(20).to_dict(orient="records"),
    }


def load_run_manifest(run_dir: str) -> dict[str, Any]:
    run_manifest_path = os.path.join(run_dir, "run_manifest.json")
    if not os.path.exists(run_manifest_path):
        raise ValueError("missing run_manifest.json")
    try:
        with open(run_manifest_path, encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("unreadable run_manifest.json") from error


def validate_manifests(
    run_dir: str,
    df: pd.DataFrame,
    replicates: int,
    run_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    errors = []
    warnings = []
    try:
        run_manifest = run_manifest or load_run_manifest(run_dir)
    except ValueError as error:
        return {"errors": [str(error)], "warnings": []}

    if run_manifest.get("schema_version") != SCHEMA_VERSION:
        errors.append("run manifest schema version is incompatible")
    if run_manifest.get("replicates_per_scenario") != replicates:
        errors.append("run manifest replicate count is incompatible")
    if run_manifest.get("suite") != suite_manifest():
        warnings.append("run manifest suite differs from the current canonical suite")

    parquet_paths = sorted(
        glob.glob(os.path.join(run_dir, "raw", "**", "*.parquet"), recursive=True)
    )
    expected_commit = run_manifest.get("git_commit")
    expected_seed = run_manifest.get("global_seed")
    expected_run_id = run_manifest.get("run_id")
    paper_by_scenario = {
        scenario["scenario_id"]: sorted(
            (
                variant
                for variant in scenario["method_variants"]
                if "paper" in variant["groups"]
            ),
            key=lambda variant: variant["name"],
        )
        for scenario in run_manifest.get("suite", [])
    }

    missing_sidecars = []
    incompatible_sidecars = []
    dirty_mismatches = 0
    for parquet_path in parquet_paths:
        sidecar_path = os.path.splitext(parquet_path)[0] + ".meta.json"
        if not os.path.exists(sidecar_path):
            missing_sidecars.append(sidecar_path)
            continue
        try:
            with open(sidecar_path, encoding="utf-8") as file:
                sidecar = json.load(file)
        except (OSError, json.JSONDecodeError):
            incompatible_sidecars.append(sidecar_path)
            continue
        scenario_id = sidecar.get("scenario_id")
        compatible = (
            sidecar.get("schema_version") == SCHEMA_VERSION
            and sidecar.get("replicates") == 1
            and sidecar.get("global_seed") == expected_seed
            and sidecar.get("run_id") == expected_run_id
            and sidecar.get("git_commit") == expected_commit
            and sidecar.get("variant_group") == "paper"
            and sidecar.get("method_variants") == paper_by_scenario.get(scenario_id)
        )
        if not compatible:
            incompatible_sidecars.append(sidecar_path)
        elif sidecar.get("git_dirty") != run_manifest.get("git_dirty"):
            dirty_mismatches += 1

    if missing_sidecars:
        errors.append(f"missing worker manifests: {len(missing_sidecars)}")
    if incompatible_sidecars:
        errors.append(f"incompatible worker manifests: {len(incompatible_sidecars)}")
    if dirty_mismatches:
        warnings.append(
            "worker git dirty state differs from the run manifest for compatible "
            f"sidecars: {dirty_mismatches}"
        )

    if "run_id" in df and not df["run_id"].eq(expected_run_id).all():
        errors.append("result rows contain an incompatible run_id")
    if "global_seed" in df and not df["global_seed"].eq(expected_seed).all():
        errors.append("result rows contain an incompatible global_seed")
    return {
        "errors": errors,
        "warnings": warnings,
        "worker_dirty_mismatch_count": dirty_mismatches,
    }


def load_run(run_dir: str) -> pd.DataFrame:
    paths = sorted(
        glob.glob(os.path.join(run_dir, "raw", "**", "*.parquet"), recursive=True)
    )
    if not paths:
        raise ValueError(f"No parquet outputs found under {run_dir}/raw")
    columns = [
        "scenario_id",
        "replicate",
        "method_variant",
        "schema_version",
        "ok",
        "error",
        "c_trunc",
        "runtime_s",
        "covers_all",
        "final_width",
        "final_empty",
        "processor",
        "run_id",
        "global_seed",
    ]
    available = set(pd.read_parquet(paths[0]).columns)
    selected = [column for column in columns if column in available]
    return pd.concat(
        (pd.read_parquet(path, columns=selected) for path in paths),
        ignore_index=True,
    )


def main() -> None:
    args = parse_args()
    try:
        run_manifest = load_run_manifest(args.run_dir)
    except ValueError:
        run_manifest = None
    df = load_run(args.run_dir)
    suite = run_manifest.get("suite") if run_manifest else None
    report = validate_dataframe(df, args.replicates, suite)
    manifest_report = validate_manifests(
        args.run_dir, df, args.replicates, run_manifest
    )
    report["errors"].extend(manifest_report["errors"])
    report["warnings"].extend(manifest_report["warnings"])
    report.update(
        {
            key: value
            for key, value in manifest_report.items()
            if key not in {"errors", "warnings"}
        }
    )
    report["valid"] = not report["errors"]
    write_json(report, os.path.join(args.run_dir, "validation.json"))
    write_dataframe(
        summarize_results(df), os.path.join(args.run_dir, "runtime_summary.parquet")
    )
    if not report["valid"] and not args.allow_incomplete:
        raise SystemExit("Synthetic run is incomplete or invalid; see validation.json")


if __name__ == "__main__":
    main()
