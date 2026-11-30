"""Validate and summarize the full certified-cellwise synthetic experiment."""

from __future__ import annotations

import argparse
import json
import os
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmarks.aggregate_results import summarize_results
from benchmarks.io_utils import write_dataframe, write_json
from benchmarks.metrics import summarize_empty_rates
from benchmarks.postprocess_synthetic import (
    _bootstrap_rng,
    _stack,
    _wilson,
    summarize_curves,
)
from benchmarks.reference_runs import _reference_file
from benchmarks.validate_extension import validate_run


def _pair_map(scenario_id: str) -> dict[str, str]:
    oracle = (
        "oracle_bernoulli"
        if scenario_id.startswith("bernoulli_")
        else "oracle_beta_mixture"
        if scenario_id == "beta_mixture_default"
        else "oracle_beta"
    )
    pairs = {
        "empirical_cellwise": "empirical",
        "empirical_default_cellwise": "empirical_default",
        f"{oracle}_cellwise": oracle,
        "universal_portfolio_interval": "universal_portfolio",
    }
    for method in ("param_smc", "dirichlet_smc", "betel", "retel"):
        for prior in ("good", "bad", "noninf"):
            pairs[f"{method}_{prior}_cellwise"] = f"{method}_{prior}"
    return pairs


def load_reference_rows(
    run_manifest: dict, reference_dir: str | None = None
) -> pd.DataFrame:
    specification = run_manifest["specification"]
    reference_dir = reference_dir or run_manifest["reference"]["reference_dir"]
    frames = []
    for scenario in specification["scenarios"]:
        required = specification["reference_method_variants"][scenario["scenario_id"]]
        for replicate in range(specification["replicates"]):
            path = _reference_file(reference_dir, scenario["scenario_idx"], replicate)
            frame = pd.read_parquet(path)
            frames.append(frame[frame["method_variant"].isin(required)])
    reference = pd.concat(frames, ignore_index=True)
    reference["result_source"] = "canonical_reference"
    return reference


def validate_pairing(new: pd.DataFrame, reference: pd.DataFrame) -> list[str]:
    errors = []
    new_by_key = new.set_index(["scenario_id", "replicate", "method_variant"])
    reference_by_key = reference.set_index(
        ["scenario_id", "replicate", "method_variant"]
    )
    for row in new.itertuples(index=False):
        base = _pair_map(row.scenario_id).get(row.method_variant)
        if base is None:
            continue
        base_key = (row.scenario_id, row.replicate, base)
        source = new_by_key if base_key in new_by_key.index else reference_by_key
        if base_key not in source.index:
            errors.append(f"missing paired base row: {base_key}")
            continue
        base_row = source.loc[base_key]
        if isinstance(base_row, pd.DataFrame):
            errors.append(f"duplicate paired base row: {base_key}")
            continue
        if row.data_sha256 != base_row["data_sha256"]:
            errors.append(f"paired data checksum mismatch: {base_key}")
        if tuple(row.method_seed_words) != tuple(base_row["method_seed_words"]):
            errors.append(f"paired method seed mismatch: {base_key}")
    return errors


def _paired_rows(
    certified: pd.DataFrame,
    base: pd.DataFrame,
    certified_name: str,
    base_name: str,
) -> pd.DataFrame:
    certified = certified.sort_values("replicate")
    base = base.sort_values("replicate")
    if not np.array_equal(
        certified["replicate"].to_numpy(), base["replicate"].to_numpy()
    ):
        raise ValueError(f"Unpaired replicates for {certified_name}/{base_name}")
    checkpoints = np.asarray(certified.iloc[0]["checkpoints"], dtype=int)
    base_checkpoints = np.asarray(base.iloc[0]["checkpoints"], dtype=int)
    if not np.array_equal(checkpoints, base_checkpoints):
        raise ValueError(f"Incompatible checkpoints for {certified_name}/{base_name}")
    certified_width = _stack(certified, "width_at_checkpoints")
    base_width = _stack(base, "width_at_checkpoints")
    certified_empty = _stack(certified, "empty_at_checkpoints").astype(bool)
    base_empty = _stack(base, "empty_at_checkpoints").astype(bool)
    certified_inside = _stack(certified, "inside_at_checkpoints").astype(bool)
    base_inside = _stack(base, "inside_at_checkpoints").astype(bool)
    joint = ~(certified_empty | base_empty)
    retained = joint.sum(axis=0)
    certified_mean = np.divide(
        (certified_width * joint).sum(axis=0),
        retained,
        out=np.full(len(checkpoints), np.nan),
        where=retained > 0,
    )
    base_mean = np.divide(
        (base_width * joint).sum(axis=0),
        retained,
        out=np.full(len(checkpoints), np.nan),
        where=retained > 0,
    )
    ratio = np.divide(
        certified_mean,
        base_mean,
        out=np.full(len(checkpoints), np.nan),
        where=base_mean > 0,
    )
    n_total = np.full(len(checkpoints), len(certified), dtype=int)
    certified_coverage = certified_inside.sum(axis=0)
    base_coverage = base_inside.sum(axis=0)
    cert_cov_lo, cert_cov_hi = _wilson(certified_coverage, n_total)
    base_cov_lo, base_cov_hi = _wilson(base_coverage, n_total)
    certified_empty_count = certified_empty.sum(axis=0)
    base_empty_count = base_empty.sum(axis=0)
    cert_empty_lo, cert_empty_hi = _wilson(certified_empty_count, n_total)
    base_empty_lo, base_empty_hi = _wilson(base_empty_count, n_total)
    return pd.DataFrame(
        {
            "time": checkpoints,
            "n_total": n_total,
            "n_joint_nonempty": retained,
            "certified_mean_width_joint_nonempty": certified_mean,
            "base_mean_width_joint_nonempty": base_mean,
            "certified_to_base_width_ratio": ratio,
            "certified_miscoverage": 1 - certified_coverage / n_total,
            "base_miscoverage": 1 - base_coverage / n_total,
            "miscoverage_difference": (base_coverage - certified_coverage) / n_total,
            "certified_miscoverage_ci_low": 1 - cert_cov_hi,
            "certified_miscoverage_ci_high": 1 - cert_cov_lo,
            "base_miscoverage_ci_low": 1 - base_cov_hi,
            "base_miscoverage_ci_high": 1 - base_cov_lo,
            "certified_empty_rate": certified_empty_count / n_total,
            "base_empty_rate": base_empty_count / n_total,
            "empty_rate_difference": (certified_empty_count - base_empty_count)
            / n_total,
            "certified_empty_ci_low": cert_empty_lo,
            "certified_empty_ci_high": cert_empty_hi,
            "base_empty_ci_low": base_empty_lo,
            "base_empty_ci_high": base_empty_hi,
        }
    )


def summarize_pairs(new: pd.DataFrame, combined: pd.DataFrame) -> pd.DataFrame:
    output = []
    for scenario_id, scenario_new in new.groupby("scenario_id"):
        scenario_all = combined[combined["scenario_id"] == scenario_id]
        for certified_name, base_name in _pair_map(scenario_id).items():
            certified = scenario_new[scenario_new["method_variant"] == certified_name]
            base = scenario_all[scenario_all["method_variant"] == base_name]
            pair = _paired_rows(certified, base, certified_name, base_name)
            pair.insert(0, "base_variant", base_name)
            pair.insert(0, "certified_variant", certified_name)
            pair.insert(0, "scenario_id", scenario_id)
            output.append(pair)
    return pd.concat(output, ignore_index=True)


def bootstrap_pairs(
    new: pd.DataFrame,
    combined: pd.DataFrame,
    *,
    resamples: int,
    seed: int,
    max_points: int = 80,
) -> pd.DataFrame:
    if resamples < 1:
        raise ValueError("resamples must be positive")
    output = []
    for scenario_id, scenario_new in new.groupby("scenario_id"):
        scenario_all = combined[combined["scenario_id"] == scenario_id]
        rng = _bootstrap_rng(seed, f"cellwise::{scenario_id}")
        n_replicates = scenario_new["replicate"].nunique()
        weights = rng.multinomial(
            n_replicates,
            np.full(n_replicates, 1 / n_replicates),
            size=resamples,
        ).astype(float)
        for certified_name, base_name in _pair_map(scenario_id).items():
            certified = scenario_new[
                scenario_new["method_variant"] == certified_name
            ].sort_values("replicate")
            base = scenario_all[
                scenario_all["method_variant"] == base_name
            ].sort_values("replicate")
            checkpoints = np.asarray(certified.iloc[0]["checkpoints"], dtype=int)
            if len(checkpoints) <= max_points:
                indices = np.arange(len(checkpoints))
            else:
                indices = (
                    np.unique(
                        np.rint(np.geomspace(1, len(checkpoints), max_points)).astype(
                            int
                        )
                    )
                    - 1
                )
            certified_width = _stack(certified, "width_at_checkpoints")[:, indices]
            base_width = _stack(base, "width_at_checkpoints")[:, indices]
            joint = ~(
                _stack(certified, "empty_at_checkpoints").astype(bool)[:, indices]
                | _stack(base, "empty_at_checkpoints").astype(bool)[:, indices]
            )
            numerator = weights @ np.where(joint, certified_width, 0.0)
            denominator = weights @ np.where(joint, base_width, 0.0)
            ratios = np.divide(
                numerator,
                denominator,
                out=np.full_like(numerator, np.nan),
                where=denominator > 0,
            )
            low, high = np.nanpercentile(ratios, [2.5, 97.5], axis=0)
            output.append(
                pd.DataFrame(
                    {
                        "scenario_id": scenario_id,
                        "certified_variant": certified_name,
                        "base_variant": base_name,
                        "time": checkpoints[indices],
                        "width_ratio_ci_low": low,
                        "width_ratio_ci_high": high,
                        "bootstrap_resamples": resamples,
                        "bootstrap_seed": seed,
                    }
                )
            )
    return pd.concat(output, ignore_index=True)


def summarize_runtime_pairs(new: pd.DataFrame, combined: pd.DataFrame) -> pd.DataFrame:
    output = []
    for scenario_id, scenario_new in new.groupby("scenario_id"):
        scenario_all = combined[combined["scenario_id"] == scenario_id]
        for certified_name, base_name in _pair_map(scenario_id).items():
            certified = scenario_new[scenario_new["method_variant"] == certified_name][
                ["replicate", "processor", "runtime_s"]
            ]
            base = scenario_all[scenario_all["method_variant"] == base_name][
                ["replicate", "processor", "runtime_s"]
            ]
            for certified_processor, certified_values in certified.groupby("processor"):
                for base_processor, base_values in base.groupby("processor"):
                    certified_runtime = certified_values["runtime_s"]
                    base_runtime = base_values["runtime_s"]
                    output.append(
                        {
                            "scenario_id": scenario_id,
                            "certified_variant": certified_name,
                            "base_variant": base_name,
                            "certified_processor": certified_processor,
                            "base_processor": base_processor,
                            "same_processor": certified_processor == base_processor,
                            "n_certified": len(certified_values),
                            "n_base": len(base_values),
                            "certified_median_runtime_s": certified_runtime.median(),
                            "base_median_runtime_s": base_runtime.median(),
                            "median_runtime_ratio": certified_runtime.median()
                            / base_runtime.median(),
                            "certified_mean_runtime_s": certified_runtime.mean(),
                            "base_mean_runtime_s": base_runtime.mean(),
                            "mean_runtime_ratio": certified_runtime.mean()
                            / base_runtime.mean(),
                            "certified_p95_runtime_s": certified_runtime.quantile(0.95),
                            "base_p95_runtime_s": base_runtime.quantile(0.95),
                            "p95_runtime_ratio": certified_runtime.quantile(0.95)
                            / base_runtime.quantile(0.95),
                        }
                    )
    return pd.DataFrame(output)


def _save_figure(fig: plt.Figure, path: str) -> None:
    fd, temporary = tempfile.mkstemp(
        prefix=f".{os.path.basename(path)}.", suffix=".pdf", dir=os.path.dirname(path)
    )
    os.close(fd)
    try:
        fig.savefig(temporary)
        os.replace(temporary, path)
    finally:
        plt.close(fig)
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_figures(pairs: pd.DataFrame, bands: pd.DataFrame, figure_dir: str) -> None:
    os.makedirs(figure_dir, exist_ok=True)
    families = {
        "empirical_oracle": ("empirical", "oracle_"),
        "parametric": ("param_smc_",),
        "mdp": ("dirichlet_smc_",),
        "etel": ("betel_", "retel_"),
        "up": ("universal_portfolio",),
    }
    scenarios = pairs["scenario_id"].drop_duplicates().tolist()
    for family, prefixes in families.items():
        selected = pairs[
            pairs["base_variant"].map(lambda name: name.startswith(prefixes))
        ]
        if selected.empty:
            continue
        fig, axes = plt.subplots(3, len(scenarios), figsize=(4 * len(scenarios), 9))
        axes = np.asarray(axes).reshape(3, len(scenarios))
        for column, scenario_id in enumerate(scenarios):
            scenario = selected[selected["scenario_id"] == scenario_id]
            for certified_name, values in scenario.groupby("certified_variant"):
                values = values.sort_values("time")
                label = certified_name.replace("_cellwise", "").replace("_", " ")
                line = axes[0, column].plot(
                    values["time"],
                    values["certified_to_base_width_ratio"],
                    label=label,
                )[0]
                interval = bands[
                    (bands["scenario_id"] == scenario_id)
                    & (bands["certified_variant"] == certified_name)
                ].sort_values("time")
                axes[0, column].fill_between(
                    interval["time"],
                    interval["width_ratio_ci_low"],
                    interval["width_ratio_ci_high"],
                    color=line.get_color(),
                    alpha=0.14,
                )
                axes[1, column].plot(
                    values["time"],
                    values["certified_miscoverage"],
                    color=line.get_color(),
                )
                axes[2, column].plot(
                    values["time"],
                    values["certified_empty_rate"],
                    color=line.get_color(),
                )
            axes[0, column].set_title(scenario_id)
            axes[0, column].axhline(1.0, color="0.4", linestyle="--", linewidth=0.8)
            axes[1, column].axhline(0.1, color="black", linestyle="--", linewidth=0.8)
            for row in range(3):
                axes[row, column].set_xscale("log")
                axes[row, column].set_xlabel("n")
        axes[0, 0].set_ylabel("certified/base conditional mean width")
        axes[1, 0].set_ylabel("certified cumulative miscoverage")
        axes[2, 0].set_ylabel("certified empty-set rate")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="upper center", frameon=False, ncol=4)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        _save_figure(fig, os.path.join(figure_dir, f"cellwise_{family}.pdf"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--reference-run-dir")
    parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261011)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        new, report = validate_run(
            args.run_dir, reference_run_dir=args.reference_run_dir
        )
    except Exception as error:
        new = pd.DataFrame()
        report = {
            "valid": False,
            "errors": [f"validation could not read the run: {error!r}"],
            "warnings": [],
        }
    if report["valid"]:
        manifest_path = os.path.join(args.run_dir, "run_manifest.json")
        with open(manifest_path, encoding="utf-8") as file:
            run_manifest = json.load(file)
        reference = load_reference_rows(run_manifest, args.reference_run_dir)
        pairing_errors = validate_pairing(new, reference)
        report["pairing_errors"] = pairing_errors
        if pairing_errors:
            report["errors"].append("pointwise/certified pairing validation failed")
            report["valid"] = False
    write_json(report, os.path.join(args.run_dir, "validation.json"))
    if not report["valid"]:
        raise SystemExit(
            "Refusing scientific postprocessing for an incomplete run; "
            "see validation.json"
        )

    new = new.copy()
    new["result_source"] = "cellwise_run"
    combined = pd.concat([reference, new], ignore_index=True, sort=False)
    curves = summarize_curves(combined)
    pairs = summarize_pairs(new, combined)
    bands = bootstrap_pairs(
        new,
        combined,
        resamples=args.bootstrap_resamples,
        seed=args.bootstrap_seed,
    )
    runtime = summarize_results(combined)
    runtime_pairs = summarize_runtime_pairs(new, combined)

    write_dataframe(curves, os.path.join(args.run_dir, "curve_summary.parquet"))
    write_dataframe(pairs, os.path.join(args.run_dir, "paired_curve_summary.parquet"))
    write_dataframe(
        bands, os.path.join(args.run_dir, "paired_bootstrap_summary.parquet")
    )
    write_dataframe(runtime, os.path.join(args.run_dir, "runtime_summary.parquet"))
    write_dataframe(
        runtime_pairs, os.path.join(args.run_dir, "runtime_comparison.parquet")
    )
    for time in (100, 1000):
        table = pairs[pairs["time"] == time]
        write_dataframe(table, os.path.join(args.run_dir, f"summary_n{time}.parquet"))
        write_dataframe(table, os.path.join(args.run_dir, f"summary_n{time}.csv"))
    reported = pairs[
        pairs["time"].isin([100, 1000])
        & pairs["certified_variant"].ne("empirical_default_cellwise")
    ]
    empty_columns = ["certified_empty_rate", "base_empty_rate"]
    captions = [
        summarize_empty_rates(
            f"tab:cellwise_certified_to_base_width_ratio_n{time}",
            reported.loc[reported["time"].eq(time), empty_columns].to_numpy().ravel(),
        )
        for time in (100, 1000)
    ]
    captions.append(
        summarize_empty_rates(
            "tab:cellwise_nonempty", reported[empty_columns].to_numpy().ravel()
        )
    )
    write_dataframe(
        pd.DataFrame(captions), os.path.join(args.run_dir, "caption_stats.csv")
    )
    audit_columns = [
        "scenario_id",
        "certified_variant",
        "base_variant",
        "time",
        "n_total",
        "n_joint_nonempty",
        "certified_miscoverage",
        "certified_miscoverage_ci_low",
        "certified_miscoverage_ci_high",
        "certified_empty_rate",
        "certified_empty_ci_low",
        "certified_empty_ci_high",
        "base_empty_rate",
    ]
    write_dataframe(
        pairs[audit_columns], os.path.join(args.run_dir, "audit_summary.parquet")
    )
    write_figures(pairs, bands, os.path.join(args.run_dir, "figures"))


if __name__ == "__main__":
    main()
