"""Validate and summarize the MDP concentration-parameter experiment."""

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
from benchmarks.postprocess_synthetic import _bootstrap_rng, _stack, summarize_curves
from benchmarks.reference_runs import _reference_file
from benchmarks.validate_extension import validate_run

ORACLES = {"oracle_bernoulli", "oracle_beta", "oracle_beta_mixture"}
KAPPAS = (5.0, 20.0, 50.0, 200.0)
PRIORS = ("good", "bad", "noninf")


def _oracle_name(scenario: pd.DataFrame) -> str:
    return next(name for name in scenario["method_variant"].unique() if name in ORACLES)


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
    is_mdp = reference["method_variant"].str.startswith("dirichlet_smc_")
    reference.loc[is_mdp, "experiment_id"] = "kappa"
    reference.loc[is_mdp, "family_id"] = "mdp"
    reference.loc[is_mdp, "setting_id"] = "kappa_50"
    reference.loc[is_mdp, "dirichlet_kappa"] = 50.0
    reference.loc[~is_mdp, "family_id"] = "control"
    reference.loc[~is_mdp, "setting_id"] = "external_control"
    return reference


def validate_pairing(new: pd.DataFrame, reference: pd.DataFrame) -> list[str]:
    errors = []
    canonical_mdp = reference[
        reference["method_variant"].str.startswith("dirichlet_smc_")
    ].set_index(["scenario_id", "replicate", "method_variant"])
    for row in new.itertuples(index=False):
        key = (row.scenario_id, row.replicate, row.method_variant)
        if key not in canonical_mdp.index:
            errors.append(f"missing canonical kappa=50 pair: {key}")
            continue
        paired = canonical_mdp.loc[key]
        if isinstance(paired, pd.DataFrame):
            errors.append(f"duplicate canonical kappa=50 pair: {key}")
            continue
        if row.data_sha256 != paired["data_sha256"]:
            errors.append(f"paired data checksum mismatch: {key}")
        if tuple(row.method_seed_words) != tuple(paired["method_seed_words"]):
            errors.append(f"paired method seed mismatch: {key}")
    return errors


def _analysis_groups(new: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for scenario_id in new["scenario_id"].drop_duplicates():
        scenario_reference = reference[reference["scenario_id"] == scenario_id]
        oracle = scenario_reference[scenario_reference["method_variant"].isin(ORACLES)]
        for setting_id, setting in new[new["scenario_id"] == scenario_id].groupby(
            "setting_id"
        ):
            copied_oracle = oracle.copy()
            copied_oracle["setting_id"] = setting_id
            copied_oracle["family_id"] = "mdp"
            copied_oracle["dirichlet_kappa"] = float(setting["dirichlet_kappa"].iloc[0])
            frames.extend([setting, copied_oracle])

        canonical = scenario_reference[
            scenario_reference["method_variant"].str.startswith("dirichlet_smc_")
        ]
        canonical_oracle = oracle.copy()
        canonical_oracle["setting_id"] = "kappa_50"
        canonical_oracle["family_id"] = "mdp"
        canonical_oracle["dirichlet_kappa"] = 50.0
        frames.extend([canonical, canonical_oracle])

        controls = scenario_reference[
            scenario_reference["method_variant"].eq("empirical")
        ]
        control_oracle = oracle.copy()
        control_oracle["setting_id"] = "external_control"
        control_oracle["family_id"] = "control"
        frames.extend([controls, control_oracle])
    return pd.concat(frames, ignore_index=True, sort=False)


def summarize_kappa_curves(groups: pd.DataFrame) -> pd.DataFrame:
    output = []
    for (scenario_id, setting_id), subset in groups.groupby(
        ["scenario_id", "setting_id"], sort=False
    ):
        prepared = subset.copy()
        prepared["scenario_id"] = f"{scenario_id}::{setting_id}"
        curves = summarize_curves(prepared)
        curves["scenario_id"] = scenario_id
        curves["setting_id"] = setting_id
        curves["family_id"] = subset["family_id"].iloc[0]
        curves["result_source"] = (
            "canonical_reference"
            if setting_id in {"kappa_50", "external_control"}
            else "kappa_run"
        )
        curves["dirichlet_kappa"] = (
            float(subset["dirichlet_kappa"].dropna().iloc[0])
            if subset["dirichlet_kappa"].notna().any()
            else np.nan
        )
        output.append(curves)
    return pd.concat(output, ignore_index=True)


def bootstrap_width_intervals(
    groups: pd.DataFrame,
    *,
    resamples: int,
    seed: int,
    max_points: int = 80,
) -> pd.DataFrame:
    if resamples < 1:
        raise ValueError("resamples must be positive")
    output = []
    for scenario_id, scenario in groups.groupby("scenario_id", sort=False):
        first = next(iter(scenario.groupby("setting_id")))[1]
        oracle_name = _oracle_name(first)
        oracle = first[first["method_variant"] == oracle_name].sort_values("replicate")
        checkpoints = np.asarray(oracle.iloc[0]["checkpoints"], dtype=int)
        if len(checkpoints) <= max_points:
            indices = np.arange(len(checkpoints))
        else:
            indices = (
                np.unique(
                    np.rint(np.geomspace(1, len(checkpoints), max_points)).astype(int)
                )
                - 1
            )
            mandatory = np.flatnonzero(np.isin(checkpoints, [100, 1000]))
            indices = np.unique(np.concatenate([indices, mandatory]))
        rng = _bootstrap_rng(seed, f"kappa::{scenario_id}")
        weights = rng.multinomial(
            len(oracle), np.full(len(oracle), 1 / len(oracle)), size=resamples
        ).astype(float)

        for setting_id, subset in scenario.groupby("setting_id", sort=False):
            setting_oracle = subset[
                subset["method_variant"] == oracle_name
            ].sort_values("replicate")
            oracle_width = _stack(setting_oracle, "width_at_checkpoints")[:, indices]
            oracle_empty = _stack(setting_oracle, "empty_at_checkpoints").astype(bool)[
                :, indices
            ]
            for method_name, method in subset.groupby("method_variant"):
                if method_name == oracle_name:
                    continue
                method = method.sort_values("replicate")
                if not np.array_equal(
                    method["replicate"].to_numpy(),
                    setting_oracle["replicate"].to_numpy(),
                ):
                    raise ValueError(
                        "Unpaired replicates for "
                        f"{scenario_id}/{setting_id}/{method_name}"
                    )
                width = _stack(method, "width_at_checkpoints")[:, indices]
                empty = _stack(method, "empty_at_checkpoints").astype(bool)[:, indices]
                joint = ~(empty | oracle_empty)
                numerator = weights @ np.where(joint, width, 0.0)
                denominator = weights @ np.where(joint, oracle_width, 0.0)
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
                            "setting_id": setting_id,
                            "method_variant": method_name,
                            "time": checkpoints[indices],
                            "width_ci_low": low,
                            "width_ci_high": high,
                            "bootstrap_resamples": resamples,
                            "bootstrap_seed": seed,
                        }
                    )
                )
    return pd.concat(output, ignore_index=True)


def summarize_runtime_comparisons(combined: pd.DataFrame) -> pd.DataFrame:
    output = []
    mdp = combined[combined["method_variant"].str.startswith("dirichlet_smc_")]
    for (scenario_id, method_name), method in mdp.groupby(
        ["scenario_id", "method_variant"]
    ):
        reference = method[method["dirichlet_kappa"].eq(50.0)]
        for kappa, candidate in method.groupby("dirichlet_kappa"):
            common_processors = sorted(
                set(candidate["processor"].dropna())
                & set(reference["processor"].dropna())
            )
            for processor in common_processors:
                values = candidate[candidate["processor"] == processor]["runtime_s"]
                baseline = reference[reference["processor"] == processor]["runtime_s"]
                output.append(
                    {
                        "scenario_id": scenario_id,
                        "method_variant": method_name,
                        "dirichlet_kappa": float(kappa),
                        "reference_kappa": 50.0,
                        "processor": processor,
                        "result_source": candidate["result_source"].iloc[0],
                        "reference_result_source": "canonical_reference",
                        "n_runs": len(values),
                        "n_reference_runs": len(baseline),
                        "median_runtime_s": values.median(),
                        "reference_median_runtime_s": baseline.median(),
                        "median_runtime_ratio": values.median() / baseline.median(),
                        "mean_runtime_s": values.mean(),
                        "reference_mean_runtime_s": baseline.mean(),
                        "mean_runtime_ratio": values.mean() / baseline.mean(),
                        "p95_runtime_s": values.quantile(0.95),
                        "reference_p95_runtime_s": baseline.quantile(0.95),
                        "p95_runtime_ratio": values.quantile(0.95)
                        / baseline.quantile(0.95),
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


def _plot_metrics(
    axes: np.ndarray,
    curves: pd.DataFrame,
    bands: pd.DataFrame,
    scenario_id: str,
    method_name: str,
) -> None:
    scenario = curves[
        (curves["scenario_id"] == scenario_id)
        & (curves["method_variant"] == method_name)
    ]
    for setting_id, values in scenario.groupby("setting_id"):
        values = values.sort_values("time")
        if setting_id == "external_control":
            label = "empirical (external reference)"
            line = axes[0].plot(
                values["time"],
                values["oracle_normalized_width"],
                linestyle="--",
                color="black",
                label=label,
            )[0]
        else:
            kappa = int(values["dirichlet_kappa"].iloc[0])
            suffix = " (reference)" if kappa == 50 else ""
            line = axes[0].plot(
                values["time"],
                values["oracle_normalized_width"],
                label=rf"$\kappa={kappa:g}${suffix}",
            )[0]
        interval = bands[
            (bands["scenario_id"] == scenario_id)
            & (bands["setting_id"] == setting_id)
            & (bands["method_variant"] == method_name)
        ].sort_values("time")
        axes[0].fill_between(
            interval["time"],
            interval["width_ci_low"],
            interval["width_ci_high"],
            color=line.get_color(),
            alpha=0.12,
        )
        axes[1].plot(
            values["time"],
            values["cumulative_miscoverage"],
            color=line.get_color(),
            linestyle=line.get_linestyle(),
        )
        axes[1].fill_between(
            values["time"],
            values["miscoverage_ci_low"],
            values["miscoverage_ci_high"],
            color=line.get_color(),
            alpha=0.08,
        )
        axes[2].plot(
            values["time"],
            values["empty_rate"],
            color=line.get_color(),
            linestyle=line.get_linestyle(),
        )
        axes[2].fill_between(
            values["time"],
            values["empty_ci_low"],
            values["empty_ci_high"],
            color=line.get_color(),
            alpha=0.08,
        )


def write_figures(curves: pd.DataFrame, bands: pd.DataFrame, figure_dir: str) -> None:
    os.makedirs(figure_dir, exist_ok=True)
    scenarios = curves["scenario_id"].drop_duplicates().tolist()
    for prior in PRIORS:
        method_name = f"dirichlet_smc_{prior}"
        plot_curves = pd.concat(
            [
                curves[curves["method_variant"] == method_name],
                curves[curves["method_variant"] == "empirical"],
            ],
            ignore_index=True,
        )
        plot_bands = pd.concat(
            [
                bands[bands["method_variant"] == method_name],
                bands[bands["method_variant"] == "empirical"],
            ],
            ignore_index=True,
        )
        fig, axes = plt.subplots(3, len(scenarios), figsize=(12, 8), squeeze=False)
        for column, scenario_id in enumerate(scenarios):
            _plot_metrics(
                axes[:, column], plot_curves, plot_bands, scenario_id, method_name
            )
            _plot_metrics(
                axes[:, column], plot_curves, plot_bands, scenario_id, "empirical"
            )
            axes[0, column].set_title(scenario_id)
            axes[0, column].axhline(1.0, color="0.4", linestyle=":", linewidth=0.8)
            axes[1, column].axhline(0.1, color="0.4", linestyle=":", linewidth=0.8)
            for row in range(3):
                axes[row, column].set_xscale("log")
                axes[row, column].set_xlabel("n")
        axes[0, 0].set_ylabel("oracle-normalized mean width")
        axes[1, 0].set_ylabel("cumulative miscoverage")
        axes[2, 0].set_ylabel("empty-set rate")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        _save_figure(fig, os.path.join(figure_dir, f"kappa_{prior}_curves.pdf"))

    for time in (100, 1000):
        selected = curves[curves["time"] == time]
        selected_bands = bands[bands["time"] == time]
        fig, axes = plt.subplots(3, len(scenarios), figsize=(12, 8), squeeze=False)
        for column, scenario_id in enumerate(scenarios):
            empirical = selected[
                (selected["scenario_id"] == scenario_id)
                & (selected["method_variant"] == "empirical")
            ].iloc[0]
            for row, metric in enumerate(
                ("oracle_normalized_width", "cumulative_miscoverage", "empty_rate")
            ):
                axes[row, column].axhline(
                    empirical[metric],
                    color="black",
                    linestyle="--",
                    label="empirical (external reference)" if row == 0 else None,
                )
            for prior in PRIORS:
                method_name = f"dirichlet_smc_{prior}"
                values = selected[
                    (selected["scenario_id"] == scenario_id)
                    & (selected["method_variant"] == method_name)
                ].sort_values("dirichlet_kappa")
                line = axes[0, column].plot(
                    values["dirichlet_kappa"],
                    values["oracle_normalized_width"],
                    marker="o",
                    label=prior,
                )[0]
                interval = (
                    selected_bands[
                        (selected_bands["scenario_id"] == scenario_id)
                        & (selected_bands["method_variant"] == method_name)
                    ]
                    .merge(values[["setting_id", "dirichlet_kappa"]], on="setting_id")
                    .sort_values("dirichlet_kappa")
                )
                axes[0, column].fill_between(
                    interval["dirichlet_kappa"],
                    interval["width_ci_low"],
                    interval["width_ci_high"],
                    color=line.get_color(),
                    alpha=0.12,
                )
                axes[1, column].plot(
                    values["dirichlet_kappa"],
                    values["cumulative_miscoverage"],
                    marker="o",
                    color=line.get_color(),
                )
                axes[2, column].plot(
                    values["dirichlet_kappa"],
                    values["empty_rate"],
                    marker="o",
                    color=line.get_color(),
                )
            axes[0, column].set_title(scenario_id)
            axes[0, column].axhline(1.0, color="0.4", linestyle=":", linewidth=0.8)
            axes[1, column].axhline(0.1, color="0.4", linestyle=":", linewidth=0.8)
            for row in range(3):
                axes[row, column].set_xscale("log")
                axes[row, column].set_xticks(KAPPAS, labels=["5", "20", "50", "200"])
                axes[row, column].set_xlabel(r"$\kappa$")
        axes[0, 0].set_ylabel("oracle-normalized mean width")
        axes[1, 0].set_ylabel("cumulative miscoverage")
        axes[2, 0].set_ylabel("empty-set rate")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        _save_figure(fig, os.path.join(figure_dir, f"kappa_n{time}.pdf"))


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
            args.run_dir,
            reference_run_dir=args.reference_run_dir,
        )
    except Exception as error:
        new = pd.DataFrame()
        report = {
            "valid": False,
            "errors": [f"validation could not read the run: {error!r}"],
            "warnings": [],
        }
    if report["valid"]:
        with open(
            os.path.join(args.run_dir, "run_manifest.json"), encoding="utf-8"
        ) as file:
            run_manifest = json.load(file)
        reference = load_reference_rows(run_manifest, args.reference_run_dir)
        pairing_errors = validate_pairing(new, reference)
        report["pairing_errors"] = pairing_errors
        if pairing_errors:
            report["errors"].append("cross-kappa seed/checksum pairing failed")
            report["valid"] = False
    write_json(report, os.path.join(args.run_dir, "validation.json"))
    if not report["valid"]:
        raise SystemExit(
            "Refusing scientific postprocessing for an incomplete run; "
            "see validation.json"
        )

    new = new.copy()
    new["result_source"] = "kappa_run"
    combined = pd.concat([new, reference], ignore_index=True, sort=False)
    groups = _analysis_groups(new, reference)
    curves = summarize_kappa_curves(groups)
    bands = bootstrap_width_intervals(
        groups,
        resamples=args.bootstrap_resamples,
        seed=args.bootstrap_seed,
    )
    runtime = summarize_results(combined)
    runtime_comparisons = summarize_runtime_comparisons(combined)

    write_dataframe(curves, os.path.join(args.run_dir, "curve_summary.parquet"))
    write_dataframe(
        bands, os.path.join(args.run_dir, "width_bootstrap_summary.parquet")
    )
    write_dataframe(runtime, os.path.join(args.run_dir, "runtime_summary.parquet"))
    write_dataframe(
        runtime_comparisons,
        os.path.join(args.run_dir, "runtime_comparison.parquet"),
    )
    tables = curves.merge(
        bands,
        on=["scenario_id", "setting_id", "method_variant", "time"],
        how="left",
    )
    for time in (100, 1000):
        table = tables[tables["time"] == time]
        write_dataframe(table, os.path.join(args.run_dir, f"summary_n{time}.parquet"))
        write_dataframe(table, os.path.join(args.run_dir, f"summary_n{time}.csv"))
    reported = tables[
        tables["time"].isin([100, 1000])
        & (
            tables["method_variant"].str.startswith("dirichlet_smc")
            | tables["setting_id"].eq("external_control")
        )
    ]
    caption = summarize_empty_rates("tab:kappa", reported["empty_rate"])
    write_dataframe(
        pd.DataFrame([caption]), os.path.join(args.run_dir, "caption_stats.csv")
    )
    audit_columns = [
        "scenario_id",
        "setting_id",
        "result_source",
        "dirichlet_kappa",
        "method_variant",
        "time",
        "n_total",
        "n_joint_nonempty",
        "oracle_normalized_width",
        "cumulative_miscoverage",
        "miscoverage_ci_low",
        "miscoverage_ci_high",
        "empty_rate",
        "empty_ci_low",
        "empty_ci_high",
    ]
    write_dataframe(
        curves[audit_columns], os.path.join(args.run_dir, "audit_summary.parquet")
    )
    write_figures(curves, bands, os.path.join(args.run_dir, "figures"))


if __name__ == "__main__":
    main()
