"""Path-independent analysis for the truncation-parameter experiment."""

from __future__ import annotations

import argparse
import os
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmarks.aggregate_results import summarize_results
from benchmarks.io_utils import write_dataframe, write_json
from benchmarks.metrics import summarize_empty_rates
from benchmarks.postprocess_synthetic import _bootstrap_rng, summarize_curves
from benchmarks.validate_extension import validate_run

ORACLES = {"oracle_bernoulli", "oracle_beta", "oracle_beta_mixture"}
PLOT_FAMILIES = {
    "fast": [
        "empirical",
        "hedged_kelly",
        "oracle_bernoulli",
        "oracle_beta",
        "oracle_beta_mixture",
        "betel_good",
        "betel_bad",
        "betel_noninf",
        "retel_good",
        "retel_bad",
        "retel_noninf",
    ],
    "parametric": ["param_smc_good", "param_smc_bad", "param_smc_noninf"],
    "mdp": [
        "dirichlet_smc_good",
        "dirichlet_smc_bad",
        "dirichlet_smc_noninf",
    ],
}


def _stack(rows: pd.DataFrame, column: str) -> np.ndarray:
    return np.stack(rows[column].map(np.asarray).to_list())


def summarize_truncation_curves(frame: pd.DataFrame) -> pd.DataFrame:
    output = []
    family_by_method = (
        frame[["method_variant", "family_id"]]
        .drop_duplicates()
        .set_index("method_variant")["family_id"]
        .to_dict()
    )
    for (scenario_id, setting_id), subset in frame.groupby(
        ["scenario_id", "setting_id"]
    ):
        prepared = subset.copy()
        prepared["scenario_id"] = f"{scenario_id}::{setting_id}"
        curves = summarize_curves(prepared)
        curves["scenario_id"] = scenario_id
        curves["setting_id"] = setting_id
        curves["c_trunc"] = float(subset["c_trunc"].iloc[0])
        curves["family_id"] = curves["method_variant"].map(family_by_method)
        output.append(curves)
    return pd.concat(output, ignore_index=True)


def bootstrap_selected_times(
    frame: pd.DataFrame,
    times: tuple[int, ...] = (100, 1000),
    *,
    resamples: int = 1000,
    seed: int = 20261011,
) -> pd.DataFrame:
    if resamples < 1:
        raise ValueError("resamples must be positive")
    output = []
    for (scenario_id, setting_id), subset in frame.groupby(
        ["scenario_id", "setting_id"]
    ):
        oracle_name = next(
            name for name in subset["method_variant"].unique() if name in ORACLES
        )
        oracle = subset[subset["method_variant"] == oracle_name].sort_values(
            "replicate"
        )
        checkpoints = np.asarray(oracle.iloc[0]["checkpoints"], dtype=int)
        indices = [int(np.flatnonzero(checkpoints == time)[0]) for time in times]
        oracle_width = _stack(oracle, "width_at_checkpoints")[:, indices]
        oracle_empty = _stack(oracle, "empty_at_checkpoints").astype(bool)[:, indices]
        rng = _bootstrap_rng(seed, f"{scenario_id}::{setting_id}")
        weights = rng.multinomial(
            len(oracle), np.full(len(oracle), 1 / len(oracle)), size=resamples
        ).astype(float)
        for method_name, method in subset.groupby("method_variant"):
            method = method.sort_values("replicate")
            if not np.array_equal(
                method["replicate"].to_numpy(), oracle["replicate"].to_numpy()
            ):
                raise ValueError(
                    f"Unpaired replicates for {scenario_id}/{setting_id}/{method_name}"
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
            for column, time in enumerate(times):
                output.append(
                    {
                        "scenario_id": scenario_id,
                        "setting_id": setting_id,
                        "method_variant": method_name,
                        "time": time,
                        "width_ci_low": low[column],
                        "width_ci_high": high[column],
                        "bootstrap_resamples": resamples,
                        "bootstrap_seed": seed,
                    }
                )
    return pd.DataFrame(output)


def _method_label(name: str) -> str:
    replacements = {
        "empirical": "empirical",
        "hedged_kelly": "HC",
        "oracle_bernoulli": "oracle",
        "oracle_beta": "oracle",
        "oracle_beta_mixture": "oracle",
    }
    return replacements.get(name, name.replace("_", " "))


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


def write_figures(tables: pd.DataFrame, figure_dir: str) -> None:
    os.makedirs(figure_dir, exist_ok=True)
    scenarios = tables["scenario_id"].drop_duplicates().tolist()
    for time in (100, 1000):
        at_time = tables[tables["time"] == time]
        for family_id, methods in PLOT_FAMILIES.items():
            family = at_time[at_time["family_id"] == family_id]
            fig, axes = plt.subplots(
                3, len(scenarios), figsize=(4 * len(scenarios), 8), squeeze=False
            )
            for column, scenario_id in enumerate(scenarios):
                scenario = family[family["scenario_id"] == scenario_id]
                for method in methods:
                    values = scenario[scenario["method_variant"] == method].sort_values(
                        "c_trunc"
                    )
                    if values.empty:
                        continue
                    label = _method_label(method)
                    line = axes[0, column].plot(
                        values["c_trunc"],
                        values["oracle_normalized_width"],
                        marker="o",
                        label=label,
                    )[0]
                    color = line.get_color()
                    axes[0, column].fill_between(
                        values["c_trunc"],
                        values["width_ci_low"],
                        values["width_ci_high"],
                        color=color,
                        alpha=0.12,
                    )
                    axes[1, column].plot(
                        values["c_trunc"],
                        values["cumulative_miscoverage"],
                        marker="o",
                        color=color,
                    )
                    axes[1, column].fill_between(
                        values["c_trunc"],
                        values["miscoverage_ci_low"],
                        values["miscoverage_ci_high"],
                        color=color,
                        alpha=0.12,
                    )
                    axes[2, column].plot(
                        values["c_trunc"],
                        values["empty_rate"],
                        marker="o",
                        color=color,
                    )
                    axes[2, column].fill_between(
                        values["c_trunc"],
                        values["empty_ci_low"],
                        values["empty_ci_high"],
                        color=color,
                        alpha=0.12,
                    )
                axes[0, column].set_title(scenario_id)
                axes[0, column].axhline(1.0, color="0.4", linestyle="--", linewidth=0.8)
                axes[1, column].axhline(
                    0.1, color="black", linestyle="--", linewidth=0.8
                )
                for row in range(3):
                    axes[row, column].set_xlabel("c")
                    axes[row, column].set_xticks([0.5, 0.75, 0.9, 0.95, 0.99])
            axes[0, 0].set_ylabel("oracle-normalized mean width")
            axes[1, 0].set_ylabel("cumulative miscoverage")
            axes[2, 0].set_ylabel("empty-set rate")
            handles, labels = axes[0, 0].get_legend_handles_labels()
            if handles:
                fig.legend(
                    handles,
                    labels,
                    loc="upper center",
                    ncol=min(5, len(handles)),
                    frameon=False,
                )
            fig.tight_layout(rect=(0, 0, 1, 0.94))
            _save_figure(
                fig, os.path.join(figure_dir, f"truncation_{family_id}_n{time}.pdf")
            )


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
    if not report["valid"]:
        raise SystemExit(
            "Refusing scientific postprocessing for an incomplete run; "
            "see validation.json"
        )

    curves = summarize_truncation_curves(frame)
    intervals = bootstrap_selected_times(
        frame,
        resamples=args.bootstrap_resamples,
        seed=args.bootstrap_seed,
    )
    tables = curves[curves["time"].isin([100, 1000])].merge(
        intervals,
        on=["scenario_id", "setting_id", "method_variant", "time"],
        how="left",
        validate="one_to_one",
    )
    write_dataframe(curves, os.path.join(args.run_dir, "curve_summary.parquet"))
    write_dataframe(
        intervals, os.path.join(args.run_dir, "width_bootstrap_summary.parquet")
    )
    for time in (100, 1000):
        table = tables[tables["time"] == time]
        write_dataframe(table, os.path.join(args.run_dir, f"summary_n{time}.parquet"))
        write_dataframe(table, os.path.join(args.run_dir, f"summary_n{time}.csv"))
    caption = summarize_empty_rates("tab:truncation", tables["empty_rate"])
    write_dataframe(
        pd.DataFrame([caption]), os.path.join(args.run_dir, "caption_stats.csv")
    )
    audit_columns = [
        "scenario_id",
        "setting_id",
        "c_trunc",
        "family_id",
        "method_variant",
        "time",
        "n_total",
        "n_joint_nonempty",
        "cumulative_miscoverage",
        "miscoverage_ci_low",
        "miscoverage_ci_high",
        "miscoverage_exceeds_alpha",
        "empty_rate",
        "empty_ci_low",
        "empty_ci_high",
        "empty_exceeds_alpha",
        "oracle_empty_rate",
    ]
    write_dataframe(
        curves[audit_columns], os.path.join(args.run_dir, "audit_summary.parquet")
    )
    write_figures(tables, os.path.join(args.run_dir, "figures"))


if __name__ == "__main__":
    main()
