"""Summarize and plot the PPI experiments."""

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.stats import rankdata

# Make the documented ``python applications/ppi/analyze_results.py`` work.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from applications.ppi.config import (  # noqa: E402
    ALL_METHODS,
    BASELINE_METHODS,
    BAYES_METHODS,
    DATASETS,
    METHOD_GROUPS,
)
from applications.ppi.data import sha256_file  # noqa: E402
from benchmarks.metrics import summarize_empty_rates  # noqa: E402

HERE = Path(__file__).parent

DISPLAY_NAMES = {
    "precise": "PRECiSE (classical)",
    "up": "UP (classical)",
    "empirical": "Empirical (classical)",
    "hedged_kelly": "HC (classical)",
    "ppi_precise": "PRECiSE",
    "ppi_up": "UP",
    "ppi_empirical": "Empirical",
    "ppi_hedged_kelly": "HC",
    "ppi_parametric": "Parametric",
    "ppi_mdp": "MDP",
    "ppi_betel": "BETEL",
    "ppi_retel": "RETEL",
}

METHOD_COLORS = {
    "empirical": "#ff7f0e",
    "ppi_empirical": "#ff7f0e",
    "up": "#2ca02c",
    "ppi_up": "#2ca02c",
    "ppi_mdp": "#d62728",
    "ppi_betel": "#9467bd",
    "ppi_retel": "#8c564b",
    "ppi_parametric": "#e377c2",
    "hedged_kelly": "#1f77b4",
    "ppi_hedged_kelly": "#1f77b4",
    "precise": "#17becf",
    "ppi_precise": "#17becf",
}

FIGURE_2_METHODS = (
    "up",
    "ppi_up",
    "ppi_empirical",
    "ppi_mdp",
    "ppi_betel",
    "ppi_retel",
)
FIGURE_9_METHODS = (
    "up",
    "empirical",
    "precise",
    "hedged_kelly",
    "ppi_up",
    "ppi_empirical",
    "ppi_precise",
    "ppi_hedged_kelly",
    "ppi_mdp",
    "ppi_betel",
    "ppi_retel",
    "ppi_parametric",
)
TABLE_1B_METHODS = (
    "ppi_mdp",
    "ppi_betel",
    "ppi_retel",
    "ppi_empirical",
    "ppi_up",
)


@dataclass(frozen=True)
class Results:
    path: Path
    bounds: np.ndarray
    methods: tuple[str, ...]
    runtimes: np.ndarray | None = None
    prediction_mean_se: np.ndarray | None = None


def load_results(path: Path) -> Results:
    """Load a result written by the maintained experiment runner."""
    path = Path(path)
    with np.load(path) as archive:
        bounds = np.asarray(archive["bounds"], dtype=float)
        methods = tuple(str(name) for name in archive["method_names"])
        runtimes = np.asarray(archive["runtime_seconds"], dtype=float)
        prediction_mean_se = np.asarray(
            archive["unlabeled_prediction_standard_error"], dtype=float
        )

    if bounds.ndim != 4 or bounds.shape[-1] != 2:
        raise ValueError(f"{path} bounds must have shape (repetitions, methods, n, 2)")
    if bounds.shape[1] != len(methods) or len(set(methods)) != len(methods):
        raise ValueError(f"{path} has invalid method names")
    if not np.all(np.isfinite(bounds)):
        raise ValueError(f"{path} contains non-finite confidence bounds")
    if runtimes.shape != bounds.shape[:2]:
        raise ValueError(f"{path} has invalid runtimes")
    if prediction_mean_se.shape != bounds.shape[:1]:
        raise ValueError(f"{path} has invalid prediction-mean standard errors")
    return Results(path, bounds, methods, runtimes, prediction_mean_se)


def validate_runner_result(
    results: Results,
    *,
    dataset: str,
    prior_regime: str,
    expected_methods: tuple[str, ...],
) -> None:
    """Validate result integrity and completeness against its own manifest."""
    manifest_path = results.path.with_suffix(".json")
    if not manifest_path.exists():
        raise ValueError(f"missing manifest for {results.path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("results_sha256") != sha256_file(results.path):
        raise ValueError(f"checksum mismatch for {results.path}")

    arguments = manifest.get("arguments", {})
    method_group = arguments.get("method_group")
    if (
        arguments.get("dataset") != dataset
        or arguments.get("prior_regime") != prior_regime
        or METHOD_GROUPS.get(method_group) != results.methods
        or results.methods != expected_methods
    ):
        raise ValueError(f"{results.path} has incompatible metadata")

    repetitions = arguments.get("repetitions")
    global_seed = arguments.get("global_seed")
    if not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError(f"{results.path} has invalid repetitions")
    if not isinstance(global_seed, int) or global_seed < 0:
        raise ValueError(f"{results.path} has an invalid global seed")

    with np.load(results.path) as archive:
        replicate_ids = np.asarray(archive["replicate_ids"])
        data_seeds = np.asarray(archive["data_seed_entropy"])
    expected_data_seeds = np.column_stack(
        (np.full(repetitions, global_seed), np.arange(repetitions))
    )
    if (
        results.bounds.shape[0] != repetitions
        or not np.array_equal(replicate_ids, np.arange(repetitions))
        or not np.array_equal(data_seeds, expected_data_seeds)
    ):
        raise ValueError(f"{results.path} has incomplete or unpaired repetitions")


def _assert_paired(first: Results, second: Results) -> None:
    with np.load(first.path) as left, np.load(second.path) as right:
        for key in ("replicate_ids", "data_seed_entropy"):
            if not np.array_equal(left[key], right[key]):
                raise ValueError(f"{first.path} and {second.path} differ in {key}")


def combine_method_groups(bayes: Results, baselines: Results) -> Results:
    """Join Bayes-only and baseline-only results on paired replicates."""
    _assert_paired(bayes, baselines)
    if bayes.methods != BAYES_METHODS:
        raise ValueError(f"{bayes.path} does not contain exactly the Bayes methods")
    if baselines.methods != BASELINE_METHODS:
        raise ValueError(f"{baselines.path} does not contain exactly the baselines")
    if bayes.bounds.shape[2:] != baselines.bounds.shape[2:]:
        raise ValueError(f"{bayes.path} and {baselines.path} differ in sample size")

    def column(values_by_group, method):
        for results, values in zip((bayes, baselines), values_by_group):
            if method in results.methods:
                return values[:, results.methods.index(method)]

    bounds = np.stack(
        [column((bayes.bounds, baselines.bounds), m) for m in ALL_METHODS], axis=1
    )
    runtimes = None
    if bayes.runtimes is not None and baselines.runtimes is not None:
        runtimes = np.stack(
            [column((bayes.runtimes, baselines.runtimes), m) for m in ALL_METHODS],
            axis=1,
        )
    return Results(bayes.path, bounds, ALL_METHODS, runtimes, bayes.prediction_mean_se)


def confidence_set_widths(bounds: np.ndarray) -> np.ndarray:
    """Return CS widths, assigning width zero to empty sets."""
    return np.maximum(bounds[..., 1] - bounds[..., 0], 0.0)


def stopping_times(
    bounds: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return one-based stopping times and a separate non-rejection indicator."""
    rejected = bounds[..., 0] > threshold
    any_rejection = rejected.any(axis=-1)
    times = np.where(any_rejection, rejected.argmax(axis=-1) + 1, bounds.shape[-2])
    return times, ~any_rejection


def caption_stats(
    galaxies: Results, attributedqa: Results, bad_prior: Results
) -> list[dict]:
    final_rates = []
    for results in (galaxies, attributedqa):
        bounds = results.bounds[:, :, -1]
        final_rates.append(
            dict(zip(results.methods, (bounds[..., 0] > bounds[..., 1]).mean(axis=0)))
        )

    def at_stop(results: Results) -> np.ndarray:
        times, _ = stopping_times(results.bounds, 0.0)
        empty = results.bounds[..., 0] > results.bounds[..., 1]
        empty_at_stop = np.take_along_axis(empty, (times - 1)[..., None], axis=-1)
        return empty_at_stop.mean(axis=0).ravel()

    stopping_rates = at_stop(attributedqa)
    return [
        summarize_empty_rates(
            "figure_2", [rates[m] for rates in final_rates for m in FIGURE_2_METHODS]
        ),
        summarize_empty_rates(
            "figure_9", [rates[m] for rates in final_rates for m in FIGURE_9_METHODS]
        ),
        summarize_empty_rates(
            "tab:ppi_attributedqa_test",
            [stopping_rates[attributedqa.methods.index(m)] for m in TABLE_1B_METHODS],
        ),
        summarize_empty_rates("tab:ppi_attributedqa_test_full", stopping_rates),
        summarize_empty_rates("tab:ppi_bad_prior", at_stop(bad_prior)),
    ]


def _standard_error(values: np.ndarray) -> np.ndarray:
    if values.shape[0] < 2:
        return np.full(values.shape[1:], np.nan)
    return np.std(values, axis=0, ddof=1) / np.sqrt(values.shape[0])


def stopping_summary(
    results: Results, threshold: float, reference_method: str | None = None
) -> list[dict]:
    times, non_rejection = stopping_times(results.bounds, threshold)
    ranks = rankdata(times, axis=1, method="average")
    time_se = _standard_error(times)
    rank_se = _standard_error(ranks)
    reference = results.methods.index(reference_method) if reference_method else None
    rows = []
    for j, method in enumerate(results.methods):
        row = {
            "method": method,
            "mean_labels": float(np.mean(times[:, j])),
            "se_labels": float(time_se[j]),
            "mean_rank": float(np.mean(ranks[:, j])),
            "se_rank": float(rank_se[j]),
            "non_rejection_rate": float(np.mean(non_rejection[:, j])),
        }
        if reference is not None:
            row.update(
                wins=int(np.sum(times[:, j] < times[:, reference])),
                ties=int(np.sum(times[:, j] == times[:, reference])),
                losses=int(np.sum(times[:, j] > times[:, reference])),
            )
        rows.append(row)
    return rows


def empty_set_rows(results: Results, dataset: str, regime: str):
    empty = results.bounds[..., 0] > results.bounds[..., 1]
    first = np.where(empty.any(axis=-1), empty.argmax(axis=-1) + 1, -1)
    summaries = []
    replicates = []
    trajectories = []
    for j, method in enumerate(results.methods):
        observed = first[:, j][first[:, j] >= 0]
        summaries.append(
            {
                "dataset": dataset,
                "prior_regime": regime,
                "method": method,
                "ever_empty_rate": float(empty[:, j].any(axis=-1).mean()),
                "final_empty_rate": float(empty[:, j, -1].mean()),
                "median_first_empty_time": (
                    float(np.median(observed)) if len(observed) else ""
                ),
            }
        )
        replicates.extend(
            {
                "dataset": dataset,
                "prior_regime": regime,
                "method": method,
                "replicate": replicate,
                "first_empty_time": int(value) if value >= 0 else "",
            }
            for replicate, value in enumerate(first[:, j])
        )
        trajectories.extend(
            {
                "dataset": dataset,
                "prior_regime": regime,
                "method": method,
                "n": n + 1,
                "empty_rate": float(empty[:, j, n].mean()),
            }
            for n in range(empty.shape[-1])
        )
    return summaries, replicates, trajectories


def runtime_rows(results: Results, dataset: str, regime: str) -> list[dict]:
    if results.runtimes is None:
        return []
    standard_errors = _standard_error(results.runtimes)
    return [
        {
            "dataset": dataset,
            "prior_regime": regime,
            "method": method,
            "mean_seconds": float(results.runtimes[:, j].mean()),
            "se_seconds": float(standard_errors[j]),
            "total_seconds": float(results.runtimes[:, j].sum()),
        }
        for j, method in enumerate(results.methods)
    ]


def prediction_uncertainty_rows(
    results: Results, dataset: str, regime: str
) -> list[dict]:
    if results.prediction_mean_se is None:
        return []
    mean_prediction_se = float(results.prediction_mean_se.mean())
    final_widths = confidence_set_widths(results.bounds)[..., -1].mean(axis=0)
    return [
        {
            "dataset": dataset,
            "prior_regime": regime,
            "method": method,
            "mean_prediction_mean_se": mean_prediction_se,
            "mean_final_cs_width": float(final_widths[j]),
            "prediction_se_to_final_width": float(mean_prediction_se / final_widths[j]),
        }
        for j, method in enumerate(results.methods)
    ]


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot_widths(
    path: Path,
    galaxies: Results,
    attributedqa: Results,
    methods: tuple[str, ...],
    legend_rows: int = 1,
    height: float = 3.2,
) -> None:
    import matplotlib

    matplotlib.rc_file(HERE / "matplotlibrc")

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.0, height))
    for axis, results, dataset, title in zip(
        axes,
        (galaxies, attributedqa),
        ("galaxies", "attributedqa"),
        ("Galaxies", "AttributedQA"),
    ):
        method_index = {method: j for j, method in enumerate(results.methods)}
        widths = confidence_set_widths(results.bounds).mean(axis=0)
        x = np.arange(1, results.bounds.shape[-2] + 1)
        for method in methods:
            if method in method_index:
                axis.plot(
                    x,
                    widths[method_index[method]],
                    label=DISPLAY_NAMES[method],
                    color=METHOD_COLORS[method],
                    linewidth=0.6,
                    linestyle="-" if method.startswith("ppi_") else "--",
                )
        n_unlabeled = DATASETS[dataset].unlabeled_sample_size
        axis.set(
            xscale="log",
            yscale="log",
            xlabel=r"$n$",
            title=rf"{title} ($N={n_unlabeled}$)",
        )
    axes[0].set_ylabel(r"$\log \mathrm{vol}(\mathcal{C}_{\alpha,n})$")
    handles, labels = axes[-1].get_legend_handles_labels()
    ncol = -(-len(labels) // legend_rows)
    fig.legend(handles, labels, loc="lower center", ncol=ncol, fontsize=7)
    legend_inches = 0.16 * (legend_rows + 1)
    fig.tight_layout(rect=(0, legend_inches / height, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _write_report(
    path: Path,
    inputs: list[tuple[str, str, Results]],
    empty_summaries: list[dict],
) -> None:
    lines = [
        "# PPI result audit",
        "",
        "Canonical summaries use one-based stopping times, cap non-rejections at "
        "the label budget, use average ranks for ties, and use sample standard "
        "errors (`ddof=1`). Empty confidence sets have `lower > upper` and width zero.",
        "",
        "## Inputs",
        "",
    ]
    for dataset, regime, results in inputs:
        lines.append(
            f"- {dataset} ({regime}): `{results.path}`, "
            f"{results.bounds.shape[0]} repetitions"
        )
    nonzero = [row for row in empty_summaries if row["ever_empty_rate"]]
    lines.extend(["", "## Empty confidence sets", ""])
    if nonzero:
        for row in nonzero:
            lines.append(
                f"- {row['dataset']} / {row['method']}: "
                f"ever {row['ever_empty_rate']:.1%}, final "
                f"{row['final_empty_rate']:.1%}."
            )
    else:
        lines.append("No empty confidence sets were observed.")
    lines.extend(
        [
            "",
            "Full trajectories and per-repetition first-empty times are in the "
            "corresponding CSV files.",
            "",
            "## Runtime and prediction-pool uncertainty",
            "",
            "These quantities are written to the corresponding CSV files.",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def analyze(
    galaxies_bayes_path: Path,
    attributedqa_bayes_path: Path,
    attributedqa_bad_path: Path,
    galaxies_baselines_path: Path,
    attributedqa_baselines_path: Path,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    galaxies_bayes = load_results(galaxies_bayes_path)
    galaxies_baselines = load_results(galaxies_baselines_path)
    attributedqa_bayes = load_results(attributedqa_bayes_path)
    attributedqa_baselines = load_results(attributedqa_baselines_path)
    attributedqa_bad = load_results(attributedqa_bad_path)
    for results, dataset, regime, methods in (
        (galaxies_bayes, "galaxies", "accurate", BAYES_METHODS),
        (galaxies_baselines, "galaxies", "accurate", BASELINE_METHODS),
        (attributedqa_bayes, "attributedqa", "accurate", BAYES_METHODS),
        (attributedqa_baselines, "attributedqa", "accurate", BASELINE_METHODS),
        (attributedqa_bad, "attributedqa", "bad", BAYES_METHODS),
    ):
        validate_runner_result(
            results,
            dataset=dataset,
            prior_regime=regime,
            expected_methods=methods,
        )
    galaxies = combine_method_groups(galaxies_bayes, galaxies_baselines)
    attributedqa = combine_method_groups(attributedqa_bayes, attributedqa_baselines)
    _assert_paired(attributedqa_bayes, attributedqa_bad)
    table_4 = stopping_summary(attributedqa, 0.0, "ppi_empirical")
    table_4_by_method = {row["method"]: row for row in table_4}
    table_1b = [table_4_by_method[method] for method in TABLE_1B_METHODS]
    _write_csv(output_dir / "table_1b_attributedqa.csv", table_1b)
    _write_csv(output_dir / "table_4_attributedqa.csv", table_4)

    good_bayes = Results(
        attributedqa.path,
        attributedqa.bounds[:, [attributedqa.methods.index(m) for m in BAYES_METHODS]],
        BAYES_METHODS,
    )
    prior_comparison = Results(
        attributedqa_bad.path,
        np.concatenate((good_bayes.bounds, attributedqa_bad.bounds), axis=1),
        BAYES_METHODS + tuple(f"{method}_bad" for method in attributedqa_bad.methods),
    )
    _write_csv(
        output_dir / "attributedqa_prior_misspecification.csv",
        stopping_summary(prior_comparison, 0.0),
    )
    _write_csv(
        output_dir / "caption_stats.csv",
        caption_stats(galaxies, attributedqa, prior_comparison),
    )

    inputs = [
        ("galaxies", "accurate", galaxies),
        ("attributedqa", "accurate", attributedqa),
        ("attributedqa", "bad", attributedqa_bad),
    ]
    empty_summaries, empty_replicates, empty_trajectories = [], [], []
    runtime, prediction_uncertainty = [], []
    for dataset, regime, results in inputs:
        summaries, replicates, trajectories = empty_set_rows(results, dataset, regime)
        empty_summaries.extend(summaries)
        empty_replicates.extend(replicates)
        empty_trajectories.extend(trajectories)
        runtime.extend(runtime_rows(results, dataset, regime))
        prediction_uncertainty.extend(
            prediction_uncertainty_rows(results, dataset, regime)
        )
    _write_csv(output_dir / "empty_sets.csv", empty_summaries)
    _write_csv(output_dir / "first_empty_times.csv", empty_replicates)
    _write_csv(output_dir / "empty_set_trajectories.csv", empty_trajectories)
    _write_csv(output_dir / "runtime.csv", runtime)
    _write_csv(output_dir / "prediction_mean_uncertainty.csv", prediction_uncertainty)

    _plot_widths(output_dir / "figure_2.pdf", galaxies, attributedqa, FIGURE_2_METHODS)
    _plot_widths(
        output_dir / "figure_9.pdf",
        galaxies,
        attributedqa,
        FIGURE_9_METHODS,
        legend_rows=3,
        height=3.968,
    )
    _write_report(output_dir / "report.md", inputs, empty_summaries)


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--galaxies-bayes", type=Path, required=True)
    parser.add_argument("--attributedqa-bayes", type=Path, required=True)
    parser.add_argument("--attributedqa-bad", type=Path, required=True)
    parser.add_argument("--galaxies-baselines", type=Path, required=True)
    parser.add_argument("--attributedqa-baselines", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = _parse_args(argv)
    analyze(
        args.galaxies_bayes,
        args.attributedqa_bayes,
        args.attributedqa_bad,
        args.galaxies_baselines,
        args.attributedqa_baselines,
        args.output_dir,
    )
    print(f"analysis: {args.output_dir}")


if __name__ == "__main__":
    main()
