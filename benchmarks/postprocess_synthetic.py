import argparse
import glob
import hashlib
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from benchmarks.aggregate_results import summarize_results
from benchmarks.io_utils import write_dataframe, write_json
from benchmarks.metrics import summarize_empty_rates
from benchmarks.validate_synthetic import (
    load_run,
    load_run_manifest,
    validate_dataframe,
    validate_manifests,
)

matplotlib.rc_file(Path(__file__).with_name("matplotlibrc"))

import matplotlib.pyplot as plt  # noqa: E402

LABELS = {
    "empirical": "empirical",
    "empirical_default": "empirical ($c=0.5$)",
    "universal_portfolio": "UP",
    "dirichlet_smc_good": "MDP",
    "dirichlet_smc_bad": "MDP (bad)",
    "dirichlet_smc_noninf": "MDP (noninf)",
    "betel_good": "BETEL",
    "betel_bad": "BETEL (bad)",
    "betel_noninf": "BETEL (noninf)",
    "retel_good": "RETEL",
    "retel_bad": "RETEL (bad)",
    "retel_noninf": "RETEL (noninf)",
    "hedged_kelly_default": "HC",
    "precise_co96": "PRECiSE-CO96",
    "param_smc_good": "parametric",
}

COLORS = {
    "empirical": "#ff7f0e",
    "empirical_default": "#ff7f0e",
    "universal_portfolio": "#2ca02c",
    "dirichlet_smc_good": "#d62728",
    "dirichlet_smc_bad": "#d62728",
    "dirichlet_smc_noninf": "#d62728",
    "betel_good": "#9467bd",
    "betel_bad": "#9467bd",
    "betel_noninf": "#9467bd",
    "retel_good": "#8c564b",
    "retel_bad": "#8c564b",
    "retel_noninf": "#8c564b",
    "hedged_kelly_default": "#1f77b4",
    "precise_co96": "#17becf",
    "param_smc_good": "#e377c2",
}

SCENARIO_TITLES = {
    "bernoulli_p0.1": r"$\mathrm{Bernoulli}(0.1)$",
    "bernoulli_p0.5": r"$\mathrm{Bernoulli}(0.5)$",
    "beta_a0.5_b0.5": r"$\mathrm{Beta}(0.5, 0.5)$",
    "beta_a1.0_b1.0": r"$\mathrm{Beta}(1, 1)$",
    "beta_a10.0_b30.0": r"$\mathrm{Beta}(10, 30)$",
}

MAIN_METHODS = [
    "empirical",
    "universal_portfolio",
    "dirichlet_smc_good",
    "betel_good",
    "retel_good",
]
FULL_METHODS = MAIN_METHODS + ["hedged_kelly_default", "precise_co96", "param_smc_good"]
PRIOR_METHODS = [
    f"{method}_{prior}"
    for method in ("dirichlet_smc", "betel", "retel")
    for prior in ("good", "bad", "noninf")
]
BETA_SCENARIOS = ["beta_a0.5_b0.5", "beta_a1.0_b1.0", "beta_a10.0_b30.0"]
BERNOULLI_SCENARIOS = ["bernoulli_p0.1", "bernoulli_p0.5"]
MIXTURE_SCENARIO = ["beta_mixture_default"]
FIGURE_SPECS = [
    (1, MIXTURE_SCENARIO, MAIN_METHODS),
    (3, MIXTURE_SCENARIO, FULL_METHODS),
    (4, BERNOULLI_SCENARIOS, FULL_METHODS),
    (5, BETA_SCENARIOS, FULL_METHODS),
    (6, MIXTURE_SCENARIO, PRIOR_METHODS),
    (7, BERNOULLI_SCENARIOS, PRIOR_METHODS),
    (8, BETA_SCENARIOS, PRIOR_METHODS),
]
RUNTIME_METHODS = [
    "empirical",
    "dirichlet_smc_good",
    "betel_good",
    "retel_good",
    "param_smc_good",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument(
        "--uncertainty-bands",
        choices=("none", "main", "all"),
        default="main",
        help="Add pointwise bands to no figures, the main figure, or all figures.",
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261011)
    return parser.parse_args()


def _wilson(successes: np.ndarray, totals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = 1.959963984540054
    totals = totals.astype(float)
    p = np.divide(successes, totals, out=np.zeros_like(totals), where=totals > 0)
    denominator = 1 + z**2 / totals
    center = (p + z**2 / (2 * totals)) / denominator
    radius = z * np.sqrt(p * (1 - p) / totals + z**2 / (4 * totals**2)) / denominator
    return center - radius, center + radius


def _stack(rows: pd.DataFrame, column: str) -> np.ndarray:
    return np.stack(rows[column].map(np.asarray).to_list())


def _bootstrap_rng(seed: int, scenario_id: str) -> np.random.Generator:
    digest = hashlib.sha256(scenario_id.encode()).digest()
    scenario_seed = int.from_bytes(digest[:8], "little")
    seed_sequence = np.random.SeedSequence(
        [seed, scenario_seed & 0xFFFFFFFF, scenario_seed >> 32]
    )
    return np.random.default_rng(seed_sequence)


def bootstrap_width_intervals(
    frame: pd.DataFrame,
    methods: Iterable[str] | None = None,
    *,
    resamples: int = 1000,
    seed: int = 20261011,
    max_points: int = 180,
) -> pd.DataFrame:
    """Pointwise paired-bootstrap intervals for oracle-normalized mean width."""
    if resamples < 1:
        raise ValueError("resamples must be positive")
    requested = set(methods) if methods is not None else None
    output = []
    for scenario_id, scenario in frame.groupby("scenario_id"):
        oracle_name = next(
            name
            for name in scenario["method_variant"].unique()
            if name in {"oracle_bernoulli", "oracle_beta", "oracle_beta_mixture"}
        )
        oracle = scenario[scenario["method_variant"] == oracle_name].sort_values(
            "replicate"
        )
        oracle_width = _stack(oracle, "width_at_checkpoints")
        oracle_empty = _stack(oracle, "empty_at_checkpoints").astype(bool)
        checkpoints = np.asarray(oracle.iloc[0]["checkpoints"], dtype=int)
        if len(checkpoints) <= max_points:
            point_indices = np.arange(len(checkpoints))
        else:
            point_indices = (
                np.unique(
                    np.rint(np.geomspace(1, len(checkpoints), max_points)).astype(int)
                )
                - 1
            )

        rng = _bootstrap_rng(seed, scenario_id)
        weights = rng.multinomial(
            len(oracle),
            np.full(len(oracle), 1 / len(oracle)),
            size=resamples,
        ).astype(float)
        for method_name, method in scenario.groupby("method_variant"):
            if method_name == oracle_name or (
                requested is not None and method_name not in requested
            ):
                continue
            method = method.sort_values("replicate")
            if not np.array_equal(
                method["replicate"].to_numpy(), oracle["replicate"].to_numpy()
            ):
                raise ValueError(f"Unpaired replicates for {scenario_id}/{method_name}")
            width = _stack(method, "width_at_checkpoints")
            empty = _stack(method, "empty_at_checkpoints").astype(bool)
            joint = ~(empty | oracle_empty)
            method_width = np.where(
                joint[:, point_indices], width[:, point_indices], 0.0
            )
            paired_oracle_width = np.where(
                joint[:, point_indices], oracle_width[:, point_indices], 0.0
            )
            numerator = weights @ method_width
            denominator = weights @ paired_oracle_width
            bootstrap_ratio = np.divide(
                numerator,
                denominator,
                out=np.full_like(numerator, np.nan),
                where=denominator > 0,
            )
            low, high = np.nanpercentile(bootstrap_ratio, [2.5, 97.5], axis=0)
            output.append(
                pd.DataFrame(
                    {
                        "scenario_id": scenario_id,
                        "method_variant": method_name,
                        "time": checkpoints[point_indices],
                        "width_ci_low": low,
                        "width_ci_high": high,
                        "bootstrap_resamples": resamples,
                        "bootstrap_seed": seed,
                    }
                )
            )
    if not output:
        return pd.DataFrame(
            columns=[
                "scenario_id",
                "method_variant",
                "time",
                "width_ci_low",
                "width_ci_high",
                "bootstrap_resamples",
                "bootstrap_seed",
            ]
        )
    return pd.concat(output, ignore_index=True)


def summarize_curves(frame: pd.DataFrame) -> pd.DataFrame:
    output = []
    for scenario_id, scenario in frame.groupby("scenario_id"):
        oracle_name = next(
            name
            for name in scenario["method_variant"].unique()
            if name in {"oracle_bernoulli", "oracle_beta", "oracle_beta_mixture"}
        )
        oracle = scenario[scenario["method_variant"] == oracle_name].sort_values(
            "replicate"
        )
        oracle_width = _stack(oracle, "width_at_checkpoints")
        oracle_empty = _stack(oracle, "empty_at_checkpoints").astype(bool)
        checkpoints = np.asarray(oracle.iloc[0]["checkpoints"], dtype=int)

        for method_name, method in scenario.groupby("method_variant"):
            method = method.sort_values("replicate")
            if not np.array_equal(
                method["replicate"].to_numpy(), oracle["replicate"].to_numpy()
            ):
                raise ValueError(f"Unpaired replicates for {scenario_id}/{method_name}")
            width = _stack(method, "width_at_checkpoints")
            empty = _stack(method, "empty_at_checkpoints").astype(bool)
            inside = _stack(method, "inside_at_checkpoints").astype(bool)
            joint = ~(empty | oracle_empty)
            n_joint = joint.sum(axis=0)
            method_mean = np.divide(
                (width * joint).sum(axis=0),
                n_joint,
                out=np.full(len(checkpoints), np.nan),
                where=n_joint > 0,
            )
            oracle_mean = np.divide(
                (oracle_width * joint).sum(axis=0),
                n_joint,
                out=np.full(len(checkpoints), np.nan),
                where=n_joint > 0,
            )
            ratio = np.divide(
                method_mean,
                oracle_mean,
                out=np.full(len(checkpoints), np.nan),
                where=oracle_mean > 0,
            )
            n_total = np.full(len(checkpoints), len(method), dtype=int)
            coverage = inside.sum(axis=0)
            coverage_lo, coverage_hi = _wilson(coverage, n_total)
            empty_count = empty.sum(axis=0)
            empty_lo, empty_hi = _wilson(empty_count, n_total)
            output.append(
                pd.DataFrame(
                    {
                        "scenario_id": scenario_id,
                        "method_variant": method_name,
                        "time": checkpoints,
                        "n_total": n_total,
                        "n_joint_nonempty": n_joint,
                        "mean_width_joint_nonempty": method_mean,
                        "oracle_mean_width_joint_nonempty": oracle_mean,
                        "oracle_normalized_width": ratio,
                        "cumulative_miscoverage": 1 - coverage / n_total,
                        "coverage_ci_low": coverage_lo,
                        "coverage_ci_high": coverage_hi,
                        "miscoverage_ci_low": 1 - coverage_hi,
                        "miscoverage_ci_high": 1 - coverage_lo,
                        "miscoverage_exceeds_alpha": (1 - coverage_hi) > 0.1,
                        "empty_rate": empty_count / n_total,
                        "empty_ci_low": empty_lo,
                        "empty_ci_high": empty_hi,
                        "empty_exceeds_alpha": empty_lo > 0.1,
                        "oracle_empty_rate": oracle_empty.mean(axis=0),
                    }
                )
            )
    return pd.concat(output, ignore_index=True)


def _plot_panel(
    ax,
    curves: pd.DataFrame,
    methods: Iterable[str],
    metric: str,
    width_bands: pd.DataFrame | None = None,
    show_bands: bool = False,
) -> None:
    for method in methods:
        values = curves[curves["method_variant"] == method]
        if values.empty:
            continue
        label = LABELS.get(method, method.replace("_", " "))
        color = COLORS.get(method)
        if method.endswith("_noninf"):
            linestyle = "--"
        elif method.endswith("_bad"):
            linestyle = ":"
        else:
            linestyle = "-"
        (line,) = ax.plot(
            values["time"],
            values[metric],
            label=label,
            color=color,
            linestyle=linestyle,
            linewidth=0.75,
        )
        color = line.get_color()
        if show_bands and metric == "cumulative_miscoverage":
            ax.fill_between(
                values["time"],
                values["miscoverage_ci_low"],
                values["miscoverage_ci_high"],
                color=color,
                alpha=0.13,
                linewidth=0,
                zorder=line.get_zorder() - 1,
            )
        elif show_bands and metric == "oracle_normalized_width":
            bands = (
                width_bands[width_bands["method_variant"] == method]
                if width_bands is not None
                else pd.DataFrame()
            )
            if not bands.empty:
                ax.fill_between(
                    bands["time"],
                    bands["width_ci_low"],
                    bands["width_ci_high"],
                    color=color,
                    alpha=0.15,
                    linewidth=0,
                    zorder=line.get_zorder() - 1,
                )
    ax.set_xscale("log")
    ax.set_xlabel("n")
    labels = {
        "oracle_normalized_width": (
            r"$\mathrm{vol}(C_{\alpha,n})/\mathrm{vol}(C^*_{\alpha,n})$"
        ),
        "cumulative_miscoverage": "cumulative miscoverage",
    }
    ax.set_ylabel(labels.get(metric, metric.replace("_", " ")))


def _figure_grid(
    curves: pd.DataFrame,
    scenarios: list[str],
    methods: list[str],
    path: str,
    width_bands: pd.DataFrame | None = None,
    show_bands: bool = False,
) -> None:
    paper_layout = len(scenarios) == 1
    if paper_layout:
        fig, horizontal_axes = plt.subplots(1, 2, figsize=(7, 3), layout="constrained")
        axes = np.asarray(horizontal_axes).reshape(2, 1)
    else:
        fig, axes = plt.subplots(
            2,
            len(scenarios),
            figsize=(4 * len(scenarios), 6),
            squeeze=False,
            layout="constrained",
        )
    for column, scenario_id in enumerate(scenarios):
        subset = curves[curves["scenario_id"] == scenario_id]
        scenario_bands = (
            width_bands[width_bands["scenario_id"] == scenario_id]
            if width_bands is not None
            else None
        )
        _plot_panel(
            axes[0, column],
            subset,
            methods,
            "oracle_normalized_width",
            scenario_bands,
            show_bands,
        )
        _plot_panel(
            axes[1, column],
            subset,
            methods,
            "cumulative_miscoverage",
            scenario_bands,
            show_bands,
        )
        if not paper_layout:
            axes[0, column].set_title(SCENARIO_TITLES[scenario_id])
        axes[0, column].axhline(
            1.0, color="0.45", linestyle="--", linewidth=0.35, zorder=0
        )
        axes[1, column].axhline(0.1, color="black", linestyle="--", linewidth=0.5)
        axes[1, column].set_ylim(0, 0.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="outside lower center",
            ncol=min(5, len(handles)),
            frameon=False,
        )
    fd, temporary_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(path)}.", suffix=".pdf", dir=os.path.dirname(path)
    )
    os.close(fd)
    try:
        fig.savefig(temporary_path, transparent=True)
        os.replace(temporary_path, path)
    finally:
        plt.close(fig)
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)


def write_figures(
    curves: pd.DataFrame,
    figure_dir: str,
    width_bands: pd.DataFrame | None = None,
    uncertainty_bands: str = "none",
) -> None:
    os.makedirs(figure_dir, exist_ok=True)
    for number, scenarios, methods in FIGURE_SPECS:
        _figure_grid(
            curves,
            scenarios,
            methods,
            os.path.join(figure_dir, f"figure_{number}.pdf"),
            width_bands=width_bands,
            show_bands=(
                uncertainty_bands == "all"
                or (uncertainty_bands == "main" and number == 1)
            ),
        )


def paper_runtime_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = frame[
        frame["ok"]
        & frame["scenario_id"].isin(MIXTURE_SCENARIO)
        & frame["method_variant"].isin(RUNTIME_METHODS)
    ]
    return rows.groupby(["processor", "method_variant"], as_index=False).agg(
        n_replicates=("runtime_s", "size"),
        mean_runtime_s=("runtime_s", "mean"),
        se_runtime_s=("runtime_s", "sem"),
    )


def figure_caption_stats(curves: pd.DataFrame) -> pd.DataFrame:
    last_time = curves.groupby("scenario_id")["time"].transform("max")
    final = curves[curves["time"] == last_time]
    captions = []
    for number, scenarios, methods in FIGURE_SPECS:
        rows = final["scenario_id"].isin(scenarios) & final["method_variant"].isin(
            methods
        )
        captions.append(
            summarize_empty_rates(f"figure_{number}", final.loc[rows, "empty_rate"])
        )
    return pd.DataFrame(captions)


def main() -> None:
    args = parse_args()
    run_manifest = load_run_manifest(args.run_dir)
    validation_frame = load_run(args.run_dir)
    report = validate_dataframe(
        validation_frame, args.replicates, run_manifest.get("suite")
    )
    manifest_report = validate_manifests(
        args.run_dir, validation_frame, args.replicates, run_manifest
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
    if not report["valid"]:
        raise SystemExit(
            "Refusing to postprocess an incomplete run; see validation.json"
        )

    curve_frames = []
    width_band_frames = []
    scenario_pattern = os.path.join(args.run_dir, "raw", "scenario_*")
    for scenario_dir in sorted(glob.glob(scenario_pattern)):
        paths = sorted(glob.glob(os.path.join(scenario_dir, "*.parquet")))
        scenario_frame = pd.concat(
            (pd.read_parquet(path) for path in paths), ignore_index=True
        )
        curve_frames.append(summarize_curves(scenario_frame))
        scenario_id = scenario_frame.iloc[0]["scenario_id"]
        include_bootstrap = args.uncertainty_bands == "all" or (
            args.uncertainty_bands == "main" and scenario_id == "beta_mixture_default"
        )
        if include_bootstrap:
            width_band_frames.append(
                bootstrap_width_intervals(
                    scenario_frame,
                    MAIN_METHODS if args.uncertainty_bands == "main" else None,
                    resamples=args.bootstrap_resamples,
                    seed=args.bootstrap_seed,
                )
            )
    curves = pd.concat(curve_frames, ignore_index=True)
    write_dataframe(curves, os.path.join(args.run_dir, "curve_summary.parquet"))
    write_dataframe(
        figure_caption_stats(curves), os.path.join(args.run_dir, "caption_stats.csv")
    )
    write_dataframe(
        paper_runtime_table(validation_frame),
        os.path.join(args.run_dir, "paper_runtime.csv"),
    )
    width_bands = (
        pd.concat(width_band_frames, ignore_index=True) if width_band_frames else None
    )
    if width_bands is not None:
        write_dataframe(
            width_bands,
            os.path.join(args.run_dir, "width_bootstrap_summary.parquet"),
        )
    write_dataframe(
        summarize_results(validation_frame),
        os.path.join(args.run_dir, "runtime_summary.parquet"),
    )
    audit_columns = [
        "scenario_id",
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
    write_figures(
        curves,
        os.path.join(args.run_dir, "figures"),
        width_bands=width_bands,
        uncertainty_bands=args.uncertainty_bands,
    )


if __name__ == "__main__":
    main()
