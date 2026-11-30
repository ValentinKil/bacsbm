"""Build the paper's informed universal portfolio table."""

import argparse
import os

import pandas as pd

from benchmarks.io_utils import write_dataframe, write_json
from benchmarks.metrics import summarize_empty_rates
from benchmarks.reference_runs import _reference_file
from benchmarks.validate_extension import load_manifest, validate_run


def load_reference_rows(specification: dict, reference_dir: str) -> pd.DataFrame:
    names_by_scenario = specification["reference_method_variants"]
    frames = []
    for scenario in specification["scenarios"]:
        names = set(names_by_scenario[scenario["scenario_id"]])
        for replicate in range(specification["replicates"]):
            path = _reference_file(reference_dir, scenario["scenario_idx"], replicate)
            frame = pd.read_parquet(path)
            frames.append(frame[frame["method_variant"].isin(names)])
    return pd.concat(frames, ignore_index=True)


def _paper_width_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize the paper table, counting empty CSs as width zero."""
    keys = ["scenario_id", "replicate", "method_variant"]
    if frame.duplicated(keys).any():
        raise ValueError("duplicate rows in the prior-informed UP paper table")
    if not frame["ok"].all():
        raise ValueError("failed rows in the prior-informed UP paper table")

    rows = []
    for row in frame.itertuples(index=False):
        checkpoints = list(row.checkpoints)
        for time in (50, 200):
            index = checkpoints.index(time)
            empty = bool(row.empty_at_checkpoints[index])
            rows.append(
                {
                    "scenario_id": row.scenario_id,
                    "method_variant": row.method_variant,
                    "result_source": row.result_source,
                    "time": time,
                    "width": 0.0 if empty else row.width_at_checkpoints[index],
                    "empty": empty,
                }
            )
    values = pd.DataFrame(rows)
    return (
        values.groupby(
            ["scenario_id", "method_variant", "result_source", "time"],
            as_index=False,
        )
        .agg(
            n_replicates=("width", "size"),
            mean_width=("width", "mean"),
            se_width=("width", "sem"),
            empty_rate=("empty", "mean"),
        )
        .sort_values(["scenario_id", "method_variant", "time"])
        .reset_index(drop=True)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("--reference-run-dir")
    args = parser.parse_args()

    prior, report = validate_run(args.run_dir, reference_run_dir=args.reference_run_dir)
    manifest = load_manifest(args.run_dir)
    specification = manifest["specification"]
    if specification["experiment_id"] != "up_prior":
        report["errors"].append("run is not an up_prior experiment")
        report["valid"] = False
    write_json(report, os.path.join(args.run_dir, "validation.json"))
    if not report["valid"]:
        raise SystemExit("Invalid UP inputs; see validation.json")

    reference = load_reference_rows(specification, report["reference_dir"])
    combined = pd.concat(
        [
            reference.assign(result_source="main"),
            prior.assign(result_source="up_prior"),
        ],
        ignore_index=True,
    )
    widths = _paper_width_summary(combined)
    write_dataframe(widths, os.path.join(args.run_dir, "paper_width_summary.csv"))
    caption = summarize_empty_rates("tab:up_prior_width", widths["empty_rate"])
    write_dataframe(
        pd.DataFrame([caption]), os.path.join(args.run_dir, "caption_stats.csv")
    )


if __name__ == "__main__":
    main()
