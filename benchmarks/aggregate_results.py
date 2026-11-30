import argparse
import glob
import math

import pandas as pd

from benchmarks.io_utils import write_dataframe


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--pattern",
        required=True,
        help='Glob pattern, e.g. "results/run1/*.parquet"',
    )
    ap.add_argument("--out", required=True, help="Output summary parquet/csv")
    return ap.parse_args()


def read_any(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    if path.endswith(".csv"):
        return pd.read_csv(path)
    raise ValueError(f"Unknown file type: {path}")


def summarize_results(df: pd.DataFrame) -> pd.DataFrame:
    group_columns = ["scenario_id", "method_variant"]
    for column in ("experiment_id", "family_id", "setting_id", "result_source"):
        if column in df.columns and df[column].notna().any():
            group_columns.insert(-1, column)
    if "c_trunc" in df.columns:
        group_columns.insert(1, "c_trunc")
    if "dirichlet_kappa" in df.columns and df["dirichlet_kappa"].notna().any():
        group_columns.insert(1, "dirichlet_kappa")
    if "processor" in df.columns and df["processor"].notna().any():
        group_columns.append("processor")

    totals = df.groupby(group_columns, as_index=False, dropna=False).agg(
        n_total=("ok", "size"), n_failed=("ok", lambda s: int((~s).sum()))
    )
    ok = df[df["ok"]].copy()

    def q25(series):
        return series.quantile(0.25)

    def q75(series):
        return series.quantile(0.75)

    summary = ok.groupby(group_columns, as_index=False, dropna=False).agg(
        n_runs=("covers_all", "size"),
        coverage_simul=("covers_all", "mean"),
        mean_runtime_s=("runtime_s", "mean"),
        median_runtime_s=("runtime_s", "median"),
        runtime_q25_s=("runtime_s", q25),
        runtime_q75_s=("runtime_s", q75),
        p95_runtime_s=("runtime_s", lambda s: s.quantile(0.95)),
        mean_final_width=("final_width", "mean"),
        median_final_width=("final_width", "median"),
        empty_rate=("final_empty", "mean")
        if "final_empty" in ok
        else ("covers_all", lambda s: math.nan),
    )
    return totals.merge(summary, on=group_columns, how="left")


def main():
    args = parse_args()
    files = sorted(glob.glob(args.pattern))
    if not files:
        raise ValueError(f"No files matched pattern: {args.pattern}")

    df = pd.concat([read_any(f) for f in files], ignore_index=True)

    summary = summarize_results(df)

    write_dataframe(summary, args.out)


if __name__ == "__main__":
    main()
