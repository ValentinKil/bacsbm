# experiments/io_utils.py
import json
import os
import tempfile
from typing import Any, Dict

import pandas as pd


def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def write_dataframe(df: pd.DataFrame, out_path: str) -> None:
    """
    Prefer parquet; fall back to csv if parquet engine missing.
    """
    ensure_dir(os.path.dirname(out_path))
    ext = os.path.splitext(out_path)[1].lower()

    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(out_path)}.",
        suffix=ext,
        dir=os.path.dirname(out_path) or ".",
    )
    os.close(fd)
    if ext == ".parquet":
        try:
            df.to_parquet(tmp_path, index=False)
            os.replace(tmp_path, out_path)
            return
        except Exception as e:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            # fallback
            csv_path = out_path[:-8] + ".csv"
            write_dataframe(df, csv_path)
            raise RuntimeError(
                f"Failed to write parquet ({e}). Wrote CSV instead at {csv_path}."
            )
    elif ext == ".csv":
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, out_path)
    else:
        os.unlink(tmp_path)
        raise ValueError("out_path must end with .parquet or .csv")


def write_json(obj: Dict[str, Any], out_path: str) -> None:
    ensure_dir(os.path.dirname(out_path))

    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(out_path)}.",
        suffix=".json",
        dir=os.path.dirname(out_path) or ".",
    )
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    os.replace(tmp_path, out_path)
