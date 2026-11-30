"""Data loading and validation for the PPI experiments."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

GALAXIES_SHA256 = "7be1d40a049f524fc51e150281541359a47c5eca80343dfac5b1c457fd7eae99"
ATTRIBUTEDQA_SHA256 = "fc534f1c812ed11b689550714cf5f1481d2a5f4179e6960882a7aee02e9f6d56"
ATTRIBUTEDQA_ROWS = 83_030
ATTRIBUTEDQA_QUESTIONS = 3_610
ATTRIBUTEDQA_LABELED = 1_000
ATTRIBUTEDQA_UNLABELED = 2_610


@dataclass(frozen=True)
class GalaxiesData:
    y: np.ndarray
    yhat: np.ndarray


@dataclass(frozen=True)
class AttributedQAData:
    y: np.ndarray
    yhat: np.ndarray
    yhat_unlabeled: np.ndarray


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_hash(path: Path, expected: str) -> None:
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(
            f"checksum mismatch for {path}: expected {expected}, got {actual}"
        )


def load_galaxies(path: Path) -> GalaxiesData:
    path = Path(path)
    _require_hash(path, GALAXIES_SHA256)
    with np.load(path) as archive:
        if set(archive.files) != {"Y", "Yhat"}:
            raise ValueError("Galaxies archive must contain exactly Y and Yhat")
        y = np.asarray(archive["Y"], dtype=float)
        yhat = np.asarray(archive["Yhat"], dtype=float)
    if y.shape != (16_743,) or yhat.shape != y.shape:
        raise ValueError("Galaxies arrays must both contain 16,743 observations")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(yhat)):
        raise ValueError("Galaxies arrays must contain only finite values")
    if not np.all(np.isin(y, (0.0, 1.0))):
        raise ValueError("Galaxies labels must be binary")
    if np.any((yhat < 0.0) | (yhat > 1.0)):
        raise ValueError("Galaxies predictions must lie in [0, 1]")
    return GalaxiesData(y=y, yhat=yhat)


def load_attributedqa(path: Path) -> AttributedQAData:
    import pandas as pd

    path = Path(path)
    _require_hash(path, ATTRIBUTEDQA_SHA256)
    frame = pd.read_csv(path, index_col=0)
    required = {"system_name", "question", "human_rating", "nli_score"}
    if not required.issubset(frame.columns):
        missing = sorted(required.difference(frame.columns))
        raise ValueError(f"AttributedQA CSV is missing columns: {missing}")
    if len(frame) != ATTRIBUTEDQA_ROWS:
        raise ValueError("AttributedQA CSV must contain 83,030 rows")
    if frame["question"].nunique() != ATTRIBUTEDQA_QUESTIONS:
        raise ValueError("AttributedQA CSV must contain 3,610 questions")

    pair = frame[frame["system_name"].isin(("RTR-4", "RTR-10"))].copy()
    if len(pair) != 2 * ATTRIBUTEDQA_QUESTIONS:
        raise ValueError("AttributedQA must have one RTR-4 and RTR-10 row per question")
    if pair.duplicated(["system_name", "question"]).any():
        raise ValueError("AttributedQA contains duplicate RTR system/question rows")

    question_order = list(dict.fromkeys(frame["question"].tolist()))
    pair_by_system = {
        system: pair[pair["system_name"] == system]
        .set_index("question")
        .reindex(question_order)
        for system in ("RTR-4", "RTR-10")
    }
    for system, system_frame in pair_by_system.items():
        if system_frame["nli_score"].isna().any():
            raise ValueError(
                f"AttributedQA {system} is missing questions or predictions"
            )

    rating_map = {"Y": 1.0, "N": 0.0, "-": np.nan}
    y4 = pair_by_system["RTR-4"]["human_rating"].map(rating_map).to_numpy()
    y10 = pair_by_system["RTR-10"]["human_rating"].map(rating_map).to_numpy()
    if np.any(pd.isna(pair_by_system["RTR-4"]["human_rating"])) or np.any(
        pd.isna(pair_by_system["RTR-10"]["human_rating"])
    ):
        raise ValueError("AttributedQA human ratings contain missing values")
    if np.any(~pair_by_system["RTR-4"]["human_rating"].isin(rating_map)) or np.any(
        ~pair_by_system["RTR-10"]["human_rating"].isin(rating_map)
    ):
        raise ValueError("AttributedQA human ratings contain unexpected codes")
    labeled4 = ~np.isnan(y4)
    labeled10 = ~np.isnan(y10)
    if not np.array_equal(labeled4, labeled10):
        raise ValueError("RTR-4 and RTR-10 must have the same labeled questions")

    yhat4 = pair_by_system["RTR-4"]["nli_score"].to_numpy(dtype=float)
    yhat10 = pair_by_system["RTR-10"]["nli_score"].to_numpy(dtype=float)
    y = y10 - y4
    yhat = yhat10 - yhat4
    if labeled4.sum() != ATTRIBUTEDQA_LABELED:
        raise ValueError(
            "AttributedQA RTR pair must have 1,000 jointly labeled examples"
        )
    if (~labeled4).sum() != ATTRIBUTEDQA_UNLABELED:
        raise ValueError(
            "AttributedQA RTR pair must have 2,610 jointly unlabeled examples"
        )
    if np.any((yhat < -1.0) | (yhat > 1.0)):
        raise ValueError("AttributedQA paired predictions must lie in [-1, 1]")
    return AttributedQAData(
        y=np.asarray(y[labeled4], dtype=float),
        yhat=np.asarray(yhat[labeled4], dtype=float),
        yhat_unlabeled=np.asarray(yhat[~labeled4], dtype=float),
    )
