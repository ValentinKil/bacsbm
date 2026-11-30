"""Download and verify the pinned AttributedQA ratings data."""

import argparse
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from applications.ppi.data import ATTRIBUTEDQA_SHA256, load_attributedqa, sha256_file

UPSTREAM_COMMIT = "01f114b203ac98e9374471d26dba5e5e07f93409"
RATINGS_URL = (
    "https://raw.githubusercontent.com/google-research-datasets/Attributed-QA/"
    f"{UPSTREAM_COMMIT}/ratings.zip"
)


def prepare_attributedqa(output: Path) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="attributedqa-", dir=output.parent
    ) as temp_dir:
        archive_path = Path(temp_dir) / "ratings.zip"
        urllib.request.urlretrieve(RATINGS_URL, archive_path)
        with zipfile.ZipFile(archive_path) as archive:
            candidates = [
                name for name in archive.namelist() if Path(name).name == "ratings.csv"
            ]
            if len(candidates) != 1:
                raise ValueError("pinned archive must contain exactly one ratings.csv")
            extracted_path = Path(temp_dir) / "ratings.csv"
            with (
                archive.open(candidates[0]) as source,
                extracted_path.open("wb") as target,
            ):
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)
        actual = sha256_file(extracted_path)
        if actual != ATTRIBUTEDQA_SHA256:
            raise ValueError(
                "ratings.csv checksum mismatch: "
                f"expected {ATTRIBUTEDQA_SHA256}, got {actual}"
            )
        extracted_path.replace(output)
    load_attributedqa(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "data" / "ratings.csv",
    )
    args = parser.parse_args()
    output = prepare_attributedqa(args.output)
    print(f"validated AttributedQA data: {output}")


if __name__ == "__main__":
    main()
