"""Validate and merge PPI result shards."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from applications.ppi.config import METHOD_GROUPS
from applications.ppi.data import sha256_file
from applications.ppi.run_experiments import _atomic_json, _atomic_npz

SHARD_PATTERN = re.compile(
    r"^(?P<stem>.+)_shard-(?P<index>\d+)-of-(?P<count>\d+)\.npz$"
)
ARRAY_KEYS = (
    "bounds",
    "replicate_ids",
    "data_seed_entropy",
    "method_seeds",
    "runtime_seconds",
    "unlabeled_prediction_mean",
    "unlabeled_prediction_standard_error",
)
PAPER_EXPERIMENTS = 5


def merge_shards(paths: list[Path], output_dir: Path) -> tuple[Path, Path]:
    """Merge one complete set of shards after validating their manifests."""
    matches = [SHARD_PATTERN.match(path.name) for path in paths]
    if not paths or any(match is None for match in matches):
        raise ValueError("invalid or empty shard set")
    stems = {match["stem"] for match in matches}
    counts = {int(match["count"]) for match in matches}
    if len(stems) != 1 or len(counts) != 1:
        raise ValueError("shards must belong to one experiment")
    stem = stems.pop()
    count = counts.pop()
    indexed = {int(match["index"]): path for match, path in zip(matches, paths)}
    if len(indexed) != len(paths) or set(indexed) != set(range(count)):
        raise ValueError(f"expected shard indices 0 through {count - 1} exactly once")

    ordered_paths = [path for _, path in sorted(indexed.items())]
    arrays = []
    manifests = []
    for index, path in enumerate(ordered_paths):
        manifest_path = path.with_suffix(".json")
        if not manifest_path.exists():
            raise ValueError(f"missing manifest for {path.name}")
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("results_sha256") != sha256_file(path):
            raise ValueError(f"checksum mismatch for {path.name}")
        arguments = manifest.get("arguments", {})
        if arguments.get("shards") != count or arguments.get("shard_index") != index:
            raise ValueError(f"manifest does not match {path.name}")
        with np.load(path) as archive:
            expected = set(ARRAY_KEYS) | {"method_names"}
            if set(archive.files) != expected:
                raise ValueError(f"unexpected arrays in {path.name}")
            arrays.append({key: np.asarray(archive[key]) for key in expected})
        if arguments.get("method_group") not in METHOD_GROUPS:
            raise ValueError(f"unexpected method group in {path.name}")
        expected_methods = METHOD_GROUPS[arguments["method_group"]]
        if tuple(arrays[-1]["method_names"]) != expected_methods:
            raise ValueError(f"unexpected methods in {path.name}")
        manifests.append(manifest)

    reference = manifests[0]
    common_arguments = {
        key: value
        for key, value in reference["arguments"].items()
        if key != "shard_index"
    }
    for path, manifest, archive in zip(ordered_paths[1:], manifests[1:], arrays[1:]):
        arguments = {
            key: value
            for key, value in manifest["arguments"].items()
            if key != "shard_index"
        }
        if arguments != common_arguments:
            raise ValueError(f"inconsistent arguments in {path.name}")
        for key in ("schema_version", "parameters", "data_sha256", "git", "versions"):
            if manifest.get(key) != reference.get(key):
                raise ValueError(f"inconsistent {key} in {path.name}")
        if not np.array_equal(archive["method_names"], arrays[0]["method_names"]):
            raise ValueError(f"inconsistent method names in {path.name}")

    merged = {
        key: np.concatenate([archive[key] for archive in arrays]) for key in ARRAY_KEYS
    }
    order = np.argsort(merged["replicate_ids"])
    for key in ARRAY_KEYS:
        merged[key] = merged[key][order]
    repetitions = reference["arguments"]["repetitions"]
    if not np.array_equal(merged["replicate_ids"], np.arange(repetitions)):
        raise ValueError(
            f"expected replicate IDs 0 through {repetitions - 1} exactly once"
        )

    output_dir = Path(output_dir)
    results_path = output_dir / f"{stem}.npz"
    manifest_path = output_dir / f"{stem}.json"
    _atomic_npz(results_path, method_names=arrays[0]["method_names"], **merged)
    _atomic_json(
        manifest_path,
        {
            "schema_version": reference["schema_version"],
            "arguments": {
                key: value
                for key, value in reference["arguments"].items()
                if key not in ("jobs", "shards", "shard_index")
            },
            "parameters": reference["parameters"],
            "data_sha256": reference["data_sha256"],
            "results_sha256": sha256_file(results_path),
            "git": reference["git"],
            "versions": reference["versions"],
            "merge": {
                "source_shards": count,
                "sum_shard_wall_time_seconds": sum(
                    manifest["wall_time_seconds"] for manifest in manifests
                ),
                "max_shard_wall_time_seconds": max(
                    manifest["wall_time_seconds"] for manifest in manifests
                ),
                "sources": [
                    {
                        "result": path.name,
                        "results_sha256": manifest["results_sha256"],
                        "wall_time_seconds": manifest["wall_time_seconds"],
                        "platform": manifest.get("platform"),
                    }
                    for path, manifest in zip(ordered_paths, manifests)
                ],
            },
        },
    )
    return results_path, manifest_path


def merge_directory(
    input_dir: Path, output_dir: Path, expected_experiments: int = PAPER_EXPERIMENTS
) -> list[tuple[Path, Path]]:
    groups: dict[str, list[Path]] = {}
    for path in sorted(Path(input_dir).glob("*_shard-*-of-*.npz")):
        match = SHARD_PATTERN.match(path.name)
        if match:
            groups.setdefault(match["stem"], []).append(path)
    if not groups:
        raise ValueError(f"no PPI shards found in {input_dir}")
    if len(groups) != expected_experiments:
        raise ValueError(
            f"expected {expected_experiments} PPI experiments in {input_dir}"
        )
    return [merge_shards(paths, output_dir) for paths in groups.values()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-experiments", type=int, default=PAPER_EXPERIMENTS)
    args = parser.parse_args()
    for results, manifest in merge_directory(
        args.input_dir, args.output_dir, args.expected_experiments
    ):
        print(results)
        print(manifest)


if __name__ == "__main__":
    main()
