"""Write a self-contained run manifest after reference-data preflight."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone

from benchmarks.extension_specs import extension_manifest
from benchmarks.io_utils import write_json
from benchmarks.reference_runs import validate_reference_run
from benchmarks.run_benchmark import (
    SCHEMA_VERSION,
    _environment_metadata,
    _git_metadata,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--replicates", type=int, required=True)
    parser.add_argument("--global-seed", type=int, required=True)
    parser.add_argument("--reference-run-dir", required=True)
    args = parser.parse_args()

    specification = extension_manifest(
        args.experiment_id, args.replicates, args.global_seed
    )
    reference = validate_reference_run(args.reference_run_dir, specification)
    output = {
        "schema_version": SCHEMA_VERSION,
        "run_id": args.run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "timing_scope": "method_call_only",
        "specification": specification,
        "reference": reference,
        "environment": _environment_metadata(),
        **_git_metadata(),
    }
    write_json(output, args.out)
    if not reference["valid"]:
        raise SystemExit(
            "Reference-run preflight failed; the diagnostic was saved in "
            "the run manifest"
        )


if __name__ == "__main__":
    main()
