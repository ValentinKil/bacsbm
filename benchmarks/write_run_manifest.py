import argparse
from datetime import datetime, timezone

from benchmarks.io_utils import write_json
from benchmarks.run_benchmark import (
    SCHEMA_VERSION,
    _environment_metadata,
    _git_metadata,
)
from benchmarks.suites import suite_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--replicates", required=True, type=int)
    parser.add_argument("--global-seed", required=True, type=int)
    args = parser.parse_args()
    write_json(
        {
            "schema_version": SCHEMA_VERSION,
            "run_id": args.run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "replicates_per_scenario": args.replicates,
            "global_seed": args.global_seed,
            "timing_scope": "method_call_only",
            "suite": suite_manifest(),
            "environment": _environment_metadata(),
            **_git_metadata(),
        },
        args.out,
    )


if __name__ == "__main__":
    main()
