import argparse
import hashlib
import importlib.metadata
import os
import platform
import socket
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd

from benchmarks.dgps import DGP_REGISTRY
from benchmarks.io_utils import write_dataframe, write_json
from benchmarks.methods import METHOD_REGISTRY
from benchmarks.metrics import default_checkpoints, summarize_cs
from benchmarks.suites import default_suite, stable_method_seed_id, suite_manifest

SCHEMA_VERSION = 2
DATA_SEED_NAMESPACE = 0x44415441
METHOD_SEED_NAMESPACE = 0x4D455448


def _c_trunc_arg(value: str) -> float:
    c_trunc = float(value)
    if not np.isfinite(c_trunc) or not 0.0 < c_trunc <= 1.0:
        raise argparse.ArgumentTypeError("c_trunc must satisfy 0 < c_trunc <= 1")
    return c_trunc


def _positive_finite_float(value: str) -> float:
    parsed = float(value)
    if not np.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be positive and finite")
    return parsed


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()

    ap.add_argument("--out", required=True, help="Output file (.parquet or .csv).")
    ap.add_argument(
        "--scenario-idx", type=int, required=True, help="Index into the suite list."
    )

    # Sharding for SLURM arrays: one task = (scenario_idx, shard_idx)
    ap.add_argument(
        "--shards", type=int, default=1, help="Total number of shards per scenario."
    )
    ap.add_argument(
        "--shard-idx", type=int, default=0, help="This shard index in [0, shards-1]."
    )
    ap.add_argument(
        "--replicates",
        type=int,
        default=1,
        help="Replicates to run in THIS task/shard.",
    )

    # Global seed used to deterministically derive per-(scenario, shard) seeds.
    ap.add_argument(
        "--global-seed",
        dest="global_seed",
        type=int,
        default=0,
        help="Global seed for the whole sweep.",
    )

    # Logging / behaviour controls
    ap.add_argument(
        "--progress-every",
        type=int,
        default=50,
        help="Print progress every N replicates.",
    )
    ap.add_argument(
        "--method-verbose",
        action="store_true",
        help="Pass verbose=True into method cfg.",
    )
    ap.add_argument(
        "--fail-fast",
        action="store_true",
        help="Raise immediately on method errors (debugging).",
    )

    # keep summary at all times by default
    ap.add_argument("--checkpoints-k", type=int, default=None)

    ap.add_argument(
        "--variant-group",
        choices=[
            "local",
            "slurm",
            "local_cellwise",
            "slurm_cellwise",
            "slurm_cellwise_retel",
            "local_up",
            "paper",
            "all",
        ],
        default="all",
        help="Which variant group to run (based on variant['group']).",
    )
    ap.add_argument(
        "--c-trunc",
        type=_c_trunc_arg,
        default=None,
        help="Override c_trunc for selected variants that define it.",
    )
    ap.add_argument(
        "--dirichlet-kappa",
        type=_positive_finite_float,
        default=None,
        help="Override alpha_prior for selected dirichlet_smc variants.",
    )
    ap.add_argument(
        "--method-variant",
        action="append",
        default=None,
        help="Run only this method variant after group filtering. Repeat as needed.",
    )
    ap.add_argument("--experiment-id", default=None)
    ap.add_argument("--family-id", default=None)
    ap.add_argument("--setting-id", default=None)

    return ap.parse_args(argv)


def _prepare_variants(
    variants: Sequence[Dict[str, Any]],
    variant_group: str,
    method_variant_filter: Optional[Sequence[str]],
    c_trunc: Optional[float],
    dirichlet_kappa: Optional[float] = None,
) -> list[Dict[str, Any]]:
    selected = sorted(variants, key=lambda v: str(v.get("name", "")))

    names = [v["name"] for v in selected]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate variant names detected: {names}")

    if variant_group != "all":
        selected = [
            v
            for v in selected
            if variant_group in v.get("groups", [v.get("group", "local")])
        ]

    if not selected:
        raise ValueError(
            f"No variants left after filtering with --variant-group={variant_group}"
        )

    if method_variant_filter:
        available = {v["name"] for v in selected}
        requested = set(method_variant_filter)
        unknown = sorted(requested - available)
        if unknown:
            raise ValueError(
                "Unknown --method-variant after group filtering: "
                f"{unknown}. Available variants: {sorted(available)}"
            )
        selected = [v for v in selected if v["name"] in requested]

    prepared = []
    used_dirichlet_kappa = False
    for variant in selected:
        cfg = dict(variant.get("cfg", {}))
        if c_trunc is not None and "c_trunc" in cfg:
            cfg["c_trunc"] = c_trunc
        if (
            dirichlet_kappa is not None
            and variant.get("method") == "dirichlet_smc"
            and "alpha_prior" in cfg
        ):
            cfg["alpha_prior"] = dirichlet_kappa
            used_dirichlet_kappa = True
        prepared.append({**variant, "cfg": cfg})

    if dirichlet_kappa is not None and not used_dirichlet_kappa:
        raise ValueError(
            "--dirichlet-kappa was supplied, but no selected dirichlet_smc "
            "variant with alpha_prior is available."
        )

    return prepared


def _safe_jsonable(obj: Any) -> Any:
    """
    Convert nested structures to JSON-safe types and reject opaque objects.
    """
    if obj is None:
        return None
    if isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_safe_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _safe_jsonable(v) for k, v in obj.items()}
    # numpy scalars
    if isinstance(obj, np.generic):
        return obj.item()

    raise TypeError(f"Object is not JSON-serializable: {type(obj).__name__}")


def global_replicate_id(
    shard_idx: int, replicates: int, replicate_in_shard: int
) -> int:
    return int(shard_idx * replicates + replicate_in_shard)


def replicate_seed_sequence(
    global_seed: int,
    scenario_seed_id: int,
    global_replicate: int,
) -> np.random.SeedSequence:
    return np.random.SeedSequence(
        [
            int(global_seed),
            DATA_SEED_NAMESPACE,
            int(scenario_seed_id),
            int(global_replicate),
        ]
    )


def method_seed_sequence(
    global_seed: int,
    scenario_seed_id: int,
    global_replicate: int,
    method_seed_id: int,
) -> np.random.SeedSequence:
    return np.random.SeedSequence(
        [
            int(global_seed),
            METHOD_SEED_NAMESPACE,
            int(scenario_seed_id),
            int(global_replicate),
            int(method_seed_id),
        ]
    )


def _variant_seed_pairing_key(variant: Dict[str, Any]) -> str:
    return str(variant.get("seed_pairing_key", variant["name"]))


def _variant_seed_id(variant: Dict[str, Any]) -> int:
    pairing_key = _variant_seed_pairing_key(variant)
    if pairing_key != variant["name"]:
        return stable_method_seed_id(pairing_key)
    return int(variant.get("seed_id", stable_method_seed_id(variant["name"])))


def _git_metadata() -> Dict[str, Any]:
    def run(*args: str) -> str:
        try:
            return subprocess.check_output(
                args, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return "unknown"

    return {
        "git_commit": run("git", "rev-parse", "HEAD"),
        "git_dirty": bool(run("git", "status", "--porcelain")),
    }


def _environment_metadata() -> Dict[str, Any]:
    packages = {}
    for name in ("numpy", "scipy", "pandas", "pyarrow", "particles", "pymc", "confseq"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    processor = platform.processor()
    if os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
                processor = next(
                    line.split(":", 1)[1].strip()
                    for line in cpuinfo
                    if line.startswith("model name")
                )
        except (OSError, StopIteration):
            pass
    elif platform.system() == "Darwin":
        try:
            processor = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    if not processor:
        processor = platform.machine()
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": processor,
        "packages": packages,
    }


def main() -> None:
    args = parse_args()
    task_started_at_utc = datetime.now(timezone.utc).isoformat()

    # Validate sharding args early (SLURM safety)
    if args.shards < 1:
        raise ValueError("--shards must be >= 1")
    if args.replicates < 1:
        raise ValueError("--replicates must be >= 1")
    if args.shard_idx < 0 or args.shard_idx >= args.shards:
        raise ValueError(f"--shard-idx must be in [0, {args.shards - 1}]")

    suite = default_suite()
    if args.scenario_idx < 0 or args.scenario_idx >= len(suite):
        raise ValueError(
            f"--scenario-idx out of range. Must be in [0,{len(suite) - 1}]"
        )

    scen = suite[args.scenario_idx]
    scenario_id = scen["scenario_id"]
    scenario_seed_id = int(scen.get("seed_id", args.scenario_idx))
    dgp_name = scen["dgp"]
    dgp_params = dict(scen["dgp_params"])
    n = int(scen["n"])
    alpha = float(scen["alpha"])

    print(scenario_id)

    extension_task = None
    extension_fields = (args.experiment_id, args.family_id, args.setting_id)
    if any(value is not None for value in extension_fields):
        if not all(value is not None for value in extension_fields):
            raise ValueError(
                "--experiment-id, --family-id, and --setting-id must be "
                "supplied together"
            )
        if args.method_variant or args.c_trunc is not None or args.dirichlet_kappa:
            raise ValueError(
                "Extension tasks resolve their own variants and settings; do not also "
                "supply method or ablation overrides"
            )
        from benchmarks.extension_specs import resolve_extension_task

        extension_task = resolve_extension_task(
            args.experiment_id, args.family_id, args.setting_id, args.scenario_idx
        )

    variants = _prepare_variants(
        scen["method_variants"],
        variant_group="all" if extension_task else args.variant_group,
        method_variant_filter=(
            [variant["name"] for variant in extension_task["variants"]]
            if extension_task
            else args.method_variant
        ),
        c_trunc=extension_task.get("c_trunc") if extension_task else args.c_trunc,
        dirichlet_kappa=(
            extension_task.get("dirichlet_kappa")
            if extension_task
            else args.dirichlet_kappa
        ),
    )
    if extension_task is not None:
        resolved_by_name = {
            variant["name"]: variant for variant in extension_task["variants"]
        }
        pairing_keys = {
            variant["name"]: variant["seed_pairing_key"]
            for variant in extension_task["variants"]
        }
        resolved_config_keys = (
            "c_trunc",
            "alpha_prior",
            "construction",
            "inversion",
            "root_tol",
            "prior_a",
            "prior_b",
            "grid_size",
            "audit_pointwise",
        )
        prepared = []
        for variant in variants:
            cfg = dict(variant.get("cfg", {}))
            resolved_cfg = resolved_by_name[variant["name"]].get("cfg", {})
            for key in resolved_config_keys:
                if key in resolved_cfg:
                    cfg[key] = resolved_cfg[key]
            prepared.append(
                {
                    **variant,
                    "cfg": cfg,
                    "seed_pairing_key": pairing_keys[variant["name"]],
                }
            )
        variants = prepared

    checkpoints = default_checkpoints(n, k=args.checkpoints_k)

    global_replicate_start = global_replicate_id(args.shard_idx, args.replicates, 0)
    global_replicate_stop = global_replicate_id(
        args.shard_idx, args.replicates, args.replicates - 1
    )

    dgp_fn = DGP_REGISTRY[dgp_name]
    rows = []
    environment_meta = _environment_metadata()

    for r in range(args.replicates):
        print(f"Running replicate {r} of {args.replicates} in shard {args.shard_idx}")

        global_replicate = global_replicate_id(args.shard_idx, args.replicates, r)
        ss_rep = replicate_seed_sequence(
            args.global_seed, scenario_seed_id, global_replicate
        )
        if args.progress_every > 0 and (r % args.progress_every == 0):
            print(
                f"[scenario={args.scenario_idx} with name {scenario_id}\t"
                f"shard={args.shard_idx}/{args.shards}]\t"
                f"replicate {global_replicate} ({r}/{args.replicates} in shard)",
                flush=True,
            )

        rng_data = np.random.default_rng(ss_rep)

        rng_methods = {
            v["name"]: np.random.default_rng(
                method_seed_sequence(
                    args.global_seed,
                    scenario_seed_id,
                    global_replicate,
                    _variant_seed_id(v),
                )
            )
            for v in variants
        }

        # generate data
        dgp_res = dgp_fn(rng=rng_data, n=n, **dgp_params)
        x = np.asarray(dgp_res.x, dtype=float)
        data_sha256 = hashlib.sha256(x.tobytes(order="C")).hexdigest()
        mu = float(dgp_res.mu)
        meta = dict(dgp_res.meta)

        offset = global_replicate % len(variants)
        execution_variants = variants[offset:] + variants[:offset]
        for execution_order, v in enumerate(execution_variants):
            variant_name = v["name"]
            base_method = v["method"]
            cfg = dict(v.get("cfg", {}))
            cfg["verbose"] = bool(args.method_verbose)

            print(f"Running variant {variant_name} of method {base_method}")

            # if the method uses temporary global seeding, record it
            cfg.setdefault(
                "seed_method", int(rng_methods[variant_name].integers(0, 2**31 - 1))
            )

            t0 = time.perf_counter()
            ok = True
            err = None
            cs = None
            method_meta: Dict[str, Any] = {}

            try:
                out = METHOD_REGISTRY[base_method](
                    x=x, alpha=alpha, cfg=cfg, rng_method=rng_methods[variant_name]
                )
                cs = out.cs
                method_meta = dict(out.meta)
            except Exception as e:
                ok = False
                err = repr(e)
                if args.fail_fast:
                    raise
                if args.method_verbose:
                    print(
                        f"Method {base_method} variant {variant_name} failed: {err}",
                        flush=True,
                    )
                    traceback.print_exc()

            dt = time.perf_counter() - t0

            row: Dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "run_id": os.environ.get("RUN_ID"),
                "experiment_id": args.experiment_id,
                "family_id": args.family_id,
                "setting_id": args.setting_id,
                "scenario_id": scenario_id,
                "scenario_seed_id": scenario_seed_id,
                "scenario_idx": args.scenario_idx,
                "shard_idx": args.shard_idx,
                "shards": args.shards,
                "replicate": global_replicate,
                "replicate_in_shard": r,
                "global_seed": args.global_seed,
                "data_seed_words": [
                    int(args.global_seed),
                    DATA_SEED_NAMESPACE,
                    scenario_seed_id,
                    global_replicate,
                ],
                "data_sha256": data_sha256,
                "method": base_method,
                "method_variant": variant_name,
                "seed_pairing_key": _variant_seed_pairing_key(v),
                "method_seed_id": _variant_seed_id(v),
                "method_seed_words": [
                    int(args.global_seed),
                    METHOD_SEED_NAMESPACE,
                    scenario_seed_id,
                    global_replicate,
                    _variant_seed_id(v),
                ],
                "execution_order": execution_order,
                "c_trunc": cfg.get("c_trunc"),
                "construction": cfg.get("construction", "pointwise"),
                "inversion": cfg.get("inversion"),
                "root_tol": cfg.get("root_tol"),
                "prior_a": cfg.get("prior_a"),
                "prior_b": cfg.get("prior_b"),
                "dirichlet_kappa": cfg.get("alpha_prior"),
                "audit_pointwise": cfg.get("audit_pointwise", False),
                "ok": ok,
                "error": err,
                "runtime_s": float(dt),
                "timing_scope": "method_call_only",
                "n": n,
                "alpha": alpha,
                "mu": mu,
                "hostname": socket.gethostname(),
                "processor": environment_meta["processor"],
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
                "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
                **meta,
                **method_meta,
            }

            if ok:
                summ = summarize_cs(
                    cs=np.asarray(cs, float), mu=mu, checkpoints=checkpoints
                )
                row.update(summ)

            rows.append(row)

    df = pd.DataFrame(rows)

    # save
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    write_dataframe(df, args.out)

    # write metadata sidecar
    sidecar = os.path.splitext(args.out)[0] + ".meta.json"
    git_meta = _git_metadata()
    manifest_scenario = next(
        (
            scenario
            for scenario in suite_manifest()
            if scenario["scenario_id"] == scenario_id
        ),
        None,
    )
    selected_manifest_variants = []
    if manifest_scenario is not None:
        manifest_by_name = {
            variant["name"]: variant for variant in manifest_scenario["method_variants"]
        }
        for variant in variants:
            manifest_variant = dict(manifest_by_name[variant["name"]])
            manifest_cfg = dict(manifest_variant["cfg"])
            for key in (
                "c_trunc",
                "alpha_prior",
                "construction",
                "inversion",
                "root_tol",
                "prior_a",
                "prior_b",
                "audit_pointwise",
            ):
                if key in variant.get("cfg", {}):
                    manifest_cfg[key] = variant["cfg"][key]
            manifest_variant["cfg"] = manifest_cfg
            if extension_task is not None:
                manifest_variant["seed_pairing_key"] = _variant_seed_pairing_key(
                    variant
                )
            selected_manifest_variants.append(manifest_variant)
    write_json(
        {
            "schema_version": SCHEMA_VERSION,
            "run_id": os.environ.get("RUN_ID"),
            "experiment_id": args.experiment_id,
            "family_id": args.family_id,
            "setting_id": args.setting_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "task_started_at_utc": task_started_at_utc,
            "task_finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "scenario_id": scenario_id,
            "scenario_idx": args.scenario_idx,
            "shard_idx": args.shard_idx,
            "shards": args.shards,
            "dgp": dgp_name,
            "dgp_params": dgp_params,
            "n": n,
            "alpha": alpha,
            "replicates": args.replicates,
            "replicate_in_shard_start": 0,
            "replicate_in_shard_stop": args.replicates - 1,
            "global_replicate_start": global_replicate_start,
            "global_replicate_stop": global_replicate_stop,
            "global_seed": args.global_seed,
            "scenario_seed_id": scenario_seed_id,
            "c_trunc": (
                extension_task.get("c_trunc") if extension_task else args.c_trunc
            ),
            "dirichlet_kappa": (
                extension_task.get("dirichlet_kappa")
                if extension_task
                else args.dirichlet_kappa
            ),
            "checkpoints": checkpoints,
            "method_variants": (
                selected_manifest_variants
                if manifest_scenario is not None
                else _safe_jsonable(variants)
            ),
            "method_variant_filter": args.method_variant,
            "variant_group": "all" if extension_task else args.variant_group,
            "hostname": socket.gethostname(),
            **git_meta,
            "environment": environment_meta,
            "slurm_env": _safe_jsonable(
                {k: v for k, v in os.environ.items() if k.startswith("SLURM_")}
            ),
        },
        sidecar,
    )


if __name__ == "__main__":
    main()
