"""Run the Galaxies and AttributedQA PPI experiments."""

import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

# Make the documented ``python applications/ppi/run_experiments.py`` work.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from applications.ppi.config import (  # noqa: E402
    ALPHA,
    BAD_PRIOR_MEAN,
    DATASETS,
    ETEL_INTEGRATION_POINTS,
    GRID_SIZE,
    HK_C_TRUNC,
    HK_PRIOR_MEAN,
    HK_PRIOR_VARIANCE,
    HK_THETA,
    MDP_CONCENTRATION,
    METHOD_GROUPS,
    NU_GAMMA_RATE,
    NU_GAMMA_SHAPE,
    PROPOSED_C_TRUNC,
    RETEL_REGULARISER,
    RETEL_TAU,
    SMC_CHAIN_LENGTH,
    SMC_PARTICLES,
    UP_QUADRATURE_SIZE,
    beta_prior_spec,
    parameter_manifest,
)
from applications.ppi.data import (  # noqa: E402
    AttributedQAData,
    GalaxiesData,
    load_attributedqa,
    load_galaxies,
    sha256_file,
)

DATA_DIR = Path(__file__).parent / "data"
DEFAULT_OUTPUT_DIR = Path(__file__).parent / "runs"
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Task:
    dataset: str
    prior_regime: str
    methods: tuple[str, ...]
    replicate: int
    global_seed: int
    bad_prior_mean: float = BAD_PRIOR_MEAN


@dataclass(frozen=True)
class Result:
    replicate: int
    bounds: np.ndarray
    method_seeds: np.ndarray
    runtime_seconds: np.ndarray
    unlabeled_mean: float
    unlabeled_mean_se: float


_DATA: GalaxiesData | AttributedQAData | None = None
_DATASET: str | None = None


def stable_method_seed(
    global_seed: int, dataset: str, replicate: int, method: str
) -> int:
    """Return a seed independent of scheduling and prior configuration."""
    key = f"{global_seed}\0{dataset}\0{replicate}\0{method}".encode()
    return int.from_bytes(sha256(key).digest()[:4], "little")


def shard_replicates(repetitions: int, shards: int, shard_index: int) -> list[int]:
    if repetitions < 1 or shards < 1:
        raise ValueError("repetitions and shards must be positive")
    if not 0 <= shard_index < shards:
        raise ValueError("shard-index must satisfy 0 <= shard-index < shards")
    return [i for i in range(repetitions) if i % shards == shard_index]


def _load_data(dataset: str):
    if dataset == "galaxies":
        return load_galaxies(DATA_DIR / "galaxies.npz")
    if dataset == "attributedqa":
        return load_attributedqa(DATA_DIR / "ratings.csv")
    raise ValueError(f"unknown dataset: {dataset}")


def _initialize_worker(dataset: str) -> None:
    global _DATA, _DATASET
    _DATA = _load_data(dataset)
    _DATASET = dataset


def _sample(task: Task) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if _DATA is None or _DATASET != task.dataset:
        raise RuntimeError("worker data were not initialized")
    rng = np.random.default_rng([task.global_seed, task.replicate])
    n = DATASETS[task.dataset].labeled_sample_size

    if task.dataset == "galaxies":
        if not isinstance(_DATA, GalaxiesData):
            raise TypeError("worker has the wrong dataset type")
        permutation = rng.permutation(len(_DATA.y))
        labeled, unlabeled = permutation[:n], permutation[n:]
        return _DATA.y[labeled], _DATA.yhat[labeled], _DATA.yhat[unlabeled]

    if not isinstance(_DATA, AttributedQAData):
        raise TypeError("worker has the wrong dataset type")
    labeled = rng.permutation(len(_DATA.y))[:n]
    return _DATA.y[labeled], _DATA.yhat[labeled], _DATA.yhat_unlabeled


def _priors(dataset: str, regime: str, bad_prior_mean: float):
    import scipy.stats as stats
    from particles import distributions as dists

    spec = beta_prior_spec(dataset, regime, bad_prior_mean)
    mean_prior = stats.beta(a=spec.alpha, b=spec.beta)
    parameter_prior = dists.StructDist(
        {
            "m": dists.Beta(spec.alpha, spec.beta),
            "k": dists.Gamma(NU_GAMMA_SHAPE, NU_GAMMA_RATE),
        }
    )
    return mean_prior, parameter_prior


def _unit_cs(method, x, *, seed, mean_prior, parameter_prior):
    from benchmarks import methods as benchmark_methods

    runners = {
        "precise": benchmark_methods.precise_co96,
        "up": benchmark_methods.universal_portfolio,
        "empirical": benchmark_methods.empirical,
        "hedged_kelly": benchmark_methods.hedged_kelly,
        "parametric": benchmark_methods.param_smc,
        "mdp": benchmark_methods.dirichlet_smc,
        "betel": benchmark_methods.betel,
        "retel": benchmark_methods.retel,
    }
    config = {
        "grid_size": GRID_SIZE,
        "c_trunc": PROPOSED_C_TRUNC,
        "running_intersection": True,
        "verbose": False,
        "seed_method": seed,
    }
    if method == "up":
        config.update(c_trunc=None, k=UP_QUADRATURE_SIZE)
    elif method == "hedged_kelly":
        config.update(
            c_trunc=HK_C_TRUNC,
            theta=HK_THETA,
            prior_mean=HK_PRIOR_MEAN,
            prior_variance=HK_PRIOR_VARIANCE,
            parallel=False,
        )
    elif method == "parametric":
        config.update(
            prior=parameter_prior,
            num_particles=SMC_PARTICLES,
            len_chain=SMC_CHAIN_LENGTH,
        )
    elif method == "mdp":
        config.update(
            prior=parameter_prior,
            alpha_prior=MDP_CONCENTRATION,
            num_particles=SMC_PARTICLES,
            len_chain=SMC_CHAIN_LENGTH,
        )
    elif method == "betel":
        config.update(prior=mean_prior, num_samples=ETEL_INTEGRATION_POINTS)
    elif method == "retel":
        config.update(
            prior=mean_prior,
            num_samples=ETEL_INTEGRATION_POINTS,
            regulariser=RETEL_REGULARISER,
            tau_n_const=RETEL_TAU,
        )
    if method not in runners:
        raise ValueError(f"unknown method: {method}")
    rng = np.random.default_rng(seed)
    return runners[method](x, ALPHA, config, rng).cs


def _run_method(method, y, yhat, yhat_unlabeled, *, bounds, seed, priors):
    from csbm.ppi.mean import ppi_mean_cs_split

    mean_prior, parameter_prior = priors

    def unit_cs(name, x):
        return _unit_cs(
            name,
            x,
            seed=seed,
            mean_prior=mean_prior,
            parameter_prior=parameter_prior,
        )

    if method.startswith("ppi_"):
        return ppi_mean_cs_split(
            y,
            yhat,
            yhat_unlabeled,
            lambda x, _alpha: unit_cs(method.removeprefix("ppi_"), x),
            alpha=ALPHA,
            point_estimate=True,
            bounds=bounds,
        )

    a, b = bounds
    return unit_cs(method, (y - a) / (b - a)) * (b - a) + a


def _run_replicate(task: Task) -> Result:
    y, yhat, yhat_unlabeled = _sample(task)
    spec = DATASETS[task.dataset]
    priors = _priors(task.dataset, task.prior_regime, task.bad_prior_mean)
    bounds = np.empty((len(task.methods), len(y), 2))
    seeds = np.empty(len(task.methods), dtype=np.uint32)
    runtimes = np.empty(len(task.methods))

    for j, method in enumerate(task.methods):
        seeds[j] = stable_method_seed(
            task.global_seed, task.dataset, task.replicate, method
        )
        started = time.perf_counter()
        cs = np.asarray(
            _run_method(
                method,
                y,
                yhat,
                yhat_unlabeled,
                bounds=spec.bounds,
                seed=int(seeds[j]),
                priors=priors,
            ),
            dtype=float,
        )
        runtimes[j] = time.perf_counter() - started
        if cs.shape != (len(y), 2) or not np.all(np.isfinite(cs)):
            raise ValueError(f"{method} returned invalid confidence bounds")
        bounds[j] = cs

    return Result(
        replicate=task.replicate,
        bounds=bounds,
        method_seeds=seeds,
        runtime_seconds=runtimes,
        unlabeled_mean=float(np.mean(yhat_unlabeled)),
        unlabeled_mean_se=float(
            np.std(yhat_unlabeled, ddof=1) / np.sqrt(len(yhat_unlabeled))
        ),
    )


def _execute(
    tasks: Sequence[Task],
    jobs: int,
    worker: Callable[[Task], Result] = _run_replicate,
) -> list[Result]:
    if jobs < 1:
        raise ValueError("jobs must be positive")
    if jobs == 1:
        if worker is _run_replicate:
            _initialize_worker(tasks[0].dataset)
        return [worker(task) for task in tasks]
    initializer = _initialize_worker if worker is _run_replicate else None
    initargs = (tasks[0].dataset,) if initializer else ()
    with ProcessPoolExecutor(jobs, initializer=initializer, initargs=initargs) as pool:
        return list(pool.map(worker, tasks))


def _atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
        temporary = Path(f.name)
        np.savez_compressed(f, **arrays)
    temporary.replace(path)


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, mode="w", suffix=".json", delete=False
    ) as f:
        temporary = Path(f.name)
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")
    temporary.replace(path)


def _git_state() -> dict:
    try:
        commit = subprocess.run(
            ("git", "rev-parse", "HEAD"),
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ("git", "status", "--porcelain", "--untracked-files=no"),
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        )
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"error": str(exc)}


def _versions() -> dict:
    packages = {}
    for name in ("csbm", "numpy", "scipy", "particles", "pandas", "confseq"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return packages


def _validate_request(dataset: str, regime: str, method_group: str) -> None:
    if regime == "bad" and dataset != "attributedqa":
        raise ValueError("bad priors are defined only for AttributedQA")
    if regime == "bad" and method_group != "bayes":
        raise ValueError("the bad-prior experiment uses only the four Bayes methods")


def run_experiment(
    *,
    dataset: str,
    prior_regime: str,
    method_group: str,
    repetitions: int = 100,
    global_seed: int = 1,
    jobs: int = 1,
    shards: int = 1,
    shard_index: int = 0,
    bad_prior_mean: float = BAD_PRIOR_MEAN,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> tuple[Path, Path]:
    _validate_request(dataset, prior_regime, method_group)
    beta_prior_spec(dataset, prior_regime, bad_prior_mean)
    if global_seed < 0:
        raise ValueError("global-seed must be nonnegative")
    methods = METHOD_GROUPS[method_group]
    replicate_ids = shard_replicates(repetitions, shards, shard_index)
    if not replicate_ids:
        raise ValueError("this shard has no assigned repetitions")
    tasks = [
        Task(
            dataset,
            prior_regime,
            methods,
            replicate,
            global_seed,
            bad_prior_mean,
        )
        for replicate in replicate_ids
    ]

    started = time.perf_counter()
    results = sorted(_execute(tasks, jobs), key=lambda result: result.replicate)
    wall_time = time.perf_counter() - started
    shard = f"_shard-{shard_index:03d}-of-{shards:03d}" if shards > 1 else ""
    mean = f"_mean-{bad_prior_mean:g}" if prior_regime == "bad" else ""
    stem = (
        f"{dataset}_{prior_regime}_{method_group}{mean}_"
        f"r{repetitions}_seed{global_seed}{shard}"
    )
    output_dir = Path(output_dir)
    results_path = output_dir / f"{stem}.npz"
    manifest_path = output_dir / f"{stem}.json"
    _atomic_npz(
        results_path,
        bounds=np.stack([result.bounds for result in results]),
        method_names=np.asarray(methods),
        replicate_ids=np.asarray(replicate_ids),
        data_seed_entropy=np.asarray(
            [[global_seed, replicate] for replicate in replicate_ids]
        ),
        method_seeds=np.stack([result.method_seeds for result in results]),
        runtime_seconds=np.stack([result.runtime_seconds for result in results]),
        unlabeled_prediction_mean=np.asarray(
            [result.unlabeled_mean for result in results]
        ),
        unlabeled_prediction_standard_error=np.asarray(
            [result.unlabeled_mean_se for result in results]
        ),
    )
    data_path = DATA_DIR / ("galaxies.npz" if dataset == "galaxies" else "ratings.csv")
    slurm = {
        key: os.environ[key]
        for key in ("SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_CPUS_PER_TASK")
        if key in os.environ
    }
    _atomic_json(
        manifest_path,
        {
            "schema_version": SCHEMA_VERSION,
            "arguments": {
                "dataset": dataset,
                "prior_regime": prior_regime,
                "bad_prior_mean": bad_prior_mean,
                "method_group": method_group,
                "repetitions": repetitions,
                "global_seed": global_seed,
                "jobs": jobs,
                "shards": shards,
                "shard_index": shard_index,
            },
            "parameters": parameter_manifest(bad_prior_mean),
            "data_sha256": sha256_file(data_path),
            "results_sha256": sha256_file(results_path),
            "wall_time_seconds": wall_time,
            "git": _git_state(),
            "versions": _versions(),
            "platform": {
                "os": platform.platform(),
                "machine": platform.machine(),
                "processor": platform.processor(),
                "hostname": socket.gethostname(),
                "slurm": slurm,
            },
        },
    )
    return results_path, manifest_path


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(DATASETS), required=True)
    parser.add_argument("--prior-regime", choices=("accurate", "bad"), required=True)
    parser.add_argument("--methods", choices=tuple(METHOD_GROUPS), required=True)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--global-seed", type=int, default=1)
    parser.add_argument("--bad-prior-mean", type=float, default=BAD_PRIOR_MEAN)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = _parse_args(argv)
    results, manifest = run_experiment(
        dataset=args.dataset,
        prior_regime=args.prior_regime,
        method_group=args.methods,
        repetitions=args.repetitions,
        global_seed=args.global_seed,
        jobs=args.jobs,
        shards=args.shards,
        shard_index=args.shard_index,
        bad_prior_mean=args.bad_prior_mean,
        output_dir=args.output_dir,
    )
    print(f"results: {results}")
    print(f"manifest: {manifest}")


if __name__ == "__main__":
    main()
