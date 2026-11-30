"""Locked specifications for the PPI experiments in Section 6."""

from dataclasses import asdict, dataclass
from typing import Literal

PriorRegime = Literal["accurate", "bad"]

ALPHA = 0.1
GRID_SIZE = 500
GRID_SPACING = 1.0 / GRID_SIZE
GRID_CANDIDATES = GRID_SIZE - 1
PROPOSED_C_TRUNC = 0.95
SMC_PARTICLES = 20
SMC_CHAIN_LENGTH = 50
ETEL_INTEGRATION_POINTS = 1000
RETEL_TAU = 1.0
RETEL_REGULARISER = "Two-points"
MDP_CONCENTRATION = 50.0
UP_QUADRATURE_SIZE = 2000
HK_C_TRUNC = 0.5
HK_THETA = 0.5
HK_PRIOR_MEAN = 0.5
HK_PRIOR_VARIANCE = 0.25
NU_GAMMA_SHAPE = 7.5
NU_GAMMA_RATE = 1.0
BAD_PRIOR_MEAN = 0.45

ALL_METHODS = (
    "precise",
    "up",
    "empirical",
    "hedged_kelly",
    "ppi_precise",
    "ppi_up",
    "ppi_empirical",
    "ppi_hedged_kelly",
    "ppi_parametric",
    "ppi_mdp",
    "ppi_betel",
    "ppi_retel",
)
BAYES_METHODS = ("ppi_parametric", "ppi_mdp", "ppi_betel", "ppi_retel")
BASELINE_METHODS = tuple(
    method for method in ALL_METHODS if method not in BAYES_METHODS
)
METHOD_GROUPS = {
    "all": ALL_METHODS,
    "bayes": BAYES_METHODS,
    "baselines": BASELINE_METHODS,
}


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    labeled_sample_size: int
    unlabeled_sample_size: int
    bounds: tuple[float, float]
    rejection_threshold: float


DATASETS = {
    "galaxies": DatasetSpec(
        name="galaxies",
        labeled_sample_size=1000,
        unlabeled_sample_size=15743,
        bounds=(0.0, 1.0),
        rejection_threshold=0.2,
    ),
    "attributedqa": DatasetSpec(
        name="attributedqa",
        labeled_sample_size=500,
        unlabeled_sample_size=2610,
        bounds=(-1.0, 1.0),
        rejection_threshold=0.0,
    ),
}


@dataclass(frozen=True)
class BetaPriorSpec:
    alpha: float
    beta: float
    scaled_mean: float
    original_residual_variance: float


def beta_prior_spec(
    dataset: str,
    regime: PriorRegime,
    bad_prior_mean: float = BAD_PRIOR_MEAN,
) -> BetaPriorSpec:
    """Return the Beta prior on the residual after scaling it to ``[0, 1]``."""
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset: {dataset}")
    if regime not in ("accurate", "bad"):
        raise ValueError(f"unknown prior regime: {regime}")
    if regime == "bad" and dataset != "attributedqa":
        raise ValueError("the bad-prior experiment is defined only for AttributedQA")
    if not 0.0 < bad_prior_mean < 1.0:
        raise ValueError("bad-prior mean must be between zero and one")

    spec = DATASETS[dataset]
    n0 = spec.labeled_sample_size
    outcome_width = spec.bounds[1] - spec.bounds[0]
    residual_variance = 1.0 / n0
    scaled_variance = residual_variance / (4.0 * outcome_width**2)
    scaled_mean = 0.5 if regime == "accurate" else bad_prior_mean
    concentration = scaled_mean * (1.0 - scaled_mean) / scaled_variance - 1.0
    return BetaPriorSpec(
        alpha=scaled_mean * concentration,
        beta=(1.0 - scaled_mean) * concentration,
        scaled_mean=scaled_mean,
        original_residual_variance=residual_variance,
    )


def parameter_manifest(bad_prior_mean: float = BAD_PRIOR_MEAN) -> dict:
    """Return the experiment settings in a JSON-serializable representation."""
    return {
        "alpha": ALPHA,
        "grid_size_denominator": GRID_SIZE,
        "grid_spacing": GRID_SPACING,
        "interior_grid_candidates": GRID_CANDIDATES,
        "proposed_c_trunc": PROPOSED_C_TRUNC,
        "smc_particles": SMC_PARTICLES,
        "smc_chain_length": SMC_CHAIN_LENGTH,
        "etel_integration_points": ETEL_INTEGRATION_POINTS,
        "retel_tau": RETEL_TAU,
        "retel_regulariser": RETEL_REGULARISER,
        "mdp_concentration": MDP_CONCENTRATION,
        "up_quadrature_size": UP_QUADRATURE_SIZE,
        "hedged_kelly": {
            "c_trunc": HK_C_TRUNC,
            "theta": HK_THETA,
            "prior_mean": HK_PRIOR_MEAN,
            "prior_variance": HK_PRIOR_VARIANCE,
        },
        "nu_gamma": {"shape": NU_GAMMA_SHAPE, "rate": NU_GAMMA_RATE},
        "datasets": {name: asdict(spec) for name, spec in DATASETS.items()},
        "methods": {group: list(methods) for group, methods in METHOD_GROUPS.items()},
        "priors": {
            f"{dataset}_{regime}": asdict(
                beta_prior_spec(dataset, regime, bad_prior_mean)
            )
            for dataset, regimes in (
                ("galaxies", ("accurate",)),
                ("attributedqa", ("accurate", "bad")),
            )
            for regime in regimes
        },
    }
