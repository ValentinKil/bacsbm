from typing import Optional

import numpy as np
import particles
import scipy.optimize.elementwise as oe
import scipy.stats as stats
from particles import distributions as dists
from particles import smc_samplers as ssp

from ...grads.beta import _grad_closed_form_avg, _grad_dirichlet
from ...utils import maybe_tqdm
from ..agrapa import (
    beta_predictive_moments,
    bs_agrapa_from_moments,
    mixture_moments,
    weighted_predictive_moments,
)
from ..utils import (
    finalize_lam_star,
    lambda_bounds,
    root_or_boundary_fallback,
    validate_m_grid,
    validate_x,
)


class BetaMeanConcModel(ssp.StaticModel):
    def logpyt(self, theta, t):
        m = theta["m"]
        k = theta["k"]

        # (mean, concentrantion) -> (a, b)
        a = m * k
        b = (1 - m) * k

        return stats.beta.logpdf(self.data[t], a=a, b=b)


def smc_sampler(data, prior, num_particles=20, len_chain=50, verbose=False):
    model = BetaMeanConcModel(data=data, prior=prior)
    fk_sampler = ssp.IBIS(model, len_chain=len_chain)
    return particles.SMC(
        fk=fk_sampler,
        N=num_particles,
        ESSrmin=0.5,
        store_history=True,
        verbose=verbose > 1,
    )


def bs_dirichlet_smc(
    m_grid: np.ndarray,
    x: np.ndarray,  # [n]
    prior: dists.StructDist,
    *,
    c_trunc: Optional[float] = None,
    x_clip_eps: bool = False,
    verbose: bool = False,
    alpha_prior: float = 100.0,
    num_particles: int = 20,
    len_chain: int = 50,
):
    m_grid = validate_m_grid(m_grid)
    x = validate_x(x)
    grid_size = len(m_grid)
    n = len(x)
    if alpha_prior < 0.0 or not np.isfinite(alpha_prior):
        raise ValueError("alpha_prior must be nonnegative and finite.")
    if num_particles < 1:
        raise ValueError("num_particles must be at least 1.")
    if len_chain < 1:
        raise ValueError("len_chain must be at least 1.")
    eps = np.finfo(np.float64).eps

    lam_l, lam_u, _ = lambda_bounds(m_grid, c_trunc)

    lam_star = np.full((n, grid_size), np.nan)

    if x_clip_eps:
        x = np.clip(x, eps, 1.0 - eps)

    # IBIS wastefree SMC sampler
    # total number of particles at each step is num_particles * len_chain
    smc = smc_sampler(
        data=x,
        prior=prior,
        num_particles=num_particles,
        len_chain=len_chain,
        verbose=verbose > 1,
    )
    smc.run()

    for t in maybe_tqdm(range(n), verbose):
        if t == 0:
            prior_samples = prior.rvs(size=len_chain * num_particles)
            w = None

            m = prior_samples["m"]
            k = prior_samples["k"]

            grad_func = lambda lam, m, a, b, alpha_prior, x, w: _grad_closed_form_avg(
                lam, m, a, b, w
            )
        else:
            p = smc.hist.X[t - 1]  # particles
            w = smc.hist.wgts[t - 1].W  # weights

            m = p.theta["m"]
            k = p.theta["k"]

            grad_func = _grad_dirichlet

        a_samples = np.maximum(m * k, eps)
        b_samples = np.maximum((1 - m) * k, eps)

        x_ = x[:t]  # [t]

        grad_l = grad_func(lam_l, m_grid, a_samples, b_samples, alpha_prior, x_, w)
        grad_u = grad_func(lam_u, m_grid, a_samples, b_samples, alpha_prior, x_, w)

        # concave objective: derivatives decreases in lambda
        left_opt = grad_l <= 0
        right_opt = grad_u >= 0

        # NOTE: ~left_opt not necessary, but used for deterministic behavior
        # in case of numerical issues
        lam_star[t, left_opt] = lam_l[left_opt]
        lam_star[t, right_opt & ~left_opt] = lam_u[right_opt & ~left_opt]

        # Interior root exists iff grad_l > 0 and grad_u < 0
        interior = ~(left_opt | right_opt)

        if np.any(interior):
            res = oe.find_root(
                lambda lam, m: grad_func(
                    lam, m, a_samples, b_samples, alpha_prior, x_, w
                ),
                (lam_l[interior], lam_u[interior]),
                args=(m_grid[interior],),
            )

            lam_star[t, interior] = root_or_boundary_fallback(
                res,
                grad_l[interior],
                grad_u[interior],
                lam_l[interior],
                lam_u[interior],
                strategy_name="bs_dirichlet_smc",
            )

    return finalize_lam_star(
        lam_star,
        n=n,
        m_grid=m_grid,
        c_trunc=c_trunc,
        strategy_name="bs_dirichlet_smc",
    )


def bs_dirichlet_agrapa_smc(
    m_grid: np.ndarray,
    x: np.ndarray,  # [n]
    prior: dists.StructDist,
    *,
    c_trunc: Optional[float] = None,
    x_clip_eps: bool = False,
    verbose: bool = False,
    alpha_prior: float = 100.0,
    num_particles: int = 20,
    len_chain: int = 50,
):
    m_grid = validate_m_grid(m_grid)
    x = validate_x(x)
    n = len(x)
    if alpha_prior < 0.0 or not np.isfinite(alpha_prior):
        raise ValueError("alpha_prior must be nonnegative and finite.")
    if num_particles < 1:
        raise ValueError("num_particles must be at least 1.")
    if len_chain < 1:
        raise ValueError("len_chain must be at least 1.")
    eps = np.finfo(np.float64).eps

    if x_clip_eps:
        x = np.clip(x, eps, 1.0 - eps)

    smc = smc_sampler(
        data=x,
        prior=prior,
        num_particles=num_particles,
        len_chain=len_chain,
        verbose=verbose > 1,
    )
    smc.run()

    mean = np.full(n, np.nan)
    variance = np.full(n, np.nan)

    for t in maybe_tqdm(range(n), verbose):
        if t == 0:
            prior_samples = prior.rvs(size=len_chain * num_particles)
            w = None
            m = prior_samples["m"]
            k = prior_samples["k"]
        else:
            p = smc.hist.X[t - 1]
            w = smc.hist.wgts[t - 1].W
            m = p.theta["m"]
            k = p.theta["k"]

        bayes_mean, bayes_var = beta_predictive_moments(
            m,
            np.maximum(k, eps),
            weights=w,
        )
        if t == 0:
            mean[t], variance[t] = bayes_mean, bayes_var
        else:
            emp_mean, emp_var = weighted_predictive_moments(x[:t], np.ones(t))
            w_bayes = alpha_prior / (alpha_prior + t)
            mean[t], variance[t] = mixture_moments(
                bayes_mean,
                bayes_var,
                emp_mean,
                emp_var,
                w_bayes,
            )

    return bs_agrapa_from_moments(
        m_grid,
        mean,
        variance,
        c_trunc=c_trunc,
        strategy_name="bs_dirichlet_agrapa_smc",
    )
