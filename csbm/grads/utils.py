import warnings
from functools import lru_cache

import numpy as np
import scipy.special as sc


def _2f1_1_p_c_series(p, c, w, *, tol=1e-14, max_terms=200, denom_tol=1e-14):
    """
    Series for 2F1(1,p;c;w) = sum_{k>=0} (p)_k/(c)_k * w^k, valid for |w|<1,
    with fast convergence when |w| is modest (e.g. <= 0.3).

    Returns:
      s: approximation
      need_fallback: boolean mask where series is unsafe (c+k ~ 0) or did not converge
      in max_terms
    """
    p, c, w = np.broadcast_arrays(p, c, w)
    s = np.ones_like(w, dtype=float)  # sum
    t = np.ones_like(w, dtype=float)  # current term

    active = np.ones_like(w, dtype=bool)  # still iterating
    need_fallback = np.zeros_like(w, dtype=bool)  # unsafe or not converged

    for k in range(max_terms):
        if not np.any(active):
            break

        denom = c + k

        bad = active & (np.abs(denom) < denom_tol)
        if np.any(bad):
            need_fallback[bad] = True
            active[bad] = False

        ak = active
        if not np.any(ak):
            break

        t[ak] *= (p[ak] + k) / denom[ak] * w[ak]
        s[ak] += t[ak]

        done = ak & (np.abs(t) <= tol * np.abs(s))
        active[done] = False

    # if still active, we hit max_terms without converging
    if np.any(active):
        need_fallback[active] = True

    return s, need_fallback


def _2f1_zero_balanced_1_p_series(p, w, *, tol=1e-14, max_terms=200):
    """
    Series for 2F1(1,p;p+1;z) around z=1 with w=1-z.

    This is the q=1 limiting case of the connection formula. The loop is over
    terms only; all active entries are updated vectorially.
    """
    p, w = np.broadcast_arrays(p, w)
    ww = np.maximum(w, np.finfo(float).tiny)
    logw = np.log(ww)

    s = sc.digamma(1.0) - sc.digamma(p) - logw
    coeff = np.ones_like(w, dtype=float)
    active = np.ones_like(w, dtype=bool)
    need_fallback = np.zeros_like(w, dtype=bool)

    for n in range(1, max_terms):
        if not np.any(active):
            break

        coeff[active] *= (p[active] + n - 1.0) / n * w[active]
        term = coeff * (sc.digamma(n + 1.0) - sc.digamma(p + n) - logw)
        s[active] += term[active]

        done = active & (np.abs(term) <= tol * np.abs(s))
        active[done] = False

    if np.any(active):
        need_fallback[active] = True

    return p * s, need_fallback


def _hyp2f1_1_p_pq_over_alpha(
    p,
    q,
    z,
    alpha,
    *,
    rho=0.32,
    z1_tol=1e-14,
    q1_tol=1e-6,
    w_q1_max=1e-6,  # only trust the q≈1 log form when w is genuinely tiny
    int_tol=1e-12,  # "treat as integer" tolerance (tight)
    int_avoid_tol=1e-8,  # "avoid connection formula near integer" tolerance (looser)
    q_int_large=30.0,  # retained for keyword compatibility; no longer used
    w_int_small=1e-8,  # if w is tiny, z=1 limit is safe even for small integer q
    tol=1e-14,
):
    """
    Evaluate 2F1(1,p;p+q;z)/alpha for real z in [0,1].

    Strategy:
      - near z=1 (w=1-z <= rho):
          * q=1: use the zero-balanced limiting series
          * q≈integer>=2:
              - if w tiny: use z=1 limit
              - else: fallback (integer-difference formula would be needed for accuracy)
          * else: use z=1 connection formula:
              (p+q-1)/(q-1)*2F1(1,p;2-q;w) + Gamma ratio * w^(q-1) * z^-(p+q-1)
            with series for 2F1(1,p;2-q;w)
      - otherwise: fallback to SciPy
    """
    p, q, z, alpha = np.broadcast_arrays(
        np.asarray(p, float),
        np.asarray(q, float),
        np.asarray(z, float),
        np.asarray(alpha, float),
    )
    Einv = np.empty_like(z, dtype=float)

    tiny = np.finfo(float).tiny
    w = 1.0 - z
    dz = w  # naming

    # "z is effectively 1" (not exact equality)
    exact1 = dz <= z1_tol

    handled = np.zeros_like(z, dtype=bool)

    if np.any(exact1):
        qq = q[exact1]
        pp = p[exact1]
        aa = alpha[exact1]
        lim = (pp + qq - 1.0) / (qq - 1.0)
        Einv[exact1] = np.where(qq > 1.0, lim / aa, np.inf)
        handled[exact1] = True

    remaining = ~handled
    if not np.any(remaining):
        return Einv

    # only designed for real z in [0,1] (your beta_score usage)
    near1 = remaining & (z >= 0.0) & (z <= 1.0) & (w >= 0.0) & (w <= rho)

    # q=1: use the zero-balanced limiting series. Near-but-not-equal q avoids
    # the connection formula below and goes through the vectorized SciPy fallback.
    use_q1 = near1 & (np.abs(q - 1.0) <= int_tol)
    if np.any(use_q1):
        idx_q1 = np.flatnonzero(use_q1)
        pp = p.flat[idx_q1]
        ww = w.flat[idx_q1]
        aa = alpha.flat[idx_q1]
        F_q1, need_fb = _2f1_zero_balanced_1_p_series(pp, ww, tol=tol)

        if np.any(need_fb):
            bad_idx = idx_q1[need_fb]
            small_bad = w.flat[bad_idx] <= w_q1_max
            if np.any(small_bad):
                small_idx = bad_idx[small_bad]
                pp_bad = p.flat[small_idx]
                zz_bad = np.maximum(z.flat[small_idx], tiny)
                ww_bad = np.maximum(w.flat[small_idx], tiny)
                zpow = np.exp(-pp_bad * np.log(zz_bad))  # zz^{-pp}
                F_asym = (
                    pp_bad
                    * zpow
                    * (-np.log(ww_bad) + sc.digamma(pp_bad) + np.euler_gamma)
                )
                Einv.flat[small_idx] = F_asym / alpha.flat[small_idx]

            if np.any(~small_bad):
                fallback_idx = bad_idx[~small_bad]
                Einv.flat[fallback_idx] = (
                    sc.hyp2f1(
                        1.0,
                        p.flat[fallback_idx],
                        (p + q).flat[fallback_idx],
                        z.flat[fallback_idx],
                    )
                    / alpha.flat[fallback_idx]
                )
            handled.flat[bad_idx] = True

        ok = ~need_fb
        if np.any(ok):
            Einv.flat[idx_q1[ok]] = F_q1[ok] / aa[ok]
            handled.flat[idx_q1[ok]] = True

    remaining = ~handled
    if not np.any(remaining):
        return Einv

    # integer proximity
    k = np.rint(q)

    is_q1_avoid = np.abs(q - 1.0) <= q1_tol
    is_int_tight = (np.abs(q - k) <= int_tol) & (k >= 2)
    is_int_avoid = is_q1_avoid | ((np.abs(q - k) <= int_avoid_tol) & (k >= 2))

    # integer-q branch: only safe if w is tiny
    use_int_q = near1 & is_int_tight & (w <= w_int_small)
    if np.any(use_int_q):
        pp = p[use_int_q]
        qq = q[use_int_q]
        aa = alpha[use_int_q]
        lim = (pp + qq - 1.0) / (qq - 1.0)
        Einv[use_int_q] = lim / aa
        handled[use_int_q] = True

    remaining = ~handled
    if not np.any(remaining):
        return Einv

    # connection formula: avoid q near integers where cancellation/log terms matter
    use_connection = near1 & ~is_int_avoid & ~handled
    if np.any(use_connection):
        idx_conn = np.flatnonzero(use_connection)

        pp = p.flat[idx_conn]
        qq = q.flat[idx_conn]
        zz = np.maximum(z.flat[idx_conn], tiny)
        ww = np.maximum(w.flat[idx_conn], tiny)
        aa = alpha.flat[idx_conn]

        c = 2.0 - qq
        F1, need_fb = _2f1_1_p_c_series(pp, c, ww, tol=tol)

        # fallback for problematic series entries
        if np.any(need_fb):
            bad_idx = idx_conn[need_fb]
            Einv.flat[bad_idx] = (
                sc.hyp2f1(1.0, p.flat[bad_idx], (p + q).flat[bad_idx], z.flat[bad_idx])
                / alpha.flat[bad_idx]
            )
            handled.flat[bad_idx] = True

        ok = ~need_fb
        if np.any(ok):
            pp_ok = pp[ok]
            qq_ok = qq[ok]
            zz_ok = zz[ok]
            ww_ok = ww[ok]
            aa_ok = aa[ok]
            F1_ok = F1[ok]

            const = (pp_ok + qq_ok - 1.0) / (qq_ok - 1.0)
            term1 = const * F1_ok

            # signed gamma factor, log-space magnitude
            sgn = sc.gammasgn(1.0 - qq_ok)
            logcoef = (
                sc.gammaln(pp_ok + qq_ok)
                + sc.gammaln(1.0 - qq_ok)  # log|Gamma(1-q)|
                - sc.gammaln(pp_ok)
                + (qq_ok - 1.0) * np.log(ww_ok)
                - (pp_ok + qq_ok - 1.0) * np.log(zz_ok)
            )
            term2 = sgn * np.exp(logcoef)

            Einv.flat[idx_conn[ok]] = (term1 + term2) / aa_ok
            handled.flat[idx_conn[ok]] = True

    # final fallback: anything not handled
    other = ~handled
    if np.any(other):
        Einv[other] = (
            sc.hyp2f1(
                1.0,
                p[other],
                p[other] + q[other],
                z[other],
            )
            / alpha[other]
        )

    return Einv


@lru_cache(maxsize=None)
def _beta_quadrature_nodes(a: float, b: float, n_quad: int):
    t, w = sc.roots_jacobi(n_quad, b - 1.0, a - 1.0)
    x = 0.5 * (t + 1.0)
    W = (0.5) ** (a + b - 1.0) * w / sc.beta(a, b)
    return x, W


def _beta_score_quadrature(lam, m, a, b, *, n_quad=256):
    """
    Quadrature fallback for beta_score.

    The common beta_score path is fully vectorized. This fallback is intended
    for rare non-finite hypergeometric evaluations and groups by repeated
    (a,b) pairs so oracle grids remain vectorized.
    """
    a, b, m, lam = np.broadcast_arrays(
        np.asarray(a, float),
        np.asarray(b, float),
        np.asarray(m, float),
        np.asarray(lam, float),
    )
    out = np.empty_like(lam, dtype=float)

    out_flat = out.ravel()
    lam_flat = lam.ravel()
    m_flat = m.ravel()
    a_flat = a.ravel()
    b_flat = b.ravel()

    ab = np.column_stack((a_flat, b_flat))
    unique_ab, inverse = np.unique(ab, axis=0, return_inverse=True)

    for j, (aa, bb) in enumerate(unique_ab):
        idx = inverse == j
        x, W = _beta_quadrature_nodes(float(aa), float(bb), int(n_quad))
        y = x[:, None] - m_flat[idx]
        out_flat[idx] = np.sum(
            W[:, None] * (y / (1.0 + lam_flat[idx] * y)),
            axis=0,
        )

    return out


def beta_score(lam, m, a, b, *, lam_small=1e-8):
    """
    f(lam) = E[(X-m)/(1+lam(X-m))], X~Beta(a,b).
    Stable for bracketing/root-finding.
    """
    a, b, m, lam = np.broadcast_arrays(
        np.asarray(a, float),
        np.asarray(b, float),
        np.asarray(m, float),
        np.asarray(lam, float),
    )
    mu = a / (a + b)
    out = np.empty_like(mu)

    small = np.abs(lam) <= lam_small
    if np.any(small):
        # first-order is often enough for bracketing near 0
        # f(lam) = (mu-m) - lam E[(X-m)^2] + O(lam^2)
        var = (a * b) / (np.square(a + b) * (a + b + 1.0))
        second = var + np.square(mu - m)
        out[small] = (mu - m)[small] - lam[small] * second[small]

    if np.any(~small):
        alpha = 1.0 - lam[~small] * m[~small]

        Einv = np.empty_like(alpha)

        lam_ns = lam[~small]
        m_ns = m[~small]
        a_ns = a[~small]
        b_ns = b[~small]

        # lam <= 0 -> z >= 0 (safe to form z)
        mask_neg = lam_ns <= 0.0
        if np.any(mask_neg):
            z = -lam_ns[mask_neg] / alpha[mask_neg]  # finite, in [0,1]
            Einv[mask_neg] = _hyp2f1_1_p_pq_over_alpha(
                a_ns[mask_neg], b_ns[mask_neg], z, alpha[mask_neg]
            )

        # Pfaff transformation
        # lam > 0 -> z < 0
        # don't form z -> compute Pfaff arguments directly:
        #   w = z / (z - 1) = lam / (lam + alpha)
        #   alpha2 = alpha * (1 - z) = alpha + lam
        mask_pos = ~mask_neg
        if np.any(mask_pos):
            lp = lam_ns[mask_pos]
            ap = alpha[mask_pos]
            w = lp / (lp + ap)  # in (0,1)
            alpha2 = lp + ap  # positive; equals alpha * (1 - z)
            Einv[mask_pos] = _hyp2f1_1_p_pq_over_alpha(
                b_ns[mask_pos], a_ns[mask_pos], w, alpha2
            )

        out_ns = (1.0 - Einv) / lam_ns
        g0 = -m_ns / (1.0 - lam_ns * m_ns)
        g1 = (1.0 - m_ns) / (1.0 + lam_ns * (1.0 - m_ns))
        lower = np.minimum(g0, g1)
        upper = np.maximum(g0, g1)
        tol = 1e-10 * (1.0 + np.maximum(np.abs(lower), np.abs(upper)))
        bad = (~np.isfinite(out_ns)) | (out_ns < lower - tol) | (out_ns > upper + tol)
        if np.any(bad):
            out_ns[bad] = _beta_score_quadrature(
                lam_ns[bad],
                m_ns[bad],
                a_ns[bad],
                b_ns[bad],
            )

        out[~small] = out_ns

    # in what cases does it make sense to get infs?
    is_not_valid = ~np.isfinite(out)
    if np.any(is_not_valid):
        warnings.warn(
            "Warning: beta_score produced invalid values.\n"
            f"lam: {lam[is_not_valid]}\n"
            f"m: {m[is_not_valid]}\n"
            f"a: {a[is_not_valid]}\n"
            f"b: {b[is_not_valid]}"
        )

    return out
