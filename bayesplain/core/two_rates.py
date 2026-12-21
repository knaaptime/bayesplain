"""The Bayes factor for a difference between two rates, on the log odds scale.

Two binomial rates are written as ``logit(p1) = beta - psi / 2`` and
``logit(p2) = beta + psi / 2``, so ``psi`` is the log odds ratio and ``beta``
the log odds midway between the groups (Kass and Vaidyanathan, 1992). The null
model fixes ``psi = 0``; the alternative gives it a Normal(0, scale) prior.
``beta`` has the same Normal prior under both. This is the A/B-test Bayes
factor of Gronau, Raj, and Wagenmakers (2021), whose defaults, a Normal(0, 1)
on each, are the defaults here.

The point of the parameterization is that the prior the Bayes factor depends
on is a prior on the *size of the difference*. A prior on each rate separately
also moves the Bayes factor, but mostly through where it puts the rates, which
says nothing about whether they differ.

Both marginal likelihoods are integrals of a log-concave function, one over
``beta`` and one over ``(beta, psi)``. They are computed by Gauss-Hermite
quadrature centered on the mode and scaled by the curvature there, which
agrees with brute-force adaptive quadrature to about ten digits on tables with
empty cells and with thousands of observations alike.

Pure functions only. Nothing here knows it is being used to teach.

References
----------
Kass, R. E., and Vaidyanathan, S. K. (1992). Approximate Bayes factors and
orthogonal parameters, with application to testing equality of two binomial
proportions. *Journal of the Royal Statistical Society B*, 54(1), 129-144.

Gronau, Q. F., Raj K. N., A., and Wagenmakers, E.-J. (2021). Informed Bayesian
inference for the A/B test. *Journal of Statistical Software*, 100(17), 1-39.
"""

from __future__ import annotations

import numpy as np
from scipy import special

__all__ = ["log_bayes_factor", "log_bayes_factor_paired"]

#: Quadrature nodes per dimension. Forty already agrees with adaptive
#: quadrature to about 1e-10 on the log scale; the cost is 1,600 likelihood
#: evaluations for the alternative.
NODES = 40


def _log_sigmoid(eta):
    """log(1 / (1 + exp(-eta))), without overflow at either end."""
    return -np.logaddexp(0.0, -eta)


def _log_likelihood(beta, psi, x1, n1, x2, n2):
    """Binomial log likelihood of both groups, without the binomial coefficients.

    The coefficients are the same under both models, so they cancel from the
    Bayes factor.
    """
    e1 = beta - psi / 2.0
    e2 = beta + psi / 2.0
    return (
        x1 * _log_sigmoid(e1)
        + (n1 - x1) * _log_sigmoid(-e1)
        + x2 * _log_sigmoid(e2)
        + (n2 - x2) * _log_sigmoid(-e2)
    )


def _log_normal(x, scale):
    """Log density of a Normal(0, scale)."""
    return -0.5 * (x / scale) ** 2 - np.log(scale) - 0.5 * np.log(2.0 * np.pi)


def _log_marginal_null(x1, n1, x2, n2, beta_scale):
    """Log marginal likelihood with the two rates equal: one dimension."""
    x, n = x1 + x2, n1 + n2
    beta = special.logit((x + 0.5) / (n + 1.0))
    for _ in range(100):
        p = special.expit(beta)
        grad = x - n * p - beta / beta_scale**2
        hess = -n * p * (1.0 - p) - 1.0 / beta_scale**2
        step = grad / hess
        beta -= step
        if abs(step) < 1e-12:
            break
    sd = np.sqrt(-1.0 / hess)
    t, w = special.roots_hermite(NODES)
    nodes = beta + np.sqrt(2.0) * sd * t
    log_f = _log_likelihood(nodes, 0.0, x1, n1, x2, n2) + _log_normal(nodes, beta_scale)
    return float(
        special.logsumexp(np.log(w) + t**2 + log_f) + np.log(np.sqrt(2.0) * sd)
    )


def _log_marginal_alternative(x1, n1, x2, n2, scale, beta_scale):
    """Log marginal likelihood with a Normal(0, scale) log odds ratio: 2-D."""
    theta = np.array([special.logit((x1 + x2 + 0.5) / (n1 + n2 + 1.0)), 0.0])
    for _ in range(200):
        e1 = theta[0] - theta[1] / 2.0
        e2 = theta[0] + theta[1] / 2.0
        p1, p2 = special.expit(e1), special.expit(e2)
        r1, r2 = x1 - n1 * p1, x2 - n2 * p2
        w1, w2 = n1 * p1 * (1.0 - p1), n2 * p2 * (1.0 - p2)
        grad = np.array(
            [
                r1 + r2 - theta[0] / beta_scale**2,
                (r2 - r1) / 2.0 - theta[1] / scale**2,
            ]
        )
        hess = np.array(
            [
                [-(w1 + w2) - 1.0 / beta_scale**2, (w1 - w2) / 2.0],
                [(w1 - w2) / 2.0, -(w1 + w2) / 4.0 - 1.0 / scale**2],
            ]
        )
        step = np.linalg.solve(hess, grad)
        theta = theta - step
        if np.max(np.abs(step)) < 1e-12:
            break
    root = np.linalg.cholesky(np.linalg.inv(-hess))
    t, w = special.roots_hermite(NODES)
    t1, t2 = np.meshgrid(t, t, indexing="ij")
    z = np.stack([t1.ravel(), t2.ravel()])
    points = theta[:, None] + np.sqrt(2.0) * root @ z
    log_w = (np.log(w)[:, None] + np.log(w)[None, :]).ravel() + (z**2).sum(axis=0)
    log_f = (
        _log_likelihood(points[0], points[1], x1, n1, x2, n2)
        + _log_normal(points[0], beta_scale)
        + _log_normal(points[1], scale)
    )
    return float(special.logsumexp(log_w + log_f) + np.log(2.0 * np.linalg.det(root)))


def log_bayes_factor(
    x1: int,
    n1: int,
    x2: int,
    n2: int,
    scale: float = 1.0,
    beta_scale: float = 1.0,
) -> float:
    """Log Bayes factor for 'the two rates differ' against 'they are equal'.

    Parameters
    ----------
    x1, n1 : int
        Successes and trials in the first group.
    x2, n2 : int
        Successes and trials in the second group.
    scale : float, default 1.0
        Standard deviation of the Normal prior on the log odds ratio under the
        alternative. Wider spreads prior belief over larger differences, which
        costs the alternative when the observed difference is modest.
    beta_scale : float, default 1.0
        Standard deviation of the Normal prior on the log odds midway between
        the groups, the same under both models.

    Returns
    -------
    float
        ``log(BF10)``. Positive favors a difference.

    Examples
    --------
    Symmetric in the groups, since the prior on the log odds ratio is centered
    at zero:

    >>> from bayesplain.core import two_rates
    >>> a = two_rates.log_bayes_factor(34, 220, 51, 240)
    >>> b = two_rates.log_bayes_factor(51, 240, 34, 220)
    >>> abs(a - b) < 1e-9
    True
    >>> round(float(a), 3)
    -0.251
    """
    if scale <= 0 or beta_scale <= 0:
        raise ValueError("prior scales must be positive")
    x1, n1, x2, n2 = (float(v) for v in (x1, n1, x2, n2))
    return _log_marginal_alternative(
        x1, n1, x2, n2, scale, beta_scale
    ) - _log_marginal_null(x1, n1, x2, n2, beta_scale)


def log_bayes_factor_paired(n10: float, n01: float, scale: float = 1.0) -> float:
    r"""Log Bayes factor for a change between two paired yes/no measurements.

    Only the cases whose answer changed carry information about a change. Of
    the :math:`D = n_{10} + n_{01}` of them, :math:`n_{01}` changed from no to
    yes. With no change that count is Binomial(:math:`D`, 1/2); with a change,
    its log odds :math:`\psi = \operatorname{logit}\theta` is Normal(0,
    ``scale``), the paired form of the prior that :func:`log_bayes_factor`
    puts on the log odds ratio. The one-dimensional integral is taken by
    Gauss-Hermite quadrature centered on the mode.

    Parameters
    ----------
    n10 : float
        Cases that were yes on the first measurement and no on the second.
    n01 : float
        Cases that were no on the first and yes on the second.
    scale : float, default 1.0
        Standard deviation of the Normal prior on :math:`\psi` under the
        alternative.

    Returns
    -------
    float
        ``log(BF10)``; zero when no case changed, since the data then say
        nothing about a change.

    Examples
    --------
    >>> round(log_bayes_factor_paired(5, 5), 3) < 0
    True
    >>> log_bayes_factor_paired(0, 0)
    0.0
    """
    n10, n01 = float(n10), float(n01)
    if n10 < 0 or n01 < 0:
        raise ValueError("counts of changed cases cannot be negative.")
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}.")
    d = n10 + n01
    if d == 0:
        return 0.0
    psi = special.logit((n01 + 0.5) / (d + 1.0))
    for _ in range(100):
        p = special.expit(psi)
        grad = n01 - d * p - psi / scale**2
        hess = -d * p * (1.0 - p) - 1.0 / scale**2
        step = grad / hess
        psi -= step
        if abs(step) < 1e-12:
            break
    sd = np.sqrt(-1.0 / hess)
    t, w = special.roots_hermite(NODES)
    nodes = psi + np.sqrt(2.0) * sd * t
    log_f = (
        n01 * _log_sigmoid(nodes)
        + n10 * _log_sigmoid(-nodes)
        + _log_normal(nodes, scale)
    )
    log_alt = special.logsumexp(np.log(w) + t**2 + log_f) + np.log(np.sqrt(2.0) * sd)
    return float(log_alt - d * np.log(0.5))
