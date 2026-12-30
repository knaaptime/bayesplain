r"""Partial pooling for a set of group means or rates, without a sampler.

When several groups are compared at once, the smallest one usually looks the
most extreme -- not because it is, but because a small sample has room to
wander. Partial pooling corrects for that by pulling each group's estimate
toward the overall average, and pulling harder when the group's own estimate is
noisier.

The pull is not a fudge. It is what follows from taking seriously the idea that
the groups are all drawn from some common population: a district's observed
average is evidence both about that district and about what districts in
general look like, and the second piece of evidence should inform the first.

Means
-----
Group averages :math:`\bar{x}_i` with standard errors :math:`\mathrm{se}_i` are
treated as draws around true averages that themselves vary with standard
deviation :math:`\tau`. Given :math:`\tau`, everything is closed form:

.. math::

    w_i = \frac{\tau^2}{\tau^2 + \mathrm{se}_i^2}, \qquad
    \tilde{\mu}_i = w_i \bar{x}_i + (1 - w_i)\hat{\mu}

But :math:`\tau` is not given, and a handful of groups says little about it.
Plugging in a single estimate pretends otherwise, and the pretence is costly:
the estimate is often exactly zero, which collapses every group onto one value
with no uncertainty at all. So :math:`\tau` is integrated over instead, on a
one-dimensional grid, under a flat prior (Gelman et al., 2013, section 5.4).

Each standard error is itself an estimate. Given ``df``, it is widened so that
a group left alone by the pooling keeps the width of its 95% t interval, which
matters for groups of fewer than about ten.

Rates
-----
For rates the population distribution is a Beta with mean :math:`\mu` and
concentration :math:`\kappa`, and each group's posterior given both is the
exact conjugate update, with :math:`w_i = n_i/(n_i + \kappa)`. Both are
integrated over on a small two-dimensional grid. The prior is flat on
:math:`\mu`, and half-Cauchy with scale 1 on the spread between groups in log
odds, approximately :math:`1/\sqrt{\mu(1-\mu)(\kappa + 1)}`. Working in log
odds is what lets rare events pool: rates of 1 and 2 in a million differ by
very little in points and by a factor of two in odds.

References
----------
Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., and
Rubin, D. B. (2013). *Bayesian Data Analysis* (3rd ed.). CRC Press.
"""

from __future__ import annotations

import numpy as np
from scipy import special, stats

__all__ = [
    "between_group_variance",
    "shrink",
    "shrink_draws",
    "shrink_proportions",
    "shrink_proportions_draws",
]

#: Grid points further than this many nats below the peak hold no visible mass.
_NEGLIGIBLE = 25.0


def _normalize(log_weights) -> np.ndarray:
    """Exponentiate log weights and scale them to sum to one."""
    weights = np.exp(log_weights - log_weights.max())
    return weights / weights.sum()


def _zoom(points, log_weights, size: int) -> np.ndarray:
    """Return a finer even grid over the part of ``points`` that holds mass."""
    kept = np.flatnonzero(log_weights > log_weights.max() - _NEGLIGIBLE)
    low = points[max(kept[0] - 1, 0)]
    high = points[min(kept[-1] + 1, points.size - 1)]
    return np.linspace(low, high, size)


# ---------------------------------------------------------------------------
# Means
# ---------------------------------------------------------------------------


def between_group_variance(means, standard_errors) -> float:
    r"""Estimate the spread between true group means, by DerSimonian-Laird.

    A single point estimate of :math:`\tau^2`, floored at zero. :func:`shrink`
    no longer plugs this in, because it is often exactly zero for a handful of
    groups and treating it as known understates every interval; it remains
    useful as a quick description.

    Parameters
    ----------
    means : array_like
        Observed group means.
    standard_errors : array_like
        Standard error of each group mean.

    Returns
    -------
    float
        The estimate of :math:`\tau^2`.
    """
    means = np.asarray(means, dtype=float)
    se = np.asarray(standard_errors, dtype=float)
    if means.shape != se.shape:
        raise ValueError("means and standard_errors must have the same shape.")
    k = means.size
    if k < 2:
        raise ValueError(f"need at least 2 groups, got {k}.")
    if np.any(se <= 0):
        raise ValueError("every standard error must be positive.")
    weights = 1.0 / se**2
    pooled_mean = float((weights * means).sum() / weights.sum())
    q = float((weights * (means - pooled_mean) ** 2).sum())
    denominator = weights.sum() - (weights**2).sum() / weights.sum()
    if denominator <= 0:
        return 0.0
    return float(max(0.0, (q - (k - 1)) / denominator))


def _spread_posterior(u, scale, means, se):
    """Log posterior of the between-group spread, and the mean given it.

    The grid runs over ``u`` in (0, 1) with ``tau = scale * u / (1 - u)``, so
    it reaches every spread from zero to infinity.
    """
    tau = scale * u / (1.0 - u)
    variance = se**2 + tau[:, None] ** 2
    precision = 1.0 / variance
    centre_var = 1.0 / precision.sum(axis=1)
    centre = centre_var * (precision * means).sum(axis=1)
    log_post = (
        -2.0 * np.log1p(-u)  # flat in tau, expressed in u
        + 0.5 * np.log(centre_var)
        - 0.5 * np.log(variance).sum(axis=1)
        - 0.5 * ((means - centre[:, None]) ** 2 * precision).sum(axis=1)
    )
    return tau, centre, centre_var, log_post


def shrink(means, standard_errors, df=None) -> dict:
    r"""Pull group means toward the overall average, in proportion to noise.

    Parameters
    ----------
    means : array_like
        Observed group means, for three or more groups.
    standard_errors : array_like
        Standard error of each group mean.
    df : array_like, optional
        Degrees of freedom behind each standard error, usually ``n - 1``. When
        given, each standard error is widened to match its t interval.

    Returns
    -------
    dict
        With keys ``'means'`` and ``'standard_errors'`` for each group's
        posterior mean and standard deviation, ``'weights'`` for the average
        share of its own estimate each group keeps (1 means no shrinkage, 0
        means full pooling), ``'tau'`` and ``'tau2'`` for the posterior median
        of the between-group spread and its square, and ``'grand_mean'``. Pass
        the whole dict to :func:`shrink_draws` for draws.

    Examples
    --------
    A tiny district with an extreme average gets pulled the furthest:

    >>> out = shrink([10.0, 12.0, 25.0], [1.0, 1.0, 8.0])
    >>> bool(out["weights"][2] < out["weights"][0])
    True
    >>> bool(out["means"][2] < 25.0)
    True
    """
    means = np.asarray(means, dtype=float)
    se = np.asarray(standard_errors, dtype=float)
    if means.shape != se.shape or means.ndim != 1:
        raise ValueError("means and standard_errors must have the same shape.")
    if means.size < 3:
        raise ValueError(
            f"need at least 3 groups to learn how much groups differ, got {means.size}."
        )
    if np.any(se <= 0):
        raise ValueError("every standard error must be positive.")
    if df is not None:
        se = se * stats.t.ppf(0.975, np.asarray(df, dtype=float)) / special.ndtri(0.975)

    # Centring keeps the arithmetic accurate when the averages are large
    # numbers that differ by little.
    origin = float(means.mean())
    centered = means - origin
    scale = max(float(np.median(se)), float(centered.std(ddof=1)))
    coarse = (np.arange(400) + 0.5) / 400
    u = _zoom(coarse, _spread_posterior(coarse, scale, centered, se)[-1], 400)
    tau, centre, centre_var, log_post = _spread_posterior(u, scale, centered, se)
    prob = _normalize(log_post)

    weights = tau[:, None] ** 2 / (tau[:, None] ** 2 + se**2)
    conditional_mean = weights * centered + (1.0 - weights) * centre[:, None]
    conditional_var = weights * se**2 + (1.0 - weights) ** 2 * centre_var[:, None]
    post_mean = prob @ conditional_mean
    post_var = prob @ (conditional_var + (conditional_mean - post_mean) ** 2)
    tau_median = float(np.interp(0.5, np.cumsum(prob), tau))

    return {
        "means": post_mean + origin,
        "standard_errors": np.sqrt(post_var),
        "weights": prob @ weights,
        "tau": tau_median,
        "tau2": tau_median**2,
        "grand_mean": float(prob @ centre) + origin,
        "grid": {
            "probability": prob,
            "tau": tau,
            "centre": centre + origin,
            "centre_sd": np.sqrt(centre_var),
            "observed": means,
            "standard_errors": se,
        },
    }


def shrink_draws(
    pooling: dict, size: int = 100_000, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Draw the partially pooled group means jointly.

    Independent draws: a spread from its grid, then the overall average given
    the spread, then each group given both.

    Parameters
    ----------
    pooling : dict
        From :func:`shrink`.
    size : int, default 100_000
        Number of draws.
    rng : numpy.random.Generator, optional
        Random generator.

    Returns
    -------
    ndarray
        Shape ``(size, groups)``.
    """
    rng = np.random.default_rng() if rng is None else rng
    grid = pooling["grid"]
    pick = rng.choice(grid["probability"].size, size=size, p=grid["probability"])
    centre = rng.normal(grid["centre"][pick], grid["centre_sd"][pick])[:, None]
    tau2 = grid["tau"][pick][:, None] ** 2
    weights = tau2 / (tau2 + grid["standard_errors"] ** 2)
    return rng.normal(
        weights * grid["observed"] + (1.0 - weights) * centre,
        np.sqrt(weights) * grid["standard_errors"],
    )


# ---------------------------------------------------------------------------
# Rates
# ---------------------------------------------------------------------------


def _rate_posterior(logit_mu, log_kappa, x, n) -> np.ndarray:
    """Log posterior of the typical rate and the concentration, on a grid."""
    mu = special.expit(logit_mu)[:, None]
    other = special.expit(-logit_mu)[:, None]
    kappa = np.exp(log_kappa)[None, :]
    a, b = mu * kappa, other * kappa
    log_post = -x.size * special.betaln(a, b)
    for successes, trials in zip(x, n, strict=True):
        log_post = log_post + special.betaln(a + successes, b + trials - successes)
    # Flat on mu and half-Cauchy(1) on the log-odds spread, expressed on the
    # grid's own scales.
    spread2 = 1.0 / (mu * other * (kappa + 1.0))
    log_prior = 0.5 * np.log(spread2) - np.log1p(spread2) - np.log1p(1.0 / kappa)
    return log_post + np.log(mu * other) + log_prior


def shrink_proportions(successes, n) -> dict:
    r"""Pull group rates toward the typical rate, with a beta-binomial model.

    Parameters
    ----------
    successes : array_like
        Success count in each group, for three or more groups.
    n : array_like
        Trial count in each group.

    Returns
    -------
    dict
        With keys ``'means'`` and ``'standard_errors'`` for each group's
        posterior mean and standard deviation, ``'weights'`` for the average
        share of its own rate each group keeps (1 means no shrinkage, 0 means
        full pooling), ``'kappa'`` for the posterior median of the
        concentration, and ``'grand_mean'`` for the typical rate :math:`\mu`.
        Pass the whole dict to :func:`shrink_proportions_draws` for draws.

    Examples
    --------
    A small group with an extreme rate is pulled the furthest:

    >>> out = shrink_proportions([10, 45, 80, 9], [100, 100, 100, 12])
    >>> bool(out["weights"][3] < out["weights"][0])
    True
    >>> bool(out["means"][3] < 9 / 12)
    True
    """
    x = np.asarray(successes, dtype=float)
    t = np.asarray(n, dtype=float)
    if x.shape != t.shape or x.ndim != 1 or x.size < 3:
        raise ValueError("need matching success and trial counts for 3+ groups.")

    # The concentration has to reach well past the largest group, where the
    # groups are indistinguishable from one shared rate.
    top = np.log(np.clip(1e4 * t.max(), 1e8, 1e11))
    logit_mu, log_kappa = np.linspace(-25.0, 25.0, 401), np.linspace(-6.0, top, 120)
    coarse = _rate_posterior(logit_mu, log_kappa, x, t)
    logit_mu = _zoom(logit_mu, coarse.max(axis=1), 400)
    log_kappa = _zoom(log_kappa, coarse.max(axis=0), 120)
    # A second pass over the rate, whose first grid is coarse for large groups.
    coarse = _rate_posterior(logit_mu, log_kappa, x, t)
    logit_mu = _zoom(logit_mu, coarse.max(axis=1), 160)
    prob = _normalize(_rate_posterior(logit_mu, log_kappa, x, t))

    mu, kappa = special.expit(logit_mu), np.exp(log_kappa)
    weights, means, sds = [], [], []
    for successes_i, trials in zip(x, t, strict=True):
        a = mu[:, None] * kappa + successes_i
        total = kappa + trials
        centre = a / total
        mean = float((prob * centre).sum())
        variance = centre * (1.0 - centre) / (total + 1.0) + (centre - mean) ** 2
        means.append(mean)
        sds.append(float(np.sqrt((prob * variance).sum())))
        weights.append(float((prob.sum(axis=0) * trials / total).sum()))
    return {
        "means": np.array(means),
        "standard_errors": np.array(sds),
        "weights": np.array(weights),
        "kappa": float(np.exp(np.interp(0.5, np.cumsum(prob.sum(axis=0)), log_kappa))),
        "grand_mean": float(prob.sum(axis=1) @ mu),
        "grid": {
            "probability": prob,
            "mu": mu,
            "kappa": kappa,
            "successes": x,
            "trials": t,
        },
    }


def shrink_proportions_draws(
    pooling: dict, size: int = 100_000, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Draw the partially pooled group rates jointly.

    Parameters
    ----------
    pooling : dict
        From :func:`shrink_proportions`.
    size : int, default 100_000
        Number of draws.
    rng : numpy.random.Generator, optional
        Random generator.

    Returns
    -------
    ndarray
        Shape ``(size, groups)``.
    """
    rng = np.random.default_rng() if rng is None else rng
    grid = pooling["grid"]
    prob = grid["probability"]
    row, col = np.unravel_index(
        rng.choice(prob.size, size=size, p=prob.ravel()), prob.shape
    )
    mu, kappa = grid["mu"][row][:, None], grid["kappa"][col][:, None]
    x, t = grid["successes"], grid["trials"]
    return rng.beta(mu * kappa + x, (1.0 - mu) * kappa + t - x)
