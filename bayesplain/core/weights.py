r"""Survey weights, through Kish's effective sample size.

A weighted sample of :math:`n` cases with weights :math:`w_i` estimates a
share or an average with the weighted mean, and is as precise as an unweighted
sample of

.. math::

    n_{\text{eff}} = \frac{\left(\sum_i w_i\right)^2}{\sum_i w_i^2}

cases (Kish, 1965). Every analysis that takes ``weights=`` feeds the weighted
estimate into its usual conjugate posterior with :math:`n_{\text{eff}}` in
place of :math:`n`: a sampling-weighted pseudo-posterior (Savitsky and Toth,
2016) with the weights scaled to sum to the effective sample size, so that its
intervals carry the precision lost to unequal weights.

That is all a vector of weights can carry. Clustering and stratification
change the variance as well, and a design with clusters gives intervals too
narrow here; replicate weights are not used.

References
----------
Kish, L. (1965). *Survey Sampling*. New York: Wiley.

Savitsky, T. D., and Toth, D. (2016). Bayesian estimation under informative
sampling. *Electronic Journal of Statistics*, 10(1), 1677-1708.
https://doi.org/10.1214/16-EJS1153
"""

from __future__ import annotations

import numpy as np

__all__ = ["effective_n", "validate_weights", "weighted_mean_sd", "weighted_share"]


def validate_weights(weights) -> np.ndarray:
    """Check that weights are finite, non-negative, and not all zero.

    Parameters
    ----------
    weights : array_like
        One weight per case.

    Returns
    -------
    ndarray
        The weights as floats.
    """
    w = np.asarray(weights, dtype=float).ravel()
    if w.size == 0:
        raise ValueError("there are no weights.")
    if not np.isfinite(w).all():
        raise ValueError("weights must be finite numbers.")
    if (w < 0).any():
        raise ValueError("weights cannot be negative.")
    if w.sum() <= 0:
        raise ValueError("the weights sum to zero, so nothing is left to estimate.")
    return w


def effective_n(weights) -> float:
    r"""Kish's effective sample size of a set of weights.

    Parameters
    ----------
    weights : array_like
        One weight per case.

    Returns
    -------
    float
        :math:`(\sum w)^2 / \sum w^2`, equal to the number of cases when the
        weights are equal and smaller the more they vary.

    Examples
    --------
    >>> effective_n([1, 1, 1, 1])
    4.0
    >>> round(effective_n([1, 1, 1, 3]), 3)
    3.0
    """
    w = validate_weights(weights)
    return float(w.sum() ** 2 / (w**2).sum())


def weighted_share(outcomes, weights) -> tuple[float, float]:
    """Weighted share of yes outcomes, and its effective sample size.

    Parameters
    ----------
    outcomes : array_like of bool
        One yes/no outcome per case.
    weights : array_like
        One weight per case.

    Returns
    -------
    tuple of float
        ``(share, n_effective)``.
    """
    y = np.asarray(outcomes, dtype=float).ravel()
    w = validate_weights(weights)
    if y.size != w.size:
        raise ValueError(f"there are {y.size} outcomes but {w.size} weights.")
    return float((w * y).sum() / w.sum()), effective_n(w)


def weighted_mean_sd(values, weights) -> tuple[float, float, float]:
    """Weighted mean and standard deviation, with the effective sample size.

    The variance treats the weights as reliability weights, dividing the
    weighted sum of squares by :math:`V_1 - V_2 / V_1`, with :math:`V_1` and
    :math:`V_2` the sums of the weights and of their squares, so that equal
    weights give the usual sample variance.

    Parameters
    ----------
    values : array_like
        One observation per case.
    weights : array_like
        One weight per case.

    Returns
    -------
    tuple of float
        ``(n_effective, mean, sd)``.

    Examples
    --------
    >>> n, mean, sd = weighted_mean_sd([1.0, 2, 3, 4], [1, 1, 1, 1])
    >>> n, mean, round(sd, 4)
    (4.0, 2.5, 1.291)
    """
    x = np.asarray(values, dtype=float).ravel()
    w = validate_weights(weights)
    if x.size != w.size:
        raise ValueError(f"there are {x.size} values but {w.size} weights.")
    v1, v2 = w.sum(), (w**2).sum()
    mean = float((w * x).sum() / v1)
    denominator = v1 - v2 / v1
    if denominator <= 0:
        raise ValueError(
            "the weights leave less than two effective observations, so no "
            "spread can be estimated."
        )
    sd = float(np.sqrt((w * (x - mean) ** 2).sum() / denominator))
    return effective_n(w), mean, sd
