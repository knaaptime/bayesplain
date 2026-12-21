"""Layer 0: the mathematics, as pure functions.

Nothing in this sub-package knows it is being used to teach. No printing, no
objects that carry explanations, no opinions about what should be reported
first. Functions in, arrays and floats out, fully unit-testable in isolation.

Modules
-------
beta_binomial
    Exact Beta posteriors and closed-form marginal likelihoods for
    proportions.
gamma_poisson
    Exact Gamma posteriors for rates, the exact posterior of a rate ratio, and
    Bayes factors for one rate and for two.
dirichlet_multinomial
    Closed-form Bayes factors against independence for contingency tables,
    plus Dirichlet posterior draws over cell probabilities.
intervals
    Credible intervals, threshold probabilities, Monte Carlo error.
grid
    Grid approximation and inverse-CDF sampling, the general fallback for
    one-parameter posteriors without a conjugate form.
normal_t
    Student-t posteriors for means, and the JZS Bayes factor for a t statistic.
hierarchical
    Closed-form partial pooling for a set of group means.
regression
    Student-t posteriors for a line with one predictor, and the Zellner-Siow
    Bayes factor for its slope.
correlation
    Exact sampling density of a correlation coefficient, with the posterior and
    Bayes factor that follow from it by one-dimensional integration.
two_rates
    The A/B-test Bayes factor for two rates, with its prior on the log odds
    ratio, by Gauss-Hermite quadrature.
"""

from __future__ import annotations

from . import (
    beta_binomial,
    correlation,
    dirichlet_multinomial,
    gamma_poisson,
    grid,
    hierarchical,
    intervals,
    normal_t,
    regression,
    two_rates,
    weights,
)

__all__ = [
    "beta_binomial",
    "correlation",
    "dirichlet_multinomial",
    "gamma_poisson",
    "grid",
    "hierarchical",
    "intervals",
    "normal_t",
    "regression",
    "two_rates",
    "weights",
]
