"""Bayesian answers to the questions frequentist tests are usually asked.

``bayesplain`` gives the Bayesian version of the analyses most applied work
runs on -- proportions, rates, averages, contingency tables, goodness of fit,
correlation, a line with one predictor, comparisons of several groups -- and
reports the conventional test on the same data beside every result. Each
analysis is named for the question it answers, not the test it runs.

Three design commitments
------------------------
**Estimation first, Bayes factors second.** The headline output is a posterior,
a credible interval, and the probability of clearing a threshold you name. The
Bayes factor is reported beside them, with the prior it depends on, as a
p-value or R-squared is.

**Every result carries its frequentist twin.** The chi-square statistic, the t,
the p-value, the confidence interval -- computed and printed next to the
posterior, with a plain-English note on what each does and does not claim. You
cannot use this package without seeing both numbers for every analysis you run.

**No sampler in the dependency chain.** numpy, scipy, and pandas, with
matplotlib optional. Everything is a conjugate posterior, a closed-form Bayes
factor, or an integral over a small fixed grid. It installs in a Colab cell in
seconds, with no compiler and no convergence warnings, ever.

Getting started
---------------
>>> import bayesplain as bp
>>> res = bp.compare_proportions(
...     successes=[34, 51],
...     n=[220, 240],
...     labels=["District A", "District B"],
... )
>>> res.summary()                 # doctest: +SKIP
>>> round(res.probability(">", 0), 2)
0.94

See Also
--------
bayesplain.priors : Named priors and what each one assumes.
bayesplain.frequentist : The conventional tests, computed on their own.
bayesplain.core : The mathematics, as pure functions.
"""

from __future__ import annotations

import importlib
import os

#: Where each public name lives. Nothing here is imported until it is first
#: used (SPEC 1, https://scientific-python.org/specs/spec-0001/), so
#: ``import bayesplain`` does not wait for scipy. Written out rather than
#: handed to ``lazy_loader``, to keep it out of the dependencies.
#: ``__init__.pyi`` says the same thing to editors and type checkers, and a
#: test holds the two together.
_SUBMODULES = ("core", "datasets", "frequentist", "priors")
_ATTRIBUTES = {
    "_categories": ("estimate_shares",),
    "_config": (
        "get_draws",
        "get_seed",
        "set_draws",
        "set_seed",
    ),
    "_contingency": ("compare_shares",),
    "_correlation": ("estimate_correlation",),
    "_estimates": ("compare_estimates",),
    "_frequencies": ("NaturalFrequencies", "natural_frequencies"),
    "_grid": ("binomial_likelihood", "estimate_on_grid"),
    "_means": ("compare_means", "estimate_mean"),
    "_planning": (
        "PrecisionPlan",
        "precision_planning_mean",
        "precision_planning_proportion",
    ),
    "_proportions": ("compare_proportions", "estimate_proportion"),
    "_rates": ("compare_rates", "estimate_rate"),
    "_regression": ("estimate_regression",),
    "result": ("BayesFactor", "Decision", "Prediction", "Result", "Summary"),
}
_HOME = {name: module for module, names in _ATTRIBUTES.items() for name in names}

#: Names a user may reach for that the package does not have: tests by their
#: scipy or statsmodels names, and names removed without aliases. Each points
#: at the function that answers the same question.
_RENAMED = {
    "categories": "estimate_shares()",
    "contingency": "compare_shares()",
    "correlation": "estimate_correlation()",
    "regression": "estimate_regression(y, x), with the outcome first",
    "compare_groups": "compare_means()",
    "precision_planning": "precision_planning_proportion()",
    "set_style": "explain(), on every result, with summary() always the table",
    "get_style": "explain(), on every result, with summary() always the table",
    "teach": (
        "dissolved into natural_frequencies(), estimate_on_grid() with "
        "binomial_likelihood(), estimate_proportion(step=), and the result "
        "methods sentence() and translate()"
    ),
}
_TESTS = {
    "ttest": "compare_means()",
    "ttest_ind": "compare_means()",
    "ttest_rel": "compare_means(paired=True)",
    "ttest_1samp": "estimate_mean()",
    "f_oneway": "compare_means() with three or more groups",
    "anova": "compare_means() with three or more groups",
    "binomtest": "estimate_proportion()",
    "proportions_ztest": "compare_proportions()",
    "mcnemar": "compare_proportions(paired=True)",
    "chi2_contingency": "compare_shares()",
    "fisher_exact": "compare_shares()",
    "chisquare": "estimate_shares()",
    "poisson_means_test": "compare_rates()",
    "pearsonr": "estimate_correlation()",
    "linregress": "estimate_regression(y, x)",
}


def _version() -> str:
    """Look up the installed version."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("bayesplain")
    except PackageNotFoundError:  # pragma: no cover - depends on install method
        return "0.1.dev0"  # matches setuptools_scm fallback_version


def __getattr__(name: str):
    """Import a public name the first time it is asked for, and keep it."""
    if name == "__version__":
        value = _version()
    elif name in _SUBMODULES:
        value = importlib.import_module(f"{__name__}.{name}")
    elif name in _HOME:
        value = getattr(importlib.import_module(f"{__name__}.{_HOME[name]}"), name)
    elif name in _RENAMED:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}; since 0.7.0 it is "
            f"{_RENAMED[name]}"
        )
    elif name in _TESTS:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}; {_TESTS[name]} "
            "reports that test beside the posterior"
        )
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List the public names, loaded or not."""
    return sorted(__all__)


__all__ = [
    # analyses
    "estimate_proportion",
    "compare_proportions",
    "estimate_rate",
    "compare_rates",
    "compare_shares",
    "estimate_shares",
    "estimate_mean",
    "compare_means",
    "estimate_correlation",
    "estimate_regression",
    "compare_estimates",
    "estimate_on_grid",
    "binomial_likelihood",
    "natural_frequencies",
    # planning
    "precision_planning_proportion",
    "precision_planning_mean",
    # result types
    "Result",
    "Decision",
    "BayesFactor",
    "Prediction",
    "Summary",
    "PrecisionPlan",
    "NaturalFrequencies",
    # sub-packages
    "priors",
    "frequentist",
    "core",
    "datasets",
    # configuration
    "get_seed",
    "set_seed",
    "get_draws",
    "set_draws",
    "__version__",
]

# Set EAGER_IMPORT to load everything now, so a broken import fails here.
if os.environ.get("EAGER_IMPORT"):
    for _name in __all__:
        __getattr__(_name)
