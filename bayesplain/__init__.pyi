"""Bayesian answers to the questions frequentist tests are usually asked."""

__version__: str

from . import core as core
from . import datasets as datasets
from . import frequentist as frequentist
from . import priors as priors
from ._categories import estimate_shares as estimate_shares
from ._config import get_draws as get_draws
from ._config import get_seed as get_seed
from ._config import set_draws as set_draws
from ._config import set_seed as set_seed
from ._contingency import compare_shares as compare_shares
from ._correlation import estimate_correlation as estimate_correlation
from ._estimates import compare_estimates as compare_estimates
from ._frequencies import NaturalFrequencies as NaturalFrequencies
from ._frequencies import natural_frequencies as natural_frequencies
from ._grid import binomial_likelihood as binomial_likelihood
from ._grid import estimate_on_grid as estimate_on_grid
from ._means import compare_means as compare_means
from ._means import estimate_mean as estimate_mean
from ._planning import PrecisionPlan as PrecisionPlan
from ._planning import precision_planning_mean as precision_planning_mean
from ._planning import precision_planning_proportion as precision_planning_proportion
from ._proportions import compare_proportions as compare_proportions
from ._proportions import estimate_proportion as estimate_proportion
from ._rates import compare_rates as compare_rates
from ._rates import estimate_rate as estimate_rate
from ._regression import estimate_regression as estimate_regression
from .result import BayesFactor as BayesFactor
from .result import Decision as Decision
from .result import Prediction as Prediction
from .result import Result as Result
from .result import Summary as Summary
