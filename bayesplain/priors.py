"""Named priors, so nobody has to type a shape parameter to get started.

A student who has never seen a Beta distribution should still be able to state
an assumption and be held to it. So priors are addressed by name -- ``"gentle"``,
``"skeptical"`` -- with the numbers they resolve to printed in every summary
and one keystroke away for anyone who wants them.

The names are chosen to describe *what the assumption says*, not what family it
belongs to. ``"uninformed"`` means every rate between 0 and 1 starts out
equally plausible. ``"skeptical"`` means large effects are assumed unlikely
until the data insist. Both are defensible; neither is neutral, and the summary
output says so.

Examples
--------
>>> import bayesplain as bp
>>> bp.priors.resolve_proportion("gentle")
BetaPrior(a=2.0, b=2.0, name='gentle')
>>> bp.priors.resolve_proportion((0.5, 0.5)).name
'custom'
>>> bp.priors.describe("gentle").startswith("gentle: mild pull toward the middle")
True
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from ._text import Text

__all__ = [
    "BetaPrior",
    "ConcentrationPrior",
    "EffectSizePrior",
    "EFFECT_SIZE_PRIORS",
    "EFFECT_SENSITIVITY_LADDER",
    "resolve_effect_size",
    "OddsRatioPrior",
    "ODDS_RATIO_PRIORS",
    "ODDS_RATIO_SENSITIVITY_LADDER",
    "resolve_odds_ratio",
    "NormalPrior",
    "REFERENCE",
    "resolve_location",
    "location_ladder",
    "CorrelationPrior",
    "CORRELATION_PRIORS",
    "CORRELATION_SENSITIVITY_LADDER",
    "resolve_correlation",
    "RatePrior",
    "RATE_PRIORS",
    "RATE_SENSITIVITY_LADDER",
    "resolve_rate",
    "from_previous_period",
    "PROPORTION_PRIORS",
    "TABLE_PRIORS",
    "SENSITIVITY_LADDER",
    "resolve_proportion",
    "resolve_table",
    "from_previous_study",
    "describe",
    "available",
]


# ---------------------------------------------------------------------------
# Prior objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BetaPrior:
    """A Beta prior over a proportion, carrying its own explanation.

    Attributes
    ----------
    a, b : float
        Shape parameters. Read them as "prior successes" and "prior failures":
        ``Beta(2, 2)`` behaves like having already seen one success and one
        failure before the study began.
    name : str
        Short label used in printed output.
    rationale : str
        Plain-English statement of what assuming this prior commits you to.
    """

    a: float
    b: float
    name: str = "custom"
    rationale: str = ""

    def __post_init__(self) -> None:
        if self.a <= 0 or self.b <= 0:
            raise ValueError(
                f"Beta prior shapes must be positive, got a={self.a}, b={self.b}."
            )

    @property
    def label(self) -> str:
        """Name and parameters together, for printing in a summary table."""
        return f"{self.name} — Beta({self.a:g}, {self.b:g})"

    @property
    def prior_mean(self) -> float:
        """The rate this prior expects before seeing any data."""
        return self.a / (self.a + self.b)

    @property
    def prior_weight(self) -> float:
        """Roughly how many observations of data this prior is worth."""
        return self.a + self.b

    def dist(self):
        """Return the prior as a frozen scipy distribution."""
        return stats.beta(self.a, self.b)

    def __repr__(self) -> str:
        return f"BetaPrior(a={self.a!r}, b={self.b!r}, name={self.name!r})"


# ---------------------------------------------------------------------------
# The named presets
# ---------------------------------------------------------------------------

PROPORTION_PRIORS: dict[str, BetaPrior] = {
    "uninformed": BetaPrior(
        1.0,
        1.0,
        "uninformed",
        "every rate between 0% and 100% starts out equally plausible",
    ),
    "jeffreys": BetaPrior(
        0.5,
        0.5,
        "jeffreys",
        "the conventional reference choice; slightly favors rates near 0 "
        "and 1, and is invariant to how the question is parameterized",
    ),
    "gentle": BetaPrior(
        2.0,
        2.0,
        "gentle",
        "mild pull toward the middle, worth about 2 observations either way; "
        "rules out nothing but keeps tiny samples from implying certainty",
    ),
    "skeptical": BetaPrior(
        10.0,
        10.0,
        "skeptical",
        "assumes the rate is probably near 50% and takes real data to move; "
        "worth about 20 observations",
    ),
}

#: Presets ordered by how much they constrain the answer, used by
#: ``Result.sensitivity()`` to show how a conclusion moves with the assumption.
SENSITIVITY_LADDER: tuple[str, ...] = (
    "uninformed",
    "jeffreys",
    "gentle",
    "skeptical",
)


@dataclass(frozen=True)
class ConcentrationPrior:
    """A symmetric Dirichlet prior over the cells of a contingency table.

    The same preset names as :class:`BetaPrior`, resolving to the concentration
    ``a`` that Gunel and Dickey's Bayes factors take. The correspondence is
    exact rather than analogous: for a 2x2 table built from successes and
    failures, concentration ``a`` on the columns *is* a ``Beta(a, a)`` prior on
    each group's rate.

    Larger values pull the alternative's predictions toward the null. Jamil et
    al. (2017) put it well: ``a = 10`` behaves like a flat ``a = 1`` prior that
    has already been updated with nine hypothetical observations in every cell.

    Attributes
    ----------
    a : float
        The concentration.
    name : str
        Short label used in printed output.
    rationale : str
        Plain-English statement of what this assumption commits you to.
    """

    a: float
    name: str = "custom"
    rationale: str = ""

    def __post_init__(self) -> None:
        if self.a <= 0:
            raise ValueError(f"concentration must be positive, got {self.a}.")

    @property
    def label(self) -> str:
        """Name and parameter together, for printing in a summary table."""
        return f"{self.name} — Dirichlet({self.a:g})"

    def dist(self):
        """Return ``None``: a table prior has no one-dimensional density.

        The prior lives on the simplex of cell probabilities, so there is no
        single curve to overlay on a posterior plot the way there is for a
        rate. Plotting code checks for ``None`` and skips the prior layer.
        """
        return None

    def __repr__(self) -> str:
        return f"ConcentrationPrior(a={self.a!r}, name={self.name!r})"


@dataclass(frozen=True)
class EffectSizePrior:
    """A Cauchy prior on standardized effect size, for a Bayes factor.

    Used by ``bf_prior=`` in :func:`bayesplain.estimate_mean`,
    :func:`bayesplain.compare_means`, and :func:`bayesplain.regression`. It
    **does not touch the estimate**: it enters only the Bayes factor, where it
    says how large an effect you would expect *if* there is one. The prior on
    the estimate itself is ``prior=``, a :class:`NormalPrior`.

    That makes these analyses a clean demonstration of the package's main
    claim. Vary ``bf_prior=`` across its whole range and the credible interval
    does not move by a single digit, while the Bayes factor moves substantially
    -- because one is locating a value and the other is grading the evidence
    for a model.

    Attributes
    ----------
    scale : float
        Width of the Cauchy. Larger values spread prior mass over bigger
        effects, which costs the alternative when the observed effect is
        small.
    name : str
        Short label used in printed output.
    rationale : str
        Plain-English statement of what this assumption commits you to.
    """

    scale: float
    name: str = "custom"
    rationale: str = ""

    def __post_init__(self) -> None:
        if self.scale <= 0:
            raise ValueError(f"Cauchy prior scale must be positive, got {self.scale}.")

    @property
    def label(self) -> str:
        """Name and parameter together, for printing in a summary table."""
        return f"{self.name} — Cauchy({self.scale:g})"

    def dist(self):
        """Return the prior on standardized effect size as a frozen scipy dist.

        Note this lives on the *standardized* scale, not the scale of the data,
        so it cannot be overlaid directly on a posterior for a difference in
        dollars or minutes. Plotting code treats it accordingly.
        """
        return None

    def __repr__(self) -> str:
        return f"EffectSizePrior(scale={self.scale!r}, name={self.name!r})"


#: Effect-size priors, for ``bf_prior=``. These affect the Bayes factor only,
#: never the estimate.
EFFECT_SIZE_PRIORS: dict[str, EffectSizePrior] = {
    "modest": EffectSizePrior(
        0.5,
        "modest",
        "half the effects it expects are smaller than 0.5 standard deviations; "
        "appropriate when big swings would be surprising in this setting",
    ),
    "conventional": EffectSizePrior(
        0.707,
        "conventional",
        "the standard default, matching R's BayesFactor package; half the "
        "effects it expects are smaller than 0.707 standard deviations",
    ),
    "uninformed": EffectSizePrior(
        1.0,
        "uninformed",
        "half the effects it expects are larger than one standard deviation",
    ),
    "generous": EffectSizePrior(
        1.414,
        "generous",
        "half the effects it expects are larger than 1.414 standard deviations; "
        "makes the Bayes factor harder to move for a small observed difference",
    ),
}

#: Effect-size presets ordered by width, for ``Result.sensitivity()``.
EFFECT_SENSITIVITY_LADDER: tuple[str, ...] = (
    "modest",
    "conventional",
    "uninformed",
    "generous",
)


@dataclass(frozen=True)
class OddsRatioPrior:
    """A Normal prior on the log odds ratio between two rates, for ``bf_prior=``.

    Used by the Bayes factor for two rates and by nothing else. Under the
    alternative the log odds ratio is Normal(0, ``scale``); the log odds midway
    between the groups is Normal(0, 1) under both models, as in the A/B test of
    Gronau, Raj, and Wagenmakers (2021). The interval comes from ``prior=``,
    the prior on each rate, so varying this one moves the Bayes factor and
    leaves the interval exactly where it was.

    Attributes
    ----------
    scale : float
        Standard deviation of the log odds ratio under the alternative. About
        95% of the prior odds ratios lie between ``exp(-2 * scale)`` and
        ``exp(2 * scale)``.
    name : str
        Short label used in printed output.
    rationale : str
        Plain-English statement of what this assumption commits you to.
    """

    scale: float
    name: str = "custom"
    rationale: str = ""

    def __post_init__(self) -> None:
        if self.scale <= 0:
            raise ValueError(
                f"log odds ratio prior scale must be positive, got {self.scale}."
            )

    @property
    def label(self) -> str:
        """Name and parameter together, for printing in a summary table."""
        return f"{self.name} — Normal(0, {self.scale:g}) on the log odds ratio"

    def dist(self):
        """No overlay: this prior is on the log odds ratio, not the reported scale."""
        return None

    def __repr__(self) -> str:
        return f"OddsRatioPrior(scale={self.scale!r}, name={self.name!r})"


#: Log odds ratio priors, for ``bf_prior=`` in :func:`compare_proportions`.
#: These affect the Bayes factor only, never the estimate.
ODDS_RATIO_PRIORS: dict[str, OddsRatioPrior] = {
    "modest": OddsRatioPrior(
        0.5,
        "modest",
        "expects odds ratios between about 0.4 and 2.7; appropriate when big "
        "swings would be surprising in this setting",
    ),
    "conventional": OddsRatioPrior(
        1.0,
        "conventional",
        "the default of the abtest package and JASP's A/B test; odds ratios "
        "between about 0.14 and 7",
    ),
    "uninformed": OddsRatioPrior(
        1.5,
        "uninformed",
        "odds ratios between about 0.05 and 19",
    ),
    "generous": OddsRatioPrior(
        2.0,
        "generous",
        "odds ratios between about 0.02 and 50; makes the Bayes factor harder "
        "to move for a small observed difference",
    ),
}

#: Log odds ratio presets ordered by width, for varying ``bf_prior=``.
ODDS_RATIO_SENSITIVITY_LADDER: tuple[str, ...] = (
    "modest",
    "conventional",
    "uninformed",
    "generous",
)


@dataclass(frozen=True)
class NormalPrior:
    """A normal prior on an average, a difference in averages, or a slope.

    Given in the units of the data. ``NormalPrior(0, 5)`` on a difference in
    commute times says that, before the study, a difference of more than about
    ten minutes either way would have been surprising. The default,
    :data:`REFERENCE`, is flat: it lets the data alone set the estimate, and
    makes the credible interval coincide with the textbook confidence interval.

    With ``log=True`` the analysis works on the log scale, and so does the
    prior: ``NormalPrior(0, 0.2)`` on a ratio of typical values says ratios
    beyond about 0.67 or 1.5 were unlikely.

    Attributes
    ----------
    mean : float
        Where the prior is centered.
    sd : float
        Its standard deviation. Infinite for the flat reference prior.
    name : str
        Short label used in printed output.
    rationale : str
        Plain-English statement of what this assumption commits you to.
    """

    mean: float
    sd: float
    name: str = "custom"
    rationale: str = ""

    def __post_init__(self) -> None:
        if not self.sd > 0:
            raise ValueError(f"a normal prior's sd must be positive, got {self.sd}.")
        if not np.isfinite(self.mean):
            raise ValueError(f"a normal prior's mean must be finite, got {self.mean}.")

    @property
    def flat(self) -> bool:
        """Whether this is the flat reference prior."""
        return not np.isfinite(self.sd)

    @property
    def label(self) -> str:
        """Name and parameters together, for printing in a summary table."""
        if self.flat:
            return f"{self.name} — flat"
        return f"{self.name} — Normal({_short(self.mean)}, {_short(self.sd)})"

    def dist(self):
        """Return the prior as a frozen scipy distribution, or ``None`` if flat."""
        return None if self.flat else stats.norm(self.mean, self.sd)

    def __repr__(self) -> str:
        return f"NormalPrior(mean={self.mean!r}, sd={self.sd!r}, name={self.name!r})"


def _short(value: float) -> str:
    """Write a prior's parameter briefly: 24,200 rather than 2.42e+04."""
    if abs(value) >= 1e4:
        return f"{value:,.0f}"
    return f"{value:.3g}"


#: The default prior on an average, a difference, or a slope: flat, so the
#: estimate is set by the data alone.
REFERENCE = NormalPrior(
    0.0,
    float("inf"),
    "reference",
    "flat: every value starts out equally plausible, so the data alone set "
    "the estimate and the interval matches the confidence interval",
)


def resolve_location(prior) -> NormalPrior:
    """Turn whatever the user passed as ``prior=`` into a :class:`NormalPrior`.

    Accepts ``None`` or ``'reference'`` for the flat default, a
    ``(mean, sd)`` pair in the units of the data, or a :class:`NormalPrior`.

    Parameters
    ----------
    prior : str, tuple, NormalPrior, or None
        The prior specification.

    Returns
    -------
    NormalPrior
        The resolved prior.

    Raises
    ------
    ValueError
        For an effect-size preset or a bare number, which before 0.3.0 set the
        Bayes factor's prior and now belong to ``bf_prior=``; and for anything
        else that is not a prior on the estimate.

    Examples
    --------
    >>> import bayesplain as bp
    >>> bp.priors.resolve_location((0, 5)).label
    'custom — Normal(0, 5)'
    >>> bp.priors.resolve_location(None).flat
    True
    """
    if prior is None:
        return REFERENCE
    if isinstance(prior, NormalPrior):
        return prior
    moved = (
        "Since bayesplain 0.3.0, prior= is the prior on the estimate itself, "
        "given as (mean, sd) in the units of the data, and the Bayes factor's "
        "Cauchy prior is bf_prior=."
    )
    if isinstance(prior, EffectSizePrior):
        raise ValueError(f"{moved} Pass this prior as bf_prior= instead.")
    if isinstance(prior, str):
        key = prior.strip().lower()
        if key in {"reference", "flat"}:
            return REFERENCE
        if key in EFFECT_SIZE_PRIORS:
            raise ValueError(f"{moved} Pass bf_prior={prior!r} instead.")
        raise ValueError(
            f"unknown prior {prior!r}. Pass 'reference' for the flat default, "
            "or a (mean, sd) pair in the units of the data."
        )
    if isinstance(prior, (int, float)):
        raise ValueError(
            f"{moved} A single number reads as a Cauchy scale, so pass "
            f"bf_prior={prior!r} instead."
        )
    try:
        centre, sd = prior
    except (TypeError, ValueError) as err:
        raise ValueError(
            f"could not read {prior!r} as a prior on the estimate. Pass "
            "'reference', a (mean, sd) pair, or a NormalPrior."
        ) from err
    return NormalPrior(
        float(centre), float(sd), "custom", f"custom Normal({centre:g}, {sd:g}) prior"
    )


def location_ladder(centre: float, scale: float, unit: str = "") -> tuple:
    """Priors of increasing firmness around ``centre``, for ``.sensitivity()``.

    ``scale`` is what one standard deviation of effect means in the data's
    units: the spread of the observations for an average, their pooled spread
    for a difference, ``sd(y) / sd(x)`` for a slope. The ladder is the flat
    reference prior, then normal priors that treat effects beyond one, a half,
    and a fifth of that as surprising.

    Parameters
    ----------
    centre : float
        Where the informative priors are centered, usually "no difference".
    scale : float
        One standardized unit, in the data's units.
    unit : str, optional
        Display unit, for the rationale.

    Returns
    -------
    tuple of NormalPrior
        From least to most constraining.
    """
    if not (np.isfinite(scale) and scale > 0):
        return (REFERENCE,)
    unit = f" {unit}" if unit else ""
    ladder = [REFERENCE]
    for name, share in (("wide", 1.0), ("modest", 0.5), ("skeptical", 0.2)):
        sd = share * scale
        ladder.append(
            NormalPrior(
                float(centre),
                float(sd),
                name,
                f"values more than about {2 * sd:.3g}{unit} from {centre:g} "
                "were unlikely before the data",
            )
        )
    return tuple(ladder)


#: Table priors, matched one-for-one with the proportion presets above.
TABLE_PRIORS: dict[str, ConcentrationPrior] = {
    "uninformed": ConcentrationPrior(
        1.0,
        "uninformed",
        "every combination of cell probabilities starts out equally plausible",
    ),
    "jeffreys": ConcentrationPrior(
        0.5,
        "jeffreys",
        "the conventional reference choice; puts slightly more weight on "
        "tables concentrated in a few cells",
    ),
    "gentle": ConcentrationPrior(
        2.0,
        "gentle",
        "worth about one extra observation per cell; keeps sparse tables from "
        "implying certainty",
    ),
    "skeptical": ConcentrationPrior(
        10.0,
        "skeptical",
        "worth about nine extra observations per cell, which pulls the "
        "association toward zero unless the data insist otherwise",
    ),
}


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------


def resolve_proportion(prior) -> BetaPrior:
    """Turn whatever the user passed as ``prior=`` into a ``BetaPrior``.

    Accepts a preset name, an ``(a, b)`` pair, an existing ``BetaPrior``, or
    ``None`` for the default.

    Parameters
    ----------
    prior : str, tuple, BetaPrior, or None
        The prior specification. ``None`` resolves to ``"uninformed"``.

    Returns
    -------
    BetaPrior
        The resolved prior.

    Raises
    ------
    ValueError
        If a name is given that is not a known preset, or a tuple of the wrong
        length.
    """
    if prior is None:
        return PROPORTION_PRIORS["uninformed"]
    if isinstance(prior, BetaPrior):
        return prior
    if isinstance(prior, str):
        key = prior.strip().lower()
        if key not in PROPORTION_PRIORS:
            options = ", ".join(repr(k) for k in PROPORTION_PRIORS)
            raise ValueError(
                f"unknown prior {prior!r}. Available presets: {options}. You "
                "can also pass an (a, b) pair, or "
                "bayesplain.priors.from_previous_study(...)."
            )
        return PROPORTION_PRIORS[key]
    try:
        a, b = prior
    except (TypeError, ValueError) as err:
        raise ValueError(
            f"could not read {prior!r} as a prior. Pass a preset name, an "
            "(a, b) pair, or a BetaPrior."
        ) from err
    return BetaPrior(float(a), float(b), "custom", f"custom Beta({a:g}, {b:g}) prior")


def resolve_table(prior) -> ConcentrationPrior:
    """Turn whatever the user passed as ``prior=`` into a ``ConcentrationPrior``.

    Accepts a preset name, a positive number, an existing
    :class:`ConcentrationPrior`, or ``None`` for the default. A
    :class:`BetaPrior` is also accepted when its two shapes are equal, so that
    the same ``prior=`` argument can be handed to a proportion analysis and a
    table analysis and mean the same thing.

    Parameters
    ----------
    prior : str, float, ConcentrationPrior, BetaPrior, or None
        The prior specification. ``None`` resolves to ``"uninformed"``.

    Returns
    -------
    ConcentrationPrior
        The resolved prior.

    Raises
    ------
    ValueError
        If a name is not a known preset, or a ``BetaPrior`` with unequal shapes
        is given, since that has no symmetric table equivalent.
    """
    if prior is None:
        return TABLE_PRIORS["uninformed"]
    if isinstance(prior, ConcentrationPrior):
        return prior
    if isinstance(prior, BetaPrior):
        if prior.a != prior.b:
            raise ValueError(
                f"a table prior must be symmetric across cells, but "
                f"Beta({prior.a:g}, {prior.b:g}) is not. Pass a single "
                "concentration, or one of: "
                f"{', '.join(repr(k) for k in TABLE_PRIORS)}."
            )
        return ConcentrationPrior(prior.a, prior.name, prior.rationale)
    if isinstance(prior, str):
        key = prior.strip().lower()
        if key not in TABLE_PRIORS:
            options = ", ".join(repr(k) for k in TABLE_PRIORS)
            raise ValueError(
                f"unknown prior {prior!r}. Available presets: {options}. You "
                "can also pass a single positive number."
            )
        return TABLE_PRIORS[key]
    try:
        a = float(prior)
    except (TypeError, ValueError) as err:
        raise ValueError(
            f"could not read {prior!r} as a table prior. Pass a preset name or "
            "a single positive number."
        ) from err
    return ConcentrationPrior(a, "custom", f"custom Dirichlet({a:g}) prior")


def from_previous_study(successes: float, n: float) -> BetaPrior:
    """Build a prior from an earlier study's counts.

    Treats the earlier study as data observed under a flat prior, giving
    ``Beta(1 + successes, 1 + failures)``. This is the honest way to say "we
    already know something about this rate", and it makes the strength of the
    assumption legible: a prior study of 80 cases is worth 80 cases, no more.

    Parameters
    ----------
    successes : int
        Successes in the earlier study.
    n : int
        Trials in the earlier study.

    Returns
    -------
    BetaPrior
        The resulting prior.

    Examples
    --------
    >>> from_previous_study(successes=12, n=80).prior_mean
    0.15853658536585366
    """
    from .core.beta_binomial import validate_counts

    successes, n = validate_counts(successes, n)
    return BetaPrior(
        1.0 + successes,
        1.0 + (n - successes),
        "prior study",
        f"an earlier study that saw {successes} of {n} "
        f"({successes / n:.1%}), treated as evidence in hand",
    )


# ---------------------------------------------------------------------------
# Introspection
# ---------------------------------------------------------------------------


def available() -> list[str]:
    """List the preset prior names.

    Returns
    -------
    list of str
        Names accepted by ``prior=``.
    """
    return list(PROPORTION_PRIORS)


def describe(prior=None):
    """Explain what a prior assumes, or list every preset.

    Parameters
    ----------
    prior : str, tuple, BetaPrior, or None, optional
        Prior specification. ``None`` lists every preset.

    Returns
    -------
    Text or pandas.DataFrame
        One line for a specific prior; for ``None``, one row per preset,
        indexed by name, with its Beta parameters and what it assumes.
    """
    if prior is None:
        from .result import _table

        return _table(
            [
                {"preset": p.name, "a": p.a, "b": p.b, "assumes": p.rationale}
                for p in PROPORTION_PRIORS.values()
            ],
            index="preset",
        )
    resolved = resolve_proportion(prior)
    rationale = resolved.rationale or f"Beta({resolved.a:g}, {resolved.b:g})"
    return Text(f"{resolved.name}: {rationale}")


def resolve_effect_size(prior) -> EffectSizePrior:
    """Turn whatever the user passed as ``prior=`` into an ``EffectSizePrior``.

    Accepts a preset name, a positive number read as the Cauchy scale, an
    existing :class:`EffectSizePrior`, or ``None`` for the conventional
    default.

    Parameters
    ----------
    prior : str, float, EffectSizePrior, or None
        The prior specification. ``None`` resolves to ``"conventional"``.

    Returns
    -------
    EffectSizePrior
        The resolved prior.

    Raises
    ------
    ValueError
        If a name is not a known preset, or the value is not a positive
        number.
    """
    if prior is None:
        return EFFECT_SIZE_PRIORS["conventional"]
    if isinstance(prior, EffectSizePrior):
        return prior
    if isinstance(prior, str):
        key = prior.strip().lower()
        if key not in EFFECT_SIZE_PRIORS:
            options = ", ".join(repr(k) for k in EFFECT_SIZE_PRIORS)
            raise ValueError(
                f"unknown prior {prior!r}. Available presets: {options}. You "
                "can also pass a positive number, read as the Cauchy scale on "
                "standardized effect size."
            )
        return EFFECT_SIZE_PRIORS[key]
    try:
        scale = float(prior)
    except (TypeError, ValueError) as err:
        raise ValueError(
            f"could not read {prior!r} as an effect-size prior. Pass a preset "
            "name or a positive number."
        ) from err
    return EffectSizePrior(scale, "custom", f"custom Cauchy({scale:g}) prior")


@dataclass(frozen=True)
class CorrelationPrior:
    """A stretched-beta prior on a correlation coefficient.

    Parameterized by a width ``kappa``: the prior density is proportional to
    ``(1 - rho**2) ** (1/kappa - 1)`` on (-1, 1). At ``kappa = 1`` it is flat,
    meaning every correlation from -1 to 1 is equally plausible before seeing
    data. Below 1 it concentrates near zero; above 1 it pushes mass toward the
    extremes.

    Attributes
    ----------
    kappa : float
        Prior width.
    name : str
        Short label used in printed output.
    rationale : str
        Plain-English statement of what this assumption commits you to.
    """

    kappa: float
    name: str = "custom"
    rationale: str = ""

    def __post_init__(self) -> None:
        if self.kappa <= 0:
            raise ValueError(f"kappa must be positive, got {self.kappa}.")

    @property
    def label(self) -> str:
        """Name and parameter together, for printing in a summary table."""
        return f"{self.name} — width {self.kappa:g}"

    def dist(self):
        """Return the prior as a frozen scipy distribution on (-1, 1)."""
        shape = 1.0 / self.kappa
        return stats.beta(shape, shape, loc=-1.0, scale=2.0)

    def __repr__(self) -> str:
        return f"CorrelationPrior(kappa={self.kappa!r}, name={self.name!r})"


#: Correlation priors, ordered from most to least concentrated near zero.
CORRELATION_PRIORS: dict[str, CorrelationPrior] = {
    "concentrated": CorrelationPrior(
        0.3,
        "concentrated",
        "assumes any real relationship is weak; takes strong data to move",
    ),
    "modest": CorrelationPrior(
        0.5,
        "modest",
        "expects a weak to moderate relationship if there is one at all",
    ),
    "uninformed": CorrelationPrior(
        1.0,
        "uninformed",
        "every correlation between -1 and 1 starts out equally plausible",
    ),
    "generous": CorrelationPrior(
        1.5,
        "generous",
        "expects a strong relationship if any, which makes the Bayes factor "
        "harder to move for a weak observed correlation",
    ),
}

#: Correlation presets ordered by width, for ``Result.sensitivity()``.
CORRELATION_SENSITIVITY_LADDER: tuple[str, ...] = (
    "concentrated",
    "modest",
    "uninformed",
    "generous",
)


def resolve_odds_ratio(prior) -> OddsRatioPrior:
    """Turn whatever the user passed as ``bf_prior=`` into an ``OddsRatioPrior``.

    Accepts a preset name, a positive number read as the standard deviation of
    the log odds ratio, an existing :class:`OddsRatioPrior`, or ``None`` for
    the conventional default.

    Parameters
    ----------
    prior : str, float, OddsRatioPrior, or None
        The prior specification. ``None`` resolves to ``"conventional"``.

    Returns
    -------
    OddsRatioPrior
        The resolved prior.

    Raises
    ------
    ValueError
        If a name is not a known preset, or the value is not a positive
        number.

    Examples
    --------
    >>> import bayesplain as bp
    >>> bp.priors.resolve_odds_ratio("modest").scale
    0.5
    >>> bp.priors.resolve_odds_ratio(0.8).label
    'custom — Normal(0, 0.8) on the log odds ratio'
    """
    if prior is None:
        return ODDS_RATIO_PRIORS["conventional"]
    if isinstance(prior, OddsRatioPrior):
        return prior
    if isinstance(prior, str):
        key = prior.strip().lower()
        if key not in ODDS_RATIO_PRIORS:
            options = ", ".join(repr(k) for k in ODDS_RATIO_PRIORS)
            raise ValueError(
                f"unknown bf_prior {prior!r}. Available presets: {options}. "
                "You can also pass a positive number, read as the standard "
                "deviation of the log odds ratio."
            )
        return ODDS_RATIO_PRIORS[key]
    try:
        scale = float(prior)
    except (TypeError, ValueError) as err:
        raise ValueError(
            f"could not read {prior!r} as a log odds ratio prior. Pass a "
            "preset name or a positive number."
        ) from err
    return OddsRatioPrior(scale, "custom", f"custom Normal(0, {scale:g}) prior")


def resolve_correlation(prior) -> CorrelationPrior:
    """Turn whatever the user passed as ``prior=`` into a ``CorrelationPrior``.

    Accepts a preset name, a positive number read as ``kappa``, an existing
    :class:`CorrelationPrior`, or ``None`` for the flat default.

    Parameters
    ----------
    prior : str, float, CorrelationPrior, or None
        The prior specification. ``None`` resolves to ``"uninformed"``.

    Returns
    -------
    CorrelationPrior
        The resolved prior.

    Raises
    ------
    ValueError
        If a name is not a known preset, or the value is not a positive
        number.
    """
    if prior is None:
        return CORRELATION_PRIORS["uninformed"]
    if isinstance(prior, CorrelationPrior):
        return prior
    if isinstance(prior, str):
        key = prior.strip().lower()
        if key not in CORRELATION_PRIORS:
            options = ", ".join(repr(k) for k in CORRELATION_PRIORS)
            raise ValueError(
                f"unknown prior {prior!r}. Available presets: {options}. You "
                "can also pass a positive number, read as the prior width."
            )
        return CORRELATION_PRIORS[key]
    try:
        kappa = float(prior)
    except (TypeError, ValueError) as err:
        raise ValueError(
            f"could not read {prior!r} as a correlation prior. Pass a preset "
            "name or a positive number."
        ) from err
    return CorrelationPrior(kappa, "custom", f"custom width {kappa:g} prior")


# ---------------------------------------------------------------------------
# Rates
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RatePrior:
    """A Gamma prior on a rate of events per unit of exposure.

    Read the two numbers as data you pretend to have seen already: ``shape``
    events over ``exposure`` units of watching. The presets set ``exposure``
    to zero, which carries no information about how large the rate is -- no
    units, so nothing to get wrong -- and leaves only the small ``shape``
    term, which matters when events are rare.

    Attributes
    ----------
    shape : float
        Worth this many events.
    exposure : float
        Worth this much exposure, in the same units as the data. Zero gives an
        improper prior, which is fine for estimation but cannot be drawn.
    name : str
        Short label used in printed output.
    rationale : str
        Plain-English statement of what this assumption commits you to.
    """

    shape: float
    exposure: float = 0.0
    name: str = "custom"
    rationale: str = ""

    def __post_init__(self) -> None:
        if self.shape <= 0:
            raise ValueError(f"the prior shape must be positive, got {self.shape}.")
        if self.exposure < 0:
            raise ValueError(
                f"the prior exposure must be zero or positive, got {self.exposure}."
            )

    @property
    def label(self) -> str:
        """Name and parameters together, for printing in a summary table."""
        return f"{self.name} — Gamma({self.shape:g}, {self.exposure:g})"

    @property
    def prior_mean(self) -> float:
        """Mean rate under the prior; infinite when the prior is improper."""
        return self.shape / self.exposure if self.exposure > 0 else float("inf")

    def dist(self):
        """Return the prior as a frozen scipy distribution, or ``None``.

        An improper prior (``exposure == 0``) has no density to draw, so
        plotting code skips the prior layer for the presets.
        """
        if self.exposure <= 0:
            return None
        return stats.gamma(self.shape, scale=1.0 / self.exposure)

    def __repr__(self) -> str:
        return (
            f"RatePrior(shape={self.shape!r}, exposure={self.exposure!r}, "
            f"name={self.name!r})"
        )


#: Rate priors. Both carry zero exposure, so neither says anything about the
#: size of the rate; they differ only in how much they lean when events are
#: rare.
RATE_PRIORS: dict[str, RatePrior] = {
    "jeffreys": RatePrior(
        0.5,
        0.0,
        "jeffreys",
        "the conventional reference choice for a count; says nothing about "
        "how large the rate is, and its interval sits inside the exact "
        "confidence interval",
    ),
    "uninformed": RatePrior(
        1.0,
        0.0,
        "uninformed",
        "every rate from zero upward starts out equally plausible; leans "
        "slightly higher than jeffreys when events are rare",
    ),
}

#: Rate presets, for ``Result.sensitivity()``.
RATE_SENSITIVITY_LADDER: tuple[str, ...] = ("jeffreys", "uninformed")


def resolve_rate(prior) -> RatePrior:
    """Turn whatever the user passed as ``prior=`` into a ``RatePrior``.

    Accepts a preset name, a ``(shape, exposure)`` pair, an existing
    :class:`RatePrior`, or ``None`` for the Jeffreys default.

    Parameters
    ----------
    prior : str, tuple, RatePrior, or None
        The prior specification. ``None`` resolves to ``"jeffreys"``.

    Returns
    -------
    RatePrior
        The resolved prior.

    Raises
    ------
    ValueError
        If a name is not a known preset, or a tuple of the wrong length.
    """
    if prior is None:
        return RATE_PRIORS["jeffreys"]
    if isinstance(prior, RatePrior):
        return prior
    if isinstance(prior, str):
        key = prior.strip().lower()
        if key not in RATE_PRIORS:
            options = ", ".join(repr(k) for k in RATE_PRIORS)
            raise ValueError(
                f"unknown prior {prior!r}. Available presets: {options}. You "
                "can also pass a (shape, exposure) pair, or "
                "bayesplain.priors.from_previous_period(...)."
            )
        return RATE_PRIORS[key]
    try:
        shape, exposure = prior
    except (TypeError, ValueError) as err:
        raise ValueError(
            f"could not read {prior!r} as a rate prior. Pass a preset name, a "
            "(shape, exposure) pair, or a RatePrior."
        ) from err
    return RatePrior(
        float(shape),
        float(exposure),
        "custom",
        f"custom Gamma({shape:g}, {exposure:g}) prior",
    )


def from_previous_period(events: float, exposure: float) -> RatePrior:
    """Build a rate prior from an earlier period's count.

    Treats the earlier period as data observed under the Jeffreys prior,
    giving ``Gamma(0.5 + events, exposure)``. As with
    :func:`from_previous_study`, the strength of the assumption is legible: a
    prior period of three years is worth three years, no more. Discount it
    yourself -- by passing a fraction of the exposure and events -- if you
    think the rate has drifted since.

    Parameters
    ----------
    events : int
        Events in the earlier period.
    exposure : float
        Exposure in the earlier period, in the same units you will use for the
        new data.

    Returns
    -------
    RatePrior
        The resulting prior.

    Examples
    --------
    >>> from_previous_period(events=30, exposure=5.0).prior_mean
    6.1
    """
    from .core.gamma_poisson import validate_events

    events, exposure = validate_events(events, exposure)
    return RatePrior(
        0.5 + events,
        exposure,
        "prior period",
        f"an earlier period that saw {events} events over {exposure:g} units "
        f"of exposure ({events / exposure:.3g} per unit), treated as evidence "
        "in hand",
    )
