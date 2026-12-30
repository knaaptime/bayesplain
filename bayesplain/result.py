"""The object every analysis returns.

One class for every analysis, so that the methods learned on one analysis work
on every other; only the question changes.

The ordering of the printed output encodes the package's main opinion. A
posterior, a credible interval, and a probability of clearing a threshold come
first, because those are the things a memo can be written from. The Bayes
factor is a method call rather than a printed default, because "BF = 4.2" is
not a sentence anyone puts in a memo, and because it is prior-sensitive in a
way that is genuinely hard to explain honestly to a non-technical audience.

Nothing here is specific to proportions -- every analysis function assembles
one of these.
"""

from __future__ import annotations

import textwrap
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._config import get_style, make_rng
from ._style import _color
from ._summary import Summary, _format_bf
from .core import intervals
from .frequentist import FrequentistTwin

__all__ = ["Result", "Decision", "BayesFactor", "Prediction", "Summary"]

_RULE = "=" * 74
_THIN = "-" * 74

#: Units that attach directly to the number rather than after a space.
_TIGHT_UNITS = frozenset({"%", "×", "°"})

#: How the research summary's header names each kind of interval. The default,
#: highest-density, is the plain credible interval; the other is named.
_INTERVAL_NAMES = {"hdi": "highest-density", "eti": "equal-tailed"}

#: How the teaching report names the kind after the interval it prints.
_INTERVAL_KINDS = {"hdi": "highest density", "eti": "equal-tailed"}


def _join_unit(text: str, unit: str) -> str:
    """Attach a unit to a formatted number with the right spacing."""
    if not unit:
        return text
    return f"{text}{unit}" if unit in _TIGHT_UNITS else f"{text} {unit}"


def _new_axes(ax=None):
    """Return the axes to draw on, creating a figure when none is given."""
    if ax is not None:
        return ax
    try:
        import matplotlib.pyplot as plt
    except ImportError as err:  # pragma: no cover - environment dependent
        raise ImportError(
            "plotting needs matplotlib. Install it with `pip install bayesplain[plot]`."
        ) from err
    _, ax = plt.subplots(figsize=(7.5, 4.0))
    return ax


def _missing_note(dropped: int, kept: int, unit: str = "missing values") -> str | None:
    """Say how many missing values were dropped, when any were.

    Dropping them is the only thing a closed-form analysis can do, but doing it
    silently hides an assumption: that the missing cases look like the rest.

    Parameters
    ----------
    dropped : int
        How many were removed.
    kept : int
        How many remain.
    unit : str, default 'missing values'
        What was dropped, plural, e.g. ``'incomplete pairs'``.

    Returns
    -------
    str or None
        The note, or ``None`` when nothing was dropped.
    """
    if dropped <= 0:
        return None
    noun = unit[:-1] if dropped == 1 and unit.endswith("s") else unit
    return (
        f"{dropped:,} {noun} {'was' if dropped == 1 else 'were'} dropped, "
        f"leaving {kept:,}. That assumes the missing cases look like the rest; "
        "if they differ systematically, so will the answer"
    )


def _weighting_note(cases: int, n_effective: float) -> str:
    """Say what the weights did to the sample size, and what they leave out."""
    return (
        f"weighted: the {cases:,} cases count as {n_effective:,.1f}, Kish's "
        "effective sample size, which carries the precision lost to unequal "
        "weights. Clustering and stratification are not represented, so for a "
        "clustered design the interval is too narrow"
    )


def _pct_prob(p: float) -> str:
    """Format a probability as a percent without rounding it into certainty.

    A posterior probability of 0.998 is not 100%, and printing it so turns a
    strong conclusion into an impossible one.

    >>> _pct_prob(0.94), _pct_prob(0.998), _pct_prob(0.99996), _pct_prob(1.0)
    ('94%', '99.8%', 'over 99.99%', '100%')
    """
    p = float(p)
    if p in (0.0, 1.0):
        return f"{p:.0%}"
    for decimals in (0, 1, 2):
        text = f"{p:.{decimals}%}"
        if text not in (f"{100:.{decimals}f}%", f"{0:.{decimals}f}%"):
            return text
    return "over 99.99%" if p > 0.5 else "under 0.01%"


def _fmt_p(pvalue: float) -> str:
    """Format a p-value after its sign, saying so when it underflowed to zero."""
    return "< 1e-300" if pvalue == 0 else f"= {pvalue:.4g}"


def _pad_label(label: str, width: int) -> str:
    """Left-justify a label, keeping a gap even when it overruns the column."""
    return label.ljust(width) if len(label) < width else label + "  "


def _fmt_dof(dof: float) -> str:
    """Format degrees of freedom, which Welch's correction makes fractional."""
    return f"{dof:g}" if float(dof).is_integer() else f"{dof:.1f}"


# ---------------------------------------------------------------------------
# Small printable helpers
# ---------------------------------------------------------------------------


class _Report:
    """Multi-line text that prints as itself in a terminal and in Jupyter."""

    def __init__(self, text: str) -> None:
        self.text = text

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return self.text


def _prior_phrase(prior) -> str:
    """Name a prior inside a sentence: 'a Beta(1, 1) prior', 'a flat prior'."""
    if prior is None:
        return "no prior"
    if getattr(prior, "flat", False):
        return "a flat prior"
    label = getattr(prior, "label", str(prior))
    form = label.split(", ", 1)[-1]
    if form.startswith("width "):
        return f"a stretched-beta prior of {form}"
    # "Normal(0, 1) on the log odds ratio" reads as "a Normal(0, 1) prior on
    # the log odds ratio"; the same for anything else placed "on the" a scale.
    head, sep, tail = form.partition(" on the ")
    if sep:
        return f"a {head} prior on the {tail}"
    return f"a {form} prior"


#: Why an analysis has no posterior predictive check.
_SATURATED = " by construction, so a predictive check has nothing to test."
_NO_CHECK = {
    "estimate_proportion": "A binomial model reproduces any count" + _SATURATED,
    "compare_proportions": "Binomial models reproduce any counts" + _SATURATED,
    "compare_shares": "A multinomial model reproduces any table" + _SATURATED,
    "estimate_shares": "A multinomial model reproduces any counts" + _SATURATED,
    "estimate_correlation": (
        "estimate_correlation() models Pearson's r, not the observations, so it has no "
        "predictive check."
    ),
    "compare_means": (
        "compare_means() has no predictive check for three or more groups; it "
        "checks two groups at a time."
    ),
    "compare_estimates": (
        "compare_estimates() sees published estimates, not observations, so it "
        "has no predictive check."
    ),
}

#: Passed as a refit's prior, keeps the prior the analysis was given.
OWN_PRIOR = object()


def _least_priors(log_bf10: float, criterion: float) -> tuple[float, float]:
    """Least prior probabilities of H1 and of H0 that reach ``criterion``.

    The posterior probability of H1 is B p / (B p + 1 - p) for a Bayes factor
    B and prior probability p, so it reaches c only if
    p >= c / (B (1 - c) + c); for H0 the factor is 1 / B. Computed on the log
    scale, so a factor past the range of a float still gives a probability.
    """
    log_c, log_rest = np.log(criterion), np.log1p(-criterion)
    h1 = float(np.exp(log_c - np.logaddexp(log_bf10 + log_rest, log_c)))
    h0 = float(np.exp(log_c - np.logaddexp(-log_bf10 + log_rest, log_c)))
    return h1, h0


def _fmt_probability(value: float) -> str:
    """Three significant figures, never rounding a probability up to 1."""
    if value > 0.999:
        gap = 1.0 - value
        if gap < 1e-12:
            return "1"
        # Enough decimals to show the first digit that is not a nine.
        return f"{value:.{int(np.ceil(-np.log10(gap)))}f}"
    return f"{value:.3g}"


def _table(rows, index: str | None = None, notes=()):
    """Build the data frame a table method returns.

    Parameters
    ----------
    rows : sequence of dict
        One mapping per row.
    index : str, optional
        The column to index the rows by.
    notes : sequence of str
        What a reader needs to read the table right, kept in
        ``attrs["notes"]``.

    Returns
    -------
    pandas.DataFrame
        The rows, unrounded.
    """
    import pandas as pd

    frame = pd.DataFrame([dict(row) for row in rows])
    if index is not None and index in frame:
        frame = frame.set_index(index)
    frame.attrs["notes"] = [note for note in notes if note]
    return frame


def _wrap(text: str, prefix: str = "", width: int = 74) -> list[str]:
    """Wrap prose to a fixed width, indenting continuations under ``prefix``.

    Parameters
    ----------
    text : str
        Prose to wrap.
    prefix : str
        Prepended to the first line; continuations are indented to match its
        length.
    width : int, default 74
        Total line width including the prefix.

    Returns
    -------
    list of str
        The wrapped lines.
    """
    body = textwrap.wrap(
        text, width=max(20, width - len(prefix)), break_on_hyphens=False
    )
    if not body:
        return [prefix.rstrip()]
    pad = " " * len(prefix)
    return [prefix + body[0]] + [pad + line for line in body[1:]]


@dataclass(frozen=True)
class Decision:
    """The outcome of comparing a credible interval with a ROPE.

    A ROPE, a region of practical equivalence, is a range of values too small
    to act on, fixed before the data are seen.

    Attributes
    ----------
    verdict : str
        ``'practically different'``, ``'practically equivalent'``, or
        ``'undecided'``.
    rope : tuple of float
        The region of practical equivalence supplied.
    interval : tuple of float
        The credible interval compared with it.
    probability_inside : float
        Posterior probability that the quantity lies inside the ROPE.
    level : float
        Credible level of the interval.
    method : str
        ``'hdi'`` or ``'eti'``.
    label : str
        The interval and ROPE as printed, in display units.
    """

    verdict: str
    rope: tuple[float, float]
    interval: tuple[float, float]
    probability_inside: float
    level: float = 0.95
    method: str = "hdi"
    label: str = ""

    def __repr__(self) -> str:
        return f"{self.verdict[0].upper()}{self.verdict[1:]}: {self.label}."


@dataclass(frozen=True)
class BayesFactor:
    """A Bayes factor, with the caveat it should never be quoted without.

    :meth:`Result.bayes_factor` returns this object under the ``'teaching'``
    style, where it prints as text with its caveat, and the pandas Series of
    :meth:`to_series` under the default ``'research'`` style.

    Attributes
    ----------
    bf10 : float
        Evidence for the alternative relative to the null.
    bf01 : float
        Its reciprocal.
    log_bf10 : float
        Log of ``bf10``, which is what is actually computed.
    interpretation : str
        Conventional verbal grade for the magnitude.
    caveat : str
        What the number depends on besides the data.
    """

    bf10: float
    bf01: float
    log_bf10: float
    interpretation: str
    caveat: str

    def __repr__(self) -> str:
        return (
            f"BF10 = {_format_bf(self.log_bf10)}  ({self.interpretation})\n"
            f"BF01 = {_format_bf(-self.log_bf10)}\n{self.caveat} The number "
            "moves with that prior; check it with .sensitivity()."
        )

    def to_series(self):
        """Return the Bayes factor as a pandas Series, with its reading in ``attrs``.

        Returns
        -------
        pandas.Series
            ``bf10``, ``bf01``, and ``log_bf10`` as floats, named
            ``'Bayes factor'``, so ``.bf10`` reads as it does on this object.
            ``attrs["notes"]`` states the hypotheses and the prior compared.
            Past about 1e308 ``bf10`` overflows to infinity, and ``log_bf10``
            carries the value.
        """
        import pandas as pd

        series = pd.Series(
            {"bf10": self.bf10, "bf01": self.bf01, "log_bf10": self.log_bf10},
            name="Bayes factor",
            dtype=float,
        )
        series.attrs["notes"] = [self.caveat]
        return series


def _grade_bayes_factor(bf10: float, alternative: str = "a difference") -> str:
    """Label a Bayes factor's magnitude on Jeffreys' conventional scale.

    The scale is a descriptive simplification of a continuous quantity, and
    the boundaries are conventions rather than results. Its main use is to
    stop anyone getting excited about a Bayes factor between 1/3 and 3.

    Parameters
    ----------
    bf10 : float
        Evidence for the alternative relative to the null.
    alternative : str, default 'a difference'
        What the alternative hypothesis asserts, so the label reads correctly
        for the analysis at hand -- 'an association' for a table, 'a
        relationship' for a correlation.

    Returns
    -------
    str
        A phrase such as ``'moderate evidence against a difference'``.
    """
    # A Bayes factor below about e^-745 underflows to zero; it is extreme
    # evidence against, not a division error.
    if bf10 >= 1.0:
        bf, direction = bf10, "for"
    else:
        bf, direction = (np.inf if bf10 <= 0.0 else 1.0 / bf10), "against"
    if bf < 3:
        return f"evidence {direction} {alternative} not worth more than a bare mention"
    if bf < 10:
        strength = "moderate"
    elif bf < 30:
        strength = "strong"
    elif bf < 100:
        strength = "very strong"
    else:
        strength = "extreme"
    return f"{strength} evidence {direction} {alternative}"


# ---------------------------------------------------------------------------
# Forecasts
# ---------------------------------------------------------------------------


class Prediction:
    """A forecast of the next observation, with the parameter uncertainty in it.

    What :meth:`Result.predict` returns. The posterior answers "what is the
    rate?"; this answers "what will next year's count be?", which is the
    question a budget or a staffing plan actually turns on. It averages the
    ordinary sampling variation over every value of the parameter the
    posterior still allows, so it is always wider than the interval you would
    get by plugging in a single best estimate -- and the gap between the two
    is exactly the uncertainty the plug-in pretends away.

    Parameters
    ----------
    what : str
        What is being forecast, e.g. ``"successes in the next 100 cases"``.
    dist : scipy frozen distribution
        The posterior predictive distribution, discrete or continuous.
    plug_in : scipy frozen distribution, optional
        The same forecast with the parameter fixed at its best estimate.
    frequentist_interval : tuple of float, optional
        The textbook frequentist prediction interval, where one exists.
    frequentist_method : str
        What that interval is called.
    unit : str
        Display unit.
    decimals : int, default 0
        Decimal places for display. Counts use 0.
    discrete : bool, default False
        Whether the forecast is a count.
    transform, inverse : callable, optional
        A monotone increasing map applied to the draws of ``dist`` and its
        inverse, for forecasts computed on a log scale and reported on the
        original one. Quantiles and tail probabilities survive a monotone map
        exactly, so nothing is approximated.
    """

    def __init__(
        self,
        *,
        what: str,
        dist: Any,
        plug_in: Any = None,
        frequentist_interval: tuple[float, float] | None = None,
        frequentist_method: str = "",
        unit: str = "",
        decimals: int = 0,
        discrete: bool = False,
        transform: Callable[[Any], Any] | None = None,
        inverse: Callable[[Any], Any] | None = None,
    ) -> None:
        self.what = what
        self.dist = dist
        self.plug_in = plug_in
        self.frequentist_interval = frequentist_interval
        self.frequentist_method = frequentist_method
        self.unit = unit
        self.decimals = int(decimals)
        self.discrete = bool(discrete)
        self._transform = transform or (lambda v: v)
        self._inverse = inverse or (lambda v: v)

    def point(self) -> float:
        """Median of the forecast."""
        return float(self._transform(self.dist.median()))

    def interval(self, level: float = 0.95) -> tuple[float, float]:
        """Equal-tailed forecast interval.

        Parameters
        ----------
        level : float, default 0.95
            Probability the next observation lands inside. For a count the
            coverage is at least ``level``, since a count cannot be split.

        Returns
        -------
        tuple of float
            Lower and upper bounds.
        """
        return self._interval_of(self.dist, level)

    def _interval_of(self, dist, level: float) -> tuple[float, float]:
        intervals._validate_level(level)
        tail = (1.0 - level) / 2.0
        lo, hi = dist.ppf(tail), dist.ppf(1.0 - tail)
        return float(self._transform(lo)), float(self._transform(hi))

    def probability(self, op: str = ">", value: float = 0.0) -> float:
        """Probability the next observation satisfies a comparison.

        Parameters
        ----------
        op : {'>', '>=', '<', '<='}, default '>'
            Comparison to evaluate.
        value : float
            Threshold, on the reported scale.

        Returns
        -------
        float
            Exact predictive probability.

        Examples
        --------
        >>> import bayesplain as bp
        >>> fc = bp.estimate_proportion(34, 220).predict(n=100)
        >>> round(fc.probability(">=", 20), 3)
        0.193
        """
        if op not in {">", ">=", "<", "<="}:
            raise ValueError(f"op must be one of '>', '>=', '<', '<=', got {op!r}.")
        cut = float(self._inverse(value))
        dist = self.dist
        if self.discrete:
            if op == ">":
                return float(dist.sf(np.floor(cut)))
            if op == ">=":
                return float(dist.sf(np.ceil(cut) - 1))
            if op == "<":
                return float(dist.cdf(np.ceil(cut) - 1))
            return float(dist.cdf(np.floor(cut)))
        if op in {">", ">="}:
            return float(dist.sf(cut))
        return float(dist.cdf(cut))

    def _fmt(self, value: float) -> str:
        if np.isinf(value):
            return "∞"
        text = f"{value:,.{self.decimals}f}".replace("-", "−")
        return text

    def _fmt_range(self, low: float, high: float) -> str:
        return _join_unit(f"{self._fmt(low)} to {self._fmt(high)}", self.unit)

    def summary(self, level: float = 0.95) -> Summary | _Report:
        """Report the forecast next to the plug-in forecast it improves on.

        Under the default ``'research'`` style this is a :class:`Summary`
        laid out as statsmodels lays one out: the median forecast and its
        interval, the plug-in interval that treats the estimate as exact, and
        the textbook prediction interval where one exists. It displays as
        tables in a notebook, and ``.to_frame()`` gives the numbers as a data
        frame. Under the ``'teaching'`` style it is what :meth:`explain`
        prints.

        Parameters
        ----------
        level : float, default 0.95
            Forecast level.

        Returns
        -------
        Summary or _Report
            A :class:`Summary` under the research style; the text of
            :meth:`explain` under the teaching style.
        """
        if get_style() == "teaching":
            return self.explain(level=level)
        return self._summary_table(level)

    def _summary_table(self, level: float) -> Summary:
        """Build the research summary of the forecast."""
        lo, hi = self.interval(level)
        rows = [("forecast", {"estimate": self.point(), "lower": lo, "upper": hi})]
        if self.plug_in is not None:
            plo, phi = self._interval_of(self.plug_in, level)
            rows.append(("plug-in", {"lower": plo, "upper": phi}))
        if self.frequentist_interval is not None:
            flo, fhi = self.frequentist_interval
            rows.append(("textbook", {"lower": flo, "upper": fhi}))
        info = [("Forecast", self.what), ("Interval", f"{level:.0%}")]
        if self.unit:
            info.append(("Units", self.unit))
        notes = []
        if self.plug_in is not None:
            notes.append("plug-in treats the estimate as known exactly.")
        if self.frequentist_interval is not None:
            notes.append(f"textbook is the {self.frequentist_method}.")
        return Summary(
            "forecast",
            info,
            rows,
            level=level,
            decimals=0 if self.discrete else None,
            notes=notes,
            unit=self.unit,
        )

    def _repr_html_(self) -> str | None:
        """Show the research summary as tables in a notebook."""
        if get_style() == "teaching":
            return None
        return self._summary_table(0.95).as_html()

    def explain(self, level: float = 0.95) -> _Report:
        """Report the forecast with a reading of each interval.

        The same numbers as :meth:`summary`, with the forecast read in a plain
        sentence and why the plug-in interval is narrower. This is what
        :meth:`summary` prints under the ``'teaching'`` style.

        Parameters
        ----------
        level : float, default 0.95
            Forecast level.

        Returns
        -------
        _Report
            Printable text.
        """
        pct = f"{level:.0%}"
        lo, hi = self.interval(level)
        pad = 26
        lines = [_RULE, *_wrap(f"forecast: {self.what}", prefix=" "), _RULE, ""]
        lines += [
            f"   {'median':<{pad}}{_join_unit(self._fmt(self.point()), self.unit)}",
            f"   {pct + ' forecast interval':<{pad}}{self._fmt_range(lo, hi)}",
        ]
        if self.plug_in is not None:
            plo, phi = self._interval_of(self.plug_in, level)
            lines += [
                f"   {'plug-in interval':<{pad}}{self._fmt_range(plo, phi)}"
                "  (estimate treated as exact)"
            ]
        if self.frequentist_interval is not None:
            flo, fhi = self.frequentist_interval
            lines += [
                f"   {'frequentist interval':<{pad}}{self._fmt_range(flo, fhi)}"
                f"  ({self.frequentist_method})"
            ]
        lines += [""]
        lines += _wrap(
            f"The {self.what} is forecast at about "
            f"{_join_unit(self._fmt(self.point()), self.unit)} (the median), and "
            "there is a "
            f"{pct} probability it lands in the range {self._fmt_range(lo, hi)}.",
            prefix="   Read: ",
        )
        if self.plug_in is not None:
            plo, phi = self._interval_of(self.plug_in, level)
            if (phi - plo) < (hi - lo):
                why = (
                    "The plug-in interval is narrower because it treats the "
                    "estimate as if it were known exactly, so it carries only "
                    "the ordinary variation in the outcome. The "
                    "forecast above also carries the uncertainty in the "
                    "estimate itself. The gap between them shrinks as the data "
                    "grow; with little data it is the larger part of the story."
                )
            else:
                why = (
                    "Here the plug-in interval is no narrower, because the "
                    "estimate is already pinned down well enough that its "
                    "uncertainty adds almost nothing to ordinary variation."
                )
            lines += [""] + _wrap(why, prefix="   Why: ")
        if self.frequentist_interval is not None:
            lines += [""] + _wrap(
                "The textbook prediction interval gives the same numbers here: "
                "under the reference prior the arithmetic is identical. What "
                "differs is the sentence. Only the Bayesian version licenses a "
                f"{pct} probability statement about this next observation.",
                prefix="   Note: ",
            )
        lines += [_RULE]
        return _Report("\n".join(lines))

    def __repr__(self) -> str:
        return self.summary().text


# ---------------------------------------------------------------------------
# The Result
# ---------------------------------------------------------------------------


class Result:
    """What every ``bayesplain`` analysis hands back.

    Parameters
    ----------
    quantity : str
        Name of the estimated quantity, as it should appear in output, e.g.
        ``"difference in filing rate (District B - District A)"``.
    draws : ndarray
        Posterior draws of ``quantity``. Always present, so that a single
        plotting routine and a single set of summary methods work for every
        analysis in the package.
    posterior : scipy.stats.rv_continuous_frozen, optional
        The analytic posterior, when one exists in closed form. When present,
        intervals and probabilities are read from it rather than estimated,
        and carry no Monte Carlo error.
    prior : object, optional
        The resolved prior, expected to expose ``.label`` and ``.dist()``.
    prior_draws : callable, optional
        ``prior_draws(size, rng) -> ndarray``, draws from the prior of the
        quantity itself, for an analysis whose ``prior`` is set on something
        else, such as each group's rate when the quantity is their
        difference. ``plot_prior()`` draws their density in place
        of ``prior.dist()``.
    subject : str, optional
        How to refer to the quantity inside a running sentence, when the
        header form does not read well there. ``quantity`` might be
        ``"rate (34 of 220)"`` while ``subject`` is ``"filing rate"``.
        Defaults to ``quantity``.
    analysis : str
        Name of the analysis that produced this, for the summary header.
    frequentist : FrequentistTwin, optional
        The conventional test on the same data.
    log_bf10 : float, optional
        Log Bayes factor, if the analysis defines one.
    bf_caveat : str
        What the Bayes factor depends on besides the data.
    bf_alternative : str, default 'a difference'
        What the alternative hypothesis asserts, so the Bayes factor's verbal
        grade reads correctly -- 'an association' for a table, 'a
        relationship' for a correlation.
    unit : str
        Display unit, e.g. ``"percentage points"``.
    display_scale : float, default 1.0
        Multiplier applied for display only. Use 100 to show a difference in
        proportions as percentage points. Thresholds passed to
        :meth:`probability` and :meth:`decide` are always in the *unscaled*
        units of the quantity itself.
    decimals : int, optional
        Decimal places for display. Defaults to 1 when ``display_scale`` is
        100, otherwise 3.
    direction_reference : float, default 0.0
        The value that :meth:`probability` compares against by default, and
        the one the "probability of direction" line in the summary reports.
    threshold : float, optional
        The threshold the analysis was given, which :meth:`plot` marks by
        default; ``None`` when none was given.
    reference_is_null : bool, default True
        Whether ``direction_reference`` is the same hypothesis the paired
        frequentist test is built against. It is not for a quantity that
        cannot be negative -- Cramér's V is compared against a conventional
        "small association" bar, while the chi-square null is exact
        independence. When the two targets differ, the summary reconciles the
        frameworks on the size of the effect rather than on its sign, because
        a probability of direction says nothing about a quantity that has only
        one direction available to it.
    higher_label, lower_label : str, optional
        Group names used to build a plain-English sentence for comparisons.
    components : mapping, optional
        Per-group posteriors or draws, for plotting and for the pairwise
        views used by ``compare_means``.
    component_axis : str, optional
        Axis label for the components plot. Components live on a different
        scale from the headline quantity -- each group's own rate rather than
        the difference between them -- so they need their own label.
    component_scale : float, optional
        Display multiplier for the components plot. Defaults to
        ``display_scale``, which is wrong whenever the estimand is a ratio of
        quantities rather than the quantities themselves.
    custom_plots : mapping, optional
        Extra plot kinds this analysis offers, as ``{name: draw(ax)}``. Lets a
        correlation expose a scatter plot without every other analysis
        carrying the concept.
    no_sensitivity_reason : str, optional
        Why :meth:`sensitivity` is unavailable, when it is. Saying why is more
        useful than a bare "not implemented", because usually the reason is
        that there is no prior to vary rather than that nobody wrote the code.
    no_bayes_factor_reason : str, optional
        Why :meth:`bayes_factor` is unavailable, when it is.
    predictor : callable, optional
        Builds the :class:`Prediction` returned by :meth:`predict`. Its
        arguments are whatever that analysis's forecast needs: a number of
        future trials, a future exposure, a value of the predictor.
    no_predict_reason : str, optional
        Why :meth:`predict` is unavailable, when it is.
    next_steps : str, optional
        The suggestions printed at the foot of a summary. Defaults to the
        methods every result supports.
    refit : callable, optional
        ``refit(prior) -> Result``, used by :meth:`sensitivity` to recompute
        the same analysis under a different assumption.
    prior_ladder : sequence, optional
        Prior specifications to walk through in :meth:`sensitivity`.
    bf_prior : object, optional
        The Bayes factor's own prior, when it is separate from ``prior`` --
        the Cauchy on standardized effect size used by the means analyses and
        regression. :meth:`sensitivity` then says that the Bayes factor is not
        what the ladder varies.
    interval_prior_note : str, optional
        Set when ``prior`` does not enter the interval at all, saying what the
        interval's prior is instead. :meth:`sensitivity` then reports that
        rather than calling an unmoved interval robust.
    interval_prior_label : str, optional
        A short name for that prior, for the summary and :meth:`to_dict`,
        which then report ``prior`` as the Bayes factor's.
    model : str, optional
        The model in words, for :meth:`report`: what the likelihood is and
        what the priors are.
    effects : callable, optional
        ``effects() -> list of (name, draws)``, the effect sizes
        :meth:`effect_size` reports. Called only when asked, with its own
        random generator, so it never changes the draws above.
    no_effect_reason : str, optional
        Why :meth:`effect_size` is unavailable, when it is.
    n_draws : int, optional
        Number of draws taken; inferred from ``draws`` when omitted.
    n : int, optional
        Number of observations the analysis used, after any were dropped.
        ``None`` when the input is a summary with no count of cases, such as
        a total of events over an exposure.
    n_dropped : int, default 0
        Number of cases dropped because a value was missing.
    n_effective : float, optional
        Kish's effective sample size, when the analysis was weighted.
    notes : sequence of str, optional
        Warnings or caveats specific to this data, e.g. small cell counts.
    """

    def __init__(
        self,
        *,
        quantity: str,
        draws: np.ndarray,
        posterior: Any = None,
        prior: Any = None,
        prior_draws: Callable[[int, np.random.Generator], np.ndarray] | None = None,
        subject: str = "",
        analysis: str = "",
        frequentist: FrequentistTwin | None = None,
        log_bf10: float | None = None,
        bf_caveat: str = "",
        bf_alternative: str = "a difference",
        unit: str = "",
        display_scale: float = 1.0,
        decimals: int | None = None,
        direction_reference: float = 0.0,
        threshold: float | None = None,
        reference_is_null: bool = True,
        higher_label: str = "",
        lower_label: str = "",
        components: Mapping[str, Any] | None = None,
        component_axis: str = "",
        component_scale: float | None = None,
        custom_plots: Mapping[str, Callable[[Any], Any]] | None = None,
        no_sensitivity_reason: str = "",
        no_bayes_factor_reason: str = "",
        predictor: Callable[..., Prediction] | None = None,
        no_predict_reason: str = "",
        next_steps: str = "",
        refit: Callable[..., Result] | None = None,
        prior_ladder: Sequence[Any] | None = None,
        bf_prior: Any = None,
        bf_prior_ladder: Sequence[Any] | None = None,
        predictive: Any = None,
        no_check_reason: str = "",
        seed: int | None = None,
        interval_prior_note: str = "",
        interval_prior_label: str = "",
        model: str = "",
        effects: Callable[[], list] | None = None,
        no_effect_reason: str = "",
        n_draws: int | None = None,
        n: int | None = None,
        n_dropped: int = 0,
        n_effective: float | None = None,
        notes: Sequence[str] | None = None,
    ) -> None:
        self.quantity = quantity
        self.draws = np.asarray(draws, dtype=float).ravel()
        self.posterior = posterior
        self.prior = prior
        self._prior_draws = prior_draws
        self.subject = subject or quantity
        self.analysis = analysis
        self.frequentist = frequentist
        self.log_bf10 = log_bf10
        self.bf_caveat = bf_caveat
        self.bf_alternative = bf_alternative
        self.unit = unit
        self.display_scale = float(display_scale)
        self.decimals = (
            decimals if decimals is not None else (1 if display_scale == 100 else 3)
        )
        self.direction_reference = float(direction_reference)
        self.threshold = None if threshold is None else float(threshold)
        self.reference_is_null = bool(reference_is_null)
        self.higher_label = higher_label
        self.lower_label = lower_label
        self.components = dict(components) if components else {}
        self.component_axis = component_axis
        self.component_scale = component_scale
        self.custom_plots = dict(custom_plots) if custom_plots else {}
        self.no_sensitivity_reason = no_sensitivity_reason
        self.no_bayes_factor_reason = no_bayes_factor_reason
        self._predictor = predictor
        self.no_predict_reason = no_predict_reason
        self.next_steps = next_steps
        self._refit = refit
        self.prior_ladder = tuple(prior_ladder) if prior_ladder else ()
        self.bf_prior = bf_prior
        self.bf_prior_ladder = tuple(bf_prior_ladder) if bf_prior_ladder else ()
        self._predictive = predictive
        self.no_check_reason = no_check_reason
        self.seed = int(seed) if seed is not None else None
        self.interval_prior_note = interval_prior_note
        self.interval_prior_label = interval_prior_label
        self.model = model
        self._effects = effects
        self.no_effect_reason = no_effect_reason
        self.n_draws = int(n_draws) if n_draws is not None else int(self.draws.size)
        self.n = int(n) if n is not None else None
        self.n_dropped = int(n_dropped)
        self.n_effective = float(n_effective) if n_effective is not None else None
        self.notes = tuple(notes) if notes else ()

    # -- basic summaries ----------------------------------------------------

    @property
    def is_comparison(self) -> bool:
        """Whether this result estimates a difference between groups."""
        return bool(self.higher_label and self.lower_label)

    @property
    def exact(self) -> bool:
        """Whether an analytic posterior is available for this quantity."""
        return self.posterior is not None

    def point(self, statistic: str = "median") -> float:
        """Return a single representative value from the posterior.

        Parameters
        ----------
        statistic : {'median', 'mean'}, default 'median'
            The median is the default because it is stable under the skew that
            rate posteriors routinely have.

        Returns
        -------
        float
            The requested summary, taken analytically when possible.
        """
        if statistic not in {"median", "mean"}:
            raise ValueError(
                f"statistic must be 'median' or 'mean', got {statistic!r}."
            )
        if self.exact:
            return float(
                self.posterior.median()
                if statistic == "median"
                else self.posterior.mean()
            )
        return float(
            np.median(self.draws) if statistic == "median" else np.mean(self.draws)
        )

    def interval(self, level: float = 0.95, method: str = "hdi") -> tuple[float, float]:
        """Credible interval for the quantity.

        Unlike a confidence interval, this one supports the sentence people
        already want to say: given the data and the stated prior, there is a
        ``level`` probability the quantity lies in this range.

        Parameters
        ----------
        level : float, default 0.95
            Probability the interval should contain.
        method : {'hdi', 'eti'}, default 'hdi'
            Highest-density (shortest) or equal-tailed. Use ``'eti'`` when
            lining the interval up against a confidence interval.

        Returns
        -------
        tuple of float
            Lower and upper bounds, in the quantity's own units.
        """
        return intervals.interval(
            draws=self.draws, level=level, method=method, dist=self.posterior
        )

    def probability(self, op: str = ">", value: float | None = None) -> float:
        """Posterior probability that the quantity satisfies a comparison.

        This is the method that answers the question a planner actually has:
        not "is there an effect" but "how likely is it that this program cuts
        filings by at least ten percent".

        Parameters
        ----------
        op : {'>', '>=', '<', '<=', 'between', 'outside'}, default '>'
            Comparison to evaluate.
        value : float or tuple of float, optional
            Threshold in the quantity's own units -- not the display units. A
            difference in proportions displayed as "5.7 percentage points" is
            compared against ``0.057``. Defaults to
            ``direction_reference`` (0 for comparisons).

        Returns
        -------
        float
            Posterior probability, computed analytically when an exact
            posterior is available.

        Examples
        --------
        >>> import bayesplain as bp
        >>> res = bp.compare_proportions([34, 51], [220, 240])
        >>> round(res.probability(">", 0), 2)
        0.94
        """
        if value is None:
            value = self.direction_reference

        if self.exact and op in {">", ">=", "<", "<="}:
            thresh = float(value)
            if op in {">", ">="}:
                return float(self.posterior.sf(thresh))
            return float(self.posterior.cdf(thresh))
        if self.exact and op in {"between", "outside"}:
            low, high = sorted(float(v) for v in value)
            inside = float(self.posterior.cdf(high) - self.posterior.cdf(low))
            return inside if op == "between" else 1.0 - inside
        return intervals.probability_from_draws(self.draws, op, value)

    def probability_of_direction(self) -> float:
        """Probability the quantity is on the side of zero the data suggest.

        Returns
        -------
        float
            A value between 0.5 and 1. Read as confidence in the *sign* of the
            effect, separately from its size.
        """
        above = self.probability(">", self.direction_reference)
        return float(max(above, 1.0 - above))

    def monte_carlo_error(
        self, statistic: str = "mean", level: float = 0.95, method: str = "hdi"
    ) -> float | tuple[float, float]:
        """Monte Carlo standard error of a summary of the posterior draws.

        The summary prints the error of the median and of the interval's
        limits, the numbers it reports. The limits of a highest-density
        interval carry several times the error of the mean.

        Parameters
        ----------
        statistic : {'mean', 'median', 'interval'}, default 'mean'
            Which summary. The mean's error is ``sd / sqrt(draws)``; the
            median's and the limits' come from 50 batches of the draws, with
            the cube-root rate of a shortest interval for HDI limits.
        level : float, default 0.95
            Credible level, for ``'interval'``.
        method : {'hdi', 'eti'}, default 'hdi'
            Interval type, for ``'interval'``.

        Returns
        -------
        float or tuple of float
            The standard error, on the scale of the draws; a pair, one for
            each limit, for ``'interval'``. Zero when the answer is exact.

        Examples
        --------
        >>> import bayesplain as bp
        >>> res = bp.compare_means([4.1, 5.0, 6.2, 5.5], [6.0, 7.1, 6.6, 7.9], seed=1)
        >>> low, high = res.monte_carlo_error("interval")
        >>> bool(low > res.monte_carlo_error("mean"))
        True
        """
        if statistic not in ("mean", "median", "interval"):
            raise ValueError(
                f"statistic must be 'mean', 'median', or 'interval', got {statistic!r}."
            )
        if statistic == "interval":
            if self.exact:
                return (0.0, 0.0)
            low, high = intervals.batch_se(
                self.draws,
                lambda d: intervals.interval(draws=d, level=level, method=method),
                rate=1.0 / 3.0 if method == "hdi" else 0.5,
            )
            return (float(low), float(high))
        if self.exact:
            return 0.0
        if statistic == "median":
            return float(intervals.batch_se(self.draws, np.median)[0])
        return intervals.monte_carlo_se(self.draws)

    # -- decisions ---------------------------------------------------------

    def decide(
        self, rope: tuple[float, float], level: float = 0.95, method: str = "hdi"
    ) -> Decision:
        """Compare the credible interval against a region of practical equivalence.

        The replacement for "reject the null". You name a range of values too
        small to matter for the decision at hand -- on policy grounds, not
        statistical ones -- and the verdict follows from whether the credible
        interval sits inside it, outside it, or straddles its edge.

        Parameters
        ----------
        rope : tuple of float
            ``(low, high)`` bounds of the region of practical equivalence, in
            the quantity's own units.
        level : float, default 0.95
            Credible level for the comparison.
        method : {'hdi', 'eti'}, default 'hdi'
            Interval type.

        Returns
        -------
        Decision
            The verdict, with the interval and ROPE it compared.
        """
        low, high = sorted(float(v) for v in rope)
        lo, hi = self.interval(level=level, method=method)
        inside = self.probability("between", (low, high))
        interval = f"{level:.0%} {method.upper()} ({self._fmt_range(lo, hi)})"
        region = f"the ROPE ({self._fmt_range(low, high)})"
        if lo >= low and hi <= high:
            verdict, relation = "practically equivalent", "lies inside"
        elif hi < low or lo > high:
            verdict, relation = "practically different", "lies outside"
        else:
            verdict, relation = "undecided", "overlaps the edge of"
        label = f"the {interval} {relation} {region}; P(inside the ROPE) = {inside:.3f}"
        return Decision(verdict, (low, high), (lo, hi), inside, level, method, label)

    # -- language ----------------------------------------------------------

    def _sentence(self, level: float = 0.95) -> str:
        """One plain-English line for the teaching text; see ``bp.teach.sentence``.

        Parameters
        ----------
        level : float, default 0.95
            Credible level to quote.

        Returns
        -------
        str
            A single sentence stating direction, magnitude, and uncertainty.

        Notes
        -----
        Have students write this sentence themselves before revealing this
        method. Otherwise the convenience quietly becomes the learning
        objective.
        """
        lo, hi = self.interval(level=level)
        pct = f"{level:.0%}"
        point = self._fmt(self.point())
        span = self._fmt_range(lo, hi)

        if self.is_comparison:
            prob = self.probability(">", self.direction_reference)
            if prob >= 0.5:
                higher, lower, p = self.higher_label, self.lower_label, prob
            else:
                higher, lower, p = self.lower_label, self.higher_label, 1.0 - prob
            # A ratio's reference is 1, and "the gap is 0.59 times" does not
            # parse; name the quantity for what it is.
            size = "ratio" if self.direction_reference == 1.0 else "gap"
            return (
                f"{higher} is higher than {lower} with {_pct_prob(p)} probability; the "
                f"best estimate of the {size} is {point}, and the data are "
                f"consistent with anything from {span} ({pct} credible interval)."
            )
        return (
            f"The best estimate of the {self.subject} is {point}, and the data "
            f"are consistent with anything from {span} ({pct} credible "
            "interval)."
        )

    def translate(self, level: float = 0.95) -> _Report:
        """Set the two frameworks' claims side by side, in words.

        The method behind the final-exam requirement: translate a
        posterior-based finding into frequentist terms for a skeptical audience
        who will ask for a p-value, without misstating either one.

        Parameters
        ----------
        level : float, default 0.95
            Credible level to quote.

        Returns
        -------
        _Report
            Printable text contrasting what the p-value claims with what the
            posterior claims for this specific data.
        """
        lo, hi = self.interval(level=level)
        prob = self.probability(">", self.direction_reference)
        pct = f"{level:.0%}"

        exceeds = (
            "is greater than zero"
            if self.direction_reference == 0.0
            else f"exceeds {self._fmt(self.direction_reference)}"
        )

        lines = [f"THE QUANTITY: {self.quantity}", "", "What the posterior says"]
        lines += _wrap(
            f"Given this data and the stated prior, there is a {pct} probability "
            f"the value lies in the range {self._fmt_range(lo, hi)}, and a "
            f"{_pct_prob(prob)} probability it {exceeds}. Both are statements about "
            "the quantity itself.",
            prefix="  ",
        )
        lines += [""]

        if self.frequentist is not None:
            f = self.frequentist
            lines += [f"What the {f.test} says"]
            lines += _wrap(f.claims(), prefix="  ")
            lines += _wrap(f.disclaims(), prefix="  ")
            if f.interval is not None:
                lines += _wrap(
                    f.interval_claims(formatter=self._fmt_range), prefix="  "
                )
            lines += [""] + self._reconciliation()
        return _Report("\n".join(lines))

    def _reconciliation(self) -> list[str]:
        """Explain how the two answers relate for this particular data.

        Returns
        -------
        list of str
            Unindented lines; callers add their own left margin.
        """
        if self.frequentist is None:
            return []
        prob = self.probability_of_direction()
        p = self.frequentist.pvalue
        sig = self.frequentist.significant
        null = self.frequentist.null_statement or "the null hypothesis held"
        thing = "difference" if self.is_comparison else "value"

        if not self.reference_is_null:
            # The posterior is measured against a bar, the test against a
            # null, and the two are not the same hypothesis. Lining them up by
            # sign would be a category error -- and, for a quantity that cannot
            # go below zero, would report a probability of direction for
            # something with only one direction. Reconcile on size instead.
            lo, hi = self.interval()
            bar = self._fmt(self.direction_reference)
            title = "How they line up"
            if sig:
                body = (
                    f"They are not aimed at the same target. The test asks "
                    f"whether {null}, and rules it out at p = {p:.3g}. The "
                    f"posterior does not measure against that hypothesis at "
                    f"all: it measures against {bar}, a conventional bar for a "
                    f"small effect. So the test tells you there is something "
                    f"here, and the interval — {self._fmt_range(lo, hi)} — "
                    f"tells you how much. With data this plentiful the first "
                    f"question is nearly always settled, which is why the "
                    f"second one is the one worth reporting."
                )
            elif hi < self.direction_reference:
                body = (
                    f"The test cannot rule out that {null} (p = {p:.3g}). The "
                    f"posterior says more: it puts the effect in "
                    f"{self._fmt_range(lo, hi)}, wholly below {bar}, a "
                    f"conventional bar for a small effect. Whatever association "
                    f"there is, the data rule out one that large, which is a "
                    f"finding the p-value alone cannot state."
                )
            else:
                body = (
                    f"Neither one finds much. The test cannot rule out that "
                    f"{null} (p = {p:.3g}), and the posterior puts the effect "
                    f"somewhere in {self._fmt_range(lo, hi)}, measured against "
                    f"a {bar} bar for a small effect. Note that these are "
                    f"different questions with a common answer here, not one "
                    f"question asked twice: the interval is the more useful of "
                    f"the two, because it spans the bar, and so shows which "
                    f"conclusions the data cannot yet separate."
                )
            return [title, *_wrap(body, prefix="  ", width=68)]

        if not sig and prob >= 0.9:
            title = "Why they look like they disagree"
            body = (
                "They are answering different questions. The test asks how "
                f"surprising this data would be in a world where {null}, and "
                f"{p:.1%} is not surprising enough to clear the conventional "
                f"bar. The posterior asks how plausible each possible {thing} "
                f"is given the data you have, and puts {_pct_prob(prob)} of that "
                "plausibility on one side. Neither is wrong. Only the second "
                "one is an input to a decision."
            )
        elif sig and prob >= 0.9:
            title = "How they line up"
            body = (
                "Both point the same way here, so the choice between them is "
                "not about the conclusion but about what you can say. "
                "'Significant' licenses a claim about the data; the posterior "
                "licenses a claim about the size of the effect, which is what a "
                "recommendation actually needs."
            )
        else:
            title = "How they line up"
            body = (
                "Neither framework finds much to report. The useful difference "
                "is that the posterior says so by showing you an interval wide "
                "enough to include outcomes you would act on differently, which "
                "is more informative than a p-value above 0.05 and much harder "
                "to mistake for evidence of no effect."
            )
        return [title, *_wrap(body, prefix="  ", width=68)]

    # -- Bayes factor ------------------------------------------------------

    def bayes_factor(self):
        """Evidence for a difference relative to no difference.

        Deliberately a method call rather than part of the printed summary.
        Bayes factors answer a model-comparison question, not an estimation
        question, and they depend on the prior in a way credible intervals
        largely stop doing once there is a reasonable amount of data. Reach for
        this when a reviewer asks for it, not when writing a recommendation.

        Returns
        -------
        pandas.Series or BayesFactor
            Under the default ``'research'`` style, a Series of ``bf10``,
            ``bf01``, and ``log_bf10``, with the verbal grade and the caveat in
            ``attrs["notes"]`` (see :meth:`BayesFactor.to_series`). Under the
            ``'teaching'`` style, a :class:`BayesFactor`, which prints as text
            with its caveat.

        Raises
        ------
        NotImplementedError
            If this analysis does not define one.
        """
        factor = self._bayes_factor()
        if get_style() == "teaching":
            return factor
        return factor.to_series()

    def _bayes_factor(self) -> BayesFactor:
        """Return the Bayes factor as a :class:`BayesFactor`, whatever the style."""
        if self.log_bf10 is None:
            raise NotImplementedError(
                self.no_bayes_factor_reason
                or f"{self.analysis or 'this analysis'} does not define a "
                "Bayes factor. The posterior and credible interval above "
                "answer the estimation question directly."
            )
        # Past about e^709 a Bayes factor overflows a float, so bf10 holds
        # infinity; everything printed is formatted from log_bf10 instead.
        with np.errstate(over="ignore", under="ignore"):
            bf10 = float(np.exp(self.log_bf10))
            bf01 = float(np.exp(-self.log_bf10))
        caveat = self.bf_caveat or (
            "Depends on the prior, not just the data. Run .sensitivity() before "
            "quoting it."
        )
        return BayesFactor(
            bf10=bf10,
            bf01=bf01,
            log_bf10=float(self.log_bf10),
            interpretation=_grade_bayes_factor(bf10, self.bf_alternative),
            caveat=caveat,
        )

    def model_probabilities(
        self, prior_h1: Sequence[float] | None = None, criterion: float = 0.95
    ):
        """Turn the Bayes factor into posterior probabilities of the hypotheses.

        A Bayes factor is the ratio that converts the prior odds of H1 to its
        posterior odds, so a decision on the factor alone assumes the two
        hypotheses were equally likely beforehand. This reports the posterior
        probability of each hypothesis over a range of prior probabilities,
        and the least prior probability of each that lifts its posterior
        probability to ``criterion`` (Kruschke 2021).

        Parameters
        ----------
        prior_h1 : sequence of float, optional
            Prior probabilities of H1, each strictly between 0 and 1. Defaults
            to 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, and 0.95.
        criterion : float, default 0.95
            The posterior probability a decision requires.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``prior_h1``, with ``posterior_h1`` and
            ``posterior_h0``. ``attrs`` holds ``criterion``,
            ``least_prior_h1``, and ``least_prior_h0``; ``attrs["notes"]``
            states the hypotheses and the least priors.

        Raises
        ------
        NotImplementedError
            If the analysis has no Bayes factor.

        Examples
        --------
        >>> import bayesplain as bp
        >>> res = bp.compare_proportions([34, 51], [220, 240])
        >>> table = res.model_probabilities()
        >>> round(float(table.loc[0.5, "posterior_h1"]), 3)
        0.437
        """
        import pandas as pd
        from scipy.special import expit

        factor = self._bayes_factor()
        log_bf = float(factor.log_bf10)
        grid = np.asarray(
            (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95) if prior_h1 is None else prior_h1,
            dtype=float,
        ).ravel()
        if grid.size == 0 or not np.all((grid > 0.0) & (grid < 1.0)):
            raise ValueError(
                "prior_h1 must hold probabilities strictly between 0 and 1."
            )
        if not 0.5 <= criterion < 1.0:
            raise ValueError(f"criterion must be in [0.5, 1), got {criterion!r}.")
        log_odds = np.log(grid) - np.log1p(-grid) + log_bf
        frame = pd.DataFrame(
            {"posterior_h1": expit(log_odds), "posterior_h0": expit(-log_odds)},
            index=pd.Index(grid, name="prior_h1"),
        )
        least_h1, least_h0 = _least_priors(log_bf, criterion)
        frame.attrs["criterion"] = criterion
        frame.attrs["least_prior_h1"] = least_h1
        frame.attrs["least_prior_h0"] = least_h0
        frame.attrs["notes"] = [
            note
            for note in (
                factor.caveat,
                f"P(H1 | data) reaches {criterion:g} only if P(H1) >= "
                f"{_fmt_probability(least_h1)}; P(H0 | data) reaches "
                f"{criterion:g} only if P(H0) >= {_fmt_probability(least_h0)}.",
            )
            if note
        ]
        return frame

    # -- forecasting -------------------------------------------------------

    def predict(self, *args, **kwargs) -> Prediction:
        """Forecast the next observation, carrying the uncertainty through.

        The arguments depend on the analysis. After ``estimate_proportion()``,
        ``.predict(n=100)`` forecasts successes in the next 100 cases. After
        ``estimate_rate()``, ``.predict(exposure=1)`` forecasts the count over
        the next unit of exposure. After ``estimate_mean()``, ``.predict()``
        forecasts one new observation, and after ``estimate_regression()``,
        ``.predict(x=...)`` the outcome at a new value of the predictor.

        Returns
        -------
        Prediction
            The forecast, next to the plug-in forecast that ignores the
            uncertainty in the estimate.

        Raises
        ------
        NotImplementedError
            If this analysis does not forecast a single quantity.
        """
        if self._predictor is None:
            raise NotImplementedError(
                self.no_predict_reason
                or f"{self.analysis or 'this analysis'} has no single next "
                "observation; .predict() is on the estimate_ analyses and "
                "estimate_regression()."
            )
        return self._predictor(*args, **kwargs)

    def predictive_check(self, n_replicates: int = 1000, seed: int | None = None):
        """Check that the model reproduces the data it was fit to.

        Draws ``n_replicates`` data sets of the observed size, each from its
        own posterior draw, and compares test quantities computed on the
        data with the same quantities computed on the replicated sets: the
        minimum, maximum, and skewness for averages; the residuals' skewness
        and curvature for a line; dispersion and the largest period rate for
        counts per period. An observed value in a far tail marks a feature
        of the data the model does not produce.

        Parameters
        ----------
        n_replicates : int, default 1000
            Replicated data sets to draw.
        seed : int, optional
            Seed for the replicated data. Defaults to the seed the analysis
            used, so the check reproduces with the result.

        Returns
        -------
        pandas.DataFrame
            One row per test quantity: ``observed``, the median and central
            95% of the replicated values, and ``posterior_predictive_p``,
            the share of replicated values above the observed one, with
            half of any ties.
            ``attrs["notes"]`` names each quantity in a tail.

        Raises
        ------
        NotImplementedError
            If the analysis does not see individual observations, or its
            model reproduces the counts it was given by construction.

        Examples
        --------
        >>> import numpy as np
        >>> import bayesplain as bp
        >>> incomes = np.random.default_rng(1).lognormal(10, 1, size=200)
        >>> table = bp.estimate_mean(incomes, seed=1).predictive_check()
        >>> bool(table.loc["minimum", "posterior_predictive_p"] < 0.025)
        True
        """
        from . import _checks

        model = self._predictive_model()
        if int(n_replicates) < 100:
            raise ValueError(f"n_replicates must be at least 100, got {n_replicates}.")
        rng = np.random.default_rng(self._check_seed(seed))
        return _checks.check_table(model, int(n_replicates), rng)

    def _predictive_model(self):
        """Return the analysis's predictive model, or raise the reason it has none."""
        if self._predictive is None:
            raise NotImplementedError(
                self.no_check_reason
                or _NO_CHECK.get(self.analysis)
                or f"{self.analysis or 'this analysis'} has no posterior "
                "predictive check."
            )
        return self._predictive

    def _check_seed(self, seed):
        """Choose the seed for replicated data: the given one, else the analysis's."""
        if seed is not None:
            return int(seed)
        return self.seed if self.seed is not None else None

    # -- sensitivity -------------------------------------------------------

    def sensitivity(
        self,
        priors: Sequence[Any] | None = None,
        *,
        bf_priors: Sequence[Any] | None = None,
        rope: tuple[float, float] | None = None,
        criterion: float = 0.95,
    ):
        """Rerun the analysis under a range of priors and show what moves.

        The first row is the analysis as reported, when its prior is not
        among those tried. Rows varying ``prior=`` follow. Where the Bayes
        factor has a prior of its own, ``bf_prior=``, rows varying it come
        last, with the estimate's prior as reported; the interval does not
        move in those rows, and the Bayes factor does.

        Parameters
        ----------
        priors : sequence, optional
            Prior specifications to try. Defaults to this analysis's ladder,
            ordered from least to most constraining.
        bf_priors : sequence, optional
            Priors for the Bayes factor to try, where it has its own.
            Defaults to that prior's ladder; an empty sequence skips them.
        rope : tuple of float, optional
            A region of practical equivalence; adds each row's
            :meth:`decide` verdict.
        criterion : float, default 0.95
            The posterior probability of a hypothesis a decision requires,
            for the ``least_prior`` columns.

        Returns
        -------
        pandas.DataFrame
            One row per prior, indexed by the prior's label: which argument
            the row varies (``varied``), the interval, the probability of
            the likelier side of the threshold and the probability of
            exceeding it, as :meth:`to_dict` names them, the Bayes factor,
            the least prior probabilities of H1 and of H0 that reach
            ``criterion`` (see :meth:`model_probabilities`), and with
            ``rope=`` the verdict. ``attrs["notes"]`` states what changed
            across the priors.

        Raises
        ------
        NotImplementedError
            If this analysis cannot be refit under a different prior.

        Examples
        --------
        >>> import bayesplain as bp
        >>> res = bp.compare_means([4.1, 5.0, 6.2, 5.5], [6.0, 7.1, 6.6, 7.9], seed=1)
        >>> table = res.sensitivity()
        >>> sorted(set(table["varied"]))
        ['bf_prior', 'prior']
        """
        if not 0.5 <= criterion < 1.0:
            raise ValueError(f"criterion must be in [0.5, 1), got {criterion!r}.")
        runs = self._sensitivity_runs(priors, bf_priors)
        rows = []
        for varied, label, res in runs:
            lo, hi = res.interval()
            signed = res.probability(">", res.direction_reference)
            row = {
                "prior": label,
                "varied": varied,
                "interval_low": lo,
                "interval_high": hi,
                # The two meanings to_dict() keeps apart: the likelier side
                # of the threshold, and the probability of exceeding it.
                "probability_of_direction": max(signed, 1.0 - signed),
                "probability_above_reference": signed,
                "bf10": float("nan"),
                "log_bf10": float("nan"),
                "least_prior_h1": float("nan"),
                "least_prior_h0": float("nan"),
            }
            try:
                factor = res._bayes_factor()
            except NotImplementedError:
                pass
            else:
                log_bf = float(factor.log_bf10)
                row["bf10"], row["log_bf10"] = factor.bf10, log_bf
                row["least_prior_h1"], row["least_prior_h0"] = _least_priors(
                    log_bf, criterion
                )
            if rope is not None:
                row["verdict"] = res.decide(rope=rope).verdict
            rows.append(row)
        notes = self._sensitivity_notes(runs, rows, criterion, rope is not None)
        frame = _table(rows, index="prior", notes=notes)
        frame.attrs["quantity"] = self.quantity
        frame.attrs["unit"] = self.unit
        frame.attrs["criterion"] = criterion
        return frame

    def _sensitivity_runs(self, priors, bf_priors=None):
        """Fit the results to tabulate: as reported, under each prior and bf_prior."""
        if self._refit is None or (priors is None and not self.prior_ladder):
            raise NotImplementedError(
                self.no_sensitivity_reason
                or f"{self.analysis or 'this analysis'} cannot be refit under "
                "a different prior."
            )
        specs = list(priors) if priors is not None else list(self.prior_ladder)
        if not specs:
            raise ValueError("no priors to compare.")
        # Where the interval's prior is learned from the data, the refit
        # varies the prior the Bayes factor reads.
        varied = "bf_prior" if self.interval_prior_label else "prior"
        runs = []
        for spec in specs:
            res = self._refit(spec)
            runs.append((varied, getattr(res.prior, "label", None) or str(spec), res))
        own = getattr(self.prior, "label", None)
        if own and own not in {label for _, label, _ in runs}:
            runs.insert(0, (varied, own, self))
        separate = self.bf_prior is not None and bool(self.bf_prior_ladder)
        if bf_priors is not None and len(bf_priors) and not separate:
            raise ValueError(
                f"bf_priors applies only where the Bayes factor has a prior of "
                f"its own; {self.analysis or 'this analysis'} has none."
            )
        if separate:
            bf_specs = self.bf_prior_ladder if bf_priors is None else bf_priors
            for spec in bf_specs:
                res = self._refit(OWN_PRIOR, bf_spec=spec)
                label = getattr(res.bf_prior, "label", None) or str(spec)
                runs.append(("bf_prior", label, res))
        return runs

    def _bayes_factor_sensitivity_note(self, rows) -> list[str]:
        """State how the Bayes factor moved over the rows, on the log scale."""
        own = [r["log_bf10"] for r in rows if r["varied"] == "bf_prior"]
        if self.bf_prior is not None and own:
            usable = [b for b in own if np.isfinite(b)]
            if len(usable) < 2:
                return []
            return [
                f"Across the bf_prior presets BF10 ranges from "
                f"{_format_bf(min(usable))} to {_format_bf(max(usable))}; "
                "bf_prior leaves the interval unchanged."
            ]
        if self.bf_prior is not None:
            name = getattr(self.bf_prior, "name", str(self.bf_prior))
            form = getattr(self.bf_prior, "label", "").split(", ", 1)[-1]
            return [f"Every row's Bayes factor uses bf_prior={name!r}, {form}."]
        usable = [r["log_bf10"] for r in rows if np.isfinite(r["log_bf10"])]
        if len(usable) < 2:
            return []
        spread = max(usable) - min(usable)
        if spread < 30:
            moved = (
                f"{np.exp(spread):.1f}"
                if spread < np.log(10.0)
                else f"{np.exp(spread):.0f}"
            )
        else:
            moved = _format_bf(spread)
        return [f"The Bayes factor varies by a factor of {moved} across these priors."]

    def _sensitivity_notes(self, runs, rows, criterion, has_rope) -> list[str]:
        """State what changed across the priors tried."""
        kind = runs[0][0]
        estimate_rows = [r for r in rows if r["varied"] == kind]
        probs = [r["probability_above_reference"] for r in estimate_rows]
        bounds = [(r["interval_low"], r["interval_high"]) for r in estimate_rows]
        notes = [self._interval_sensitivity_note(probs, bounds)]
        notes += self._bayes_factor_sensitivity_note(rows)
        if any(np.isfinite(r["least_prior_h1"]) for r in rows):
            notes.append(
                "least_prior_h1 and least_prior_h0 are the least prior "
                "probabilities that give H1 and H0 a posterior probability of "
                f"{criterion:g}."
            )
        if has_rope:
            verdicts = [r["verdict"] for r in rows]
            if len(set(verdicts)) == 1:
                notes.append(f"The verdict is {verdicts[0]!r} under every prior.")
            else:
                counts = ", ".join(
                    f"{v!r} under {verdicts.count(v)}" for v in dict.fromkeys(verdicts)
                )
                notes.append(f"The verdict varies across priors: {counts}.")
        return notes

    def _interval_sensitivity_note(self, probs, bounds) -> str:
        """State how the estimate moved across the priors tried.

        Reports the estimate and the Bayes factor separately, because they do
        not have the same prior sensitivity. A direction probability pinned at
        0.5, a posterior centered on the threshold under every prior, is
        maximum uncertainty about the direction, never robustness.
        """
        spread = max(probs) - min(probs)
        # Compare with a tolerance so that float noise at 0.5 cannot decide.
        pinned = all(abs(p - 0.5) < 0.01 for p in probs)
        same_side = all(p >= 0.5 for p in probs) or all(p <= 0.5 for p in probs)
        widths = [hi - lo for lo, hi in bounds]
        width_change = (max(widths) - min(widths)) / max(widths)
        lows, highs = [lo for lo, _ in bounds], [hi for _, hi in bounds]
        # How far the interval travels, not only how wide it is: a prior can
        # pull an interval aside while leaving its width alone.
        shift = max(max(lows) - min(lows), max(highs) - min(highs)) / max(widths)
        moved = width_change >= 0.15 or shift >= 0.15
        shown = [max(p, 1.0 - p) for p in probs] if self.is_comparison else list(probs)

        if self.interval_prior_note:
            note = f"These priors do not enter the interval: {self.interval_prior_note}"
        elif pinned:
            note = (
                "P(direction) is 0.5 under every prior: the posterior is centered "
                "on the threshold."
            )
            if width_change >= 0.15:
                note += f" The interval width varies by {width_change:.0%}."
        elif spread < 0.05 and same_side and not moved:
            width_text = (
                "less than 1%" if width_change < 0.01 else f"{width_change:.0%}"
            )
            note = (
                "Across priors, P(direction) varies by less than 0.05 and the "
                f"interval width by {width_text}."
            )
        elif same_side and spread < 0.05:
            floor = "> 0.999" if min(shown) > 0.999 else f">= {min(shown):.3f}"
            note = (
                f"The direction holds under every prior (P(direction) {floor}); "
                f"the lower bound ranges from {self._fmt_range(min(lows), max(lows))} "
                f"and the upper from {self._fmt_range(min(highs), max(highs))}."
            )
        elif same_side:
            note = (
                "The direction holds under every prior; P(direction) ranges from "
                f"{min(shown):.3f} to {max(shown):.3f}."
            )
        else:
            note = (
                "The posterior favors different sides of the threshold under "
                "different priors."
            )
        return note

    # -- output ------------------------------------------------------------

    def _fmt(self, value: float) -> str:
        """Format a value in display units, with the unit appended."""
        scaled = float(value) * self.display_scale
        text = f"{scaled:,.{self.decimals}f}".replace("-", "−")
        return _join_unit(text, self.unit)

    def _fmt_range(self, low: float, high: float) -> str:
        """Format an interval with the unit stated once, at the end."""
        lo = f"{float(low) * self.display_scale:,.{self.decimals}f}"
        hi = f"{float(high) * self.display_scale:,.{self.decimals}f}"
        lo, hi = lo.replace("-", "−"), hi.replace("-", "−")
        return _join_unit(f"{lo} to {hi}", self.unit)

    def _direction_label(self) -> str:
        """Short label for the reported direction probability."""
        if self.is_comparison:
            prob = self.probability(">", self.direction_reference)
            higher = self.higher_label if prob >= 0.5 else self.lower_label
            return f"P({higher} higher)"
        return f"P(above {self._fmt(self.direction_reference)})"

    def _next_steps_line(self) -> str:
        """Suggest the methods that actually work on this result."""
        if self.next_steps:
            return self.next_steps
        parts = [".probability('>', x)", ".decide(rope=(lo, hi))"]
        if self._refit is not None and self.prior_ladder:
            parts.append(".sensitivity()")
        return "  ".join(parts)

    def summary(self, level: float = 0.95, method: str = "hdi") -> Summary | _Report:
        """Report the headline numbers: the posterior, then its frequentist twin.

        Under the default ``'research'`` style this is a :class:`Summary`
        laid out as statsmodels lays one out: a header of facts (the
        quantity, its units, the observations, the interval, the probability
        of direction, the draws, the prior), then a table with the posterior
        on one row and its frequentist twin on the next, with the estimate,
        spread, interval, statistic, *p*-value, and Bayes factor in columns
        (the Bayes factor on the posterior row, its prior named in the
        header), then the test and any notes about this data. It displays as
        tables in a notebook, and ``.to_frame()`` gives the table as a data
        frame. Under
        :func:`bayesplain.set_style` ``('teaching')`` it is the full document
        :meth:`explain` prints.

        Parameters
        ----------
        level : float, default 0.95
            Credible and confidence level to report.
        method : {'hdi', 'eti'}, default 'hdi'
            Interval type for the Bayesian half.

        Returns
        -------
        Summary or _Report
            A :class:`Summary` under the research style; the text of
            :meth:`explain` under the teaching style.

        Examples
        --------
        >>> import bayesplain as bp
        >>> table = bp.compare_proportions([34, 51], [220, 240]).summary().to_frame()
        >>> list(table.index)
        ['posterior', 'frequentist']
        """
        if get_style() == "teaching":
            return self.explain(level=level, method=method)
        return self._summary_table(level, method)

    def _summary_table(self, level: float, method: str) -> Summary:
        """Build the research summary: the posterior and its twin, side by side."""
        scale = self.display_scale
        lo, hi = self.interval(level=level, method=method)
        prob = self.probability(">", self.direction_reference)
        prob = max(prob, 1.0 - prob) if self.is_comparison else prob
        spread = (
            float(self.posterior.std())
            if self.posterior is not None and hasattr(self.posterior, "std")
            else float(np.std(self.draws))
        )
        rows = [
            (
                "posterior",
                {
                    "estimate": self.point() * scale,
                    "sd": spread * scale,
                    "lower": lo * scale,
                    "upper": hi * scale,
                },
            )
        ]
        test = ""
        f = self.frequentist
        if f is not None:
            twin = {"statistic": f.statistic, "p_value": f.pvalue}
            if f.interval is not None:
                twin["lower"], twin["upper"] = (v * scale for v in f.interval)
                if f.estimate is not None:
                    twin["estimate"] = f.estimate * scale
            rows.append(("frequentist", twin))
            dof = f" ({_fmt_dof(f.dof)} df)" if f.dof is not None else ""
            test = f"{f.test}; statistic: {f.statistic_name}{dof}"
            if f.interval is not None and f.interval_method:
                test += f"; interval: {f.interval_method}"
            test += "."
        info = [("Quantity", self.quantity)]
        if self.unit:
            info.append(("Units", self.unit))
        if self.n is not None:
            info.append(("Observations", f"{self.n:,}"))
        if self.n_effective is not None:
            info.append(("Effective n", f"{self.n_effective:,.1f}"))
        if self.n_dropped:
            info.append(("Dropped", f"{self.n_dropped:,}"))
        info.append(("Estimate", "posterior median"))
        info.append(("Interval", f"{level:.0%} {_INTERVAL_NAMES[method]}"))
        info.append((self._direction_label(), f"{prob:.3f}"))
        if self.exact:
            info.append(("Draws", "exact"))
        else:
            info.append(("Draws", f"{self.n_draws:,}"))
            if self.seed is not None:
                info.append(("Seed", f"{self.seed}"))
            median_se = self.monte_carlo_error("median")
            limits_se = max(
                self.monte_carlo_error("interval", level=level, method=method)
            )
            info.append(("MC error, median", f"{median_se * scale:.2g}"))
            info.append(("MC error, limits", f"{limits_se * scale:.2g}"))
        # The interval's prior, then the Bayes factor with its own prior when
        # that differs: a separate bf_prior=, or a prior= that reaches only the
        # Bayes factor because the interval's prior is learned from the data.
        prior_label = getattr(self.prior, "label", None)
        if self.interval_prior_label:
            info.append(("Prior", self.interval_prior_label))
            bf_label = prior_label
        else:
            if prior_label:
                info.append(("Prior", prior_label))
            bf_label = getattr(self.bf_prior, "label", None)
        # The Bayes factor sits in the table, on the posterior row beside
        # the frequentist row's p-value; its prior is named in the header.
        if self.log_bf10 is not None and not np.isnan(self.log_bf10):
            rows[0][1]["log_bf10"] = float(self.log_bf10)
            if bf_label:
                info.append(("BF prior", bf_label))
        return Summary(
            self.analysis or "result",
            info,
            rows,
            level=level,
            test=test,
            notes=list(self.notes),
            unit=self.unit,
        )

    def _repr_html_(self) -> str | None:
        """Show the research summary as tables in a notebook.

        Under the ``'teaching'`` style this returns ``None``, so a notebook
        shows the plain one-line form, as it did before the style existed.
        """
        if get_style() == "teaching":
            return None
        return self._summary_table(0.95, "hdi").as_html()

    def explain(self, level: float = 0.95, method: str = "hdi") -> _Report:
        """Build the full side-by-side report: posterior first, then its twin.

        The same numbers as :meth:`summary`, each read in a plain sentence, with
        what the conventional test does and does not claim, a paragraph on why
        the two answers can look as if they disagree, and the methods to try
        next. This is what :meth:`summary` prints under the ``'teaching'``
        style.

        Parameters
        ----------
        level : float, default 0.95
            Credible and confidence level to report.
        method : {'hdi', 'eti'}, default 'hdi'
            Interval type for the Bayesian half.

        Returns
        -------
        _Report
            Printable text. Use ``print(res.summary())`` in a script, or let
            Jupyter display it directly.
        """
        pct = f"{level:.0%}"
        lo, hi = self.interval(level=level, method=method)
        prob = self.probability(">", self.direction_reference)
        prob = max(prob, 1.0 - prob) if self.is_comparison else prob
        pad = 26

        lines = [_RULE, *_wrap(self.quantity, prefix=" "), _RULE, ""]

        # -- Bayesian half
        lines += [
            " BAYESIAN — what the data say about the quantity itself",
            "",
            # The median, which is not the most likely value (the mode) --
            # for a skewed posterior the two differ, so the label says which.
            f"   {'best estimate (median)':<{pad}}{self._fmt(self.point())}",
            f"   {pct + ' credible interval':<{pad}}"
            f"{self._fmt_range(lo, hi)}  ({_INTERVAL_KINDS[method]})",
            f"   {_pad_label(self._direction_label(), pad)}{prob:.3f}",
            "",
        ]
        lines += _wrap(self._sentence(level=level), prefix="   Read: ")
        lines += [""]

        # -- the Bayes factor, read as the posterior is
        lines += self._explain_bayes_factor(pad)

        # -- frequentist half
        if self.frequentist is not None:
            f = self.frequentist
            dof = f" ({_fmt_dof(f.dof)} df)" if f.dof is not None else ""
            verdict = (
                "significant at 0.05" if f.significant else "not significant at 0.05"
            )
            lines += [
                f" FREQUENTIST — {f.test}",
                "",
                f"   {f.statistic_name + dof:<{pad}}{f.statistic:.4g}",
                f"   {'p-value':<{pad}}{f.pvalue:.4g}  ({verdict})",
            ]
            if f.interval is not None:
                flo, fhi = f.interval
                lines += [
                    f"   {pct + ' confidence interval':<{pad}}"
                    f"{self._fmt_range(flo, fhi)}  ({f.interval_method})"
                ]
            lines += [""]
            lines += _wrap(f.claims(), prefix="   Read: ")
            lines += ["", "   " + _THIN[:68], ""]
            lines += ["   " + line if line else "" for line in self._reconciliation()]
            lines += [""]

        # -- footer
        prior_label = getattr(self.prior, "label", None)
        lines += [_THIN]
        bf_label = getattr(self.bf_prior, "label", None)
        if self.interval_prior_label:
            lines += [
                f" assumption   prior: {self.interval_prior_label}",
                f"              Bayes factor's prior: {prior_label}",
            ]
        elif prior_label:
            lines += [f" assumption   prior: {prior_label}"]
            if bf_label and self.log_bf10 is not None:
                lines += [f"              Bayes factor's prior: {bf_label}"]
        if self.exact:
            lines += [
                " precision    exact — the posterior is closed form, so these "
                "digits are not\n              estimates and there is nothing "
                "to converge"
            ]
        else:
            mcse = self.monte_carlo_error()
            lines += [
                f" precision    {self.n_draws:,} independent draws; Monte Carlo "
                f"error on the mean\n              is ±{mcse:.2g}. These are "
                "exact samples, not a Markov chain."
            ]
        for note in self.notes:
            lines += _wrap(note, prefix=" note         ")
        lines += _wrap(self._next_steps_line(), prefix=" next         ")
        lines += [_RULE]
        return _Report("\n".join(lines))

    def _explain_bayes_factor(self, pad: int) -> list[str]:
        """Write the teaching document's Bayes factor block, empty if there is none."""
        if self.log_bf10 is None or np.isnan(self.log_bf10):
            return []
        import re

        log_bf = float(self.log_bf10)
        factor = self._bayes_factor()
        found = re.search(
            r"H0: (.*?); H1: (.*?), (?:under|with) ", self.bf_caveat or ""
        )
        h0, h1 = found.groups() if found else ("no effect", self.bf_alternative)
        if log_bf >= 0:
            times, top, bottom = _format_bf(log_bf), f"H1 ({h1})", f"H0 ({h0})"
        else:
            times, top, bottom = _format_bf(-log_bf), f"H0 ({h0})", f"H1 ({h1})"
        reading = (
            f"The data are {times} times as probable under {top} as under "
            f"{bottom}: {factor.interpretation}. The number depends on the "
            "prior under H1, so a report names that prior."
        )
        lines = [
            " BAYES FACTOR — how much better one hypothesis predicts the data",
            "",
            f"   {'H0':<{pad}}{h0}",
            f"   {'H1':<{pad}}{h1}",
            f"   {'BF10':<{pad}}{_format_bf(log_bf)}",
            "",
        ]
        lines += _wrap(reading, prefix="   Read: ")
        return lines + [""]

    def to_dict(self, level: float = 0.95) -> dict[str, Any]:
        """Flat dictionary of the headline numbers, for autograding.

        Parameters
        ----------
        level : float, default 0.95
            Credible level for the reported interval.

        Returns
        -------
        dict
            Keys are stable across releases; compare with a tolerance.
        """
        lo, hi = self.interval(level=level)
        out: dict[str, Any] = {
            "analysis": self.analysis,
            "quantity": self.quantity,
            "point_median": self.point("median"),
            "point_mean": self.point("mean"),
            "interval_low": lo,
            "interval_high": hi,
            "interval_level": level,
            "probability_of_direction": self.probability_of_direction(),
            "probability_above_reference": self.probability(
                ">", self.direction_reference
            ),
            "exact": self.exact,
            "n": self.n,
            "n_dropped": self.n_dropped,
            "n_effective": self.n_effective,
            "n_draws": self.n_draws,
            "monte_carlo_se": self.monte_carlo_error(),
            "seed": None if self.exact else self.seed,
            "prior": getattr(self.prior, "label", None),
        }
        if self.interval_prior_label:
            out["prior"], out["bf_prior"] = self.interval_prior_label, out["prior"]
        elif self.bf_prior is not None:
            out["bf_prior"] = getattr(self.bf_prior, "label", str(self.bf_prior))
        if self.log_bf10 is not None:
            out["log_bf10"] = float(self.log_bf10)
            with np.errstate(over="ignore"):
                out["bf10"] = float(np.exp(self.log_bf10))
        if self.frequentist is not None:
            out["frequentist_test"] = self.frequentist.test
            out["frequentist_statistic"] = self.frequentist.statistic
            out["p_value"] = self.frequentist.pvalue
            if self.frequentist.interval is not None:
                out["ci_low"], out["ci_high"] = self.frequentist.interval
        return out

    def to_frame(self, level: float = 0.95):
        """Return the headline numbers as a one-row pandas data frame.

        The same numbers as :meth:`to_dict`, as a table, so results from
        several analyses can be stacked with ``pandas.concat`` and written
        out.

        Parameters
        ----------
        level : float, default 0.95
            Credible level for the reported interval.

        Returns
        -------
        pandas.DataFrame
            One row.
        """
        row = self.to_dict(level=level)
        row["interval_method"] = "hdi"
        return _table([row])

    def effect_size(self, level: float = 0.95):
        """Report standardized effect sizes, each with a credible interval.

        What it reports depends on the analysis: the standardized difference
        for averages, the difference, risk ratio, and odds ratio for two
        proportions, the standardized slope for a line. Each comes from the
        same posterior as the headline, so its interval means the same thing.

        Parameters
        ----------
        level : float, default 0.95
            Credible level.

        Returns
        -------
        pandas.DataFrame
            One row per effect size, indexed by its name, with what to read
            it by in ``attrs["notes"]``.

        Raises
        ------
        NotImplementedError
            If the analysis has no effect size beyond its headline.
        """
        if self._effects is None:
            raise NotImplementedError(
                self.no_effect_reason
                or f"{self.analysis or 'this analysis'} reports no effect size "
                "beyond its headline quantity, which already is one."
            )
        rows = []
        for name, draws in self._effects():
            draws = np.asarray(draws, dtype=float)
            draws = draws[np.isfinite(draws)]
            lo, hi = intervals.hdi_from_draws(draws, level)
            rows.append(
                {
                    "effect": name,
                    "estimate": float(np.median(draws)),
                    "interval_low": lo,
                    "interval_high": hi,
                    "interval_level": level,
                }
            )
        return _table(
            rows,
            index="effect",
            notes=[
                "Medians and highest-density intervals of the posterior, from the "
                "same model as the headline."
            ],
        )

    def report(
        self, level: float = 0.95, method: str = "hdi", bayes_factor: bool | None = None
    ) -> _Report:
        """Write the result as a paragraph for the methods and results sections.

        Names the package and version, the model and prior, how the posterior
        was computed, the estimate with its interval, and the conventional
        test beside it. Edit it; do not paste it unread. It is a starting
        point that gets every number and every assumption right, not prose
        tuned to a particular paper.

        Parameters
        ----------
        level : float, default 0.95
            Credible and confidence level.
        method : {'hdi', 'eti'}, default 'hdi'
            Interval type.
        bayes_factor : bool, optional
            Whether to add a sentence reporting the Bayes factor and its
            prior. By default the sentence appears whenever the analysis has
            a Bayes factor.

        Returns
        -------
        _Report
            Printable text.
        """
        from . import __version__

        lo, hi = self.interval(level=level, method=method)
        name = "highest-density" if method == "hdi" else "equal-tailed"
        pct = f"{level:.0%}"
        subject = "The " + self.quantity
        model = self.model or "the model in the package documentation"
        # A quantity such as "rate (62 of 100)" already states its count.
        used = ""
        if self.n is not None and f"{self.n:,}" not in self.quantity:
            used = f" from {self.n:,} observations"
        sentences = [
            f"{subject} was estimated with bayesplain {__version__}{used}, "
            f"using {model}."
        ]
        if self.n_dropped:
            cases = "case" if self.n_dropped == 1 else "cases"
            verb = "was" if self.n_dropped == 1 else "were"
            sentences.append(
                f"{self.n_dropped:,} {cases} with a missing value {verb} dropped."
            )
        if self.exact:
            sentences.append("The posterior is exact.")
        else:
            seeded = f" (seed {self.seed})" if self.seed is not None else ""
            sentences.append(
                f"Summaries use {self.n_draws:,} independent posterior draws{seeded}."
            )
        estimate = (
            f"The posterior median was {self._fmt(self.point())}, with a {pct} "
            f"{name} credible interval of {self._fmt_range(lo, hi)}"
        )
        prob = self.probability(">", self.direction_reference)
        if self.quantity.startswith("spread"):
            estimate += "."
        elif self.is_comparison:
            side = self.higher_label if prob >= 0.5 else self.lower_label
            estimate += (
                f"; the posterior probability that {side} is higher was "
                f"{max(prob, 1 - prob):.3f}."
            )
        else:
            estimate += (
                f"; the posterior probability that it exceeds "
                f"{self._fmt(self.direction_reference)} was {prob:.3f}."
            )
        sentences.append(estimate)
        f = self.frequentist
        if f is not None:
            dof = f"({_fmt_dof(f.dof)})" if f.dof is not None else ""
            # "the Fisher's exact test" does not parse; a possessive needs no article.
            article = "" if f.test.split(" ", 1)[0].endswith("'s") else "the "
            text = (
                f"For comparison, {article}{f.test} gave {f.statistic_name}{dof} "
                f"= {f.statistic:.3g}, "
                + ("p < 1e-300" if f.pvalue == 0 else f"p = {f.pvalue:.3g}")
            )
            if f.interval is not None:
                text += (
                    f", with a {f.interval_level:.0%} confidence interval of "
                    f"{self._fmt_range(*f.interval)}"
                )
            sentences.append(text + ".")
        if bayes_factor is None:
            bayes_factor = self.log_bf10 is not None and not np.isnan(self.log_bf10)
        if bayes_factor:
            bf = self._bayes_factor()
            prior = self.bf_prior if self.bf_prior is not None else self.prior
            sentences.append(
                f"The Bayes factor for {self.bf_alternative}, under "
                f"{_prior_phrase(prior)}, was BF10 = {_format_bf(bf.log_bf10)}."
            )
        return _Report("\n".join(_wrap(" ".join(sentences))))

    def cite(self) -> _Report:
        """Return BibTeX for the package and for the methods this result used.

        The package entry names the installed version and the Zenodo DOI
        that covers every release. The method entries are the papers behind
        the analysis's Bayes factor, and, when survey weights entered, the
        effective sample size and the weighted pseudo-posterior.

        Returns
        -------
        _Report
            BibTeX, one entry after another; ``str()`` it into a ``.bib``
            file.

        Examples
        --------
        >>> import bayesplain as bp
        >>> text = str(bp.estimate_correlation([1, 2, 3, 4, 6], [2, 1, 4, 3, 7]).cite())
        >>> text.startswith("@software{bayesplain,"), "@article{ly2016," in text
        (True, True)
        """
        from . import __version__
        from ._citations import PACKAGE_DOI, REFERENCES, references_for

        package = (
            "@software{bayesplain,\n"
            "  author  = {Knaap, Elijah},\n"
            "  title   = {bayesplain},\n"
            f"  version = {{{__version__}}},\n"
            "  year    = {2026},\n"
            f"  doi     = {{{PACKAGE_DOI}}},\n"
            "  url     = {https://github.com/knaaptime/bayesplain},\n"
            "}"
        )
        keys = references_for(self.analysis, weighted=self.n_effective is not None)
        return _Report("\n\n".join([package, *(REFERENCES[k] for k in keys)]))

    # -- plotting ----------------------------------------------------------

    def plot_posteriors(
        self,
        threshold: float | None = None,
        rope: tuple[float, float] | None = None,
        level: float = 0.95,
        method: str = "hdi",
        columns: int = 3,
        effects: bool = True,
    ):
        """Draw every posterior the result holds, one panel each.

        The layout of ArviZ's ``plot_posterior``: the headline quantity, then
        each group's own posterior, then each effect size, every panel with
        its density, credible interval and limits, and median. The headline
        panel also splits the posterior at the threshold and, with
        ``rope=``, gives the share inside the region of practical
        equivalence, as :meth:`decide` reads it. The draws are independent,
        so there are no chains to trace.

        Parameters
        ----------
        threshold : float, optional
            Where to split the headline posterior. Defaults to the threshold
            the analysis tested.
        rope : tuple of float, optional
            A region of practical equivalence for the headline quantity, in
            the units :meth:`decide` takes.
        level : float, default 0.95
            Credible level.
        method : {'hdi', 'eti'}, default 'hdi'
            Interval type.
        columns : int, default 3
            Panels per row.
        effects : bool, default True
            Whether to draw the effect sizes, as :meth:`effect_size` gives
            them, after the headline quantity and the groups.

        Returns
        -------
        numpy.ndarray of matplotlib.axes.Axes
            One axes per panel, in reading order.

        Examples
        --------
        >>> import bayesplain as bp
        >>> res = bp.compare_proportions([34, 51], [220, 240], seed=1)
        >>> axes = res.plot_posteriors(rope=(-0.05, 0.05))  # doctest: +SKIP
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as err:  # pragma: no cover - environment dependent
            raise ImportError(
                "plotting needs matplotlib. Install it with "
                "`pip install bayesplain[plot]`."
            ) from err
        from . import _plots

        panels = _plots.posterior_panels(self, effects=effects)
        columns = max(1, min(int(columns), len(panels)))
        rows = -(-len(panels) // columns)
        fig, grid = plt.subplots(
            rows, columns, figsize=(3.6 * columns, 2.9 * rows), squeeze=False
        )
        axes = grid.ravel()
        reference = self._default_threshold() if threshold is None else threshold
        for i, (title, obj, scale, unit) in enumerate(panels):
            _plots.draw_panel(
                axes[i],
                title,
                obj,
                scale,
                unit,
                level=level,
                method=method,
                reference=reference if i == 0 else None,
                rope=rope if i == 0 else None,
                decimals=self.decimals if i == 0 else None,
            )
        for ax in axes[len(panels) :]:
            ax.set_visible(False)
        fig.tight_layout()
        return axes[: len(panels)]

    def plot(
        self,
        threshold: float | None = None,
        level: float = 0.95,
        method: str = "hdi",
        ax=None,
        **kwargs,
    ):
        """Plot the posterior, shaded beyond a threshold.

        Parameters
        ----------
        threshold : float, optional
            Shade the posterior beyond this value and label the shaded mass.
            Defaults to the threshold the analysis was given, and for a
            comparison to no difference.
        level : float, default 0.95
            Credible level to mark.
        method : {'hdi', 'eti'}, default 'hdi'
            Interval type.
        ax : matplotlib.axes.Axes, optional
            Axes to draw on. Created if omitted.
        **kwargs
            Passed to the underlying fill.

        Returns
        -------
        matplotlib.axes.Axes
            The axes drawn on.

        See Also
        --------
        plot_posteriors : Every posterior the result holds, one panel each.
        plot_prior : The prior over the posterior.
        plot_check : The data against data sets replicated from the posterior.
        plot_components : Each group's own posterior on shared axes.
        """
        ax = _new_axes(ax)
        grid, density = self._draw_density(ax, **kwargs)
        self._mark_threshold(ax, grid, density, threshold)
        self._mark_interval(ax, level, method)
        self._style_axes(ax)
        return ax

    def plot_prior(
        self,
        threshold: float | None = None,
        level: float = 0.95,
        method: str = "hdi",
        ax=None,
        **kwargs,
    ):
        """Plot the prior, dashed, over the posterior it gave.

        Parameters
        ----------
        threshold : float, optional
            Shade the posterior beyond this value, as :meth:`plot` does.
        level : float, default 0.95
            Credible level to mark.
        method : {'hdi', 'eti'}, default 'hdi'
            Interval type.
        ax : matplotlib.axes.Axes, optional
            Axes to draw on. Created if omitted.
        **kwargs
            Passed to the underlying fill.

        Returns
        -------
        matplotlib.axes.Axes
            The axes drawn on.
        """
        # Not every prior has a one-dimensional density to overlay: a
        # Dirichlet over a table lives on a simplex, so its .dist() is None.
        if not self._has_prior_curve():
            raise ValueError(
                f"the prior for this {self.analysis or 'analysis'} is a "
                "distribution over a table and has no single density "
                "curve to draw."
            )
        ax = _new_axes(ax)
        grid, density = self._draw_density(ax, **kwargs)
        # The prior gets its own grid, over its central 99%: on the
        # posterior's grid a prior centered elsewhere is cut off or
        # vanishes, which hides the very pull the plot exists to show.
        scale = self.display_scale
        prior_grid, prior_density = self._prior_curve()
        ax.plot(
            prior_grid * scale,
            prior_density,
            color=_color("muted"),
            lw=1.6,
            ls="--",
            zorder=3,
            label=f"prior ({getattr(self.prior, 'name', 'prior')})",
        )
        ax.legend(frameon=False)
        # A prior with an infinite peak, such as jeffreys at 0 and 1,
        # would otherwise flatten the posterior against the axis.
        finite = prior_density[np.isfinite(prior_density)]
        peak = float(density.max())
        prior_peak = float(finite.max()) if finite.size else 0.0
        ax.set_ylim(top=1.08 * max(peak, min(prior_peak, 3.0 * peak)))
        self._mark_threshold(ax, grid, density, threshold)
        self._mark_interval(ax, level, method)
        self._style_axes(ax)
        return ax

    def plot_check(self, ax=None):
        """Plot the data's distribution over those of replicated data sets.

        The picture behind :meth:`predictive_check`: the observed data's
        cumulative distribution drawn over those of 50 data sets replicated
        from the posterior.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw on. Created if omitted.

        Returns
        -------
        matplotlib.axes.Axes
            The axes drawn on.
        """
        from . import _checks

        model = self._predictive_model()
        ax = _new_axes(ax)
        rng = np.random.default_rng(self._check_seed(None))
        ax = _checks.plot_check(model, rng, ax)
        unit = f" [{self.unit}]" if self.unit and self.unit != "%" else ""
        ax.set_xlabel(model.axis + unit)
        return ax

    def plot_components(self, ax=None):
        """Plot each group's own posterior on shared axes.

        The picture that explains where a difference came from.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw on. Created if omitted.

        Returns
        -------
        matplotlib.axes.Axes
            The axes drawn on.
        """
        if not self.components:
            raise ValueError(
                "plot_components() needs a posterior for each group, which "
                f"this {self.analysis or 'result'} does not have."
            )
        return self._plot_components(_new_axes(ax), self.display_scale)

    def plot_forest(self, ax=None):
        """Plot each group's estimate with its 50% and 95% credible intervals.

        Drawn for results with three or more groups.
        """
        return self._custom_plot("forest", ax)

    def plot_pairwise(self, ax=None):
        """Plot every pairwise difference with its credible interval.

        Drawn for results with three or more groups.
        """
        return self._custom_plot("pairwise", ax)

    def plot_shares(self, ax=None):
        """Plot each category's share against the expected share.

        Drawn for :func:`bayesplain.estimate_shares`.
        """
        return self._custom_plot("shares", ax)

    def plot_scatter(self, ax=None):
        """Plot the two variables against each other.

        Drawn for :func:`bayesplain.estimate_correlation`.
        """
        return self._custom_plot("scatter", ax)

    def plot_line(self, ax=None):
        """Plot the data with the fitted line and its credible band.

        Drawn for :func:`bayesplain.estimate_regression` under the reference
        prior.
        """
        return self._custom_plot("line", ax)

    def _custom_plot(self, name: str, ax):
        """Draw one of the analysis-specific charts, or say this result has none."""
        if name not in self.custom_plots:
            raise ValueError(
                f"plot_{name}() is not drawn for this {self.analysis or 'result'}."
            )
        return self.custom_plots[name](_new_axes(ax))

    def _draw_density(self, ax, **kwargs):
        """Draw the posterior's density curve and fill; return the curve."""
        scale = self.display_scale
        grid, density = self._density_curve()
        ax.plot(grid * scale, density, color=_color("main"), lw=2, zorder=3)
        ax.fill_between(
            grid * scale, density, color=_color("fill"), alpha=0.18, zorder=2, **kwargs
        )
        return grid, density

    def _default_threshold(self) -> float | None:
        """Return the threshold a plot marks when none is passed."""
        if self.is_comparison:
            return self.direction_reference
        return self.threshold

    def _mark_threshold(self, ax, grid, density, threshold) -> None:
        """Shade the posterior beyond the threshold and label the mass."""
        if threshold is None:
            threshold = self._default_threshold()
        if threshold is None:
            return
        scale = self.display_scale
        mass = self.probability(">", threshold)
        label = (
            self._direction_label()
            if threshold == self.direction_reference
            else f"P(above {self._fmt(threshold)})"
        )
        if mass < 0.5:
            mass, label = 1.0 - mass, label.replace("higher", "lower")
            beyond = grid <= threshold
        else:
            beyond = grid >= threshold
        ax.fill_between(
            grid[beyond] * scale,
            density[beyond],
            color=_color("accent"),
            alpha=0.28,
            zorder=2,
        )
        ax.axvline(threshold * scale, color=_color("accent"), lw=1.2, zorder=4)
        ax.annotate(
            f"{label} = {mass:.2f}",
            xy=(0.98, 0.94),
            xycoords="axes fraction",
            ha="right",
            fontsize=10,
            color=_color("accent"),
        )

    def _mark_interval(self, ax, level: float, method: str) -> None:
        """Draw the credible interval as a bar under the curve."""
        scale = self.display_scale
        lo, hi = self.interval(level=level, method=method)
        ax.plot(
            [lo * scale, hi * scale],
            [0, 0],
            color=_color("main"),
            lw=4,
            solid_capstyle="butt",
            zorder=5,
        )
        ax.annotate(
            f"{level:.0%} {_INTERVAL_NAMES[method]} interval",
            xy=(0.5 * (lo + hi) * scale, 0),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color=_color("main"),
        )

    def _style_axes(self, ax) -> None:
        """Apply the shared axis treatment for every posterior plot.

        The density axis carries no tick labels on purpose. Its numbers are
        not interpretable by the audience this package is for, and because the
        horizontal axis is rescaled for display -- a difference in proportions
        shown as percentage points -- printed density values would not
        integrate to one against it. Height and shaded area are the only things
        a reader should take from the vertical direction, and both survive
        without a scale.
        """
        ax.set_xlabel(self.quantity + (f" [{self.unit}]" if self.unit else ""))
        ax.set_ylabel("how plausible each value is")
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_ylim(bottom=0)

    def _plot_components(self, ax, scale):
        """Draw each group's own posterior on shared axes.

        This plot is on a different scale from the headline quantity: the
        components are each group's rate, not the difference or ratio between
        them, so it uses ``component_scale`` and ``component_axis`` rather than
        the display settings of the estimand.
        """
        if not self.components:
            raise ValueError("this result has no posterior for each group to plot.")
        scale = self.component_scale if self.component_scale is not None else scale
        for label, obj in self.components.items():
            sample = obj.rvs(size=20_000) if hasattr(obj, "rvs") else np.asarray(obj)
            lo, hi = np.quantile(sample, [0.001, 0.999])
            grid = np.linspace(lo, hi, 400)
            if hasattr(obj, "pdf"):
                density = obj.pdf(grid)
            else:
                density = np.histogram(sample, bins=grid, density=True)[0]
                grid = 0.5 * (grid[1:] + grid[:-1])
            ax.plot(grid * scale, density, lw=2, label=str(label))
            ax.fill_between(grid * scale, density, alpha=0.15)
        ax.legend(frameon=False)
        ax.set_xlabel(self.component_axis or "value for each group")
        ax.set_ylabel("how plausible each value is")
        ax.set_yticks([])
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        return ax

    def _has_prior_curve(self) -> bool:
        """Whether the prior of the plotted quantity has a density to draw."""
        if self._prior_draws is not None:
            return True
        return self.prior is not None and self.prior.dist() is not None

    def _prior_curve(self, points: int = 512, size: int = 20_000):
        """Grid and density for the prior of the quantity, over its central 99%."""
        if self._prior_draws is not None:
            draws = np.asarray(
                self._prior_draws(size, make_rng(self.seed)), dtype=float
            )
            draws = draws[np.isfinite(draws)]
            lo, hi = np.quantile(draws, [0.005, 0.995])
            inside = draws[(draws >= lo) & (draws <= hi)]
            grid = np.linspace(lo, hi, points)
            from scipy.stats import gaussian_kde

            # Smoothing only the central draws keeps a heavy-tailed prior,
            # such as a ratio of two rates, from widening the bandwidth;
            # rescaling keeps the curve a density of the whole prior.
            return grid, gaussian_kde(inside)(grid) * inside.size / draws.size
        dist = self.prior.dist()
        grid = np.linspace(dist.ppf(0.005), dist.ppf(0.995), points)
        return grid, dist.pdf(grid)

    def _density_curve(self, points: int = 512):
        """Grid and density for the posterior, analytic where possible."""
        if self.exact:
            lo, hi = self.posterior.ppf(0.0005), self.posterior.ppf(0.9995)
            grid = np.linspace(lo, hi, points)
            return grid, self.posterior.pdf(grid)
        lo, hi = np.quantile(self.draws, [0.0005, 0.9995])
        pad = 0.05 * (hi - lo)
        grid = np.linspace(lo - pad, hi + pad, points)
        try:
            from scipy.stats import gaussian_kde

            return grid, gaussian_kde(self.draws)(grid)
        except Exception:  # pragma: no cover - degenerate posteriors only
            counts, edges = np.histogram(self.draws, bins=points, density=True)
            return 0.5 * (edges[1:] + edges[:-1]), counts

    # -- repr --------------------------------------------------------------

    def __repr__(self) -> str:
        lo, hi = self.interval()
        return (
            f"<{self.analysis or 'Result'}: {self.quantity} = "
            f"{self._fmt(self.point())} "
            f"[{self._fmt_range(lo, hi)}]  "
            f"P(direction) = {self.probability_of_direction():.2f}>"
        )
