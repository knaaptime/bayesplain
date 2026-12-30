"""Tests for the Result object -- the interface every analysis shares."""

import numpy as np
import pytest

import bayesplain as bp
from bayesplain.core import intervals


@pytest.fixture
def evictions():
    return bp.compare_proportions(
        successes=[34, 51], n=[220, 240], labels=["District A", "District B"]
    )


def flat(report) -> str:
    """Collapse whitespace, so prose assertions survive line wrapping.

    Report text is wrapped to terminal width, which can split a phrase across
    two lines. Tests care that the sentence is present, not where it breaks.
    """
    return " ".join(str(report).split())


class TestIntervals:
    def test_hdi_contains_the_requested_mass(self):
        rng = np.random.default_rng(0)
        draws = rng.normal(size=200_000)
        lo, hi = intervals.hdi_from_draws(draws, 0.9)
        assert np.mean((draws >= lo) & (draws <= hi)) == pytest.approx(0.9, abs=0.01)

    def test_hdi_of_a_symmetric_posterior_is_centred(self):
        rng = np.random.default_rng(1)
        draws = rng.normal(size=200_000)
        lo, hi = intervals.hdi_from_draws(draws, 0.95)
        assert lo == pytest.approx(-hi, abs=0.05)

    def test_hdi_is_shorter_than_eti_when_skewed(self):
        rng = np.random.default_rng(2)
        draws = rng.gamma(1.5, size=200_000)
        hdi = intervals.hdi_from_draws(draws, 0.95)
        eti = intervals.eti_from_draws(draws, 0.95)
        assert (hdi[1] - hdi[0]) < (eti[1] - eti[0])

    def test_analytic_eti_used_when_a_posterior_exists(self):
        res = bp.estimate_proportion(34, 220)
        lo, hi = res.interval(method="eti")
        assert lo == pytest.approx(res.posterior.ppf(0.025), abs=1e-12)
        assert hi == pytest.approx(res.posterior.ppf(0.975), abs=1e-12)

    @pytest.mark.parametrize("level", [0, 1, -0.1, 95])
    def test_invalid_level_rejected(self, level):
        with pytest.raises(ValueError, match="between 0 and 1"):
            bp.estimate_proportion(34, 220).interval(level=level)

    def test_invalid_kind_rejected(self):
        with pytest.raises(ValueError, match="hdi"):
            bp.estimate_proportion(34, 220).interval(method="quantile")

    def test_wider_level_gives_wider_interval(self):
        res = bp.estimate_proportion(34, 220)
        narrow = np.diff(res.interval(level=0.5))[0]
        wide = np.diff(res.interval(level=0.99))[0]
        assert wide > narrow


class TestProbability:
    def test_bad_operator_rejected(self, evictions):
        with pytest.raises(ValueError, match="op must be"):
            evictions.probability("≈", 0)

    def test_between_needs_a_pair(self, evictions):
        with pytest.raises(ValueError, match="needs a"):
            evictions.probability("between", 0.5)

    def test_reversed_bounds_are_tolerated(self, evictions):
        forward = evictions.probability("between", (0.0, 0.1))
        reversed_ = evictions.probability("between", (0.1, 0.0))
        assert forward == pytest.approx(reversed_)

    def test_probability_of_direction_is_at_least_half(self, evictions):
        assert 0.5 <= evictions.probability_of_direction() <= 1.0

    def test_default_value_uses_the_reference(self, evictions):
        assert evictions.probability(">") == evictions.probability(">", 0.0)


class TestDecide:
    def test_wide_rope_gives_practical_equivalence(self, evictions):
        decision = evictions.decide(rope=(-0.5, 0.5))
        assert decision.verdict == "practically equivalent"
        assert decision.probability_inside == pytest.approx(1.0, abs=1e-6)

    def test_narrow_rope_far_from_the_effect_gives_difference(self):
        res = bp.compare_proportions([10, 90], [100, 100])
        decision = res.decide(rope=(-0.01, 0.01))
        assert decision.verdict == "practically different"

    def test_straddling_rope_is_undecided(self, evictions):
        decision = evictions.decide(rope=(-0.02, 0.02))
        assert decision.verdict == "undecided"

    def test_rope_bounds_may_be_given_in_either_order(self, evictions):
        a = evictions.decide(rope=(-0.02, 0.02))
        b = evictions.decide(rope=(0.02, -0.02))
        assert a.verdict == b.verdict
        assert a.rope == b.rope

    @pytest.mark.parametrize("rope", [(-0.5, 0.5), (-0.02, 0.02), (-0.0001, 0.0001)])
    def test_every_decision_prints_as_one_sentence(self, evictions, rope):
        decision = evictions.decide(rope=rope)
        text = repr(decision)
        assert "\n" not in text and text.endswith(".")
        assert text.lower().startswith(decision.verdict)
        assert "ROPE" in text and "P(inside the ROPE)" in text


class TestBayesFactor:
    def test_reported_as_a_ratio_pair(self, evictions):
        result = evictions.bayes_factor()
        assert result.bf01 == pytest.approx(1.0 / result.bf10)
        assert result.log_bf10 == pytest.approx(np.log(result.bf10))

    def test_carries_a_caveat(self, evictions):
        caveat = evictions.bayes_factor().attrs["notes"][-1]
        assert caveat.startswith("H0:") and "bf_prior=" in caveat

    def test_research_style_returns_a_series(self, evictions):
        pd = pytest.importorskip("pandas")
        series = evictions.bayes_factor()
        assert isinstance(series, pd.Series)
        assert list(series.index) == ["bf10", "bf01", "log_bf10"]
        assert series.name == "Bayes factor"
        assert series.dtype == float
        (caveat,) = series.attrs["notes"]
        assert caveat == evictions._bayes_factor().caveat

    def test_teaching_style_returns_the_text(self, evictions):
        bp.set_style("teaching")
        try:
            factor = evictions.bayes_factor()
        finally:
            bp.set_style("research")
        assert isinstance(factor, bp.BayesFactor)
        assert str(factor).startswith("BF10 = ")
        assert factor.caveat in str(factor)

    def test_to_series_matches_the_research_output(self, evictions):
        factor = evictions._bayes_factor()
        series = factor.to_series()
        assert series.equals(evictions.bayes_factor())
        assert series.bf10 == factor.bf10
        assert series.attrs["notes"] == evictions.bayes_factor().attrs["notes"]

    def test_absent_bayes_factor_explains_itself(self, evictions):
        evictions.log_bf10 = None
        with pytest.raises(NotImplementedError, match="estimation question"):
            evictions.bayes_factor()


class TestSensitivity:
    def test_walks_the_whole_ladder(self, evictions):
        text = flat(evictions.sensitivity())
        for name in bp.priors.SENSITIVITY_LADDER:
            assert name in text

    def test_accepts_explicit_priors(self, evictions):
        text = flat(evictions.sensitivity(priors=[(1, 1), (5, 5)]))
        assert "custom" in text

    def test_reports_that_the_estimate_is_robust_here(self, evictions):
        # 460 observations: any reasonable prior gives the same answer.
        notes = " ".join(evictions.sensitivity().attrs["notes"])
        assert "P(direction) varies by less than 0.05" in notes

    def test_says_the_bayes_factor_has_its_own_prior(self, evictions):
        # The prior rows vary the prior on each rate, which the Bayes factor
        # does not use; the bf_prior rows vary the one it does use.
        sens = evictions.sensitivity()
        bf_rows = sens[sens["varied"] == "bf_prior"]
        assert "conventional, Normal(0, 1) on the log odds ratio" in bf_rows.index
        assert "Across the bf_prior presets" in " ".join(sens.attrs["notes"])
        # Skipping the bf_prior rows names the prior every row uses instead.
        text = " ".join(evictions.sensitivity(bf_priors=()).attrs["notes"])
        assert "Bayes factor uses bf_prior=" in text
        assert "Normal(0, 1) on the log odds ratio" in text

    def test_small_samples_are_flagged_as_prior_dependent(self):
        res = bp.estimate_proportion(3, 6, threshold=0.5)
        text = " ".join(res.sensitivity().attrs["notes"])
        # With a symmetric posterior centered exactly on the reference, the
        # direction probability is 0.5 under every prior -- that is maximum
        # uncertainty, not robustness -- and the interval width moves ~44%.
        assert "varies by less than" not in text
        assert "P(direction) is 0.5 under every prior" in text
        assert "interval width varies by" in text

    def test_empty_prior_list_rejected(self, evictions):
        with pytest.raises(ValueError, match="no priors"):
            evictions.sensitivity(priors=[])


class TestLanguage:
    def test_sentence_names_both_groups(self, evictions):
        sentence = bp.teach.sentence(evictions)
        assert "District A" in sentence and "District B" in sentence

    def test_sentence_names_the_higher_group_first(self, evictions):
        assert bp.teach.sentence(evictions).startswith("District B is higher")

    def test_sentence_flips_when_the_data_flip(self):
        res = bp.compare_proportions(
            [51, 34], [240, 220], labels=["District A", "District B"]
        )
        assert bp.teach.sentence(res).startswith("District A is higher")

    def test_translate_states_both_claims(self, evictions):
        text = flat(evictions.translate())
        assert "What the posterior says" in text
        assert "not the probability that the null is true" in text

    def test_translate_names_the_ci_misreading(self, evictions):
        assert "only available for a credible interval" in flat(evictions.translate())


class TestSummary:
    def test_posterior_comes_before_the_frequentist_twin(self, evictions):
        text = flat(evictions.explain())
        assert text.index("BAYESIAN") < text.index("FREQUENTIST")
        assert list(evictions.summary().to_frame().index) == [
            "posterior",
            "frequentist",
        ]

    def test_every_line_fits_in_a_terminal(self, evictions):
        for line in str(evictions.summary()).splitlines():
            assert len(line) <= 82, f"line too wide ({len(line)}): {line!r}"

    def test_reports_monte_carlo_error_when_sampled(self, evictions):
        assert "MC error" in flat(evictions.summary())

    def test_says_so_when_exact(self):
        text = flat(bp.estimate_proportion(34, 220).summary())
        assert "exact" in text
        assert "Monte Carlo error" not in text

    def test_states_the_prior_it_used(self, evictions):
        assert "Beta(1, 1)" in flat(evictions.summary())

    def test_reports_the_bayes_factor_with_its_own_prior(self, evictions):
        # A separate bf_prior= is named beside the Bayes factor it sets.
        text = flat(evictions.summary())
        bf10 = evictions.bayes_factor().bf10
        # The Bayes factor is a column of the table, on the posterior row;
        # its prior is named in the header.
        posterior = next(
            line
            for line in str(evictions.summary()).splitlines()
            if line.startswith("posterior")
        )
        assert posterior.split()[-1] == f"{bf10:.3g}"
        assert "BF prior: conventional, Normal(0, 1) on the log odds ratio" in text
        frame = evictions.summary().to_frame()
        assert frame.loc["posterior", "bf10"] == pytest.approx(bf10)
        assert np.isnan(frame.loc["frequentist", "bf10"])
        assert "BF10" not in frame.attrs["info"]

    def test_one_prior_line_when_the_prior_serves_both(self):
        # A single proportion's Bayes factor uses the prior on the rate.
        summary = bp.estimate_proportion(62, 100, threshold=0.5).summary()
        posterior = next(
            line for line in str(summary).splitlines() if line.startswith("posterior")
        )
        assert posterior.split()[-1] == "2.21"
        assert "BF prior" not in flat(summary)

    def test_no_bayes_factor_line_where_none_is_computed(self):
        res = bp.compare_means({"a": [1, 2, 3.0], "b": [2, 3, 5.0], "c": [4, 6, 7.0]})
        assert "BF10" not in flat(res.summary())

    def test_unit_appears_once_per_interval(self, evictions):
        line = next(
            line
            for line in str(evictions.explain()).splitlines()
            if "credible interval" in line
        )
        assert line.count("percentage points") == 1
        # The research summary names the unit once, in its header.
        assert str(evictions.summary()).count("percentage points") == 1

    def test_repr_is_one_line(self, evictions):
        assert len(repr(evictions).splitlines()) == 1


class TestToDict:
    def test_carries_the_headline_numbers(self, evictions):
        out = evictions.to_dict()
        for key in (
            "point_median",
            "interval_low",
            "interval_high",
            "probability_of_direction",
            "p_value",
            "bf10",
            "prior",
        ):
            assert key in out

    def test_values_are_plain_floats(self, evictions):
        out = evictions.to_dict()
        assert isinstance(out["interval_low"], float)
        assert isinstance(out["point_median"], float)

    def test_round_trips_through_json(self, evictions):
        import json

        text = json.dumps(evictions.to_dict())
        assert json.loads(text)["analysis"] == "compare_proportions"


class TestPedagogy:
    """Tests that pin numbers a lecture depends on.

    If a refactor breaks a lecture, CI should say so rather than a student.
    """

    @pytest.mark.pedagogy
    def test_week4_eviction_example_holds(self, evictions):
        # The week 4 pivot: the Bayesian answer is actionable, the frequentist
        # answer is "not significant", and both are computed from the same
        # 34/220 vs 51/240.
        assert evictions.probability(">", 0) == pytest.approx(0.94, abs=0.01)
        assert evictions.frequentist.pvalue > 0.05
        assert not evictions.frequentist.significant

    @pytest.mark.pedagogy
    def test_week4_intervals_nearly_coincide(self, evictions):
        # The numbers agree; only the sentences differ. That is the lecture.
        lo, hi = evictions.interval(method="eti")
        flo, fhi = evictions.frequentist.interval
        assert lo == pytest.approx(flo, abs=0.01)
        assert hi == pytest.approx(fhi, abs=0.01)

    @pytest.mark.pedagogy
    def test_week4_summary_explains_the_apparent_disagreement(self, evictions):
        assert "Why they look like they disagree" in flat(evictions.explain())

    @pytest.mark.pedagogy
    def test_week7_small_cells_degrade_gracefully(self):
        # chi-square warns here; the exact posterior does not need to.
        res = bp.compare_proportions([1, 8], [30, 32])
        lo, hi = res.interval()
        assert np.isfinite([lo, hi]).all()
        assert any("fewer than 5" in note for note in res.notes)

    @pytest.mark.pedagogy
    def test_week3_prior_stops_mattering_as_n_grows(self):
        def spread(n):
            successes = int(0.3 * n)
            points = [
                bp.estimate_proportion(successes, n, prior=p).point()
                for p in bp.priors.SENSITIVITY_LADDER
            ]
            return max(points) - min(points)

        assert spread(20) > 5 * spread(2000)


class TestHugeBayesFactors:
    """A Bayes factor beyond a float's range prints from its log."""

    def test_formatter_spans_the_range(self):
        from bayesplain.result import _format_bf

        assert _format_bf(0.0) == "1"
        assert _format_bf(9.21034) == "1e+04"
        assert _format_bf(700.0) == "1.01e+304"
        assert _format_bf(-746.0) == "1.04e-324"
        assert _format_bf(float("inf")) == "inf"
        assert _format_bf(float("-inf")) == "0"
        assert _format_bf(float("nan")) == "nan"
        # A mantissa of 9.9999 rounds to 10 at three figures; carry it.
        assert _format_bf(np.log(10) * (400 + np.log10(9.9999))) == "1e+401"

    def test_sensitivity_reports_a_ratio_too_large_for_digits(self):
        # Two priors whose Bayes factors differ by e^40: the ratio itself is
        # written from its log rather than as forty-odd digits.
        res = bp.estimate_proportion(34, 220)
        rows = [{"varied": "prior", "log_bf10": b} for b in (0.0, 40.0)]
        text = " ".join(res._bayes_factor_sensitivity_note(rows))
        assert "a factor of 2.35e+17" in text

    def test_tract_correlation_prints_no_infinity(self):
        pytest.importorskip("pandas")
        tracts = bp.datasets.load_tracts().dropna(
            subset=["median_income", "median_rent"]
        )
        res = bp.estimate_correlation(tracts.median_income, tracts.median_rent)
        import re

        # The teaching text writes a Bayes factor this large from its log.
        # Whole word: "uninformed" contains the letters.
        bp.set_style("teaching")
        try:
            text = str(res.bayes_factor())
        finally:
            bp.set_style("research")
        assert not re.search(r"\binf\b", text)
        # The research Series holds the float, which overflows, beside its log.
        series = res.bayes_factor()
        assert series.bf10 == float("inf") and series.log_bf10 > 1000
        sens = res.sensitivity()
        assert sens["log_bf10"].min() > 1000
        table = " ".join(sens.attrs["notes"])
        assert not re.search(r"\binf\b", table)
        # The ratio across priors is computed on the log scale, so it is
        # reported even though no single Bayes factor fits in a float.
        assert "varies by a factor of" in table
        assert "BF10 = 1.43e+491" in flat(res.report(bayes_factor=True))
        assert "1.43e+491" in str(res.summary())
        assert res.summary().to_frame().loc["posterior", "log_bf10"] > 1000

    def test_underflow_is_extreme_evidence_against(self):
        from bayesplain.result import _grade_bayes_factor

        assert _grade_bayes_factor(0.0) == "extreme evidence against a difference"


class TestSensitivityProbabilities:
    def test_columns_mean_what_to_dict_means(self):
        # A rate well below its threshold: the likelier side is "below".
        res = bp.estimate_proportion(3, 20, threshold=0.5)
        table = res.sensitivity()
        assert (table["probability_of_direction"] >= 0.5).all()
        assert (table["probability_above_reference"] < 0.5).all()
        assert np.allclose(
            table["probability_of_direction"],
            np.maximum(
                table["probability_above_reference"],
                1.0 - table["probability_above_reference"],
            ),
        )
        out = res.to_dict()
        assert out["probability_of_direction"] >= 0.5
        assert out["probability_above_reference"] < 0.5


class TestPlotThreshold:
    """A plot marks the threshold the analysis was given, and no other."""

    def _texts(self, ax):
        return " ".join(t.get_text() for t in ax.texts)

    def test_a_given_threshold_is_marked(self):
        matplotlib = pytest.importorskip("matplotlib")
        matplotlib.use("Agg")
        scores = np.array([96, 104, 99, 101, 108, 93, 97, 102, 105, 100.0])
        ax = bp.estimate_mean(scores, threshold=100, seed=1).plot()
        assert "P(above 100" in self._texts(ax)

    def test_no_threshold_marks_nothing(self):
        matplotlib = pytest.importorskip("matplotlib")
        matplotlib.use("Agg")
        ax = bp.estimate_proportion(1046, 12000).plot()
        assert "P(" not in self._texts(ax)

    def test_the_interval_is_named_by_its_method(self):
        matplotlib = pytest.importorskip("matplotlib")
        matplotlib.use("Agg")
        ax = bp.estimate_proportion(34, 220).plot(method="eti")
        assert "95% equal-tailed interval" in self._texts(ax)

    def test_a_chart_this_result_lacks_says_so(self):
        with pytest.raises(ValueError, match="plot_forest"):
            bp.estimate_proportion(34, 220).plot_forest()
