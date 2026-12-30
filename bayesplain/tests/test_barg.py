"""The reporting items of Kruschke's (2021) BARG that a result carries.

Posterior model probabilities and the least prior that reaches a criterion
(items 3C, 4D), sensitivity over the Bayes factor's own prior (5B-5E), the
posterior predictive check (3A), Monte Carlo error on what is printed (2D),
and the seed every result records (6H).
"""

import numpy as np
import pytest

import bayesplain as bp
from bayesplain.core import intervals
from bayesplain.result import _least_priors

RNG = np.random.default_rng(1)
X = RNG.normal(100, 15, 40)
Y = RNG.normal(106, 15, 45)


class TestModelProbabilities:
    def test_kruschke_figure_2(self):
        # BF01 = 10 accepts the null at 0.95 only from P(H0) >= 0.655, and
        # BF01 = 0.1 rejects it only when P(H0) <= 0.345 (Kruschke 2021, Fig. 2).
        _, least_h0 = _least_priors(np.log(0.1), 0.95)
        least_h1, _ = _least_priors(np.log(10.0), 0.95)
        assert least_h0 == pytest.approx(0.655, abs=5e-4)
        assert 1 - least_h1 == pytest.approx(0.345, abs=5e-4)

    def test_posterior_follows_bayes_rule(self):
        res = bp.compare_means(X, Y)
        table = res.model_probabilities(prior_h1=[0.05, 0.5, 0.95])
        bf = float(np.exp(res.log_bf10))
        for p in (0.05, 0.5, 0.95):
            expected = bf * p / (bf * p + 1 - p)
            assert table.loc[p, "posterior_h1"] == pytest.approx(expected)
            assert table.loc[p, "posterior_h0"] == pytest.approx(1 - expected)
        assert table.attrs["least_prior_h1"] == pytest.approx(0.95 / (bf * 0.05 + 0.95))

    def test_least_prior_reaches_the_criterion_exactly(self):
        res = bp.compare_proportions([34, 51], [220, 240])
        table = res.model_probabilities(criterion=0.9)
        least = table.attrs["least_prior_h1"]
        at = res.model_probabilities(prior_h1=[least]).iloc[0]["posterior_h1"]
        assert at == pytest.approx(0.9)

    def test_a_factor_past_float_range_still_gives_probabilities(self):
        least_h1, least_h0 = _least_priors(2000.0, 0.95)
        assert 0.0 <= least_h1 < 1e-300 and least_h0 == pytest.approx(1.0)

    def test_needs_a_bayes_factor(self):
        with pytest.raises(NotImplementedError):
            bp.compare_groups(
                {"a": [1, 2, 3.0], "b": [2, 3, 5.0], "c": [4, 6, 7.0]}
            ).model_probabilities()

    def test_rejects_impossible_priors(self):
        with pytest.raises(ValueError, match="strictly between 0 and 1"):
            bp.compare_means(X, Y).model_probabilities(prior_h1=[0.0, 0.5])


class TestSensitivityOverTheBayesFactorPrior:
    def test_bf_rows_move_the_factor_and_not_the_interval(self):
        sens = bp.compare_means(X, Y).sensitivity()
        rows = sens[sens["varied"] == "bf_prior"]
        assert len(rows) == len(bp.priors.EFFECT_SENSITIVITY_LADDER)
        assert rows["interval_low"].nunique() == 1
        assert rows["bf10"].max() / rows["bf10"].min() > 2
        assert sens.attrs["criterion"] == 0.95

    def test_an_informed_prior_is_a_row_of_its_own(self):
        res = bp.estimate_proportion(12, 40, prior=(30, 70), threshold=0.25)
        sens = res.sensitivity()
        assert sens.index[0] == "custom, Beta(30, 70)"
        assert sens.iloc[0]["interval_low"] == pytest.approx(res.interval()[0])

    def test_rope_adds_a_verdict_per_row(self):
        sens = bp.compare_means(X, Y).sensitivity(rope=(-3, 3))
        assert set(sens["verdict"]) == {"undecided"}
        assert "The verdict is 'undecided' under every prior." in sens.attrs["notes"]

    def test_least_prior_columns_match_model_probabilities(self):
        res = bp.compare_means(X, Y)
        row = res.sensitivity().loc["reference, flat"]
        assert row["least_prior_h0"] == pytest.approx(
            res.model_probabilities().attrs["least_prior_h0"]
        )

    def test_bf_priors_needs_a_separate_prior(self):
        with pytest.raises(ValueError, match="bf_priors applies only"):
            bp.estimate_proportion(12, 40).sensitivity(bf_priors=["modest"])


class TestPredictiveCheck:
    def test_skewed_data_fail_a_normal_model_and_pass_on_the_log_scale(self):
        incomes = np.random.default_rng(3).lognormal(0, 1.2, 60)
        normal = bp.estimate_mean(incomes).predictive_check()
        assert normal.loc["minimum", "posterior_predictive_p"] < 0.025
        assert normal.loc["skewness", "posterior_predictive_p"] < 0.025
        assert any("minimum" in note for note in normal.attrs["notes"])
        logged = bp.estimate_mean(incomes, log=True, threshold=1).predictive_check()
        assert logged["posterior_predictive_p"].between(0.025, 0.975).all()

    def test_overdispersed_counts_fail_a_constant_rate(self):
        rng = np.random.default_rng(4)
        clustered = rng.negative_binomial(1, 1 / 9, size=40)
        table = bp.estimate_rate(clustered, 1, threshold=7).predictive_check()
        assert table.loc["dispersion", "posterior_predictive_p"] < 0.025
        steady = rng.poisson(8, size=40)
        table = bp.estimate_rate(steady, 1, threshold=7).predictive_check()
        assert 0.025 < table.loc["dispersion", "posterior_predictive_p"] < 0.975

    def test_a_bent_relationship_fails_a_line(self):
        rng = np.random.default_rng(5)
        x = rng.uniform(0, 10, 80)
        bent = 1 + 0.5 * x + 0.15 * (x - 5) ** 2 + rng.normal(0, 1, 80)
        table = bp.estimate_regression(bent, x).predictive_check()
        assert table.loc["residual curvature", "posterior_predictive_p"] < 0.025
        straight = 1 + 0.5 * x + rng.normal(0, 1, 80)
        table = bp.estimate_regression(straight, x, prior=(0.5, 0.2)).predictive_check()
        assert table["posterior_predictive_p"].between(0.025, 0.975).all()

    def test_two_groups_are_checked_separately(self):
        table = bp.compare_means(X, Y, equal_var=True).predictive_check()
        assert {"minimum (group 1)", "skewness (group 2)"} <= set(table.index)
        paired = bp.compare_means(X, Y[:40], paired=True).predictive_check()
        assert "minimum" in paired.index

    def test_counts_per_period_through_by(self):
        import pandas as pd

        rng = np.random.default_rng(6)
        df = pd.DataFrame({"y": rng.poisson(5, 30), "g": ["a", "b"] * 15})
        table = bp.compare_rates("y", by="g", data=df).predictive_check()
        assert "dispersion (a)" in table.index

    def test_reproduces_with_the_result(self):
        res = bp.compare_means(X, Y)
        assert res.predictive_check().equals(res.predictive_check())

    @pytest.mark.parametrize(
        "make, words",
        [
            (lambda: bp.estimate_proportion(34, 220), "by construction"),
            (lambda: bp.compare_rates([31, 9], [4, 2]), "counts per period"),
            (lambda: bp.estimate_rate(30, 10, threshold=2), "three or more periods"),
            (lambda: bp.estimate_mean(X, weights=np.ones(40)), "weights="),
            (
                lambda: bp.estimate_correlation(X, X + RNG.normal(size=40)),
                "Pearson's r",
            ),
        ],
    )
    def test_says_why_there_is_no_check(self, make, words):
        with pytest.raises(NotImplementedError, match=words):
            make().predictive_check()

    def test_plot(self):
        pytest.importorskip("matplotlib")
        import matplotlib

        matplotlib.use("Agg")
        res = bp.estimate_rate([3, 5, 9, 2, 8, 4], 1, threshold=4)
        assert "predictive_check" in res.plot_kinds()
        ax = res.plot("predictive_check")
        assert ax.get_xlabel() == "count per period"


class TestMonteCarloError:
    def test_hdi_limits_carry_more_error_than_the_mean(self):
        res = bp.compare_means(X, Y)
        low, high = res.monte_carlo_error("interval")
        assert min(low, high) > 3 * res.monte_carlo_error("mean")

    def test_median_matches_its_large_sample_formula(self):
        draws = np.random.default_rng(0).normal(size=100_000)
        expected = np.sqrt(np.pi / 2) / np.sqrt(draws.size)
        assert intervals.batch_se(draws, np.median)[0] == pytest.approx(
            expected, rel=0.3
        )

    def test_exact_results_have_none(self):
        res = bp.estimate_proportion(34, 220)
        assert res.monte_carlo_error("interval") == (0.0, 0.0)
        assert "MC error" not in res.summary().as_text()

    def test_summary_prints_it_in_display_units(self):
        res = bp.compare_proportions([34, 51], [220, 240])
        text = res.summary().as_text()
        limits = max(res.monte_carlo_error("interval")) * 100
        assert f"{limits:.2g}" in text and "MC error, limits" in text

    def test_rejects_unknown_statistics(self):
        with pytest.raises(ValueError, match="statistic must be"):
            bp.compare_means(X, Y).monte_carlo_error("mode")

    @pytest.mark.slow
    def test_hdi_limit_error_matches_the_spread_across_seeds(self):
        # The limits of an HDI from draws settle as the cube root of the
        # number of draws; the batch estimate must match the spread a reader
        # sees when rerunning with other seeds.
        limits = np.array(
            [bp.compare_means(X, Y, seed=s).interval() for s in range(120)]
        )
        spread = limits.std(axis=0, ddof=1)
        estimate = np.mean(
            [
                bp.compare_means(X, Y, seed=s).monte_carlo_error("interval")
                for s in range(20)
            ],
            axis=0,
        )
        assert estimate == pytest.approx(spread, rel=0.25)


class TestReportAndSeed:
    def test_report_carries_the_bayes_factor_by_default(self):
        res = bp.compare_means(X, Y)

        def flat(text):
            return " ".join(str(text).split())

        assert "BF10 =" in flat(res.report())
        assert "BF10" not in flat(res.report(bayes_factor=False))

    def test_refits_share_the_seed(self):
        bp.set_seed(None)
        res = bp.compare_means(X, Y)
        sens = res.sensitivity()
        assert sens.loc["reference, flat", "interval_low"] == pytest.approx(
            res.interval()[0]
        )


def test_plot_posterior_draws_every_quantity():
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    res = bp.compare_means(X, Y)
    axes = res.plot_posterior(rope=(-3, 3))
    # The difference, the two groups, and the standardized difference.
    assert len(axes) == 4
    assert "group 1" in axes[1].get_title()


class TestEdges:
    def test_probabilities_round_to_one_only_when_indistinguishable(self):
        from bayesplain.result import _fmt_probability

        assert _fmt_probability(1 - 1e-14) == "1"
        assert _fmt_probability(0.999995) == "0.999995"

    def test_criterion_must_be_a_decisive_probability(self):
        res = bp.compare_means(X, Y)
        with pytest.raises(ValueError, match="criterion must be"):
            res.model_probabilities(criterion=0.3)
        with pytest.raises(ValueError, match="criterion must be"):
            res.sensitivity(criterion=1.0)

    def test_one_bf_prior_row_has_no_range_to_report(self):
        sens = bp.compare_means(X, Y).sensitivity(bf_priors=["modest"])
        assert not any(
            "ranges from" in note and "BF10" in note for note in sens.attrs["notes"]
        )

    def test_check_takes_its_own_seed(self):
        res = bp.compare_means(X, Y)
        assert res.predictive_check(seed=7).equals(res.predictive_check(seed=7))
        assert not res.predictive_check(seed=7).equals(res.predictive_check())
        with pytest.raises(ValueError, match="at least 100"):
            res.predictive_check(n_replicates=10)

    def test_batch_error_needs_draws_to_batch(self):
        assert np.isnan(intervals.batch_se(np.arange(10.0), np.median)[0])


class TestPlotPosterior:
    @pytest.fixture(autouse=True)
    def _agg(self):
        pytest.importorskip("matplotlib")
        import matplotlib

        matplotlib.use("Agg")

    def test_an_exact_posterior_is_split_at_the_threshold(self):
        res = bp.estimate_proportion(34, 220, threshold=0.2)
        axes = res.plot_posterior(kind="eti")
        texts = " ".join(t.get_text() for t in axes[0].texts)
        assert "equal-tailed" in texts and "<" in texts

    def test_an_effect_that_restates_the_headline_is_drawn_once(self):
        res = bp.compare_proportions([34, 51], [220, 240])
        titles = [ax.get_title() for ax in res.plot_posterior()]
        assert sum("difference in rate" in t for t in titles) == 1

    def test_effects_that_cannot_be_computed_are_left_out(self):
        res = bp.compare_means(X, Y)

        def refuse():
            raise NotImplementedError("no effects")

        res._effects = refuse
        assert len(res.plot_posterior()) == 3


class TestTeachingBayesFactor:
    def test_the_teaching_document_reads_the_bayes_factor(self):
        text = " ".join(str(bp.compare_means(X, Y).explain()).split())
        assert "BAYES FACTOR" in text
        assert "H0 equal averages" in text and "H1 different averages" in text
        assert "times as probable under H0 (equal averages)" in text
        assert "Bayes factor's prior: conventional, Cauchy(0.707)" in text

    def test_a_factor_past_float_range_reads_from_its_log(self):
        tracts = bp.datasets.load_tracts()
        res = bp.estimate_correlation("median_income", "median_rent", data=tracts)
        text = " ".join(str(res.explain()).split())
        assert "1.43e+491 times as probable under H1" in text

    def test_no_block_without_a_bayes_factor(self):
        res = bp.compare_groups({"a": [1, 2, 3.0], "b": [2, 3, 5.0], "c": [4, 6, 7.0]})
        assert "BAYES FACTOR" not in str(res.explain())

    def test_the_teaching_style_summary_carries_it(self):
        bp.set_style("teaching")
        try:
            assert "BAYES FACTOR" in str(bp.estimate_proportion(62, 100).summary())
        finally:
            bp.set_style("research")


class TestPlotColors:
    def test_the_default_style_keeps_the_package_palette(self):
        pytest.importorskip("matplotlib")
        from bayesplain._style import _OWN, _color

        assert _color("main") == _OWN["main"]

    def test_a_style_sets_the_colors(self):
        mpl = pytest.importorskip("matplotlib")
        from bayesplain._style import _color

        book = {
            "axes.prop_cycle": mpl.cycler(color=["#0467a8", "#e0691e", "#14938d"]),
            "axes.edgecolor": "#5c6b74",
        }
        with mpl.rc_context(book):
            assert _color("main") == "#0467a8"
        # matplotlib 3.11 holds colors as RGB tuples.
        tuples = {
            "axes.prop_cycle": mpl.cycler(color=[(0.0, 0.0, 1.0), (1.0, 0.0, 0.0)])
        }
        with mpl.rc_context(tuples):
            assert _color("main") == "#0000ff"
            assert _color("accent") == "#ff0000"
        with mpl.rc_context(book):
            assert _color("accent") == "#e0691e"
            assert _color("fourth") == "#0467a8"
            assert _color("muted") == "#5c6b74"


class TestPosteriorPanels:
    def test_a_single_quantity_is_drawn_once(self):
        from bayesplain._plots import posterior_panels

        esp = bp.estimate_proportion(62, 100, threshold=0.5)
        titles = [p[0] for p in posterior_panels(esp, effects=False)]
        assert titles == ["rate (62 of 100)"]

    def test_effects_can_be_left_out(self):
        from bayesplain._plots import posterior_panels

        res = bp.compare_means(X, Y)
        assert len(posterior_panels(res)) == 4
        assert len(posterior_panels(res, effects=False)) == 3
