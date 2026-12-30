"""The rules every analysis follows: its arguments, its names, and its errors."""

import numpy as np
import pytest

import bayesplain as bp

RNG = np.random.default_rng(7)
X = RNG.normal(size=80)
Y = 0.4 * X + RNG.normal(size=80)


def _results(bf_prior):
    """One result per analysis whose Bayes factor used to share prior=."""
    return {
        "estimate_proportion": bp.estimate_proportion(
            62, 100, bf_prior=bf_prior and (2, 2), seed=1
        ),
        "estimate_rate": bp.estimate_rate(
            14, 4, threshold=2.0, bf_prior=bf_prior and "uninformed", seed=1
        ),
        "compare_rates": bp.compare_rates(
            [12, 30], [5.0, 6.0], bf_prior=bf_prior and "uninformed", seed=1
        ),
        "estimate_correlation": bp.estimate_correlation(
            X, Y, bf_prior=bf_prior and "modest", seed=1
        ),
    }


class TestBayesFactorPrior:
    @pytest.mark.parametrize("name", sorted(_results(None)))
    def test_bf_prior_moves_the_bayes_factor_and_not_the_interval(self, name):
        shared, separate = _results(None)[name], _results(True)[name]
        assert shared.interval() == separate.interval()
        assert shared.log_bf10 != pytest.approx(separate.log_bf10)
        assert separate.bf_prior is not None and shared.bf_prior is None

    @pytest.mark.parametrize("name", sorted(_results(None)))
    def test_the_summary_names_a_separate_bf_prior(self, name):
        assert "BF prior" in _results(True)[name].summary().text
        assert "bf_prior=" in _results(True)[name].bf_caveat

    def test_estimate_shares_calls_its_prior_bf_prior(self):
        res = bp.estimate_shares([10, 20, 30], bf_prior="gentle")
        assert "bf_prior='gentle'" in res.bf_caveat
        with pytest.raises(TypeError):
            bp.estimate_shares([10, 20, 30], prior="gentle")


class TestThresholds:
    def test_compare_rates_defaults_to_no_difference(self):
        assert bp.compare_rates([12, 30], [5.0, 6.0]).direction_reference == 1.0
        diff = bp.compare_rates([12, 30], [5.0, 6.0], estimand="difference")
        assert diff.direction_reference == 0.0

    def test_compare_rates_threshold_moves_the_probability(self):
        res = bp.compare_rates([12, 30], [5.0, 6.0], threshold=1.5, seed=2)
        # The ratio's posterior is exact, so its probability is too.
        assert res.probability() == pytest.approx(res.posterior.sf(1.5))
        assert any("not the threshold" in note for note in res.notes)

    def test_correlation_threshold_moves_the_probability(self):
        res = bp.estimate_correlation(X, Y, threshold=0.3, seed=2)
        assert res.probability() == pytest.approx(float((res.draws > 0.3).mean()))
        assert any("not the threshold" in note for note in res.notes)
        assert res.threshold == 0.3

    def test_estimate_proportion_marks_only_a_given_threshold(self):
        assert bp.estimate_proportion(62, 100).threshold is None
        assert bp.estimate_proportion(62, 100, threshold=0.55).threshold == 0.55
        assert bp.estimate_proportion(62, 100).direction_reference == 0.5


class TestNames:
    def test_estimate_proportion_takes_a_label(self):
        res = bp.estimate_proportion(1046, 12000, label="alcohol")
        assert res.quantity == "rate of alcohol (1,046 of 12,000)"
        assert res.sensitivity().shape[0] > 1

    def test_constants_stay_off_the_top_level(self):
        for name in ("SMALL_EFFECT_V", "SMALL_EFFECT_W", "DEFAULT_DRAWS"):
            assert name not in bp.__all__


class TestHints:
    @pytest.mark.parametrize(
        "name, points_to",
        [
            ("categories", "estimate_shares()"),
            ("contingency", "compare_shares()"),
            ("regression", "estimate_regression(y, x)"),
            ("compare_groups", "compare_means()"),
            ("set_style", "explain()"),
        ],
    )
    def test_a_removed_name_says_what_replaced_it(self, name, points_to):
        with pytest.raises(AttributeError, match="since 0.7.0") as err:
            getattr(bp, name)
        assert points_to in str(err.value)

    @pytest.mark.parametrize(
        "name, points_to",
        [
            ("ttest_ind", "compare_means()"),
            ("chi2_contingency", "compare_shares()"),
            ("pearsonr", "estimate_correlation()"),
            ("f_oneway", "three or more groups"),
        ],
    )
    def test_a_test_name_says_which_analysis_reports_it(self, name, points_to):
        with pytest.raises(AttributeError, match="beside the posterior") as err:
            getattr(bp, name)
        assert points_to in str(err.value)

    def test_other_names_are_plain_attribute_errors(self):
        with pytest.raises(AttributeError, match="no attribute 'nonsense'$"):
            _ = bp.nonsense
        assert not hasattr(bp, "ttest")


class TestEdges:
    """The checks around the 0.7.0 arguments."""

    def test_two_groups_as_a_mapping_are_labeled_by_its_keys(self):
        a, b = RNG.normal(10, 2, 30), RNG.normal(11, 2, 30)
        res = bp.compare_means({"before": a, "after": b}, seed=4)
        assert res.quantity == "difference in average (after − before)"
        assert res.point() == bp.compare_means(a, b, seed=4).point()

    def test_a_scalar_is_not_a_collection_of_groups(self):
        from bayesplain._means import _is_group_collection

        assert not _is_group_collection(5.0)
        assert not _is_group_collection([])

    def test_bf_prior_needs_a_single_estimate(self):
        with pytest.raises(ValueError, match="single rate"):
            bp.estimate_proportion(
                [1, 0, 1, 1], by=["a", "a", "b", "b"], bf_prior=(2, 2)
            )
        with pytest.raises(ValueError, match="single rate"):
            bp.estimate_rate(
                [3, 4], [1.0, 1.0], threshold=2, by=["a", "b"], bf_prior="uninformed"
            )

    def test_thresholds_out_of_range_are_refused(self):
        with pytest.raises(ValueError, match="between -1 and 1"):
            bp.estimate_correlation(X, Y, threshold=1.5)
        with pytest.raises(ValueError, match="must be positive"):
            bp.compare_rates([12, 30], [5.0, 6.0], threshold=0)

    def test_point_names_its_statistic(self):
        with pytest.raises(ValueError, match="statistic must be"):
            bp.estimate_proportion(62, 100).point("mode")

    def test_a_plot_draws_on_given_axes(self):
        matplotlib = pytest.importorskip("matplotlib")
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        _, ax = plt.subplots()
        assert bp.estimate_proportion(62, 100).plot(ax=ax) is ax
        plt.close("all")
