"""Tests for the public proportion analyses."""

import numpy as np
import pytest

import bayesplain as bp


class TestProportion:
    def test_exact_posterior_is_available(self):
        res = bp.estimate_proportion(34, 220)
        assert res.exact
        assert res.monte_carlo_error() == 0.0

    def test_point_estimate_matches_conjugate_update(self):
        res = bp.estimate_proportion(34, 220)
        assert res.point("mean") == pytest.approx(35 / 222)

    def test_credible_interval_close_to_wilson_interval(self):
        # Worth pinning: the two frameworks usually produce nearly the same
        # numbers here while licensing very different sentences.
        res = bp.estimate_proportion(34, 220, threshold=0.10)
        lo, hi = res.interval(method="eti")
        wlo, whi = res.frequentist.interval
        assert lo == pytest.approx(wlo, abs=0.01)
        assert hi == pytest.approx(whi, abs=0.01)

    def test_hdi_is_never_wider_than_eti(self):
        res = bp.estimate_proportion(3, 40)
        hdi = res.interval(method="hdi")
        eti = res.interval(method="eti")
        assert (hdi[1] - hdi[0]) <= (eti[1] - eti[0]) + 1e-9

    def test_threshold_probability_is_analytic(self):
        res = bp.estimate_proportion(34, 220, threshold=0.10)
        assert res.probability(">", 0.10) == pytest.approx(0.9955, abs=1e-3)

    def test_probability_directions_are_complementary(self):
        res = bp.estimate_proportion(34, 220)
        assert res.probability(">", 0.15) + res.probability("<=", 0.15) == (
            pytest.approx(1.0)
        )

    def test_between_and_outside_are_complementary(self):
        res = bp.estimate_proportion(34, 220)
        inside = res.probability("between", (0.12, 0.20))
        outside = res.probability("outside", (0.12, 0.20))
        assert inside + outside == pytest.approx(1.0)

    def test_small_sample_gets_a_note(self):
        res = bp.estimate_proportion(4, 12)
        assert any("prior carries visible weight" in note for note in res.notes)

    def test_degenerate_data_gets_a_note_and_still_works(self):
        res = bp.estimate_proportion(0, 25, threshold=0.1)
        assert any("All 25 observations" in note for note in res.notes)
        lo, hi = res.interval()
        assert hi > lo >= 0.0

    def test_reference_outside_unit_interval_rejected(self):
        with pytest.raises(ValueError, match="strictly between 0 and 1"):
            bp.estimate_proportion(34, 220, threshold=1.5)


class TestCompareProportions:
    @pytest.fixture
    def evictions(self):
        return bp.compare_proportions(
            successes=[34, 51], n=[220, 240], labels=["District A", "District B"]
        )

    def test_no_analytic_posterior_for_a_difference(self, evictions):
        # The difference of two Betas has no tidy closed form, so this one is
        # sampled -- and says so.
        assert not evictions.exact
        assert evictions.monte_carlo_error() > 0

    def test_difference_matches_the_observed_gap(self, evictions):
        observed = 51 / 240 - 34 / 220
        assert evictions.point("mean") == pytest.approx(observed, abs=0.005)

    def test_group_order_only_flips_the_sign(self):
        # Tolerances here are Monte Carlo noise, not slack: the two calls draw
        # different samples because each group consumes the generator in the
        # order it appears, so agreement is only to within ~2 MCSE.
        forward = bp.compare_proportions([34, 51], [220, 240], seed=1)
        reverse = bp.compare_proportions([51, 34], [240, 220], seed=1)
        assert forward.point("mean") == pytest.approx(-reverse.point("mean"), abs=5e-3)
        assert forward.probability(">", 0) == pytest.approx(
            1.0 - reverse.probability(">", 0), abs=5e-3
        )

    def test_bayes_factor_is_invariant_to_group_order(self):
        forward = bp.compare_proportions([34, 51], [220, 240])
        reverse = bp.compare_proportions([51, 34], [240, 220])
        assert forward.log_bf10 == pytest.approx(reverse.log_bf10)

    def test_identical_groups_centre_on_zero(self):
        res = bp.compare_proportions([50, 50], [200, 200])
        assert res.point("mean") == pytest.approx(0.0, abs=0.005)
        assert res.probability(">", 0) == pytest.approx(0.5, abs=0.01)

    def test_more_data_narrows_the_interval(self):
        small = bp.compare_proportions([17, 25], [110, 120])
        large = bp.compare_proportions([170, 250], [1100, 1200])
        small_width = np.diff(small.interval())[0]
        large_width = np.diff(large.interval())[0]
        assert large_width < small_width / 2

    @pytest.mark.parametrize("estimand", ["difference", "risk_ratio", "odds_ratio"])
    def test_every_estimand_agrees_on_direction(self, estimand):
        res = bp.compare_proportions([34, 51], [220, 240], estimand=estimand)
        # Whatever the scale, group 2 should be the higher one with the same
        # probability of direction.
        assert res.probability(">", res.direction_reference) > 0.9

    def test_ratio_estimands_reference_one_not_zero(self):
        res = bp.compare_proportions([34, 51], [220, 240], estimand="risk_ratio")
        assert res.direction_reference == 1.0
        assert res.point() == pytest.approx((51 / 240) / (34 / 220), abs=0.05)

    def test_a_single_group_is_rejected(self):
        with pytest.raises(ValueError, match="two or more groups"):
            bp.compare_proportions([1], [10])

    def test_mismatched_counts_are_rejected(self):
        with pytest.raises(ValueError, match="one trial count"):
            bp.compare_proportions([1, 2, 3], [10, 10])

    def test_bad_estimand_rejected(self):
        with pytest.raises(ValueError, match="estimand must be"):
            bp.compare_proportions([1, 2], [10, 10], estimand="ratio")

    def test_wrong_number_of_labels_rejected(self):
        with pytest.raises(ValueError, match="exactly two names"):
            bp.compare_proportions([1, 2], [10, 10], labels=["only one"])

    def test_sparse_cells_get_a_note(self):
        res = bp.compare_proportions([1, 2], [40, 45])
        assert any("fewer than 5 cases" in note for note in res.notes)


class TestReproducibility:
    def test_a_set_seed_gives_identical_digits(self):
        first = bp.compare_proportions([34, 51], [220, 240])
        second = bp.compare_proportions([34, 51], [220, 240])
        assert np.array_equal(first.draws, second.draws)
        assert first.seed == second.seed == 12345

    def test_no_seed_is_set_by_default(self):
        # The suite's fixture sets one; the package itself sets none.
        bp.set_seed(None)
        assert bp.get_seed() is None
        first = bp.compare_proportions([34, 51], [220, 240])
        second = bp.compare_proportions([34, 51], [220, 240])
        assert first.seed != second.seed
        assert not np.array_equal(first.draws, second.draws)

    def test_the_recorded_seed_reproduces_an_unseeded_result(self):
        bp.set_seed(None)
        first = bp.compare_means([4.1, 5.0, 6.2, 5.5], [6.0, 7.1, 6.6, 7.9])
        again = bp.compare_means(
            [4.1, 5.0, 6.2, 5.5], [6.0, 7.1, 6.6, 7.9], seed=first.seed
        )
        assert np.array_equal(first.draws, again.draws)
        assert first.to_dict()["seed"] == first.seed
        # The report wraps its lines; a long seed can fall across a break.
        assert f"seed {first.seed}" in " ".join(str(first.report()).split())
        assert "Seed:" in first.summary().as_text()

    def test_an_exact_result_reports_no_seed(self):
        res = bp.estimate_proportion(34, 220)
        assert res.to_dict()["seed"] is None
        assert "Seed:" not in res.summary().as_text()
        assert "seed" not in str(res.report())

    def test_seed_none_gives_different_draws(self):
        first = bp.compare_proportions([34, 51], [220, 240], seed=None)
        second = bp.compare_proportions([34, 51], [220, 240], seed=None)
        assert not np.array_equal(first.draws, second.draws)

    def test_package_seed_is_honoured(self):
        original = bp.get_seed()
        try:
            bp.set_seed(999)
            a = bp.compare_proportions([34, 51], [220, 240])
            bp.set_seed(999)
            b = bp.compare_proportions([34, 51], [220, 240])
            assert np.array_equal(a.draws, b.draws)
        finally:
            bp.set_seed(original)

    def test_too_few_draws_rejected(self):
        with pytest.raises(ValueError, match="at least 1000"):
            bp.set_draws(10)


class TestPriors:
    def test_preset_names_resolve(self):
        for name in bp.priors.available():
            assert bp.priors.resolve_proportion(name).name == name

    def test_tuple_resolves_to_custom(self):
        prior = bp.priors.resolve_proportion((3, 4))
        assert (prior.a, prior.b) == (3.0, 4.0)
        assert prior.name == "custom"

    def test_unknown_name_lists_the_options(self):
        with pytest.raises(ValueError, match="expected one of"):
            bp.priors.resolve_proportion("vague")

    def test_previous_study_prior_carries_the_right_weight(self):
        prior = bp.priors.from_previous_study(successes=12, n=80)
        assert prior.prior_weight == pytest.approx(82.0)
        assert prior.prior_mean == pytest.approx(13 / 82)

    def test_previous_study_prior_shifts_the_posterior_toward_it(self):
        flat = bp.estimate_proportion(34, 220, prior="uninformed")
        informed = bp.estimate_proportion(
            34, 220, prior=bp.priors.from_previous_study(successes=2, n=80)
        )
        assert informed.point() < flat.point()

    def test_stronger_prior_narrows_the_interval(self):
        weak = np.diff(bp.estimate_proportion(8, 20, prior="uninformed").interval())[0]
        strong = np.diff(bp.estimate_proportion(8, 20, prior="skeptical").interval())[0]
        assert strong < weak

    def test_describe_returns_text_for_every_preset(self):
        listing = bp.priors.describe()
        assert list(listing.index) == bp.priors.available()


class TestRatioIntervals:
    def test_risk_ratio_interval_is_on_the_ratio(self):
        res = bp.compare_proportions([34, 51], [220, 240], estimand="risk_ratio")
        lo, hi = res.frequentist.interval
        assert 0 < lo < 1 < hi
        # Katz log interval, by hand.
        rr = (51 / 240) / (34 / 220)
        se = np.sqrt(1 / 34 - 1 / 220 + 1 / 51 - 1 / 240)
        assert lo == pytest.approx(rr * np.exp(-1.959964 * se), rel=1e-5)

    def test_odds_ratio_interval_is_on_the_ratio(self):
        res = bp.compare_proportions([34, 51], [220, 240], estimand="odds_ratio")
        lo, hi = res.frequentist.interval
        assert lo < res.frequentist.estimate < hi
        assert lo > 0


class TestSeveralProportions:
    @pytest.fixture
    def districts(self):
        return bp.compare_proportions(
            [34, 51, 12, 40], [220, 240, 30, 260], labels=["A", "B", "C", "D"]
        )

    def test_twin_is_the_chi_square_test_of_equal_proportions(self, districts):
        from scipy import stats

        table = np.array([[34, 186], [51, 189], [12, 18], [40, 220]])
        want = stats.chi2_contingency(table, correction=False)
        assert districts.frequentist.pvalue == pytest.approx(want[1])

    def test_pairwise_reports_every_pair(self, districts):
        report = str(districts.pairwise())
        for pair in ["A − B", "A − C", "C − D"]:
            assert pair in report

    def test_pairwise_bayes_factor_matches_two_group_analysis(self, districts):
        two = bp.compare_proportions([34, 12], [220, 30])
        pairs = districts.pairwise(only=[("A", "C")])
        assert pairs.loc["A − C", "bf10"] == pytest.approx(two.bayes_factor().bf10)

    def test_pooling_pulls_the_small_group_the_furthest(self, districts):
        pooled = bp.compare_proportions(
            [34, 51, 12, 40],
            [220, 240, 30, 260],
            labels=["A", "B", "C", "D"],
            pool=True,
        )
        raw_c = np.median(districts.group_draws["C"])
        pooled_c = np.median(pooled.group_draws["C"])
        raw_a = np.median(districts.group_draws["A"])
        pooled_a = np.median(pooled.group_draws["A"])
        assert abs(raw_c - pooled_c) > abs(raw_a - pooled_a)
        assert pooled.interval()[1] < districts.interval()[1]

    def test_identical_rates_are_pulled_together(self):
        res = bp.compare_proportions([10, 20, 30], [100, 200, 300], pool=True)
        weights = res.pooling["weights"]
        assert np.all(weights < 0.5)
        assert weights[0] < weights[2]

    def test_no_events_in_either_group(self):
        res = bp.compare_proportions([0, 0], [60, 60])
        assert res.interval()[0] < 0 < res.interval()[1]
        assert res.bayes_factor().bf10 < 1
        several = bp.compare_proportions([0, 0, 0], [60, 60, 60])
        assert "group 1 − group 2" in str(several.pairwise())

    def test_pooled_intervals_keep_their_width(self):
        # The defect this replaced: 40 events in 400 trials came back as
        # 9.98% to 10.02% once the groups were judged indistinguishable.
        res = bp.compare_proportions([10, 11, 9, 10], [100] * 4, pool=True)
        lo, hi = np.quantile(res.group_draws["group 1"], [0.025, 0.975])
        assert lo < 0.075 and hi > 0.13

    def test_rare_events_pool(self):
        res = bp.compare_proportions(
            [2, 1, 40], [1_000_000, 1_000_000, 20_000_000], pool=True
        )
        assert np.all(res.pooling["weights"] < 0.99)

    def test_no_omnibus_bayes_factor(self, districts):
        with pytest.raises(NotImplementedError, match="pairwise"):
            districts.bayes_factor()

    def test_ratio_estimand_needs_two_groups(self):
        with pytest.raises(ValueError, match="two groups only"):
            bp.compare_proportions([1, 2, 3], [9, 9, 9], estimand="risk_ratio")

    def test_pooling_needs_three_groups(self):
        with pytest.raises(ValueError, match="at least three groups"):
            bp.compare_proportions([1, 2], [9, 9], pool=True)

    def test_plots(self, districts):
        pytest.importorskip("matplotlib")
        import matplotlib

        matplotlib.use("Agg")
        for draw in (
            districts.plot_forest,
            districts.plot_pairwise,
            districts.plot_components,
        ):
            assert draw() is not None


class TestProportionForecast:
    def test_forecast_is_beta_binomial(self):
        from scipy import stats

        forecast = bp.estimate_proportion(34, 220).predict(n=100)
        want = stats.betabinom(100, 35, 187)
        assert forecast.probability(">=", 20) == pytest.approx(want.sf(19))
        assert forecast.probability("<", 20) == pytest.approx(want.cdf(19))

    def test_small_samples_forecast_wider_than_plug_in(self):
        forecast = bp.estimate_proportion(3, 12).predict(n=100)
        lo, hi = forecast.interval()
        plo, phi = forecast._interval_of(forecast.plug_in, 0.95)
        assert hi - lo > 2 * (phi - plo)
        assert "Why:" in str(forecast.explain())
        assert "plug-in" in forecast.summary().to_frame().index

    def test_bad_n_is_rejected(self):
        with pytest.raises(ValueError, match="positive whole number"):
            bp.estimate_proportion(3, 12).predict(n=0)

    def test_comparisons_do_not_forecast(self):
        with pytest.raises(NotImplementedError):
            bp.compare_proportions([34, 51], [220, 240]).predict()


class TestTwoRateBayesFactor:
    """The Bayes factor for two rates and its own prior, ``bf_prior=``."""

    @staticmethod
    def _brute(x1, n1, x2, n2, scale):
        """The same Bayes factor on a dense grid over a wide box, for comparison.

        Independent of the quadrature under test: no mode, no curvature, just
        the trapezoid rule on a 0.02 lattice. The box is wide because with a
        full cell the log odds ratio has a long tail.
        """
        from scipy import special

        def loglik(beta, psi):
            e1, e2 = beta - psi / 2, beta + psi / 2
            ls = lambda e: -np.logaddexp(0, -e)  # noqa: E731
            return x1 * ls(e1) + (n1 - x1) * ls(-e1) + x2 * ls(e2) + (n2 - x2) * ls(-e2)

        def log_normal(v, sd):
            return -0.5 * (v / sd) ** 2 - np.log(sd * np.sqrt(2 * np.pi))

        beta = np.linspace(-20, 20, 2001)
        psi = np.linspace(-24, 24, 2401)
        h_beta, h_psi = beta[1] - beta[0], psi[1] - psi[0]
        log_m0 = special.logsumexp(loglik(beta, 0.0) + log_normal(beta, 1.0)) + np.log(
            h_beta
        )
        b, p = np.meshgrid(beta, psi, indexing="ij")
        log_m1 = special.logsumexp(
            loglik(b, p) + log_normal(b, 1.0) + log_normal(p, scale)
        ) + np.log(h_beta * h_psi)
        return log_m1 - log_m0

    @pytest.mark.parametrize(
        ("table", "scale"),
        [
            ((34, 220, 51, 240), 0.5),
            ((0, 50, 6, 50), 1.0),
            ((12, 12, 5, 10), 2.0),
        ],
    )
    def test_matches_adaptive_quadrature(self, table, scale):
        from bayesplain.core import two_rates

        got = two_rates.log_bayes_factor(*table, scale=scale)
        assert got == pytest.approx(self._brute(*table, scale), abs=1e-7)

    def test_bf_prior_moves_the_bayes_factor_and_not_the_interval(self):
        results = [
            bp.compare_proportions([34, 51], [220, 240], bf_prior=name)
            for name in bp.priors.ODDS_RATIO_SENSITIVITY_LADDER
        ]
        intervals = {r.interval() for r in results}
        assert len(intervals) == 1
        bfs = [r.bayes_factor().bf10 for r in results]
        # A modest observed difference: the wider the alternative, the more
        # prior mass it wastes on large differences, and the lower its score.
        assert bfs == sorted(bfs, reverse=True)
        assert bfs[0] > 1 > bfs[-1]

    def test_prior_on_the_rates_does_not_move_the_bayes_factor(self):
        bfs = {
            round(
                bp.compare_proportions([803, 243], [9886, 2114], prior=p).log_bf10, 12
            )
            for p in bp.priors.SENSITIVITY_LADDER
        }
        assert len(bfs) == 1

    def test_default_is_conventional(self):
        res = bp.compare_proportions([34, 51], [220, 240])
        assert res.bf_prior.name == "conventional"
        assert res.bf_prior.scale == 1.0
        assert res.to_dict()["bf_prior"] == res.bf_prior.label

    def test_custom_scale_and_bad_names(self):
        assert bp.priors.resolve_odds_ratio(0.8).scale == 0.8
        with pytest.raises(ValueError, match="unknown bf_prior"):
            bp.compare_proportions([34, 51], [220, 240], bf_prior="skeptical")
        with pytest.raises(ValueError, match="positive"):
            bp.compare_proportions([34, 51], [220, 240], bf_prior=-1)

    def test_resolver_accepts_every_form(self):
        from bayesplain.core import two_rates

        conventional = bp.priors.resolve_odds_ratio(None)
        assert conventional is bp.priors.ODDS_RATIO_PRIORS["conventional"]
        assert bp.priors.resolve_odds_ratio(conventional) is conventional
        assert conventional.dist() is None
        assert "scale=1.0" in repr(conventional)
        with pytest.raises(ValueError, match="could not read"):
            bp.priors.resolve_odds_ratio([1, 2])
        with pytest.raises(ValueError, match="positive"):
            two_rates.log_bayes_factor(34, 220, 51, 240, scale=0)

    def test_pairwise_bayes_factors_use_bf_prior(self):
        modest = bp.compare_proportions([10, 20, 15], [100, 120, 90], bf_prior="modest")
        generous = bp.compare_proportions(
            [10, 20, 15], [100, 120, 90], bf_prior="generous"
        )
        a = [row["bf10"] for row in modest.pairwise().reset_index().to_dict("records")]
        b = [
            row["bf10"] for row in generous.pairwise().reset_index().to_dict("records")
        ]
        assert all(x != y for x, y in zip(a, b, strict=True))


class TestPriorPosteriorPlot:
    """The prior is drawn over its own range, on the quantity plotted."""

    @pytest.fixture(autouse=True)
    def _agg(self):
        pytest.importorskip("matplotlib")
        import matplotlib

        matplotlib.use("Agg")

    @staticmethod
    def _prior_line(ax):
        (line,) = [
            item for item in ax.get_lines() if item.get_label().startswith("prior")
        ]
        return np.asarray(line.get_xdata()), np.asarray(line.get_ydata())

    def test_a_prior_far_from_the_data_stays_in_view(self):
        from scipy import stats

        # The posterior lies between 7% and 11%; Beta(10, 10)'s peak is at 50%.
        res = bp.estimate_proportion(173, 2000, prior="skeptical")
        x, y = self._prior_line(res.plot_prior())
        assert x.min() < 30 and x.max() > 70
        assert y.max() == pytest.approx(stats.beta(10, 10).pdf(0.5), rel=0.01)

    def test_a_difference_gets_the_prior_its_rates_imply(self):
        # Two flat priors on the rates imply a triangular prior on their
        # difference, from -1 to 1 with height 1 - |d|.
        res = bp.compare_proportions([30, 50], [100, 100])
        x, y = self._prior_line(res.plot_prior())
        assert x.min() < -80 and x.max() > 80
        assert np.interp(-50.0, x, y) == pytest.approx(0.5, abs=0.05)
        assert np.interp(50.0, x, y) == pytest.approx(0.5, abs=0.05)

    def test_a_ratio_gets_the_prior_its_rates_imply(self):
        res = bp.compare_proportions([30, 50], [100, 100], estimand="risk_ratio")
        x, _ = self._prior_line(res.plot_prior())
        assert x.min() > 0 and x.max() > 10

    def test_the_spread_of_several_rates_gets_its_implied_prior(self):
        res = bp.compare_proportions([10, 20, 30], [100, 100, 100])
        x, _ = self._prior_line(res.plot_prior())
        assert x.min() > 0 and x.max() > 90

    def test_jeffreys_does_not_set_the_vertical_scale(self):
        res = bp.estimate_proportion(5, 20, prior="jeffreys")
        ax = res.plot_prior()
        _, density = res._density_curve()
        assert ax.get_ylim()[1] <= 3.0 * 1.08 * density.max() + 1e-9
