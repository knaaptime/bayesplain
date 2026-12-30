"""Tests for means: the Student-t posteriors and the JZS Bayes factor.

The Bayes factor is cross-validated against ``pingouin``, which implements the
same Rouder et al. (2009) integral independently. Those tests are skipped when
pingouin is not installed, since it is a validation-only dependency.
"""

import numpy as np
import pytest
from scipy import stats

import bayesplain as bp
from bayesplain.core import normal_t as nt


@pytest.fixture(scope="module")
def commutes():
    rng = np.random.default_rng(7)
    return rng.normal(31.0, 9.0, 60), rng.normal(35.0, 12.0, 55)


class TestPosterior:
    def test_matches_the_frequentist_t_interval_exactly(self):
        # The arithmetic is identical; only the licensed sentence differs.
        rng = np.random.default_rng(0)
        x = rng.normal(50, 12, 40)
        res = bp.estimate_mean(x)
        lo, hi = res.interval(method="eti")
        flo, fhi = res.frequentist.interval
        assert lo == pytest.approx(flo, abs=1e-9)
        assert hi == pytest.approx(fhi, abs=1e-9)

    def test_posterior_is_exact(self):
        rng = np.random.default_rng(1)
        res = bp.estimate_mean(rng.normal(0, 1, 30))
        assert res.exact
        assert res.monte_carlo_error() == 0.0

    def test_posterior_centres_on_the_sample_mean(self):
        rng = np.random.default_rng(2)
        x = rng.normal(10, 2, 50)
        assert bp.estimate_mean(x).point("mean") == pytest.approx(x.mean(), abs=1e-9)

    def test_degrees_of_freedom_are_n_minus_one(self):
        post = nt.mean_posterior(25, 10.0, 3.0)
        assert post.kwds["df"] == 24

    def test_interval_narrows_with_more_data(self):
        rng = np.random.default_rng(3)
        small = np.diff(bp.estimate_mean(rng.normal(0, 1, 25)).interval())[0]
        large = np.diff(bp.estimate_mean(rng.normal(0, 1, 2500)).interval())[0]
        assert large < small / 5


class TestCompareMeans:
    def test_welch_is_the_default(self, commutes):
        res = bp.compare_means(*commutes)
        assert "Welch" in res.frequentist.test
        assert not res.exact  # Behrens-Fisher: sampled, and says so

    def test_equal_var_gives_a_closed_form(self, commutes):
        res = bp.compare_means(*commutes, equal_var=True)
        assert res.exact
        assert res.monte_carlo_error() == 0.0

    def test_difference_matches_observed_gap(self, commutes):
        a, b = commutes
        res = bp.compare_means(a, b)
        assert res.point("mean") == pytest.approx(b.mean() - a.mean(), abs=0.05)

    def test_credible_interval_close_to_welch_interval(self, commutes):
        res = bp.compare_means(*commutes)
        lo, hi = res.interval(method="eti")
        flo, fhi = res.frequentist.interval
        assert lo == pytest.approx(flo, abs=0.05)
        assert hi == pytest.approx(fhi, abs=0.05)

    def test_group_order_flips_the_sign(self, commutes):
        a, b = commutes
        forward = bp.compare_means(a, b, seed=5)
        reverse = bp.compare_means(b, a, seed=5)
        assert forward.point("mean") == pytest.approx(-reverse.point("mean"), abs=0.05)

    def test_identical_samples_centre_on_zero(self):
        rng = np.random.default_rng(4)
        x = rng.normal(0, 1, 100)
        res = bp.compare_means(x, x.copy())
        assert res.point("mean") == pytest.approx(0.0, abs=0.05)

    def test_mismatched_spreads_flag_equal_var(self):
        rng = np.random.default_rng(5)
        a, b = rng.normal(0, 1, 40), rng.normal(0, 9, 40)
        res = bp.compare_means(a, b, equal_var=True)
        assert any("standard deviations differ" in note for note in res.notes)

    def test_small_groups_get_a_normality_note(self):
        rng = np.random.default_rng(6)
        res = bp.compare_means(rng.normal(size=8), rng.normal(size=9))
        assert any("roughly normal" in note for note in res.notes)

    def test_wrong_label_count_rejected(self, commutes):
        with pytest.raises(ValueError, match="exactly two names"):
            bp.compare_means(*commutes, labels=["only one"])


class TestValidation:
    @pytest.mark.parametrize("bad", [[], [1.0], [np.nan, np.inf]])
    def test_too_few_observations_rejected(self, bad):
        with pytest.raises(ValueError, match="at least 2 finite"):
            bp.estimate_mean(bad)

    def test_constant_sample_rejected(self):
        with pytest.raises(ValueError, match="identical"):
            bp.estimate_mean([5.0] * 20)

    def test_missing_values_are_dropped(self):
        clean = bp.estimate_mean([1.0, 2.0, 3.0, 4.0])
        with_nan = bp.estimate_mean([1.0, 2.0, np.nan, 3.0, 4.0])
        assert clean.point() == pytest.approx(with_nan.point())


class TestBayesFactor:
    def test_bf_prior_does_not_move_the_estimate(self):
        # The clean demonstration: bf_prior= enters only the Bayes factor, so
        # the interval stays put while the Bayes factor moves.
        rng = np.random.default_rng(8)
        x, y = rng.normal(0, 1, 50), rng.normal(0.4, 1, 50)
        intervals, factors = [], []
        for name in bp.priors.EFFECT_SENSITIVITY_LADDER:
            res = bp.compare_means(x, y, bf_prior=name, seed=1)
            intervals.append(res.interval())
            factors.append(res.log_bf10)
        assert all(iv == pytest.approx(intervals[0]) for iv in intervals)
        assert max(factors) - min(factors) > 0.3

    def test_prior_moves_the_estimate_and_not_the_bayes_factor(self):
        rng = np.random.default_rng(8)
        x, y = rng.normal(0, 1, 20), rng.normal(0.6, 1, 20)
        flat = bp.compare_means(x, y, seed=1)
        firm = bp.compare_means(x, y, prior=(0, 0.1), seed=1)
        assert abs(firm.point()) < abs(flat.point())
        assert np.diff(firm.interval())[0] < np.diff(flat.interval())[0]
        assert firm.log_bf10 == pytest.approx(flat.log_bf10)

    @pytest.mark.parametrize("old", ["conventional", "generous", 0.707])
    def test_old_prior_arguments_point_to_bf_prior(self, old):
        with pytest.raises(ValueError, match="bf_prior="):
            bp.compare_means([1.0, 2, 3, 4], [2.0, 3, 4, 6], prior=old)

    def test_sensitivity_varies_a_prior_that_reaches_the_interval(self):
        rng = np.random.default_rng(8)
        x, y = rng.normal(0, 1, 15), rng.normal(0.6, 1, 15)
        res = bp.compare_means(x, y)
        sens = res.sensitivity()
        assert any("skeptical, Normal(0," in p for p in sens.index)
        prior_rows = sens[sens["varied"] == "prior"]
        bf_rows = sens[sens["varied"] == "bf_prior"]
        # Varying prior= leaves the Bayes factor alone; varying bf_prior=
        # moves it and leaves the interval alone.
        assert prior_rows["bf10"].nunique() == 1
        assert bf_rows["bf10"].nunique() == len(bp.priors.EFFECT_SENSITIVITY_LADDER)
        assert bf_rows["interval_low"].nunique() == 1
        assert "Across the bf_prior presets BF10 ranges" in " ".join(
            sens.attrs["notes"]
        )

    def test_informed_prior_matches_brute_force_integration(self):
        # The posterior under a normal prior, against direct quadrature of
        # likelihood times prior over (mean, log sd).
        y = np.random.default_rng(6).normal(1, 2, 12)
        res = bp.estimate_mean(y, prior=(0, 0.5), n_draws=400_000, seed=0)
        n, m, s = y.size, y.mean(), y.std(ddof=1)
        mu = np.linspace(-3, 4, 1401)
        sigma = np.exp(np.linspace(np.log(0.3), np.log(30), 1500))
        loglik = -n * np.log(sigma) - ((n - 1) * s**2 + n * (mu[:, None] - m) ** 2) / (
            2 * sigma**2
        )
        weight = np.exp(loglik - loglik.max()).sum(axis=1)
        weight *= np.exp(-0.5 * (mu / 0.5) ** 2)
        cdf = np.cumsum(weight) / weight.sum()
        want = np.interp([0.025, 0.5, 0.975], cdf, mu)
        got = np.quantile(res.draws, [0.025, 0.5, 0.975])
        assert got == pytest.approx(want, abs=0.01)

    def test_wider_prior_weakens_a_small_effect(self):
        narrow = nt.log_bayes_factor_ttest(1.2, 40, 39, scale=0.35)
        wide = nt.log_bayes_factor_ttest(1.2, 40, 39, scale=1.5)
        assert narrow > wide

    def test_larger_t_gives_stronger_evidence(self):
        weak = nt.log_bayes_factor_ttest(0.5, 30, 29)
        strong = nt.log_bayes_factor_ttest(3.5, 30, 29)
        assert strong > weak

    def test_sign_of_t_does_not_matter(self):
        assert nt.log_bayes_factor_ttest(2.0, 30, 29) == pytest.approx(
            nt.log_bayes_factor_ttest(-2.0, 30, 29)
        )

    @pytest.mark.parametrize(
        ("t", "n_eff", "df"), [(0.0, 20, 19), (10.0, 20, 19), (2.0, 1000, 999)]
    )
    def test_extremes_stay_finite(self, t, n_eff, df):
        assert np.isfinite(nt.log_bayes_factor_ttest(t, n_eff, df))

    @pytest.mark.parametrize(
        ("t", "df"),
        [(217.03, 7868), (50.0, 500), (500.0, 100_000), (1e4, 1000)],
    )
    def test_huge_t_does_not_overflow(self, t, df):
        # exp(log_alt - log_null) leaves float64 range well before this. These
        # are not exotic inputs: testing a mean against a reference far from
        # the data does it immediately, which is what bp.estimate_mean() does by default
        # on any variable that is not centered near zero.
        value = nt.log_bayes_factor_ttest(t, n_effective=df + 1, df=df)
        assert np.isfinite(value)
        assert value > 0

    def test_a_mean_far_from_the_reference_still_works(self):
        # Floor areas in the thousands, against the default reference of 0.
        pytest.importorskip("pandas")
        sqft = bp.datasets.load_parcels()["sqft"]
        res = bp.estimate_mean(sqft)
        assert np.isfinite(res.log_bf10)
        assert np.isfinite(res.interval()).all()

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"t": 2.0, "n_effective": 20, "df": 0}, "df must be positive"),
            ({"t": 2.0, "n_effective": 0, "df": 19}, "n_effective must be"),
            ({"t": 2.0, "n_effective": 20, "df": 19, "scale": 0}, "scale must"),
        ],
    )
    def test_invalid_arguments_rejected(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            nt.log_bayes_factor_ttest(**kwargs)


@pytest.mark.validation
class TestAgainstPingouin:
    """Cross-check the JZS integral against an independent implementation."""

    @pytest.mark.parametrize(
        ("t", "n"), [(2.0, 20), (0.5, 30), (3.5, 15), (1.0, 100), (2.5, 200)]
    )
    def test_one_sample(self, t, n):
        pg = pytest.importorskip("pingouin")
        mine = np.exp(nt.log_bayes_factor_ttest(t, n_effective=n, df=n - 1))
        assert mine == pytest.approx(
            float(pg.bayesfactor_ttest(t, n, paired=True)), rel=1e-6
        )

    @pytest.mark.parametrize(
        ("t", "n1", "n2"), [(2.0, 20, 25), (0.8, 50, 45), (3.0, 12, 15)]
    )
    def test_two_sample(self, t, n1, n2):
        pg = pytest.importorskip("pingouin")
        mine = np.exp(
            nt.log_bayes_factor_ttest(
                t, n_effective=n1 * n2 / (n1 + n2), df=n1 + n2 - 2
            )
        )
        assert mine == pytest.approx(float(pg.bayesfactor_ttest(t, n1, n2)), rel=1e-6)

    @pytest.mark.parametrize("scale", [0.5, 0.707, 1.0, 1.4])
    def test_prior_scale(self, scale):
        pg = pytest.importorskip("pingouin")
        mine = np.exp(nt.log_bayes_factor_ttest(2.2, 40, 39, scale=scale))
        assert mine == pytest.approx(
            float(pg.bayesfactor_ttest(2.2, 40, paired=True, r=scale)), rel=1e-6
        )


class TestFrequentistTwins:
    def test_one_sample_matches_scipy(self):
        rng = np.random.default_rng(9)
        x = rng.normal(3, 2, 40)
        twin = bp.frequentist.one_mean(x, mu0=2.5)
        expected = stats.ttest_1samp(x, 2.5)
        assert twin.statistic == pytest.approx(expected.statistic)
        assert twin.pvalue == pytest.approx(expected.pvalue)

    def test_welch_matches_scipy(self):
        rng = np.random.default_rng(10)
        a, b = rng.normal(0, 1, 30), rng.normal(0.5, 3, 40)
        twin = bp.frequentist.two_means(a, b, equal_var=False)
        expected = stats.ttest_ind(b, a, equal_var=False)
        assert twin.statistic == pytest.approx(expected.statistic)
        assert twin.pvalue == pytest.approx(expected.pvalue)

    def test_pooled_matches_scipy(self):
        rng = np.random.default_rng(11)
        a, b = rng.normal(0, 1, 30), rng.normal(0.5, 1, 40)
        twin = bp.frequentist.two_means(a, b, equal_var=True)
        expected = stats.ttest_ind(b, a, equal_var=True)
        assert twin.statistic == pytest.approx(expected.statistic)
        assert twin.pvalue == pytest.approx(expected.pvalue)


class TestPaired:
    @pytest.fixture
    def retiming(self):
        before = np.array([41, 55, 38, 62, 47, 51, 36, 58, 44, 49, 53, 40.0])
        after = before - np.array([3, 2, 4, 1, 3, 2, 5, 2, 3, 4, 2, 3.0])
        return before, after

    def test_matches_the_paired_t_test(self, retiming):
        before, after = retiming
        res = bp.compare_means(before, after, paired=True)
        want = stats.ttest_rel(after, before)
        assert res.frequentist.statistic == pytest.approx(want.statistic)
        assert res.frequentist.pvalue == pytest.approx(want.pvalue)
        lo, hi = res.interval(method="eti")
        assert (lo, hi) == pytest.approx(res.frequentist.interval)

    def test_is_a_one_sample_analysis_of_the_differences(self, retiming):
        before, after = retiming
        paired = bp.compare_means(before, after, paired=True)
        direct = bp.estimate_mean(after - before)
        assert paired.interval() == pytest.approx(direct.interval())
        assert paired.bayes_factor().log_bf10 == pytest.approx(
            direct.bayes_factor().log_bf10
        )

    def test_pairing_note_reports_the_gain(self, retiming):
        res = bp.compare_means(*retiming, paired=True)
        assert any("Pairing narrows" in note for note in res.notes)
        assert bp.compare_means(*retiming).interval()[1] > res.interval()[1]

    def test_incomplete_pairs_are_dropped_together(self, retiming):
        before, after = retiming
        with_gap = np.append(before, np.nan), np.append(after, 30.0)
        assert bp.compare_means(*with_gap, paired=True).interval() == pytest.approx(
            bp.compare_means(before, after, paired=True).interval()
        )

    def test_mismatched_lengths_are_rejected(self):
        with pytest.raises(ValueError, match="one y for every x"):
            bp.compare_means([1, 2, 3], [1, 2], paired=True)

    def test_equal_var_with_paired_is_rejected(self, retiming):
        with pytest.raises(ValueError, match="does not apply to paired"):
            bp.compare_means(*retiming, paired=True, equal_var=True)

    def test_sensitivity_refits_the_paired_model(self, retiming):
        sens = bp.compare_means(*retiming, paired=True).sensitivity()
        assert "within-pair" in sens.attrs["quantity"]


@pytest.fixture(scope="module")
def prices():
    rng = np.random.default_rng(3)
    return rng.lognormal(12.5, 0.6, 80), rng.lognormal(12.8, 0.7, 70)


class TestLogScale:
    def test_ratio_matches_the_log_scale_welch_interval(self, prices):
        res = bp.compare_means(*prices, log=True)
        lo, hi = res.interval(method="eti")
        flo, fhi = res.frequentist.interval
        assert lo == pytest.approx(flo, rel=0.01)
        assert hi == pytest.approx(fhi, rel=0.01)
        assert res.direction_reference == 1.0
        assert res.point() > 1

    def test_mean_on_the_log_scale_is_the_geometric_mean(self, prices):
        a, _ = prices
        res = bp.estimate_mean(a, threshold=250_000, log=True)
        assert res.point() == pytest.approx(np.exp(np.log(a).mean()), rel=0.01)

    def test_nonpositive_values_are_rejected(self):
        with pytest.raises(ValueError, match="requires positive values"):
            bp.compare_means([1, 2, 0], [3, 4, 5], log=True)
        with pytest.raises(ValueError, match="threshold must be positive"):
            bp.estimate_mean([1, 2, 3], threshold=0, log=True)
        with pytest.raises(ValueError, match="requires threshold="):
            bp.estimate_mean([1, 2, 3], log=True)


class TestForecast:
    def test_forecast_equals_the_textbook_prediction_interval(self):
        rng = np.random.default_rng(5)
        x = rng.normal(30, 8, 25)
        forecast = bp.estimate_mean(x).predict()
        assert forecast.interval() == pytest.approx(forecast.frequentist_interval)
        n, m, s = x.size, x.mean(), x.std(ddof=1)
        half = stats.t.ppf(0.975, n - 1) * s * np.sqrt(1 + 1 / n)
        assert forecast.interval() == pytest.approx((m - half, m + half))

    def test_log_forecast_is_back_transformed_exactly(self):
        rng = np.random.default_rng(6)
        x = rng.lognormal(3, 0.5, 30)
        forecast = bp.estimate_mean(x, threshold=20, log=True).predict()
        lo, hi = forecast.interval()
        logged = bp.estimate_mean(np.log(x)).predict().interval()
        assert (lo, hi) == pytest.approx(tuple(np.exp(logged)))
        assert forecast.probability(">", hi) == pytest.approx(0.025)


class TestBayesFactorNote:
    def test_note_names_the_prior_scale(self):
        res = bp.estimate_mean(
            [1.0, 2.0, 3.0, 4.0, 5.5], threshold=2, bf_prior="modest"
        )
        note = res.bayes_factor().attrs["notes"][-1]
        assert "Cauchy(0.5)" in note
        assert "bf_prior=." not in note


class TestComparisonThreshold:
    """A threshold on a difference shifts the data, so every number moves."""

    rng = np.random.default_rng(11)
    a = rng.normal(30, 8, 40)
    b = rng.normal(36, 9, 45)

    def test_default_is_no_difference(self):
        res = bp.compare_means(self.a, self.b, seed=3)
        assert res.direction_reference == 0.0
        assert res.probability() == res.probability(">", 0)

    def test_threshold_shifts_the_twin_and_the_bayes_factor(self):
        shifted = bp.compare_means(self.a, self.b, threshold=4.0, seed=3)
        moved = bp.compare_means(self.a, self.b - 4.0, seed=3)
        assert shifted.frequentist.statistic == pytest.approx(
            moved.frequentist.statistic
        )
        assert shifted.frequentist.pvalue == pytest.approx(moved.frequentist.pvalue)
        assert shifted.log_bf10 == pytest.approx(moved.log_bf10)
        t = stats.ttest_ind(self.b - 4.0, self.a, equal_var=False)
        assert shifted.frequentist.pvalue == pytest.approx(t.pvalue)

    def test_threshold_moves_the_reported_probability(self):
        res = bp.compare_means(self.a, self.b, threshold=4.0, seed=3)
        assert res.probability() == pytest.approx(float((res.draws > 4.0).mean()))
        assert "difference = 4" in res.bf_caveat

    def test_paired_threshold(self):
        before = self.a[:30]
        after = before + 2.5 + np.random.default_rng(2).normal(0, 1, 30)
        res = bp.compare_means(before, after, paired=True, threshold=2.0)
        t = stats.ttest_1samp(after - before, 2.0)
        assert res.frequentist.pvalue == pytest.approx(t.pvalue)

    def test_log_threshold_is_a_ratio(self):
        res = bp.compare_means(self.a, self.b, log=True, threshold=1.1, seed=3)
        assert res.direction_reference == 1.1
        t = stats.ttest_ind(
            np.log(self.b) - np.log(1.1), np.log(self.a), equal_var=False
        )
        assert res.frequentist.pvalue == pytest.approx(t.pvalue)
        with pytest.raises(ValueError, match="must be positive"):
            bp.compare_means(self.a, self.b, log=True, threshold=0)
