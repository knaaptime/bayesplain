"""Tests for the sample-size functions."""

import numpy as np
import pytest

import bayesplain as bp


def flat(report) -> str:
    """Collapse whitespace, so prose assertions survive line wrapping."""
    return " ".join(str(report).split())


class TestPrecisionPlanning:
    def test_the_returned_n_actually_meets_the_target(self):
        plan = bp.precision_planning_proportion(0.10, 0.15)
        post = bp.core.beta_binomial.posterior(
            round(plan.required_n * 0.15), plan.required_n
        )
        assert post.ppf(0.975) - post.ppf(0.025) <= 0.10

    def test_one_fewer_observation_would_not(self):
        plan = bp.precision_planning_proportion(0.10, 0.15)
        post = bp.core.beta_binomial.posterior(
            round((plan.required_n - 1) * 0.15), plan.required_n - 1
        )
        assert post.ppf(0.975) - post.ppf(0.025) > 0.10

    def test_a_narrower_target_needs_more_data(self):
        wide = bp.precision_planning_proportion(0.10, 0.3)
        narrow = bp.precision_planning_proportion(0.05, 0.3)
        assert narrow.required_n > 3 * wide.required_n

    def test_rates_near_the_middle_are_hardest(self):
        middle = bp.precision_planning_proportion(0.05, 0.5)
        edge = bp.precision_planning_proportion(0.05, 0.05)
        assert middle.required_n > edge.required_n

    @pytest.mark.pedagogy
    def test_agreement_beats_strength(self):
        # The lesson: what helps is a prior that agrees with what you find,
        # not merely a confident one. An equally firm prior in the wrong place
        # costs you data.
        flat = bp.precision_planning_proportion(0.10, 0.15, prior="uninformed")
        agrees = bp.precision_planning_proportion(
            0.10, 0.15, prior=bp.priors.from_previous_study(15, 100)
        )
        disagrees = bp.precision_planning_proportion(0.10, 0.15, prior="skeptical")
        assert agrees.required_n < flat.required_n
        assert disagrees.required_n > flat.required_n

    def test_summary_renders_and_fits(self):
        plan = bp.precision_planning_proportion(0.08, 0.2)
        for line in str(plan.summary()).splitlines():
            assert len(line) <= 78, f"too wide ({len(line)}): {line!r}"

    def test_impossible_target_is_rejected_with_a_reason(self):
        with pytest.raises(ValueError, match="needs more than"):
            bp.precision_planning_proportion(0.0005, 0.5, max_n=5000)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"target_width": 0}, "between 0 and 1"),
            ({"target_width": 1.5}, "between 0 and 1"),
            ({"target_width": 0.1, "expected_rate": 1.5}, "between 0 and 1"),
        ],
    )
    def test_invalid_inputs_rejected(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            bp.precision_planning_proportion(**kwargs)


class TestPlots:
    def test_every_teaching_object_can_draw_itself(self):
        pytest.importorskip("matplotlib")
        import matplotlib

        matplotlib.use("Agg")

        candidates = [0.1, 0.2, 0.3, 0.4]
        post = bp.estimate_on_grid(
            candidates, bp.binomial_likelihood(7, 20, candidates)
        )
        assert post.plot_grid() is not None
        rng = np.random.default_rng(0)
        run = bp.estimate_proportion(rng.binomial(1, 0.4, 100), step=10)
        assert run.plot_sequence() is not None


class TestPrecisionPlanningMean:
    def test_required_n_actually_delivers_the_width(self):
        plan = bp.precision_planning_mean(target_width=4, sd=12)
        rng = np.random.default_rng(0)
        for n, ok in ((plan.required_n, True), (plan.required_n - 1, False)):
            x = rng.normal(size=n)
            x = (x - x.mean()) / x.std(ddof=1) * 12  # sd exactly as planned
            lo, hi = bp.estimate_mean(x).interval(method="eti")
            assert (hi - lo <= 4) is ok

    def test_two_groups_need_roughly_twice_as_many_each(self):
        one = bp.precision_planning_mean(4, 12).required_n
        two = bp.precision_planning_mean(4, 12, groups=2).required_n
        assert 1.9 * one < two < 2.1 * one

    def test_width_scales_with_the_square_of_the_sd(self):
        base = bp.precision_planning_mean(4, 12).required_n
        doubled = bp.precision_planning_mean(4, 24).required_n
        assert doubled == pytest.approx(4 * base, rel=0.03)

    def test_summary_talks_about_the_assumed_sd(self):
        text = flat(bp.precision_planning_mean(4, 12, unit="minutes").summary())
        assert "standard deviation of 12 minutes" in text
        assert "in each group" not in text
        text2 = flat(bp.precision_planning_mean(4, 12, groups=2).summary())
        assert "in each group" in text2

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"target_width": 0, "sd": 1}, "target_width"),
            ({"target_width": 1, "sd": -1}, "sd must be"),
            ({"target_width": 1, "sd": 1, "groups": 3}, "groups must be"),
        ],
    )
    def test_bad_inputs(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            bp.precision_planning_mean(**kwargs)

    def test_rate_plans_still_read_as_before(self):
        text = flat(bp.precision_planning_proportion(0.10, 0.15).summary())
        assert "assuming the true rate is near 15%" in text
