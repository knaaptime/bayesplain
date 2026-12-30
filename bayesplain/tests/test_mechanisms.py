"""Tests for the mechanisms the analyses hide: Bayes' rule, the grid, the sequence.

These matter more than their size suggests: every one of them produces a
number that gets written on a board in front of a class, so the properties
asserted here are the ones a lecture would be wrong without.
"""

import numpy as np
import pytest

import bayesplain as bp


def flat(report) -> str:
    """Collapse whitespace, so prose assertions survive line wrapping."""
    return " ".join(str(report).split())


class TestNaturalFrequencies:
    @pytest.fixture
    def grid(self):
        return bp.natural_frequencies(
            base_rate=0.05,
            sensitivity=0.90,
            specificity=0.90,
            n=1000,
            case_label="permits",
            condition_label="a violation",
        )

    def test_every_cell_is_a_whole_number(self, grid):
        assert grid.table.dtype.kind in "iu"
        assert all(float(v).is_integer() for v in grid.table.ravel())

    def test_rows_and_columns_sum_exactly(self, grid):
        assert grid.table.sum() == grid.n
        assert grid.with_condition == grid.true_positives + grid.false_negatives
        assert grid.flagged == grid.true_positives + grid.false_positives

    def test_matches_bayes_rule(self, grid):
        # The whole point: counting and the formula are the same operation.
        assert grid.posterior_given_flag == pytest.approx(
            grid.bayes_rule_check(), abs=0.005
        )

    @pytest.mark.pedagogy
    def test_the_base_rate_lesson_actually_lands(self, grid):
        # 90% accurate both ways, and still wrong about two thirds of the time
        # it fires. If this stops being true the week 3 lecture is wrong.
        assert grid.flagged == 140
        assert grid.posterior_given_flag == pytest.approx(0.321, abs=0.001)
        assert grid.posterior_given_flag < 0.5

    @pytest.mark.pedagogy
    def test_raising_the_base_rate_rescues_the_same_detector(self, grid):
        richer = bp.natural_frequencies(0.16, 0.90, 0.90, 1000)
        assert richer.posterior_given_flag > 0.6
        assert richer.sensitivity == grid.sensitivity
        assert richer.specificity == grid.specificity

    def test_summary_prints_no_probability_in_the_table(self, grid):
        table = str(grid.summary()).split("Of the")[0]
        assert "%" not in table
        assert "0." not in table

    def test_summary_fits_a_terminal(self, grid):
        for line in str(grid.summary()).splitlines():
            assert len(line) <= 78, f"too wide ({len(line)}): {line!r}"

    def test_long_labels_do_not_break_the_layout(self):
        wide = bp.natural_frequencies(
            0.05,
            0.9,
            0.9,
            1000,
            case_label="households",
            condition_label="eligibility for the assistance program",
            flag_label="screened in",
        )
        for line in str(wide.summary()).splitlines():
            assert len(line) <= 78, f"too wide ({len(line)}): {line!r}"

    def test_moral_changes_with_the_numbers(self, grid):
        strong = bp.natural_frequencies(0.5, 0.95, 0.95, 1000)
        assert "more likely than not that the case is fine" in flat(grid.summary())
        assert "strong evidence" in flat(strong.summary())

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            (
                {"base_rate": 0, "sensitivity": 0.9, "specificity": 0.9},
                "between 0 and 1",
            ),
            ({"base_rate": 1.0, "sensitivity": 0.9, "specificity": 0.9}, "below 1"),
            (
                {"base_rate": 90, "sensitivity": 0.9, "specificity": 0.9},
                "between 0 and 1",
            ),
            (
                {"base_rate": 0.1, "sensitivity": 1.5, "specificity": 0.9},
                "between 0 and 1",
            ),
            (
                {"base_rate": 0.1, "sensitivity": 0.9, "specificity": 0},
                "between 0 and 1",
            ),
        ],
    )
    def test_invalid_inputs_rejected(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            bp.natural_frequencies(**kwargs)

    def test_tiny_n_rejected(self):
        with pytest.raises(ValueError, match="at least 100"):
            bp.natural_frequencies(0.1, 0.9, 0.9, n=10)


class TestEstimateOnGrid:
    @pytest.fixture
    def four(self):
        candidates = [0.1, 0.2, 0.3, 0.4]
        return bp.estimate_on_grid(
            candidates, bp.binomial_likelihood(7, 20, candidates), seed=1
        )

    def test_discrete_posterior_sums_to_one(self, four):
        assert four.posterior.posterior.sum() == pytest.approx(1.0)

    def test_posterior_is_prior_times_likelihood_normalised(self, four):
        expected = four.grid_prior * four.likelihood
        assert np.allclose(four.posterior.posterior, expected / expected.sum())

    def test_flat_prior_leaves_the_likelihood_shape_alone(self, four):
        assert np.allclose(
            np.argsort(four.posterior.posterior), np.argsort(four.likelihood)
        )

    def test_the_mean_and_interval_are_exact_on_the_grid(self, four):
        assert four.point("mean") == pytest.approx(0.3277738, abs=1e-6)
        assert four.interval(method="eti") == (0.2, 0.4)
        assert four.exact

    def test_it_is_a_result_like_any_other(self, four):
        assert four.analysis == "estimate_on_grid"
        assert 0 < four.probability(">", 0.25) < 1
        assert "estimate_on_grid" in four.summary().text
        assert four.frequentist is None

    def test_prior_is_normalised_even_if_given_unnormalised(self):
        candidates = [0.2, 0.4]
        res = bp.estimate_on_grid(
            candidates, bp.binomial_likelihood(1, 2, candidates), prior=[3, 7]
        )
        assert res.grid_prior.sum() == pytest.approx(1.0)
        assert res.grid_prior[0] == pytest.approx(0.3)

    @pytest.mark.pedagogy
    def test_a_fine_grid_reproduces_the_closed_form(self):
        # The mechanism students run by hand and the one-liner agree.
        fine = np.linspace(0.0005, 0.9995, 2000)
        res = bp.estimate_on_grid(
            fine, bp.binomial_likelihood(7, 20, fine), discrete=False
        )
        exact = bp.estimate_proportion(7, 20)
        assert res.point("mean") == pytest.approx(exact.point("mean"), abs=1e-4)
        lo, hi = res.interval(method="eti")
        elo, ehi = exact.interval(method="eti")
        assert lo == pytest.approx(elo, abs=2e-3)
        assert hi == pytest.approx(ehi, abs=2e-3)
        assert res.interval() == pytest.approx(exact.interval(), abs=2e-3)

    def test_continuous_posterior_integrates_to_one(self):
        fine = np.linspace(0.001, 0.999, 500)
        res = bp.estimate_on_grid(
            fine, bp.binomial_likelihood(3, 10, fine), discrete=False
        )
        assert np.trapezoid(res.posterior.posterior, res.grid) == pytest.approx(
            1.0, abs=1e-6
        )
        assert res.posterior.cdf(0.999) == pytest.approx(1.0)
        assert res.posterior.sf(0.3) == pytest.approx(1 - res.posterior.cdf(0.3))

    def test_informative_prior_pulls_the_posterior(self):
        candidates = np.linspace(0.05, 0.95, 19)
        lik = bp.binomial_likelihood(9, 10, candidates)
        flat_res = bp.estimate_on_grid(candidates, lik)
        low = bp.estimate_on_grid(candidates, lik, prior=np.exp(-8 * candidates))
        assert low.point("mean") < flat_res.point("mean")
        assert "weights on the grid" in low.summary().text

    def test_draws_come_from_the_grid(self, four):
        assert set(np.unique(four.draws)) <= {0.1, 0.2, 0.3, 0.4}
        assert four.posterior.std() > 0
        assert four.posterior.pdf(0.3) > four.posterior.pdf(0.1)

    def test_table_shows_the_normalising_constant(self, four):
        assert "divided by its own total" in flat(four.table())

    def test_table_summarises_a_fine_grid_rather_than_dumping_it(self):
        fine = np.linspace(0.01, 0.99, 500)
        res = bp.estimate_on_grid(fine, bp.binomial_likelihood(5, 10, fine))
        assert len(str(res.table()).splitlines()) < 40
        assert "grid points in all" in flat(res.table())

    def test_plot_grid_draws_three_curves(self, four):
        matplotlib = pytest.importorskip("matplotlib")
        matplotlib.use("Agg")
        assert len(four.plot_grid().lines) == 3

    @pytest.mark.parametrize(
        ("grid", "likelihood", "match"),
        [
            ([0.5], [1.0], "at least 2"),
            ([0.5, 0.2], [1.0, 1.0], "strictly increasing"),
            ([0.2, 0.5], [1.0], "line up one to one"),
            ([0.2, 0.5], [-1.0, 1.0], "cannot be negative"),
            ([0.2, 0.5], [0.0, 0.0], "zero everywhere"),
        ],
    )
    def test_invalid_inputs_rejected(self, grid, likelihood, match):
        with pytest.raises(ValueError, match=match):
            bp.estimate_on_grid(grid, likelihood)

    def test_a_prior_with_no_weight_is_rejected(self):
        with pytest.raises(ValueError, match="positive weight"):
            bp.estimate_on_grid([0.2, 0.5], [1.0, 1.0], prior=[0, 0])

    def test_binomial_likelihood_rejects_rates_outside_the_unit_interval(self):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            bp.binomial_likelihood(2, 5, [0.5, 1.5])


class TestSequence:
    @pytest.fixture
    def run(self):
        rng = np.random.default_rng(0)
        return bp.estimate_proportion(rng.binomial(1, 0.3, 200), step=20).sequence()

    def test_one_row_per_chunk(self, run):
        assert len(run) == 10
        assert run.index[-1] == 200

    def test_interval_narrows_in_the_long_run(self, run):
        assert run["width"].iloc[-1] < run["width"].iloc[0] / 2

    def test_the_last_step_is_the_whole_estimate(self):
        outcomes = np.random.default_rng(1).binomial(1, 0.3, 60)
        res = bp.estimate_proportion(outcomes, step=20)
        assert res.sequence()["estimate"].iloc[-1] == pytest.approx(res.point("mean"))

    @pytest.mark.pedagogy
    def test_precision_improves_like_the_square_root(self, run):
        # Quadruple the data, halve the width: the claim the table makes.
        assert run["width"].loc[160] == pytest.approx(
            run["width"].loc[40] / 2, rel=0.25
        )

    def test_a_ragged_tail_still_gets_a_row(self):
        run = bp.estimate_proportion([1, 0] * 11, step=10).sequence()
        assert run.index.tolist() == [10, 20, 22]

    def test_booleans_are_accepted(self):
        df = bp.datasets.load_collisions()
        res = bp.estimate_proportion(df.alcohol_involved.head(100), step=25)
        assert len(res.sequence()) == 4

    def test_prior_shifts_the_early_estimates_most(self):
        outcomes = [1] * 5 + [0] * 5
        flat_run = bp.estimate_proportion(outcomes, step=5).sequence()
        firm = bp.estimate_proportion(outcomes, step=5, prior="skeptical").sequence()
        assert abs(firm["estimate"].iloc[0] - 0.5) < abs(
            flat_run["estimate"].iloc[0] - 0.5
        )

    def test_plot_sequence_draws(self):
        matplotlib = pytest.importorskip("matplotlib")
        matplotlib.use("Agg")
        assert bp.estimate_proportion([1, 0, 0] * 10, step=5).plot_sequence()

    def test_step_needs_ordered_outcomes(self):
        with pytest.raises(ValueError, match="in the order observed"):
            bp.estimate_proportion(30, 100, step=10)

    def test_bad_step_rejected(self):
        with pytest.raises(ValueError, match="step must be at least 1"):
            bp.estimate_proportion([0, 1, 0, 1], step=0)


class TestText:
    def test_sentence_and_translate_are_result_methods(self):
        res = bp.estimate_proportion(62, 100)
        assert res.sentence().startswith("The best estimate of the rate")
        assert "What the posterior says" in str(res.translate())
