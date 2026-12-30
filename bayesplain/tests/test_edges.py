"""Edge cases and refusals for the priors on estimates and the pooled models."""

import numpy as np
import pytest

import bayesplain as bp
from bayesplain import priors
from bayesplain.core import dirichlet_multinomial as dm
from bayesplain.core import hierarchical, normal_t

COMMUTES = np.array([28, 35, 42, 31, 25, 38, 45, 33, 29, 40.0])


class TestPriorOnTheEstimate:
    @pytest.mark.parametrize("spec", ["reference", "flat", " Reference ", None])
    def test_flat_names(self, spec):
        assert priors.resolve_location(spec).flat

    def test_a_normal_prior_object_passes_through(self):
        prior = priors.NormalPrior(30, 5, "survey")
        assert priors.resolve_location(prior) is prior
        assert prior.label == "survey, Normal(30, 5)"
        assert prior.dist().mean() == 30

    @pytest.mark.parametrize(
        ("spec", "match"),
        [
            (priors.EFFECT_SIZE_PRIORS["modest"], "Bayes factor prior"),
            ("skeptical", "unknown prior"),
            ((1, 2, 3), "could not read"),
            (object(), "could not read"),
        ],
    )
    def test_refusals_say_what_to_pass(self, spec, match):
        with pytest.raises(ValueError, match=match):
            priors.resolve_location(spec)

    @pytest.mark.parametrize(("centre", "sd"), [(0, 0), (0, -1), (np.nan, 1)])
    def test_invalid_normal_priors(self, centre, sd):
        with pytest.raises(ValueError, match="normal prior"):
            priors.NormalPrior(centre, sd)

    def test_ladder_without_a_scale_is_just_the_reference(self):
        assert priors.location_ladder(0, 0) == (priors.REFERENCE,)
        assert priors.location_ladder(0, np.nan) == (priors.REFERENCE,)

    def test_mean_sensitivity_is_centred_on_the_reference(self):
        res = bp.estimate_mean(COMMUTES, threshold=30, unit="minutes")
        text = " ".join(str(res.sensitivity()).split())
        assert "skeptical, Normal(30," in text
        assert "reference, flat" in text

    def test_log_scale_prior_is_shown_on_the_original_scale(self):
        res = bp.estimate_mean(
            COMMUTES, threshold=30, log=True, prior=(np.log(30), 0.1)
        )
        assert res.prior.label.endswith("on the log scale")
        assert res.prior.dist().median() == pytest.approx(30)
        assert 30 < res.point() < np.exp(np.log(COMMUTES).mean())
        flat = bp.estimate_mean(COMMUTES, threshold=30, log=True)
        assert flat.prior.label == "reference, flat"
        assert flat.prior.dist() is None

    def test_paired_log_comparison_takes_a_prior(self):
        before = np.array([41, 55, 38, 62, 47, 51, 36, 58, 44, 49.0])
        after = before * np.array(
            [0.9, 0.95, 0.92, 0.97, 0.9, 0.93, 0.88, 0.96, 0.91, 0.94]
        )
        flat = bp.compare_means(before, after, paired=True, log=True)
        firm = bp.compare_means(before, after, paired=True, log=True, prior=(0, 0.01))
        assert flat.point() < firm.point() < 1.0

    def test_informed_draws_refuse_a_zero_spread(self):
        post = normal_t.mean_posterior(10, 0.0, 1.0)
        with pytest.raises(ValueError, match="spread must be positive"):
            normal_t.informed_draws(post.logpdf, 0.0, 0.3, 0.0, 0.0)


class TestPooledModelsRefuseBadInput:
    @pytest.mark.parametrize(
        ("means", "errors", "match"),
        [
            ([1.0, 2.0, 3.0], [1.0, 1.0], "same shape"),
            ([1.0, 2.0], [1.0, 1.0], "at least 3 groups"),
            ([1.0, 2.0, 3.0], [1.0, 0.0, 1.0], "must be positive"),
        ],
    )
    def test_shrink(self, means, errors, match):
        with pytest.raises(ValueError, match=match):
            hierarchical.shrink(means, errors)

    def test_shrink_proportions(self):
        with pytest.raises(ValueError, match="3\\+ groups"):
            hierarchical.shrink_proportions([1, 2], [10, 10])

    def test_between_group_variance_with_one_dominant_group(self):
        # A single group carrying all the weight leaves nothing to estimate.
        assert hierarchical.between_group_variance([1.0, 5.0], [1e-9, 1e9]) >= 0

    @pytest.mark.parametrize(
        ("counts", "shares", "match"),
        [([1, 2, 3], [0.5, 0.5], "same length"), ([1, 2], [1.0, 0.0], "positive")],
    )
    def test_pooled_share_draws(self, counts, shares, match):
        with pytest.raises(ValueError, match=match):
            dm.pooled_share_draws(counts, shares)

    def test_pooled_cell_draws_are_tables_of_probabilities(self):
        draws = dm.pooled_cell_draws([[5, 3, 2], [1, 4, 6]], size=50)
        assert draws.shape == (50, 2, 3)
        assert draws.sum(axis=(1, 2)) == pytest.approx(np.ones(50))


class TestSensitivityVerdicts:
    def test_several_rates_have_no_bayes_factor_to_show(self):
        res = bp.compare_proportions([10, 20, 15], [100, 120, 90])
        assert res.sensitivity()["bf10"].isna().all()
        assert "Bayes factor" not in " ".join(res.sensitivity().attrs["notes"])

    def test_cramers_v_sensitivity_says_the_prior_does_not_reach_it(self):
        table = [[20, 15, 10], [12, 18, 25], [8, 14, 30]]
        text = " ".join(bp.compare_shares(table).sensitivity().attrs["notes"])
        assert "These priors do not enter the interval" in text

    @pytest.mark.parametrize(
        ("res", "center"),
        [
            (
                bp.compare_shares([[20, 15, 10], [12, 18, 25]], bf_prior="gentle"),
                "indep",
            ),
            (
                bp.estimate_shares([10, 20, 30], bf_prior="gentle"),
                "the expected shares",
            ),
        ],
    )
    def test_each_number_is_credited_to_its_own_prior(self, res, center):
        out = res.to_dict()
        assert out["prior"].startswith(f"learned, centered on {center}")
        assert out["bf_prior"] == "gentle, Dirichlet(2)"
        assert "Bayes factor's prior: gentle, Dirichlet(2)" in str(res.explain())
        research = " ".join(str(res.summary()).split())
        assert "BF prior: gentle, Dirichlet(2)" in research

    def test_several_groups_need_distinct_labels(self):
        with pytest.raises(ValueError, match="distinct"):
            bp.compare_proportions([1, 2, 3], [9, 9, 9], labels=["a", "a", "b"])
        with pytest.raises(ValueError, match="names but there are"):
            bp.compare_proportions([1, 2, 3], [9, 9, 9], labels=["a", "b"])
