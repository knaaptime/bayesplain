"""Data frames in, tables out: the interface research use depends on."""

import numpy as np
import pytest

import bayesplain as bp

pd = pytest.importorskip("pandas")


@pytest.fixture(scope="module")
def crashes():
    return bp.datasets.load_collisions()


@pytest.fixture(scope="module")
def parcels():
    return bp.datasets.load_parcels()


class TestColumnsAndGroups:
    def test_proportion_from_a_column(self, crashes):
        res = bp.estimate_proportion("alcohol_involved", data=crashes)
        counts = bp.estimate_proportion(
            int(crashes.alcohol_involved.sum()), len(crashes)
        )
        assert res.interval() == pytest.approx(counts.interval())

    def test_proportion_from_raw_outcomes_drops_missing(self):
        assert (
            bp.estimate_proportion([True, False, None, True]).quantity
            == "rate (2 of 3)"
        )

    def test_compare_proportions_by_group(self, crashes):
        res = bp.compare_proportions("alcohol_involved", by="county", data=crashes)
        tally = crashes.groupby("county").alcohol_involved.agg(["sum", "size"])
        counts = bp.compare_proportions(tally["sum"], tally["size"])
        assert res.interval() == pytest.approx(counts.interval())
        assert res.higher_label == tally.index[1]

    def test_rates_from_columns(self, crashes):
        res = bp.estimate_rate("killed", threshold=0.01, data=crashes)
        assert res.quantity.startswith("rate of killed")
        two = bp.compare_rates("killed", by="county", data=crashes)
        sums = crashes.groupby("county").killed.agg(["sum", "size"])
        manual = bp.compare_rates(sums["sum"], sums["size"])
        assert two.point() == pytest.approx(manual.point())

    def test_contingency_from_two_columns(self, crashes):
        res = bp.compare_shares("severity", by="road_surface", data=crashes)
        table = pd.crosstab(crashes.road_surface, crashes.severity)
        assert res.frequentist.statistic == pytest.approx(
            bp.compare_shares(table).frequentist.statistic
        )

    def test_categories_from_a_column(self, crashes):
        res = bp.estimate_shares("road_surface", data=crashes)
        assert set(res.shares_table) == set(crashes.road_surface.unique())

    def test_compare_groups_from_columns_and_from_a_mapping_agree(self, parcels):
        columns = bp.compare_means("assessed_value", by="construction", data=parcels)
        mapping = bp.compare_means(
            {k: g.to_numpy() for k, g in parcels.groupby("construction").assessed_value}
        )
        assert columns.interval() == pytest.approx(mapping.interval())

    @pytest.mark.parametrize(
        ("call", "match"),
        [
            (lambda d: bp.estimate_proportion("severity", data=d), "yes/no"),
            (lambda d: bp.estimate_proportion([0, 1, 2]), "other numbers"),
            (lambda d: bp.estimate_proportion(5), "needs n"),
            (lambda d: bp.compare_proportions([1, 2]), "needs n"),
            (
                lambda d: bp.compare_proportions(
                    "pedestrian", n=[1, 2], by="county", data=d
                ),
                "not both",
            ),
            (lambda d: bp.compare_shares("severity", data=d), "by="),
            (lambda d: bp.compare_rates("killed", by="severity", data=d), "two"),
        ],
    )
    def test_refusals(self, crashes, call, match):
        with pytest.raises(ValueError, match=match):
            call(crashes)


class TestTables:
    def test_result_to_frame_is_one_row(self):
        frame = bp.estimate_mean([1.0, 2, 3, 4]).to_frame()
        assert len(frame) == 1
        assert frame.loc[0, "interval_method"] == "hdi"

    def test_pairwise_and_groups_tables(self, parcels):
        res = bp.compare_means(
            "assessed_value", by="construction", data=parcels, pool=True
        )
        pairs = res.pairwise()
        assert len(pairs) == 15
        assert {"difference", "bf10", "probability_first_higher"} <= set(pairs)
        groups = res.groups()
        assert list(groups.index) == res.group_names
        assert "weight" in groups

    def test_rate_pairwise_and_groups_tables(self, crashes):
        res = bp.compare_proportions(
            "pedestrian", by="severity", data=crashes, pool=True
        )
        assert len(res.pairwise(rope=(-0.01, 0.01))) == 10
        assert "Estimates are proportions" in " ".join(res.groups().attrs["notes"])

    def test_sensitivity_and_shares_tables(self, crashes):
        sens = bp.compare_proportions([34, 51], [220, 240]).sensitivity()
        assert (sens["varied"] == "prior").sum() == len(bp.priors.SENSITIVITY_LADDER)
        assert (sens["varied"] == "bf_prior").sum() == len(
            bp.priors.ODDS_RATIO_SENSITIVITY_LADDER
        )
        shares = bp.estimate_shares("road_surface", data=crashes).shares()
        assert {"interval_low", "expected_share", "excludes_expected"} <= set(shares)
        assert shares.index.name == "category"

    def test_tables_print_as_before(self):
        res = bp.compare_means({"a": [1, 2, 3.0], "b": [2, 3, 5.0], "c": [4, 6, 7.0]})
        for table in (res.pairwise(), res.groups()):
            assert isinstance(table, pd.DataFrame)
            assert table.attrs["notes"]


class TestEffectSizes:
    def test_standardized_difference_matches_cohens_d(self):
        rng = np.random.default_rng(3)
        x, y = rng.normal(0, 1, 200), rng.normal(0.5, 1, 200)
        row = bp.compare_means(x, y).effect_size().reset_index().to_dict("records")[0]
        d = (y.mean() - x.mean()) / np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
        assert row["estimate"] == pytest.approx(d, abs=0.02)
        assert row["interval_low"] < d < row["interval_high"]

    def test_two_proportions_report_three_effects(self):
        rows = (
            bp.compare_proportions([34, 51], [220, 240])
            .effect_size()
            .reset_index()
            .to_dict("records")
        )
        assert [r["effect"] for r in rows] == [
            "difference in rate (percentage points)",
            "risk ratio",
            "odds ratio",
        ]
        assert rows[1]["estimate"] == pytest.approx((51 / 240) / (34 / 220), rel=0.05)

    def test_effect_sizes_do_not_change_the_draws(self):
        res = bp.compare_means([1.0, 2, 3, 5, 4], [3.0, 4, 6, 5, 7])
        before = res.draws.copy()
        res.effect_size()
        assert np.array_equal(before, res.draws)

    def test_effect_size_under_an_informed_prior_is_pulled_in(self):
        rng = np.random.default_rng(3)
        x, y = rng.normal(0, 1, 15), rng.normal(0.8, 1, 15)
        flat = (
            bp.compare_means(x, y)
            .effect_size()
            .reset_index()
            .to_dict("records")[0]["estimate"]
        )
        firm = (
            bp.compare_means(x, y, prior=(0, 0.2))
            .effect_size()
            .reset_index()
            .to_dict("records")[0]["estimate"]
        )
        assert abs(firm) < abs(flat)

    @pytest.mark.parametrize(
        "make",
        [
            lambda: bp.estimate_mean([1.0, 2, 3, 4], threshold=1),
            lambda: bp.compare_means([1.0, 2, 3, 4], [2.0, 4, 5, 5], paired=True),
            lambda: bp.estimate_proportion(30, 100, threshold=0.2),
            lambda: bp.estimate_rate(14, 4, threshold=2.0),
            lambda: bp.compare_rates([31, 9], [4, 2]),
            lambda: bp.compare_shares([[20, 10], [8, 22]]),
            lambda: bp.compare_shares([[20, 10, 5], [8, 22, 9]]),
            lambda: bp.estimate_shares([10, 20, 30]),
            lambda: bp.estimate_correlation([1, 2, 3, 4, 5.0], [2, 1, 4, 3, 6.0]),
            lambda: bp.estimate_regression([2, 1, 4, 3, 6.0], [1, 2, 3, 4, 5.0]),
            lambda: bp.compare_estimates([10, 12], moe=[2, 2]),
        ],
    )
    def test_every_effect_size_has_an_interval(self, make):
        for row in make().effect_size().reset_index().to_dict("records"):
            assert row["interval_low"] <= row["estimate"] <= row["interval_high"]

    def test_groups_point_to_pairwise(self):
        res = bp.compare_means({"a": [1, 2, 3.0], "b": [2, 3, 5.0], "c": [4, 6, 7.0]})
        with pytest.raises(NotImplementedError, match="pairwise"):
            res.effect_size()


class TestReport:
    def test_names_version_model_and_numbers(self):
        res = bp.compare_proportions(
            [34, 51], [220, 240], labels=["District A", "District B"]
        )
        text = " ".join(str(res.report()).split())
        assert f"bayesplain {bp.__version__}" in text
        assert "Beta(1, 1) prior on each group's rate" in text
        assert "District B is higher was 0.945" in text
        assert "p = 0.11" in text

    def test_bayes_factor_sentence_names_its_own_prior(self):
        res = bp.compare_means([1.0, 2, 3, 5, 4], [3.0, 4, 6, 5, 7])
        text = " ".join(str(res.report(bayes_factor=True)).split())
        assert "under a Cauchy(0.707) prior" in text
        assert "For comparison, Welch's two-sample t-test" in text

    def test_exact_and_drawn_posteriors_are_described(self):
        # Flattened: a longer version string re-wraps the paragraph.
        exact = " ".join(str(bp.estimate_mean([1.0, 2, 3, 4]).report()).split())
        assert "The posterior is exact" in exact
        drawn = " ".join(
            str(bp.compare_means([1.0, 2, 3], [2.0, 4, 5]).report()).split()
        )
        assert "100,000 independent posterior draws" in drawn

    def test_spreads_are_reported_without_a_direction(self):
        res = bp.compare_means({"a": [1, 2, 3.0], "b": [2, 3, 5.0], "c": [4, 6, 7.0]})
        text = " ".join(str(res.report()).split())
        assert "spread between the highest and lowest group average" in text
        assert "posterior probability that" not in text


class TestCompareEstimates:
    def test_two_estimates_match_the_census_z_test(self):
        res = bp.compare_estimates([61_250, 74_900], moe=[8_420, 9_130])
        se = np.array([8_420, 9_130]) / 1.6448536269514722
        z = (74_900 - 61_250) / np.hypot(*se)
        assert res.frequentist.statistic == pytest.approx(z)
        assert res.exact
        lo, hi = res.interval(method="eti")
        assert (lo, hi) == pytest.approx(res.frequentist.interval)

    def test_level_rescales_the_margins(self):
        ninety = bp.compare_estimates([10, 12], moe=[2, 2])
        ninety_five = bp.compare_estimates([10, 12], moe=[2, 2], level=0.95)
        assert np.diff(ninety_five.interval()) < np.diff(ninety.interval())

    def test_columns_and_pooling(self):
        df = pd.DataFrame(
            {
                "tract": list("ABCDEF"),
                "income": [61250, 74900, 58000, 90000, 66000, 70100],
                "moe": [8420, 9130, 4000, 20000, 7000, 5000],
            }
        )
        res = bp.compare_estimates(
            "income", moe="moe", labels="tract", data=df, pool=True
        )
        weights = dict(zip(res.group_names, res.pooling["weights"], strict=True))
        assert min(weights, key=weights.get) == "D"
        pairs = res.pairwise(only=[("D", "C")])
        assert pairs.loc["D − C", "z_test_p_value"] < 0.05
        assert "n" not in res.groups()

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"estimates": [1, 2]}, "needs moe"),
            ({"estimates": [1, 2], "moe": [1, -555555555]}, "negative"),
            ({"estimates": [1, 2], "moe": [1, 0]}, "zero"),
            ({"estimates": [1, 2], "moe": [1]}, "one margin"),
            ({"estimates": [1], "moe": [1]}, "at least two"),
            ({"estimates": [1, 2], "moe": [1, 1], "labels": ["a", "a"]}, "distinct"),
            ({"estimates": [1, 2], "moe": [1, 1], "pool": True}, "three"),
            ({"estimates": [1, 2], "moe": [1, 1], "level": 90}, "between 0 and 1"),
        ],
    )
    def test_refusals(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            bp.compare_estimates(**kwargs)

    def test_no_bayes_factor_and_no_prior_to_vary(self):
        res = bp.compare_estimates([10, 12], moe=[2, 2])
        with pytest.raises(NotImplementedError, match="no Bayes factor"):
            res.bayes_factor()
        with pytest.raises(NotImplementedError, match="no prior to vary"):
            res.sensitivity()


class TestLessTravelledPaths:
    def test_rate_with_an_exposure_column_drops_missing_rows(self):
        frame = pd.DataFrame({"crashes": [3, 5, np.nan, 4], "years": [1.0, 2, 1, 1]})
        res = bp.estimate_rate("crashes", exposure="years", threshold=2.0, data=frame)
        assert "12 events over an exposure of 4" in res.quantity

    def test_compare_rates_exposure_forms(self):
        frame = pd.DataFrame(
            {"crashes": [3, 5, 4, 9], "years": [1.0, 2, 1, 1], "site": list("aabb")}
        )
        by_column = bp.compare_rates("crashes", exposure="years", by="site", data=frame)
        by_array = bp.compare_rates(
            "crashes", exposure=frame.years.to_numpy(), by="site", data=frame
        )
        assert by_column.point() == pytest.approx(by_array.point())
        rows = bp.compare_rates("crashes", by="site", data=frame)
        assert rows.point() == pytest.approx(bp.compare_rates([8, 13], [2, 2]).point())

    def test_mismatched_lengths_are_refused(self):
        with pytest.raises(ValueError, match="line up"):
            bp.compare_proportions([True, False, True], by=["a", "b"])
        with pytest.raises(ValueError, match="line up"):
            bp.compare_shares(["x", "y", "x"], by=["a", "b"])
        with pytest.raises(ValueError, match="one entry per row"):
            bp.compare_rates([1, 2, 3], by=["a", "b"])
        with pytest.raises(ValueError, match="line up"):
            bp.compare_means([1.0, 2, 3], by=["a", "b"])

    def test_equal_spread_effect_size(self):
        rng = np.random.default_rng(3)
        x, y = rng.normal(0, 1, 200), rng.normal(0.5, 1, 200)
        row = (
            bp.compare_means(x, y, equal_var=True)
            .effect_size()
            .reset_index()
            .to_dict("records")[0]
        )
        assert row["estimate"] == pytest.approx(0.5, abs=0.15)

    def test_effect_size_refuses_a_prior_far_from_the_data(self):
        res = bp.compare_means(
            [1.0, 2, 3, 4, 5], [11.0, 12, 13, 14, 15], prior=(0, 0.01)
        )
        with pytest.raises(ValueError, match="too far|so far"):
            res.effect_size()

    def test_estimates_refuse_bad_labels_and_pairs(self):
        with pytest.raises(ValueError, match="names but there are"):
            bp.compare_estimates([1, 2], moe=[1, 1], labels=["a"])
        res = bp.compare_estimates([1, 2, 3], moe=[1, 1, 1])
        with pytest.raises(ValueError, match="unknown estimate"):
            res.pairwise(only=[("estimate 1", "nowhere")])

    def test_report_names_a_log_scale_prior(self):
        before = np.array([41, 55, 38, 62, 47, 51, 36, 58, 44, 49.0])
        after = before * 0.93
        after[::2] *= 1.02
        res = bp.compare_means(before, after, paired=True, log=True, prior=(0, 0.05))
        text = " ".join(str(res.report()).split())
        assert "logged values" in text
        assert "Normal(0, 0.05) prior on the average within-pair difference" in text

    def test_prior_phrases(self):
        from bayesplain.result import _prior_phrase

        assert _prior_phrase(None) == "no prior"
        assert _prior_phrase(bp.priors.REFERENCE) == "a flat prior"
        res = bp.estimate_mean([3.0, 4, 5, 6], log=True, threshold=4, prior=(1.4, 0.1))
        assert _prior_phrase(res.prior) == "a Normal(1.4, 0.1) prior on the log scale"
