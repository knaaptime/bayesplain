"""Tests for the conveniences: data frames, missing values, plots, intervals."""

import numpy as np
import pytest
from scipy import stats

import bayesplain as bp
from bayesplain.core import intervals

pd = pytest.importorskip("pandas")


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(11)
    n = 90
    return pd.DataFrame(
        {
            "district": np.repeat(["North", "South", "East"], n // 3),
            "rent": rng.normal(1500, 200, n),
            "income": rng.normal(60, 12, n),
            "renter": rng.integers(0, 2, n).astype(bool),
        }
    )


class TestDataFrames:
    def test_mean_reads_a_column_and_labels_itself(self, frame):
        res = bp.estimate_mean("rent", data=frame)
        assert "rent" in res.quantity
        assert res.point() == pytest.approx(bp.estimate_mean(frame.rent).point())

    def test_compare_means_long_format(self, frame):
        res = bp.compare_means("rent", by="renter", data=frame)
        assert res.lower_label == "renter=False"
        assert res.higher_label == "renter=True"
        want = bp.compare_means(
            frame.rent[~frame.renter], frame.rent[frame.renter]
        ).point()
        assert res.point() == pytest.approx(want)

    def test_compare_means_wide_format(self, frame):
        res = bp.compare_means("rent", "income", data=frame, paired=True)
        assert "income − rent" in res.quantity

    def test_correlation_and_regression_take_names(self, frame):
        assert bp.estimate_correlation("income", "rent", data=frame).quantity == (
            "correlation between income and rent"
        )
        assert (
            "rent per unit of income"
            in bp.estimate_regression("rent", "income", data=frame).quantity
        )

    def test_compare_groups_with_named_columns(self, frame):
        res = bp.compare_means("rent", by="district", data=frame)
        assert res.group_names == ["East", "North", "South"]

    def test_explicit_labels_win(self, frame):
        res = bp.estimate_correlation("income", "rent", data=frame, labels=["a", "b"])
        assert res.quantity == "correlation between a and b"

    @pytest.mark.parametrize(
        "call, match",
        [
            (lambda f: bp.estimate_mean("nope", data=f), "no column named 'nope'"),
            (lambda f: bp.estimate_mean("rent"), "no data= was given"),
            (lambda f: bp.estimate_mean(f.rent, data=f), "should be a column name"),
            (
                lambda f: bp.compare_means("rent", "income", by="renter", data=f),
                "either y or by",
            ),
            (
                lambda f: bp.compare_means("rent", by="renter", data=f, paired=True),
                "side by side",
            ),
            (lambda f: bp.compare_means("rent", data=f), "needs a second sample"),
            (lambda f: bp.compare_means(f, by="district"), "no data= was given"),
            (
                lambda f: bp.compare_means(f.rent, by=f.district, data=f),
                "should be a column name",
            ),
            (lambda f: bp.compare_means("rent", by="district"), "no data= was given"),
        ],
    )
    def test_mistakes_are_explained(self, frame, call, match):
        with pytest.raises(ValueError, match=match):
            call(frame)


class TestMissingValues:
    def test_each_analysis_says_what_it_dropped(self):
        nan = np.nan
        cases = [
            (bp.estimate_mean([1, 2, nan, 4, 5]), "1 missing value was dropped"),
            (
                bp.compare_means([1, 2, nan, 4], [3, 4, 5, nan, nan]),
                "3 missing values were dropped",
            ),
            (
                bp.compare_means([1, 2, nan, 4, 6], [3, 5, 5, 6, nan], paired=True),
                "2 incomplete pairs were dropped",
            ),
            (
                bp.estimate_correlation([1, 2, nan, 4, 5, 6], [2, 1, 3, 5, 4, 7]),
                "1 incomplete pair was dropped",
            ),
            (
                bp.estimate_regression([2, 1, 3, 5, 4, 7], [1, 2, nan, 4, 5, 6]),
                "1 incomplete row was dropped",
            ),
            (
                bp.compare_means({"a": [1, 2, nan, 3], "b": [3, 4, 5], "c": [5, 6]}),
                "1 missing value was dropped",
            ),
        ]
        for res, phrase in cases:
            assert any(phrase in note for note in res.notes), phrase

    def test_complete_data_get_no_note(self):
        assert not any(
            "dropped" in note for note in bp.estimate_mean([1, 2, 3, 4]).notes
        )


class TestExactIntervals:
    def test_zero_successes_start_at_exactly_zero(self):
        assert bp.estimate_proportion(0, 20).interval()[0] == 0.0
        assert bp.estimate_proportion(20, 20).interval()[1] == 1.0

    @pytest.mark.parametrize(
        "dist",
        [
            stats.beta(35, 187),
            stats.t(9, 34.6, 2.4),
            stats.gamma(14.5, scale=0.25),
            stats.betaprime(9.5, 31.5, scale=2.0),
        ],
    )
    def test_analytic_hdi_matches_a_large_sample(self, dist):
        exact = intervals.hdi_from_dist(dist)
        sampled = intervals.hdi_from_draws(
            dist.rvs(2_000_000, random_state=np.random.default_rng(0))
        )
        assert exact == pytest.approx(sampled, rel=0.01)
        assert dist.cdf(exact[1]) - dist.cdf(exact[0]) == pytest.approx(0.95)

    def test_exact_results_have_deterministic_hdis(self):
        a = bp.estimate_proportion(34, 220, seed=1).interval()
        b = bp.estimate_proportion(34, 220, seed=2).interval()
        assert a == b

    def test_summary_names_the_median(self):
        assert "posterior median" in str(bp.estimate_proportion(34, 220).summary())
        assert "best estimate (median)" in str(
            bp.estimate_proportion(34, 220).explain()
        )


def _every_result():
    rng = np.random.default_rng(3)
    x, y = rng.normal(30, 8, 40), rng.normal(33, 9, 40)
    groups = {"a": rng.normal(10, 2, 20), "b": rng.normal(11, 2, 25), "c": x[:15]}
    return {
        "proportion": bp.estimate_proportion(34, 220),
        "compare_proportions": bp.compare_proportions([34, 51], [220, 240]),
        "several_proportions": bp.compare_proportions([3, 9, 20], [40, 50, 60]),
        "rate": bp.estimate_rate(14, 4, threshold=2.0, prior=(2, 1)),
        "compare_rates": bp.compare_rates([31, 9], [4, 2]),
        "compare_shares": bp.compare_shares([[20, 10], [8, 22]]),
        "estimate_shares": bp.estimate_shares([10, 14, 21]),
        "mean": bp.estimate_mean(x),
        "log_mean": bp.estimate_mean(np.abs(x), threshold=20, log=True),
        "compare_means": bp.compare_means(x, y),
        "paired": bp.compare_means(x, y, paired=True),
        "log_ratio": bp.compare_means(np.abs(x), np.abs(y), log=True),
        "estimate_correlation": bp.estimate_correlation(x, y),
        "estimate_regression": bp.estimate_regression(y, x),
        "compare_groups": bp.compare_means(groups, pool=True),
    }


_PLOTS = (
    "plot",
    "plot_posteriors",
    "plot_prior",
    "plot_check",
    "plot_components",
    "plot_forest",
    "plot_pairwise",
    "plot_shares",
    "plot_scatter",
    "plot_line",
)


@pytest.mark.parametrize("name, result", list(_every_result().items()))
def test_every_plot_draws_or_says_why_not(name, result):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    drawn = []
    for method in _PLOTS:
        try:
            ax = getattr(result, method)()
        except (ValueError, NotImplementedError) as err:
            assert str(err).count(". ") == 0, (name, method, str(err))
        else:
            assert ax is not None, (name, method)
            drawn.append(method)
        plt.close("all")
    assert {"plot", "plot_posteriors"} <= set(drawn), name
    # A threshold shades the tail, on either side of the mass.
    lo, hi = result.interval()
    result.plot(threshold=lo)
    result.plot(threshold=hi)
    plt.close("all")


@pytest.fixture
def teaching():
    """Switch to the teaching style for one test, then back."""
    bp.set_style("teaching")
    try:
        yield
    finally:
        bp.set_style("research")


class TestStyle:
    def test_research_is_the_default(self):
        assert bp.get_style() == "research"

    def test_unknown_style_is_refused(self):
        with pytest.raises(ValueError, match="research"):
            bp.set_style("lab")
        assert bp.get_style() == "research"

    @pytest.mark.parametrize("name, result", list(_every_result().items()))
    def test_teaching_summary_is_explain(self, name, result, teaching):
        # The course's printed output depends on this: under the teaching
        # style, summary() prints exactly what it printed before 0.4.0.
        assert result.summary().text == result.explain().text
        assert result._repr_html_() is None

    @pytest.mark.parametrize("name, result", list(_every_result().items()))
    def test_research_summary_is_short_and_fits(self, name, result):
        text = result.summary().text
        assert len(text.splitlines()) < len(result.explain().text.splitlines())
        assert "Read:" not in text
        for line in text.splitlines():
            assert len(line) <= 82, f"{name}: line too wide: {line!r}"

    @pytest.mark.parametrize("name, result", list(_every_result().items()))
    def test_research_summary_carries_the_twin(self, name, result):
        summary = result.summary()
        text = " ".join(summary.text.split())
        assert "posterior median" in text
        frame = summary.to_frame()
        assert frame.loc["posterior", "estimate"] == pytest.approx(
            result.point() * result.display_scale
        )
        if result.frequentist is not None:
            assert result.frequentist.test in text
            assert frame.loc["frequentist", "p_value"] == result.frequentist.pvalue

    def test_html_is_a_captioned_table(self):
        out = bp.compare_proportions([34, 51], [220, 240])._repr_html_()
        assert out.count("<caption") == 1 and '<th scope="row"' in out

    def test_underflowed_p_value_is_not_printed_as_zero(self):
        x = np.linspace(0, 1, 3000)
        res = bp.estimate_correlation(
            x, x + np.random.default_rng(0).normal(0, 0.01, x.size)
        )
        assert res.frequentist.pvalue == 0
        assert "< 1e-300" in res.summary().text

    def test_forecast_follows_the_style(self, teaching):
        forecast = bp.estimate_proportion(3, 20).predict(n=10)
        assert forecast.summary().text == forecast.explain().text
        bp.set_style("research")
        assert "Read:" not in forecast.summary().text


def test_text_displays_as_itself_and_is_still_a_string():
    res = bp.compare_proportions([34, 51], [220, 240])
    for text in (
        bp.teach.sentence(res),
        res.frequentist.claims(),
        res.frequentist.disclaims(),
        res.frequentist.interval_claims(),
        bp.priors.describe("skeptical"),
        bp.datasets.describe("collisions"),
    ):
        assert isinstance(text, str)
        assert repr(text) == str(text)


@pytest.mark.parametrize("name, result", list(_every_result().items()))
def test_tables_are_data_frames_with_notes(name, result):
    pd = pytest.importorskip("pandas")
    methods = ["effect_size", "sensitivity", "groups", "pairwise", "shares"]
    for method in methods:
        if not hasattr(result, method):
            continue
        try:
            table = getattr(result, method)()
        except NotImplementedError:
            continue
        assert isinstance(table, pd.DataFrame), (name, method)
        assert isinstance(table.attrs.get("notes"), list), (name, method)
        assert len(table) > 0


def test_sensitivity_states_what_changed_in_its_notes():
    frame = bp.compare_proportions([34, 51], [220, 240]).sensitivity()
    assert "verdict" not in frame.attrs
    assert "P(direction) varies by less than 0.05" in frame.attrs["notes"][0]
