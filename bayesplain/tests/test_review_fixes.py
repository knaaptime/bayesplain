"""What the 2026-12-09 course review found, pinned so it stays fixed."""

import re

import numpy as np
import pytest

import bayesplain as bp
from bayesplain.result import _pct_prob

pd = pytest.importorskip("pandas")


def flat(text):
    return " ".join(str(text).split())


def test_a_moving_interval_is_reported_as_moving():
    tracts = bp.datasets.load_tracts().sample(30, random_state=7)
    sens = bp.estimate_correlation(
        "median_income", "median_rent", data=tracts
    ).sensitivity()
    text = flat(" ".join(sens.attrs["notes"]))
    assert "the lower bound ranges from 0.540 to 0.627" in text
    assert "moves by 0.00" not in text
    assert "hardly budged" not in text


def test_a_steady_interval_still_reads_as_steady():
    sens = bp.compare_proportions([34, 51], [220, 240]).sensitivity()
    assert "P(direction) varies by less than 0.05" in " ".join(sens.attrs["notes"])


@pytest.mark.parametrize(
    "p, shown", [(0.94, "94%"), (0.998, "99.8%"), (0.9999, "99.99%"), (1.0, "100%")]
)
def test_probabilities_are_not_rounded_into_certainty(p, shown):
    assert _pct_prob(p) == shown


def test_a_strong_sentence_does_not_claim_certainty():
    res = bp.compare_proportions([20, 45], [100, 100])
    prob = res.probability_of_direction()
    assert 0.995 < prob < 1.0
    assert "100% probability" not in bp.teach.sentence(res)


def test_pairwise_keeps_long_labels_whole():
    parcels = bp.datasets.load_parcels()
    table = bp.compare_groups("assessed_value", by="construction", data=parcels)
    assert "Shingle Asbestos − Shingle Wood" in table.pairwise().index


def test_owner_occupancy_is_the_owner_share():
    for loader in (bp.datasets.load_tracts, bp.datasets.load_blockgroups):
        share = loader()["pct_owner_occupied"]
        assert 40 < share.mean() < 50
    assert "occupied housing units that are owner-occupied" in str(
        bp.datasets.describe("la_tracts")
    )


def test_good_for_names_current_functions():
    text = str(bp.datasets.describe("la_tracts")) + str(
        bp.datasets.describe("collisions")
    )
    assert not re.search(r"^\s*- (mean|proportion|rate) —", text, re.M)


def test_a_small_v_well_below_the_bar_is_called_small():
    res = bp.compare_shares(np.array([[400, 380, 410], [390, 405, 395]]))
    text = flat(res.explain())
    assert "wholly below" in text
    assert "cannot yet separate" not in text


class TestContingencyBayesFactorPrior:
    TABLE = [[30, 18], [14, 32]]

    def test_prior_moves_the_interval_not_the_bayes_factor(self):
        a = bp.compare_shares(self.TABLE)
        b = bp.compare_shares(self.TABLE, prior="skeptical")
        assert a.log_bf10 == pytest.approx(b.log_bf10)
        assert a.interval() != pytest.approx(b.interval())

    def test_bf_prior_moves_the_bayes_factor_not_the_interval(self):
        a = bp.compare_shares(self.TABLE)
        b = bp.compare_shares(self.TABLE, bf_prior="skeptical")
        assert a.log_bf10 != pytest.approx(b.log_bf10)
        assert a.interval() == pytest.approx(b.interval())

    def test_default_bayes_factor_is_unchanged(self):
        from bayesplain.core import dirichlet_multinomial as dm

        expected = dm.log_bayes_factor_independence(np.array(self.TABLE), 1.0)
        assert bp.compare_shares(self.TABLE).log_bf10 == pytest.approx(expected)

    def test_v_takes_no_prior_and_its_sensitivity_varies_bf_prior(self):
        big = [[20, 15, 10], [12, 18, 25]]
        with pytest.raises(ValueError, match="bf_prior="):
            bp.compare_shares(big, prior="gentle")
        rows = bp.compare_shares(big).sensitivity().reset_index().to_dict("records")
        assert len({round(r["bf10"], 6) for r in rows}) == len(rows)

    def test_note_names_the_bayes_factor_prior(self):
        sens = bp.compare_shares(self.TABLE).sensitivity()
        assert any(
            "Dirichlet(1)" in label
            for label in sens[sens["varied"] == "bf_prior"].index
        )
        text = " ".join(
            bp.compare_shares(self.TABLE).sensitivity(bf_priors=()).attrs["notes"]
        )
        assert "Bayes factor uses bf_prior=" in text and "Dirichlet(1)" in text


class TestCite:
    def test_package_entry_names_the_version_and_doi(self):
        text = str(bp.estimate_proportion(34, 220).cite())
        assert text.startswith("@software{bayesplain,")
        assert bp.__version__ in text and "10.5281/zenodo.22801019" in text
        assert text.count("@") == 1

    @pytest.mark.parametrize(
        "res, keys",
        [
            (
                lambda: bp.compare_shares([[30, 18], [14, 32]]),
                ["gunel1974", "jamil2017"],
            ),
            (
                lambda: bp.compare_proportions([34, 51], [220, 240]),
                ["kass1992", "gronau2021"],
            ),
            (
                lambda: bp.estimate_regression([2, 1, 4, 3, 7], [1, 2, 3, 4, 6]),
                ["liang2008", "rouder2012"],
            ),
            (
                lambda: bp.estimate_mean([1.0, 2, 3, 4], weights=[1, 2, 1, 1]),
                ["rouder2009", "kish1965", "savitsky2016"],
            ),
        ],
    )
    def test_method_entries_follow_the_analysis(self, res, keys):
        text = str(res().cite())
        for key in keys:
            assert "{" + key + "," in text

    def test_entries_match_the_docs_bibliography(self):
        from pathlib import Path

        from bayesplain._citations import REFERENCES

        bib = (
            Path(__file__).parents[2] / "docs" / "source" / "_static" / "references.bib"
        )
        if not bib.exists():
            pytest.skip("the docs are not in this checkout")
        text = bib.read_text()
        for entry in REFERENCES.values():
            assert entry in text


def test_package_ships_its_type_marker():
    from pathlib import Path

    assert (Path(bp.__file__).parent / "py.typed").exists()


def test_a_direction_whose_probability_moves_says_so():
    res = bp.compare_proportions([34, 51], [220, 240])
    text = res._interval_sensitivity_note([0.70, 0.90], [(0.0, 1.0)] * 2)
    assert "P(direction) ranges from 0.700 to 0.900" in text


def test_weighted_tables_need_one_label_per_case():
    with pytest.raises(ValueError, match="one label per case"):
        bp.compare_shares([[3, 4], [5, 6]], weights=[1, 1, 1, 1])
