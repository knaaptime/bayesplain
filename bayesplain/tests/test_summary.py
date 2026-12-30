"""The research summary: its text layout, its HTML, and its data frames."""

import numpy as np
import pytest

import bayesplain as bp
from bayesplain._summary import Summary

pd = pytest.importorskip("pandas")


def _summary(**kwargs):
    defaults = dict(
        title="example",
        info=[("Quantity", "a share"), ("Observations", "220")],
        rows=[
            (
                "posterior",
                {"estimate": 0.1566, "sd": 0.0244, "lower": 0.111, "upper": 0.206},
            ),
            (
                "frequentist",
                {"estimate": 0.1545, "statistic": -10.25, "p_value": 1e-26},
            ),
        ],
    )
    defaults.update(kwargs)
    return Summary(**defaults)


def test_text_is_laid_out_like_statsmodels():
    lines = _summary().as_text().splitlines()
    assert lines[0].strip() == "example"
    assert lines[1] == "=" * 82
    header = next(line for line in lines if "estimate" in line)
    assert header.split()[2:4] == ["lower", "upper"]
    assert "[0.025" not in "".join(lines)
    assert all(len(line) <= 82 for line in lines)
    assert str(_summary()) == repr(_summary()) == _summary().text


def test_frame_is_unrounded_and_carries_the_header():
    frame = _summary().to_frame()
    assert list(frame.columns) == [*Summary.COLUMNS, "log_bf10"]
    assert frame.loc["posterior", "estimate"] == 0.1566
    assert np.isnan(frame.loc["posterior", "p_value"])
    assert frame.attrs["info"] == {"Quantity": "a share", "Observations": "220"}
    info, table = _summary().tables
    assert info.loc["Observations", "value"] == "220"
    assert table.equals(frame)


def test_html_has_a_caption_row_headers_and_notes():
    out = _summary(test="a z-test", notes=["first", "second."])._repr_html_()
    assert out.count("<caption") == 1 and '<th scope="row"' in out
    assert "<li><small>first.</small></li>" in out
    assert "Test: a z-test" in out


def test_notes_are_numbered_and_end_in_a_period():
    text = _summary(notes=["no period", "", "a question?"]).as_text()
    assert "[1] no period." in text and "[2] a question?" in text


def test_long_facts_take_their_own_line_and_order_is_kept():
    info = [
        ("A", "1"),
        ("Quantity", "a description long enough that it cannot share its line"),
        ("B", "2"),
        ("C", "3"),
        ("D", "4"),
    ]
    lines = _summary(info=info).as_text().splitlines()[2:6]
    assert lines[0].startswith("A:") and lines[0].rstrip().endswith("1")
    assert lines[1].startswith("Quantity:")
    assert lines[2].startswith("B:") and "C:" in lines[2]
    assert lines[3].startswith("D:")


def test_decimals_follow_the_size_of_the_numbers():
    big = _summary(rows=[("posterior", {"estimate": -9346.9, "lower": -15565.4})])
    assert "-9,347" in big.as_text()
    small = _summary(rows=[("posterior", {"estimate": 0.000123})])
    assert small.decimals == 4
    empty = _summary(rows=[("posterior", {"estimate": 0.0})])
    assert empty.decimals == 3


def test_infinite_and_missing_values_print_plainly():
    row = {"estimate": np.inf, "lower": -np.inf, "upper": None, "p_value": 0.0}
    text = _summary(rows=[("posterior", row)], decimals=2).as_text()
    assert "inf" in text and "-inf" in text and "< 1e-300" in text


def test_long_row_labels_are_shortened():
    text = _summary(rows=[("a label far too long for the column", {"estimate": 1.0})])
    assert "a label far too long…" in text.as_text()


def test_result_summary_is_a_summary():
    res = bp.compare_proportions([34, 51], [220, 240])
    summary = res.summary(level=0.9)
    assert isinstance(summary, bp.Summary)
    frame = summary.to_frame()
    assert frame.attrs["level"] == 0.9
    lo, hi = res.interval(level=0.9)
    assert frame.loc["posterior", "lower"] == pytest.approx(lo * res.display_scale)
    assert frame.loc["frequentist", "p_value"] == res.frequentist.pvalue
    assert "90% highest-density" in summary.text


@pytest.mark.parametrize("pad", range(50, 78))
def test_wrapping_keeps_hyphenated_words_whole(pad):
    """A pasted paragraph must not read "two- sample" wherever a line ends."""
    from bayesplain.result import _wrap

    text = "a" * pad + " Welch's two-sample t-test"
    assert "two-sample t-test" in " ".join(_wrap(text, width=74))
    note = _summary(test=text, notes=[text]).as_text()
    assert " ".join(note.split()).count("two-sample t-test") == 2


def test_interval_header_names_its_kind_in_words():
    # The BARG asks a report to say whether its interval is density-based or
    # quantile-based; the header says so without abbreviations.
    import bayesplain as bp

    res = bp.estimate_proportion(7, 20)
    text = res.summary().as_text()
    assert "95% highest-density" in text
    assert "HDI" not in text
    assert "95% equal-tailed" in res.summary(method="eti").as_text()
