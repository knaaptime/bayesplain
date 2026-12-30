"""The text results emit follows the register in CONTRIBUTING.md.

Research output reads like statsmodels or scipy: third person, declarative,
one fact per note, no instructions to the reader, no em-dashes. The teaching
text (``explain()``, ``translate()``, ``bp.teach``) is written for students and
is not checked here.
"""

import ast
import re
from pathlib import Path

import numpy as np
import pytest

import bayesplain as bp

PACKAGE = Path(bp.__file__).parent

SECOND_PERSON = re.compile(r"\b[Yy]ou(?:r|rs|'re|'ll|'d|'ve)?\b")
INSTRUCTION = re.compile(
    r"(?:^|[.:;]\s+)(?:Run|Call|Rerun|Report|Use|Pass|See|Try|Remember|Note that)\b"
    r"|\brerun\b"
)
FORBIDDEN = {
    "second person": SECOND_PERSON,
    "instruction": INSTRUCTION,
    "em-dash": re.compile("—"),
    "exclamation": re.compile(r"!(?!=)"),
    "advocacy": re.compile(r"\bthis package\b", re.IGNORECASE),
}
NOTE_WORDS = 30
ERROR_WORDS = 30


def _words(text):
    return len(re.findall(r"[A-Za-z][A-Za-z'-]*", text))


def _violations(text):
    return [name for name, pattern in FORBIDDEN.items() if pattern.search(text)]


rng = np.random.default_rng(3)
_x = rng.normal(100, 15, 30)
_y = rng.normal(108, 15, 30)
_z = 2 * _x + rng.normal(0, 20, 30)
_groups = np.repeat(["a", "b", "c"], 20)
_values = rng.normal(0, 1, 60) + np.repeat([0.0, 0.3, 0.6], 20)
_before = rng.random(80) < 0.4
_after = rng.random(80) < 0.55

CASES = {
    "estimate_proportion": lambda: bp.estimate_proportion(62, 100, threshold=0.5),
    "estimate_proportion_by": lambda: bp.estimate_proportion(
        _values > 0, by=_groups, pool=True
    ),
    "compare_proportions": lambda: bp.compare_proportions([30, 50], [100, 100]),
    "compare_proportions_ratio": lambda: bp.compare_proportions(
        [30, 50], [100, 100], estimand="risk_ratio"
    ),
    "compare_proportions_several": lambda: bp.compare_proportions(
        [10, 20, 30], [100, 100, 100]
    ),
    "compare_proportions_pooled": lambda: bp.compare_proportions(
        [10, 20, 30], [100, 100, 100], pool=True
    ),
    "compare_proportions_paired": lambda: bp.compare_proportions(
        _before, _after, paired=True
    ),
    "estimate_mean": lambda: bp.estimate_mean(_x, threshold=100),
    "estimate_mean_log": lambda: bp.estimate_mean(
        np.exp(_x / 50), log=True, threshold=7
    ),
    "estimate_mean_by": lambda: bp.estimate_mean(_values, by=_groups),
    "compare_means": lambda: bp.compare_means(_x, _y),
    "compare_means_paired": lambda: bp.compare_means(_x, _y, paired=True),
    "estimate_rate": lambda: bp.estimate_rate(30, 10, threshold=2),
    "estimate_rate_periods": lambda: bp.estimate_rate(
        [3, 5, 19, 2, 8, 4, 1, 12], 1, threshold=4
    ),
    "compare_rates": lambda: bp.compare_rates([30, 50], [10, 12]),
    "contingency_2x2": lambda: bp.compare_shares([[10, 20], [30, 40]]),
    "contingency_3x2": lambda: bp.compare_shares([[10, 20], [30, 40], [15, 25]]),
    "estimate_shares": lambda: bp.estimate_shares([10, 20, 30]),
    "estimate_correlation": lambda: bp.estimate_correlation(_x, _z),
    "estimate_regression": lambda: bp.estimate_regression(_z, _x),
    "compare_groups": lambda: bp.compare_means(_values, by=_groups),
    "compare_groups_pooled": lambda: bp.compare_means(_values, by=_groups, pool=True),
    "compare_estimates": lambda: bp.compare_estimates([10, 12], [1, 1]),
}

FRAMES = (
    "pairwise",
    "groups",
    "effect_size",
    "sensitivity",
    "shares",
    "model_probabilities",
    "predictive_check",
)


def _texts(result):
    """Every piece of research-style text a result can show, by source."""
    texts = {
        "summary": str(result.summary()),
        "report": str(result.report()),
        "repr": repr(result),
    }
    for i, note in enumerate(result.notes):
        texts[f"note {i}"] = note
    for name in FRAMES:
        try:
            frame = getattr(result, name)()
        except Exception:  # noqa: BLE001 - not every result offers every frame
            continue
        for i, note in enumerate(frame.attrs.get("notes", [])):
            texts[f"{name} note {i}"] = note
    try:
        factor = result.bayes_factor()
    except Exception:  # noqa: BLE001 - some analyses compute none
        pass
    else:
        for i, note in enumerate(getattr(factor, "attrs", {}).get("notes", [])):
            texts[f"bayes_factor note {i}"] = note
    try:
        texts["decide"] = repr(result.decide(rope=(-0.05, 0.05)))
    except Exception:  # noqa: BLE001
        pass
    try:
        frame = result.sensitivity(rope=(-0.05, 0.05))
    except Exception:  # noqa: BLE001
        pass
    else:
        for i, note in enumerate(frame.attrs.get("notes", [])):
            texts[f"sensitivity(rope=) note {i}"] = note
    for method in ("predictive_check", "model_probabilities"):
        try:
            getattr(result, method)()
        except NotImplementedError as err:
            texts[f"{method} reason"] = str(err)
        except Exception:  # noqa: BLE001
            pass
    return texts


@pytest.fixture(scope="module", autouse=True)
def _research_style():
    previous = bp.get_style()
    bp.set_style("research")
    yield
    bp.set_style(previous)


@pytest.mark.parametrize("name", sorted(CASES))
def test_output_follows_the_register(name):
    texts = _texts(CASES[name]())
    problems = {
        source: found for source, text in texts.items() if (found := _violations(text))
    }
    assert not problems, problems


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_note_is_one_short_statement(name):
    texts = _texts(CASES[name]())
    long = {
        source: _words(text)
        for source, text in texts.items()
        if "note" in source and _words(text) > NOTE_WORDS
    }
    assert not long, long


def _error_messages():
    """The literal text of every exception the package raises, with its place."""
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        if "tests" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call)):
                continue
            pieces = []
            for arg in node.exc.args:
                for part in ast.walk(arg):
                    if isinstance(part, ast.Constant) and isinstance(part.value, str):
                        pieces.append(part.value)
            if pieces:
                where = f"{path.relative_to(PACKAGE)}:{node.lineno}"
                found.append((where, "".join(pieces)))
    return found


ERRORS = _error_messages()


def test_errors_follow_the_register():
    problems = {where: found for where, text in ERRORS if (found := _violations(text))}
    assert not problems, problems


def test_errors_are_one_short_sentence():
    long = {where: _words(text) for where, text in ERRORS if _words(text) > ERROR_WORDS}
    assert not long, long
