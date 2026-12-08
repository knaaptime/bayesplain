"""Importing the package is quick, and nothing public goes missing (SPEC 1)."""

import ast
import os
import pathlib
import subprocess
import sys

import pytest

import bayesplain as bp


def run(code: str, **env) -> str:
    """Run code in a fresh interpreter, where nothing is loaded yet."""
    clean = {k: v for k, v in os.environ.items() if k != "EAGER_IMPORT"}
    done = subprocess.run(
        [sys.executable, "-c", code],
        env=clean | env,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


LOADED = "import sys, bayesplain; print('scipy' in sys.modules, 'numpy' in sys.modules)"


def test_import_loads_neither_numpy_nor_scipy():
    assert run(LOADED) == "False False"


def test_eager_import_loads_everything():
    assert run(LOADED, EAGER_IMPORT="1") == "True True"


def test_names_work_in_a_fresh_interpreter():
    code = (
        "from bayesplain import *; "
        "print(estimate_proportion(3, 12).exact, priors.available())"
    )
    assert run(code).startswith("True ['uninformed'")


def test_every_public_name_resolves():
    assert set(dir(bp)) == set(bp.__all__)
    for name in bp.__all__:
        assert getattr(bp, name) is not None


def test_unknown_names_are_refused():
    with pytest.raises(AttributeError, match="no attribute 'nonsense'"):
        bp.nonsense  # noqa: B018


def test_the_stub_lists_the_same_names():
    tree = ast.parse(pathlib.Path(bp.__file__).with_suffix(".pyi").read_text())
    stub = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            stub |= {alias.asname: node.module for alias in node.names}
    assert stub == {**dict.fromkeys(bp._SUBMODULES), **bp._HOME}
    assert set(stub) | {"__version__"} == set(bp.__all__)
