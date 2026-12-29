"""Test and docstring-example setup: every one runs from a stated seed.

The package sets no seed by default, so a test that compares two runs, or a
docstring example that prints a sampled digit, sets one first, as a script
or a notebook does in its first cell. Each test starts from seed 12345 and
leaves the default unset again afterwards.
"""

import pytest

import bayesplain as bp


@pytest.fixture(autouse=True)
def _seeded():
    bp.set_seed(12345)
    yield
    bp.set_seed(None)
