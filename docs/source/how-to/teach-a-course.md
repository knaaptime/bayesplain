---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# How to set up bayesplain for a course

These steps give every student in a class the same digits, the full reading
of each result, and answers a grader can check without parsing printed text.

## Pin the version for the term

Install the same minor version for everyone, so no release during the term
moves an answer key:

```bash
pip install "bayesplain~=0.4.0"
```

## Turn on the teaching text

Put this in the first cell of every notebook:

```{code-cell} ipython3
import bayesplain as bp

bp.set_seed(12345)

bp.set_style("teaching")
```

Every `summary()` now prints the full document: each number read in a
sentence, what the conventional test claims, and why the two answers can look
as if they disagree. `.explain()` prints the same document whatever the style.

## Set the seed in the first cell

The package sets no seed by default. Set one in the first cell of every
notebook, beside the style, so every student running the same cell gets the
same digits:

```{code-cell} ipython3
bp.get_seed()
```

Every result records the seed it used, as `res.seed`. Call
`bp.set_seed(None)` only to show that Monte Carlo error is real.

## Grade the numbers, not the printout

`to_dict()` returns the headline numbers under keys that do not change between
releases, so a test is a comparison with a tolerance:

```{code-cell} ipython3
res = bp.compare_proportions([34, 51], [220, 240])
out = res.to_dict()
assert abs(out["point_median"] - 0.057) < 0.001
assert out["p_value"] > 0.05
```

{doc}`../reference/output` lists every key.

```{code-cell} ipython3
:tags: [remove-cell]

bp.set_style("research")
```
