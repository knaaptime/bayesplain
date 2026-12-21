---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# How to report a result in a paper

A reader needs five things: the quantity, the model and its prior, the
estimate with its interval, whether the prior mattered, and the software that
computed it. `bayesplain` produces each of them.

```{code-cell} ipython3
import bayesplain as bp

crashes = bp.datasets.load_collisions()
res = bp.compare_proportions("alcohol_involved", by="county", data=crashes)
```

## The paragraph

```{code-cell} ipython3
print(res.report())
```

Edit it rather than pasting it unread. It gets every number and every
assumption right; it is not written for your paper. Add the Bayes factor if a
reviewer asks for one:

```{code-cell} ipython3
print(res.report(bayes_factor=True))
```

## The prior's influence

State the prior you used and how much it mattered. One sentence from the
sensitivity table is enough:

```{code-cell} ipython3
res.sensitivity().to_frame()
```

> The estimate was robust to the prior: across four priors from Beta(0.5, 0.5)
> to Beta(10, 10), the ends of the 95% interval for the difference moved by
> at most 0.3 percentage points.

## Effect sizes

```{code-cell} ipython3
res.effect_size().to_frame()
```

## A table of several results

Every result converts to one row, so several analyses stack into a table:

```{code-cell} ipython3
import pandas as pd

outcomes = ["alcohol_involved", "pedestrian", "bicycle", "hit_and_run"]
rows = [
    bp.compare_proportions(o, by="county", data=crashes).to_frame().assign(outcome=o)
    for o in outcomes
]
table = pd.concat(rows, ignore_index=True)
table[["outcome", "point_median", "interval_low", "interval_high", "p_value"]]
```

## The software

Cite the version you used, and the methods behind the numbers. `.cite()`
writes both as BibTeX, with the version you have installed:

```{code-cell} ipython3
print(res.cite())
```

The concept DOI covers every release; each release also has its own.
{doc}`cite` saves the entries to a `.bib` file.

The default random seed is fixed, so anyone who reruns the analysis with the
same version gets the same digits. Say so, and pin the version in your
environment.
