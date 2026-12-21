---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# Your first analysis

In this lesson you will compare how often alcohol is involved in traffic
collisions in two counties, and finish with a sentence you could put in a
memo. It takes about fifteen minutes. You need `bayesplain` with its `data`
extra; see {doc}`../installation`.

## Load the data

`bayesplain` ships with a sample of collisions from Los Angeles and San Diego
counties.

```{code-cell} ipython3
import bayesplain as bp

crashes = bp.datasets.load_collisions()
crashes.head()
```

Each row is one collision. The column `alcohol_involved` is `True` or `False`.

## Run the comparison

Ask for the share of collisions involving alcohol, compared between the two
counties:

```{code-cell} ipython3
res = bp.compare_proportions("alcohol_involved", by="county", data=crashes)
res.summary()
```

The first three lines are the posterior. The best estimate is that San
Diego's share is 3.4 percentage points higher, the data are consistent with
anything from 1.9 to 4.9 points, and the probability that San Diego's share is
the higher one is close to 1. The next lines are the conventional test on the
same data, with its *p*-value and confidence interval. The last two name the
prior and say how precisely the numbers were computed.

To see each of those numbers read in a sentence, ask for the explanation:

```{code-cell} ipython3
res.explain()
```

## Ask your own question

Suppose a gap smaller than two points would not change any decision. How
likely is it that the real gap is bigger than that?

```{code-cell} ipython3
res.probability(">", 0.02)
```

Thresholds are given as proportions, so two points is `0.02`. The answer is
about 97%.

## Decide whether the gap matters

Name the range of differences you would treat as no difference at all, here
one point either way, and let the interval decide:

```{code-cell} ipython3
res.decide(rope=(-0.01, 0.01))
```

## Check the assumption

Every Bayesian result rests on a prior. Run the same analysis under four of
them:

```{code-cell} ipython3
res.sensitivity()
```

The interval barely moves. The verdict says the same in words:

```{code-cell} ipython3
res.sensitivity_verdict()
```

The conclusion comes from the data, not from the prior.

## Write it down

```{code-cell} ipython3
res.sentence()
```

That sentence is the finding. For a paper, `report()` writes the methods and
results together:

```{code-cell} ipython3
res.report()
```

You have now run an analysis, asked it a question of your own, checked its
assumption, and written it up. {doc}`table-to-memo` does the same for several
groups at once.
