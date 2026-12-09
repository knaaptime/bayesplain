---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# From a table to a memo

In this lesson you will compare assessed values across six kinds of house
construction in Baltimore and write a short memo saying which kinds differ.
It follows on from {doc}`first-analysis`.

## Look at the groups

```{code-cell} ipython3
import bayesplain as bp

parcels = bp.datasets.load_parcels()
parcels.groupby("construction").assessed_value.agg(["count", "median"])
```

The groups are very different in size: thousands of brick houses, about a
hundred and forty stucco ones.

## Estimate every group

```{code-cell} ipython3
res = bp.compare_groups(
    "assessed_value", by="construction", data=parcels, unit="dollars", pool=True
)
print(res.groups())
```

`pool=True` lets the groups inform one another. Small groups are pulled
toward the overall average, by an amount the data decide; the `weight` column
shows how much of its own estimate each group kept.

## See them side by side

```{code-cell} ipython3
res.plot(kind="forest");
```

## Compare the pairs you care about

The memo needs two comparisons: the top two kinds against each other, and
siding against brick.

```{code-cell} ipython3
print(res.pairwise(only=[("Stucco", "Shingle Wood"), ("Siding", "Brick")]))
```

Stucco and wood shingle cannot be told apart. Siding is clearly higher than
brick, by about \$36,000.

## Put the numbers in a table

```{code-cell} ipython3
pairs = res.pairwise(only=[("Stucco", "Shingle Wood"), ("Siding", "Brick")])
pairs.to_frame()[["first", "second", "difference", "interval_low", "interval_high"]]
```

## Write the memo

> Stucco and wood-shingle houses carry the highest assessed values, about
> \$247,000 on average, and the data cannot separate the two. Siding houses
> are assessed about \$36,000 above brick ones (95% credible interval \$28,000
> to \$44,000).

The memo names the quantities, gives each one an interval, and says plainly
where the data cannot decide. {doc}`../how-to/report-a-result` covers the
longer version a paper needs.
