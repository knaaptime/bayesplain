---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# How to estimate a rate for every tract

Small-area work needs one estimate for each of many units, and the smallest
units are the noisiest. Pass the unit column to `by=`; add `pool=True` to let
each unit borrow strength from the rest.

## A share for each tract

The bundled Baltimore parcels record whether each parcel is a rowhouse, in
175 tracts:

```{code-cell} ipython3
import bayesplain as bp

parcels = bp.datasets.load_parcels()
res = bp.estimate_proportion("rowhouse", by="tract", pool=True, data=parcels)
print(res.summary())
```

The headline is the share over all tracts together. The per-tract estimates
are in `.groups()`, which prints the first few and holds them all:

```{code-cell} ipython3
tracts = res.groups().to_frame()
tracts.sort_values("n").head()
```

`weight` is the share of its own estimate each tract keeps. A tract of one
parcel keeps about half; the rest comes from the typical tract. Without
`pool=True` each tract stands alone, and a single rowhouse gives an interval
from about 16% to 99%.

## An average for each tract

`estimate_mean` takes `by=` and `pool=True` the same way. Every unit needs at
least two distinct values to estimate its spread, so drop the units that do
not:

```{code-cell} ipython3
enough = parcels.groupby("tract")["assessed_value"].transform(
    lambda v: v.size >= 2 and v.max() > v.min()
)
values = bp.estimate_mean(
    "assessed_value", by="tract", pool=True, data=parcels[enough], unit="dollars"
)
values.groups().to_frame().head()
```

## A rate per unit of exposure

`estimate_rate(..., by=)` totals each unit's events and exposure and gives
each its own exact rate. Pooling is not available for rates.

## How it scales

Unpooled estimates are exact and immediate. Pooled ones draw 10,000 values
per unit from the posterior over the pooling grid; for 2,412 tracts the fit
takes about seven seconds and the table about two (measured 2026-12-20 on one
core).
