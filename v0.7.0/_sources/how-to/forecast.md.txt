---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# How to forecast the next observation

An estimate says what a rate or an average is. A forecast says what the next
count or value will be, which is what a budget or a staffing plan turns on.
`.predict()` gives it, carrying the uncertainty in the estimate through.

```{code-cell} ipython3
import bayesplain as bp

bp.set_seed(12345)
```

## Successes among the next cases

Three of twelve inspected buildings failed. How many of the next hundred will?

```{code-cell} ipython3
bp.estimate_proportion(3, 12).predict(n=100)
```

The plug-in interval treats the estimate as exact and is always too narrow.
With little data, the gap between the two is most of the uncertainty.

## Events in the next period

```{code-cell} ipython3
res = bp.estimate_rate(14, exposure=4, threshold=2.0, unit="per year")
fc = res.predict(exposure=1)
fc.interval(), fc.probability(">=", 6)
```

The forecast assumes a steady rate. Pass one count per period and
`estimate_rate()` checks whether they vary more than that allows:

```{code-cell} ipython3
crashes = bp.datasets.load_collisions()
per_year = crashes[crashes.county == "Los Angeles"].groupby("year").size()
bp.estimate_rate(per_year.to_numpy(), threshold=2000, unit="per year").notes[0]
```

## The next value of an average, or of a line

```{code-cell} ipython3
import numpy as np

commutes = np.array([28, 35, 42, 31, 25, 38, 45, 33, 29, 40.0])
bp.estimate_mean(commutes, unit="minutes").predict().interval()
```

```{code-cell} ipython3
parcels = bp.datasets.load_parcels()
line = bp.estimate_regression("assessed_value", "sqft", data=parcels)
line.predict(x=1500).interval()
```

Forecasts use the flat reference prior; with an informed `prior=` on an
average or a slope, `.predict()` says so and asks you to rerun without it.
