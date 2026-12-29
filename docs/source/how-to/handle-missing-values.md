---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# How to handle missing values

Every analysis that reads cases one by one drops those missing a value it
needs and says how many it dropped. Pass `nan_policy="raise"` to be stopped
instead.

## See what was dropped

```{code-cell} ipython3
import numpy as np
import pandas as pd

import bayesplain as bp

bp.set_seed(12345)

survey = pd.DataFrame(
    {
        "commute": [22.0, 35, np.nan, 41, 18, 30, 27, np.nan, 33, 25],
        "district": ["A", "B", "A", "B", "A", None, "B", "A", "B", "A"],
    }
)
res = bp.compare_means("commute", by="district", data=survey)
res.summary()
```

The summary's `Observations` and `Dropped` give the cases used and the cases
dropped: here two are missing a commute and one a district. The same counts are in `res.n` and
`res.n_dropped`, in `to_dict()` and `to_frame()`, and in the sentence
`report()` writes:

```{code-cell} ipython3
res.n, res.n_dropped
```

## Refuse to drop anything

When a missing value means the data are not ready, say so:

```{code-cell} ipython3
:tags: [raises-exception]

bp.compare_means("commute", by="district", data=survey, nan_policy="raise")
```

## Drop or fill them yourself

Dropping cases assumes the missing ones look like the rest. When that is not
plausible, decide what to do before the analysis, then pass the result:

```{code-cell} ipython3
complete = survey.dropna(subset=["district"])
bp.compare_means("commute", by="district", data=complete, nan_policy="omit").n_dropped
```

Here the two missing commutes are still dropped, and the result says so; the
case with no district never reached it.
