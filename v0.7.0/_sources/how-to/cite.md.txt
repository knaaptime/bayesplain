---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# How to cite the package and its methods

Every result writes its own citations: the package, at the installed
version, and the papers behind the methods it used.

```{code-cell} ipython3
import bayesplain as bp

bp.set_seed(12345)

crashes = bp.datasets.load_collisions()
res = bp.compare_shares("alcohol_involved", by="county", data=crashes)
res.cite()
```

Save it to a `.bib` file and cite the keys:

```{code-cell} ipython3
from pathlib import Path

Path("bayesplain.bib").write_text(str(res.cite()))
```

The package entry's DOI is Zenodo's concept DOI, which covers every release;
the version field says which one produced the numbers. `res.report()` writes
the methods paragraph that goes with it, naming the version, the model, and
the priors.

```{code-cell} ipython3
:tags: [remove-cell]

Path("bayesplain.bib").unlink()
```
