---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# How to move to Bambi

`bayesplain` fits a line with one predictor and pools over one level of
grouping. For a regression with several predictors (planned here, since it
needs no sampler), a generalized linear model such as a logistic regression,
or nested groups, use [Bambi](https://bambinos.github.io/bambi/), which fits
these models with a sampler and reads much like a formula in `statsmodels`. The code on this page is Bambi's and is not run here.

```bash
pip install bambi
```

## Which model corresponds to which analysis

| `bayesplain` | Bambi formula |
| --- | --- |
| `regression(x, y)` | `bmb.Model("y ~ x", df)` |
| `compare_means(y, by=g)` | `bmb.Model("y ~ g", df)` |
| `compare_groups(y, by=g, pool=True)` | `bmb.Model("y ~ 1 + (1 \| g)", df)` |
| `compare_proportions(y, by=g)` | `bmb.Model("y ~ g", df, family="bernoulli")` |
| `compare_rates(events, exposure, by=g)` | `bmb.Model("events ~ g + offset(log(exposure))", df, family="poisson")` |

The estimates will be close but not identical. Bambi's default priors are weakly
informative rather than flat, and its results come from a Markov chain, so
they carry Monte Carlo error that depends on the chain as well as on the
number of draws.

## A second predictor

```python
import bambi as bmb
import bayesplain as bp

bp.set_seed(12345)

parcels = bp.datasets.load_parcels()
model = bmb.Model("assessed_value ~ sqft + construction", parcels)
fitted = model.fit(random_seed=12345)
```

## What to check that `bayesplain` never asked you to

A sampler can fail quietly. Before reading any estimate, confirm that the
chains agree (`r_hat` near 1.00) and that each quantity has a few hundred
effective draws:

```python
import arviz as az

az.summary(fitted, var_names=["sqft"])
```

*Exploratory Analysis of Bayesian Models* (Martin, Abril-Pla, and Deklerk,
2025), free online, covers these diagnostics and the reporting that goes with
them.

## A yes/no outcome with predictors

```python
crashes = bp.datasets.load_collisions()
model = bmb.Model("pedestrian ~ county + severity", crashes, family="bernoulli")
fitted = model.fit(random_seed=12345)
```
