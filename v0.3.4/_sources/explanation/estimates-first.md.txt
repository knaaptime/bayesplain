---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# Why estimates come before Bayes factors

Every result leads with an estimate: a best value, a credible interval, and
the probability that the quantity clears a threshold you name. The Bayes
factor, which grades the evidence for one hypothesis against another, is a
method call. The order reflects what each number can tell you.

## They answer different questions

An estimate locates a value: given the data, where is the difference likely
to be? A Bayes factor compares two models: how much better did "there is a
difference" predict these data than "there is exactly none"? The second
depends on what the first model said the difference would be before any data
arrived, which is its prior, and the data cannot overrule that choice the way
they overrule a prior on an estimate.

```{code-cell} ipython3
import bayesplain as bp

res = bp.compare_proportions([34, 51], [220, 240], labels=["District A", "District B"])
print(res.sensitivity())
```

Across these priors the interval moves by a fraction of a point. The Bayes
factor moves by a factor of about twenty. Both are correct, and they are
correct about different things.

## A planner's question is an estimation question

"How large is the gap, and how sure are we?" is the question a recommendation
turns on. A Bayes factor of 4.2 is not a sentence anyone puts in a memo; a gap
of five points, with a 94% probability that it is real, is. So the summary
reports the estimate, and the Bayes factor waits until a reviewer asks for it.

## The two priors are separate arguments

For `estimate_mean`, `compare_means`, and `regression`, `prior=` is the prior
on the estimate itself, flat by default, and `bf_prior=` is the Cauchy prior the
Bayes factor uses. `compare_proportions` splits them the same way: `prior=` on
each rate, `bf_prior=` on the log odds ratio. Separating them makes the asymmetry above impossible to
miss: vary `bf_prior=` and the interval does not move at all, while the Bayes
factor does. {doc}`priors` works through it.

## A decision rule without a test

When the question is whether to act, name the range of values too small to
matter, a region of practical equivalence, and compare the interval with it.
`.decide(rope=(lo, hi))` reports whether the difference is practically
different, practically equivalent, or too uncertain to call. It refers to
consequences, which "reject the null" does not.
