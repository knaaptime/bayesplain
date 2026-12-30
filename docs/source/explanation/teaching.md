---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# Teaching with bayesplain

The package was written for a course that teaches the standard introductory
syllabus through Bayesian estimation, with the conventional test kept beside
every result. These are the choices that serve a classroom, and how to use
them.

## The teaching text

A summary is, by default, the short table a paper reports. A class needs more
than that: each number read in a sentence, what the conventional test does and
does not claim, and why the two answers can look as if they disagree when
they do not. `.explain()` prints that document for any result:

```{code-cell} ipython3
import bayesplain as bp

bp.set_seed(12345)

res = bp.compare_proportions([34, 51], [220, 240], labels=["District A", "District B"])
res.explain()
```

The numbers are the same as in `.summary()`; only the prose around them
changes. Students who move from `.explain()` to `.summary()` keep the code they
learned and lose nothing but the commentary.

## Identical digits across a class

The package sets no seed by default. A course sets one in the first cell of
every notebook, where students see it, so every student running the same
analysis sees the same digits, and office hours are spent on statistics rather
than on Monte Carlo noise.

```{code-cell} ipython3
import bayesplain as bp

bp.get_seed(), bp.get_draws()
```

Having fixed that noise, the package shows it: every sampled result prints
the seed it used and the Monte Carlo error of its median and its interval's
limits. `bp.set_seed(None)` makes the draws vary from run to run, which is how
to show a class that the wobble is real.

## Autograding

`Result.to_dict()` returns the headline numbers as a flat dictionary whose
keys do not change between releases, so a test is a dictionary comparison with
a tolerance rather than a scrape of printed text. Values can change between
releases when a method is corrected; pin a version for the length of a term.

## Have students write the sentence first

`res.sentence()` writes the memo-ready sentence. Ask students to write it
themselves before they call it, or the convenience becomes the lesson.
`res.translate()` sets what the p-value claims beside what the posterior
claims, for the same data, and works as a prompt for the same exercise in the
other direction.

## Mechanisms the analyses hide

Three tools expose a step the analyses take silently, so a class can watch it
once before trusting the one-liner, and each is also a working tool.
`natural_frequencies()` lays out Bayes' rule for a screening test as whole
counts:

```{code-cell} ipython3
bp.natural_frequencies(base_rate=0.05, sensitivity=0.9, specificity=0.9).summary()
```

The detector is 90% accurate in both directions and wrong two times in three,
because what it looks for is rare. `estimate_on_grid()` multiplies a prior by
a likelihood over a grid, with the arithmetic in `.table()` and the three
curves in `.plot_grid()`, and returns a result like every other analysis's.
`estimate_proportion(outcomes, step=10)` shows the posterior tightening as
the outcomes arrive, in `.sequence()` and `.plot_sequence()`.
`precision_planning_proportion()` replaces the power calculation with the
question of how precisely the answer will be known.

## Lessons the bundled data carry

The tract and block-group files hold the same variables for the same county
at two scales, and their income-rent correlations have non-overlapping
intervals: the modifiable areal unit problem, with arithmetic to show it is
not sampling noise. The parcel file has groups of very different sizes, which
is what makes pooling visible. {doc}`../reference/datasets` has both.

## Tests that pin the lectures

The numbers a lecture depends on are assertions in the test suite, marked
`pedagogy`: the detector's 32%, the order of the precision-planning lesson,
the agreement between a credible and a confidence interval for a mean. If a
change to the package would change what a lecture says, the tests fail before
a student sees it.
