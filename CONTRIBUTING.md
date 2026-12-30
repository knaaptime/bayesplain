# Contributing to bayesplain

## Development

```bash
pip install -e ".[plot,data]"
pytest bayesplain
pytest --doctest-modules bayesplain --ignore=bayesplain/tests
ruff check bayesplain && ruff format --check bayesplain
```

## Text in results

A result's text should read like the output of statsmodels or scipy. This
covers summaries, notes, reports, reprs, the notes on returned frames, Bayes
factor notes, and error messages. `bayesplain/tests/test_register.py`
enforces these rules on every analysis and on every error message in the
source.

- **Third person, declarative.** No "you", no instructions ("Run",
  "Call", "Use", "Pass", "rerun"), no exclamation marks.
- **A note is one fact about this result.** It states an assumption the
  result rests on, or a condition in these data, and its consequence, in one
  sentence of at most 30 words: "Assumes independent events at a constant
  rate; clustered events make the interval too narrow."
- **No advocacy or teaching.** Why the package is designed as it is, and how
  to read a posterior, belong in the documentation and in the teaching text
  (`explain()`, `translate()`, and `sentence()`), which this register does
  not govern.
- **Errors are one sentence** of at most 30 words, naming the argument, the
  value received, and what is allowed: "estimand must be 'difference',
  'risk_ratio', or 'odds_ratio', got 'nope'." Give the reason only when the
  fix depends on it, and no examples.
- **No em-dashes.** Use a semicolon, a colon, or a second sentence.
- **Numbers, not grades.** Research output reports a Bayes factor as
  `bf10`, `bf01`, and `log_bf10`; the verbal grade belongs to the teaching
  text.

Only `summary()`, `report()`, `cite()`, `explain()`, `translate()`, and
`sentence()` return text. Every other method returns data: a float, a tuple, a pandas
object, or a small result class whose repr is one line.

## Stability

`Result.to_dict()` is the autograding contract for a course that runs on
this package: its keys and the meaning of its values change only with the
course updated in the same pass.
