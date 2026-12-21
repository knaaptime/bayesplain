# What the API promises

## Before 1.0

Releases are numbered `0.MINOR.PATCH`.

- A **patch** release, such as 0.4.1, fixes a bug. It changes no argument and
  no key of `to_dict()`, and changes a number only where the number was
  wrong.
- A **minor** release, such as 0.5.0, may rename or remove arguments and
  change printed output, without a deprecation period. Its release notes list
  every such change.
- The keys of {meth}`~bayesplain.Result.to_dict` are not removed or renamed
  in any release; new keys may be added. Values can change when a method is
  corrected, which a release note always names.

Pin the minor version for work that must give the same numbers next month:
`bayesplain~=0.4.0` accepts 0.4.1 and refuses 0.5.0.

## From 1.0

Semantic versioning: a minor release adds and never breaks, and anything to
be removed is deprecated first, with a `FutureWarning` for at least one minor
release before a major release removes it.

## What counts as the API

The names in `bayesplain.__all__`, the public names of its submodules
(`priors`, `frequentist`, `core`, `datasets`, `teach`), the arguments those
take, and the methods and attributes of {class}`~bayesplain.Result` without a
leading underscore. The wording of printed output is not part of the API;
read numbers from `to_dict()`, `to_frame()`, and the tables, which are data
frames.
