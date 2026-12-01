# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately, through GitHub's
[private vulnerability reporting](https://github.com/ronaldBuddys/labelled-array/security/advisories/new)
(the **Security** tab, then **Report a vulnerability**). Do not open a public issue.

You should get a reply within a week. Please include a minimal script that reproduces
the problem, if you have one.

## Supported versions

Only the latest commit on `main` is supported. The package is not on PyPI and has no
release branches, so fixes land on `main` and nowhere else.

## Trust model

The library itself never unpickles, `eval`s or loads stored code or data.
`LabelledArray` supports pickling and an `eval`-able `repr`, which callers use on their
own objects (one example page shows `eval(repr(...))`), so unpickle or `eval` only what
you wrote, as with any Python object.
The records harness in `tests/records/` is dev-only.
