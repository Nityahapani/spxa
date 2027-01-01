<!--
Thanks for contributing to spxa. Please fill in every section; delete the hints as you go.
Adding a new process? Use the process template instead: add ?template=new_process.md to the
pull request URL.
-->

## Summary

<!-- What does this change, and why? One or two short paragraphs. -->

Closes #

## Type of change

- [ ] Bug fix
- [ ] Exactness violation fix (spxa returned an analytically wrong value)
- [ ] New feature or option
- [ ] Documentation
- [ ] Refactor (no change in behaviour)
- [ ] Tests, CI or tooling
- [ ] Core change (`spxa/core/`). RFC issue: #

## How was it verified?

<!--
What did you check the result against? For example: a published formula (give the reference with
its equation or theorem number), a high-precision reference value, an independent method or a
seeded Monte Carlo estimate with its standard error. Say what was only checked numerically, and
over what range.
-->

## Checklist

- [ ] New or changed behaviour is covered by tests, and the new tests fail without this change.
- [ ] No test was weakened: no looser tolerances, no deleted assertions, no `skip` or `xfail`.
- [ ] Random tests are seeded.
- [ ] `ruff check spxa tests audits` and `ruff format --check spxa tests audits` pass.
- [ ] `mypy spxa` passes.
- [ ] The tests for the files I touched and `tests/exactness/` pass locally.
- [ ] `python audits/run_master_audit.py` passes (required for changes to `zoo`, `core` or `ops`).
- [ ] Public functions, classes and methods have NumPy-style docstrings, with `References` for
      published results.
- [ ] `CHANGELOG.md` has an entry under `## [Unreleased]`, and `docs/changelog.md` is an
      identical copy.
- [ ] Default numerical output is unchanged, or the change is explained under `### Changed` or
      `### Fixed`.
- [ ] No public API is removed or changed incompatibly (see "Versioning and deprecation" in
      CONTRIBUTING.md).

## AI disclosure

See [AI_POLICY.md](https://github.com/Nityahapani/spxa/blob/main/AI_POLICY.md). Disclosure does
not count against a pull request.

- [ ] I did not use generative AI tools for this pull request.
- [ ] I used generative AI tools, as described below.

<!-- If you used AI, fill in these lines. -->

- **Tools:**
- **What they did** (code, tests, documentation, review, other):
- **How** (autocomplete, chat, agent):
- **What I checked myself:**

- [ ] I understand every change in this pull request, can explain it, and ran the checks above
      myself.
