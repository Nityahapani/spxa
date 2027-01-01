<!--
Template for adding a process to the zoo. Open a process proposal issue first and link it below.
The full instructions are in CONTRIBUTING.md, sections A, B and F.
-->

## Process

- **Name and class:**
- **Proposal issue:** #
- **Kind:** Lévy (`zoo/levy/`) / beyond Lévy (`zoo/beyond/`) / multivariate (`zoo/multivariate.py`)
- **Exactness level:** `EXACT` / `MOMENT_PROPAGATION` / `SIMULATION_ONLY`
- **Primary reference** (the original paper, with DOI):

## Mathematics

<!--
Give the triplet (b, σ², ν) or explain why none exists. Then give the cumulant formulas and the
simulation algorithm, each with its reference and equation number. If the process is not Lévy,
say which property fails and what spxa still tracks exactly.
-->

## Files

- [ ] `spxa/zoo/levy/<name>.py` or `spxa/zoo/beyond/<name>.py` (or a class in
      `spxa/zoo/multivariate.py`), with a docstring giving the full mathematical specification and
      references.
- [ ] Exported from the subpackage `__init__.py` (Lévy and beyond-Lévy), from `spxa/zoo/__init__.py` and from
      `spxa/__init__.py` (in each `__all__`).
- [ ] Tests, in the file that CONTRIBUTING.md names for the kind of process:
      `tests/exactness/test_<name>.py` (Lévy), `tests/exactness/test_beyond.py` (beyond Lévy) or
      `tests/unit/test_multivariate.py` (multivariate). Exactness tests carry
      `@pytest.mark.exactness` and cite the formula they check. A Lévy process needs at least
      φ(0) = 1, time additivity, κ₁, κ₂, and the simulated mean and variance.
- [ ] An audit function in the matching `audits/<category>/` module, registered in
      `audits/run_master_audit.py`, and `python audits/run_master_audit.py` passes.
- [ ] A row in `PROCESS_REGISTRY.md`.
- [ ] An entry under `## [Unreleased]` → `### Added` in `CHANGELOG.md`, with `docs/changelog.md`
      an identical copy.

## Checks

- [ ] `ruff check` and `ruff format --check` on `spxa tests audits`
- [ ] `mypy spxa`
- [ ] `python -m pytest -q tests/exactness -p no:xfail` and `python scripts/check_exactness_markers.py`
- [ ] `python -m pytest -q tests/unit/test_docstrings.py`

## AI disclosure

See [AI_POLICY.md](https://github.com/Nityahapani/spxa/blob/main/AI_POLICY.md). Disclosure does
not count against a pull request.

- [ ] I did not use generative AI tools for this pull request.
- [ ] I used generative AI tools, as described below.

- **Tools:**
- **What they did** (code, tests, documentation, review, other):
- **How** (autocomplete, chat, agent):
- **What I checked myself** (in particular each citation and formula):

- [ ] I understand every change in this pull request, can explain it, and ran the checks above
      myself.
