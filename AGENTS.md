# AGENTS.md

Instructions for AI coding agents working on spxa. Human contributors should read [CONTRIBUTING.md](CONTRIBUTING.md); these instructions follow it and add rules specific to agents. The project's AI policy is in [AI_POLICY.md](AI_POLICY.md).

## The project in one paragraph

spxa treats continuous-time stochastic processes as algebraic objects. `X + Y` is the sum of independent processes, `c * X` scales a process, and `X @ T` subordinates X to T. For Lévy processes the Lévy–Khintchine triplets combine in closed form. Every process carries an `ExactnessLevel`: `EXACT`, `MOMENT_PROPAGATION` or `SIMULATION_ONLY`. Every derivative carries a `GradientExactness` label: `EXACT`, `NUMERICAL` or `STOCHASTIC`. The first rule of the project is that **spxa must never silently return a wrong answer**. When a guarantee is lost, the code warns (`SpxaDegradationWarning`). When a quantity that no longer exists is requested, it raises (`ExactnessError`).

## Setup

```bash
pip install -e ".[dev]"
```

The full test suite needs several GB of memory. On a small machine, run the test files you touched plus `tests/exactness/` one file at a time, and let CI run the rest.

## Checks to run before opening a pull request

```bash
ruff format spxa tests audits
ruff check spxa tests audits
ruff format --check spxa tests audits
mypy spxa
python -m pytest -q <the test files you touched>
python -m pytest -q tests/exactness -p no:xfail
python scripts/check_exactness_markers.py
```

Also run:

- `python audits/run_master_audit.py` if you touched `spxa/zoo`, `spxa/core` or `spxa/ops`;
- `mkdocs build --strict` if you touched `docs/`, `mkdocs.yml` or docstrings rendered by the docs;
- `python -m pytest -q tests/unit/test_docstrings.py` if you added public functions, classes or methods.

Lines are at most 100 characters. Report which checks you ran and their results. Never say a check passed if you didn't run it.

## Hard rules

### Correctness

- **Never weaken a test to make it pass.** Don't loosen tolerances, delete assertions, or add `skip` or `xfail`. If a test fails, either the code or the test is wrong. Find out which, and fix that one.
- **`tests/exactness/` is sacred.** Tests there must not be skipped or marked `xfail`, must carry `@pytest.mark.exactness`, and must cite the published result they verify (author, year, and equation or theorem number). They compare against the formula, never against the code's current output.
- **Seed all randomness in tests** (`np.random.default_rng(<seed>)`). Fix a flaky test by seeding it, not by widening its tolerance.
- **No silent approximations.** If a result is approximate, say so in the docstring and in the exactness label. If it can't be computed, raise. Don't return a plausible-looking number.
- **Don't change default numerical output silently.** A more accurate method is added as an option, with the old default kept, unless the maintainer agrees to change it. Bug fixes are the exception, and they go under `### Fixed`.

### Verifying mathematics

- **Check every formula against its primary source**, and cite the equation or theorem number. If you can't find the source, say so. Don't guess.
- **Never invent a citation.** Don't make up authors, years, titles, equation numbers or DOIs. A wrong citation counts as a bug.
- **Check new numerical code independently.** Compare it with a high-precision reference (`mpmath`), a second quadrature or algorithm, or a seeded Monte Carlo estimate with its standard error. Then check the limiting cases, such as parameter limits, symmetry, and values at 0 and ±1.
- **State what you didn't prove.** If a property was only checked numerically, say so, along with the range that was checked.

### API and style

- **Frozen API.** The process operators (`__add__`, `__mul__`, `__matmul__`), the `LevyTriplet` fields and its core methods are frozen after 1.0.0. See "Versioning and deprecation" in CONTRIBUTING.md before changing a public signature. Adding a parameter with a default is fine.
- **Docstrings.** Every public function, class, method and property needs a NumPy-style docstring. Add a `References` section when the code implements a published result. `tests/unit/test_docstrings.py` enforces this for the packages listed in its `GUARDED` set.
- **Style.** No comment banners (`# ====`), no commented-out code, and no comments that restate the code. Comments explain why.
- **Changelog.** Every pull request adds an entry under `## [Unreleased]` in `CHANGELOG.md`. `docs/changelog.md` must be an identical copy, and `docs/contributing.md` an identical copy of `CONTRIBUTING.md`. Tests check both.

### Git and pull requests

- Work on a branch and open a pull request. **Never push to `main`, never merge, never force-push, and never rewrite published history.** Merging is the maintainer's decision.
- Author commits under the identity of the human who is directing the work. Never invent author names or email addresses.
- Use conventional commits (`feat(copula): …`, `fix(zoo/vg): …`, `docs(theory): …`). Each commit is one logical change. Don't commit broken states.
- Keep pull requests small and focused. Fill in the pull request template, including the AI section: name the agent and say what it did.
- Don't edit `.github/workflows/` without the maintainer's explicit approval.
- Never commit secrets, tokens or credentials, and never put them in a URL, log or pull request description.

## Where things are

| Path | Contents |
| :--- | :--- |
| `spxa/core/` | Process algebra, triplets, Lévy measures and the exactness lattice. Change with extreme care; core changes need an RFC. |
| `spxa/zoo/` | The 69 processes. `PROCESS_REGISTRY.md` must list each one. |
| `spxa/graph/` | The computational graph, its backends and the autodiff tape (`graph/autodiff`). |
| `spxa/compile/` | Lowering of characteristic exponents to NumPy, Numba or JAX kernels. |
| `spxa/diff/` | Differentiable SDE simulation (optional JAX). |
| `spxa/discovery/`, `spxa/laws/` | Structure discovery from data, and property-based testing of process laws. |
| `tests/exactness/` | Closed-form results against published formulas. |
| `audits/` | Mathematical audits of every process. |
| `docs/theory/` | Derivations. Every formula there must be implemented and tested. |
| `docs/design_decisions.md` | Why spxa is built the way it is. Read it before proposing structural changes. |
