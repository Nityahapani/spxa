# AI policy

This page covers three things:

- how generative AI (large language models) is used to develop spxa;
- what a human checks before anything is merged;
- what we expect from contributors who use AI.

It follows the [pyOpenSci policy on generative AI](https://www.pyopensci.org/software-peer-review/our-process/generative-ai-policy.html).

## How spxa uses AI

The maintainer, [@Nityahapani](https://github.com/Nityahapani), designs spxa. He decides what it does and what is merged. AI tools help in the following ways:

- **Checking formulations.** Every mathematical formulation is checked with AI help: Lévy–Khintchine triplets, cumulants, characteristic exponents, pricing formulas and numerical schemes. The checks compare each formula with the published source and derive it a second way.
- **Tests.** AI helps write the unit, integration and exactness tests.
- **Docstrings and documentation.** For example, an AI agent wrote the 426 method docstrings that brought `spxa.copula`, `spxa.diff`, `spxa.compile` and `spxa.rates` to full docstring coverage (#26–#29). The maintainer then reviewed them.
- **Refactoring.** AI helps restructure existing code without changing its behaviour.
- **Code review.** AI reviews changes in addition to the maintainer's own review.
- **Some fixes and features.** An AI agent implemented some bug fixes and features from a specification written by the maintainer. An example is #30, which contains the `FrankCopula` fix for θ < 0 and the exact Spearman's rho for `StudentTCopula`.

### Tools

- Claude Code
- GPT 6.3 Astra

Most of this work is agentic. An agent works on a branch, runs the checks, and opens a pull request for the maintainer to review.

## Human review

- **Pull requests.** Every change reaches `main` through a pull request. The maintainer reads the pull request and merges it. AI tools do not merge.
- **CI.** Every pull request must pass CI:
  - `ruff` lint and format checks and `mypy`;
  - the unit, integration and exactness tests on Python 3.10, 3.11 and 3.12;
  - the exactness gate, which fails if any exactness test is skipped or marked `xfail`;
  - the mathematical audits of all 69 processes.
- **Mathematics.** Mathematical results are not accepted on an AI's word. A formula must match its published source, cited with an equation or theorem number. Numerical code must also pass an independent check, such as a high-precision reference value, a second quadrature method or a seeded Monte Carlo estimate.
- **Accountability.** The maintainer is responsible for all code in spxa, however it was written.

## Contributors who use AI

You may use AI tools to contribute, provided you disclose it.

1. **Disclose it.** Fill in the AI section of the [pull request template](.github/pull_request_template.md). Say which tools you used, what they did (code, tests, documentation, review) and how you used them (autocomplete, chat or an agent). Disclosure does not count against a pull request.
2. **Own it.** You must understand every line you submit, be able to explain it, and have run the checks yourself. Maintainers may ask you to explain a change. If you can't, the pull request will be closed.
3. **Check every citation.** Language models invent references and equation numbers. Exactness tests and docstrings cite published results, so a wrong citation counts as a bug. Look each one up in the source.
4. **Respect licences.** Contributions are MIT-licensed. Don't submit output that reproduces code from other projects. Take particular care with algorithm implementations, where this risk is highest.
5. **Keep it small.** Open an issue before starting work (see [CONTRIBUTING.md](CONTRIBUTING.md)) and keep pull requests focused. Small changes are easier to review properly.
6. **Write your own words.** Issues, pull request descriptions and review comments should be written by you. Using AI for translation or grammar is fine.

Maintainers may close pull requests that look like unreviewed AI output, or that use AI without disclosing it.

## AI agents

AI coding agents working in this repository follow [AGENTS.md](AGENTS.md).

## Using spxa

spxa doesn't use AI models at runtime. It makes no network requests and collects no data.

## Changes to this policy

Changes to this policy are made by pull request and recorded in the [changelog](CHANGELOG.md).
