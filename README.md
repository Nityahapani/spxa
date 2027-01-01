# spxa

Stochastic processes as first-class algebraic objects. Exact Lévy–Khintchine
arithmetic, a differentiable computational graph, and reverse-mode Greeks.

[![CI](https://github.com/Nityahapani/spxa/actions/workflows/ci.yml/badge.svg)](https://github.com/Nityahapani/spxa/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/spxa)](https://pypi.org/project/spxa/)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://pypi.org/project/spxa/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Ruff](https://img.shields.io/badge/style-ruff-000000)](https://github.com/astral-sh/ruff)

spxa is a Python library for quantitative research. It treats continuous-time
stochastic processes as first-class algebraic objects: compose them with `+`,
`*`, `@`, and their Lévy–Khintchine triplets add in closed form. A computational
graph engine compiles pricing pipelines and routes to analytical, Fourier, batch,
or Monte Carlo backends, with reverse-mode autodiff for machine-precision Greeks.

## Install

```bash
pip install spxa
```

Dev install:

```bash
git clone https://github.com/Nityahapani/spxa.git
cd spxa
pip install -e ".[dev]"
```

## Quickstart

```python
import spxa
from spxa import VarianceGamma, GammaProcess

X = VarianceGamma(sigma=0.2, nu=0.1, theta=-0.1)
Y = GammaProcess(a=1.0, b=2.0)
Z = X + 0.5 * Y            # exact triplet arithmetic

print(Z.exactness)          # ExactnessLevel.EXACT
print(Z.triplet.sigma_sq)   # 0.0
print(float(Z.triplet.b))   # 0.14542109130283806
print(Z.exactness == spxa.ExactnessLevel.EXACT)  # True
```

## Discovery and laws

`spxa.discovery` runs the algebra backwards. It searches compositions of
primitives for the one that explains a return series, its summary
statistics, or option prices. `spxa.laws` turns the axioms into executable
tests: declare a law, and spxa searches random processes for a shrunk
counterexample.

```python
import numpy as np
from spxa import VarianceGamma
from spxa.discovery import discover, grammar_from_names
from spxa.laws import compositions, expect_close, law
from spxa.laws.quantities import mean

paths = VarianceGamma(sigma=0.2, nu=0.3, theta=-0.1).simulate(2000, 1, 2000 / 52, np.random.default_rng(0))
report = discover(np.diff(paths[0]), dt=1 / 52, grammar=grammar_from_names(["BM", "VG", "NIG"], max_terms=1))
print(report.best.model.structure.key())  # VG + Drift

@law(X=compositions(max_depth=1), Y=compositions(max_depth=1))
def mean_is_additive(X, Y):
    expect_close(mean(X + Y), mean(X) + mean(Y))

print(mean_is_additive.check(n_examples=100).status)  # verified
```

`spxa-discover returns prices.csv` and `spxa-laws` run both from the shell.
See the [discovery](docs/theory/discovery.md) and [laws](docs/theory/laws.md)
guides.

| Module | Purpose |
|--------|---------|
| `spxa.core` | Process algebra, Lévy–Khintchine triplets, exactness lattice |
| `spxa.zoo` | 69 stochastic processes |
| `spxa.graph` | Differentiable computational graph & autodiff tape |
| `spxa.diff` | Greeks, pricers, neural SDEs |
| `spxa.calibration` | MLE, GMM, Kalman/particle filters, surface calibration |
| `spxa.copula` | Archimedean, elliptical, extreme-value copulas |
| `spxa.control` | Merton portfolio, market making, HJB solvers |
| `spxa.pde` | Finite-difference PDE/PIDE solvers |
| `spxa.rates` / `spxa.market` | Curves, swaps, bonds, bootstrapping |
| `spxa.vol` | SVI/SSVI surfaces, local vol, rough vol |
| `spxa.rough` | Fractional volatility, rBergomi |
| `spxa.morph` | Model morphing & barycenters |
| `spxa.geom` | Information geometry |
| `spxa.signature` | Rough path signatures |
| `spxa.discovery` | Process discovery: structures from returns or option prices |
| `spxa.laws` | Property-based testing of process laws |

## Docs

- [API reference](https://nityahapani.github.io/spxa)
- [Process registry](https://github.com/Nityahapani/spxa/blob/main/PROCESS_REGISTRY.md)
- [Theory guides](docs/theory/)
- [Tutorials](docs/tutorials/)
- [Statement of need](docs/statement_of_need.md): the problem spxa addresses, who it is for, and
  related software
- [Design decisions](docs/design_decisions.md): the main design choices, their costs, and known
  limitations

## Citation

[![CITATION.cff](https://img.shields.io/badge/CITATION.cff-DOI-blue)](CITATION.cff)

```bibtex
@software{spxa,
  author = {Nityahapani},
  title = {spxa: Stochastic Process Algebra \& Computational Graph Engine},
  url = {https://github.com/Nityahapani/spxa},
  version = {1.4.0},
  year = {2026},
}
```

## Community and support

- **Questions and bug reports:** open a [GitHub issue](https://github.com/Nityahapani/spxa/issues/new/choose).
  There are templates for bug reports (wrong results, wrong exactness levels, crashes),
  new-process proposals and design RFCs.
- **Security problems:** please don't open a public issue. Report them privately as
  described in [SECURITY.md](SECURITY.md).
- **Contributing:** [CONTRIBUTING.md](CONTRIBUTING.md) explains setup, the rules for each kind
  of contribution, and the exactness test suite. The tests and the full audit suite must pass:

  ```bash
  python -m pytest tests/ -q
  python audits/run_master_audit.py
  ```

- **Code of conduct:** everyone taking part in the project agrees to follow the
  [Code of Conduct](CODE_OF_CONDUCT.md).

## AI use

spxa is developed with help from generative AI tools (Claude Code and GPT 6.3 Astra). They check
mathematical formulations and help write tests, docstrings and refactors, and they review code.
Every change reaches `main` through a pull request that the maintainer reviews and merges, and CI
must pass, including the exactness tests and the mathematical audits.

- [AI_POLICY.md](AI_POLICY.md): how AI is used, how its output is reviewed, and the disclosure
  expected from contributors who use AI
- [AGENTS.md](AGENTS.md): rules and required checks for AI coding agents working in this repository
- [Pull request template](.github/pull_request_template.md), which includes the AI disclosure
  section

## License

[MIT](LICENSE)
