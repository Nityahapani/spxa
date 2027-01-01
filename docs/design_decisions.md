# Design decisions

This page sets out the main decisions behind spxa: what was chosen, why, and what it costs. Read it before proposing a structural change. [CONTRIBUTING.md](contributing.md) gives the rules that follow from these decisions.

## 1. Processes are values, combined with operators

**Decision.** A process is an immutable Python object:

- `X + Y` is the sum of independent processes;
- `c * X` scales a process;
- `X @ T` subordinates X to the subordinator T, giving the time-changed process $X_{T_t}$.

For Lévy processes the Lévy–Khintchine triplet of the result follows in closed form from the triplets of the operands (Sato 1999, Theorems 8.1 and 30.1). Each operation returns a new process that remembers how it was built, and `__story__()` prints that derivation.

**Why.** The operators mirror the mathematics. A model written as `BrownianMotion + CompoundPoisson` is the model in the paper. Its characteristic exponent, cumulants and simulator all come from that one expression, so they can't drift apart.

**Cost.** `+` always means an *independent* sum. `X + X` is the sum of two independent copies of X, with twice the variance of X. It is not `2 * X`, which has four times the variance. Dependent components need explicit tools: the multivariate processes in `spxa.zoo.multivariate`, or copulas with `CoupledProcess`. The operator signatures have been frozen since 1.0.0, so their meaning cannot change without a major release.

## 2. Every result carries its exactness level

**Decision.** Every process has an `ExactnessLevel`:

| Level | Meaning |
| :--- | :--- |
| `EXACT` | The triplet is known in closed form. |
| `MOMENT_PROPAGATION` | There is no triplet, but finite moments are tracked where they can be computed. |
| `SIMULATION_ONLY` | Only sample paths are available. |

A combination takes the lowest level of its operands. When an operation loses a guarantee, spxa emits a `SpxaDegradationWarning` that says what was lost. Asking for a quantity the process no longer has, such as `.triplet` on fBM plus a Lévy process, raises `ExactnessError`. It never returns an approximation labelled as exact.

**Why.** The first rule of the project is that spxa must never silently return a wrong answer. In hand-written model code, a composition that leaves the Lévy class looks just like one that stays inside it. spxa makes that boundary visible and testable.

**Cost.** More warnings and exceptions than a permissive library would produce. Users must sometimes ask explicitly for the approximate route, for example by simulating. Three levels are coarse: `MOMENT_PROPAGATION` covers both "all cumulants known" and "only the mean known".

## 3. Derivatives are labelled too

**Decision.** Every gradient, Jacobian and Hessian from `spxa.graph.autodiff` carries a `GradientExactness` label:

| Label | Meaning |
| :--- | :--- |
| `EXACT` | The analytic derivative of the computed function. The only error is rounding. |
| `NUMERICAL` | A finite difference was used somewhere. |
| `STOCHASTIC` | A Monte Carlo estimator was used; the result comes with a standard error. |

Each node is differentiated by the most exact route available, in this order:

1. an authored vector–Jacobian product;
2. forward-mode jets evaluated through the node's own code;
3. central finite differences, as a last resort.

For route 2, the jet value is compared with the plain forward value. A node that silently ignores jets is therefore detected and not trusted.

**Why.** Greeks and calibration gradients are only as trustworthy as their weakest step. The label carries that weakest step through to the user.

**Cost.** Each new node type needs an authored derivative, or working jet support, to keep `EXACT`. Otherwise it falls back to finite differences and is labelled accordingly.

## 4. A light core, with heavy backends optional

**Decision.** The core depends only on NumPy, SciPy, SymPy, Matplotlib and NetworkX. JAX (the `diff` extra) and Numba (the `compile` extra) are optional. Forward-mode jets and the reverse-mode tape in `spxa.graph.autodiff` are implemented in NumPy, so exact derivatives do not need JAX.

**Why.** Installing the core stays simple on any platform that NumPy supports. Characteristic functions are complex-valued functions of real parameters. Handling that directly in spxa's own jets is simpler than fitting it to a general-purpose framework.

**Cost.** spxa maintains its own differentiation code, which must be tested as carefully as the mathematics. Without JAX or Numba it is slower than an XLA- or LLVM-compiled equivalent. Users who need that speed install the extras.

## 5. One model, several execution routes

**Decision.** `spxa.graph` represents a pricing or risk pipeline as a directed acyclic graph. The same model definition can be evaluated analytically, by Fourier methods (Carr–Madan, Lewis, COS), by batched evaluation, or by Monte Carlo. `spxa.compile` lowers a process expression's characteristic exponent to a hash-consed expression DAG. It simplifies the DAG, differentiates it symbolically, and emits straight-line code for NumPy, Numba or JAX. It can also export that code as a standalone module.

**Why.** Quant code often keeps separate implementations of one model for pricing, simulation, Greeks and calibration. Deriving them all from one definition removes a whole class of inconsistency bugs. The backends can also check each other: an analytic price and a Monte Carlo price of the same graph should agree within the standard error.

**Cost.** The graph adds a layer of abstraction and some overhead compared with a hand-written pricer. Its design is harder to learn than a function call.

## 6. The test suite encodes the mathematics

**Decision.** The tests in `tests/exactness/` compare closed-form results against published formulas. Each test cites its source with an equation or theorem number. A CI gate fails if any of them is skipped or marked `xfail`. A separate audit suite checks all 69 processes against theory: cumulants, characteristic functions, martingale properties and positivity. In `spxa.laws`, identities such as $E[X + Y] = E[X] + E[Y]$, or the subordination formula, are declared as laws. spxa then searches random compositions for counterexamples, shrinking any it finds to a minimal one.

**Why.** A library that claims exactness has to be checked against the mathematics, not against its own earlier output. Property-based laws find the parameter corners that hand-picked examples miss.

**Cost.** Contributions are slower. A new process needs a proposal, references and exactness tests before it is merged. The full suite takes a long time (the Python 3.11 CI job, which also measures coverage, runs for 30–45 minutes) and needs several GB of memory.

`spxa.laws` implements its own strategies with integrated shrinking (the approach of Hypothesis and Hedgehog; see the [laws guide](theory/laws.md)) rather than depending on Hypothesis. That way, strategies can generate processes and their compositions directly, with shrinking that works through them, and no extra dependency is needed. The cost is more code to maintain.

## 7. Defaults don't change numerical results silently

**Decision.** A more accurate method is added as an option, with the existing default kept. For example, `StudentTCopula.spearman_rho()` still returns the Gaussian-copula formula, and `spearman_rho(method="exact")` gives the exact value. Bug fixes that change results are listed under `### Fixed` in the changelog.

**Why.** Research results must be reproducible across minor versions. A user who upgrades should not find that a number in their paper has moved without notice.

**Cost.** Some defaults are less accurate than what the library can compute. Their docstrings say so and point to the better option.

## 8. Breadth around the algebraic core

**Decision.** spxa includes modules beyond the algebra:

- copulas and calibration;
- rates and market conventions;
- volatility surfaces and rough volatility;
- PDE and PIDE solvers;
- stochastic control;
- structure discovery from data (`spxa.discovery`).

These work with the same process objects and the same exactness labels.

**Why.** A research workflow runs from model specification to calibration to pricing to risk. Keeping it inside one exactness-tracking framework means the guarantees survive to the end of the pipeline, rather than stopping at the boundary with another library.

**Cost.** The public surface is large: about 25 subpackages. That means more to document, test and maintain, and quality is not yet uniform across it (see below).

## Known limitations

These follow from the decisions above or are still open:

- **Archimedean sampling is bivariate only.** The Archimedean copula samplers return two columns whatever `dim` is. Some of their `cdf` methods also use only the first two columns. The docstrings say so.
- **Moment propagation is incomplete for compositions.** A composition that leaves the Lévy class, such as fBM plus a Lévy process, is correctly labelled `MOMENT_PROPAGATION`. However, its `cumulants()` raises `NotImplementedError` rather than propagating moments.
- **Docstring coverage is uneven.** It is complete in the twelve packages guarded by `tests/unit/test_docstrings.py`. It is not yet complete in `calibration`, `graph`, `vol`, `zoo`, `discovery` and `core`.
- **Type checking is lenient.** The `mypy` configuration allows untyped definitions, so it catches real type errors without requiring full annotations.

## References

- Sato, K.-I. (1999). *Lévy Processes and Infinitely Divisible Distributions*. Cambridge University Press.
- Carr, P. & Madan, D. (1999). Option valuation using the fast Fourier transform. *Journal of Computational Finance* 2(4), 61–73.
- Fang, F. & Oosterlee, C. W. (2008). A novel pricing method for European options based on Fourier-cosine series expansions. *SIAM Journal on Scientific Computing* 31(2), 826–848.
- Claessen, K. & Hughes, J. (2000). QuickCheck: a lightweight tool for random testing of Haskell programs. *Proc. ICFP*, 268–279.
