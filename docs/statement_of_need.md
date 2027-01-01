# Statement of need

## Summary

spxa is a Python library for research with continuous-time stochastic processes. Processes are algebraic objects: they are added, scaled and time-changed with `+`, `*` and `@`. For Lévy processes, the Lévy–Khintchine triplet, characteristic exponent and cumulants of the result follow in closed form. Every result records how exact it is. When an operation leaves the class where closed forms hold, spxa warns and lowers the label instead of returning an approximation as if it were exact. On top of this core, the same process objects are used for pricing, calibration, sensitivities (Greeks), dependence modelling and structure discovery.

## The problem

Models in quantitative finance and applied probability are often built from parts. Examples:

- a diffusion plus compound Poisson jumps;
- a Brownian motion run on a random business clock (subordination);
- a sum of independent factors with different tail behaviour.

The theory of Lévy processes says exactly how the parts combine (Sato 1999). The triplets of independent Lévy processes add, scaling transforms a triplet, and subordination has a closed-form triplet. In practice, researchers apply these rules by hand. The result is then written out again for each task:

- a characteristic function for Fourier pricing;
- a simulator for Monte Carlo;
- moment formulas for calibration;
- derivatives for Greeks.

Every rewrite is a chance for the versions to disagree. Nothing in hand-written code signals when a composition has left the Lévy class. Adding fractional Brownian motion, a Hawkes process or an Ornstein–Uhlenbeck process driven by Lévy noise breaks the assumptions behind the closed forms, and the code keeps running. The resulting errors are silent: a price or a calibrated parameter that looks plausible and is wrong.

## What spxa provides

- **Process algebra.** `X + Y` (independent sum), `c * X` and `X @ T` (subordination) return new processes. Their triplets, characteristic exponents and cumulants are derived from the operands. The library has 69 processes: Lévy processes, diffusions, stochastic-volatility models, rough and fractional processes, point processes, and rates and credit models. `PROCESS_REGISTRY.md` lists each one with its exactness level and its primary reference.
- **Exactness tracking.** Every process is labelled `EXACT`, `MOMENT_PROPAGATION` or `SIMULATION_ONLY`. Losing a guarantee triggers a `SpxaDegradationWarning`, and asking for a quantity that no longer exists raises `ExactnessError`. Derivatives are labelled `EXACT`, `NUMERICAL` or `STOCHASTIC` according to how they were computed.
- **One definition, several routes.** A computational graph evaluates the same model analytically, by Fourier methods, in batches or by Monte Carlo. Exact derivatives come from forward-mode jets and a reverse-mode tape. `spxa.compile` turns a characteristic exponent into fused NumPy, Numba or JAX kernels, with symbolic gradients.
- **Inverse problems and checks.** `spxa.discovery` searches compositions of primitive processes for those that explain a return series, its summary statistics, or option prices, and ranks them by posterior probability. `spxa.laws` turns identities from the theory into property-based tests that search for counterexamples.
- **The surrounding toolkit.** Copulas, calibration (maximum likelihood, the generalized method of moments, filtering), rates curves and instruments, volatility surfaces, rough volatility, PDE and PIDE solvers and stochastic control all use the same process objects.

## Who it is for

- **Quantitative researchers** building models with jumps, stochastic volatility or time changes, who want pricing, calibration and Greeks derived consistently from one model definition.
- **Applied probabilists and statisticians** working with Lévy and other infinitely divisible models, who want a computational check of derivations: triplets, cumulants, subordination identities.
- **Teachers and students.** The theory guides derive each rule the code implements, and `__story__()` prints the derivation behind a composed process.

spxa is research software. It has not been validated for production trading or regulatory risk reporting.

## Related software

- **QuantLib** is a comprehensive C++ library, with Python bindings, of instruments, models and pricing engines. It is the standard for production pricing. Its models and engines are separate classes. It does not treat processes as algebraic objects or track whether a composed model still has closed forms.
- **`stochastic`** is a Python package for generating sample paths of many standard processes. It focuses on simulation and does not provide characteristic functions, cumulants or pricing.
- **torchsde** and **diffrax** are differentiable SDE solvers for PyTorch and JAX. They integrate user-specified SDEs numerically and provide gradients by adjoint methods. They do not work with Lévy–Khintchine triplets or exactness levels. `spxa.diff` overlaps with them for differentiable simulation. For large-scale neural SDE training they are the better choice.
- **SymPy's `sympy.stats`** supports symbolic probability, including some stochastic processes. It is aimed at symbolic queries rather than numerical pricing, calibration or the Lévy process zoo.

spxa does not replace these. Its contribution is the combination of an algebra of processes, exactness labels that follow every result through the pipeline, and numerical tools built on the same objects.

## Quality assurance

- **Exactness tests.** Each test in `tests/exactness/` compares a closed-form result with a published formula and cites it with an equation or theorem number. A CI gate fails if any of these tests is skipped or marked `xfail`.
- **Mathematical audits.** A separate audit suite checks all 69 processes against theory: cumulants, characteristic functions, martingale properties and positivity.
- **CI.** Tests run on Python 3.10, 3.11 and 3.12 together with `ruff` and `mypy`.

[Design decisions](design_decisions.md) explains these choices and their costs. The [AI policy](https://github.com/Nityahapani/spxa/blob/main/AI_POLICY.md) describes how generative AI is used in development and how its output is reviewed.

## References

- Sato, K.-I. (1999). *Lévy Processes and Infinitely Divisible Distributions*. Cambridge University Press.
- Cont, R. & Tankov, P. (2004). *Financial Modelling with Jump Processes*. Chapman & Hall/CRC.
