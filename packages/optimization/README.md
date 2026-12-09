# Adaptive optimization policy

Dependency-free ES module and TypeScript declarations for domain-independent stopping and probe dispatch. The caller owns the objective, candidate catalogue, evaluator, uncertainty calibration, observation store and resource accounting.

```js
import {decideOptimizationStopping, isOptimizationSearchComplete} from '@fluxcommon/optimization';

const decision = decideOptimizationStopping({
  catalogueSize: 20, resolvedCount: 5,
  searchTimedOut: false, noProbeFitsRemainingBudget: false,
  economicStop: {optimisticAdditionalUtility: 2, minimumEstimatedProbeCost: 3},
});
console.log(decision.reason); // estimated-economic-stop
console.log(isOptimizationSearchComplete(decision)); // false
```

Only use economic estimates in commensurate caller-defined utility units. A calibrated gap bound must cover all remaining eligible candidates and use the same objective units as its tolerance. The policy does not calibrate the bound. A finite catalogue is exhausted only when all coordinates have resolved evidence, including verified infeasibility; transient failures remain unresolved. Exhaustion is not a global optimum certificate outside the catalogue. Search completion and optimality certification are separate. Unknown-cost probes remain eligible when time remains.

Run `npm test` in this directory. The root packaging script tests, packs and verifies the installed artifact offline. Consumers must pin an admitted package artifact; no registry publication is configured. This package includes Gaussian acquisition and censoring primitives and a two-objective normalized Pareto gap. It also includes Gaussian surrogate fitting and incremental covariance factorization. It does not implement a complete adaptive proposal generator, continuous-space search or Python binding. These require measured reuse and consumer integration; retain native numerical solvers and experiment libraries rather than reimplementing them.

The extracted implementation and its adaptations are distributed under the included MIT notice; this does not select a distribution license for the other packages.

## Numerical primitives

For maximization, `boundedExpectedImprovement(incumbent, mean, sd, upper)` and its log counterpart evaluate capped Gaussian improvement with a caller-specified upper bound. The log variant retains ordering for very small probabilities. Inputs are finite with nonnegative standard deviation. `lowerBoundGaussianUpdate` conditions a Gaussian with positive variance on a lower-bound event, preserving the distinction between censored and exact observations. `paretoEnvelope` returns a skyline of finite two-dimensional maximization points. Normalize to the unit square before using `normalizedParetoGap`; it returns the additive cover, missing dominated hypervolume and their maximum, in normalized units (not percentages). Supply all unresolved optimistic corners and validated joint calibration before treating the result as a certificate. These are extracted approximations, not independently certified numerical routines.

## Gaussian surrogate building blocks

`fitCensoredGaussianSteps` fits sequential exact and lower-censored Gaussian sites given immutable observations, caller-owned mean and covariance functions and positive noise variance. Iterate the generator to completion to obtain a predictive mean, standard deviation and approximate log likelihood. The censored update is assumed-density filtering, not an exact jointly censored posterior. Site order matters; preserve protocol order. No automatic hyperparameter fit or calibrated coverage guarantee is implied.

`createCovarianceFactor` caches complete Cholesky rows, retaining the unchanged coordinate prefix after an update; drain each update before predictions. Do not interleave updates, mutate coordinates, or change the kernel/equality/jitter contract while retaining a factor. A positive definite covariance including supplied jitter is required. `softWithinGroupSlope` estimates a within-family slope on a caller-normalized coordinate with an explicit contrary-sign ridge penalty. Domain-specific mean, kernel, priors, channel scaling and cost models remain caller-owned.
