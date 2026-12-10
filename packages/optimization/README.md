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

Run `npm test` in this directory. The root packaging script tests, packs and verifies the installed artifact offline. Consumers must pin an admitted package artifact; no registry publication is configured. This package includes Gaussian acquisition and censoring primitives and a two-objective normalized Pareto gap. It also includes Gaussian surrogate fitting and incremental covariance factorization. It also includes hierarchical acquisition ranking and ordered warm-start admission. It does not implement a complete domain-specific proposal loop, continuous-space search. Python access is provided through the batch transport below. These require measured reuse and consumer integration; retain native numerical solvers and experiment libraries rather than reimplementing them.

The extracted implementation and its adaptations are distributed under the included MIT notice; this does not select a distribution license for the other packages.

## Numerical primitives

For maximization, `boundedExpectedImprovement(incumbent, mean, sd, upper)` and its log counterpart evaluate capped Gaussian improvement with a caller-specified upper bound. The log variant retains ordering for very small probabilities. Inputs are finite with nonnegative standard deviation. `lowerBoundGaussianUpdate` conditions a Gaussian with positive variance on a lower-bound event, preserving the distinction between censored and exact observations. `paretoEnvelope` returns a skyline of finite two-dimensional maximization points. Normalize to the unit square before using `normalizedParetoGap`; it returns the additive cover, missing dominated hypervolume and their maximum, in normalized units (not percentages). Supply all unresolved optimistic corners and validated joint calibration before treating the result as a certificate. These are extracted approximations, not independently certified numerical routines.

## Gaussian surrogate building blocks

`fitCensoredGaussianSteps` fits sequential exact and lower-censored Gaussian sites given immutable observations, caller-owned mean and covariance functions and positive noise variance. Iterate the generator to completion to obtain a predictive mean, standard deviation and approximate log likelihood. The censored update is assumed-density filtering, not an exact jointly censored posterior. Site order matters; preserve protocol order. No automatic hyperparameter fit or calibrated coverage guarantee is implied.

`createCovarianceFactor` caches complete Cholesky rows, retaining the unchanged coordinate prefix after an update; drain each update before predictions. Do not interleave updates, mutate coordinates, or change the kernel/equality/jitter contract while retaining a factor. A positive definite covariance including supplied jitter is required. `softWithinGroupSlope` estimates a within-family slope on a caller-normalized coordinate with an explicit contrary-sign ridge penalty. Domain-specific mean, kernel, priors, channel scaling and cost models remain caller-owned.

## Adaptive proposals

Use `logCostAwareImprovement` to compare optimistic gain weighted by nominal feasibility and completion probabilities, optionally divided by predicted evaluation time. Unknown time retains the extracted unweighted acquisition behavior; callers decide when incomplete cost evidence precludes termination. Use `prefersAcquisition` to rank admissible candidates: discovery prioritizes feasibility tier and probability before gain, while improvement prioritizes gain before tier. Both retain constraint burden, evaluation cost and caller-defined coordinate preference as tie-breaks. The caller owns legal candidate enumeration, forecasts, tier definitions, hardware policy and constraint screening. No predicted tier certifies an outcome.

`selectWarmStart` chooses the first seed admitted by the current evidence policy and candidate/time domain. The caller must provide verified ordered seeds with finite nonnegative costs and enforce provenance, source identity and configuration compatibility. It returns only a coordinate and estimated probe duration, never a cached objective or successful trial. Evaluate the selected coordinate afresh.

## Posterior decision information

`gaussianRectangleProbability` integrates an independent Gaussian marginal model over caller-defined intervals. `gaussianNoveltyUpper` estimates an upper bound on feasible novelty by subtracting the largest single-incumbent rectangle coverage; it does not integrate the full union or model inter-channel correlation. `binaryDecisionEntropy` gives Bernoulli entropy in nats. Applying entropy to an approximate novelty probability and dividing by expected evaluation cost is an acquisition heuristic, not a calibrated information-gain or convergence certificate. The consumer owns clipping, bounds, priors, and evaluation costs.

## Python consumers

Build the Python wheel from this same package directory using the root packaging procedure. The wheel bundles the canonical `index.js` from the pinned checkout, together with a small JSON transport; it has no separate numerical implementation. Python 3.10+ and an independently admitted Node.js runtime (CI uses Node 24) are required. Use a single batch per proposal round to amortize subprocess startup; this is not an in-process GPU or low-latency solver. The Python adapter has its own version; the bundled npm package's version is recorded in its packaged package.json. Retain the wheel's source revision and digest with the experiment protocol.

```python
from fluxcommon_optimization import invoke_batch

result = invoke_batch([
    {"operation": "boundedExpectedImprovement", "args": [.9, .9, .1, 1]},
    {"operation": "decideOptimizationStopping", "args": [{
        "catalogueSize": 10, "resolvedCount": 4,
        "searchTimedOut": False, "noProbeFitsRemainingBudget": False,
    }]},
], timeout_seconds=10)
```

The explicit operation allowlist covers pure stopping, Gaussian acquisition, novelty, Pareto and grouped-slope functions. `fitGaussian` additionally accepts one object with `observations` (value and optional censored:true), `trainingMean`, `trainingCovariance` (n by n), `predictionMean`, `predictionCovariance` (m by n), `predictionVariance` (m diagonals) and positive `noiseVariance`. It calls the same censored-Gaussian fitter; the Python evaluator supplies the covariance and prior. It returns log likelihood and predictive marginals. Inputs must be JSON-compatible finite values; omit optional arguments or unbounded interval endpoints. Output infinities are restored to Python floats; undefined becomes None. Runtime and numerical errors propagate. Existing native solvers remain appropriate for tasks outside these shared policies.

## Model construction example

After installing the wheel, run `python packages/optimization/examples/fit_models.py` from the repository root. The example solves a synthetic inverse problem: proposes polynomial coefficient pairs, evaluates their residuals on observed data, fits the shared Gaussian surrogate, and selects the next pair by bounded expected improvement. It uses a finite catalogue and an explicit evaluation budget. It reports a measured incumbent, separate held-out prediction quality, evaluation counts and the shared stopping decision. The exhaustive test establishes correctness on this small synthetic domain; it does not establish sample-efficiency superiority over a native solver. For expensive physical models, first compare equal-budget solutions against the existing native solver on frozen tasks before adopting this search policy.

`search_catalogue` exposes the example's finite-catalogue orchestration to Python consumers. It accepts distinct hashable coordinates, a real normalized-quality evaluator, a caller-defined covariance, an explicit initial index and evaluation budget. It returns the measured incumbent, all measured trials and the shared stopping decision. This is a small-domain reference policy (dense covariance, per-round subprocess batches), not a replacement for scalable native optimization libraries.

### Resumable external evaluations

`propose_catalogue(catalogue, observations, covariance, ...)` exposes one read-only proposal round. Supply ordered pairs of coordinates and actual normalized validation measurements from the consumer's existing audited study. It rejects duplicate, out-of-domain or nonfinite evidence and counts previous observations against the total evaluation budget. Check the returned stopping decision before scheduling the proposed coordinate. The synchronous `search_catalogue` helper calls exactly this function; external trainers can use the same policy with their existing checkpoint and evaluation stores. No model registry or promotion policy is introduced.

### Constraint-aware feasibility search (experimental)

Use `propose_feasible_catalogue` or `search_feasible_catalogue` when evaluations return a vector of physical metrics or signed residuals rather than one bounded quality. Specify finite increasing intervals and one prior mean and positive covariance multiplier per channel. Normalize each metric in caller-owned physical tolerance units. The shared Gaussian fitter conditions each channel separately, and the acquisition maximizes the sum of log interval probabilities; far-tail scores remain distinguishable even where ordinary joint probability underflows. This is an independent-marginal approximation, not a joint Gaussian posterior or a calibrated feasibility certificate. Measured interval membership is the only feasibility evidence. The existing bounded scalar policy and total-budget stopping semantics are unchanged. The synchronous feasibility wrapper reports measured squared interval violation and first feasible evaluation, and retains the full budget for matched-budget comparisons. No production default changes without qualification.

## Bayesian terminal utility

`uncoveredParetoBoxes` partitions normalized nondominated utility space exactly. `expectedParetoGain` integrates the independent Gaussian posterior over the disjoint boxes using analytic clipped linear/exponential moments. `bayesianProbeValue` compares each measurement's expected terminal gain with its own cost, in identical utility units. Maximizing this net value against zero implements a one-step Bayes stopping policy when only observed candidates can be terminal actions. It is not a multi-step optimal stopping certificate or a calibrated global optimum. Consumers own objective transforms, valuation and final qualification.

`prepareParetoGain` compiles a fixed frontier into interval indices so repeated intervals are integrated only once per candidate. Reuse the returned evaluator for successive independent-marginal forecasts until the measured frontier changes. This preserves the exact box decomposition and sum order.

Python wheel 0.5.0 exposes the same terminal utility primitives. Use `evaluate_pareto_probes(frontier, probes, dimensions=..., timeout_seconds=...)` to score a complete batch of independent-marginal forecasts with one compiled measured frontier, one subprocess, and no alternate numerical implementation. Each probe is `{"channels":[{"mean":0.8,"sd":0.1,"transform":"identity"}],"cost":0.02}` for a one-dimensional normalized objective; valid transforms are identity, survival (clipped 1-exp(X)), and inverse-exp (clipped exp(-X)). Costs must be in normalized hypervolume units; convert wall-time or money explicitly in the consumer. Returns expectedGain and netValue per input in input order. A nonpositive best net value may inform a one-step economic stop only if the caller has considered every unresolved legal probe, accounted for missing evidence and adopted that utility; this adapter does not certify convergence or silently replace the constraint feasibility policy. The pure primitives are also available in invoke_batch. The compiled callable itself is not serialized across the process boundary.

The compiled gain evaluator caches Gaussian endpoint moments and exact unchanged marginal distributions between adjacent candidates. It retains the same interval and box sum order and uses bounded per-frontier memory, with no coordinate quantization or changed stopping policy.

### Two-step Bayesian lookahead

`fitCensoredGaussianSteps` exposes conditioned cross-coordinate covariance. `twoStepParetoValuesSteps` adds the expected optimal second-probe net value (or zero to stop) to analytically integrated first-probe value, using deterministic antithetic normal quadrature. It conditions each second coordinate on the first fantasy, adds feasible fantasy outcomes to the frontier, and uses a rate lower-bound event without observing other channels on oversized fantasies. It uses fixed marginal hyperparameters, fixed expected costs, latent observation approximations at clipping boundaries, and the caller's finite shortlist. This is a receding two-step approximation, not a full-domain multistep optimality certificate.

Python wheel 0.6.0 (bundled npm 0.8.1) supports `evaluate_pareto_lookahead(frontier, probes, posterior_covariances, dimensions=..., fantasy_count=..., observation_mode=..., timeout_seconds=...)`. The batch calls the same two-step generator as OS. Covariance shape is [metric channel][candidate][candidate]; input matrices must belong to the same joint posterior as the forecast axes. The transport checks symmetry, marginal variances and pairwise covariance bounds, not full positive semidefiniteness. The caller must supply a valid joint model. The existing `fitGaussian` request optionally accepts a full symmetric `predictionPriorCovariance` with the same diagonal as `predictionVariance`, and returns `posteriorCovariance` in addition to the unchanged marginal forecasts. No full matrix is computed on the original marginal-only path.

Python requires an explicit observation mode: `exact` for observing all latent metric values, or `first-survival-censored` for the media-style oversize event, which observes only a lower bound on the first survival axis. Existing JavaScript calls retain the latter default for compatibility. The shortlist, quadrature resolution, cost and observation assumptions remain consumer-owned. Do not interpret a shortlist stop as a full-catalogue certificate. Independent metric channels remain an approximation; cross-candidate correlation is conditioned within each channel.
