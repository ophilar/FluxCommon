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

Run `npm test` in this directory. The root packaging script tests, packs and verifies the installed artifact offline. Consumers must pin an admitted package artifact; no registry publication is configured. The package provides Gaussian acquisition and censoring, a normalized two-objective Pareto gap, Gaussian surrogate fitting, incremental covariance factorization, hierarchical acquisition ranking and ordered warm-start selection. Callers supply the domain-specific proposal loop and continuous-space search. Python access uses the batch transport described below. Keep native numerical solvers and experiment libraries; measure the benefit of integration before replacing existing code.

The extracted implementation and its adaptations are distributed under the included MIT notice; this does not select a distribution license for the other packages.

## Numerical primitives

For maximization, `boundedExpectedImprovement(incumbent, mean, sd, upper)` and its log counterpart evaluate capped Gaussian improvement with a caller-specified upper bound. The log variant retains ordering for very small probabilities. Inputs are finite with nonnegative standard deviation. `lowerBoundGaussianUpdate` conditions a Gaussian with positive variance on a lower-bound event, preserving the distinction between censored and exact observations. `paretoEnvelope` returns a skyline of finite two-dimensional maximization points. Normalize to the unit square before using `normalizedParetoGap`; it returns the additive cover, missing dominated hypervolume and their maximum, in normalized units (not percentages). Supply all unresolved optimistic corners and validated joint calibration before treating the result as a certificate. These are extracted approximations, not independently certified numerical routines.

## Gaussian surrogate building blocks

`fitCensoredGaussianSteps` fits sequential exact and lower-censored Gaussian sites given immutable observations, caller-owned mean and covariance functions and positive noise variance. Iterate the generator to completion to obtain a predictive mean, standard deviation and approximate log likelihood. The censored update is assumed-density filtering, not an exact jointly censored posterior. Site order matters; preserve protocol order. No automatic hyperparameter fit or calibrated coverage guarantee is implied.

`createCovarianceFactor` caches complete Cholesky rows, retaining the unchanged coordinate prefix after an update; drain each update before predictions. Do not interleave updates, mutate coordinates, or change the kernel/equality/jitter contract while retaining a factor. A positive definite covariance including supplied jitter is required. `softWithinGroupSlope` estimates a within-family slope on a caller-normalized coordinate with an explicit contrary-sign ridge penalty. Domain-specific mean, kernel, priors, channel scaling and cost models remain caller-owned.

### Streaming complete joint covariance

`createJointCovarianceAccumulator(axes)` maintains complete measured vector moments in O(d²) memory and per-row arithmetic; `append` returns false on malformed or nonrepresentable updates without mutating the previous state. `merge(snapshot)` combines disjoint, same-scope accumulator snapshots using Pébay's centered-sum correction; callers own membership, scope and non-overlap. Snapshots preserve the translated origin and mean offset to avoid large-common-offset rounding during merges. Zero observations have no mean and fewer than two have no sample covariance. The existing batch complete covariance wrapper preserves its qualified two-pass reduction order. Use the streaming accumulator explicitly; tiny floating-point changes in rank-deficient correlations must be qualified in downstream acquisition before migrating batch consumers. Conditional QR remains a separate qualified-pair calculation.
### Joint covariance with one partially observed axis

`estimateJointOutcomeCovariance(rows, axes)` retains the original complete, finite-row sample covariance contract. `estimateConditionalJointOutcomeCovariance(rows, axes)` is separate: only the last axis may explicitly be `undefined`. All rows contribute their always-observed coordinates X to the measured marginal covariance S; only finite, caller-qualified paired rows fit the optional axis E. With no missing values the joint result is exactly the original estimator. With missing values, conditional linear mean and residual variance use centered, column-scaled, rank-revealing Householder QR. A full-rank paired predictor design and positive paired residual degrees of freedom (n - d - 1) are required. The model joint covariance is the PSD block `[S, Sβ; βᵀS, βᵀSβ + σ²]`, with the predicted optional-axis mean evaluated at the full observed marginal mean. No missing outcome is fabricated or added to the paired evidence. The result includes observed, paired and missing counts, the actual measured marginal, a conditional evidence label and its explicit assumption (conditional optional-axis relationship invariant across paired/unpaired scopes). The caller must establish that this assumption and actual optional-axis evidence are appropriate for its target context; missingness alone cannot establish transportability or statistical coverage. If the conditional model is unidentifiable, the measured marginal remains available without a joint result; invalid inputs return `undefined`. The existing Gaussian payoff API can consume the joint covariance as a dependence estimate, not a calibration or stopping certificate.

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

### Independent one-axis numerical qualification

The installed Python 0.6.0 wheel built at `7136342d1ed775098c849d90601d4012a4e64751` passed packaging CI [48482490218](https://github.com/ophilar/FluxCommon/actions/runs/48482490218). The downloaded artifact SHA-256 matched the published digest `1126384eb1d3d81a6abf465994bf80a4dfc233b6265086b10ecbcd8d20b266cf`. An isolated Python 3.13.5 / Node 22.16.0 / SciPy 1.17.0 / NumPy 2.3.5 run compared eight fixed two-action, one-axis exact-observation cases with independent nested SciPy quadrature (Gaussian survival integral and conditional continuation). Both action values were compared in every case. Reproduce the oracle with [examples/qualify_lookahead.py](examples/qualify_lookahead.py) using the admitted wheel and SciPy; the example emits all case inputs and outputs as JSON, not a second optimization implementation.

| Fantasies | Maximum absolute net-value error | Stop/probe agreement | Total wall seconds (8 batches) |
| ---: | ---: | ---: | ---: |
| 16 | 0.007172952 | 7/8 | 0.492 |
| 64 | 0.000764910 | 8/8 | 0.511 |
| 256 | 0.000154088 | 8/8 | 0.511 |
| 1024 | 0.000034779 | 8/8 | 0.759 |

Maximum one-step absolute error across the panel was 3.74e-8. For the near-stop case (incumbent 0.5, two identical Gaussian marginals with mean 0.45, SD 0.25, correlation -1 and each cost 0.108), independent integration found net value +0.00629669, but 16 fantasies returned approximately -0.00087626, reversing the decision. Higher counts agreed in these cases; the observed errors are not rigorous bounds or general convergence guarantees. Wall times include per-batch subprocess startup. This is an exploratory one-dimensional oracle, not a held-out application benchmark; multi-axis censoring, full shortlist coverage, and actual end-to-end performance still need qualification. Keep existing production policies unchanged pending consumer-specific error and cost validation.

### Adaptive numerical refinement (experimental)

JavaScript 0.9.0 and Python 0.7.0 expose `twoStepParetoRefinementSteps` / `refine_pareto_lookahead`. Supply an even initial fantasy count, a maximum on its doubling schedule (at least four times the initial count), an explicit absolute normalized utility tolerance and observation mode. The implementation accumulates nested Halton/antithetic prefixes without recomputing completed fantasies. Two successive maximum changes over all action net values must be within the tolerance, and the estimated best net must exceed the tolerance in magnitude, before the sign is supported. A best-action gap greater than twice the tolerance additionally marks the ranking numerically stable. Otherwise report `unresolved` at the maximum. The returned history retains counts, maximum changes and best estimated net. These are empirical numerical stability diagnostics, not error bounds, a calibrated stopping rule, or evidence of global optimality. Even `stop-supported` does not authorize a production stop; unseen actions, modeling error, and quadrature error remain consumer responsibilities. Fixed-count calls retain their original interface and summation order. No consumer defaults change.

### Multidimensional refinement qualification (exploratory)

Packaging CI [48483401483](https://github.com/ophilar/FluxCommon/actions/runs/48483401483) passed for `191090bc6751c7ba4a42d3228de08b73b64f496d`. Installed wheel 0.7.0 from artifact 16370674336; ZIP SHA-256 matched `69ac3dd268235911674300ef8e936dc9e4fdee6b7dbad9b0c282d8563d14922f`. Actual isolated execution: Python 3.13.5, Node 22.16.0, NumPy 2.3.5, SciPy 1.17.0. Independent reference: inclusion-exclusion of dominated rectangles with analytic truncated Gaussian moments, integrated using four independently scrambled Sobol sequences of 65,536 samples each. Eight cases used two or three identity-transformed objectives and two or three actions with independent channels and valid cross-candidate covariance. Reproduce using [examples/qualify_multiaxis_lookahead.py](examples/qualify_multiaxis_lookahead.py), a reformatted equivalent of the executed script. Maximum observed spread between reference scrambles was 3.63e-6; this is not a rigorous reference error bound.

| Method | Max absolute action-value difference vs reference | Sign agreement |
| --- | ---: | ---: |
| Fixed 16 | 0.014196890 | 8/8 |
| Fixed 64 | 0.004413551 | 8/8 |
| Fixed 256 | 0.001546755 | 8/8 |
| Fixed 1024 | 0.000431120 | 8/8 |
| Adaptive 16–1024, tolerance .001 | 0.001321132 | 8/8 supported |

Adaptive resolution across the eight cases: 512, 64, 64, 64, 128, 256, 512, 512 (2,112 fantasies per first-action aggregate of case resolutions, versus 8,192 at fixed 1,024). Measured adaptive batch wall-time total 0.536 s; the sum of all four fixed-resolution batches per case was 2.589 s (not a matched single-resolution runtime comparison). The adaptive error exceeded the requested tolerance on one case despite sign agreement. Thus consecutive refinement stability does not imply absolute accuracy. The earlier one-axis false stop was reproduced: 16 fantasies gave -0.000876261; adaptive refinement supported probing at 256 fantasies with net +0.006294376.

A separate exploratory boundary stress test selected four rounded costs around a reference zero obtained by root finding on the first case. The following are actual measured results at the maximum resolution, not independent held-out cases:

| Cost per action | Reference best net | Adaptive best net | Status |
| ---: | ---: | ---: | --- |
| .124614 | +.001901288 | +.001523824 | probe-supported |
| .125914 | +.000252924 | -.000124813 | unresolved |
| .126314 | -.000253498 | -.000631682 | unresolved |
| .127614 | -.001896857 | -.002274392 | stop-supported |

The two near-zero cases remained unresolved, including a raw sign reversal. These measurements concern exact observation with identity utility axes only; censored and exponential axes, larger shortlists, runtime cost, and actual application-level search performance remain open. No certified error bounds or production stopping changes follow from this panel.

### Exponential utilities and censored-event qualification

Tested the same checksum-verified Python 0.7.0 wheel (artifact 16370674336, SHA-256 `69ac3dd268235911674300ef8e936dc9e4fdee6b7dbad9b0c282d8563d14922f`) with Python 3.13.5, Node 22.16.0, NumPy 2.3.5 and SciPy 1.17.0. The independent reference uses inclusion-exclusion, analytic truncated-normal and lognormal moments, four scrambled Sobol sequences of 32,768 samples, and separate integration of the censored-event branch. It compares the moment-matched Gaussian approximation with the actual truncated latent mixture (choose the second action after averaging over the unobserved first value). The following six exploratory cases completed. The final higher-cost eight-action stress attempt timed out and is excluded. The first five cases have complete fixed-resolution timing and error summaries; the sixth is a cost-stress repeat of the third, not an independent sample. Reproduce with [examples/qualify_censored_lookahead.py](examples/qualify_censored_lookahead.py), reformatted from the executed script, printing each finished case immediately.

| Case | Adaptive fantasies | Reference best net (moment approximation) | Adaptive status | Maximum absolute action-value error |
| --- | ---: | ---: | --- | ---: |
| Two exponential axes, exact | 512 | .11901208 | probe-supported | .000314276 |
| Two exponential axes, censored | 1024 | .11901268 | probe-supported | .000176184 |
| Frequent censoring, 3 actions | 256 | .01528337 | probe-supported | .000073838 |
| Three axes, 3 actions | 512 | .04404364 | probe-supported | .000178311 |
| Three axes, 8 actions | 64 | .00774091 | probe-supported | .000492120 |
| Frequent censoring, higher costs | 64 | -.02242945 | stop-supported | .000021262 |

All six supported signs agreed with both reference calculations. Maximum observed difference attributable to Gaussian moment matching of the censored event was .000082247 (not a bound). The first five cases used 2,368 aggregate fantasies per first-action resolution versus 5,120 at fixed 1,024, with .531 s adaptive batch wall time versus 1.072 s fixed 1,024 batch wall time (includes Python/Node process transport). Maximum absolute net error for fixed 16/64/256/1,024 was .005083094/.002240593/.000820105/.000234465 respectively; maximum observed reference scramble spread was .000004561. These are small synthetic two-step panels with at most eight candidates, not a full-title performance claim or an error certificate. In particular the tested production consumer still uses 16 fantasies and a restricted shortlist; choosing a production tolerance in normalized hypervolume units requires a real consumer budget and full replay. Do not transfer a synthetic tolerance silently. Native simulation and model-training performance remain unqualified.

The 0.9.1 JavaScript evaluator retains the incumbent box partition and subtracts only the current feasible fantasy. Censored fantasies for one first action all reveal the same event; their conditional continuation is computed once across refinement stages. The accumulation order is preserved. This is an algebraic reuse optimization, not a change of quadrature, modeling assumptions, or production policy.

### Independent-action continuation pruning

JS 0.9.2 skips a second action with zero cross-coordinate covariance across all utility channels when its unconditional one-step net value is strictly below the best conditional continuation (with a floating-point safety margin). Conditional marginals are unchanged and the measured frontier only grows, so expected gain cannot increase. Correlated actions still receive full evaluation. This preserves the same finite-horizon objective and quadrature; it is not a new exploration heuristic.

### Optional second-action utility bound

JS 0.9.3 exposes `twoStepNetUpperBound(U,g,c1,c2)`. With total remaining utility U, expected first gain g, first cost c1 and a lower bound c2 on the cost of any second action, the two-step net value is at most `g-c1 + max(0,U-c2)*(1-g/U)` for U>0. This follows from the chord bound on the convex continuation ceiling `max(0,U-G-c2)` for first realized gain G in [0,U]. It accounts for the option to abstain from the second action. It is a mathematical bound conditional on the supplied utility/cost expectations and can be loose; approximate marginal integration and model misspecification are not certified by it. Consumers must not substitute it for a measured speed or quality guarantee.

JS 0.9.4 adds `positiveGainUpperBound(U,g,c) = g max(0,1-c/U)` (zero if U=0). The chord of the convex positive part bounds the expected payoff of clairvoyantly choosing an action after seeing its realized gain. Conditional expected positive payoff is bounded by this via Jensen's inequality; summing ceilings over alternative second actions bounds the maximum over them. This reasoning requires a coherent joint probability model. Moment-matched censored approximations need not preserve the exact conditional-expectation identity; the bound is not a certified bound on every numerical approximation.

JS 0.9.5 adds a box-decomposed perfect-information ceiling. Allocate cost proportionally to each disjoint uncovered rectangle; bound the positive payoff of the sum by the sum of positive payoffs. In each rectangle use the minimum of the shifted-interval marginal product bounds and the previous chord bound. For independent utility marginals this is no looser than the original chord and requires no joint fantasies. Approximate Gaussian integration, censoring and model error remain outside the proof. Its additional integral work is intended for experimental coverage refinement, not automatically for every production coordinate.


### Python distribution identity (0.7.1)

The Python distribution embeds the canonical JS engine, not an independently versioned implementation. JS revisions 0.9.1–0.9.5 had changed the wheel payload while retaining distribution version 0.7.0. Advance the Python patch version to 0.7.1 for the JS 0.9.5 payload, without changing the implementation or Python public interface. Future changes to the bundled engine, transport, or Python API require a distinct Python distribution version as well; exact commit and artifact checksums remain the admission authority. Existing releases and historical evidence are preserved.

Actual compatibility check before the metadata-only bump: [package CI 48499336655](https://github.com/ophilar/FluxCommon/actions/runs/48499336655) passed at fc39057710fb53ca000d3378e36369e04a1d5e9a. Verified artifact 16380770942 ZIP SHA-256 `a9585dbab96f0c10d09fcf286e896907f2c3d4504a7e311d111539f562f3eaad`; optimization wheel SHA-256 `cff3c750f169f8f04a1b85db7923fb6486cbe88ac29c692ee7dc8c5882aaf767`. Installed separately and replayed the previously measured three-seed, twelve-coordinate classifier development panel using the same six-evaluation budget, priors, covariance, starting coordinates and development scores. All 21 scalar proposal and budget-stop receipts matched the previously installed JS 0.9.1 wheel exactly; all three selected scores remained 0.9724775343881322, 0.9665831324400598, and 0.9628324464125841. This is compatibility evidence for the scalar proposal path, not a new classifier training run or qualification of the newer optional lookahead bounds. Consumers must verify the newly built 0.7.1 artifact before advancing their pins. No existing consumer defaults or data are changed.

## Experimental discrete threshold search

`proposeThresholdProbe({size, seed, pending, observations, interpolation})` proposes one legal unobserved index on a finite ordered grid. Signed margins are finite, with zero or positive passing and negative failing; the assumed feasibility transition is pass-to-fail as index increases. The caller supplies the grid mapping, seed, comparable margins and pending indices, excluding failed, censored or unavailable evaluations unless they provide a valid exact margin. Unbracketed searches gallop; bracketed searches use normalized linear interpolation or a guarded monotone quadratic interpolant. Interpolation predicts only the next probe, never a successful measurement. Contradictory observed signs report nonmonotone observations; a missing interior probe reports unresolved boundary. Observed-boundary is conditional on monotonicity, not proof that unmeasured points are infeasible or dominated. Do not replace multiobjective acquisition or stopping with this routine. The Python batch bridge exposes the same function.

Inspiration: [encbench search](https://github.com/scottlaird/videoencoder/blob/9b4f1dc89adecf8d48d9b0d59541ddc0ceb563af/internal/bench/search.go#L99-L233), [ab-av1 CRF search](https://github.com/alexheretic/ab-av1/blob/20e015021c8995047ae75017c5483b4b930af93d/src/command/crf_search.rs). This is an independently implemented, narrower proposal primitive with bracket-local normalization and bisection of the interpolant, not an upstream port. It omits extrapolation, batch proposals and inferred early closure. The same function was exercised on 10,292 exhaustive small synthetic grid/seed/curve cases (both interpolation modes, grids 1–40, linear and sign-preserving curved margins); all returned the correct observed boundary within at most nine probes. Four additional edge checks covered contradiction, unavailable interior, extreme finite margins and an exact quadratic crossing. These results establish synthetic behavior only, not media-specific monotonicity or comparative efficiency. Consumer integration and package-level verification remain required.

### Measured frontier contrasts (experimental)

`frontierContrastGroups(frontierResponses, attemptedGroups, pendingGroups)` nominates a measured frontier group with one attempted coordinate and remaining legal probes. Further refinement is earned only when every attempt in that group has a distinct surviving frontier response, and another group has been attempted since the group's last attempt. Thus repeated, failed or dominated responses do not earn extra refinement priority; interleaving avoids consecutive discretionary refinements. The caller supplies a stable group and exact comparable response identity for each measured frontier member, chronological group entries for each distinct attempted coordinate, and currently eligible pending groups. The function deduplicates response identities within each group and preserves the supplied frontier order. It assigns priority only, never excludes coordinates or certifies convergence. Normal acquisition remains available even for groups without refinement credit. No parameter direction, objective, numeric tolerance or application-specific assumptions are embedded. JSON-compatible group and response identifiers work through the Python bridge. Matched-budget comparative qualification is required before adoption.


### Ordered exact continuation evaluation (experimental)

JS 0.9.8 evaluates correlated second actions before independent actions ordered by their existing unconditional upper bound. It stops independent integration when the remaining ordered bounds are strictly below the best continuation with the existing numerical margin. Dominated and zero-volume fantasies reuse the incumbent integral; unchanged independent marginals reuse their exact one-step value. Censored events with zero survival-channel cross covariance likewise preserve all second-action marginals. The action space, quadrature sequence, accumulation order and objective remain unchanged. Python distribution identity advances to 0.7.4. Runtime and consumer equivalence qualification are required before changing consumer pins.


### Continuation-only computation and numerical ranking

JS 0.9.9 optionally charges a nonnegative `continuationCost` on a second action, never its first-step utility. This permits a consumer to account for the expected cost of its next optimization decision without charging already-sunk computation again. The default action and refinement behavior is unchanged. `resolveRanking` continues positive-sign refinement while the ranking remains unresolved, up to the existing numerical limit; an optional stage callback reports only complete nested stages, permitting a caller to stop refinement on its own measured compute budget. Numerical stability remains distinct from a convergence certificate. Python distribution advances to 0.7.5.

### Correlated posterior payoffs

Use `estimateJointOutcomeCovariance` on complete numeric observations with explicit axes, then
`evaluateJointGaussianPayoff` with marginal means/standard deviations and a correlation or covariance
matrix. Integration uses one shared latent standard-normal vector per draw. The callback returns
the candidate's gain and optional materiality result, or `undefined` for infeasible draws.
Quadrature and seeded Monte Carlo estimate expectations, not convergence or acceptance.
The caller owns domains, preference and the decision policy. For deterministic gains,
`marginalHypervolume` accepts disjoint boxes from `uncoveredParetoBoxes`.

### Portable compiled numerical backend

The shared marginal hypervolume and Gaussian latent-to-outcome transforms
execute through the single Rust kernel in `kernels.rs`. The package's generated
`kernels.wasm.js` embeds the portable wasm32 artifact, so an ESM consumer needs
neither filesystem access nor browser fetch configuration. Node and browsers
must provide WebAssembly and `atob`; initialization errors are explicit, with
no silently selected JavaScript numerical fallback. The callback, random
generator, quadrature order, integration weights and payoff summation remain
under the shared evaluator's existing contract. A completed batch is copied
out of the module's private scratch memory before objective callbacks run,
including callbacks that re-enter the kernel.

The package includes the embedded artifact in both npm and existing Python
transport distributions. The latter continues to launch the Node bridge; it
does not add a Python dependency to a JavaScript consumer.

Use the rustc version pinned in `package.json` with the
`wasm32-unknown-unknown` target installed:

```sh
npm run build:wasm
npm run verify:wasm
npm test
```

The verification command must rebuild byte-identical embedded bytes. It
uses portable IEEE floating-point arithmetic in the same operation order,
without architecture-specific intrinsics or fast math. Bounded WASM buffers
are internal numerical transport, not a new search policy. Use
`prepareMarginalHypervolume(boxes, dimensions)` to reuse validated immutable
box geometry and evaluate an array of points in a batch;
`marginalHypervolumeBatch` is the convenience one-batch variant. The scalar
`marginalHypervolume` uses that same compiled implementation. Input vectors
must be finite and dimensionally consistent. JavaScript implementations in
tests are parity oracles only.

Release qualification requires identical artifact SHA and exact seeded
parity on Windows, Linux and macOS, on x86-64 and ARM64. The existing
cross-OS CI job verifies artifact rebuild and Node tests; its concrete
runner architectures must be recorded, and ARM64 runners added or supplied
for any missing target combinations before a multi-architecture release
claim. Test installed npm tarballs and the existing Python transport wheel;
browser-compatible ESM loading must be verified without Node globals. The
staged local qualification is Windows x64 only, not a six-target claim.
