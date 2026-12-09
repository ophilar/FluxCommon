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

Run `npm test` in this directory. The root packaging script tests, packs and verifies the installed artifact offline. Consumers must pin an admitted package artifact; no registry publication is configured. This initial package does not implement a surrogate, proposal generator, continuous-space search or Python binding. These require measured reuse and consumer integration; retain native numerical solvers and experiment libraries rather than reimplementing them.

The extracted implementation and its adaptations are distributed under the included MIT notice; this does not select a distribution license for the other packages.
