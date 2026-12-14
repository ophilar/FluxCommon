# Universal evaluation and benchmarking

Extend the existing Evaluation contract to arbitrary deterministic or stochastic
algorithms, numerical models and trained models. The shared package owns only
portable comparisons; the consuming platform owns orchestration and persistence.

## Initial API

```python
from fluxcommon_ml_experiments.benchmark import run_benchmark, compare_paired

# Illustrative identity only; real callers hash the complete immutable protocol.
protocol = "a" * 64
cases = {"small": 10, "large": 100}
baseline = run_benchmark("baseline", protocol, cases, lambda n: {"error": n})
candidate = run_benchmark("candidate", protocol, cases, lambda n: {"error": n - 1})
print(compare_paired(baseline, candidate, "error", direction="minimize"))
```

The benchmark runs cases once in the declared order and measures elapsed wall
time, including evaluator work. Evaluators must synchronize asynchronous GPU
work before returning. Declare warmup, repetitions, ordering, input reset,
random seeds and hardware/environment scope in the protocol. Do not interpret
wall time as device kernel time. Use native profilers for device and memory
metrics. Reuse Evaluation for immutable finite measurements. The protocol
digest must bind workload content and case membership, reference evidence,
metric definitions and timing scope, repetition and seed design, and relevant
environment. Candidate identity separately binds code, parameters and artifacts.
Paired comparison refuses unmatched cases, protocols, candidate identities
within a series, and missing metrics. Positive improvement always favors the
candidate; standard deviation is descriptive, not a confidence interval.

## Integration sequence and acceptance

1. Shared core: existing Evaluation and benchmark comparison; test matched
   cases, failure propagation, minimization/maximization, protocol mismatch.
2. Consumer inventory: locate existing benchmark, profiler, test and
   experiment runners and their results. Reuse them rather than replace them.
3. Execution: consumers declare workload and candidate identities, metric
   directions/units, reference, applicable qualification rules and budgets.
   Run expensive work with existing bounded process/GPU scheduling. Publish
   each completed observation independently, including explicit failures and
   unresolved attempts. Reuse run-provenance for external invocations.
4. Persistence: use the consuming platform's existing authoritative data and
   qualification receipts; exact identity binds candidate, protocol, case,
   attempt/repetition and relevant environment. Preserve raw observations and
   derived comparisons. Reuse only eligible evidence. Never substitute
   missing metrics or treat a timeout as a successful result.
5. Automatic execution: lightweight affected-workload checks on changes,
   budgeted comprehensive scheduled checks and protected release qualification.
   Determine invalidation from actual code, artifact, dataset and policy
   dependencies; prevent repeated work and contention. Test crash/resume,
   concurrent workers, changing inputs and policy, and incomplete results.
6. Validate two different real consumers (numerical and optimization/ML).
   Compare against the existing baseline under identical workloads, verify
   independent execution and repeatability, measure overhead and resources.
   Promote only with domain-owned acceptance criteria and sufficient evidence.
7. Extend coverage incrementally and retire duplicate paths after equivalence.
   Report per-project algorithm coverage and unqualified or blocked cases.

Keep optimization and evaluation separate: a search may select on validation
evidence; protected test evaluation is independent. Never select a model from
the protected test set. Use existing Pareto utilities where applicable; do not
impose a weighted score or generic acceptance threshold. Statistical inference,
resource scheduling, storage and automatic triggers are subsequent integration
work, not claims of this first API.

Run the package's existing unittest discovery to verify the new API.

## Automatic first workload

The existing package unittest discovery runs `test_calibration_benchmark.py`.
It compares the production recall-constrained threshold selector with a direct
exhaustive labeled-score oracle on 12 deterministic synthetic workloads at
three sizes and two recall floors. Cutoff and precision must agree exactly.
The JSON timing summary is diagnostic, not a speed gate or reusable production
receipt; it includes threshold-count construction and uses a single run per
case. No hardware-independent speedup is asserted. Actual deployment,
resource qualification, repeated paired timing and ledger ingestion remain
consumer-owned. The existing package build script already invokes discovery.
