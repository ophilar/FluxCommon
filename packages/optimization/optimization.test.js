import {test} from 'node:test';
import assert from 'node:assert/strict';
import {decideOptimizationStopping, isOptimizationSearchComplete, dispatchBudgetBlock} from './index.js';

const input = {catalogueSize: 10, resolvedCount: 4, searchTimedOut: false, noProbeFitsRemainingBudget: false};
test('all stop reasons and certificate semantics', () => {
  const cases = [
    [{}, 'unresolved-measurements', false, false, 'not-available', false],
    [{resolvedCount: 10}, 'catalogue-exhausted', true, false, 'catalogue-only', true],
    [{searchTimedOut: true}, 'operational-budget', true, false, 'operational-only', false],
    [{noProbeFitsRemainingBudget: true}, 'no-probe-fits-remaining-budget', true, false, 'operational-only', false],
    [{noPredictedFeasibleCoordinate: true}, 'no-predicted-feasible-coordinate', true, false, 'not-available', false],
    [{economicStop: {optimisticAdditionalUtility: 100, minimumEstimatedProbeCost: 100}}, 'estimated-economic-stop', true, false, 'operational-only', false],
    [{calibratedOptimalityGapUpperBound: 0.02, optimalityGapTolerance: 0.05}, 'near-optimal-certified', true, true, 'calibrated-bound', true],
  ];
  for (const [patch, reason, shouldStop, optimalityCertified, certification, complete] of cases) {
    const result = decideOptimizationStopping({...input, ...patch});
    assert.deepEqual(result, {shouldStop, reason, optimalityCertified, certification});
    assert.equal(isOptimizationSearchComplete(result), complete);
  }
});
test('invalid bounds and uneconomic costs do not imply completion', () => {
  for (const patch of [
    {economicStop: {optimisticAdditionalUtility: 101, minimumEstimatedProbeCost: 100}},
    {economicStop: {optimisticAdditionalUtility: 0, minimumEstimatedProbeCost: 0}},
    {economicStop: {optimisticAdditionalUtility: NaN, minimumEstimatedProbeCost: 1}},
    {calibratedOptimalityGapUpperBound: Infinity, optimalityGapTolerance: 0.05},
    {calibratedOptimalityGapUpperBound: -1, optimalityGapTolerance: 0.05},
    {calibratedOptimalityGapUpperBound: 0.06, optimalityGapTolerance: 0.05},
  ]) assert.equal(decideOptimizationStopping({...input, ...patch}).shouldStop, false);
});
test('catalogue count validation', () => {
  for (const patch of [{catalogueSize: -1}, {catalogueSize: 1.5}, {resolvedCount: -1}, {resolvedCount: 11}, {resolvedCount: 1.5}])
    assert.throws(() => decideOptimizationStopping({...input, ...patch}));
});
test('dispatch uses fresh wall time and preserves unknown-cost exploration', () => {
  assert.equal(dispatchBudgetBlock(579, 53173), 'predicted-no-fit');
  assert.equal(dispatchBudgetBlock(579, 579), undefined);
  assert.equal(dispatchBudgetBlock(579), undefined);
  assert.equal(dispatchBudgetBlock(0), 'deadline');
});

test('complete catalogue evidence takes precedence over operational stop flags', () => {
  for (const flags of [
    {searchTimedOut: true},
    {noProbeFitsRemainingBudget: true},
    {searchTimedOut: true, noProbeFitsRemainingBudget: true},
  ]) {
    const exhausted = decideOptimizationStopping({...input, ...flags, resolvedCount: 10});
    assert.deepEqual(exhausted, {shouldStop: true, reason: 'catalogue-exhausted', optimalityCertified: false, certification: 'catalogue-only'});
    assert.equal(isOptimizationSearchComplete(exhausted), true);
    const partial = decideOptimizationStopping({...input, ...flags});
    assert.equal(partial.reason, flags.searchTimedOut ? 'operational-budget' : 'no-probe-fits-remaining-budget');
    assert.equal(isOptimizationSearchComplete(partial), false);
    const certified = decideOptimizationStopping({...input, ...flags, resolvedCount: 10,
      calibratedOptimalityGapUpperBound: 0, optimalityGapTolerance: 0});
    assert.equal(certified.reason, 'near-optimal-certified');
    assert.equal(certified.optimalityCertified, true);
  }
});
