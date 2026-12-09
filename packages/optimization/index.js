/** Domain-independent search termination and dispatch. See LICENSE. */
/** A stopped search is complete only when its catalogue was exhausted or a calibrated gap bound was met. */
export function isOptimizationSearchComplete(decision) {
  return decision.reason === 'catalogue-exhausted' || decision.reason === 'near-optimal-certified'
}

export function decideOptimizationStopping(input) {
  if (!Number.isInteger(input.catalogueSize) || input.catalogueSize < 0) {
    throw new Error('catalogueSize must be a non-negative integer')
  }
  if (!Number.isInteger(input.resolvedCount) || input.resolvedCount < 0 || input.resolvedCount > input.catalogueSize) {
    throw new Error('resolvedCount must be an integer within the catalogue')
  }
  const bound = input.calibratedOptimalityGapUpperBound
  const tolerance = input.optimalityGapTolerance
  const hasCalibratedBound = Number.isFinite(bound) && bound >= 0 && Number.isFinite(tolerance) && tolerance >= 0
  if (hasCalibratedBound && bound <= tolerance) {
    return { shouldStop: true, reason: 'near-optimal-certified', optimalityCertified: true, certification: 'calibrated-bound' }
  }
  if (input.searchTimedOut) {
    return { shouldStop: true, reason: 'operational-budget', optimalityCertified: false, certification: 'operational-only' }
  }
  if (input.noProbeFitsRemainingBudget) {
    return { shouldStop: true, reason: 'no-probe-fits-remaining-budget', optimalityCertified: false, certification: 'operational-only' }
  }
  if (input.economicStop && input.resolvedCount < input.catalogueSize &&
      Number.isFinite(input.economicStop.optimisticAdditionalUtility) && input.economicStop.optimisticAdditionalUtility >= 0 &&
      Number.isFinite(input.economicStop.minimumEstimatedProbeCost) && input.economicStop.minimumEstimatedProbeCost > 0 &&
      input.economicStop.optimisticAdditionalUtility <= input.economicStop.minimumEstimatedProbeCost) {
    return { shouldStop: true, reason: 'estimated-economic-stop', optimalityCertified: false, certification: 'operational-only' }
  }
  if (input.noPredictedFeasibleCoordinate && input.resolvedCount < input.catalogueSize) {
    return { shouldStop: true, reason: 'no-predicted-feasible-coordinate', optimalityCertified: false, certification: 'not-available' }
  }
  if (input.resolvedCount === input.catalogueSize) {
    return { shouldStop: true, reason: 'catalogue-exhausted', optimalityCertified: false, certification: 'catalogue-only' }
  }
  return { shouldStop: false, reason: 'unresolved-measurements', optimalityCertified: false, certification: 'not-available' }
}
/** An operational check, never a guarantee of runtime or search optimality. */
export function dispatchBudgetBlock(remainingMs, expectedProbeMs) {
  if (remainingMs <= 0) return 'deadline'
  if (expectedProbeMs !== undefined && Number.isFinite(expectedProbeMs) && expectedProbeMs > remainingMs) {
    return 'predicted-no-fit'
  }
}
