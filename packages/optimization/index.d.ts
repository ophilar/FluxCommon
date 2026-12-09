export type OptimizationStoppingReason =
  | 'catalogue-exhausted'
  | 'operational-budget'
  | 'no-probe-fits-remaining-budget'
  | 'no-predicted-feasible-coordinate'
  | 'estimated-economic-stop'
  | 'unresolved-measurements'
  | 'near-optimal-certified'

export interface OptimizationStoppingInput {
  catalogueSize: number
  resolvedCount: number
  searchTimedOut: boolean
  noProbeFitsRemainingBudget: boolean
  noPredictedFeasibleCoordinate?: boolean
  /** Utility and cost must be expressed in the same caller-defined units. */
  economicStop?: { optimisticAdditionalUtility: number; minimumEstimatedProbeCost: number }
  /** A calibrated upper confidence bound for the remaining gap, if available. */
  calibratedOptimalityGapUpperBound?: number
  /** Maximum acceptable gap in the same objective units as the bound. */
  optimalityGapTolerance?: number
}

export interface OptimizationStoppingDecision {
  shouldStop: boolean
  reason: OptimizationStoppingReason
  optimalityCertified: boolean
  /** Explicitly explains why no convergence claim was made. */
  certification: 'calibrated-bound' | 'catalogue-only' | 'operational-only' | 'not-available'
}

export function isOptimizationSearchComplete(decision: OptimizationStoppingDecision): boolean;
export function decideOptimizationStopping(input: OptimizationStoppingInput): OptimizationStoppingDecision;
export function dispatchBudgetBlock(remainingMs: number, expectedProbeMs?: number): 'deadline' | 'predicted-no-fit' | undefined;
