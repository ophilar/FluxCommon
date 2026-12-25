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

/** Standard normal probability density and cumulative distribution. */
export function normalPdf(x: number): number;
export function normalCdf(x: number): number;
export function logNormalCdf(z: number): number;
/** For maximized objectives, supply finite incumbent and upper bound and nonnegative standard deviation. */
export function boundedExpectedImprovement(incumbent: number, mean: number, sd: number, upper: number): number;
export function logBoundedExpectedImprovement(incumbent: number, mean: number, sd: number, upper: number): number;
/** Condition a normal distribution with positive variance on a lower-bound observation. */
export function lowerBoundGaussianUpdate(mean: number, variance: number, bound: number): {logLikelihood: number; inverseMills: number; reduction: number; mean: number; variance: number};
export interface ParetoPoint { x: number; y: number }
/** Two maximized objectives; points must be finite. Returns representative nondominated points. */
export function paretoEnvelope<T extends ParetoPoint>(points: readonly T[]): T[];
/** Both objectives normalized to [0,1]; undefined for invalid inputs or absent measured points. */
export function normalizedParetoGap(points: readonly ParetoPoint[], corners: readonly ParetoPoint[]): {cover: number; hypervolume: number; gap: number} | undefined;

export function softWithinGroupSlope(rows: readonly {family: string; coordinate: number; value: number}[], direction: -1 | 1, contrarySlopePenalty: number): number;
export interface GaussianPrediction { mean: number; sd: number }
export interface GaussianFit<T> { logLikelihood: number; predict(point: T): GaussianPrediction; posteriorCovariance(a: T, b: T): number }
export function fitCensoredGaussianSteps<T>(rows: readonly (T & {value: number; censored?: true})[], meanAt: (point: T) => number, covariance: (a: T, b: T) => number, noiseVariance: number): Generator<void, GaussianFit<T>, unknown>;
export interface CovarianceFactor<T> { update(points: readonly T[]): Generator<void, void, unknown>; whiten(values: readonly number[]): number[]; readonly size: number }
export function createCovarianceFactor<T>(kernel: (a: T, b: T) => number, equal: (a: T, b: T) => boolean, jitter: number): CovarianceFactor<T>;

/** Cost must be positive if supplied; log probabilities must be <=0. */
export function logCostAwareImprovement(gap: number, logFeasible: number, logCompletion: number, probeSeconds?: number): number;
export interface AcquisitionScore {
  tier: number; logProbability: number; logGain: number;
  burden: number; seconds: number; preference: number;
}
/** Tier is a nonnegative integer; use -Infinity for zero log-probability and Infinity for unknown cost. */
export function prefersAcquisition(candidate: AcquisitionScore, incumbent: AcquisitionScore | undefined, discovery: boolean): boolean;
/** Nominate initial and evidence-earned further contrasts; attempts are chronological. */
export function frontierContrastGroups<T, R>(frontierResponses: Iterable<{group:T; response:R}>, attemptedGroups: Iterable<T>, pendingGroups: Iterable<T>): T[];
export interface WarmStartSeed { candidateKey: string; probeWallMs: number }
export function selectWarmStart<T, S extends WarmStartSeed>(seeds: readonly S[], eligible: ReadonlyMap<string, T>, availableMs: (point: T) => number, admit: (seed: S) => boolean): {point: T; expectedProbeMs: number} | undefined;

export type GaussianMarginal = {mean: number; sd: number};
export type GaussianInterval = {lower?: number; upper?: number};
/** Log nominal feasibility probability under independent Gaussian marginals. */
export function gaussianRectangleLogProbability(channels: readonly GaussianMarginal[], bounds: readonly GaussianInterval[]): number;
export function gaussianRectangleProbability(channels: readonly GaussianMarginal[], bounds: readonly GaussianInterval[]): number;
export function gaussianNoveltyUpper(channels: readonly GaussianMarginal[], feasible: readonly GaussianInterval[], covered: readonly (readonly GaussianInterval[])[]): number;
export function binaryDecisionEntropy(probability: number): number;

export function paretoCoverGap(frontier: readonly ParetoPoint[], corner: ParetoPoint): number;

export type ParetoBox = {lower: number[]; upper: number[]};
export type GaussianUtilityAxis = {mean: number; sd: number; transform: 'identity'|'survival'|'inverse-exp'};
export function uncoveredParetoBoxes(points: readonly (readonly number[])[], dimensions: number): ParetoBox[];
export function gaussianAxisIntegral(mean: number, sd: number, transform: GaussianUtilityAxis['transform'], lower: number, upper: number): number;
export function expectedParetoGain(boxes: readonly ParetoBox[], channels: readonly GaussianUtilityAxis[]): number;
export function bayesianProbeValue(expectedGain: number, cost: number): number;

export function prepareParetoGain(boxes: readonly ParetoBox[], dimensions: number): (channels: readonly GaussianUtilityAxis[]) => number;

export function conditionalGaussian(second: GaussianUtilityAxis, first: GaussianUtilityAxis, covariance: number, observation: number, lowerBound?: number): GaussianUtilityAxis;
export interface ParetoLookaheadAction { axes: readonly GaussianUtilityAxis[]; cost: number; continuationCost?: number }
export interface ParetoLookaheadValue { oneStep: number; continuation: number; net: number }
export function twoStepParetoValuesSteps(frontier: readonly (readonly number[])[], actions: readonly ParetoLookaheadAction[], covariance: (first: number, second: number, axis: number) => number, fantasyCount?: number, observationMode?: 'exact' | 'first-survival-censored'): Generator<void, ParetoLookaheadValue[], unknown>;

export interface ParetoRefinementOptions { initialFantasyCount: number; maxFantasyCount: number; absoluteTolerance: number; observationMode: 'exact' | 'first-survival-censored'; resolveRanking?: boolean }
export interface ParetoRefinementResult { status: 'no-actions' | 'probe-supported' | 'stop-supported' | 'unresolved'; values: ParetoLookaheadValue[]; fantasyCount: number; history: {fantasyCount: number; maxAbsoluteChange: number | null; bestNet: number}[]; bestIndex: number | null; rankingStable: boolean; optimalityCertified: false }
export function twoStepParetoRefinementSteps(frontier: readonly (readonly number[])[], actions: readonly ParetoLookaheadAction[], covariance: (first: number, second: number, axis: number) => number, options: ParetoRefinementOptions, onStage?: (result: ParetoRefinementResult) => void): Generator<void, ParetoRefinementResult, unknown>;

/** Upper bound with one optional second action, given a remaining-utility ceiling and minimum second cost. */
export function twoStepNetUpperBound(remainingUtility: number, expectedGain: number, firstCost: number, cheapestSecondCost: number): number;

/** Perfect-information ceiling on expected positive gain net of cost. */
export function positiveGainUpperBound(remainingUtility: number, expectedGain: number, cost: number): number;

/** Compiled box-decomposed perfect-information payoff ceiling for independent marginals. */
export function preparePositiveParetoPayoffBound(boxes: readonly ParetoBox[], dimensions: number): (channels: readonly GaussianUtilityAxis[], cost: number) => number;

export interface ThresholdProbeInput {
  size: number;
  seed: number;
  pending: readonly number[];
  observations: readonly {index: number; margin: number}[];
  interpolation?: 'linear' | 'quadratic';
}
export type ThresholdProbeDecision = {passIndex?: number; failIndex?: number} & (
  {index: number; method: 'seed' | 'gallop' | 'linear' | 'quadratic'} |
  {reason: 'observed-boundary' | 'unresolved-boundary' | 'nonmonotone-observations'}
);
export function proposeThresholdProbe(input: ThresholdProbeInput): ThresholdProbeDecision;

export interface JointCovarianceSnapshot {
  readonly axes: readonly string[];
  readonly observations: number;
  readonly mean: readonly number[] | undefined;
  readonly origin: readonly number[] | undefined;
  readonly meanOffset: readonly number[] | undefined;
  readonly centeredSum: readonly (readonly number[])[];
  readonly covariance: readonly (readonly number[])[] | undefined;
}
/** Merge only disjoint, same-scope snapshots from this accumulator contract. */
export function createJointCovarianceAccumulator(axes: readonly string[]): {
  append(row: readonly number[]): boolean;
  merge(snapshot: JointCovarianceSnapshot): boolean;
  snapshot(): JointCovarianceSnapshot;
} | undefined;
export function estimateJointOutcomeCovariance(observations: readonly (readonly number[])[], axes: readonly string[]): {
  axes: string[]; observations: number; mean: number[]; covariance: number[][];
  evidence: 'measured-joint-outcomes'; statisticalCoverage: false;
} | undefined;
export interface ConditionalJointOutcomeEvidence {
  observations: number;
  pairedObservations: number;
  missingObservations: number;
  marginal?: NonNullable<ReturnType<typeof estimateJointOutcomeCovariance>>;
}
export type ConditionalJointOutcomeCovariance = ConditionalJointOutcomeEvidence & (
  {status: 'unidentifiable'; reason: 'insufficient-observed-outcomes' | 'insufficient-paired-degrees-of-freedom' |
    'rank-deficient-paired-predictors' | 'non-finite-numerical-result'} |
  {status: 'available'; joint: Omit<NonNullable<ReturnType<typeof estimateJointOutcomeCovariance>>, 'evidence'> & {
    evidence: 'measured-joint-outcomes' | 'conditional-masked-joint-outcomes'};
    conditional?: { coefficients: number[]; residualDegreesOfFreedom: number; residualVariance: number;
      assumption: 'conditional-target-axis-invariant-given-observed-axes' }}
);
/** Last axis alone may be explicitly undefined. The caller owns conditional transport and paired evidence qualification. */
export function estimateConditionalJointOutcomeCovariance(observations: readonly (readonly (number | undefined)[])[],
  axes: readonly string[]): ConditionalJointOutcomeCovariance | undefined;
export function covarianceToCorrelation(covariance: readonly (readonly number[])[]): number[][] | undefined;
export function evaluateJointGaussianPayoff(options: {
  channels: readonly {mean: number; sd: number}[];
  correlation?: readonly (readonly number[])[];
  covariance?: readonly (readonly number[])[];
  quadratureOrder?: 2 | 3 | 5;
  integrationMethod?: 'gauss-hermite' | 'monte-carlo';
  sampleCount?: number; randomSeed?: string | number; trackMeaningful?: boolean;
  payoff: (draw: readonly number[]) => {gain: number; meaningful?: boolean} | undefined;
}): {
  expectedRawGain: number; expectedMeaningfulGain?: number; feasibleProbability: number;
  meaningfulProbability?: number; scenarios: number;
  /** Present only for Monte Carlo integration with at least two samples. */
  monteCarloStandardError?: {rawGain: number; meaningfulGain?: number};
} | undefined;
export function prepareJointGaussianPayoff(options: {
  dimensions: number;
  correlation?: readonly (readonly number[])[];
  covariance?: readonly (readonly number[])[];
  quadratureOrder?: 2 | 3 | 5;
  integrationMethod?: 'gauss-hermite' | 'monte-carlo';
  sampleCount?: number;
}): ((options: Pick<Parameters<typeof evaluateJointGaussianPayoff>[0], 'channels' | 'randomSeed' | 'trackMeaningful'> &
  ({ payoff: Parameters<typeof evaluateJointGaussianPayoff>[0]['payoff']; payoffPacked?: never } |
   { payoff?: never; /** Read-only transient batch, exactly one row at offset; do not mutate or retain. */
     payoffPacked: (draws: Readonly<Float64Array>, offset: number) => ReturnType<Parameters<typeof evaluateJointGaussianPayoff>[0]['payoff']> })) =>
  ReturnType<typeof evaluateJointGaussianPayoff>) | undefined;
export function paretoHypervolume(frontier: readonly {x: number; y: number}[]): number;
export function marginalHypervolume(point: readonly number[], boxes: readonly ParetoBox[]): number;
export const kernelSha256: string;
export function prepareMarginalHypervolume(boxes: readonly ParetoBox[], dimensions: number): (points: readonly (readonly number[])[]) => Float64Array;
export function marginalHypervolumeBatch(points: readonly (readonly number[])[], boxes: readonly ParetoBox[]): Float64Array;
