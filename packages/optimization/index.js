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

export function normalCdf(x) {
  // A&S 26.2.17; error below 7.5e-8.
  const t = 1 / (1 + 0.2316419 * Math.abs(x))
  const tail = normalPdf(x) * t * (0.319381530 + t * (-0.356563782 +
    t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))))
  return x < 0 ? tail : 1 - tail
}

export function normalPdf(x) {
  return Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI)
}

function improvementAt(threshold, mean, sd) {
  if (sd < Number.EPSILON) return Math.max(0, mean - threshold)
  const z = (mean - threshold) / sd
  return Math.max(0, sd * normalPdf(z) + (mean - threshold) * normalCdf(z))
}

// Expected improvement clipped at a caller-supplied upper objective bound.
export function boundedExpectedImprovement(incumbent, mean, sd, upper) {
  return Math.max(0, improvementAt(incumbent, mean, sd) - improvementAt(upper, mean, sd))
}

/** Log standard-normal CDF, including the far tail where ordinary CDF underflows. */
export function logNormalCdf(z) {
  if (z === Infinity) return 0
  if (z === -Infinity) return -Infinity
  if (z > 0) return Math.log1p(-Math.exp(logNormalCdf(-z)))
  if (z >= -4) return Math.log(normalCdf(z))
  // Laplace continued fraction for the Gaussian Mills ratio.
  const a = -z
  let tail = 0
  for (let i = 64; i >= 1; i--) tail = i / (a + tail)
  return -z * z / 2 - Math.log(2 * Math.PI) / 2 - Math.log(a + tail)
}

function logDifference(a, b) {
  return a > b ? a + Math.log(-Math.expm1(b - a)) : -Infinity
}

function logImprovementAt(threshold, mean, sd) {
  if (sd < Number.EPSILON) return Math.log(Math.max(0, mean - threshold))
  const z = (mean - threshold) / sd
  const logDensity = -z * z / 2 - Math.log(2 * Math.PI) / 2
  if (z >= 0) return Math.log(sd) + Math.log(normalPdf(z) + z * normalCdf(z))
  if (z < -1e4) return Math.log(sd) + logDensity - 2 * Math.log(-z)
  return Math.log(sd) + logDifference(logDensity, Math.log(-z) + logNormalCdf(z))
}

export function logBoundedExpectedImprovement(incumbent, mean, sd, upper) {
  if (incumbent >= upper) return -Infinity
  if (sd < Number.EPSILON) return Math.log(Math.max(0, Math.min(upper, mean) - incumbent))
  const a = logImprovementAt(incumbent, mean, sd), b = logImprovementAt(upper, mean, sd)
  const difference = logDifference(a, b)
  // When the two integrals are indistinguishable to floating point, the
  // integral over their vanishing interval is width times survival.
  return Number.isFinite(difference) ? difference :
    Math.log(upper - incumbent) + logNormalCdf((mean - (incumbent + upper) / 2) / sd)
}

/** Moments of a Gaussian conditioned on an actual lower-bound event.
 * The receipt is a likelihood P(Y >= bound), never an exact target. */
export function lowerBoundGaussianUpdate(mean, variance, bound) {
  const sd = Math.sqrt(variance)
  const a = (bound - mean) / sd
  const logLikelihood = logNormalCdf(-a)
  // Asymptotic Mills ratio avoids catastrophic subtraction in the far tail.
  const inverseMills = a > 12 ? a + 1 / a - 2 / a ** 3 + 10 / a ** 5 :
    Math.exp(-a * a / 2 - Math.log(2 * Math.PI) / 2 - logLikelihood)
  const reduction = a > 12 ? 1 - 1 / a ** 2 + 6 / a ** 4 :
    Math.max(0, Math.min(1, inverseMills * (inverseMills - a)))
  return { logLikelihood, inverseMills, reduction,
    mean: mean + sd * inverseMills, variance: variance * (1 - reduction) }
}


export function paretoEnvelope(points) {
  let bestX = -Infinity
  return [...points].sort((a, b) => b.y - a.y || b.x - a.x)
    .filter(point => {
      if (point.x <= bestX) return false
      bestX = point.x
      return true
    })
}

/** Dominated area in the unit x/y square, reference (0,0). */
function paretoHypervolume(frontier) {
  return frontier.reduce((area, row, i) => area + row.x *
    (row.y - (frontier[i + 1]?.y ?? 0)), 0)
}

function paretoCoverGap(frontier, corner) {
  let gap = Infinity
  for (const point of frontier) gap = Math.min(gap, Math.max(0, corner.x - point.x, corner.y - point.y))
  return gap
}

/** Maximum additive cover and hypervolume gap in the unit square.
 * The caller must supply jointly calibrated optimistic corners for a certificate. */
export function normalizedParetoGap(points, corners) {
  if (!points.length || [...points, ...corners].some(row =>
    ![row.x, row.y].every(value => Number.isFinite(value) && value >= 0 && value <= 1))) return;
  const measured = paretoEnvelope(points);
  let cover = 0;
  for (const corner of corners) cover = Math.max(cover, paretoCoverGap(measured, corner));
  const hypervolume = Math.max(0, paretoHypervolume(paretoEnvelope([...measured, ...corners])) -
    paretoHypervolume(measured));
  return {cover, hypervolume, gap: Math.max(cover, hypervolume)};
}
