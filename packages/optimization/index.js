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
  if (input.resolvedCount === input.catalogueSize) {
    return { shouldStop: true, reason: 'catalogue-exhausted', optimalityCertified: false, certification: 'catalogue-only' }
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
  if (sd === 0) return Math.max(0, mean - threshold)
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
  if (sd === 0) return Math.log(Math.max(0, mean - threshold))
  const z = (mean - threshold) / sd
  const logDensity = -z * z / 2 - Math.log(2 * Math.PI) / 2
  if (z >= 0) return Math.log(sd) + Math.log(normalPdf(z) + z * normalCdf(z))
  if (z < -1e4) return Math.log(sd) + logDensity - 2 * Math.log(-z)
  return Math.log(sd) + logDifference(logDensity, Math.log(-z) + logNormalCdf(z))
}

export function logBoundedExpectedImprovement(incumbent, mean, sd, upper) {
  if (incumbent >= upper) return -Infinity
  if (sd === 0) return Math.log(Math.max(0, Math.min(upper, mean) - incumbent))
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
export function paretoHypervolume(frontier) {
  return frontier.reduce((area, row, i) => area + row.x *
    (row.y - (frontier[i + 1]?.y ?? 0)), 0)
}

/** Additive cover gap from one optimistic corner to a measured frontier. */
export function paretoCoverGap(frontier, corner) {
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

function dot(a, b) {
  return a.reduce((sum, x, i) => sum + x * b[i], 0)
}

export function softWithinGroupSlope(rows, direction, contrarySlopePenalty) {
  const groups = new Map()
  for (const { family, coordinate: x, value: y } of rows) {
    const group = groups.get(family) ?? { count: 0, x: 0, y: 0, xx: 0, xy: 0 }
    group.count++; group.x += x; group.y += y; group.xx += x * x; group.xy += x * y
    groups.set(family, group)
  }
  let xx = 0, xy = 0
  for (const group of groups.values()) {
    xx += group.xx - group.x ** 2 / group.count
    xy += group.xy - group.x * group.y / group.count
  }
  if (xx <= Number.EPSILON) return 0
  // Minimize within-family squared error plus (wrong-direction slope)_+² times the caller's penalty.
  // Normalize the axis first, so the ridge has a consistent meaning.
  return xy / (xx + (direction * xy < 0 ? contrarySlopePenalty : 0))
}

/** Sequential Gaussian conditioning with exact and lower-censored sites.
 * The caller supplies mean, covariance and positive observation noise variance. */
export function* fitCensoredGaussianSteps(rows, meanAt, covariance, noiseVariance) {
  const accepted = [], factor = [], innovations = []
  const whiten = (point) => {
    const result = []
    for (let i = 0; i < accepted.length; i++) {
      let value = covariance(point, accepted[i])
      for (let j = 0; j < i; j++) value -= factor[i][j] * result[j]
      result.push(value / factor[i][i])
    }
    return result
  }
  let logLikelihood = 0
  for (const row of rows) {
    yield
    const w = whiten(row)
    const mu = meanAt(row) + dot(w, innovations)
    const v = Math.max(noiseVariance, covariance(row, row) - dot(w, w) + noiseVariance)
    let diagonal = Math.sqrt(v), innovation
    if (row.censored) {
      const event = lowerBoundGaussianUpdate(mu, v, row.value)
      logLikelihood += event.logLikelihood
      if (!(event.reduction > Number.EPSILON)) continue
      diagonal /= Math.sqrt(event.reduction)
      innovation = event.inverseMills / Math.sqrt(event.reduction)
    } else {
      innovation = (row.value - mu) / diagonal
      logLikelihood += -0.5 * (Math.log(2 * Math.PI * v) + innovation ** 2)
    }
    factor.push([...w, diagonal]); innovations.push(innovation); accepted.push(row)
  }
  return { logLikelihood, predict(point) {
    const w = whiten(point)
    return { mean: meanAt(point) + dot(w, innovations),
      sd: Math.sqrt(Math.max(0, covariance(point, point) - dot(w, w))) }
  }, posteriorCovariance(a, b) {
    return covariance(a, b) - dot(whiten(a), whiten(b))
  } }
}


/** Incremental Cholesky factor. Coordinates must be immutable; kernel, equality
 * and jitter must remain fixed throughout the cache lifetime. */
export function createCovarianceFactor(kernel, equal, jitter) {
  const coordinates = [], lower = [];
  return {
    *update(points) {
      let prefix = 0;
      while (prefix < points.length && prefix < coordinates.length &&
        equal(points[prefix], coordinates[prefix])) prefix++;
      coordinates.length = prefix;
      lower.length = prefix;
      for (let i = prefix; i < points.length; i++) {
        const row = [];
        for (let j = 0; j <= i; j++) {
          let v = kernel(points[i], points[j]);
          for (let k = 0; k < j; k++) v -= row[k] * (i === j ? row[k] : lower[j][k]);
          row[j] = i === j ? Math.sqrt(v + jitter) : v / lower[j][j];
          yield;
        }
        // Publish only complete rows, even after cancellation.
        lower.push(row);
        coordinates.push(points[i]);
      }
    },
    whiten(values) {
      if (values.length !== lower.length) throw new Error('Factor and vector lengths differ');
      const w = [];
      for (let i = 0; i < values.length; i++) {
        let v = values[i];
        for (let j = 0; j < i; j++) v -= lower[i][j] * w[j];
        w.push(v / lower[i][i]);
      }
      return w;
    },
    get size() { return lower.length; },
  };
}

/** Log expected optimistic improvement per evaluation second.
 * Inputs are caller-calibrated scores or explicitly nominal forecasts, not certificates.
 * Undefined cost preserves the original acquisition's unweighted ranking. */
export function logCostAwareImprovement(gap, logFeasible, logCompletion, probeSeconds) {
  return gap > 0
    ? logFeasible + logCompletion + Math.log(gap) - (probeSeconds === undefined ? 0 : Math.log(probeSeconds))
    : -Infinity;
}

/** Compare hierarchical acquisition scores in discovery or improvement mode.
 * Higher tier, probability, gain and coordinate preference are better;
 * smaller predicted constraint burden and duration are better.
 * Preserve the first candidate on exact ties. */
export function prefersAcquisition(candidate, incumbent, discovery) {
  const {tier, logProbability, logGain, burden, seconds, preference} = candidate;
  const best = incumbent ?? {tier: -1, logProbability: -Infinity, logGain: -Infinity,
    burden: Infinity, seconds: Infinity, preference: -Infinity};
  const better = logGain > best.logGain || logGain === best.logGain &&
    (burden < best.burden || burden === best.burden &&
      (seconds < best.seconds || seconds === best.seconds && preference > best.preference));
  return discovery
    ? tier > best.tier || tier === best.tier &&
      (logProbability > best.logProbability || logProbability === best.logProbability && better)
    : logGain > best.logGain || logGain === best.logGain &&
      (tier > best.tier || tier === best.tier && better);
}

/** Select the first ordered warm-start coordinate admitted by the caller's
 * current legal domain, evidence policy and time budget. Return parameters
 * and an estimated cost only: a warm start always requires fresh evaluation. */
/**
 * A first measured frontier response earns a contrast. Further contrasts
 * earn priority only while every attempt contributes a distinct surviving
 * frontier response, and another group has been attempted since the last
 * refinement. The ordinary acquisition remains free to choose any group.
 * This is an allocation heuristic, not a pruning or stopping rule.
 */
export function frontierContrastGroups(frontierResponses, attemptedGroups, pendingGroups) {
  const counts = new Map(), responses = new Map();
  let lastGroup;
  for (const group of attemptedGroups) {
    counts.set(group, (counts.get(group) ?? 0) + 1);
    lastGroup = group;
  }
  for (const {group, response} of frontierResponses) {
    const distinct = responses.get(group) ?? new Set();
    distinct.add(response);
    responses.set(group, distinct);
  }
  const pending = new Set(pendingGroups);
  return [...responses].filter(([group, distinct]) => {
    const count = counts.get(group);
    return pending.has(group) && (count === 1 ||
      count > 1 && group !== lastGroup && distinct.size === count);
  }).map(([group]) => group);
}

export function selectWarmStart(seeds, eligible, availableMs, admit) {
  for (const seed of seeds) {
    if (!admit(seed) || !eligible.has(seed.candidateKey)) continue;
    const point = eligible.get(seed.candidateKey);
    if (seed.probeWallMs <= availableMs(point)) return {point, expectedProbeMs: seed.probeWallMs};
  }
}

/** Independent Gaussian posterior probability of a rectangular event. Bounds
 * are inclusive; undefined endpoints denote unbounded directions. */
export function gaussianRectangleLogProbability(channels, bounds) {
  if (channels.length !== bounds.length) throw new RangeError('Channel and bound dimensions differ');
  let logProbability = 0;
  for (let i = 0; i < channels.length; i++) {
    const {mean, sd} = channels[i];
    const {lower = -Infinity, upper = Infinity} = bounds[i];
    if (!Number.isFinite(mean) || !Number.isFinite(sd) || sd < 0 ||
        typeof lower !== 'number' || typeof upper !== 'number' || Number.isNaN(lower) || Number.isNaN(upper))
      throw new RangeError('Invalid Gaussian rectangle');
    if (lower > upper) return -Infinity;
    if (sd === 0) {
      if (mean < lower || mean > upper) return -Infinity;
      continue;
    }
    const a = (lower - mean) / sd, b = (upper - mean) / sd;
    // Subtract tail masses in log space, using symmetry in the positive tail.
    const logMass = a > 0 ? logDifference(logNormalCdf(-a), logNormalCdf(-b))
      : logDifference(logNormalCdf(b), logNormalCdf(a));
    logProbability += Math.min(0, logMass);
  }
  return logProbability;
}

export function gaussianRectangleProbability(channels, bounds) {
  return Math.exp(gaussianRectangleLogProbability(channels, bounds));
}

/** Upper bound on probability of a feasible point not covered by any incumbent
 * rectangle. The union coverage is at least the largest individual coverage.
 * Independence is an explicit marginal-surrogate approximation, not a joint
 * GP or a calibrated probability certificate. */
export function gaussianNoveltyUpper(channels, feasible, covered) {
  const pFeasible = gaussianRectangleProbability(channels, feasible);
  let pCovered = 0;
  for (const rectangle of covered) {
    if (rectangle.length !== channels.length) throw new RangeError('Channel and bound dimensions differ');
    const intersection = feasible.map((bound, i) => ({
      lower: Math.max(bound.lower ?? -Infinity, rectangle[i].lower ?? -Infinity),
      upper: Math.min(bound.upper ?? Infinity, rectangle[i].upper ?? Infinity),
    }));
    pCovered = Math.max(pCovered, gaussianRectangleProbability(channels, intersection));
  }
  return Math.max(0, Math.min(1, pFeasible - pCovered));
}

/** Bernoulli decision entropy in nats. When probability is approximate, this
 * is a local acquisition proxy rather than a bound on information gain. */
export function binaryDecisionEntropy(probability) {
  if (!Number.isFinite(probability) || probability < 0 || probability > 1)
    throw new RangeError('Probability outside [0,1]');
  return probability === 0 || probability === 1 ? 0 :
    -probability * Math.log(probability) - (1 - probability) * Math.log1p(-probability);
}

/** Disjoint boxes in the unit cube not dominated by the measured frontier.
 * All axes are maximized; boundaries have zero volume. */
function subtractParetoPoint(boxes, point, dimensions) {
  if (!point || point.length !== dimensions)
    throw new RangeError('Invalid normalized Pareto point');
  // Array.prototype.some skips sparse entries, which can falsely remove
  // uncovered volume when a missing coordinate reaches Math.min.
  for (let i = 0; i < dimensions; i++) {
    const x = point[i];
    if (!Object.hasOwn(point, i) || !Number.isFinite(x) || x < 0 || x > 1)
      throw new RangeError('Invalid normalized Pareto point');
  }
  const next = [];
  for (const box of boxes) {
    const cut = box.upper.map((u, i) => Math.min(u, point[i]));
    if (cut.some((u, i) => u <= box.lower[i])) { next.push(box); continue; }
    const upper = [...box.upper];
    for (let i = 0; i < dimensions; i++) {
      if (cut[i] < upper[i]) {
        const lower = [...box.lower]; lower[i] = cut[i];
        next.push({ lower, upper: [...upper] });
      }
      upper[i] = cut[i];
    }
  }
  return next;
}

export function uncoveredParetoBoxes(points, dimensions) {
  let boxes = [{ lower: Array(dimensions).fill(0), upper: Array(dimensions).fill(1) }];
  if (!Array.isArray(points)) throw new RangeError('Invalid normalized Pareto point list');
  for (let i = 0; i < points.length; i++) {
    if (!Object.hasOwn(points, i)) throw new RangeError('Invalid normalized Pareto point');
    boxes = subtractParetoPoint(boxes, points[i], dimensions);
  }
  return boxes;
}

/** Shared endpoint moment evaluator. Identity uses a decreasing primitive;
 * exponential axes use increasing truncated-lognormal primitives. */
function gaussianAxisPrimitive(mean, sd, transform) {
  if (sd === 0) {
    const x = transform === 'identity' ? mean : transform === 'survival' ? 1 - Math.exp(mean) : Math.exp(-mean);
    const clipped = Math.max(0, Math.min(1, x));
    return t => transform === 'identity' ? Math.max(0, clipped - t) : Math.min(t, clipped);
  }
  if (transform === 'identity') return t => improvementAt(t, mean, sd);
  const k = transform === 'survival' ? 1 : -1;
  const logMoment = k * mean + sd ** 2 / 2;
  if (transform === 'survival') {
    const p = Math.exp(logNormalCdf(-mean / sd));
    const upperMoment = Math.exp(logMoment + logNormalCdf((-mean - sd ** 2) / sd));
    return t => {
      if (t === 0) return 0;
      const z = (Math.log1p(-t) - mean) / sd;
      const a = Math.exp(logNormalCdf(z));
      const lowerMoment = Math.exp(logMoment + logNormalCdf(z - sd));
      return p - (1-t)*a - upperMoment + lowerMoment;
    };
  }
  return t => {
    if (t === 0) return 0;
    const z = (-Math.log(t) - mean) / sd;
    return t * Math.exp(logNormalCdf(z)) + Math.exp(logMoment + logNormalCdf(-z - sd));
  };
}

/** Expected clipped axis integral for X ~ N(mean, sd²).
 * identity: clamp(X,0,1); survival: clamp(1-exp(X),0,1);
 * inverse-exp: clamp(exp(-X),0,1). */
export function gaussianAxisIntegral(mean, sd, transform, lower, upper) {
  if (upper <= lower) return 0;
  const primitive = gaussianAxisPrimitive(mean, sd, transform);
  const a = primitive(lower), b = primitive(upper);
  return Math.max(0, Math.min(upper-lower, transform === 'identity' ? a-b : b-a));
}

/** Exact one-step expected hypervolume improvement under independent marginal
 * posteriors. Integrals are products over disjoint uncovered rectangles.
 * This is a terminal utility of measured outcomes, not a multi-step KG. */
export function expectedParetoGain(boxes, channels) {
  return prepareParetoGain(boxes, channels.length)(channels);
}

/** Compile the frontier once. Each distinct marginal interval is integrated
 * at most once per posterior evaluation; preserve the original box sum order. */
export function prepareParetoGain(boxes, dimensions) {
  const endpoints = Array.from({length: dimensions}, () => []);
  const endpointIndices = endpoints.map(() => new Map());
  const intervals = endpoints.map(() => []);
  const indices = endpoints.map(() => new Map());
  const endpoint = (i, value) => {
    let index = endpointIndices[i].get(value);
    if (index === undefined) {
      index = endpoints[i].length;
      endpoints[i].push(value);
      endpointIndices[i].set(value, index);
    }
    return index;
  };
  const rows = boxes.map(({lower, upper}) => {
    if (lower.length !== dimensions || upper.length !== dimensions) throw new RangeError('Pareto box dimension mismatch');
    return lower.map((lo, i) => {
      const hi = upper[i], key = lo + ':' + hi;
      let index = indices[i].get(key);
      if (index === undefined) {
        index = intervals[i].length;
        indices[i].set(key, index);
        intervals[i].push([endpoint(i,lo), endpoint(i,hi), Math.max(0,hi-lo)]);
      }
      return index;
    });
  });
  const values = intervals.map(axis => new Float64Array(axis.length));
  const moments = endpoints.map(axis => new Float64Array(axis.length));
  // Retain one exact marginal per axis across successive evaluations. Many
  // catalogue coordinates share identical predictions; no quantization.
  const previous = Array(dimensions).fill(undefined);
  const primitives = Array(dimensions);
  return channels => {
    if (channels.length !== dimensions) throw new RangeError('Posterior dimension mismatch');
    for (let i = 0; i < dimensions; i++) {
      const {mean, sd, transform} = channels[i], old = previous[i];
      if (!old || mean !== old.mean || sd !== old.sd || transform !== old.transform) {
        previous[i] = {mean,sd,transform};
        primitives[i] = gaussianAxisPrimitive(mean,sd,transform);
        values[i].fill(NaN);
        moments[i].fill(NaN);
      }
    }
    let gain = 0;
    for (const row of rows) {
      let volume = 1;
      for (let i = 0; i < dimensions && volume > 0; i++) {
        const index = row[i];
        let integral = values[i][index];
        if (Number.isNaN(integral)) {
          const [a,b,width] = intervals[i][index];
          if (Number.isNaN(moments[i][a])) moments[i][a] = primitives[i](endpoints[i][a]);
          if (Number.isNaN(moments[i][b])) moments[i][b] = primitives[i](endpoints[i][b]);
          const delta = channels[i].transform === 'identity' ? moments[i][a]-moments[i][b] : moments[i][b]-moments[i][a];
          integral = Math.max(0,Math.min(width,delta));
          values[i][index] = integral;
        }
        volume *= integral;
      }
      gain += volume;
    }
    return gain;
  };
}

/** One-step Bellman decision: terminal action has incremental value zero;
 * each possible measurement has expected terminal gain minus its own cost. */
/** Upper bound on first-action net value with one optional continuation.
 * If total remaining utility is U, first realized gain G lies in [0,U].
 * Any second action costs at least c and gains at most U-G. The convex
 * function max(0,U-G-c) lies below its chord on [0,U]. Taking expectation
 * gives this bound without a posterior covariance or fantasy integral.
 * The inputs must themselves be valid bounds/expectations in one unit. */
export function twoStepNetUpperBound(remainingUtility, expectedGain, firstCost, cheapestSecondCost) {
  if (![remainingUtility,expectedGain,firstCost,cheapestSecondCost].every(Number.isFinite) ||
      remainingUtility<0 || expectedGain<0 || expectedGain>remainingUtility ||
      firstCost<0 || cheapestSecondCost<0)
    throw new RangeError('Invalid two-step utility bounds');
  if (remainingUtility===0) return -firstCost;
  return expectedGain-firstCost +
    Math.max(0,remainingUtility-cheapestSecondCost)*(1-expectedGain/remainingUtility);
}

/** Perfect-information upper bound on E[max(0,G-cost)] for a gain
 * G in [0,remainingUtility] with the supplied expected gain.
 * Conditional acquisition with partial information cannot exceed it. */
export function positiveGainUpperBound(remainingUtility, expectedGain, cost) {
  if (![remainingUtility,expectedGain,cost].every(Number.isFinite) ||
      remainingUtility<0 || expectedGain<0 || expectedGain>remainingUtility || cost<0)
    throw new RangeError('Invalid gain utility bounds');
  return remainingUtility===0 ? 0 : expectedGain*Math.max(0,1-cost/remainingUtility);
}

/** A tighter perfect-information payoff ceiling for independent marginal
 * utility axes. Allocate cost proportional to disjoint box volume. The
 * positive part of the sum is bounded by the sum of positive parts.
 * In one box, for normalized axis factors Z in [0,1] and a=cost/U,
 * (product(Z)-a)+ <= (Z_k-a)+ product(Z_l, l!=k) for every k.
 * Integrate the shifted interval in axis k and take the smallest bound.
 * This is conditional on coherent independent marginal distributions. */
export function preparePositiveParetoPayoffBound(boxes, dimensions) {
  const remaining = boxes.reduce((sum, box) => {
    if (box.lower.length !== dimensions || box.upper.length !== dimensions ||
        box.lower.some((x,i)=>!Number.isFinite(x)||x<0||box.upper[i]<x||box.upper[i]>1||!Number.isFinite(box.upper[i])))
      throw new RangeError('Invalid normalized Pareto box');
    return sum+box.upper.reduce((volume,u,i)=>volume*(u-box.lower[i]),1);
  },0);
  const gain=prepareParetoGain(boxes,dimensions);
  return (channels,cost)=>{
    if(channels.length!==dimensions || !Number.isFinite(cost) || cost<0)
      throw new RangeError('Invalid Pareto payoff inputs');
    if(cost>=remaining) return 0;
    if(cost===0) return gain(channels);
    const alpha=cost/remaining;
    const primitives=channels.map(axis=>gaussianAxisPrimitive(axis.mean,axis.sd,axis.transform));
    const integral=(k,lo,hi)=>{
      const a=primitives[k](lo), b=primitives[k](hi);
      return Math.max(0,Math.min(hi-lo,channels[k].transform==='identity'?a-b:b-a));
    };
    let total=0;
    for(const box of boxes){
      const moments=box.lower.map((lo,k)=>integral(k,lo,box.upper[k]));
      if(moments.some(x=>x===0))continue;
      let best=moments.reduce((product,v)=>product*v,1)*(1-alpha);
      for(let k=0;k<dimensions;k++){
        const lo=box.lower[k],hi=box.upper[k];
        const shifted=integral(k,lo+alpha*(hi-lo),hi);
        best=Math.min(best,shifted*moments.reduce((product,v,j)=>j===k?product:product*v,1));
      }
      total+=best;
    }
    return total;
  };
}

export function bayesianProbeValue(expectedGain, cost) {
  if (!Number.isFinite(expectedGain) || expectedGain < 0 || !Number.isFinite(cost) || cost < 0)
    throw new RangeError('Invalid Bayesian decision utility');
  return expectedGain - cost;
}


/** Conditional moments for a second Gaussian coordinate given an exact first
 * latent value or the event first >= lowerBound. A covariance supplied by
 * the caller must describe the same joint posterior as the marginals. */
export function conditionalGaussian(second, first, covariance, observation, lowerBound) {
  const v = first.sd ** 2;
  if (!(v > 0) || covariance === 0) return second;
  const correlation = Math.max(-1,Math.min(1,covariance / (first.sd * second.sd || Infinity)));
  if (lowerBound !== undefined) {
    const event = lowerBoundGaussianUpdate(first.mean, v, lowerBound);
    return { ...second, mean: second.mean + correlation * second.sd * event.inverseMills,
      sd: second.sd * Math.sqrt(Math.max(0,1-correlation ** 2 * event.reduction)) };
  }
  return { ...second, mean: second.mean + correlation * second.sd * ((observation-first.mean)/first.sd),
    sd: second.sd * Math.sqrt(Math.max(0,1-correlation ** 2)) };
}

function utilityCoordinate(axis, value) {
  const x = axis.transform === 'identity' ? value : axis.transform === 'survival' ? 1-Math.exp(value) : Math.exp(-value);
  return Math.max(0, Math.min(1, x));
}

// Fixed, deterministic antithetic normal quadrature. Halton points
// use distinct prime bases; pairing eliminates odd marginal moments.
// The count is a computational resolution, not a quality threshold.
function normalQuantile(p) {
  let lo=-9, hi=9;
  for(let i=0;i<40;i++) {
    const mid=(lo+hi)/2;
    if(normalCdf(mid)<p) lo=mid; else hi=mid;
  }
  return (lo+hi)/2;
}
function* normalFantasies(dimensions, count) {
  if (!Number.isInteger(count) || count<2 || count%2 || dimensions<1 || dimensions>8)
    throw new RangeError('Require an even quadrature count and 1–8 dimensions');
  const primes=[2,3,5,7,11,13,17,19];
  for(let n=1;n<=count/2;n++) {
    const z=primes.slice(0,dimensions).map(base=>{
      let i=n, fraction=1/base, p=0;
      while(i) { p+=(i%base)*fraction; i=Math.floor(i/base); fraction/=base; }
      return normalQuantile(p);
    });
    yield z;
    yield z.map(v=>-v);
  }
}

/** Two-step receding-horizon Bellman approximation over a caller-selected
 * finite set. Utility and costs use normalized hypervolume units.
 * First gain is integrated analytically; only continuation is quadrature.
 * Rate-axis censoring reveals first rate >= 0 and no other channel, as in
 * early oversize rejection. Exact latent observation of other clipped
 * channels is a modeling approximation. Marginal channels are independent,
 * but correlated coordinates within each channel are conditioned jointly.
 * Costs and hyperparameters are fixed during a fantasy, and the first
 * observation is never added to actual evidence. */
function* lookaheadStageValues(frontier, actions, covariance, counts, observationMode) {
  if (!['exact', 'first-survival-censored'].includes(observationMode))
    throw new RangeError('Unknown lookahead observation mode');
  if (!actions.length) {
    yield [];
    return;
  }
  const dimensions=actions[0].axes.length;
  const total=counts[counts.length-1];
  const stream=normalFantasies(dimensions,total);
  const baseBoxes=uncoveredParetoBoxes(frontier,dimensions);
  const baseGain=prepareParetoGain(baseBoxes,dimensions);
  const firstValues=actions.map(first=>bayesianProbeValue(baseGain(first.axes),first.cost));
  // A future decision may incur additional computation that the already
  // completed current decision does not. Keep first and second costs distinct.
  const secondCosts=actions.map(action=>action.cost+(action.continuationCost??0));
  if(actions.some(action=>action.continuationCost!==undefined &&
    (!Number.isFinite(action.continuationCost)||action.continuationCost<0)))
    throw new RangeError('Invalid continuation cost');
  const secondValues=firstValues.map((value,i)=>value-(actions[i].continuationCost??0));
  const pairs=actions.map((first,i)=>actions.map((second,j)=>
    i===j?null:second.axes.map((_,k)=>covariance(i,j,k))));
  // For independent actions, conditioning on the first probe does not
  // change the second marginal. A growing frontier can only decrease its
  // gain. Its unconditional one-step value is therefore an upper bound.
  const independent=pairs.map(row=>row.map(pair=>pair!==null && pair.every(value=>value===0)));
  // Evaluate correlated actions before independent upper bounds. Within
  // the independent set, a descending bound makes the first strict
  // rejection sufficient to skip all remaining integrations.
  const order=secondValues.map((_,i)=>i).sort((a,b)=>secondValues[b]-secondValues[a] || a-b);
  const correlatedOrder=independent.map((row,i)=>order.filter(j=>j!==i && !row[j]));
  const independentOrder=independent.map(row=>order.filter(j=>row[j]));
  // Accumulate in the final-resolution units; doubling rescales by an exact
  // power of two. The fixed-resolution path keeps the original summation order.
  const sums=actions.map(()=>0);
  // All fantasies in the censored event reveal exactly the same evidence.
  // Cache that conditional continuation across nested refinement stages.
  const censoredContinuation=actions.map(()=>undefined);
  let previous=0;
  for(const count of counts) {
    const fantasies=Array.from({length:count-previous},()=>stream.next().value);
    for(let i=0;i<actions.length;i++) {
      const first=actions[i];
      for(const z of fantasies) {
        yield;
        const values=first.axes.map((axis,k)=>axis.mean+axis.sd*z[k]);
        const censored=observationMode==='first-survival-censored' &&
          first.axes[0].transform==='survival' && values[0]>0;
        if(censored && censoredContinuation[i]!==undefined) {
          sums[i]+=censoredContinuation[i]/total;
          continue;
        }
        const boxes=censored?baseBoxes:subtractParetoPoint(baseBoxes,
          first.axes.map((axis,k)=>utilityCoordinate(axis,values[k])),dimensions);
        // A dominated or zero-volume fantasy leaves the original boxes
        // untouched. Reuse the compiled integral rather than rebuilding it.
        const unchanged=boxes===baseBoxes || (boxes.length===baseBoxes.length &&
          boxes.every((box,k)=>box===baseBoxes[k]));
        const evaluate=unchanged?baseGain:prepareParetoGain(boxes,dimensions);
        let best=0;
        for(const j of correlatedOrder[i]) {
          const second=actions[j];
          // Censoring reveals only the first survival channel. Zero
          // covariance in that channel leaves all second marginals intact.
          if(censored && pairs[i][j][0]===0) {
            best=Math.max(best,secondValues[j]);
            continue;
          }
          const axes=second.axes.map((axis,k)=>{
            if(censored && k!==0) return axis;
            return conditionalGaussian(axis,first.axes[k],pairs[i][j][k],values[k],censored?0:undefined);
          });
          best=Math.max(best,bayesianProbeValue(evaluate(axes),secondCosts[j]));
        }
        for(const j of independentOrder[i]) {
          // The unchanged frontier makes this upper bound exact.
          if(unchanged) {
            best=Math.max(best,secondValues[j]);
            break;
          }
          // Retain the existing floating-point safety margin.
          if(secondValues[j] < best -
            64*Number.EPSILON*Math.max(1,Math.abs(secondValues[j]),Math.abs(best))) break;
          best=Math.max(best,bayesianProbeValue(evaluate(actions[j].axes),secondCosts[j]));
        }
        if(censored) censoredContinuation[i]=best;
        sums[i]+=best/total;
      }
    }
    previous=count;
    yield firstValues.map((oneStep,i)=>{
      const continuation=sums[i]*(total/count);
      return {oneStep,continuation,net:oneStep+continuation};
    });
  }
}

export function* twoStepParetoValuesSteps(frontier, actions, covariance, fantasyCount=16, observationMode='first-survival-censored') {
  for(const stage of lookaheadStageValues(frontier,actions,covariance,[fantasyCount],observationMode)) {
    if(stage===undefined) yield;
    else return stage;
  }
}

/** Refine nested quadrature without repeating any already evaluated fantasy.
 * Two consecutive small changes plus a nonzero tolerance margin support a
 * numerical sign decision. This is NOT an error bound or stop certificate.
 * An unresolved boundary is reported explicitly, never silently stopped.
 */
export function* twoStepParetoRefinementSteps(frontier, actions, covariance, options, onStage) {
  const {initialFantasyCount,maxFantasyCount,absoluteTolerance,observationMode}=options;
  if (!Number.isSafeInteger(initialFantasyCount) || initialFantasyCount<2 || initialFantasyCount%2 ||
      !Number.isSafeInteger(maxFantasyCount) || maxFantasyCount<4*initialFantasyCount ||
      !Number.isFinite(absoluteTolerance) || absoluteTolerance<=0 ||
      !['exact','first-survival-censored'].includes(observationMode))
    throw new RangeError('Require explicit refinement tolerance, observation mode, and at least three doubling resolutions');
  const counts=[initialFantasyCount];
  while(counts[counts.length-1]<maxFantasyCount) {
    const next=2*counts[counts.length-1];
    if(next>maxFantasyCount) throw new RangeError('Maximum fantasy count must follow the doubling schedule');
    counts.push(next);
  }
  if(!actions.length) return {status:'no-actions',values:[],fantasyCount:0,
    history:[],bestIndex:null,rankingStable:false,optimalityCertified:false};
  let previous, previousChange=null;
  const history=[];
  let result;
  for(const stage of lookaheadStageValues(frontier,actions,covariance,counts,observationMode)) {
    if(stage===undefined) { yield; continue; }
    if(stage.some(value=>!Number.isFinite(value.net))) throw new RangeError('Nonfinite lookahead value');
    const count=counts[history.length];
    const change=previous===undefined?null:Math.max(...stage.map((value,i)=>Math.abs(value.net-previous[i].net)));
    const order=stage.map((value,i)=>i).sort((a,b)=>stage[b].net-stage[a].net || a-b);
    const bestIndex=order[0], bestNet=stage[bestIndex].net;
    const stable=change!==null && previousChange!==null &&
      change<=absoluteTolerance && previousChange<=absoluteTolerance;
    const rankingStable=stable && (order.length===1 ||
      bestNet-stage[order[1]].net>2*absoluteTolerance);
    const status=stable && bestNet>absoluteTolerance?'probe-supported':
      stable && bestNet<-absoluteTolerance?'stop-supported':'unresolved';
    history.push({fantasyCount:count,maxAbsoluteChange:change,bestNet});
    result={status,values:stage,fantasyCount:count,history,bestIndex,rankingStable,optimalityCertified:false};
    // A consumer may retain the latest complete stage on cancellation.
    onStage?.({...result,history:[...history]});
    if(status==='stop-supported' || status==='probe-supported' &&
      (!options.resolveRanking || rankingStable)) return result;
    previous=stage;
    previousChange=change;
  }
  return result;
}

/** Experimental monotone threshold proposal on an ordered finite index grid.
 * Signed margin >= 0 passes; caller supplies the legal pending indices and seed.
 * Observed-boundary is conditional on monotonicity, never an optimality certificate.
 */
export function proposeThresholdProbe({size, seed, pending, observations, interpolation = 'quadratic'}) {
  const validIndex = index => Number.isSafeInteger(index) && index >= 0 && index < size;
  if (!Number.isSafeInteger(size) || size < 1 || !validIndex(seed) ||
      !['linear', 'quadratic'].includes(interpolation) ||
      pending.some(index => !validIndex(index)) || new Set(pending).size !== pending.length ||
      observations.some(row => !validIndex(row.index) || !Number.isFinite(row.margin)) ||
      new Set(observations.map(row => row.index)).size !== observations.length)
    throw new RangeError('Invalid ordered threshold-search evidence');

  const rows = [...observations].sort((a,b) => a.index - b.index);
  const seen = new Set(rows.map(row => row.index));
  if (pending.some(index => seen.has(index))) throw new RangeError('Pending threshold indices must be unobserved');
  const pass = rows.filter(row => row.margin >= 0).at(-1);
  const fail = rows.find(row => row.margin < 0);
  const bracket = {passIndex: pass?.index, failIndex: fail?.index};
  if (pass && fail && pass.index > fail.index)
    return {reason: 'nonmonotone-observations', ...bracket};
  // A resolved boundary is conditional on the monotone model, not a global
  // optimality or feasibility certificate for unmeasured coordinates.
  if (pass?.index === size - 1 || fail?.index === 0 ||
      (pass && fail && fail.index - pass.index === 1))
    return {reason: 'observed-boundary', ...bracket};

  const choose = (indices, target, method) => {
    let best;
    for (const index of indices) {
      if (best === undefined || Math.abs(index-target) < Math.abs(best-target) ||
          (Math.abs(index-target) === Math.abs(best-target) && index < best)) best = index;
    }
    return best === undefined ? {reason: 'unresolved-boundary', ...bracket} :
      {index: best, method, ...bracket};
  };
  if (!rows.length) return choose(pending, seed, 'seed');
  if (!pass || !fail) {
    const edge = pass ?? fail;
    const neighbor = pass ? rows.at(-2) : rows[1];
    const stride = neighbor ? 2*Math.abs(edge.index-neighbor.index) : 1;
    const target = pass ? Math.min(size-1, edge.index+stride) : Math.max(0, edge.index-stride);
    return choose(pending.filter(index => pass ? index > edge.index : index < edge.index), target, 'gallop');
  }

  const span = fail.index - pass.index;
  const available = pending.filter(index => index > pass.index && index < fail.index);
  const scale = Math.max(Math.abs(pass.margin), Math.abs(fail.margin));
  const left = pass.margin/scale, right = fail.margin/scale;
  let fraction = left/(left-right), method = 'linear';

  // Normalize the bracket to [0,1] and margins to avoid overflow. A
  // quadratic is useful only when it is decreasing across the entire bracket.
  if (interpolation === 'quadratic' && left > 0) {
    const third = rows.filter(row => row !== pass && row !== fail).sort((a,b) =>
      Math.min(Math.abs(a.index-pass.index), Math.abs(a.index-fail.index)) -
      Math.min(Math.abs(b.index-pass.index), Math.abs(b.index-fail.index)))[0];
    if (third) {
      const s = Math.max(scale, Math.abs(third.margin));
      const y0 = pass.margin/s, y1 = fail.margin/s, y2 = third.margin/s;
      const t = (third.index-pass.index)/span;
      const slope = y1-y0;
      const curvature = ((y2-y0)/t-slope)/(t-1);
      if (y0 > 0 && y1 < 0 && Number.isFinite(curvature) &&
          slope-curvature < 0 && slope+curvature < 0) {
        // Bisection of the interpolant avoids cancellation in quadratic roots.
        let lo = 0, hi = 1;
        for (let i = 0; i < 53; i++) {
          const mid = (lo+hi)/2;
          const value = y0+mid*(slope+curvature*(mid-1));
          if (value >= 0) lo = mid;
          else hi = mid;
        }
        fraction = (lo+hi)/2;
        method = 'quadratic';
      }
    }
  }
  return choose(available, pass.index+span*fraction, method);
}

export { createJointCovarianceAccumulator, estimateJointOutcomeCovariance, estimateConditionalJointOutcomeCovariance, covarianceToCorrelation, evaluateJointGaussianPayoff, prepareJointGaussianPayoff, marginalHypervolume } from './joint-posterior.js';
export { kernelSha256, prepareMarginalHypervolume, marginalHypervolumeBatch } from './portable-kernels.js';
