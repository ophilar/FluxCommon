import * as shared from './index.js';
import {readFileSync} from 'node:fs';

// The bridge is transport only. Numerical behavior belongs to index.js.
const finite = value => typeof value === 'number' && Number.isFinite(value);
const vector = (values, length) => Array.isArray(values) &&
  values.length === length && values.every(finite);
const matrix = (values, rows, columns) => Array.isArray(values) &&
  values.length === rows && values.every(row => vector(row, columns));

// Full posterior covariance is opt-in: existing scalar/vector searches
// continue to transport only marginal predictions.
function fitGaussian(input) {
  const {observations, trainingMean, trainingCovariance, predictionMean,
    predictionCovariance, predictionVariance, noiseVariance, predictionPriorCovariance} = input;
  const n = observations.length, m = predictionMean.length;
  if (!observations.every(row => finite(row.value) &&
      (row.censored === undefined || row.censored === true)) ||
      !vector(trainingMean,n) || !matrix(trainingCovariance,n,n) ||
      !vector(predictionMean,m) || !matrix(predictionCovariance,m,n) ||
      !vector(predictionVariance,m) || predictionVariance.some(v => v < 0) ||
      trainingCovariance.some((row,i) => row[i] < 0) ||
      !finite(noiseVariance) || noiseVariance <= 0)
    throw new RangeError('Invalid Gaussian batch dimensions or values');
  if (predictionPriorCovariance !== undefined &&
      (!matrix(predictionPriorCovariance,m,m) ||
       predictionPriorCovariance.some((row,i) => row[i] !== predictionVariance[i] ||
         row.some((v,j) => v !== predictionPriorCovariance[j][i]))))
    throw new RangeError('Prediction prior covariance must be symmetric with the supplied diagonal');
  const rows = observations.map((row,i) => ({...row,i}));
  const meanAt = ({i}) => i < n ? trainingMean[i] : predictionMean[i-n];
  const covariance = (a,b) => {
    if (a.i < n && b.i < n) return trainingCovariance[a.i][b.i];
    if (a.i >= n && b.i < n) return predictionCovariance[a.i-n][b.i];
    if (b.i >= n && a.i < n) return predictionCovariance[b.i-n][a.i];
    if (predictionPriorCovariance !== undefined) return predictionPriorCovariance[a.i-n][b.i-n];
    if (a.i === b.i) return predictionVariance[a.i-n];
    throw new Error('Off-diagonal prediction covariance is not supplied');
  };
  const steps = shared.fitCensoredGaussianSteps(rows,meanAt,covariance,noiseVariance);
  let step = steps.next();
  while (!step.done) step = steps.next();
  const fit = step.value;
  const predictions = predictionMean.map((_,i)=>fit.predict({i:n+i}));
  const result = {logLikelihood:fit.logLikelihood,predictions};
  if (predictionPriorCovariance !== undefined) {
    // Compute each unordered pair once; symmetry is exact in the wire result.
    const posterior = Array.from({length:m},()=>Array(m).fill(0));
    for (let i=0;i<m;i++) {
      posterior[i][i] = predictions[i].sd ** 2;
      for (let j=0;j<i;j++)
        posterior[i][j] = posterior[j][i] = fit.posteriorCovariance({i:n+i},{i:n+j});
    }
    result.posteriorCovariance = posterior;
  }
  return result;
}

function validProbe(probe, dimensions) {
  const {channels, cost} = probe;
  return Array.isArray(channels) && channels.length === dimensions &&
    channels.every(({mean, sd, transform}) => finite(mean) && finite(sd) && sd >= 0 &&
      ['identity', 'survival', 'inverse-exp'].includes(transform)) &&
    finite(cost) && cost >= 0;
}

// JSON adapter for the compiled evaluator; one fixed frontier per batch.
function paretoProbeBatch(points, dimensions, probes) {
  if (!Number.isInteger(dimensions) || dimensions < 1 || !Array.isArray(points) ||
      !Array.isArray(probes)) throw new RangeError('Invalid Pareto probe batch');
  const boxes = shared.uncoveredParetoBoxes(points, dimensions);
  const evaluate = shared.prepareParetoGain(boxes, dimensions);
  return probes.map(({channels, cost}) => {
    if (!validProbe({channels,cost}, dimensions))
      throw new RangeError('Invalid Pareto probe forecast or cost');
    const expectedGain = evaluate(channels);
    return {expectedGain, netValue: shared.bayesianProbeValue(expectedGain, cost)};
  });
}

// One covariance matrix per utility channel. Correlations are across
// candidates, not across different metric channels.
function validateLookahead(points, dimensions, probes, covariances, observationMode) {
  if (!Number.isInteger(dimensions) || dimensions < 1 || dimensions > 8 ||
      !Array.isArray(points) || !Array.isArray(probes) ||
      !probes.every(probe=>validProbe(probe,dimensions)) ||
      !['exact','first-survival-censored'].includes(observationMode) ||
      !Array.isArray(covariances) || covariances.length !== dimensions)
    throw new RangeError('Invalid Pareto lookahead batch');
  const n=probes.length;
  for (let k=0;k<dimensions;k++) {
    const cov=covariances[k];
    if (!matrix(cov,n,n)) throw new RangeError('Invalid posterior covariance dimensions');
    for (let i=0;i<n;i++) for (let j=0;j<=i;j++) {
      const bound=probes[i].channels[k].sd*probes[j].channels[k].sd;
      const tol=1e-10*Math.max(bound,Number.MIN_VALUE);
      if (Math.abs(cov[i][j]-cov[j][i])>tol ||
          Math.abs(cov[i][j])>bound+tol ||
          (i===j && Math.abs(cov[i][i]-bound)>tol))
        throw new RangeError('Covariance inconsistent with posterior marginals');
    }
  }
  return probes.map(({channels,cost})=>({axes:channels,cost}));
}

function finishSteps(steps) {
  let step=steps.next();
  while (!step.done) step=steps.next();
  return step.value;
}
function paretoLookaheadBatch(points, dimensions, probes, covariances, fantasyCount, observationMode) {
  if (!Number.isSafeInteger(fantasyCount) || fantasyCount<2 || fantasyCount%2)
    throw new RangeError('Invalid fantasy count');
  const actions=validateLookahead(points,dimensions,probes,covariances,observationMode);
  return finishSteps(shared.twoStepParetoValuesSteps(points,actions,(i,j,k)=>covariances[k][i][j],
    fantasyCount,observationMode));
}
function paretoRefinementBatch(points, dimensions, probes, covariances, options) {
  const actions=validateLookahead(points,dimensions,probes,covariances,options.observationMode);
  return finishSteps(shared.twoStepParetoRefinementSteps(points,actions,(i,j,k)=>covariances[k][i][j],options));
}

const operations = new Map([
  ...['decideOptimizationStopping','isOptimizationSearchComplete','dispatchBudgetBlock',
    'boundedExpectedImprovement','logBoundedExpectedImprovement','logNormalCdf',
    'lowerBoundGaussianUpdate','paretoEnvelope','normalizedParetoGap','paretoCoverGap',
    'softWithinGroupSlope','frontierContrastGroups','logCostAwareImprovement','gaussianRectangleProbability',
    'gaussianNoveltyUpper','gaussianRectangleLogProbability','binaryDecisionEntropy',
    'uncoveredParetoBoxes','gaussianAxisIntegral','expectedParetoGain','bayesianProbeValue','proposeThresholdProbe'].map(name=>[name,shared[name]]),
  ['fitGaussian',fitGaussian],
  ['paretoProbeBatch',paretoProbeBatch],
  ['paretoLookaheadBatch',paretoLookaheadBatch],
  ['paretoRefinementBatch',paretoRefinementBatch],
]);
function encode(key,value) {
  if (typeof value !== 'number' || Number.isFinite(value)) return value === undefined ? null : value;
  if (Number.isNaN(value)) throw new Error('Numerical operation returned NaN');
  return {$number:value === Infinity ? 'Infinity' : '-Infinity'};
}

try {
  const requests = JSON.parse(readFileSync(0,'utf8'));
  if (!Array.isArray(requests)) throw new TypeError('Expected an array of requests');
  const results = requests.map(({operation,args})=>{
    if (!operations.has(operation) || !Array.isArray(args)) throw new TypeError('Unknown operation or invalid arguments');
    return operations.get(operation)(...args);
  });
  process.stdout.write(JSON.stringify(results,encode));
} catch (error) {
  process.stderr.write(String(error.message ?? error) + '\n');
  process.exitCode = 1;
}
