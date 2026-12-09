import * as shared from './index.js';
import {readFileSync} from 'node:fs';

// The bridge is transport only. Numerical behavior belongs to index.js.
const finite = value => typeof value === 'number' && Number.isFinite(value);
const vector = (values, length) => Array.isArray(values) &&
  values.length === length && values.every(finite);
const matrix = (values, rows, columns) => Array.isArray(values) &&
  values.length === rows && values.every(row => vector(row, columns));

function fitGaussian(input) {
  const {observations, trainingMean, trainingCovariance, predictionMean,
    predictionCovariance, predictionVariance, noiseVariance} = input;
  const n = observations.length, m = predictionMean.length;
  if (!observations.every(row => finite(row.value) &&
      (row.censored === undefined || row.censored === true)) ||
      !vector(trainingMean,n) || !matrix(trainingCovariance,n,n) ||
      !vector(predictionMean,m) || !matrix(predictionCovariance,m,n) ||
      !vector(predictionVariance,m) || predictionVariance.some(v => v < 0) ||
      trainingCovariance.some((row,i) => row[i] < 0) ||
      !finite(noiseVariance) || noiseVariance <= 0)
    throw new RangeError('Invalid Gaussian batch dimensions or values');
  const rows = observations.map((row,i) => ({...row,i}));
  const meanAt = ({i}) => i < n ? trainingMean[i] : predictionMean[i-n];
  const covariance = (a,b) => {
    if (a.i < n && b.i < n) return trainingCovariance[a.i][b.i];
    if (a.i >= n && b.i < n) return predictionCovariance[a.i-n][b.i];
    if (b.i >= n && a.i < n) return predictionCovariance[b.i-n][a.i];
    if (a.i === b.i) return predictionVariance[a.i-n];
    throw new Error('Off-diagonal prediction covariance is not supplied');
  };
  const steps = shared.fitCensoredGaussianSteps(rows,meanAt,covariance,noiseVariance);
  let step = steps.next();
  while (!step.done) step = steps.next();
  const fit = step.value;
  return {logLikelihood:fit.logLikelihood,predictions:predictionMean.map((_,i)=>fit.predict({i:n+i}))};
}

// JSON adapter for the compiled evaluator; one fixed frontier per batch.
function paretoProbeBatch(points, dimensions, probes) {
  if (!Number.isInteger(dimensions) || dimensions < 1 || !Array.isArray(points) ||
      !Array.isArray(probes)) throw new RangeError('Invalid Pareto probe batch');
  const boxes = shared.uncoveredParetoBoxes(points, dimensions);
  const evaluate = shared.prepareParetoGain(boxes, dimensions);
  return probes.map(({channels, cost}) => {
    if (!Array.isArray(channels) || channels.length !== dimensions ||
        !channels.every(({mean, sd, transform}) => finite(mean) && finite(sd) && sd >= 0 &&
          ['identity', 'survival', 'inverse-exp'].includes(transform)) ||
        !finite(cost) || cost < 0) throw new RangeError('Invalid Pareto probe forecast or cost');
    const expectedGain = evaluate(channels);
    return {expectedGain, netValue: shared.bayesianProbeValue(expectedGain, cost)};
  });
}

const operations = new Map([
  ...['decideOptimizationStopping','isOptimizationSearchComplete','dispatchBudgetBlock',
    'boundedExpectedImprovement','logBoundedExpectedImprovement','logNormalCdf',
    'lowerBoundGaussianUpdate','paretoEnvelope','normalizedParetoGap','paretoCoverGap',
    'softWithinGroupSlope','logCostAwareImprovement','gaussianRectangleProbability',
    'gaussianNoveltyUpper','gaussianRectangleLogProbability','binaryDecisionEntropy',
    'uncoveredParetoBoxes','gaussianAxisIntegral','expectedParetoGain','bayesianProbeValue'].map(name=>[name,shared[name]]),
  ['fitGaussian',fitGaussian],
  ['paretoProbeBatch',paretoProbeBatch],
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
