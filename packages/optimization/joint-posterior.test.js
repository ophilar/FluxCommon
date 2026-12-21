import assert from 'node:assert/strict';
import { test } from 'node:test';
import { evaluateJointGaussianPayoff, estimateJointOutcomeCovariance, marginalHypervolume,
  uncoveredParetoBoxes } from './index.js';

test('joint covariance uses complete observations on explicit axes', () => {
  const fit=estimateJointOutcomeCovariance([[1,4],[2,6],[3,8]],['x','y']);
  assert.deepEqual(fit.covariance,[[1,2],[2,4]]);
  assert.equal(estimateJointOutcomeCovariance([[1,2],[3]],['x','y']),undefined);
});

test('Monte Carlo uses the same latent draw for every correlated output', () => {
  const common={channels:[{mean:0,sd:1},{mean:0,sd:1}],integrationMethod:'monte-carlo',
    sampleCount:512,randomSeed:'dependence',payoff:([x,y])=>x>0&&y<0?{gain:1}:undefined};
  assert.equal(evaluateJointGaussianPayoff({...common,correlation:[[1,1],[1,1]]}).expectedRawGain,0);
  assert.ok(evaluateJointGaussianPayoff({...common,correlation:[[1,0],[0,1]]}).expectedRawGain>0);
  assert.ok(evaluateJointGaussianPayoff({...common,correlation:[[1,-1],[-1,1]]}).expectedRawGain>.4);
  assert.equal(evaluateJointGaussianPayoff({...common,correlation:[[1,.4],[.2,1]]}),undefined);
});

test('fixed zero-variance draws preserve exact hypervolume gain', () => {
  const boxes=uncoveredParetoBoxes([[.5,.5]],2);
  const payoff=draw=>({gain:marginalHypervolume(draw,boxes),meaningful:true});
  const result=evaluateJointGaussianPayoff({channels:[{mean:.75,sd:0},{mean:.75,sd:0}],
    covariance:[[0,0],[0,0]],quadratureOrder:2,payoff,trackMeaningful:true});
  assert.equal(result.expectedRawGain,.3125);
  assert.equal(result.expectedMeaningfulGain,.3125);
  assert.equal(result.feasibleProbability,1);
});
