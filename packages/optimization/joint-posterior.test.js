import assert from 'node:assert/strict';
import { test } from 'node:test';
import { evaluateJointGaussianPayoff, estimateJointOutcomeCovariance, covarianceToCorrelation, marginalHypervolume,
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

test('covariance validation is scale-aware and a constant axis cannot covary', () => {
  assert.deepEqual(covarianceToCorrelation([[0,0],[0,1e-20]]),[[1,0],[0,1]])
  assert.equal(covarianceToCorrelation([[0,1e-20],[1e-20,1e-20]]),undefined)
  assert.equal(covarianceToCorrelation([[1e-20,1e-21],[2e-21,1e-20]]),undefined)
  for(const scale of [1e-20,1,1e20]) {
    const correlation=covarianceToCorrelation([[scale,scale*.5],[scale*.5,scale]])
    assert.ok(Math.abs(correlation[0][1]-.5)<Number.EPSILON*2)
  }
  assert.equal(evaluateJointGaussianPayoff({channels:[{mean:0,sd:0},{mean:0,sd:1}],
    covariance:[[0,1e-20],[1e-20,1e-20]],payoff:()=>({gain:1})}),undefined)
});

test('scaled rank-deficient covariance is accepted but indefinite matrices are rejected', () => {
  const options={channels:[{mean:0,sd:1},{mean:0,sd:1}],
    payoff:([x,y])=>({gain:Math.abs(x-y)})};
  for (const scale of [1,2,3,6,12,18]) {
    const result=evaluateJointGaussianPayoff({...options,covariance:[[scale,scale],[scale,scale]]});
    assert.ok(result.expectedRawGain<1e-7);
    assert.ok(Math.abs(result.feasibleProbability-1)<1e-14);
  }
  assert.equal(evaluateJointGaussianPayoff({...options,covariance:[[3,3.01],[3.01,3]]}),undefined);
  assert.equal(evaluateJointGaussianPayoff({
    ...options,channels:[...options.channels,options.channels[0]],
    correlation:[[1,.9,.9],[.9,1,-.9],[.9,-.9,1]],
  }),undefined);
});

test('Monte Carlo reports no standard error from one draw and uses sample variance otherwise', () => {
  const options={channels:[{mean:0,sd:1}],integrationMethod:'monte-carlo',randomSeed:1,trackMeaningful:true};
  const one=evaluateJointGaussianPayoff({...options,sampleCount:1,payoff:([x])=>({gain:x*x})});
  assert.ok(Number.isFinite(one.expectedRawGain));
  assert.equal(Object.hasOwn(one,'monteCarloStandardError'),false);
  let index=0;
  const both=evaluateJointGaussianPayoff({...options,sampleCount:2,payoff:()=>({
    gain:1e12+2*index,meaningful:index++>0,
  })});
  assert.equal(both.monteCarloStandardError.rawGain,1);
  assert.equal(both.monteCarloStandardError.meaningfulGain,(1e12+2)/2);
  index=0;
  const censored=evaluateJointGaussianPayoff({...options,sampleCount:2,
    payoff:()=>index++>0?{gain:4,meaningful:true}:undefined});
  assert.equal(censored.expectedRawGain,2);
  assert.equal(censored.feasibleProbability,.5);
  assert.equal(censored.monteCarloStandardError.rawGain,2);
  assert.equal(censored.monteCarloStandardError.meaningfulGain,2);
});
