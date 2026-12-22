import {test} from 'node:test';
import assert from 'node:assert/strict';
import {gaussianRectangleProbability, gaussianAxisIntegral, boundedExpectedImprovement, logBoundedExpectedImprovement, logNormalCdf, lowerBoundGaussianUpdate, paretoEnvelope, normalizedParetoGap, paretoCoverGap} from './index.js';
const close = (actual, expected, tolerance = 1e-6) => assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} != ${expected}`);
test('bounded expected improvement preserves OS normalized results and arbitrary upper bound', () => {
  close(boundedExpectedImprovement(.9,.95,0,1),.05);
  close(boundedExpectedImprovement(.9,1.2,0,1),.1);
  close(boundedExpectedImprovement(.9,.8,0,1),0);
  close(boundedExpectedImprovement(.9,.9,.1,1),.0315627);
  close(boundedExpectedImprovement(9,9,1,10),.315627,1e-5);
  close(Math.exp(logBoundedExpectedImprovement(.9,.9,.1,1)),.0315627);
  assert.equal(logBoundedExpectedImprovement(1,.9,.1,1),-Infinity);
  assert.ok(logNormalCdf(-40)<-800);
  const tiny=logBoundedExpectedImprovement(.9,.1,.01,1);
  assert.ok(Number.isFinite(tiny));
  assert.ok(logBoundedExpectedImprovement(.9,.2,.01,1)>tiny);
});
test('censored lower-bound evidence is not an exact observation', () => {
  const small=lowerBoundGaussianUpdate(0,1,0), large=lowerBoundGaussianUpdate(0,1,2);
  close(small.mean,Math.sqrt(2/Math.PI));
  close(small.variance,1-2/Math.PI);
  assert.ok(large.mean>2 && large.variance<small.variance && large.logLikelihood<small.logLikelihood);
  assert.ok(lowerBoundGaussianUpdate(0,1,40).mean>40);
});
test('Pareto skyline retains tradeoffs, removes dominated points and duplicates', () => {
  const a={x:.9,y:.3},b={x:.5,y:.8};
  assert.deepEqual(paretoEnvelope([a,{x:.4,y:.5},b,{...b}]),[b,a]);
});
test('gap captures a missed joint tradeoff even if each axis independently reaches 1', () => {
  const points=[{x:1,y:0},{x:0,y:1}];
  assert.deepEqual(normalizedParetoGap(points,[{x:.5,y:.5}]),{cover:.5,hypervolume:.25,gap:.5});
  assert.deepEqual(normalizedParetoGap(points,[]),{cover:0,hypervolume:0,gap:0});
  assert.equal(normalizedParetoGap([],points),undefined);
  assert.equal(normalizedParetoGap(points,[{x:NaN,y:1}]),undefined);
});

test('single-corner cover agrees with full normalized gap cover', () => {
  const points = [{x:1,y:0},{x:0,y:1}];
  const corner = {x:.5,y:.5};
  assert.equal(paretoCoverGap(points,corner),normalizedParetoGap(points,[corner]).cover);
  assert.equal(paretoCoverGap(points,{x:.5,y:0}),0);
});

test('positive Gaussian uncertainty is not erased merely by changing units', () => {
  const rectangle = gaussianRectangleProbability([{mean:0,sd:1}],[{lower:-1,upper:1}]);
  const improvement = boundedExpectedImprovement(0,0,1,1);
  for (const scale of [1e-20, 1e-100]) {
    assert.equal(gaussianRectangleProbability([{mean:0,sd:scale}],[{lower:-scale,upper:scale}]),rectangle);
    assert.ok(Math.abs(boundedExpectedImprovement(0,0,scale,scale)/scale-improvement)<1e-14);
    assert.ok(Math.abs(Math.exp(logBoundedExpectedImprovement(0,0,scale,scale)-Math.log(scale))-improvement)<1e-14);
    assert.ok(Math.abs(gaussianAxisIntegral(0,scale,'identity',0,scale)/scale-improvement)<1e-14);
  }
  assert.equal(gaussianRectangleProbability([{mean:0,sd:0}],[{lower:0,upper:0}]),1);
  assert.equal(boundedExpectedImprovement(0,0,0,1),0);
});
