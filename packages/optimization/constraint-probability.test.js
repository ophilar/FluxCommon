import test from 'node:test';
import assert from 'node:assert/strict';
import {gaussianRectangleLogProbability, gaussianRectangleProbability} from './index.js';

test('log feasibility retains ranking in underflowing independent tails', () => {
  const channel = {mean:0,sd:1};
  const near = [{lower:40,upper:41}];
  const far = [{lower:45,upper:46}];
  assert.equal(gaussianRectangleProbability([channel],near),0);
  const a = gaussianRectangleLogProbability([channel],near);
  const b = gaussianRectangleLogProbability([channel],far);
  assert.ok(Number.isFinite(a) && Number.isFinite(b) && a>b);
  assert.equal(gaussianRectangleLogProbability([channel,channel],[...near,...far]),a+b);
  assert.equal(a,gaussianRectangleLogProbability([channel],[{lower:-41,upper:-40}]));
});
test('deterministic feasibility is inclusive; ordinary scores match log scores', () => {
  assert.equal(gaussianRectangleLogProbability([{mean:1,sd:0}],[{lower:1,upper:2}]),0);
  assert.equal(gaussianRectangleLogProbability([{mean:3,sd:0}],[{lower:1,upper:2}]),-Infinity);
  assert.ok(Math.abs(gaussianRectangleLogProbability([{mean:0,sd:1}],[{upper:0}])-Math.log(.5))<1e-6);
});
