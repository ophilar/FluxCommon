import test from 'node:test';
import assert from 'node:assert/strict';
import { gaussianRectangleProbability, gaussianNoveltyUpper, binaryDecisionEntropy } from './index.js';

test('independent Gaussian rectangles and deterministic inclusive boundaries', () => {
  const normal = {mean: 0, sd: 1};
  assert.ok(Math.abs(gaussianRectangleProbability([normal, normal], [{upper: 0}, {lower: 0}]) - .25) < 1e-6);
  assert.equal(gaussianRectangleProbability([{mean: 1, sd: 0}], [{lower: 1, upper: 1}]), 1);
  assert.equal(gaussianRectangleProbability([{mean: 1, sd: 0}], [{upper: 0}]), 0);
  assert.equal(gaussianRectangleProbability([normal], [{lower: 2, upper: 1}]), 0);
  assert.ok(gaussianRectangleProbability([normal], [{lower: 8, upper: 9}]) > 0);
});
test('novelty respects feasibility, joint coverage and full coverage', () => {
  const channels = [{mean: 0, sd: 1}, {mean: 0, sd: 1}];
  const feasible = [{upper: 0}, {}];
  const novel = gaussianNoveltyUpper(channels, feasible, [[{}, {upper: 0}]]);
  assert.ok(Math.abs(novel - .25) < 1e-6);
  assert.equal(gaussianNoveltyUpper(channels, feasible, [[{}, {}]]), 0);
  assert.ok(Math.abs(gaussianNoveltyUpper(channels, feasible, []) - .5) < 1e-6);
});
test('decision information is symmetric and largest for an ambiguous outcome', () => {
  assert.equal(binaryDecisionEntropy(0), 0);
  assert.equal(binaryDecisionEntropy(1), 0);
  assert.ok(Math.abs(binaryDecisionEntropy(.5) - Math.log(2)) < 1e-15);
  assert.ok(Math.abs(binaryDecisionEntropy(.1) - binaryDecisionEntropy(.9)) < 1e-15);
  assert.ok(binaryDecisionEntropy(.5) > binaryDecisionEntropy(.1));
});
