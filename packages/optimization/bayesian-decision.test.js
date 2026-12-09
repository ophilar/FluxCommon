import test from 'node:test';
import assert from 'node:assert/strict';
import { uncoveredParetoBoxes, gaussianAxisIntegral, expectedParetoGain, bayesianProbeValue } from './index.js';
test('union complement has no double counting', () => {
  const boxes = uncoveredParetoBoxes([[.8,.3],[.4,.7]],2);
  const x = [{mean:1,sd:0,transform:'identity'},{mean:1,sd:0,transform:'identity'}];
  assert.ok(Math.abs(expectedParetoGain(boxes,x) - .6) < 1e-12);
  assert.ok(expectedParetoGain(boxes,[{...x[0],mean:.4},{...x[1],mean:.7}]) < 1e-12);
});
test('exponential Gaussian integrals match numerical quadrature', () => {
  for (const transform of ['identity','survival','inverse-exp']) {
    const mean=.3, sd=.7, low=.17, high=.86;
    let estimate=0;
    const dx=.0005;
    for(let x=-6;x<6;x+=dx) {
      const y=transform==='identity'?x:transform==='survival'?1-Math.exp(x):Math.exp(-x);
      estimate+=Math.max(0,Math.min(high,y)-low)*Math.exp(-(((x-mean)/sd)**2)/2)/(sd*Math.sqrt(2*Math.PI))*dx;
    }
    assert.ok(Math.abs(gaussianAxisIntegral(mean,sd,transform,low,high)-estimate)<1e-6, transform);
  }
});
test('cost and gain are paired, not extrema from different probes', () => {
  assert.ok(bayesianProbeValue(100,101)<0);
  assert.ok(bayesianProbeValue(1,2)<0);
  assert.ok(bayesianProbeValue(10,2)>0);
});
