import test from 'node:test';
import assert from 'node:assert/strict';
import { uncoveredParetoBoxes, gaussianAxisIntegral, expectedParetoGain, prepareParetoGain, preparePositiveParetoPayoffBound, positiveGainUpperBound, bayesianProbeValue } from './index.js';
test('union complement has no double counting', () => {
  const boxes = uncoveredParetoBoxes([[.8,.3],[.4,.7]],2);
  const x = [{mean:1,sd:0,transform:'identity'},{mean:1,sd:0,transform:'identity'}];
  assert.ok(Math.abs(expectedParetoGain(boxes,x) - .6) < 1e-12);
  assert.ok(expectedParetoGain(boxes,[{...x[0],mean:.4},{...x[1],mean:.7}]) < 1e-12);
});
test('exponential Gaussian integrals match numerical quadrature', () => {
  const transforms=['identity','survival','inverse-exp'], estimates=[0,0,0];
  const mean=.3, sd=.7, low=.17, high=.86;
  const dx=.0005;
  for(let x=-6;x<6;x+=dx) {
    const density=Math.exp(-(((x-mean)/sd)**2)/2)/(sd*Math.sqrt(2*Math.PI));
    for(const [i,transform] of transforms.entries()) {
      const y=transform==='identity'?x:transform==='survival'?1-Math.exp(x):Math.exp(-x);
      estimates[i]+=Math.max(0,Math.min(high,y)-low)*density*dx;
    }
  }
  for (const [i,transform] of transforms.entries()) {
    assert.ok(Math.abs(gaussianAxisIntegral(mean,sd,transform,low,high)-estimates[i])<1e-6, transform);
  }
});
test('cost and gain are paired, not extrema from different probes', () => {
  assert.ok(bayesianProbeValue(100,101)<0);
  assert.ok(bayesianProbeValue(1,2)<0);
  assert.ok(bayesianProbeValue(10,2)>0);
});

test('compiled Pareto integration matches the original direct box sum across repeated evaluations', () => {
  const boxes = uncoveredParetoBoxes([[.3,.8,.7,.9],[.6,.7,.8,.8],[.7,.5,.9,.4]],4);
  const evaluate = prepareParetoGain(boxes,4);
  for(const mean of [-.3,0,.3,.9]) {
    const channels = [
      {mean,sd:.4,transform:'survival'}, {mean:.9,sd:.07,transform:'identity'},
      {mean:.85,sd:.12,transform:'identity'}, {mean:.2,sd:.3,transform:'inverse-exp'},
    ];
    const direct = boxes.reduce((sum,box)=>sum+channels.reduce((v,c,i)=>
      v*gaussianAxisIntegral(c.mean,c.sd,c.transform,box.lower[i],box.upper[i]),1),0);
    assert.equal(evaluate(channels),direct);
  }
});

test('compiled evaluator invalidates only changed marginals and handles deterministic endpoints', () => {
  const boxes=uncoveredParetoBoxes([[.4,.9,.9,.8],[.8,.6,.7,.5]],4);
  const evaluate=prepareParetoGain(boxes,4);
  const channels=[{mean:-.5,sd:.4,transform:'survival'},{mean:.96,sd:.01,transform:'identity'},
    {mean:.98,sd:0,transform:'identity'},{mean:.3,sd:.5,transform:'inverse-exp'}];
  const original=evaluate(channels);
  assert.equal(evaluate(channels),original);
  channels[0].mean=-1;
  const direct=boxes.reduce((sum,box)=>sum+channels.reduce((v,c,i)=>
      v*gaussianAxisIntegral(c.mean,c.sd,c.transform,box.lower[i],box.upper[i]),1),0);
  assert.equal(evaluate(channels),direct);
  assert.ok(direct>original);
  channels[0].mean=-.5;
  assert.equal(evaluate(channels),original);
});


test('box payoff ceiling is tighter than the global chord and covers deterministic realized gain',()=>{
  const boxes=uncoveredParetoBoxes([[.5,.5]],2);
  const evaluate=preparePositiveParetoPayoffBound(boxes,2);
  const axes=(a,b,sd)=>[{mean:a,sd,transform:'identity'},{mean:b,sd,transform:'identity'}];
  const gain=prepareParetoGain(boxes,2);
  for(const a of [.2,.5,.8,1]) for(const b of [.1,.5,.9,1]) for(const cost of [0,.05,.3,.75,1]){
    const channels=axes(a,b,0);
    const actual=Math.max(0,gain(channels)-cost);
    const upper=evaluate(channels,cost);
    assert.ok(upper+1e-14>=actual);
    assert.ok(upper<=positiveGainUpperBound(.75,gain(channels),cost)+1e-14);
  }
  const channels=axes(.75,.85,.1);
  assert.ok(evaluate(channels,.1)<positiveGainUpperBound(.75,gain(channels),.1));
});
