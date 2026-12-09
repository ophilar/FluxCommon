import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createCovarianceFactor, fitCensoredGaussianSteps, softWithinGroupSlope} from './index.js';
const finish = steps => { for(let step=steps.next();;step=steps.next()) if(step.done) return step.value; };
const close = (a,b) => assert.ok(Math.abs(a-b)<1e-10,`${a} != ${b}`);
const kernel=(a,b)=>Math.exp(-((a-b)**2)/2);
const factor=()=>createCovarianceFactor(kernel,(a,b)=>a===b,1e-6);
test('incremental factor equals fresh factor after appending and replacing coordinates',()=>{
  const cached=factor();
  for(const points of [[0,1],[0,1,2],[0,3,2],[0]]){
    const fresh=factor();
    finish(cached.update(points)); finish(fresh.update(points));
    assert.deepEqual(cached.whiten(points.map(x=>x+1)),fresh.whiten(points.map(x=>x+1)));
  }
});
test('only complete rows survive cancellation',()=>{
  const cached=factor();
  finish(cached.update([0]));
  const steps=cached.update([0,1,2]);
  steps.next(); steps.return();
  assert.equal(cached.size,1);
  finish(cached.update([0,1,2]));
  const fresh=factor(); finish(fresh.update([0,1,2]));
  assert.deepEqual(cached.whiten([1,2,3]),fresh.whiten([1,2,3]));
});
test('exact Gaussian conditioning matches analytic single-observation result',()=>{
  const noise=.01;
  const fit=finish(fitCensoredGaussianSteps([{x:0,value:2}],()=>0,(a,b)=>kernel(a.x,b.x),noise));
  const p=fit.predict({x:0});
  close(p.mean,2/(1+noise));
  close(p.sd,Math.sqrt(noise/(1+noise)));
  close(fit.logLikelihood,-.5*(Math.log(2*Math.PI*(1+noise))+4/(1+noise)));
});
test('lower-censored fit differs from an exact bound and retains uncertainty',()=>{
  const fit=finish(fitCensoredGaussianSteps([{x:0,value:2,censored:true}],()=>0,(a,b)=>kernel(a.x,b.x),1e-6));
  const exact=finish(fitCensoredGaussianSteps([{x:0,value:2}],()=>0,(a,b)=>kernel(a.x,b.x),1e-6));
  assert.ok(fit.predict({x:0}).mean>2);
  assert.ok(fit.predict({x:0}).sd>exact.predict({x:0}).sd);
  assert.ok(Number.isFinite(fit.logLikelihood));
});
test('within-family slope excludes between-family offsets and shrinks contrary sign',()=>{
  const rows=[{family:'a',coordinate:0,value:0},{family:'a',coordinate:1,value:2},{family:'b',coordinate:0,value:100},{family:'b',coordinate:1,value:102}];
  close(softWithinGroupSlope(rows,1,1),2);
  close(softWithinGroupSlope(rows,-1,1),1);
  close(softWithinGroupSlope(rows,-1,0),2);
});
