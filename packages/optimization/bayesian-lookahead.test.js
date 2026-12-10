import test from 'node:test';
import assert from 'node:assert/strict';
import {fitCensoredGaussianSteps, conditionalGaussian, twoStepParetoValuesSteps} from './index.js';
const finish = iterator => { for(let x=iterator.next();;x=iterator.next()) if(x.done) return x.value; };
const axis=(mean,sd)=>({mean,sd,transform:'identity'});
test('posterior cross covariance is conditioned on existing observations',()=>{
  const covariance=(a,b)=>Math.exp(-((a.x-b.x)**2)/2);
  const fit=finish(fitCensoredGaussianSteps([{x:0,value:0}],()=>0,covariance,1e-6));
  const a={x:1},b={x:2};
  assert.ok(Math.abs(fit.posteriorCovariance(a,a)-fit.predict(a).sd**2)<1e-12);
  assert.ok(Math.abs(fit.posteriorCovariance(a,b)-(covariance(a,b)-covariance(a,{x:0})*covariance(b,{x:0})/1.000001))<1e-12);
});
test('exact and censored Gaussian conditioning preserve valid variance',()=>{
  const a=axis(0,1), b=axis(.5,2);
  const exact=conditionalGaussian(b,a,1,1);
  assert.equal(exact.mean,1.5);
  assert.ok(Math.abs(exact.sd-Math.sqrt(3))<1e-12);
  const censored=conditionalGaussian(b,a,1,0,0);
  assert.ok(Math.abs(censored.mean-(.5+Math.sqrt(2/Math.PI)))<1e-6);
  assert.ok(censored.sd<2);
});
test('correlated information can justify probing even when both one-step values are negative',()=>{
  const actions=[{axes:[axis(.45,.25)],cost:.085},{axes:[axis(.45,.25)],cost:.085}];
  const values=finish(twoStepParetoValuesSteps([[.5]],actions,(i,j)=>i===j?.0625:-.0625,64));
  assert.ok(values.every(v=>v.oneStep<0));
  assert.ok(values.every(v=>v.continuation>0));
  assert.ok(values.some(v=>v.net>0), JSON.stringify(values));
  const independent=finish(twoStepParetoValuesSteps([[.5]],actions,()=>0,64));
  assert.ok(independent.every(v=>v.net<0));
});
test('single available action reduces to exact one-step value',()=>{
  const values=finish(twoStepParetoValuesSteps([[.5]],[{axes:[axis(.4,.1)],cost:.1}],()=>0));
  assert.equal(values[0].continuation,0);
  assert.equal(values[0].net,values[0].oneStep);
});


test('exact observation mode is distinct from first survival censoring',()=>{
  const actions=[{axes:[{mean:.1,sd:.5,transform:'survival'},axis(.5,.3)],cost:0},
    {axes:[{mean:-.3,sd:.4,transform:'survival'},axis(.5,.3)],cost:0}];
  const cov=(i,j,k)=>k===0?.15:.08;
  const legacy=finish(twoStepParetoValuesSteps([],actions,cov,32));
  const censored=finish(twoStepParetoValuesSteps([],actions,cov,32,'first-survival-censored'));
  const exact=finish(twoStepParetoValuesSteps([],actions,cov,32,'exact'));
  assert.deepEqual(legacy,censored);
  assert.equal(exact[0].oneStep,censored[0].oneStep);
  assert.notEqual(exact[0].continuation,censored[0].continuation);
  assert.throws(()=>finish(twoStepParetoValuesSteps([],actions,cov,32,'unknown')),RangeError);
});
