import test from 'node:test';
import assert from 'node:assert/strict';
import {fitCensoredGaussianSteps, conditionalGaussian, twoStepParetoValuesSteps, twoStepParetoRefinementSteps, twoStepNetUpperBound, positiveGainUpperBound} from './index.js';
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

test('nested refinement agrees with fixed resolution and only evaluates new fantasies',()=>{
  const actions=[{axes:[axis(.45,.25)],cost:.108},{axes:[axis(.45,.25)],cost:.108}];
  const cov=(i,j)=>i===j?.0625:-.0625;
  const iterator=twoStepParetoRefinementSteps([[.5]],actions,cov,{
    initialFantasyCount:16,maxFantasyCount:1024,absoluteTolerance:.001,observationMode:'exact'});
  let count=0, step=iterator.next();
  while(!step.done){count++;step=iterator.next();}
  const result=step.value;
  assert.equal(count,actions.length*result.fantasyCount);
  assert.deepEqual(result.values,finish(twoStepParetoValuesSteps([[.5]],actions,cov,result.fantasyCount,'exact')));
  assert.equal(result.status,'probe-supported');
  assert.equal(result.optimalityCertified,false);
  assert.equal(result.rankingStable,false);
  assert.ok(result.fantasyCount>=64);
});
test('stable negative estimates support only a numerical sign; near-zero stays unresolved',()=>{
  const options={initialFantasyCount:4,maxFantasyCount:16,absoluteTolerance:.001,observationMode:'exact'};
  const a=cost=>[{axes:[axis(.5,0)],cost}];
  const negative=finish(twoStepParetoRefinementSteps([[.5]],a(.1),()=>0,options));
  assert.equal(negative.status,'stop-supported');
  assert.equal(negative.fantasyCount,16);
  assert.equal(negative.optimalityCertified,false);
  const zero=finish(twoStepParetoRefinementSteps([[.5]],a(0),()=>0,options));
  assert.equal(zero.status,'unresolved');
  assert.equal(zero.fantasyCount,16);
  assert.throws(()=>finish(twoStepParetoRefinementSteps([],a(0),()=>0,{...options,maxFantasyCount:20})),RangeError);
});


test('reuses censored continuation and immutable incumbent partition across refinement',()=>{
  const rate={mean:1,sd:0,transform:'survival'};
  const actions=[{axes:[rate,axis(.8,.2)],cost:.01},{axes:[{mean:-.8,sd:.4,transform:'survival'},axis(.7,.2)],cost:.01}];
  const frontier=[[.2,.3],[.1,.5]];
  const original=JSON.stringify(frontier);
  const covariance=()=>0;
  const small=finish(twoStepParetoValuesSteps(frontier,actions,covariance,16));
  const large=finish(twoStepParetoValuesSteps(frontier,actions,covariance,64));
  assert.ok(Math.abs(small[0].continuation-large[0].continuation)<1e-14);
  assert.equal(small[0].oneStep,-.01);
  assert.ok(small[0].continuation>0);
  assert.equal(JSON.stringify(frontier),original);
});


test('independent negative-value second actions cannot improve continuation',()=>{
  const actions=[{axes:[axis(.45,.25)],cost:.085},{axes:[axis(.45,.25)],cost:.085},
    {axes:[axis(.1,.01)],cost:.1}];
  const cov=(i,j)=>i<2&&j<2?-.0625:0;
  const all=finish(twoStepParetoValuesSteps([[.5]],actions,cov,64,'exact'));
  const pair=finish(twoStepParetoValuesSteps([[.5]],actions.slice(0,2),cov,64,'exact'));
  assert.deepEqual(all.slice(0,2),pair);
  assert.equal(all[2].continuation,0);
});


test('two-step bound covers the option to skip the second action',()=>{
  // With G=0 or U equally likely, expected first gain=.5.
  // At G=0 the second action can add .4 net; otherwise stop.
  // Simply subtracting both costs from U would underestimate option value.
  assert.ok(Math.abs(twoStepNetUpperBound(1,.5,.55,.6)-.15)<1e-14);
  for(const c of [0,.1,.5,1,2]) {
    for(const gains of [[0,1],[.3,.7],[.2,.4,.9],[.1]]) {
      const mean=gains.reduce((sum,g)=>sum+g,0)/gains.length;
      const actual=gains.reduce((sum,g)=>sum+g-.3+Math.max(0,1-g-c),0)/gains.length;
      assert.ok(actual<=twoStepNetUpperBound(1,mean,.3,c)+1e-14);
    }
  }
  assert.equal(twoStepNetUpperBound(0,0,.2,.1),-.2);
  assert.throws(()=>twoStepNetUpperBound(1,1.1,0,0),RangeError);
});


test('perfect-information ceiling bounds optional continuation without observing the gain',()=>{
  for(const cost of [0,.05,.3,.8,1,2]) {
    for(const gains of [[0,1],[.3,.7],[.1,.4,.9],[.2]]) {
      const mean=gains.reduce((sum,g)=>sum+g,0)/gains.length;
      const actual=gains.reduce((sum,g)=>sum+Math.max(0,g-cost),0)/gains.length;
      assert.ok(actual<=positiveGainUpperBound(1,mean,cost)+1e-14);
    }
  }
  assert.equal(positiveGainUpperBound(0,0,.1),0);
  assert.throws(()=>positiveGainUpperBound(1,1.1,0),RangeError);
});


test('five-axis continuation preserves permutation-equivalent values and exact unchanged-frontier bounds',()=>{
  const rate=(mean,sd)=>({mean,sd,transform:'survival'});
  const inverse=(mean,sd)=>({mean,sd,transform:'inverse-exp'});
  const actions=[
    {axes:[rate(1,0),axis(.9,.1),axis(.9,.1),inverse(.3,.1),inverse(.2,.1)],cost:.01},
    {axes:[rate(-.7,.2),axis(.9,.1),axis(.8,.1),inverse(.5,.1),inverse(.4,.1)],cost:.02},
    {axes:[rate(-.3,.2),axis(.7,.1),axis(.7,.1),inverse(.4,.1),inverse(.6,.1)],cost:.01},
    {axes:[rate(-.4,.2),axis(.8,.1),axis(.9,.1),inverse(.1,.1),inverse(.2,.1)],cost:.015},
  ];
  const frontier=[[.2,.8,.8,.5,.5],[.4,.6,.7,.6,.6]];
  const covariance=(i,j,k)=>k!==0&&((i===0&&j===1)||(i===1&&j===0))?.005:
    (i===1&&j===2)||(i===2&&j===1)?(k===0?.02:.005):0;
  const permutation=[3,1,0,2];
  for(const mode of ['exact','first-survival-censored']) {
    const result=finish(twoStepParetoValuesSteps(frontier,actions,covariance,64,mode));
    const reordered=finish(twoStepParetoValuesSteps(frontier,permutation.map(i=>actions[i]),
      (i,j,k)=>covariance(permutation[i],permutation[j],k),64,mode));
    assert.deepEqual(reordered,permutation.map(i=>result[i]));
    if(mode==='first-survival-censored')
      assert.ok(Math.abs(result[0].continuation-Math.max(0,...result.slice(1).map(v=>v.oneStep)))<1e-14);
  }
});


test('future decision computation is charged only to continuation',()=>{
  const actions=[{axes:[axis(.8,0)],cost:.01},{axes:[axis(.9,0)],cost:.01}];
  const initial=finish(twoStepParetoValuesSteps([[.5]],actions,()=>0));
  const charged=finish(twoStepParetoValuesSteps([[.5]],actions.map(a=>({...a,continuationCost:.2})),()=>0));
  assert.equal(initial[0].oneStep,charged[0].oneStep);
  assert.ok(initial[0].continuation>0);
  assert.equal(charged[0].continuation,0);
  assert.throws(()=>finish(twoStepParetoValuesSteps([], [{...actions[0],continuationCost:-1}],()=>0)),RangeError);
});

test('ranking refinement retains complete stages and does not repeat equal-action fantasies',()=>{
  const actions=[{axes:[axis(.8,0)],cost:.01},{axes:[axis(.8,0)],cost:.01}];
  const options={initialFantasyCount:4,maxFantasyCount:32,absoluteTolerance:.001,observationMode:'exact'};
  const ordinary=finish(twoStepParetoRefinementSteps([[.5]],actions,()=>0,options));
  const stages=[];
  const refined=finish(twoStepParetoRefinementSteps([[.5]],actions,()=>0,{...options,resolveRanking:true},s=>stages.push(s)));
  assert.equal(ordinary.fantasyCount,16);
  assert.equal(refined.fantasyCount,32);
  assert.equal(refined.status,'probe-supported');
  assert.equal(refined.rankingStable,false);
  assert.deepEqual(stages.map(s=>s.history.length),[1,2,3,4]);
  assert.deepEqual(refined.values,ordinary.values);
});
