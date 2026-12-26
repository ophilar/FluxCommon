import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createJointCovarianceAccumulator, evaluateJointGaussianPayoff, prepareJointGaussianPayoff, estimateJointOutcomeCovariance, estimateConditionalJointOutcomeCovariance, covarianceToCorrelation, marginalHypervolume,
  uncoveredParetoBoxes } from './index.js';

test('joint covariance uses complete observations on explicit axes', () => {
  const fit=estimateJointOutcomeCovariance([[1,4],[2,6],[3,8]],['x','y']);
  assert.deepEqual(fit.covariance,[[1,2],[2,4]]);
  assert.equal(estimateJointOutcomeCovariance([[1,2],[3]],['x','y']),undefined);
});

const conditionalRows = () => {
  const rows=[]
  for(const x of [-1,1]) for(const y of [-1,1]) for(const z of [-1,1])
    rows.push([x,y,z,10+2*x-3*y+.5*z+2*x*y*z])
  return rows
}
const conditionalAxes=['x','y','z','e']
const close=(actual,expected,tolerance=1e-10)=>assert.ok(Math.abs(actual-expected)<=tolerance*Math.max(1,Math.abs(expected)),`${actual} != ${expected}`)

test('conditional covariance uses every observed predictor and only paired timing in an analytic full-rank problem',()=>{
  const rows=[...conditionalRows(),[2,0,0,undefined],[-2,0,0,undefined]]
  const frozen=Object.freeze(rows.map(row=>Object.freeze(row)))
  const fit=estimateConditionalJointOutcomeCovariance(frozen,conditionalAxes)
  assert.equal(fit.status,'available')
  assert.equal(fit.joint.evidence,'conditional-masked-joint-outcomes')
  assert.equal(fit.joint.statisticalCoverage,false)
  assert.equal(fit.observations,10)
  assert.equal(fit.pairedObservations,8)
  assert.equal(fit.missingObservations,2)
  assert.equal(fit.conditional.assumption,'conditional-target-axis-invariant-given-observed-axes')
  assert.equal(fit.conditional.residualDegreesOfFreedom,4)
  fit.conditional.coefficients.forEach((beta,i)=>close(beta,[2,-3,.5][i]))
  close(fit.conditional.residualVariance,8)
  assert.deepEqual(fit.marginal,estimateJointOutcomeCovariance(rows.map(row=>row.slice(0,3)),conditionalAxes.slice(0,3)))
  const expected=[[16/9,0,0,32/9],[0,8/9,0,-24/9],[0,0,8/9,4/9],[32/9,-24/9,4/9,(64+72+2)/9+8]]
  fit.joint.covariance.forEach((row,i)=>row.forEach((value,j)=>close(value,expected[i][j])))
  fit.joint.mean.forEach((value,i)=>close(value,[0,0,0,10][i]))
  // The result must be a usable PSD covariance, not merely pairwise estimates.
  const payoff=evaluateJointGaussianPayoff({channels:conditionalAxes.map(()=>({mean:0,sd:1})),covariance:fit.joint.covariance,
    integrationMethod:'monte-carlo',sampleCount:32,randomSeed:'conditional-psd',payoff:()=>({gain:1})})
  assert.equal(payoff.expectedRawGain,1)
  assert.equal(frozen[8][3],undefined)
  assert.equal(frozen[0][3],10+2*-1-3*-1+.5*-1+2*-1*-1*-1)
})

test('complete observations retain the exact existing joint covariance result',()=>{
  const rows=conditionalRows().slice(0,3)
  const fit=estimateConditionalJointOutcomeCovariance(rows,conditionalAxes)
  assert.equal(fit.status,'available')
  assert.equal(fit.missingObservations,0)
  assert.equal(fit.conditional,undefined)
  assert.deepEqual(fit.joint,estimateJointOutcomeCovariance(rows,conditionalAxes))
})

test('conditional covariance is invariant to independent changes of predictor and timing units',()=>{
  const rows=[...conditionalRows(),[2,0,0,undefined],[-2,0,0,undefined]]
  const scales=[1e-9,1e9,1e-3,1e5]
  const scaled=rows.map(row=>row.map((value,i)=>value===undefined?undefined:value*scales[i]))
  const a=estimateConditionalJointOutcomeCovariance(rows,conditionalAxes)
  const b=estimateConditionalJointOutcomeCovariance(scaled,conditionalAxes)
  assert.equal(b.status,'available')
  const corrA=covarianceToCorrelation(a.joint.covariance),corrB=covarianceToCorrelation(b.joint.covariance)
  corrA.forEach((row,i)=>row.forEach((value,j)=>close(corrB[i][j],value)))
  b.conditional.coefficients.forEach((beta,i)=>close(beta*scales[i]/scales[3],a.conditional.coefficients[i]))
  close(b.conditional.residualVariance/scales[3]**2,a.conditional.residualVariance)
})

test('conditional covariance reports unidentifiable timing while retaining all measured predictor evidence',()=>{
  const sparse=[...conditionalRows().slice(0,4),[2,3,5,undefined]]
  const fit=estimateConditionalJointOutcomeCovariance(sparse,conditionalAxes)
  assert.equal(fit.status,'unidentifiable')
  assert.equal(fit.reason,'insufficient-paired-degrees-of-freedom')
  assert.equal(fit.joint,undefined)
  assert.deepEqual(fit.marginal,estimateJointOutcomeCovariance(sparse.map(row=>row.slice(0,3)),conditionalAxes.slice(0,3)))
  const singular=Array.from({length:8},(_,i)=>[i,2*i,3*i,i+1])
  singular.push([0,1,2,undefined])
  const rank=estimateConditionalJointOutcomeCovariance(singular,conditionalAxes)
  assert.equal(rank.status,'unidentifiable')
  assert.equal(rank.reason,'rank-deficient-paired-predictors')
  assert.equal(rank.joint,undefined)
  assert.equal(rank.marginal.observations,9)
  const absent=estimateConditionalJointOutcomeCovariance([[1,undefined],[2,undefined]],['x','e'])
  assert.equal(absent.reason,'insufficient-paired-degrees-of-freedom')
  assert.deepEqual(absent.marginal.covariance,[[.5]])
  assert.equal(estimateConditionalJointOutcomeCovariance([[1,undefined]],['x','e']).reason,'insufficient-observed-outcomes')
})

test('conditional covariance rejects invalid missingness and nonfinite values rather than imputing them',()=>{
  for(const row of [[undefined,2,3,4],[1,NaN,3,4],[1,2,3,Infinity],[1,2,3,null],[1,2,3]])
    assert.equal(estimateConditionalJointOutcomeCovariance([row],conditionalAxes),undefined)
  assert.equal(estimateConditionalJointOutcomeCovariance([[1,2]],['x','x']),undefined)
})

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

test('joint covariance rejects sparse axes, sparse rows and nonfinite moments',()=>{
  const dense=[[1,2],[2,3]]
  assert.equal(estimateJointOutcomeCovariance([[1,,],[2,3]],['x','y']),undefined)
  assert.equal(estimateJointOutcomeCovariance([[1,2],,[2,3]],['x','y']),undefined)
  assert.equal(estimateJointOutcomeCovariance(dense,['x',,]),undefined)
  assert.equal(estimateConditionalJointOutcomeCovariance([[1,2],,[2,3]],['x','y']),undefined)
  assert.equal(estimateConditionalJointOutcomeCovariance([[1,,],[2,3]],['x','y']),undefined)
  assert.equal(estimateConditionalJointOutcomeCovariance(dense,['x',,]),undefined)
  const overflow=[[-1e308,0],[1e308,1]]
  assert.equal(estimateJointOutcomeCovariance(overflow,['x','y']),undefined)
  assert.equal(estimateConditionalJointOutcomeCovariance(overflow,['x','y']).reason,'non-finite-numerical-result')
  assert.deepEqual(estimateJointOutcomeCovariance(dense,['x','y']).covariance,[[.5,.5],[.5,.5]])
})

test('joint payoff rejects malformed sparse covariance, correlation and channels without dispatching',()=>{
  const channels=[{mean:0,sd:1},{mean:0,sd:1}],payoff=()=>{throw new Error('must not dispatch')}
  for(const matrix of [[[1,,],[0,1]],[[1,0],,],[[,0],[0,1]]]){
    assert.equal(covarianceToCorrelation(matrix),undefined)
    assert.equal(evaluateJointGaussianPayoff({channels,correlation:matrix,payoff}),undefined)
    assert.equal(evaluateJointGaussianPayoff({channels,covariance:matrix,payoff}),undefined)
  }
  assert.equal(evaluateJointGaussianPayoff({channels:[channels[0],,],payoff}),undefined)
})
test('streaming covariance supports disjoint merges, order and large offsets',()=>{
  const axes=['x','y','z'],base=1e12
  const rows=Array.from({length:100},(_,i)=>[base+i%7,-base+(i%11)*2,base+(i%13)*3])
  const direct=createJointCovarianceAccumulator(axes),left=createJointCovarianceAccumulator(axes),right=createJointCovarianceAccumulator(axes),reverse=createJointCovarianceAccumulator(axes)
  for(const row of rows)assert.equal(direct.append(row),true)
  for(const [i,row] of rows.entries())assert.equal((i<37?left:right).append(row),true)
  assert.equal(left.merge(right.snapshot()),true)
  for(const row of [...rows].reverse())assert.equal(reverse.append(row),true)
  const expected=estimateJointOutcomeCovariance(rows.map(row=>[row[0]-base,row[1]+base,row[2]-base]),axes)

  for(const snapshot of [left.snapshot(),reverse.snapshot(),direct.snapshot()]){
    assert.equal(snapshot.observations,rows.length)
    snapshot.covariance.forEach((row,i)=>row.forEach((value,j)=>close(value,expected.covariance[i][j],1e-12)))
    snapshot.mean.forEach((value,i)=>assert.ok(Math.abs(value-[base,-base,base][i]-expected.mean[i])<.0002))
  }
})

test('streaming rejected updates are atomic and empty/single snapshots have no covariance',()=>{
  assert.equal(createJointCovarianceAccumulator(['x',,]),undefined)
  const a=createJointCovarianceAccumulator(['x','y']),b=createJointCovarianceAccumulator(['x','y'])
  assert.equal(a.snapshot().mean,undefined)
  assert.equal(a.snapshot().covariance,undefined)
  assert.equal(a.merge(b.snapshot()),true)
  assert.equal(b.append([1,2]),true)
  assert.equal(a.merge(b.snapshot()),true)
  assert.equal(a.snapshot().covariance,undefined)
  const before=a.snapshot()
  assert.equal(a.append([1,,]),false)
  assert.equal(a.append([1,Infinity]),false)
  assert.equal(a.append([1e308,0]),false)
  assert.equal(a.merge({...before,axes:['y','x']}),false)
  assert.equal(a.merge({...before,centeredSum:[[1,0],[0,1]]}),false)
  assert.deepEqual(a.snapshot(),before)
  assert.equal(a.append([3,4]),true)
  assert.deepEqual(a.snapshot().covariance,[[2,2],[2,2]])
  const detached=a.snapshot();detached.mean[0]=999;detached.centeredSum[0][0]=999
  assert.deepEqual(a.snapshot().covariance,[[2,2],[2,2]])
})
test('batch covariance preserves qualified rank-deficient correlation payoff for four measured outcomes',()=>{
  // Four exact normalized tuning vectors from a fixed synthetic mixed search.
  const rows=[
    [.92,.87,.03052920503482279,.10436001532424279],
    [.92,.87,.08065790301745454,.11955923505763927],
    [.9342857142857143,.8878571428571429,.1292723357041391,.13228061072287],
    [.9285714285714286,.8807142857142857,.211880359035499,.1378968501341626],
  ],axes=['mean','p5','log-rate','log-encode-effort']
  const fit=estimateConditionalJointOutcomeCovariance(rows,axes)
  assert.equal(fit.status,'available')
  const covariance=fit.joint.covariance.slice(0,3).map(row=>row.slice(0,3))
  assert.deepEqual(covariance,[
    [.00004897959183673439,.00006122448979591827,.0003593553809936772],
    [.00006122448979591827,.00007653061224489821,.0004491942262420962],
    [.0003593553809936772,.0004491942262420962,.00596317623506324]
  ])
  const result=evaluateJointGaussianPayoff({channels:Array.from({length:3},()=>({mean:0,sd:1})),
    covariance,payoff:()=>({gain:1})})
  assert.equal(result.scenarios,27)
  close(result.expectedRawGain,1)
})
test('small joint integrations allocate only their actual latent and weight rows',()=>{
  const allocation=[],native=globalThis.Float64Array
  globalThis.Float64Array=new Proxy(native,{construct(target,args){
    if(args.length===1&&typeof args[0]==='number')allocation.push(args[0])
    return Reflect.construct(target,args)
  }})
  try{
    const channels=Array.from({length:3},()=>({mean:0,sd:1})),payoff=()=>({gain:1})
    assert.equal(evaluateJointGaussianPayoff({channels,payoff}).scenarios,27)
    assert.ok(allocation.includes(81)&&allocation.includes(27))
    assert.ok(allocation.every(length=>length<=81))
    allocation.length=0
    assert.equal(evaluateJointGaussianPayoff({channels,payoff,integrationMethod:'monte-carlo',sampleCount:13}).scenarios,13)
    assert.ok(allocation.includes(39)&&allocation.includes(13))
    assert.ok(allocation.every(length=>length<=39))
    allocation.length=0
    assert.equal(evaluateJointGaussianPayoff({channels,payoff,integrationMethod:'monte-carlo',sampleCount:2048}).scenarios,2048)
    assert.ok(allocation.includes(4095)&&allocation.includes(1365))
  }finally{globalThis.Float64Array=native}
})

test('prepared joint payoff reuses an immutable rule across changed channel marginals',()=>{
  const covariance=[[1,.5,0],[.5,1,.5],[0,.5,1]]
  const prepare=prepareJointGaussianPayoff({dimensions:3,covariance})
  assert.ok(prepare)
  for(const channels of [
    [{mean:.95,sd:.01},{mean:.92,sd:.04},{mean:-.1,sd:.5}],
    [{mean:.89,sd:0},{mean:.82,sd:.02},{mean:.1,sd:.1}],
  ]){
    const draws=[],preparedDraws=[]
    const score=draw=>draw[0]>=.93&&draw[1]>=.88&&draw[2]<0?{gain:draw[0]*draw[1],meaningful:true}:undefined
    const single=evaluateJointGaussianPayoff({channels,covariance,trackMeaningful:true,
      payoff:draw=>{draws.push(draw);return score(draw)}})
    const result=prepare({channels,trackMeaningful:true,payoff:draw=>{preparedDraws.push(draw);return score(draw)}})
    assert.deepEqual(preparedDraws,draws)
    assert.deepEqual(result,single)
  }
  assert.equal(prepare({channels:[{mean:0,sd:1}],payoff:()=>{throw Error('invalid shape dispatched')}}),undefined)
  const moments=[{mean:.95,sd:.01},{mean:.92,sd:.04},{mean:-.1,sd:.5}]
  for(const [quadratureOrder,scenarios] of [[2,8],[3,27],[5,125]]){
    const rule=prepareJointGaussianPayoff({dimensions:3,covariance,quadratureOrder})
    const mean=rule({channels:moments,payoff:x=>({gain:x[0]})})
    const square=rule({channels:moments,payoff:x=>({gain:x[0]*x[0]})})
    const cross=rule({channels:moments,payoff:x=>({gain:x[0]*x[1]})})
    assert.equal(mean.scenarios,scenarios)
    assert.ok(Math.abs(mean.expectedRawGain-moments[0].mean)<1e-10)
    assert.ok(Math.abs(square.expectedRawGain-(moments[0].mean**2+moments[0].sd**2))<1e-10)
    assert.ok(Math.abs(cross.expectedRawGain-(moments[0].mean*moments[1].mean+.5*moments[0].sd*moments[1].sd))<1e-10)
  }
  const frozenRule=prepareJointGaussianPayoff({dimensions:3,covariance,quadratureOrder:3})
  const frozenCross=frozenRule({channels:moments,payoff:x=>({gain:x[0]*x[1]})})
  covariance[0][1]=0
  covariance[1][0]=0
  const after=frozenRule({channels:moments,payoff:x=>({gain:x[0]*x[1]})})
  assert.deepEqual(after,frozenCross)
  assert.ok(Math.abs(frozenCross.expectedRawGain-(moments[0].mean*moments[1].mean+.5*moments[0].sd*moments[1].sd))<1e-10)
  const gated=prepareJointGaussianPayoff({dimensions:2,covariance:[[1,0],[0,1]],quadratureOrder:2})({
    channels:[{mean:0,sd:1},{mean:0,sd:1}],trackMeaningful:true,payoff:x=>
      x[0]>=0&&x[1]>=0?{gain:1,meaningful:true}:x[0]>=0&&x[1]<0?{gain:-1,meaningful:true}:
        x[0]<0&&x[1]>=0?{gain:.25,meaningful:false}:undefined})
  assert.equal(gated.scenarios,4)
  assert.equal(gated.feasibleProbability,.75)
  assert.equal(gated.meaningfulProbability,.5)
  assert.equal(gated.expectedRawGain,.0625)
  assert.equal(gated.expectedMeaningfulGain,0)
})


test('packed payoff preserves logical scenarios, signed gain and seeded Monte Carlo zero contributions',()=>{
  const covariance=Array.from({length:5},(_,i)=>Array.from({length:5},(_,j)=>i===j?1:Math.abs(i-j)===1?.25:0))
  const channels=[{mean:.95,sd:.1},{mean:.92,sd:.1},{mean:-.1,sd:.5},
    {mean:.95,sd:.03},{mean:.92,sd:.03}]
  // Seeded MC exceeds the existing 819-row transport block at dimensions=5.
  for(const options of [{quadratureOrder:3},{integrationMethod:'monte-carlo',sampleCount:2048}]){
    const evaluate=prepareJointGaussianPayoff({dimensions:5,covariance,...options})
    const score=(x,y,z,primaryMean,primaryP5)=>x>=.93&&y>=.88&&z<0&&primaryMean*100>=95&&primaryP5*100>=92?
      {gain:x+y-2,meaningful:x+y>2}:undefined
    const array=evaluate({channels,randomSeed:'explicit-packed-parity',trackMeaningful:true,payoff:draw=>score(...draw)})
    const packed=evaluate({channels,randomSeed:'explicit-packed-parity',trackMeaningful:true,
      payoffPacked:(draws,offset)=>score(draws[offset],draws[offset+1],draws[offset+2],draws[offset+3],draws[offset+4])})
    assert.deepEqual(packed,array)
    assert.ok(array.feasibleProbability>0&&array.feasibleProbability<1)
    assert.equal(array.scenarios,options.sampleCount??243)
    assert.equal(evaluate({channels,payoff:()=>{throw Error('ambiguous dispatch')},payoffPacked:()=>{throw Error('ambiguous dispatch')}}),undefined)
  }
})
