import {test} from 'node:test';
import assert from 'node:assert/strict';
import {proposeThresholdProbe} from './index.js';

function simulate(size, seed, margin, interpolation) {
  const observations = [], pending = Array.from({length:size},(_,i)=>i);
  for (let step=0; step<=size; step++) {
    const result = proposeThresholdProbe({size,seed,pending,observations,interpolation});
    if (!('index' in result)) return {result,observations};
    const ix = pending.indexOf(result.index);
    assert.ok(ix>=0,'proposal must be pending');
    pending.splice(ix,1);
    observations.push({index:result.index,margin:margin(result.index)});
  }
  assert.fail('finite grid did not close');
}

test('linear and quadratic proposals close all observed boundaries on small monotone grids',()=>{
  for(let size=1;size<=40;size++) for(let boundary=-1;boundary<size;boundary++)
    for(const seed of new Set([0,Math.floor(size/2),size-1]))
      for(const interpolation of ['linear','quadratic'])
        for(const curve of [i=>boundary+.25-i,i=>(boundary+.25-i)*(1+i/size)]) {
          const {result}=simulate(size,seed,curve,interpolation);
          assert.equal(result.reason,'observed-boundary');
          assert.equal(result.passIndex,boundary<0?undefined:boundary);
          assert.equal(result.failIndex,boundary===size-1?undefined:boundary+1);
        }
});

test('guarded quadratic finds a curved crossing without overflowing extreme finite margins',()=>{
  const curved=proposeThresholdProbe({size:11,seed:5,pending:[1,2,3,4,6,7,8,9],
    observations:[0,5,10].map(index=>({index,margin:36-index*index}))});
  assert.equal(curved.method,'quadratic');
  assert.equal(curved.index,6);
  const extreme=proposeThresholdProbe({size:11,seed:5,pending:[1,2,3,4,5,6,7,8,9],
    observations:[{index:0,margin:Number.MAX_VALUE},{index:10,margin:-Number.MAX_VALUE}]});
  assert.equal(extreme.index,5);
});

test('contradictions and unavailable interior observations are explicit',()=>{
  const base={size:5,seed:2};
  assert.equal(proposeThresholdProbe({...base,pending:[1,2,3],
    observations:[{index:0,margin:-1},{index:4,margin:1}]}).reason,'nonmonotone-observations');
  assert.equal(proposeThresholdProbe({...base,pending:[],
    observations:[{index:0,margin:1},{index:4,margin:-1}]}).reason,'unresolved-boundary');
  assert.throws(()=>proposeThresholdProbe({...base,pending:[0],observations:[{index:0,margin:1}]}),/must be unobserved/);
  assert.throws(()=>proposeThresholdProbe({...base,pending:[2,2],observations:[]}),/Invalid ordered/);
  assert.throws(()=>proposeThresholdProbe({...base,pending:[2],observations:[{index:0,margin:NaN}]}),/Invalid ordered/);
});
