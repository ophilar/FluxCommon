import assert from 'node:assert/strict'
import { test } from 'node:test'
import { marginalHypervolume, marginalHypervolumeBatch, prepareMarginalHypervolume,
  uncoveredParetoBoxes, evaluateJointGaussianPayoff, kernelSha256 } from './index.js'
import { prepareGaussianDrawTransform } from './portable-kernels.js'
import { createHash } from 'node:crypto'
import { kernelBase64 } from './kernels.wasm.js'

const referenceMarginal=(point,boxes)=>boxes.reduce((sum,box)=>sum+point.reduce((volume,axis,i)=>
  volume*Math.max(0,Math.min(axis,box.upper[i])-box.lower[i]),1),0)
let state=9
const draw=()=>((state=(Math.imul(state,1664525)+1013904223)>>>0)+.5)/4294967296

test('compiled artifact identity and batch/one-point geometry agree exactly',()=>{
  assert.equal(createHash('sha256').update(Buffer.from(kernelBase64,'base64')).digest('hex'),kernelSha256)
  for (const dimensions of [2,3,4]){
    const points=Array.from({length:160},()=>Array.from({length:dimensions},draw))
    points.push(Array(dimensions).fill(0),Array(dimensions).fill(1),Array(dimensions).fill(1e-14))
    for(let i=0;i<20;i++){
      const boxes=uncoveredParetoBoxes([points[i],points[i+1],points[i+1]],dimensions)
      const expected=points.map(p=>referenceMarginal(p,boxes))
      assert.deepEqual([...marginalHypervolumeBatch(points,boxes)],expected)
      const prepared=prepareMarginalHypervolume(boxes,dimensions)
      assert.deepEqual([...prepared(points)],expected)
      assert.deepEqual([...prepared(points.slice(0,3))],expected.slice(0,3))
      assert.equal(marginalHypervolume(points[i],boxes),expected[i])
    }
  }
  assert.deepEqual([...marginalHypervolumeBatch([[.5,.5]],[])],[0])
  assert.deepEqual([...marginalHypervolumeBatch([],[])],[])
  assert.throws(()=>marginalHypervolumeBatch([[NaN]],[{lower:[0],upper:[1]}]),/finite/)
})

test('prepared marginal geometry remains immutable when the caller edits its original boxes',()=>{
  const boxes=[{lower:[0],upper:[1]}]
  const prepared=prepareMarginalHypervolume(boxes,1)
  assert.deepEqual([...prepared([[.5]])],[.5])
  boxes[0].upper[0]=.25
  boxes.push({lower:[0],upper:[.1]})
  assert.deepEqual([...prepared([[.5]])],[.5])
  boxes.length=0
  assert.deepEqual([...prepared([[.5]])],[.5])
})

test('compiled Gaussian transform preserves orthogonal, singular, near-singular and tiny-axis arithmetic',()=>{
  const channels=[{mean:.94,sd:.03},{mean:.91,sd:0},{mean:-.5,sd:.2},{mean:1e-12,sd:1e-15}]
  const matrices=[
    [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
    [[1,0,0,0],[1,0,0,0],[1,0,0,0],[1,0,0,0]],
    [[1,0,0,0],[1-1e-14,Math.sqrt(1-(1-1e-14)**2),0,0],[.9,0,Math.sqrt(1-.9**2),0],[0,0,0,1]],
  ]
  for(const lower of matrices)for(const n of [1,128,1024,2049]){
    const normals=Float64Array.from({length:n*4},()=>draw()*2-1)
    const expected=Array.from({length:n*4},(_,i)=>{
      const r=Math.floor(i/4),j=i%4
      return channels[j].mean+channels[j].sd*lower[j].reduce((sum,v,k)=>sum+v*normals[r*4+k],0)
    })
    assert.deepEqual([...prepareGaussianDrawTransform(channels,lower)(normals,n)],expected)
  }
})

test('posterior callback can re-enter WASM without invalidating captured draws',()=>{
  const channels=[{mean:.5,sd:.1},{mean:.5,sd:.1},{mean:.5,sd:.1}]
  const captures=[],boxes=uncoveredParetoBoxes([[.3,.3,.3]],3)
  const options={channels,integrationMethod:'monte-carlo',sampleCount:2049,randomSeed:'reentrant-kernel'}
  const prepared=prepareMarginalHypervolume(boxes,3)
  let directChecked=false
  const a=evaluateJointGaussianPayoff({...options,payoff:p=>{captures.push(p);const value=prepared([p])[0]
    if(!directChecked){assert.equal(marginalHypervolume(p,boxes),value);directChecked=true}
    return {gain:value}}})
  const b=evaluateJointGaussianPayoff({...options,payoff:p=>({gain:referenceMarginal(p,boxes)})})
  assert.deepEqual(a,b)
  assert.equal(captures.length,2049)
  assert.notEqual(captures[0],captures[1])
  assert.ok(captures[0].every(Number.isFinite))
})

test('sparse marginal input is rejected before stale WASM scratch rows can be reused',()=>{
  const boxes=[{lower:[0,0],upper:[1,1]}]
  const prepared=prepareMarginalHypervolume(boxes,2)
  const dense=[[.5,.5],[.75,.5]]
  assert.deepEqual([...prepared(dense)],[.25,.375])
  const sparse=[[.5,.5],,[1,1]]
  // Same buffer prefix contains previous row data, but holes are never coordinates.
  assert.throws(()=>prepared(sparse),/Invalid finite marginal hypervolume coordinate/)
  assert.throws(()=>marginalHypervolumeBatch([,[1,1]],boxes),RangeError)
  assert.throws(()=>prepared([[,.5]]),RangeError)
  assert.throws(()=>prepareMarginalHypervolume([boxes[0],,boxes[0]],2),RangeError)
  assert.deepEqual([...prepared(dense)],[.25,.375])
})

test('sparse Gaussian factor, channels and latent inputs are rejected',()=>{
  const channels=[{mean:.5,sd:.25},{mean:1,sd:.5}]
  const lower=[[1,0],[0,1]]
  assert.throws(()=>prepareGaussianDrawTransform([channels[0],,channels[1]],[[1,0,0],[0,1,0],[0,0,1]]),RangeError)
  assert.throws(()=>prepareGaussianDrawTransform(channels,[[1,0],,]),RangeError)
  assert.throws(()=>prepareGaussianDrawTransform(channels,[[1,,],[0,1]]),RangeError)
  const prepared=prepareGaussianDrawTransform(channels,lower)
  assert.deepEqual([...prepared([1,-1],1)],[.75,.5])
  assert.throws(()=>prepared([1,,],1),RangeError)
  assert.deepEqual([...prepared(new Float64Array([1,-1]),1)],[.75,.5])
})

test('uncovered geometry rejects sparse frontier rows and coordinates before numerical evaluation',()=>{
  assert.throws(()=>uncoveredParetoBoxes([[.5,,]],2),/Invalid normalized Pareto point/)
  assert.throws(()=>uncoveredParetoBoxes([,[.5,.5]],2),/Invalid normalized Pareto point/)
  const inheritedPoint=[.5,,]
  Object.setPrototypeOf(inheritedPoint,Object.assign(Object.create(Array.prototype),{1:.5}))
  assert.throws(()=>uncoveredParetoBoxes([inheritedPoint],2),/Invalid normalized Pareto point/)
  const inheritedFrontier=[,[.5,.5]]
  Object.setPrototypeOf(inheritedFrontier,Object.assign(Object.create(Array.prototype),{0:[.5,.5]}))
  assert.throws(()=>uncoveredParetoBoxes(inheritedFrontier,2),/Invalid normalized Pareto point/)
})
test('dense complete Pareto geometry preserves exact dimensional volume',()=>{
  const points=[[.5,.5],[.75,.25]]
  const boxes=uncoveredParetoBoxes(points,2)
  assert.deepEqual([...marginalHypervolumeBatch([[1,1],[.5,.5],[.75,.25]],boxes)],[.6875,0,0])
  assert.deepEqual(uncoveredParetoBoxes([],0),[{lower:[],upper:[]}])
  assert.deepEqual(uncoveredParetoBoxes([[]],0),[])
})
