import {test} from 'node:test';
import assert from 'node:assert/strict';
import {logCostAwareImprovement,prefersAcquisition,selectWarmStart,frontierContrastGroups} from './index.js';
const score=(patch={})=>({tier:0,logProbability:-1,logGain:-5,burden:.8,seconds:2,preference:.5,...patch});
test('log acquisition distinguishes tiny improvement probabilities and prices measured cost',()=>{
  assert.equal(logCostAwareImprovement(0,-1,-2,1),-Infinity);
  assert.equal(logCostAwareImprovement(1,0,0,2),-Math.log(2));
  assert.equal(logCostAwareImprovement(1,-1000,0),-1000);
  assert.ok(logCostAwareImprovement(.5,-1000,-2,1)>logCostAwareImprovement(.5,-1001,-2,1));
});
test('discovery prioritizes tier and probability; improvement prioritizes gain',()=>{
  const best=score();
  const highGain=score({tier:0,logGain:-2,logProbability:-4});
  const highTier=score({tier:1,logGain:-6});
  assert.equal(prefersAcquisition(highGain,best,true),false);
  assert.equal(prefersAcquisition(highGain,best,false),true);
  assert.equal(prefersAcquisition(highTier,best,true),true);
  assert.equal(prefersAcquisition(highTier,best,false),false);
});
test('ties preserve constraint, cost and coordinate ordering and first equal candidate',()=>{
  for(const discovery of [true,false]){
    assert.equal(prefersAcquisition(score(),undefined,discovery),true);
    assert.equal(prefersAcquisition(score(),score(),discovery),false);
    assert.equal(prefersAcquisition(score({burden:.7}),score(),discovery),true);
    assert.equal(prefersAcquisition(score({seconds:1}),score(),discovery),true);
    assert.equal(prefersAcquisition(score({preference:.6}),score(),discovery),true);
  }
});
test('warm starts admit only ordered legal and budget-compatible coordinates',()=>{
  const candidates=new Map([['a',{id:'a'}],['b',{id:'b'}],['c',{id:'c'}]]);
  const seeds=[{candidateKey:'missing',probeWallMs:1,same:true},
    {candidateKey:'a',probeWallMs:1,same:false},
    {candidateKey:'b',probeWallMs:101,same:true},
    {candidateKey:'c',probeWallMs:100,same:true,oldScore:99}];
  assert.deepEqual(selectWarmStart(seeds,candidates,()=>100,s=>s.same),{point:{id:'c'},expectedProbeMs:100});
  assert.equal(selectWarmStart(seeds,candidates,()=>99,s=>s.same),undefined);
});

const frontier = groups => groups.map(group=>({group,response:group}));
test('frontier contrasts interleave discovery with a measured second coordinate',()=>{
  const attempts=['alpha','beta','beta','failed','closed'];
  const pending=['alpha','beta','gamma','failed'];
  assert.deepEqual(frontierContrastGroups(frontier(['beta','alpha','closed','alpha','gamma']),attempts,pending),['alpha']);
  attempts.push('alpha');
  assert.deepEqual(frontierContrastGroups(frontier(['alpha','beta']),attempts,pending),[]);
  attempts.push('gamma');
  assert.deepEqual(frontierContrastGroups(frontier(['gamma','alpha']),attempts,pending),['gamma']);
  assert.deepEqual(frontierContrastGroups([],attempts,pending),[]);
});
test('contrast nomination preserves caller order and works with arbitrary group identity',()=>{
  const a=Symbol(), b=Symbol();
  assert.deepEqual(frontierContrastGroups(frontier([b,a,b]),[a,b],[a,b]),[b,a]);
  assert.deepEqual(frontierContrastGroups(frontier([a]),[a],[]),[]);
});
test('distinct surviving tradeoffs earn further refinement after interleaved coverage',()=>{
  const rows=[{group:'a',response:1},{group:'a',response:2}];
  assert.deepEqual(frontierContrastGroups(rows,['a','a'],['a','b']),[]);
  assert.deepEqual(frontierContrastGroups(rows,['a','a','b'],['a','b']),['a']);
  assert.deepEqual(frontierContrastGroups(rows,['a','a','b','a'],['a','b']),[]);
  const duplicate=[rows[0],rows[0]];
  assert.deepEqual(frontierContrastGroups(duplicate,['a','a','b'],['a','b']),[]);
  assert.deepEqual(frontierContrastGroups(rows.slice(1),['a','a','b'],['a','b']),[]);
});
