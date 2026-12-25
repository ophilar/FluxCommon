import { prepareGaussianDrawTransform, marginalHypervolumeBatch, denseEvery } from './portable-kernels.js'

/** Estimate a same-scope joint covariance from already measured outcomes.
 * This is diagnostic/posterior input only: it is not calibration, acceptance,
 * a preference model, or a stopping certificate. The caller must provide the
 * frozen axis names and one complete numeric vector per measured outcome. */
export function estimateJointOutcomeCovariance(observations, axes) {
  if (!Array.isArray(axes) || axes.length < 2 || new Set(axes).size !== axes.length ||
      !denseEvery(axes,axis => typeof axis === 'string' && axis.length > 0) ||
      !Array.isArray(observations) || observations.length < 2 ||
      !denseEvery(observations,row => Array.isArray(row) && row.length === axes.length &&
        denseEvery(row,Number.isFinite))) return undefined
  const result=measuredOutcomeCovariance(observations, axes)
  return result&&finiteMoments(result)?result:undefined
}

/** Mergeable measured sample moments (Welford/Pébay). A translated origin
 * avoids accumulating rounding at a large common offset. Caller owns evidence
 * scope, immutable axis order and disjoint compatible snapshots. Invalid or
 * nonrepresentable updates leave the prior state unchanged. */
export function createJointCovarianceAccumulator(axes) {
  if(!Array.isArray(axes)||!axes.length||new Set(axes).size!==axes.length||
    !denseEvery(axes,axis=>typeof axis==='string'&&axis.length>0))return undefined
  const names=[...axes],d=names.length
  let observations=0,origin=Array(d).fill(0),offset=Array(d).fill(0),centeredSum=Array.from({length:d},()=>Array(d).fill(0))
  const finiteVector=row=>Array.isArray(row)&&row.length===d&&denseEvery(row,Number.isFinite)
  const delta=Array(d),nextMean=Array(d)
  let nextSum=Array.from({length:d},()=>Array(d))
  const zeroMatrix=matrix=>matrix.every(row=>row.every(v=>v===0))
  const zero=Array.from({length:d},()=>Array(d).fill(0)),zeroOffset=Array(d).fill(0)
  const add=(count,otherOrigin,otherOffset,otherSum)=>{
    if(!count)return true
    const total=observations+count
    if(!Number.isSafeInteger(total))return false
    if(!observations){
      observations=count;origin=[...otherOrigin];offset=[...otherOffset];centeredSum=otherSum.map(row=>[...row]);return true
    }
    const weight=count/total,scale=(observations/total)*count
    for(let i=0;i<d;i++){
      delta[i]=(otherOrigin[i]-origin[i])+(otherOffset[i]-offset[i])
      const value=offset[i]+weight*delta[i]
      if(!Number.isFinite(value)||!Number.isFinite(origin[i]+value))return false
      nextMean[i]=value
    }
    for(let i=0;i<d;i++)for(let j=0;j<=i;j++){
      const value=centeredSum[i][j]+otherSum[i][j]+scale*delta[i]*delta[j]
      if(!Number.isFinite(value))return false
      nextSum[i][j]=nextSum[j][i]=value
    }
    observations=total;for(let i=0;i<d;i++)offset[i]=nextMean[i];const previous=centeredSum;centeredSum=nextSum;nextSum=previous;return true
  }
  return {
    append(row){return finiteVector(row)&&add(1,row,zeroOffset,zero)},
    merge(snapshot){
      if(!snapshot||!Array.isArray(snapshot.axes)||snapshot.axes.length!==d||
        !denseEvery(snapshot.axes,(name,i)=>name===names[i])||
        !Number.isSafeInteger(snapshot.observations)||snapshot.observations<0||
        !Array.isArray(snapshot.centeredSum)||snapshot.centeredSum.length!==d||
        !denseEvery(snapshot.centeredSum,finiteVector))return false
      const n=snapshot.observations,m=snapshot.mean,M=snapshot.centeredSum,o=snapshot.origin,v=snapshot.meanOffset
      if(n===0)return m===undefined&&o===undefined&&v===undefined&&zeroMatrix(M)
      if(!finiteVector(m)||!finiteVector(o)||!finiteVector(v)||!m.every((x,i)=>o[i]+v[i]===x)||
        n===1&&(!zeroMatrix(M)||v.some(x=>x!==0)))return false
      for(let i=0;i<d;i++){
        if(M[i][i]<0)return false
        for(let j=0;j<i;j++)if(M[i][j]!==M[j][i])return false
      }
      return add(n,o,v,M)
    },
    snapshot(){
      return {axes:[...names],observations,mean:observations?origin.map((value,i)=>value+offset[i]):undefined,
        origin:observations?[...origin]:undefined,meanOffset:observations?[...offset]:undefined,
        centeredSum:centeredSum.map(row=>[...row]),
        covariance:observations>1?centeredSum.map(row=>row.map(v=>v/(observations-1))):undefined}
    },
  }
}

// Keep the existing batch reduction order: near-rank-deficient measured
// covariance can cross a downstream factorization roundoff boundary.
// Explicit streaming consumers use the mergeable accumulator above.
function measuredOutcomeCovariance(observations, axes) {
  const mean=axes.map((_,axis)=>observations.reduce((sum,row)=>sum+row[axis],0)/observations.length)
  const covariance=mean.map((_,i)=>mean.map((__,j)=>observations.reduce((sum,row)=>sum+
    (row[i]-mean[i])*(row[j]-mean[j]),0)/(observations.length-1)))
  return { axes: [...axes], observations: observations.length, mean, covariance,
    evidence: 'measured-joint-outcomes', statisticalCoverage: false }
}

const finiteMoments = result => result.mean.every(Number.isFinite) && result.covariance.every(row=>row.every(Number.isFinite))

function vectorNorm(vector, start=0) {
  let norm=0
  for(let i=start;i<vector.length;i++) norm=Math.hypot(norm,vector[i])
  return norm
}

/** Rank-revealing Householder QR of the centered, column-normalized paired
 * predictor design. No jitter/ridge creates information in a missing direction. */
function fitPairedConditional(paired, dimensions, pairedMean) {
  const columns=Array.from({length:dimensions},(_,axis)=>paired.map(row=>row[axis]-pairedMean[axis]))
  const scales=columns.map(column=>vectorNorm(column))
  if(scales.some(scale=>!Number.isFinite(scale)))return {reason:'non-finite-numerical-result'}
  if(scales.some(scale=>!(scale>0)))return {reason:'rank-deficient-paired-predictors'}
  for(let j=0;j<dimensions;j++) for(let i=0;i<paired.length;i++) columns[j][i]/=scales[j]
  const response=paired.map(row=>row[dimensions]-pairedMean[dimensions])
  const responseScale=vectorNorm(response)||1
  if(!Number.isFinite(responseScale))return {reason:'non-finite-numerical-result'}
  for(let i=0;i<response.length;i++)response[i]/=responseScale
  const order=Array.from({length:dimensions},(_,i)=>i)
  // Unit column norm makes the relative numerical rank tolerance invariant to
  // predictor units. The tolerance measures roundoff, not statistical evidence.
  const rankTolerance=Number.EPSILON*Math.max(paired.length,dimensions)
  for(let k=0;k<dimensions;k++) {
    let pivot=k, norm=vectorNorm(columns[k],k)
    for(let j=k+1;j<dimensions;j++) {
      const candidate=vectorNorm(columns[j],k)
      if(candidate>norm){pivot=j;norm=candidate}
    }
    if(!Number.isFinite(norm))return {reason:'non-finite-numerical-result'}
    if(norm<=rankTolerance)return {reason:'rank-deficient-paired-predictors'}
    ;[columns[k],columns[pivot]]=[columns[pivot],columns[k]]
    ;[order[k],order[pivot]]=[order[pivot],order[k]]
    const reflect=columns[k].slice(k)
    const diagonal=reflect[0]>=0?-norm:norm
    reflect[0]-=diagonal
    const scale=vectorNorm(reflect)
    for(let i=0;i<reflect.length;i++)reflect[i]/=scale
    const apply=column=>{
      let projection=0
      for(let i=0;i<reflect.length;i++)projection+=reflect[i]*column[k+i]
      for(let i=0;i<reflect.length;i++)column[k+i]-=2*reflect[i]*projection
    }
    for(let j=k+1;j<dimensions;j++)apply(columns[j])
    apply(response)
    columns[k][k]=diagonal
  }
  const solution=Array(dimensions).fill(0), coefficients=Array(dimensions).fill(0)
  for(let i=dimensions-1;i>=0;i--) {
    let value=response[i]
    for(let j=i+1;j<dimensions;j++)value-=columns[j][i]*solution[j]
    solution[i]=value/columns[i][i]
    coefficients[order[i]]=solution[i]*responseScale/scales[order[i]]
  }
  const residualDegreesOfFreedom=paired.length-dimensions-1
  const residualSd=vectorNorm(response,dimensions)*responseScale/Math.sqrt(residualDegreesOfFreedom)
  const residualVariance=residualSd**2
  return {coefficients,residualDegreesOfFreedom,residualVariance}
}

/** Estimate joint outcome covariance with one optional *last* axis. The
 * always-observed marginal uses every row; the optional-axis conditional
 * model is identified exclusively by qualified pairs. The caller must ensure
 * conditional invariance across the paired and unpaired evidence scopes.
 * Explicit undefined means unobserved; nonfinite values are invalid. */
export function estimateConditionalJointOutcomeCovariance(observations, axes) {
  if(!Array.isArray(axes)||axes.length<2||new Set(axes).size!==axes.length||
    !denseEvery(axes,axis=>typeof axis==='string'&&axis.length>0)||!Array.isArray(observations))return undefined
  const dimensions=axes.length-1
  if(!denseEvery(observations,row=>Array.isArray(row)&&row.length===axes.length&&
    denseEvery(row,(value,i)=>i===dimensions?value===undefined||Number.isFinite(value):Number.isFinite(value))))return undefined
  const paired=observations.filter(row=>row[dimensions]!==undefined)
  const counts={observations:observations.length,pairedObservations:paired.length,
    missingObservations:observations.length-paired.length}
  const measuredMarginal=observations.length>=2?measuredOutcomeCovariance(observations,axes.slice(0,-1)):undefined
  const marginal=measuredMarginal&&finiteMoments(measuredMarginal)?measuredMarginal:undefined
  const evidence={...counts,...(marginal?{marginal}:{})}
  if(!marginal)return {...evidence,status:'unidentifiable',reason:observations.length<2?
    'insufficient-observed-outcomes':'non-finite-numerical-result'}
  if(!counts.missingObservations){
    const joint=estimateJointOutcomeCovariance(observations,axes)
    return joint&&finiteMoments(joint)?{...evidence,status:'available',joint}:
      {...evidence,status:'unidentifiable',reason:'non-finite-numerical-result'}
  }
  // Centering estimates the intercept, so n-d-1 residual degrees of freedom
  // must remain to estimate an unknown conditional variance from paired rows.
  if(paired.length<=dimensions+1)return {...evidence,status:'unidentifiable',reason:'insufficient-paired-degrees-of-freedom'}
  const pairedMean=axes.map((_,axis)=>paired.reduce((sum,row)=>sum+row[axis],0)/paired.length)
  if(!pairedMean.every(Number.isFinite))return {...evidence,status:'unidentifiable',reason:'non-finite-numerical-result'}
  const fit=fitPairedConditional(paired,dimensions,pairedMean)
  if(fit.reason)return {...evidence,status:'unidentifiable',reason:fit.reason}
  if(!fit.coefficients.every(Number.isFinite)||!Number.isFinite(fit.residualVariance))
    return {...evidence,status:'unidentifiable',reason:'non-finite-numerical-result'}
  const {coefficients,residualVariance}=fit
  // This is the block factorization [[S,Sβ],[βᵀS,βᵀSβ+σ²]]. Compute
  // cross moments and projected variance from the same centered measured X
  // rows, yielding a Gram covariance plus the nonnegative residual variance.
  // No projected value is persisted, counted, or treated as a measured E.
  const projections=observations.map(row=>coefficients.reduce((sum,beta,i)=>sum+beta*(row[i]-marginal.mean[i]),0))
  const cross=marginal.mean.map((mean,i)=>observations.reduce((sum,row,j)=>sum+(row[i]-mean)*projections[j],0)/(observations.length-1))
  const projectedVariance=projections.reduce((sum,value)=>sum+value**2,0)/(observations.length-1)
  const conditionalMean=pairedMean[dimensions]+coefficients.reduce((sum,beta,i)=>sum+beta*(marginal.mean[i]-pairedMean[i]),0)
  const joint={axes:[...axes],observations:observations.length,
    mean:[...marginal.mean,conditionalMean],covariance:[...marginal.covariance.map((row,i)=>[...row,cross[i]]),[...cross,projectedVariance+residualVariance]],
    evidence:'conditional-masked-joint-outcomes',statisticalCoverage:false}
  if(!finiteMoments(joint))return {...evidence,status:'unidentifiable',reason:'non-finite-numerical-result'}
  return {...evidence,status:'available',joint,conditional:{...fit,
    assumption:'conditional-target-axis-invariant-given-observed-axes'}}
}

/** Convert a covariance matrix to a correlation matrix without discarding
 * valid degenerate axes. Zero-variance axes must have zero cross-covariance;
 * they are represented as independent standard-normal coordinates whose
 * caller-side marginal standard deviation is zero. */
export function covarianceToCorrelation(covariance) {
  if (!Array.isArray(covariance) || !covariance.length ||
      !denseEvery(covariance,row => Array.isArray(row) && row.length === covariance.length &&
        denseEvery(row,Number.isFinite))) return undefined
  const n=covariance.length
  for (let i=0;i<n;i++) {
    if (covariance[i][i] < 0) return undefined
    for (let j=i+1;j<n;j++) {
      const a=covariance[i][j], b=covariance[j][i]
      const tolerance=Number.EPSILON*128*Math.max(Math.abs(a),Math.abs(b))
      if (Math.abs(a-b)>tolerance) return undefined
    }
  }
  const scale=covariance.map((row,i)=>Math.sqrt(Math.max(0,row[i])))
  const correlation=Array.from({length:n},()=>Array(n).fill(0))
  for (let i=0;i<n;i++) for (let j=0;j<n;j++) {
    if (i===j) correlation[i][j]=1
    else if (scale[i]===0 || scale[j]===0) {
      if (covariance[i][j]!==0) return undefined
      correlation[i][j]=0
    } else correlation[i][j]=covariance[i][j]/(scale[i]*scale[j])
  }
  return correlation.every(row=>row.every(Number.isFinite))?correlation:undefined
}

function choleskyCorrelation(correlation, dimensions) {
  if (!Array.isArray(correlation) || correlation.length !== dimensions ||
      !denseEvery(correlation,row => Array.isArray(row) && row.length === dimensions && denseEvery(row,Number.isFinite))) return undefined
  // A correlation matrix is a symmetric, unit-diagonal PSD matrix.  Do not
  // let an asymmetric or merely covariance-like input reach the factorization:
  // Cholesky would otherwise factor only the lower triangle and silently use a
  // different joint distribution than the caller supplied.
  for (let i=0;i<dimensions;i++) {
    if (Math.abs(correlation[i][i]-1)>Number.EPSILON*128) return undefined
    for (let j=i+1;j<dimensions;j++) {
      const tolerance=Number.EPSILON*128*Math.max(1,Math.abs(correlation[i][j]),Math.abs(correlation[j][i]))
      if (Math.abs(correlation[i][j]-correlation[j][i])>tolerance) return undefined
    }
  }
  const lower=Array.from({length:dimensions},()=>Array(dimensions).fill(0))
  for(let i=0;i<dimensions;i++) for(let j=0;j<=i;j++) {
    const residual=correlation[i][j]-lower[i].slice(0,j).reduce((sum,value,k)=>sum+value*lower[j][k],0)
    // Allow only term-count-scaled rounding error at a rank-deficient pivot.
    const tolerance=Number.EPSILON*8*(j+1)
    if(i===j){ if(residual < -tolerance)return undefined; lower[i][j]=Math.sqrt(Math.max(0,residual)) }
    else if(lower[j][j]===0){ if(Math.abs(residual)>tolerance)return undefined; lower[i][j]=0 }
    else lower[i][j]=residual/lower[j][j]
  }
  return lower
}

// Gauss-Hermite rules transformed to standard-normal coordinates. The
// five-point rule is useful for replay sensitivity around discontinuous
// feasibility/materiality boundaries; it is opt-in so existing traces remain
// comparable.
const quadratureNodes = order => order===2?[[-1,.5],[1,.5]]:
  order===3?[[-Math.sqrt(3),1/6],[0,2/3],[Math.sqrt(3),1/6]]:
  order===5?[
    [-2.8569700138728056,0.0112574113277207],
    [-1.3556261799746002,0.2220759220056126],
    [0,0.5333333333333333],
    [1.3556261799746002,0.2220759220056126],
    [2.8569700138728056,0.0112574113277207],
  ]:undefined

function stringSeed(value) {
  let hash=2166136261
  for (const character of String(value)) {
    hash^=character.codePointAt(0)
    hash=Math.imul(hash,16777619)
  }
  return hash>>>0
}

function seededUniform(seed) {
  let state=(Number.isFinite(seed)?Math.trunc(seed):stringSeed(seed))>>>0
  return () => {
    state=(Math.imul(state,1664525)+1013904223)>>>0
    return (state+0.5)/4294967296
  }
}

function standardNormalGenerator(uniform) {
  let spare
  return () => {
    if (spare!==undefined) {
      const value=spare
      spare=undefined
      return value
    }
    const u=Math.max(Number.MIN_VALUE,uniform())
    const v=uniform()
    const radius=Math.sqrt(-2*Math.log(u)), angle=2*Math.PI*v
    spare=radius*Math.sin(angle)
    return radius*Math.cos(angle)
  }
}

/** Evaluate a posterior payoff under a shared latent Gaussian vector.
 * An undefined payoff denotes an infeasible draw, contributing zero to its expectation.
 * The callback owns domain transforms, qualification and the actual payoff function.
 */
export function evaluateJointGaussianPayoff({ channels, correlation, covariance, quadratureOrder, integrationMethod,
  sampleCount, randomSeed, payoff, trackMeaningful } = {}) {
  if (!Array.isArray(channels)) return undefined
  return prepareJointGaussianPayoff({dimensions:channels.length,correlation,covariance,quadratureOrder,
    integrationMethod,sampleCount})?.({channels,randomSeed,payoff,trackMeaningful})
}

/** Freeze the joint Gaussian rule shared by multiple candidate marginals.
 * Transform and accumulation retain their original scalar operation order. */
export function prepareJointGaussianPayoff({
  dimensions:n, correlation, covariance, quadratureOrder=3, integrationMethod='gauss-hermite',
  sampleCount,
} = {}) {
  if (!Number.isInteger(n)||n<1) return undefined
  const nodes=quadratureNodes(quadratureOrder)
  if ((integrationMethod !== 'gauss-hermite' && integrationMethod !== 'monte-carlo') ||
      (integrationMethod === 'gauss-hermite' && !nodes) ||
      (integrationMethod === 'monte-carlo' && (!Number.isInteger(sampleCount) || sampleCount < 1))) return undefined
  const jointCorrelation=covariance === undefined ? correlation : covarianceToCorrelation(covariance)
  if (covariance !== undefined && !jointCorrelation) return undefined
  const lower=choleskyCorrelation(jointCorrelation ??
    Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>i===j?1:0)),n)
  if (!lower) return undefined
  const monteCarlo=integrationMethod==='monte-carlo'
  const totalRows=monteCarlo?sampleCount:nodes.length**n
  const maxBlockRows=Math.max(1,Math.floor(4096/n))
  const blockRows=Math.min(maxBlockRows,totalRows)
  // Keep the existing bounded transport memory contract. The ordinary
  // low-dimensional tensor fits in one block; do not materialize huge tensors.
  const quadrature=(visit,z=[],weight=1)=>{
    if(z.length===n){visit(z,weight);return}
    for(const [node,nodeWeight] of nodes)quadrature(visit,[...z,node],weight*nodeWeight)
  }
  let frozen
  if(!monteCarlo&&totalRows<=blockRows){
    const latent=new Float64Array(totalRows*n),weights=new Float64Array(totalRows)
    let row=0
    quadrature((z,weight)=>{latent.set(z,row*n);weights[row++]=weight})
    frozen={latent,weights}
  }
  return ({channels,randomSeed,payoff,payoffPacked,trackMeaningful=false}={})=>{
    if (!Array.isArray(channels)||channels.length!==n||
      !denseEvery(channels,channel => channel && [channel.mean,channel.sd].every(Number.isFinite) && channel.sd >= 0) ||
      (typeof payoff === 'function') === (typeof payoffPacked === 'function')) return undefined
    // One visitor and summation path. The legacy callback receives its original
    // independent array; packed consumers read the transient block by offset.
    const scoreAt=typeof payoffPacked==='function'?payoffPacked:
      (draws,offset)=>payoff(Array.from(draws.subarray(offset,offset+n)))
    let rawGain=0, meaningfulGain=0, meaningfulProbability=0, feasibleProbability=0, scenarios=0
    let rawMean=0, rawSumSquares=0, meaningfulMean=0, meaningfulSumSquares=0
    const estimateStandardError=monteCarlo && sampleCount>1
    const transform=prepareGaussianDrawTransform(channels,lower)
    const visit=(draws,offset,weight)=>{
      scenarios++
      const outcome=scoreAt(draws,offset)
      const gain=outcome===undefined?0:outcome.gain
      const meaningful=trackMeaningful && outcome?.meaningful
      if (outcome!==undefined) {
        feasibleProbability+=weight
        rawGain+=weight*gain
        if (meaningful){
          meaningfulProbability+=weight
          meaningfulGain+=weight*gain
        }
      }
      if (estimateStandardError) {
        // Welford's sample variance includes infeasible draws as zero payoff.
        const rawDelta=gain-rawMean
        rawMean+=rawDelta/scenarios
        rawSumSquares+=rawDelta*(gain-rawMean)
        if (trackMeaningful){
          const value=meaningful?gain:0, delta=value-meaningfulMean
          meaningfulMean+=delta/scenarios
          meaningfulSumSquares+=delta*(value-meaningfulMean)
        }
      }
    }
    // Bounded transport buffer, not a sampling policy. Preserve the exact
    // random sequence, quadrature order and callback/summation order.
    const latent=frozen?.latent??new Float64Array(blockRows*n),weights=frozen?.weights??new Float64Array(blockRows)
    let queued=0
    const flush=()=>{
      if(!queued)return
      const draws=transform(latent.subarray(0,queued*n),queued)
      for(let i=0;i<queued;i++)visit(draws,i*n,weights[i])
      queued=0
    }
    if(frozen){queued=totalRows;flush()}
    else if (monteCarlo){
      const normal=standardNormalGenerator(seededUniform(randomSeed ?? 0))
      const weight=1/sampleCount
      for (let sample=0;sample<sampleCount;sample++){
        for(let j=0;j<n;j++)latent[queued*n+j]=normal()
        weights[queued++]=weight
        if(queued===blockRows)flush()
      }
    } else {
      quadrature((z,weight)=>{
        latent.set(z,queued*n);weights[queued++]=weight
        if(queued===blockRows)flush()
      })
    }
    flush()
    const standardError=sumSquares=>Math.sqrt(Math.max(0,sumSquares)/(sampleCount*(sampleCount-1)))
    const monteCarloStandardError=estimateStandardError ? {
      rawGain:standardError(rawSumSquares),
      ...(trackMeaningful?{meaningfulGain:standardError(meaningfulSumSquares)}:{}),
    } : undefined
    return {expectedRawGain:rawGain,feasibleProbability:Math.min(1,feasibleProbability),scenarios,
      ...(trackMeaningful?{expectedMeaningfulGain:meaningfulGain,meaningfulProbability:Math.min(1,meaningfulProbability)}:{}),
      ...(estimateStandardError?{monteCarloStandardError}:{})}
  }
}

/** Deterministic hypervolume improvement over disjoint uncovered Pareto boxes. */
export function marginalHypervolume(point, boxes) {
  return marginalHypervolumeBatch([point],boxes)[0]
}
