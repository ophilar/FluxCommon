/** Estimate a same-scope joint covariance from already measured outcomes.
 * This is diagnostic/posterior input only: it is not calibration, acceptance,
 * a preference model, or a stopping certificate. The caller must provide the
 * frozen axis names and one complete numeric vector per measured outcome. */
export function estimateJointOutcomeCovariance(observations, axes) {
  if (!Array.isArray(axes) || axes.length < 2 || new Set(axes).size !== axes.length ||
      !axes.every(axis => typeof axis === 'string' && axis.length > 0) ||
      !Array.isArray(observations) || observations.length < 2 ||
      observations.some(row => !Array.isArray(row) || row.length !== axes.length ||
        row.some(value => !Number.isFinite(value)))) return undefined
  const mean=axes.map((_,axis)=>observations.reduce((sum,row)=>sum+row[axis],0)/observations.length)
  const covariance=mean.map((_,i)=>mean.map((__,j)=>observations.reduce((sum,row)=>sum+
    (row[i]-mean[i])*(row[j]-mean[j]),0)/(observations.length-1)))
  return { axes: [...axes], observations: observations.length, mean, covariance,
    evidence: 'measured-joint-outcomes', statisticalCoverage: false }
}

/** Convert a covariance matrix to a correlation matrix without discarding
 * valid degenerate axes. Zero-variance axes must have zero cross-covariance;
 * they are represented as independent standard-normal coordinates whose
 * caller-side marginal standard deviation is zero. */
export function covarianceToCorrelation(covariance) {
  if (!Array.isArray(covariance) || !covariance.length ||
      covariance.some(row => !Array.isArray(row) || row.length !== covariance.length ||
        row.some(value => !Number.isFinite(value)))) return undefined
  const n=covariance.length
  for (let i=0;i<n;i++) {
    if (covariance[i][i] < 0) return undefined
    for (let j=i+1;j<n;j++) {
      const a=covariance[i][j], b=covariance[j][i]
      const tolerance=Number.EPSILON*128*Math.max(1,Math.abs(a),Math.abs(b))
      if (Math.abs(a-b)>tolerance) return undefined
    }
  }
  const scale=covariance.map((row,i)=>Math.sqrt(Math.max(0,row[i])))
  const correlation=Array.from({length:n},()=>Array(n).fill(0))
  for (let i=0;i<n;i++) for (let j=0;j<n;j++) {
    if (i===j) correlation[i][j]=1
    else if (scale[i]===0 || scale[j]===0) {
      const tolerance=Number.EPSILON*128*Math.max(1,Math.abs(covariance[i][j]))
      if (Math.abs(covariance[i][j])>tolerance) return undefined
      correlation[i][j]=0
    } else correlation[i][j]=covariance[i][j]/(scale[i]*scale[j])
  }
  return correlation
}

function choleskyCorrelation(correlation, dimensions) {
  if (!Array.isArray(correlation) || correlation.length !== dimensions ||
      correlation.some(row => !Array.isArray(row) || row.length !== dimensions || row.some(value => !Number.isFinite(value)))) return undefined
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
export function evaluateJointGaussianPayoff({
  channels, correlation, covariance, quadratureOrder=3, integrationMethod='gauss-hermite',
  sampleCount, randomSeed, payoff, trackMeaningful=false,
} = {}) {
  if (!Array.isArray(channels) || channels.length < 1 ||
      channels.some(channel => !channel || ![channel.mean,channel.sd].every(Number.isFinite) || channel.sd < 0) ||
      typeof payoff !== 'function') return undefined
  const n=channels.length
  const nodes=quadratureNodes(quadratureOrder)
  if ((integrationMethod !== 'gauss-hermite' && integrationMethod !== 'monte-carlo') ||
      (integrationMethod === 'gauss-hermite' && !nodes) ||
      (integrationMethod === 'monte-carlo' && (!Number.isInteger(sampleCount) || sampleCount < 1))) return undefined
  const jointCorrelation=covariance === undefined ? correlation : covarianceToCorrelation(covariance)
  if (covariance !== undefined && !jointCorrelation) return undefined
  const lower=choleskyCorrelation(jointCorrelation ??
    Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>i===j?1:0)),n)
  if (!lower) return undefined
  let rawGain=0, meaningfulGain=0, meaningfulProbability=0, feasibleProbability=0, scenarios=0
  let rawMean=0, rawSumSquares=0, meaningfulMean=0, meaningfulSumSquares=0
  const monteCarlo=integrationMethod==='monte-carlo'
  const estimateStandardError=monteCarlo && sampleCount>1
  const visit=(z,weight)=>{
    scenarios++
    const draw=lower.map((row,i)=>channels[i].mean+channels[i].sd*row.reduce((sum,value,j)=>sum+value*z[j],0))
    const outcome=payoff(draw)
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
  if (monteCarlo){
    const normal=standardNormalGenerator(seededUniform(randomSeed ?? 0))
    for (let sample=0;sample<sampleCount;sample++) visit(Array.from({length:n},()=>normal()),1/sampleCount)
  } else {
    const quadrature=(z,weight)=>{
      if(z.length===n){visit(z,weight);return}
      for(const [node,nodeWeight] of nodes)quadrature([...z,node],weight*nodeWeight)
    }
    quadrature([],1)
  }
  const standardError=sumSquares=>Math.sqrt(Math.max(0,sumSquares)/(sampleCount*(sampleCount-1)))
  const monteCarloStandardError=estimateStandardError ? {
    rawGain:standardError(rawSumSquares),
    ...(trackMeaningful?{meaningfulGain:standardError(meaningfulSumSquares)}:{}),
  } : undefined
  return {expectedRawGain:rawGain,feasibleProbability:Math.min(1,feasibleProbability),scenarios,
    ...(trackMeaningful?{expectedMeaningfulGain:meaningfulGain,meaningfulProbability:Math.min(1,meaningfulProbability)}:{}),
    ...(estimateStandardError?{monteCarloStandardError}:{})}
}

/** Deterministic hypervolume improvement over disjoint uncovered Pareto boxes. */
export function marginalHypervolume(point, boxes) {
  return boxes.reduce((sum,box)=>sum+point.reduce((volume,axis,i)=>
    volume*Math.max(0,Math.min(axis,box.upper[i])-box.lower[i]),1),0)
}
