import { kernelBase64, kernelSha256 } from './kernels.wasm.js'

/** A single portable compiled backend, synchronously available to ESM
 * consumers in Node and browsers. The deterministic build embeds the bytes
 * so neither Node filesystem APIs nor browser fetch/CORS are required.
 * Unsupported WASM execution is an explicit installation error. */
let exports
try {
  const bytes=Uint8Array.from(globalThis.atob(kernelBase64), x=>x.charCodeAt(0))
  exports=new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports
} catch(error) {
  throw new Error('FluxCommon portable numerical kernel could not initialize', {cause:error})
}
if(!exports.memory||typeof exports.marginal_batch!=='function'||typeof exports.gaussian_draw_batch!=='function')
  throw new Error('FluxCommon portable numerical kernel ABI mismatch')
export { kernelSha256 }

const base=exports.memory.buffer.byteLength
const scalarBytes=Float64Array.BYTES_PER_ELEMENT
const pageBytes=65536
function reserve(scalars) {
  if(!Number.isSafeInteger(scalars)||scalars<0||base+scalarBytes*scalars>=2**32)
    throw new RangeError('FluxCommon WASM numerical buffer exceeds wasm32 address space')
  const needed=base+scalarBytes*scalars
  if(needed>exports.memory.buffer.byteLength)
    exports.memory.grow(Math.ceil((needed-exports.memory.buffer.byteLength)/pageBytes))
  return new Float64Array(exports.memory.buffer,base,scalars)
}
const finiteVector=(row,n)=>{
  if(row?.length!==n)return false
  for(let i=0;i<n;i++)if(!Object.hasOwn(row,i)||!Number.isFinite(row[i]))return false
  return true
}
// Array.prototype.some/every skip holes, leaving a previous WASM scratch row live.
export const denseEvery=(rows,validate)=>{
  for(let i=0;i<rows.length;i++)if(!Object.hasOwn(rows,i)||!validate(rows[i],i))return false
  return true
}

/** Prepare immutable disjoint boxes once; evaluate a vector batch without
 * exporting WASM memory views. The caller may re-enter the numerical module
 * from an objective callback without corrupting results. */
export function prepareMarginalHypervolume(boxes,dimensions) {
  if(!Number.isSafeInteger(dimensions)||dimensions<0||!Array.isArray(boxes)||
    !denseEvery(boxes,b=>finiteVector(b?.lower,dimensions)&&finiteVector(b?.upper,dimensions)))
    throw new RangeError('Invalid finite marginal hypervolume geometry')
  const boxCount=boxes.length
  const flattened=new Float64Array(boxCount*dimensions*2)
  boxes.forEach((b,i)=>{flattened.set(b.lower,i*2*dimensions);flattened.set(b.upper,(2*i+1)*dimensions)})
  return points=>{
    if(!Array.isArray(points)||!denseEvery(points,p=>finiteVector(p,dimensions)))
      throw new RangeError('Invalid finite marginal hypervolume coordinate')
    const rows=points.length
    if(!rows||!boxCount)return new Float64Array(rows)
    const pointScalars=rows*dimensions,outputOffset=pointScalars+flattened.length
    const memory=reserve(outputOffset+rows)
    points.forEach((p,i)=>memory.set(p,i*dimensions))
    memory.set(flattened,pointScalars)
    exports.marginal_batch(base,rows,dimensions,base+pointScalars*scalarBytes,boxCount,base+outputOffset*scalarBytes)
    return memory.slice(outputOffset,outputOffset+rows)
  }
}

export function marginalHypervolumeBatch(points,boxes) {
  if(!Array.isArray(points))throw new RangeError('Invalid marginal hypervolume batch')
  if(!points.length)return new Float64Array(0)
  if(!Object.hasOwn(points,0)||points[0]==null)throw new RangeError('Invalid finite marginal hypervolume coordinate')
  return prepareMarginalHypervolume(boxes,points[0].length)(points)
}

/** Immutable validated Gaussian factor and marginal parameters. This
 * numerical transform preserves scalar multiply/add order and leaves the
 * probability generator, objective callbacks and summation to the caller. */
export function prepareGaussianDrawTransform(channels,lower) {
  const n=channels.length
  if(!Number.isSafeInteger(n)||n<1||lower.length!==n||
    !denseEvery(lower,row=>finiteVector(row,n))||!denseEvery(channels,c=>Number.isFinite(c?.mean)&&Number.isFinite(c?.sd)&&c.sd>=0))
    throw new RangeError('Invalid finite Gaussian numerical factor')
  const prefixed=new Float64Array(2*n+n*n)
  channels.forEach((c,i)=>{prefixed[i]=c.mean;prefixed[n+i]=c.sd;prefixed.set(lower[i],2*n+i*n)})
  return (normals,rows)=>{
    if(!Number.isSafeInteger(rows)||rows<0||!finiteVector(normals,rows*n))
      throw new RangeError('Invalid finite Gaussian latent batch')
    if(!rows)return new Float64Array(0)
    const inputOffset=prefixed.length,outputOffset=inputOffset+rows*n,memory=reserve(outputOffset+rows*n)
    memory.set(prefixed,0);memory.set(normals,inputOffset)
    exports.gaussian_draw_batch(base,base+n*scalarBytes,base+2*n*scalarBytes,
      base+inputOffset*scalarBytes,rows,n,base+outputOffset*scalarBytes)
    return memory.slice(outputOffset,outputOffset+rows*n)
  }
}
