import { type HardwareSpec,type LoopFactor,type Shape,type WorkloadSpec,product,unitShape,tensorIndex } from './spec.ts'

export function spatial(w:WorkloadSpec,hw:HardwareSpec,axes:LoopFactor[][]) {
  const factors=unitShape(w),effective:LoopFactor[][]=[]
  for(const [i,components] of axes.entries()){
    let available=hw.axes[i]
    const row=[]
    for(const part of components){
      const extent=Math.ceil(w.extents[part.dim]/factors[part.dim])
      const size=Math.max(1,Math.min(available,extent,part.size))
      factors[part.dim]*=size
      available=Math.floor(available/size)
      row.push({...part,size})
    }
    effective.push(row)
  }
  const remaining=Object.fromEntries(Object.keys(factors).map(d=>[d,Math.ceil(w.extents[d]/factors[d])]))
  const macs=product(Object.values(w.extents)),cycles=product(Object.values(remaining))
  const peak=product(hw.axes)
  return {factors,effective,remaining,macs,cycles,peak,utilization:macs/(cycles*peak)}
}

export function primeFactors(value:number) {
  const factors:number[]=[]
  for(let divisor=2;divisor*divisor<=value;divisor++){
    while(value%divisor===0){factors.push(divisor);value/=divisor}
  }
  if(value>1)factors.push(value)
  return factors
}

export function lpf(remaining:Shape,limit:number){
  const dimensions=Object.entries(remaining).filter(([,n])=>n>1).map(([d,n])=>({d,f:primeFactors(n)}))
  const before=dimensions.flatMap(({d,f})=>f.map(size=>({dim:d,size})))
  const budget=Math.max(limit,dimensions.length)
  let size=before.length
  while(size>budget){
    const eligible=dimensions.filter(x=>x.f.length>1).sort((a,b)=>b.f.length-a.f.length)
    const factors=eligible[0].f
    factors.push(factors.shift()!*factors.shift()!)
    factors.sort((a,b)=>a-b)
    size--
  }
  const after=dimensions.flatMap(({d,f})=>f.map(size=>({dim:d,size})))
  return {before,after,count:permutationCount(after),budget}
}

const tag=(f:LoopFactor)=>f.dim+'×'+f.size
export function permutationCount(factors:LoopFactor[]){
  const freq=new Map<string,number>()
  let result=1n
  for(const [i,f] of factors.entries()){
    const seen=(freq.get(tag(f))??0)+1
    freq.set(tag(f),seen)
    result=result*BigInt(i+1)/BigInt(seen)
  }
  return result
}
export function* permutations(factors:LoopFactor[]):Generator<LoopFactor[]>{
  if(!factors.length){yield [];return}
  const visited=new Set<string>()
  for(const [i,part] of factors.entries()){
    if(visited.has(tag(part)))continue
    visited.add(tag(part))
    for(const next of permutations(factors.filter((_,index)=>i!==index)))yield [part,...next]
  }
}

export function temporalCoordinate(order:LoopFactor[],index:number){
  const position:Shape={},strides:Shape={}
  for(const {dim,size} of order){
    position[dim]=(position[dim]??0)+(index%size)*(strides[dim]??1)
    strides[dim]=(strides[dim]??1)*size
    index=Math.floor(index/size)
  }
  return position
}
export function peAssignments(w:WorkloadSpec,info:ReturnType<typeof spatial>,hw:HardwareSpec,order:LoopFactor[],step:number,page=0){
  const origin=temporalCoordinate(order,step)
  return Array.from({length:Math.min(32,info.peak-page*32)},(_,i)=>{
    const pe=i+page*32
    let address=pe
    const lanes=unitShape(w),coordinates:Shape={}
    let idle=false
    for(const [i,components] of info.effective.entries()){
      let lane=address%hw.axes[i]
      coordinates['D'+(i+1)]=lane
      address=Math.floor(address/hw.axes[i])
      for(const p of components){
        coordinates[p.dim]=(coordinates[p.dim]??0)+(lane%p.size)*lanes[p.dim]
        lane=Math.floor(lane/p.size)
        lanes[p.dim]*=p.size
      }
      idle ||= lane>0
    }
    const index=Object.fromEntries(Object.keys(w.extents).map(d=>[d,(origin[d]??0)*info.factors[d]+(coordinates[d]??0)]))
    idle ||= Object.entries(index).some(([d,p])=>p>=w.extents[d])
    return {pe,index,idle,i:tensorIndex(w,'I',index),w:tensorIndex(w,'W',index),o:tensorIndex(w,'O',index)}
  })
}
