import { type HardwareSpec,type MappingSpec,type Operand,type Origin,type WorkloadSpec,operands,product,sum,tensorExtent,unitShape } from './spec.ts'
import { lpf,permutations,spatial,temporalCoordinate } from './mapping.ts'

export type Objective='energy'|'latency'|'EDP'
export interface Allocation {operand:Operand; prefix:number; bits:number; shape:number[]; precision:number; refills:number; reads:number; writes:number; copies:number; remaining:string}
export interface EvaluationResult {
  source:Origin
  timing:ReturnType<typeof spatial>
  allocation:Allocation[]
  perBankBits:number
  totalBits:number
  energy:number
  memoryEnergy:number
  readCycles:number
  writeCycles:number
  total:number
  edp:number
}
export function evaluate(w:WorkloadSpec,hw:HardwareSpec,mapping:MappingSpec):EvaluationResult|null{
  const timing=spatial(w,hw,mapping.axes)
  const physicalBanks=product(hw.axes.map((dim,i)=>hw.served[i]?1:dim))
  const activeBanks=product(timing.effective.map((axis,i)=>hw.served[i]?1:product(axis.map(p=>p.size))))
  const perBankBits=Math.floor(hw.sram/physicalBanks)
  const local=unitShape(w)
  timing.effective.forEach((axis,i)=>{
    if(hw.served[i])for(const p of axis)local[p.dim]*=p.size
  })
  const choices=operands.map(op=>Array.from({length:mapping.order.length+1},(_,prefix)=>{
    const dims={...local}
    for(const p of mapping.order.slice(0,prefix))dims[p.dim]*=p.size
    for(const key of Object.keys(dims))dims[key]=Math.min(dims[key],w.extents[key])
    const shape=tensorExtent(w,op,dims)
    const rest=mapping.order.slice(prefix)
    const partial=op==='O'&&w.reduction.some(d=>dims[d]<w.extents[d])
    const precision=op==='O'&&!partial?hw.bits.OFinal:hw.bits[op]
    const elements=product(shape),bits=elements*precision*(hw.pingPong?2:1)
    const refills=product(rest.map(p=>p.size))
    const reductionTiles=product(rest.filter(p=>w.reduction.includes(p.dim)).map(p=>p.size))
    const localReads=op==='O'?elements*hw.bits.O*(refills-refills/reductionTiles):elements*precision*refills
    const localWrites=op==='O'?elements*(hw.bits.O*(refills-refills/reductionTiles)+hw.bits.OFinal*refills/reductionTiles):0
    return {operand:op,prefix,bits,shape,precision,refills,reads:localReads*activeBanks,
      writes:localWrites*activeBanks,copies:activeBanks,remaining:rest.map(f=>f.dim+'×'+f.size).join(' · ')} satisfies Allocation
  }))
  let allocation:Allocation[]=[]
  let score=Infinity
  for(const i of choices[0])for(const w of choices[1])for(const o of choices[2]){
    if(mapping.even&&(i.prefix!==w.prefix||i.prefix!==o.prefix))continue
    const row=[i,w,o]
    if(hw.shared?sum(row.map(x=>x.bits))>perBankBits:row.some(x=>x.bits>Math.floor(perBankBits/3)))continue
    const traffic=sum(row.map(x=>x.reads+x.writes))
    if(traffic<=score){allocation=row;score=traffic}
  }
  if(!allocation.length)return null
  const readBits=sum(allocation.map(a=>a.reads)),writeBits=sum(allocation.map(a=>a.writes))
  const readCycles=Math.ceil(readBits/(hw.read*(hw.readPorts+hw.rwPorts)))
  const writeCycles=Math.ceil(writeBits/(hw.write*(hw.writePorts+hw.rwPorts)))
  const memoryEnergy=Math.ceil(readBits/8)*hw.readEnergy+Math.ceil(writeBits/8)*hw.writeEnergy
  const energy=timing.macs*hw.macEnergy+memoryEnergy
  // Lab trace serializes compute and transfers, including when there are distinct read/write ports.
  const total=timing.cycles+readCycles+writeCycles
  return {source:'teaching_analytical',timing,allocation,perBankBits,totalBits:sum(allocation.map(a=>a.bits))*physicalBanks,
    energy,memoryEnergy,readCycles,writeCycles,total,edp:energy*total}
}

export interface Candidate {id:number; mapping:MappingSpec; result:EvaluationResult}

export function simulateTick(w:WorkloadSpec,hw:HardwareSpec,order:MappingSpec['order'],result:EvaluationResult,tick:number){
  const origin=temporalCoordinate(order,tick)
  let cursor=0
  const events:{lane:'SRAM read'|'MAC Array'|'SRAM write';label:string;bits:number;start:number;end:number}[]=[]
  const emit=(lane:typeof events[number]['lane'],label:string,bits:number,cycles:number)=>{
    if(cycles===0)return
    events.push({lane,label,bits,start:cursor,end:cursor+cycles})
    cursor+=cycles
  }
  const readBw=hw.read*(hw.readPorts+hw.rwPorts),writeBw=hw.write*(hw.writePorts+hw.rwPorts)
  let output:{bits:number;label:string}|undefined
  for(const a of result.allocation){
    const prefix=order.slice(0,a.prefix),span=product(prefix.map(f=>f.size))
    const elements=product(a.shape)*a.copies
    const localPhase=tick%span
    const outer=w.reduction.map(d=>Math.floor((origin[d]??0)/product(prefix.filter(f=>f.dim===d).map(f=>f.size))))
    const sizes=w.reduction.map(d=>product(order.slice(a.prefix).filter(f=>f.dim===d).map(f=>f.size)))
    if(localPhase===0&&(a.operand!=='O'||outer.some(p=>p>0))){
      const bits=elements*(a.operand==='O'?hw.bits.O:a.precision)
      emit('SRAM read',a.operand==='O'?'重取 O 部分和':'Refill '+a.operand,bits,Math.ceil(bits/readBw))
    }
    if(a.operand==='O'&&localPhase===span-1){
      const partial=outer.some((p,i)=>p<sizes[i]-1)
      output={bits:elements*(partial?hw.bits.O:hw.bits.OFinal),label:partial?'写回 O 部分和':'写回最终 O'}
    }
  }
  emit('MAC Array','Spatial Tile '+tick,0,1)
  if(output)emit('SRAM write',output.label,output.bits,Math.ceil(output.bits/writeBw))
  return {source:'teaching_simulation' as const,tick,events,total:cursor}
}

export function search(w:WorkloadSpec,hw:HardwareSpec,base:MappingSpec,limit:number,object:Objective,sweep:boolean,maxPerSpatial=72){
  const rotations=w.defaults.map((_,offset)=>w.defaults.map((_,i)=>
    [{dim:w.defaults[(i+offset)%w.defaults.length],size:hw.axes[i]}]))
  const narrow=w.defaults.map((_,axis)=>w.defaults.map((dim,i)=>[{dim,size:axis===i?Math.max(1,Math.floor(hw.axes[i]/2)):hw.axes[i]}]))
  const axesList=sweep?[base.axes,...rotations,...narrow]:[base.axes]
  const tested=new Set<string>(), candidates:Candidate[]=[]
  let rejected=0,total=0n,sampled=0
  for(const axes of axesList){
    const info=spatial(w,hw,axes)
    const key=JSON.stringify(info.effective)
    if(tested.has(key))continue
    tested.add(key)
    const prime=lpf(info.remaining,limit)
    total+=prime.count
    let checked=0
    for(const order of permutations(prime.after)){
      if(checked++>=maxPerSpatial)break
      sampled++
      const mapping={...base,axes,order}
      const result=evaluate(w,hw,mapping)
      if(result)candidates.push({id:sampled,mapping,result})
      else rejected++
    }
  }
  const score=(item:Candidate)=>object==='energy'?item.result.energy:object==='latency'?item.result.total:item.result.edp
  candidates.sort((a,b)=>score(a)-score(b)||a.result.total-b.result.total)
  const unique=new Map<string,Candidate>()
  for(const point of candidates){
    unique.set(point.result.total+':'+point.result.energy,point)
  }
  let best=Infinity
  const frontier=[...unique.values()].sort((a,b)=>a.result.total-b.result.total||a.result.energy-b.result.energy).filter(p=>{
    if(p.result.energy>=best)return false
    best=p.result.energy;return true
  })
  return {candidates,frontier,total,rejected,sampled}
}
