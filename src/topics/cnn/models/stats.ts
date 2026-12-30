import type { OperatorSpec,Resource,TensorSpec } from '../../../shared/tensor/types.ts'
import { count,cost,schedule,type HardwareConfig,type ResourcePolicy,type Schedule } from '../../../shared/trace/schedule.ts'
import { peakMacs } from '../../../shared/trace/gemm.ts'
import { depthwiseCycles,numel } from './conv.ts'
import type { CnnGraph } from './dag.ts'

export const params=(op:OperatorSpec)=>Object.values(op.weights??{}).reduce((total,w)=>total+numel(w),0)
export const macs=(op:OperatorSpec)=>op.work.kind==='GEMM'?count(op.work):0
export const bytesOf=(t:TensorSpec,bits:number)=>Math.ceil(numel(t.shape)*bits/8)
export function totals(graph:CnnGraph,ops=graph.ops){
  const stats={mac:0,params:0,scalar:0,special:0,move:0}
  const stages=new Map<string,number>(),types=new Map<string,{mac:number;scalar:number;special:number;move:number}>()
  for(const op of ops){
    const m=graph.meta.get(op.id)!
    const v=macs(op)
    const scalar=op.work.kind==='Elementwise'||op.work.kind==='Reduction'?count(op.work):0
    const special=op.work.kind==='Special'?count(op.work):0
    const move=op.work.kind==='Layout'&&m.move?op.outputs.reduce((sum,t)=>sum+numel(t.shape),0):0
    stats.mac+=v; stats.params+=params(op);stats.scalar+=scalar;stats.special+=special;stats.move+=move
    stages.set(m.stage,(stages.get(m.stage)??0)+v)
    const t=types.get(m.type)??{mac:0,scalar:0,special:0,move:0}
    t.mac+=v;t.scalar+=scalar;t.special+=special;t.move+=move
    types.set(m.type,t)
  }
  return {...stats,stages,types}
}
export function lifetime(graph:CnnGraph,bits:number,ops=graph.ops,output=graph.output){
  const use=new Map<string,{first:number;last:number;bytes:number;readers:number}>()
  const track=(id:string,index:number)=>{
    const entry=use.get(id)
    if(entry){entry.last=index;entry.readers++;return}
    use.set(id,{first:-1,last:index,bytes:bytesOf(graph.tensors.get(id)!,bits),readers:1})
  }
  for(const [index,op] of ops.entries()){
    for(const id of new Set(op.inputs))track(id,index)
    for(const t of op.outputs)use.set(t.id,{first:index,last:index,bytes:bytesOf(t,bits),readers:0})
  }
  track(output,ops.length)
  const delta=Array.from({length:ops.length+2},()=>0)
  for(const {first,last,bytes} of use.values()){
    delta[Math.max(first,0)]+=bytes
    delta[last+1]-=bytes
  }
  let sum=0
  const samples=delta.slice(0,ops.length).map(value=>sum+=value)
  return {use,samples,peak:Math.max(0,...samples)}
}

export interface MemoryConfig {bits:number;weightBits:number;sram:number;bandwidth:number;agu:number;finite:boolean}
export interface MappingConfig extends MemoryConfig {packDepthwise:boolean;split:'shared'|'independent'|'budget';share:number;branch:HardwareConfig;layout:Resource;vector:Resource;special:Resource}

export function traffic(graph:CnnGraph,cfg:MemoryConfig,ops=graph.ops,output=graph.output){
  const {use}=lifetime(graph,cfg.bits,ops,output)
  const transfers=new Map<string,number>()
  const resident=new Map<string,{bytes:number;dirty:boolean}>()
  let used=0,peak=0,spills=0
  for(const [i,op] of ops.entries()){
    let amount=Math.ceil(params(op)*cfg.weightBits/8)
    const pinned=new Set(op.inputs)
    const keep=(id:string,dirty:boolean)=>{
      const item=use.get(id)!
      if(item.bytes>cfg.sram)return false
      for(const [victim,entry] of resident){
        if(used+item.bytes<=cfg.sram)break
        if(pinned.has(victim))continue
        if(entry.dirty&&(use.get(victim)?.last??-1)>=i){amount+=entry.bytes;spills+=entry.bytes}
        resident.delete(victim);used-=entry.bytes
      }
      if(used+item.bytes>cfg.sram)return false
      resident.set(id,{bytes:item.bytes,dirty})
      used+=item.bytes;peak=Math.max(peak,used)
      return true
    }
    for(const id of pinned){
      const old=resident.get(id)
      if(old){resident.delete(id);resident.set(id,old);continue}
      amount+=use.get(id)!.bytes
      keep(id,false)
    }
    for(const [id,entry] of resident)if(use.get(id)!.last<=i){used-=entry.bytes;resident.delete(id)}
    pinned.clear()
    for(const out of op.outputs){
      const item=use.get(out.id)!
      if(out.id===output){amount+=item.bytes;continue}
      if(item.last>i&&!keep(out.id,true)){amount+=item.bytes;spills+=item.bytes}
    }
    transfers.set(op.id,amount)
  }
  const activationMinimum=Array.from(use).filter(([id,t])=>t.first<0||id===output).reduce((sum,[,t])=>sum+t.bytes,0)
  const weightMinimum=ops.reduce((n,op)=>n+Math.ceil(params(op)*cfg.weightBits/8),0)
  return {transfers,total:[...transfers.values()].reduce((a,b)=>a+b,0),minimum:activationMinimum+weightMinimum,weightMinimum,peak,spills}
}
export function budgetPartition(hw:HardwareConfig,share:number){
  const axis=(['np','mp','kp'] as const).find(key=>hw[key]>1)
  if(!axis)return null
  const allocation=Math.min(hw[axis]-1,Math.max(1,Math.round(hw[axis]*share)))
  return [{...hw,[axis]:allocation},{...hw,[axis]:hw[axis]-allocation}] as const
}
export function modelSchedule(graph:CnnGraph,hw:HardwareConfig,cfg:MappingConfig,ops=graph.ops,output=graph.output){
  const internal=new Set(ops.flatMap(op=>op.outputs.map(t=>t.id)))
  const external=[...new Set(ops.flatMap(op=>op.inputs))].filter(id=>!internal.has(id)).map(id=>graph.tensors.get(id)!)
  const memory=traffic(graph,cfg,ops,output)
  const pair=cfg.split==='budget'?budgetPartition(hw,cfg.share):null
  const parallel=cfg.split==='independent'||!!pair
  const cnn=pair?.[0]??hw,attn=cfg.split==='independent'?cfg.branch:pair?.[1]??hw
  const policy:ResourcePolicy=(op)=>{
    const info=graph.meta.get(op.id)!
    const shape=info.branch==='cnn'?cnn:info.branch==='attention'?attn:hw
    let [resource, cycles]=cost(op.work,shape)
    if(op.work.kind==='GEMM'&&info.depthwise)cycles=depthwiseCycles(op.work,shape,cfg.packDepthwise)
    if(op.work.kind==='GEMM'&&info.branch==='attention'&&parallel)resource='MMP-T'
    if(op.work.kind==='Elementwise'||op.work.kind==='Reduction')resource=cfg.vector
    if(op.work.kind==='Special')resource=cfg.special
    if(op.work.kind==='Layout'&&info.move&&cfg.finite){
      resource=cfg.layout
      const elems=op.outputs.reduce((s,t)=>s+numel(t.shape),0)
      cycles=Math.ceil(elems/cfg.agu)
    }
    const memoryCycles=cfg.finite?Math.ceil((memory.transfers.get(op.id)??0)/cfg.bandwidth):0
    if(!resource&&memoryCycles)resource='AGU'
    const reserve:Resource[]=[]
    if(memoryCycles&&resource!=='AGU')reserve.push('AGU')
    if(pair&&op.work.kind==='GEMM'&&!info.branch)reserve.push('MMP-T')
    return [resource,cycles+memoryCycles,reserve.length?reserve:undefined]
  }
  return {trace:schedule(ops,external,hw,policy),memory,external,peak:peakMacs(hw),parallel}
}
export function criticalPath(trace:Schedule) {
  const finish=new Map<string,number>()
  for(const e of trace.events)finish.set(e.operator_id,Math.max(0,...e.predecessors.map(p=>finish.get(p)??0))+e.duration_cycles)
  return Math.max(0,...finish.values())
}

