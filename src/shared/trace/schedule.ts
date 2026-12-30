import type { DependencyEdge, OperatorSpec, Resource, Special, TensorSpec, Work } from '../tensor/types.ts'
import { gemmCycles,gemmMacs,type TileShape } from './gemm.ts'
export const resources: Resource[] = ['MMP', 'VSP', 'SFU']
export const functions: Special[] = ['exp','rsqrt','reciprocal','tanh','erf','sin','cos']
export interface HardwareConfig extends TileShape {
  vsp: number; mhz: number
  sfu: Record<Special, { throughput: number; latency: number }>
}
export const defaultHardware: HardwareConfig = {
  mp:16, np:16, kp:4, vsp:128, mhz:600,
  sfu: { exp:{throughput:32,latency:8}, rsqrt:{throughput:32,latency:8}, reciprocal:{throughput:32,latency:8},
    tanh:{throughput:32,latency:8}, erf:{throughput:32,latency:8}, sin:{throughput:32,latency:8}, cos:{throughput:32,latency:8} }
}
export function count(work: Work) {
  switch (work.kind) {
    case 'GEMM': return gemmMacs(work)
    case 'Reduction': return work.rows * (work.width - 1)
    case 'Elementwise': return work.elements * work.passes
    case 'Special': return work.elements
    case 'Layout': return 0
  }
}
export function cost(work: Work, hw: HardwareConfig): [Resource | null, number] {
  const c = Math.ceil
  switch (work.kind) {
    case 'GEMM': return ['MMP', gemmCycles(work,hw)]
    case 'Elementwise': return ['VSP', work.passes*c(work.elements/hw.vsp)]
    case 'Reduction': return ['VSP', Math.max(c(count(work)/hw.vsp), c(Math.log2(work.width)))]
    case 'Special': {
      const {throughput,latency} = hw.sfu[work.fn]
      return ['SFU', c(work.elements/throughput) + latency - 1]
    }
    case 'Layout': return [null,0]
  }
}
export interface TraceEvent {
  operator_id: string; operator_type: Work['kind']; input_tensors: string[]; output_tensors: string[]
  predecessors: string[]; assigned_resource: Resource | null; operation_count: number
  reserved_resources?: Resource[]
  start_cycle: number; end_cycle: number; duration_cycles: number
}
type Assignment = readonly [Resource | null,number,Resource[]?]
export type ResourcePolicy = (op:OperatorSpec,hw:HardwareConfig)=>Assignment
export function schedule(ops: OperatorSpec[], external: TensorSpec[], hw: HardwareConfig, policy:ResourcePolicy=(op,config)=>cost(op.work,config)) {
  const tensors = new Map(external.map(t => [t.id,t]))
  const producer = new Map<string,string>()
  const ids = new Set<string>()
  for (const op of ops) {
    if (ids.has(op.id)) throw Error('Duplicate operator ' + op.id)
    ids.add(op.id)
    for (const t of op.outputs) {
      if (tensors.has(t.id)) throw Error('Duplicate tensor ' + t.id)
      tensors.set(t.id,t)
      producer.set(t.id,op.id)
    }
  }
  const edges: DependencyEdge[] = []
  const remaining = new Map(ops.map(op => {
    const deps = new Set<string>()
    for (const tensor of op.inputs) {
      if (!tensors.has(tensor)) throw Error('Unknown tensor ' + tensor)
      const from = producer.get(tensor)
      if (from) { deps.add(from); edges.push({from,to:op.id,tensor}) }
    }
    return [op.id,deps]
  }))
  const events: TraceEvent[] = []
  const readyAt = new Map<string,number>()
  const busy = new Map<Resource,number>()
  const pending = ops.map(op=>({op,deps:[...remaining.get(op.id)!],assignment:policy(op,hw)}))
  while (pending.length) {
    let choice = -1
    let start = Infinity
    for (const [index,{deps,assignment}] of pending.entries()) {
      let candidate=0
      for (const id of deps) candidate=Math.max(candidate,readyAt.get(id)??Infinity)
      if (candidate===Infinity) continue
      const [resource,,reserved] = assignment
      if(resource)candidate=Math.max(candidate,busy.get(resource)??0)
      for(const extra of reserved??[])candidate=Math.max(candidate,busy.get(extra)??0)
      if (candidate < start) { start = candidate; choice = index }
    }
    if (choice < 0) throw Error('Cyclic dependency')
    const [{op,deps,assignment:[resource,duration,reserved]}] = pending.splice(choice,1)
    const end = start+duration
    if (resource) busy.set(resource,end)
    for(const extra of reserved??[])busy.set(extra,end)
    readyAt.set(op.id,end)
    events.push({operator_id:op.id,operator_type:op.work.kind,input_tensors:op.inputs,
      output_tensors:op.outputs.map(t=>t.id),predecessors:deps,reserved_resources:reserved,
      assigned_resource:resource,operation_count:count(op.work),start_cycle:start,end_cycle:end,duration_cycles:duration})
  }
  return {events,edges,tensors,total:Math.max(0,...readyAt.values())}
}
export type Schedule = ReturnType<typeof schedule>
export const usesResource=(event:TraceEvent,resource:Resource)=>event.assigned_resource===resource||!!event.reserved_resources?.includes(resource)
export function resourceLanes(trace:Schedule,extra:Resource[]=[]):Resource[]{
  return [...new Set([...resources,...extra,...trace.events.flatMap(e=>[...(e.assigned_resource?[e.assigned_resource]:[]),...e.reserved_resources??[]])])]
}
export function traceJson(trace: Schedule, hw: HardwareConfig, graph: OperatorSpec[]) {
  const lookup = new Map(graph.map(op=>[op.id,op]))
  const us = (cycle:number) => cycle/hw.mhz
  const lanes=resourceLanes(trace)
  return JSON.stringify({displayTimeUnit:'ns',traceEvents:[
    ...[...lanes,'Layout'].map((name,tid)=>({name:'thread_name',ph:'M',pid:1,tid,args:{name}})),
    ...trace.events.flatMap(event=>{
      const name = lookup.get(event.operator_id)?.name ?? event.operator_id
      const timing = event.duration_cycles ? {ph:'X',dur:us(event.duration_cycles)} : {ph:'i',s:'t'}
      return (event.assigned_resource?[event.assigned_resource,...event.reserved_resources??[]]:['Layout']).map(resource=>
        ({name,cat:event.operator_type,pid:1,tid:resource==='Layout'?lanes.length:lanes.indexOf(resource as Resource),ts:us(event.start_cycle),...timing,args:event}))
    })
  ]},null,2)
}


