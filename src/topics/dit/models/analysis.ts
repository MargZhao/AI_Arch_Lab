import { count } from '../../../shared/trace/schedule.ts'
import { type OperatorSpec } from '../../../shared/tensor/types.ts'
import { esc } from '../../../shared/diagram/viewer.ts'
import type { DitGraph,Category } from './graph.ts'
const number=(n:number)=>new Intl.NumberFormat('en-US').format(n)

export const units=(n:number)=>{
  const scale=n>=1e12?[1e12,'T']:n>=1e9?[1e9,'G']:n>=1e6?[1e6,'M']:n>=1e3?[1e3,'K']:[1,'']
  return new Intl.NumberFormat('en-US',{maximumFractionDigits:3}).format(n/Number(scale[0]))+(scale[1]?' '+scale[1]:'')+' MAC'
}
export function summary(graph:DitGraph) {
  const totals=(ops:OperatorSpec[],core=false)=>ops.reduce((n,op)=>n+(op.work.kind==='GEMM'&&(!core||graph.formulas.get(op.id)?.core)?count(op.work):0),0)
  const forward=totals(graph.forward), block=totals(graph.blocks[0].ops), core=totals(graph.blocks[0].ops,true)
  const category:Record<Category,number>={Attention:0,Projection:0,MLP:0,Conditioning:0}
  let vector=0,sfu=0
  for(const op of graph.ops){
    const f=graph.formulas.get(op.id)
    if(f)category[f.category]+=count(op.work)
    else if(op.work.kind==='Special')sfu+=count(op.work)
    else vector+=count(op.work)
  }
  return {forward,block,core,category,vector,sfu,coreStack:core*graph.dim.L,coreGeneration:core*graph.dim.L*graph.dim.T,generation:forward*graph.dim.T}
}
export function formulaRow(op:OperatorSpec,graph:DitGraph) {
  const f=graph.formulas.get(op.id)
  if(!f||op.work.kind!=='GEMM')return ''
  const {groups,m,n,k}=op.work
  const dimensions=op.weights
    ?(op.outputs[0].shape.length===3
      ?`[${graph.dim.A}, ${graph.dim.N}, ${k}] × [${k}, ${n}] → ${'['+op.outputs[0].shape.join(', ')+']'}`
      :`[${m}, ${k}] × [${k}, ${n}] → [${m}, ${n}]`)
    :`[${graph.dim.A}, ${graph.dim.h}, ${m}, ${k}] × [${graph.dim.A}, ${graph.dim.h}, ${k}, ${n}] → [${graph.dim.A}, ${graph.dim.h}, ${m}, ${n}]`
  const groupsText=groups===1?'':groups+' × '
  const mac=count(op.work)
  return `<div class="dit-formula"><div><strong>${esc(op.name)}</strong> <code>${esc(op.id)}</code></div>
    <code>${esc(dimensions)}</code><p><code>${esc(f.product)} = ${groupsText}${m} × ${n} × ${k}</code></p>
    <strong>${number(mac)} MAC · ${units(mac)}</strong><small>GEMM · ${number(mac*2)} FLOP</small></div>`
}
export function stepSpans(cycles:number,nfe:number) {
  return Array.from({length:nfe},(_,i)=>({index:i,start:i*cycles,end:(i+1)*cycles,input:'z.'+i,output:'z.'+(i+1)}))
}

