import { esc } from '../diagram/viewer.ts'
import { math } from '../math/render.ts'
import { shape,type OperatorSpec,type Shape,type TensorSpec } from '../tensor/types.ts'
import { count,type Schedule } from '../trace/schedule.ts'
export const number=(value:number)=>new Intl.NumberFormat('en-US',{maximumFractionDigits:2}).format(value)
const mappings = {
  GEMM:'MMP · tile 尾部会降低阵列利用率；是否受访存限制取决于复用、tile 大小、精度和可用带宽。',
  Elementwise:'VSP · 算术强度通常较低，融合和局部复用可减少中间 Tensor 的访问。',
  Reduction:'VSP · 受规约宽度、向量树深度以及并行行数共同影响。',
  Special:'SFU · 吞吐和流水延迟取决于函数、精度及实现方式。',
  Layout:'理想模型计为零周期。实际 stride、对齐、消费者的布局要求可能触发复制。'
}
export interface ShapeLabels {
  activation(tensor:TensorSpec):string
  weight(key:string,dims:Shape,op:OperatorSpec):string
}
export function inspector(op:OperatorSpec,tensors:Map<string,TensorSpec>,trace?:Schedule,labels?:ShapeLabels) {
  const event=trace?.events.find(e=>e.operator_id===op.id)
  const deps=(ids:string[])=>ids.length?ids.map(id=>`<button type="button" class="dep" data-dep="${esc(id)}">${esc(id)}</button>`).join(' '):'—'
  const w=op.work
  const mac=w.kind==='GEMM'
  const countFormula= w.kind==='GEMM'?`${w.groups} × ${w.m} × ${w.n} × ${w.k}`:
    w.kind==='Reduction'?`${w.rows} × (${w.width} − 1)`:
    w.kind==='Elementwise'?`${w.elements} × ${w.passes}`:w.kind==='Special'?`${w.elements} × ${w.fn}`:'0'
  const list=(items:string[])=>items.map(id=>{
    const t=tensors.get(id)
    return `<div class="tensor"><code>${esc(id)}</code><strong>${t?esc(labels?.activation(t)??shape(t.shape)):'—'}</strong>${t?.layout?`<small>${esc(t.layout)}</small>`:''}</div>`
  }).join('')
  return `<div class="inspect-title"><div><span class="mono">${esc(op.id)}</span><h3>${esc(op.name)}</h3></div><span class="pill">${w.kind}${event?.assigned_resource?' · '+event.assigned_resource:''}</span></div>
    <p>${esc(op.detail)}</p><div class="formula">${math(op.formula)}</div>
    <div class="inspect-grid"><div><h4>输入激活</h4>${list(op.inputs)}<h4>输出激活</h4>${list(op.outputs.map(t=>t.id))}</div>
    <div><h4>可训练参数</h4>${op.weights?Object.entries(op.weights).map(([k,v])=>`<div class="tensor"><code>${esc(k)}</code><strong>${esc(labels?.weight(k,v,op)??shape(v))}</strong></div>`).join(''):'Parameter-free'}
    <h4>计算量与规约</h4><code>${countFormula}</code><p>${number(count(w))} ${mac?'MAC · '+number(2*count(w))+' FLOP':w.kind==='Special'?'次特殊函数调用':'标量操作'}<br>Reduction Dimension · ${w.kind==='GEMM'?w.k:w.kind==='Reduction'?w.width:'—'}${event?' · '+number(event.duration_cycles)+' cycles':''}</p></div></div>
    <p class="muted">${mappings[w.kind]}</p>
    ${trace?`<div class="dependencies"><strong>直接前驱</strong> ${deps(event?.predecessors??[])}<br><strong>直接后继</strong> ${deps([...new Set(trace.edges.filter(e=>e.from===op.id).map(e=>e.to))])}</div>`:''}`
}

