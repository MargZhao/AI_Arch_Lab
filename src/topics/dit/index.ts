import { highlight,svg,bindDiagram,esc } from '../../shared/diagram/viewer.ts'
import { resizeSidebar } from '../../shared/components/resizable-sidebar.ts'
import { centerInPanel } from '../../shared/components/panel-scroll.ts'
import { hardwarePanel,updateHardware } from '../../shared/components/hardware.ts'
import { inspector,number } from '../../shared/components/inspector.ts'
import { shape } from '../../shared/tensor/types.ts'
import { Timeline } from '../../shared/trace/timeline.ts'
import { count,defaultHardware,schedule } from '../../shared/trace/schedule.ts'
import { peakMacs } from '../../shared/trace/gemm.ts'
import { mountExplorer } from '../../shared/mapping/explorer.ts'
import { mountDiffusion } from './content/diffusion.ts'
import { page,sections } from './content/page.ts'
import { defaultDit,type DitInput } from './models/config.ts'
import { buildDit } from './models/graph.ts'
import { formulaRow,stepSpans,summary,units } from './models/analysis.ts'
import { diagramFor,labelled,weightAxes,type View } from './diagrams/layouts.ts'
import { mappingOptions } from './mapping/definitions.ts'
import './dit.css'

const metric=(label:string,value:string,detail='')=>`<div class="metric"><span>${label}</span><strong>${value}</strong><small>${detail}</small></div>`
const option=(index:number,name:string)=>`<option value="${index}">${name}</option>`
const blockIndex=(id:string)=>/^(?:b)(\d+)\./.exec(id)?.[1]

export function mountDit(host:HTMLElement) {
  host.innerHTML=page()
  mountDiffusion(host)
  const get=<T extends HTMLElement=HTMLElement>(id:string)=>host.querySelector<T>('#'+id)!
  const field=(id:string)=>get<HTMLInputElement>('dit-'+id)
  const select=(id:string)=>get<HTMLSelectElement>('dit-'+id)
  resizeSidebar(host.querySelector('.shell')!,get('sidebar-resize'))
  const hw=structuredClone(defaultHardware)
  get('dit-hardware').innerHTML=hardwarePanel(hw)
  let settings={...defaultDit}
  let graph=buildDit(settings)
  let opsById=new Map(graph.ops.map(op=>[op.id,op]))
  let stepSchedule=schedule(graph.ops,graph.external,hw)
  let range=schedule(graph.blocks[0].ops,graph.blocks[0].external,hw)
  let layer=0, step=0, selected='b0.qkv', refSelected='condition', detailGroup=''
  const activeView=select('view'), referenceView=select('reference-view'), scope=select('scope')
  const live=get('dit-diagram'), reference=get('dit-reference-diagram')
  const explorer=mountExplorer(get('operator-mapping'),{
    resize(axis,value){field(axis).value=String(value);readConfig()},
    apply(config){
      Object.assign(hw,config)
      for(const key of ['mp','np','kp','mhz'] as const){
        get('dit-hardware').querySelector<HTMLInputElement>('[data-hw='+key+']')!.value=String(config[key])
      }
      reschedule()
    }
  },mappingOptions)
  const timeline=new Timeline(get('dit-trace'),(id,reveal)=>{
    if(reveal)pick(id,'trace')
    else {selected=id;syncDetail()}
  })

  function renderDiagram(box:HTMLElement,view:View){
    const detail=diagramFor(graph,view,layer,detailGroup||undefined)
    if(box===reference)detail.title+=' · Reference'
    box.innerHTML='<div class="diagram-stage">'+svg(detail)+'</div>'
  }
  function renderedId(box:HTMLElement,id:string,view:View) {
    const contained=(key:string)=>[...box.querySelectorAll<SVGGElement>('[data-op]')].some(node=>node.dataset.op===key)
    if(contained(id))return id
    const group=opsById.get(id)?.group
    if(group&&contained(group))return group
    if(view==='forward'&&blockIndex(id)!==undefined)return 'stack'
    if(view==='block'&&blockIndex(id)!==undefined){
      const sub=id.slice(id.indexOf('.')+1)
      if(/^(qkv|heads|qk|scale|softmax|pv|concat)(\.|$)/.test(sub))return 'b'+layer+'.proj'
      if(/^(fc1|gelu)(\.|$)/.test(sub))return 'b'+layer+'.fc2'
      if(/^silu(\.|$)/.test(sub))return 'b'+layer+'.mod'
    }
    return ''
  }
  function showInspector(target:HTMLElement,id:string,view:View,trace=stepSchedule) {
    const op=opsById.get(id)
    const t=stepSchedule.tensors.get(id)
    if(!op){
      target.innerHTML=t?`<h3>${esc(id)}</h3><p><code>${shape(labelled(t,view!=='forward'&&view!=='system'))}</code></p>`:
        '<h3>图形节点</h3><p>选择具体算子查看公式、直接依赖与硬件分配。生成系统中的 VAE、文本扩展和噪声初始化为流程边界。</p>'
      return
    }
    const numeric=view!=='forward'&&view!=='system'
    const layout=op.work.kind==='Layout'?'<p class="muted">输出视图覆盖 '+number(op.outputs.reduce((sum,t)=>sum+t.shape.reduce<number>((n,dim)=>n*Number(dim),1),0))+' 个元素。零周期仅为理想布局假设。</p>':''
    target.innerHTML=inspector(op,stepSchedule.tensors,trace,{
      activation:t=>shape(labelled(t,numeric)),
      weight:(key,dims)=>shape(numeric?dims.map((v,i)=>weightAxes(key,dims)[i]+':'+v):weightAxes(key,dims))
    })+layout+(op.work.kind==='GEMM'?formulaRow(op,graph)+`<a class="button mapping-link" data-explore="${esc(id)}" href="#/dit/operator-mapping">在算子映射分析器中查看 ↓</a>`:'')
  }
  function syncDetail(destination?:'trace'|'diagram'){
    const view=activeView.value as View
    const id=renderedId(live,selected,view)
    const relatives=stepSchedule.edges.flatMap(e=>e.to===selected?[e.from]:e.from===selected?[e.to]:[])
    highlight(live,id,relatives.map(dep=>renderedId(live,dep,view)).filter(Boolean))
    const group=opsById.get(selected)?.group
    const related=destination==='trace'&&group===selected?graph.ops.filter(op=>op.group===group).map(op=>op.id):[]
    timeline.select(selected,related,destination==='trace')
    if(destination==='diagram'){
      const node=live.querySelector('.diagram-node.selected')
      if(node){live.classList.add('has-center-gutters');centerInPanel(live,node)}
    }
    showInspector(get('dit-inspector'),selected,view,range.events.some(e=>e.operator_id===selected)?range:stepSchedule)
  }
  function selectReference(id:string){
    refSelected=id
    const view=referenceView.value as View
    highlight(reference,renderedId(reference,id,view))
    showInspector(get('dit-reference-inspector'),id,view)
  }
  function explorerContext(){
    explorer.update({ops:opsById,tensors:stepSchedule.tensors,hardware:hw,image:settings,layer})
  }
  function drill(id:string){
    if(id==='stack')return 'block'
    if(id.endsWith('.proj')&&activeView.value==='block')return 'attention'
    if(id.endsWith('.fc2')&&activeView.value==='block')return 'mlp'
    if(id.endsWith('.mod')&&activeView.value==='block')return 'adaln'
    return undefined
  }
  function pick(id:string,origin:'trace'|'diagram'|'dependency'){
    if(id==='stack'){activeView.value='block';id='b'+layer+'.qkv';renderDiagram(live,'block')}
    const block=blockIndex(id)
    const nextLayer=Number(block??layer)
    const newLayer=layer!==nextLayer
    layer=nextLayer
    select('layer').value=String(layer)
    const op=opsById.get(id)
    selected=id
    let needsTrace=false
    if(scope.value==='block'&&op&&block===undefined&&origin!=='trace'){scope.value='forward';needsTrace=true}
    else if(newLayer&&scope.value==='block')needsTrace=true
    const nextView=origin==='diagram'?drill(id):undefined
    if(nextView)activeView.value=nextView
    if(origin!=='diagram'&&op){
      const group=op.group??op.id
      if(group.endsWith('.softmax')&&group!==op.id){activeView.value='softmax';detailGroup=group}
      else if(/\.(ln1|ln2|ln)$/.test(group)&&group!==op.id){activeView.value='norm';detailGroup=group}
      else if(block!==undefined){
        const sub=id.slice(id.indexOf('.')+1)
        if(['qkv','heads','qk','scale','softmax','pv','concat','proj'].includes(sub))activeView.value='attention'
        else if(/^fc[12]$|^gelu/.test(sub))activeView.value='mlp'
        else if(/^(silu|mod|split)/.test(sub))activeView.value='adaln'
        else activeView.value='block'
      } else activeView.value=id.startsWith('time')||id==='condition'||id==='class.embed'?'adaln':'forward'
    }
    if(needsTrace)renderTrace()
    if(origin!=='diagram'||nextView||newLayer)renderDiagram(live,activeView.value as View)
    explorerContext()
    explorer.select(id)
    syncDetail(origin==='trace'||origin==='dependency'?'diagram':'trace')
  }

  function renderSteps(){
    const root=get('dit-step-trace')
    root.hidden=scope.value==='block'
    if(root.hidden)return
    if(scope.value==='forward'){
      root.innerHTML=`<div class="dit-step-strip"><span class="pill">Condition / Patch</span>${graph.blocks.map((_,i)=>`<button data-open-block="${i}" type="button">B${i}</button>`).join('')}<span class="pill">→ Final → Scheduler</span></div>`
      return
    }
    const spans=stepSpans(stepSchedule.total,graph.dim.T), selectedSpan=spans[step]
    const shown=spans.length<=7?spans:[...spans.slice(0,3),...(step>2&&step<spans.length-2?[selectedSpan]:[]),...spans.slice(-2)]
    root.innerHTML=`<div class="dit-step-axis" aria-label="完整采样周期，按 Step 依次展开">
      ${spans.map(s=>`<button data-step="${s.index}" tabindex="-1" aria-label="Step ${s.index}" aria-pressed="${step===s.index}" title="Step ${s.index}: ${number(s.start)} → ${number(s.end)} cycles" style="flex:${s.end-s.start}"></button>`).join('')}
      </div><div class="dit-step-strip">${shown.map((span,i)=>`${i&&span.index>shown[i-1].index+1?'<span>…</span>':''}
      <button data-step="${span.index}" aria-pressed="${step===span.index}">Step ${span.index} → DDIM</button>`).join('')}
      <span class="pill">→ VAE Decoder · 边界</span></div>
      <div class="toolbar"><label>展开任意 Step <select id="dit-step-index">${spans.map(s=>option(s.index,'Step '+s.index)).join('')}</select></label>
      <span class="muted">${selectedSpan.input} → ${selectedSpan.output} · 绝对区间 [${number(selectedSpan.start)}, ${number(selectedSpan.end)}) cycle · 下方显示本步相对时间</span></div>`
    get<HTMLSelectElement>('dit-step-index').value=String(step)
    get<HTMLSelectElement>('dit-step-index').onchange=e=>{step=+(e.target as HTMLSelectElement).value;renderSteps()}
  }
  function renderTrace(){
    const block=graph.blocks[layer]
    const isBlock=scope.value==='block'
    range=isBlock?schedule(block.ops,block.external,hw):stepSchedule
    renderSteps()
    timeline.set(range,isBlock?block.ops:graph.ops,isBlock?block.external:graph.external,hw)
  }
  function renderSummary(){
    const {dim}=graph
    const report=summary(graph)
    const ms=stepSchedule.total*dim.T/(hw.mhz*1000)
    const mac=(value:number)=>number(value)+' MAC · '+units(value)
    const blockPatterns=graph.blocks[layer].ops.filter(op=>op.work.kind==='GEMM')
    const other=graph.forward.filter(op=>op.work.kind==='GEMM'&&blockIndex(op.id)===undefined)
    const latent=graph.external[0].shape
    const prediction=opsById.get('unpatch')!.outputs[0].shape
    get('dit-shapes').innerHTML=metric('Image',shape([dim.B,3,settings.height,settings.width]))+
      metric('Latent',shape(latent),'f = '+dim.f)+metric('Latent Token',number(dim.N),'('+dim.H+'/'+dim.p+') × ('+dim.W+'/'+dim.p+')')+
      metric('模型输出',shape(prediction),settings.sigma?'ε + 相关方差参数':'ε')
    get('dit-summary').innerHTML=`<div class="metrics dit-metrics">
      ${metric('Single Block',units(report.block),number(report.block)+' MAC · 含该层 adaLN')}
      ${metric('Single Forward',units(report.forward),number(report.forward)+' MAC · 含首尾投影')}
      ${metric('Complete Generation',units(report.generation),number(report.generation)+' MAC · VAE 另计')}
      ${metric('理想生成延迟',number(ms)+' ms',number(stepSchedule.total)+' cycles/step × '+dim.T)}
      ${metric('Steps / NFE',dim.T+' / '+dim.T,'一次 DDIM 更新调用一次 DiT')}
    </div><div class="dit-summary-body"><p>生成 B=${dim.B} · 真实模型 Batch A=${dim.A} · D=${dim.D} · h=${dim.h} · dₕ=${dim.d} · D_ff=${dim.F} · L=${dim.L}。</p>
    <p>${settings.cfg?'条件与无条件合并入一次模型调用，A=2B。按官方示例只引导前三个 ε 通道。':'当前不执行 CFG，A=B。'} NFE 统计实际调用次数。Forward 核心 GEMM 之外的 VSP 工作量与规约比较共 ${number(report.vector)} 次/step，SFU ${number(report.sfu)} 次/step，包括 DDIM 更新。</p>
    <div class="dit-share" aria-label="单次前向各类 GEMM 计算量占比">${Object.entries(report.category).map(([name,macs],i)=>`<span style="width:${macs/report.forward*100}%" class="share-${i}" title="${name} · ${number(macs)} MAC"></span>`).join('')}</div>
    <div class="dit-share-key">${Object.entries(report.category).map(([name,macs],i)=>`<div><i class="share-${i}"></i><strong>${name}</strong> ${number(macs/report.forward*100)}% · ${units(macs)}</div>`).join('')}</div>
    <p><code>N = (H/f/p) × (W/f/p)</code>。H/W 同时翻倍时，N 和 Projection/MLP 的主项增至 4×，QK/PV 主项增至 16×。NFE 翻倍时重复成本翻倍。</p>
    <details open><summary>三层核心 MAC 公式与范围</summary>
    <p><code>4A N D² + 2A N²D + 2A N D D_ff</code></p>
    <p><code>12 × ${dim.A} × ${dim.N} × ${dim.D}² + 2 × ${dim.A} × ${dim.N}² × ${dim.D}</code> = ${mac(report.core)}</p>
    <p><code>L × core = ${dim.L} × ${number(report.core)}</code> = ${mac(report.coreStack)}</p>
    <p><code>NFE × L × core = ${dim.T} × ${dim.L} × ${number(report.core)}</code> = ${mac(report.coreGeneration)}</p>
    <p class="muted">以上 Core 只含 QKV、QKᵀ、PV、Attention Output 和两个 MLP GEMM。完整 MAC 指标另计 Patch、时间 MLP、adaLN 和 Final Projection。1 MAC = 2 GEMM FLOP。布局、查表、Bias epilogue、VAE 和噪声初始化不计入 MAC。</p></details>
    <details><summary>查看当前 Block 与首尾投影的逐项计算</summary><div class="dit-formula-grid">${[...blockPatterns,...other].map(op=>formulaRow(op,graph)).join('')}</div></details></div>`
  }

  function reschedule(){
    stepSchedule=schedule(graph.ops,graph.external,hw)
    get('peak').textContent=number(peakMacs(hw))
    select('layer').innerHTML=graph.blocks.map((_,i)=>option(i,'Block '+i)).join('')
    select('layer').value=String(layer)
    renderTrace()
    renderSummary()
    explorerContext()
    renderDiagram(reference,referenceView.value as View)
    selectReference(refSelected)
    renderDiagram(live,activeView.value as View)
    syncDetail()
  }
  function readConfig(){
    const integerFields=['height','width','batch','steps'] as const
    if(integerFields.some(id=>!field(id).validity.valid)){get('dit-error').textContent='请输入当前范围内的整数。';return}
    const next:DitInput={family:select('family').value as DitInput['family'],height:field('height').valueAsNumber,width:field('width').valueAsNumber,
      batch:field('batch').valueAsNumber,steps:field('steps').valueAsNumber,downsample:+select('downsample').value,patch:+select('patch').value,
      sigma:select('sigma').value==='true',cfg:select('cfg').value==='true'}
    try {
      graph=buildDit(next)
    } catch(error){get('dit-error').textContent=(error as Error).message;return}
    get('dit-error').textContent=''
    settings=next
    opsById=new Map(graph.ops.map(op=>[op.id,op]))
    layer=Math.min(layer,graph.blocks.length-1)
    step=Math.min(step,settings.steps-1)
    const selectedLayer=blockIndex(selected)
    if(selectedLayer!==undefined&&+selectedLayer>=graph.blocks.length)selected='b'+layer+'.qkv'
    if(detailGroup&&!opsById.has(detailGroup))detailGroup=''
    reschedule()
  }

  bindDiagram(live,id=>pick(id,'diagram'))
  bindDiagram(reference,id=>{
    if(id==='stack')referenceView.value='block'
    else if(referenceView.value==='block'&&id.endsWith('.proj'))referenceView.value='attention'
    else if(referenceView.value==='block'&&id.endsWith('.fc2'))referenceView.value='mlp'
    else if(referenceView.value==='block'&&id.endsWith('.mod'))referenceView.value='adaln'
    renderDiagram(reference,referenceView.value as View)
    selectReference(id)
    explorer.select(id)
  })
  referenceView.onchange=()=>{renderDiagram(reference,referenceView.value as View);selectReference(refSelected)}
  activeView.onchange=()=>{detailGroup='';live.classList.remove('has-center-gutters');live.scrollTo(0,0);renderDiagram(live,activeView.value as View);syncDetail()}
  select('layer').onchange=()=>{layer=+select('layer').value;selected='b'+layer+'.qkv';detailGroup='';renderTrace();renderSummary();renderDiagram(live,activeView.value as View);explorerContext();syncDetail()}
  scope.onchange=()=>{
    if(scope.value==='block'){activeView.value='block';selected='b'+layer+'.qkv'}
    else activeView.value='forward'
    renderDiagram(live,activeView.value as View)
    renderTrace()
    syncDetail()
  }
  field('zoom').oninput=()=>live.style.setProperty('--diagram-zoom',field('zoom').value+'%')
  host.querySelectorAll<HTMLInputElement>('.dit-config input').forEach(input=>input.oninput=readConfig)
  host.querySelectorAll<HTMLSelectElement>('.dit-config select').forEach(input=>input.onchange=readConfig)
  get('dit-hardware').oninput=e=>{
    const input=e.target as HTMLInputElement
    if(input.dataset.hw&&updateHardware(hw,input))reschedule()
  }
  get('dit-step-trace').onclick=e=>{
    const action=(e.target as HTMLElement).closest<HTMLElement>('button')?.dataset
    if(action?.step!==undefined){step=+action.step;renderSteps()}
    if(action?.openBlock!==undefined){
      layer=+action.openBlock
      select('layer').value=String(layer)
      scope.value='block'
      scope.dispatchEvent(new Event('change'))
      explorerContext()
      explorer.select(selected)
    }
  }
  for(const key of ['dit-inspector','dit-reference-inspector'])get(key).onclick=e=>{
    const link=(e.target as Element).closest<HTMLElement>('[data-explore]')
    const dep=(e.target as Element).closest<HTMLElement>('[data-dep]')?.dataset.dep
    if(link?.dataset.explore){
      const block=blockIndex(link.dataset.explore)
      if(block!==undefined&&+block!==layer){layer=+block;select('layer').value=block;explorerContext()}
      explorer.select(link.dataset.explore)
    }else if(dep){if(key==='dit-inspector')pick(dep,'dependency');else selectReference(dep)}
  }
  const contents=()=>{
    const current=[...sections].reverse().find(([id])=>get(id).getBoundingClientRect().top<=145)?.[0]??'diffusion'
    host.querySelectorAll<HTMLAnchorElement>('[data-section]').forEach(a=>{
      if(a.dataset.section===current)a.setAttribute('aria-current','location')
      else a.removeAttribute('aria-current')
    })
  }
  reschedule()
  window.addEventListener('scroll',contents,{passive:true})
  contents()
  return ()=>{timeline.pause();window.removeEventListener('scroll',contents)}
}

