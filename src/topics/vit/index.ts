import { page,sections } from './content/page.ts'
import { qwenSymbols,standardSymbols } from './content/symbols.ts'
import { buildQwen,model } from './models/qwen.ts'
import { mountExplorer } from './mapping/explorer.ts'
import { overviewOps,standardBlock,standardInputs,systemOps } from './models/standard.ts'
import { detailDiagram,fullDiagram,overviewDiagram,qwenBlockDiagram,qwenTensorLabel,standardDiagram,standardTensorLabel,systemDiagram,weightLabel } from './diagrams/layouts.ts'
import { bindDiagram,esc,highlight,svg } from '../../shared/diagram/viewer.ts'
import { inspector,number,type ShapeLabels } from '../../shared/components/inspector.ts'
import { hardwarePanel,updateHardware } from '../../shared/components/hardware.ts'
import { resizeSidebar } from '../../shared/components/resizable-sidebar.ts'
import { centerInPanel } from '../../shared/components/panel-scroll.ts'
import { count,defaultHardware,schedule } from '../../shared/trace/schedule.ts'
import { peakMacs } from '../../shared/trace/gemm.ts'
import { Timeline } from '../../shared/trace/timeline.ts'
import { shape,type OperatorSpec } from '../../shared/tensor/types.ts'

const stat=(label:string,value:string,detail='')=>`<div class="metric"><span>${label}</span><strong>${value}</strong>${detail?`<small>${detail}</small>`:''}</div>`
function press(host:HTMLElement,key:string,value:string) {
  host.querySelectorAll<HTMLButtonElement>('button[data-'+key+']').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset[key]===value)))
}
export function mountVit(host:HTMLElement) {
  host.innerHTML=page()
  const get=<T extends HTMLElement=HTMLElement>(id:string)=>host.querySelector<T>('#'+id)!
  resizeSidebar(host.querySelector<HTMLElement>('.shell')!,get('sidebar-resize'))
  const stdGraph=get('std-diagram'), qGraph=get('q-diagram')
  const stdPanels={system:[systemDiagram,systemOps],overview:[overviewDiagram,overviewOps],block:[standardDiagram(),standardBlock]} as const
  let standard:keyof typeof stdPanels='overview'
  let stdId='embedding'
  const stdTensors=new Map([...standardInputs,...[...systemOps,...overviewOps,...standardBlock].flatMap(op=>op.outputs)].map(t=>[t.id,t]))
  function inspectStandard(){
    const op=stdPanels[standard][1].find(op=>op.id===stdId)
    const tensor=stdTensors.get(stdId)
    const values=standard==='block'
    const labels:ShapeLabels={activation:t=>standardTensorLabel(t,values),weight:(key,dims,spec)=>weightLabel(key,dims,spec,values)}
    get('std-inspector').innerHTML=op?inspector(op,stdTensors,undefined,labels):
      `<h3>Block Input</h3><code>${tensor?esc(labels.activation(tensor)):'—'}</code>`
    highlight(stdGraph,stdId)
  }
  function std() {
    const [diagram]=stdPanels[standard]
    stdGraph.innerHTML=svg(diagram)
    get('std-symbols').innerHTML=standardSymbols(standard)
    press(get('std-tabs'),'view',standard)
    inspectStandard()
  }
  get('std-tabs').onclick=e=>{
    const view=(e.target as HTMLElement).dataset.view as keyof typeof stdPanels|undefined
    if(view){standard=view;stdId=stdPanels[view][1][0].id;std()}
  }
  bindDiagram(stdGraph,id=>{stdId=id;inspectStandard()})
  std()

  const hw=structuredClone(defaultHardware)
  get('hardware').innerHTML=hardwarePanel(hw)
  const layerSelect=get<HTMLSelectElement>('layer'), scope=get<HTMLSelectElement>('scope'), groupSelect=get<HTMLSelectElement>('group')
  layerSelect.innerHTML=Array.from({length:model.depth},(_,i)=>`<option value="${i}">${i+1} / ${model.depth}</option>`).join('')
  let image={height:224,width:224,keep224:true}
  let graph=buildQwen(image)
  let index=0, level=1, selected='b0.qkv', group=selected
  let active=schedule(graph.blocks[0].ops,graph.blocks[0].external,hw)
  let full=active
  let lookup=new Map<string,OperatorSpec>()
  let detailGroups=new Map<string,OperatorSpec[]>()
  const timeline=new Timeline(get('timeline'),(id,reveal)=>select(id,reveal?'event':'playback'))
  const explorer=mountExplorer(get('operator-mapping'),{
    apply(config){
      Object.assign(hw,config)
      for(const key of ['mp','np','kp','mhz'] as const){
        get('hardware').querySelector<HTMLInputElement>('[data-hw='+key+']')!.value=String(hw[key])
      }
      refreshHardware()
    },
    resize(axis,value){
      const input=axis==='height'?h:w
      input.value=String(value)
      resize()
    }
  })
  function renderGraph() {
    press(get('levels'),'level',String(level))
    get('group-select').hidden=level!==2
    const groups=new Map<string,OperatorSpec[]>()
    const relevant=graph.ops.filter(op=>!op.id.startsWith('b')||op.id.startsWith('b'+index+'.'))
    for(const op of relevant){const key=op.group??op.id;groups.set(key,[...(groups.get(key)??[]),op])}
    detailGroups=groups
    if(!groups.has(group))group='b'+index+'.ln1'
    groupSelect.innerHTML=[...groups].map(([id,ops])=>`<option value="${esc(id)}" ${group===id?'selected':''}>${esc(id+' · '+ops.at(-1)!.name)}</option>`).join('')
    const detail=groups.get(group)!
    const produced=new Set(detail.flatMap(op=>op.outputs.map(t=>t.id)))
    const inputs=[...new Set(detail.flatMap(op=>op.inputs))].filter(id=>!produced.has(id)).map(id=>full.tensors.get(id)!)
    const diagram=level===0?fullDiagram(graph):level===1?qwenBlockDiagram(graph,index):detailDiagram(group,detail,inputs)
    qGraph.innerHTML='<div class="diagram-stage">'+svg(diagram)+'</div>'
    get('q-symbols').innerHTML=qwenSymbols(level,graph)
    qGraph.style.setProperty('--diagram-zoom',get<HTMLInputElement>('diagram-zoom').value+'%')
  }
  function sync(destination?:'trace'|'diagram') {
    const op=lookup.get(selected)
    const s=active.events.some(e=>e.operator_id===selected)?active:full
    const event=s.events.find(e=>e.operator_id===selected)
    const neighborIds=[...(event?.predecessors??[]),...s.edges.filter(e=>e.from===selected).map(e=>e.to)]
    const graphId=(id:string)=>level===2?id:level===0&&id.startsWith('b')?'blocks':lookup.get(id)?.group??id
    highlight(qGraph,graphId(selected),neighborIds.map(graphId))
    timeline.select(selected,destination==='trace'&&level!==2?(detailGroups.get(op?.group??selected)??[]).map(o=>o.id):[],destination==='trace')
    const t=full.tensors.get(selected==='input'?graph.blocks[index].external[0].id:selected)
    const values=level!==0
    const labels:ShapeLabels={activation:t=>qwenTensorLabel(t,values),weight:(key,dims,spec)=>weightLabel(key,dims,spec,values)}
    const exploreLink=op?.work.kind==='GEMM'?'<a class="button mapping-link" href="#/vit/operator-mapping">在算子映射分析器中查看 ↓</a>':''
    get('q-inspector').innerHTML=op?inspector(op,s.tensors,s,labels)+exploreLink:
      `<h3>${selected==='blocks'?'Encoder Stack':selected==='pixels'?'Processor Output':'Block Input'}</h3><p>${selected==='blocks'?'L 个 Pre-Norm blocks。选择 Level 1 查看层内算子。':t?esc(labels.activation(t))+' · '+esc(t.layout??'逻辑激活'):'选择一个算子或 Trace 事件。'}</p>`
    if(destination==='diagram'){
      const target=qGraph.querySelector('.diagram-node.selected')
      if(target){
        qGraph.classList.add('has-center-gutters')
        centerInPanel(qGraph,target)
      }
    }
  }
  function select(id:string,origin:'diagram'|'event'|'dependency'|'playback') {
    if(id==='blocks'){
      level=1; selected='b'+index+'.qkv';group=selected;explorer.select(selected);renderGraph();sync('trace');return
    }
    if(id==='visual.output')id=graph.output
    const block=/^b(\d+)\./.exec(id)
    const changedLayer=block&&Number(block[1])!==index
    if(block){index=Number(block[1]);layerSelect.value=String(index)}
    const op=lookup.get(id)??detailGroups.get(id)?.at(-1)
    selected=op?.id??id
    group=op?.group??group
    if(origin!=='diagram'){
      if(block&&level===0)level=1
      if(!block&&level===1)level=0
    }
    if(origin==='diagram'&&op&&!block&&scope.value==='block'){
      scope.value='full';refresh();explorer.select(selected);sync('trace');return
    }
    if(changedLayer&&scope.value==='block'){refresh();if(origin!=='playback')explorer.select(selected);sync(origin==='diagram'?'trace':'diagram');return}
    if(changedLayer)updateExplorer()
    if(origin!=='playback')explorer.select(selected)
    if(level===2||origin!=='diagram')renderGraph()
    sync(origin==='diagram'?'trace':origin==='playback'?undefined:'diagram')
  }
  bindDiagram(qGraph,id=>select(id,'diagram'))
  get('q-inspector').onclick=e=>{
    const target=e.target as HTMLElement
    if(target.closest('.mapping-link'))explorer.select(selected)
    const id=target.closest<HTMLElement>('[data-dep]')?.dataset.dep
    if(id)select(id,'dependency')
  }
  get('levels').onclick=e=>{
    const n=(e.target as HTMLElement).dataset.level
    if(n===undefined)return
    level=+n
    qGraph.classList.remove('has-center-gutters')
    qGraph.scrollTo(0,0)
    renderGraph()
    sync()
  }
  get<HTMLInputElement>('diagram-zoom').oninput=e=>qGraph.style.setProperty('--diagram-zoom',(e.target as HTMLInputElement).value+'%')
  groupSelect.onchange=()=>{group=groupSelect.value;selected=detailGroups.get(group)!.at(-1)!.id;renderGraph();sync()}
  layerSelect.onchange=()=>{index=+layerSelect.value;selected='b'+index+'.qkv';group=selected;refresh()}
  scope.onchange=()=>{if(scope.value==='block'&&!selected.startsWith('b'))selected='b'+index+'.qkv';refresh()}
  function updateExplorer(){
    explorer.update({ops:lookup,tensors:full.tensors,hardware:hw,image,layer:index})
  }
  function refresh() {
    lookup=new Map(graph.ops.map(op=>[op.id,op]))
    full=schedule(graph.ops,graph.external,hw)
    const target=scope.value==='full'?graph:graph.blocks[index]
    active=scope.value==='full'?full:schedule(target.ops,target.external,hw)
    const mac=target.ops.filter(op=>op.work.kind==='GEMM').reduce((sum,op)=>sum+count(op.work),0)
    get('statistics').innerHTML=stat('总周期',number(active.total),'cycles')+stat('理想时间',number(active.total/hw.mhz)+' μs',hw.mhz+' MHz')+
      stat('矩阵计算',number(mac)+' MAC',number(2*mac)+' GEMM FLOP')
    timeline.set(active,target.ops,target.external,hw)
    updateExplorer()
    renderGraph()
    sync()
  }
  const h=get<HTMLInputElement>('height'), w=get<HTMLInputElement>('width'), processor=get<HTMLSelectElement>('processor')
  function resize() {
    const error=get('error')
    if(!h.validity.valid||!w.validity.valid){error.textContent='请输入 1–8192 之间的整数尺寸。';return}
    const input={height:h.valueAsNumber,width:w.valueAsNumber,keep224:processor.value==='224'}
    try{graph=buildQwen(input);image=input}
    catch(e){error.textContent=(e as Error).message;return}
    error.textContent=''
    const {H,W,gh,gw,N,merged}=graph.geometry
    const scores=graph.ops.find(op=>op.id==='b0.qk')!.outputs[0].shape
    const out=graph.ops.at(-1)!.outputs[0].shape
    get('geometry').innerHTML=stat('处理后尺寸',H+' × '+W, 'grid [1, '+gh+', '+gw+']')+stat('Patch Token',number(N),shape(graph.blocks[0].external[0].shape))+
      stat('Attention Score',shape(scores),'[B, h, N, N]')+stat('LLM 视觉 Token',number(merged),shape(out))
    refresh()
  }
  h.oninput=resize;w.oninput=resize;processor.onchange=resize
  get('case-224').onclick=()=>{h.value='224';w.value='224';processor.value='224';resize()}
  function refreshHardware(){get('peak').textContent=number(peakMacs(hw));refresh()}
  get('hardware').oninput=e=>{const input=e.target as HTMLInputElement;if(input.dataset.hw&&updateHardware(hw,input))refreshHardware()}
  resize()
  const updateContents=()=>{
    const current=[...sections].reverse().find(([id])=>get(id).getBoundingClientRect().top<=145)?.[0]??'principles'
    host.querySelectorAll<HTMLAnchorElement>('[data-section]').forEach(a=>{if(a.dataset.section===current)a.setAttribute('aria-current','location');else a.removeAttribute('aria-current')})
  }
  window.addEventListener('scroll',updateContents,{passive:true})
  updateContents()
  return ()=>{timeline.pause();window.removeEventListener('scroll',updateContents)}
}

