import { bindDiagram,esc,highlight,svg } from '../../shared/diagram/viewer.ts'
import { centerInPanel } from '../../shared/components/panel-scroll.ts'
import { hardwarePanel,updateHardware } from '../../shared/components/hardware.ts'
import { inspector,number } from '../../shared/components/inspector.ts'
import { Timeline } from '../../shared/trace/timeline.ts'
import { count,defaultHardware,usesResource } from '../../shared/trace/schedule.ts'
import { peakMacs } from '../../shared/trace/gemm.ts'
import type { OperatorSpec,Resource } from '../../shared/tensor/types.ts'
import { groupedOps,modelDiagram,tensorLabel,weightLabel,type Level } from './diagram.ts'
import { buildModel,defaults,models,type ModelId } from './models/registry.ts'
import { budgetPartition,bytesOf,criticalPath,lifetime,macs,modelSchedule,params,totals,traffic as trafficSummary,type MappingConfig } from './models/stats.ts'
import { scTiles } from './models/restoration.ts'

const fmt=(n:number)=>number(n)
const size=(n:number)=>n>=2**20?fmt(n/2**20)+' MiB':n>=1024?fmt(n/1024)+' KiB':fmt(n)+' B'
const opOption=(v:string,text=v)=>'<option value="'+esc(v)+'">'+esc(text)+'</option>'
const metric=(title:string,value:string,sub='')=>'<div class="metric"><span>'+title+'</span><strong>'+value+'</strong><small>'+sub+'</small></div>'
const input=(key:string,label:string,v:number,min:number,max:number)=>'<label>'+label+'<input data-setting="'+key+'" type="number" min="'+min+'" max="'+max+'" step="1" value="'+v+'" required></label>'
const resourceOptions=(active:string)=>['MMP','VSP','SFU','AGU'].map(r=>'<option '+(r===active?'selected':'')+'>'+r+'</option>').join('')
const baseConfig:MappingConfig={bits:8,weightBits:8,sram:2**20,bandwidth:64,agu:64,finite:false,packDepthwise:true,split:'shared',share:.5,branch:defaultHardware,layout:'AGU',vector:'VSP',special:'SFU'}

export function mountModel(host:HTMLElement,id:ModelId){
  const info=models[id],original=defaults(id),hw=structuredClone(defaultHardware),settings=structuredClone(baseConfig)
  let graph=buildModel(id,original)
  let totalsAll=totals(graph),lives=lifetime(graph,settings.bits)
  let selected=graph.ops[0].id
  let stage=graph.meta.get(selected)!.stage,block=graph.meta.get(selected)!.block
  let level:Level='model',numeric=false
  let activeGraph=modelDiagram(graph,level,stage,block,numeric,info.name)
  let scheduled:ReturnType<typeof modelSchedule>
  let tracedOps=graph.ops
  const isSC=id==='scunet'
  host.innerHTML='<div class="panel"><div class="panel-head"><div><h3>'+info.name+' · 模型与资源参数</h3><p>'+info.version+' · <a href="'+info.source+'">核对官方实现 ↗</a></p></div></div>'+
    '<div class="form-strip cnn-field-grid">'+input('H','Image H',original.height,32,4096)+input('W','Image W',original.width,32,4096)+input('B','Batch',1,1,4)+
    (info.classes>3?input('C','类别数',info.classes,1,2000):'')+
    (id==='nafnet'||isSC?'<label>分辨率预设<select data-setting="preset"><option value="">自定义</option><option value="256,256">256×256</option><option value="512,512">512×512</option><option value="1080,1920">1920×1080</option></select></label>':'')+
    '<label>访存模式<select data-setting="memory"><option value="perfect">Perfect Memory</option><option value="finite">有限带宽与 SRAM</option></select></label>'+
    '<label>Activation bits<select data-setting="ab"><option>8</option><option>16</option><option>32</option></select></label><label>Weight bits<select data-setting="wb"><option>8</option><option>4</option><option>16</option><option>32</option></select></label>'+
    input('sram','SRAM KiB',1024,4,262144)+input('bw','带宽 B/cycle',64,1,4096)+input('agu','AGU elements/cycle',64,1,4096)+'</div>'+
    '<details class="hardware"><summary>资源归属与分支映射</summary><div class="form-strip">'+
    '<label>Elementwise / Reduction<select data-setting="vector">'+resourceOptions('VSP')+'</select></label>'+
    '<label>Special Function<select data-setting="special">'+resourceOptions('SFU')+'</select></label>'+
    '<label>Data Movement<select data-setting="layout">'+resourceOptions('AGU')+'</select></label>'+
    '<label>Depthwise mapping<select data-setting="dw"><option value="pack">独立通道并入 N lane</option><option value="serial">逐组占用阵列</option></select></label>'+
    (isSC?'<label>SCBlock MMP 模式<select data-setting="split"><option value="shared">共享 MMP</option><option value="independent">独立阵列</option><option value="budget">固定总 MAC 预算</option></select></label>'+
    input('share','固定预算 · CNN %',50,1,99)+input('tmp','独立注意力阵列 Mp',16,1,256)+input('tnp','独立注意力阵列 Np',16,1,256)+input('tkp','独立注意力阵列 Kp',4,1,256):'')+
    '</div></details><div id="cnn-hw">'+hardwarePanel(hw)+'</div><div id="cnn-error" class="field-error" role="alert"></div><div class="metrics" id="cnn-metrics"></div></div>'+
    '<div class="panel"><div class="panel-head"><div><h3>模型 DAG</h3><p>点击 Stage 或 Block 逐层展开。Trace 与图在各自面板内居中，高亮对应项。</p></div></div><div class="toolbar">'+
    '<label>层次<select id="cnn-level"><option value="model">Level 0 · Model</option><option value="stage">Level 1 · Stage</option><option value="block">Level 2 · Operator</option></select></label>'+
    '<label>Stage <select id="cnn-stage"></select></label><label>Block <select id="cnn-block"></select></label>'+
    '<label>形状<select id="cnn-shape"><option value="symbol">Symbolic Shape</option><option value="numeric">Numeric Shape</option></select></label>'+
    '<label>图形缩放<input id="cnn-zoom" aria-label="CNN 图形缩放" type="range" min="70" max="200" value="100"></label>'+
    '<button id="cnn-fit" type="button">重置视口</button><button id="cnn-export" type="button">导出 SVG</button></div>'+
    '<div id="cnn-diagram" class="diagram-wrap diagram-viewport" tabindex="0" aria-label="可平移的 CNN 算子图"></div>'+
    '<div class="cnn-lab-result" id="cnn-operator"></div></div>'+
    '<div class="panel"><div class="panel-head"><div><h3>硬件执行 Trace</h3><p>资源归属、RAW、Overlap 与竞争。有限模式使用单共享 AGU 的保守带宽约束。</p></div>'+
    '<label>Trace 范围<select id="cnn-scope"><option value="block">当前 Block</option><option value="stage">当前 Stage</option><option value="model">完整模型</option></select></label></div>'+
    '<div id="cnn-trace-status" class="cnn-lab-result"></div><div id="cnn-timeline"></div></div>'+
    '<div class="panel"><div class="panel-head"><div><h3>Activation Lifetime 与 SRAM</h3><p>在拓扑阶段游标处查看仍活跃的 Tensor。峰值是全 Feature Map 的保守切片，未折叠别名。</p></div></div>'+
    '<div class="toolbar"><label>算子阶段 <input type="range" id="cnn-life" min="0" value="0"></label><button type="button" id="cnn-life-peak">至峰值</button></div><div id="cnn-lifetime" class="cnn-lab-result"></div></div>'+
    '<div class="panel"><div class="panel-head"><div><h3>计算量分解</h3><p>同一 DAG 的 Stage、算子类型与 Feature Map。1 MAC = 2 GEMM FLOP，特殊函数、标量算术、布局独立计。</p></div></div>'+
    '<div id="cnn-breakdown" class="cnn-lab-result"></div></div>'+
    (isSC?'<div class="panel"><div class="panel-head"><div><h3>SCBlock 分支与 Tile 流水</h3><p>四种计划使用共享调度器。Tile 对齐到 8，选择无偏移 W-MSA 和两个相邻 Tile，CNN 分支读 2px Halo。</p></div>'+
      '<label>Tile 边长 <select id="cnn-sc-tile"><option>8</option><option selected>16</option><option>32</option><option>64</option></select></label></div><div id="cnn-branch" class="cnn-lab-result"></div></div>':'')
  const get=<T extends HTMLElement=HTMLElement>(q:string)=>host.querySelector<T>('#'+q)!
  const setting=<T extends HTMLInputElement|HTMLSelectElement=HTMLInputElement>(key:string)=>host.querySelector<T>('[data-setting='+key+']')!
  const val=(key:string)=>setting(key)?.valueAsNumber
  const pick=(key:string)=>setting<HTMLSelectElement>(key)?.value
  const diagram=get('cnn-diagram'),scope=get<HTMLSelectElement>('cnn-scope')
  let pan:{id:number,x:number,y:number,left:number,top:number}|undefined
  diagram.onpointerdown=e=>{
    if(e.button!==0||(e.target as Element).closest('[data-op]'))return
    pan={id:e.pointerId,x:e.clientX,y:e.clientY,left:diagram.scrollLeft,top:diagram.scrollTop}
    diagram.setPointerCapture(e.pointerId)
  }
  diagram.onpointermove=e=>{
    if(pan?.id!==e.pointerId)return
    diagram.scrollLeft=pan.left+pan.x-e.clientX
    diagram.scrollTop=pan.top+pan.y-e.clientY
  }
  diagram.onlostpointercapture=()=>{pan=undefined}
  const timeline=new Timeline(get('cnn-timeline'),(key,reveal)=>{
    if(reveal)focus(key,'diagram')
    else {selected=key;sync()}
  },['AGU'])

  function renderSelectors(){
    const stages=[...totalsAll.stages.keys()]
    const blocks=[...new Set(graph.ops.filter(o=>graph.meta.get(o.id)!.stage===stage).map(o=>graph.meta.get(o.id)!.block))]
    get<HTMLSelectElement>('cnn-level').value=level
    get<HTMLSelectElement>('cnn-stage').innerHTML=stages.map(s=>opOption(s)).join('')
    get<HTMLSelectElement>('cnn-stage').value=stage
    get<HTMLSelectElement>('cnn-block').innerHTML=blocks.map(b=>opOption(b)).join('')
    get<HTMLSelectElement>('cnn-block').value=block
  }
  function renderGraph(reset=false){
    activeGraph=modelDiagram(graph,level,stage,block,numeric,info.name)
    if(reset){diagram.classList.remove('has-center-gutters');diagram.scrollTo(0,0)}
    diagram.innerHTML='<div class="diagram-stage">'+svg(activeGraph.diagram)+'</div>'
  }
  function runTrace(){
    const spec=scope.value==='model'?'model':scope.value==='stage'?'stage':'block'
    tracedOps=groupedOps(graph,spec,stage,block)
    scheduled=modelSchedule(graph,hw,settings,tracedOps,tracedOps.at(-1)!.outputs[0].id)
    timeline.set(scheduled.trace,tracedOps,scheduled.external,hw)
    const t=scheduled.trace, times=criticalPath(t)
    get('cnn-trace-status').innerHTML='<code>'+fmt(t.total)+' cycles · '+fmt(t.total/hw.mhz)+' μs</code> · RAW 下界 '+fmt(times)+' cycles'+
      (settings.finite?' · 有限访存估算 '+size(scheduled.memory.total)+' · spill '+size(scheduled.memory.spills):' · Perfect Memory')+
      (settings.split==='budget'&&!scheduled.parallel?' · 总阵列不足两个 MAC lane，本模式退回共享。':'')
  }
  function sync(destination?:'trace'|'diagram'){
    const op=graph.ops.find(x=>x.id===selected)??graph.ops[0]
    const upstream=new Set(op.inputs), downstream=new Set(op.outputs.map(t=>t.id))
    const neighbors=graph.ops.filter(p=>p.outputs.some(t=>upstream.has(t.id))||p.inputs.some(t=>downstream.has(t))).map(p=>activeGraph.mapping.get(p.id)??'').filter(id=>id&&id!==activeGraph.mapping.get(op.id))
    const shown=activeGraph.mapping.get(op.id)??''
    highlight(diagram,shown,neighbors)
    timeline.select(op.id,[],destination==='trace')
    if(destination==='diagram'){
      const node=diagram.querySelector('.diagram-node.selected')
      if(node){diagram.classList.add('has-center-gutters');centerInPanel(diagram,node)}
    }
    const m=graph.meta.get(op.id)!
    const event=scheduled.trace.events.find(e=>e.operator_id===op.id)
    const p=params(op),bytes=Math.ceil(p*settings.weightBits/8)+[...new Set(op.inputs),...op.outputs.map(t=>t.id)].reduce((sum,key)=>sum+bytesOf(graph.tensors.get(key)!,settings.bits),0)
    const kind=op.work.kind
    const amount=kind==='Layout'?m.substitution:fmt(count(op.work))
    const unit=kind==='GEMM'?'MAC':kind==='Special'?'次特殊函数':kind==='Layout'?'输出元素':'次算术 / 比较'
    const mapping=kind==='GEMM'?'<p><code>GEMM [M:'+op.work.m+', K:'+op.work.k+'] × [K:'+op.work.k+', N:'+op.work.n+'] · '+op.work.groups+' 组</code>。'+
      (m.depthwise?'每个输出通道独立，K 只覆盖核。可独占每组或在 N lane 并排多个无互连通道。':
        op.id.endsWith('.qk')?'M=窗口 query 数，N=窗口 key 数，K=head dim。每个窗口、每个 head 各占一组 GEMM。':
        op.id.endsWith('.pv')?'M=窗口 query 数，N=head dim，K=窗口 key 数。每个窗口、每个 head 各占一组 GEMM。':
        'M=向量或输出位置数，N=输出通道，K=归约维。尾块仍占一拍。')+'</p>':''
    const cycles=event?.duration_cycles??0
    const localPeak=event?.assigned_resource==='MMP-T'?
      (settings.split==='independent'?peakMacs(settings.branch):peakMacs(budgetPartition(hw,settings.share)?.[1]??hw)):
      settings.split==='budget'&&m.branch==='cnn'?peakMacs(budgetPartition(hw,settings.share)?.[0]??hw):peakMacs(hw)
    get('cnn-operator').innerHTML=inspector(op,graph.tensors,scheduled.trace,{
      activation:t=>tensorLabel(t,numeric),weight:(key,_dims)=>weightLabel(key,op,numeric)
    })+'<div class="cnn-formula"><strong>'+esc(m.symbol)+'</strong><code>'+esc(m.substitution)+' = '+amount+' '+unit+'</code></div>'+
      '<p>参数：'+(p?Object.values(op.weights??{}).map(d=>d.join(' × ')).join(' + '):'0')+' = '+fmt(p)+'；局部 I/O 估计 '+size(bytes)+'；'+
      (macs(op)?fmt(macs(op)/bytes)+' MAC/B。'+(cycles?'按 Trace 占用的有效槽率 '+fmt(100*macs(op)/(cycles*localPeak))+'%。':''):'以元素、规约或函数次数计。')+'</p>'+mapping+
      '<p class="muted">直接输入与输出来自模型 DAG；局部 I/O 按所有输入读一次、输出写一次、权重读一次，未计驻留复用。低 MAC/B 可能更受带宽影响，具体阈值要看目标峰值与带宽。</p>'
  }
  function focus(key:string,destination:'trace'|'diagram'){
    const m=graph.meta.get(key)
    if(!m)return
    const changed=m.stage!==stage||m.block!==block
    selected=key;stage=m.stage;block=m.block
    if(destination==='diagram')level='block'
    if(changed||destination==='diagram'){renderSelectors();renderGraph()}
    if(changed&&scope.value!=='model'||!tracedOps.some(op=>op.id===key))runTrace()
    sync(destination)
    if(changed)renderBranch()
  }
  function renderLifetime(){
    const i=+get<HTMLInputElement>('cnn-life').value
    const op=graph.ops[i]
    const entries=[...lives.use].filter(([,v])=>v.first<=i&&v.last>=i).sort((a,b)=>b[1].bytes-a[1].bytes)
    const [start,end]=[i,graph.ops.length]
    get('cnn-lifetime').innerHTML='<p><code>'+esc(op.id)+'</code> · Step '+start+' / '+end+' · 活跃 '+entries.length+' tensors · '+size(lives.samples[i])+'（Σ elements × '+settings.bits+'/8）</p>'+
      '<div class="cnn-life-rows">'+entries.slice(0,14).map(([key,v])=>'<div><code>'+esc(key)+'</code><span class="cnn-life-track"><i style="left:'+Math.max(0,v.first)/end*100+'%;width:'+Math.max(.2,(v.last-Math.max(0,v.first)+1)/end*100)+'%"></i><b style="left:'+i/end*100+'%"></b></span><small>'+size(v.bytes)+' · ['+v.first+', '+v.last+']</small></div>').join('')+'</div>'+
      '<p class="muted">-1 为外部输入。持续到后续多个阶段的 Tensor 可包含残差、Neck 与 U-Net Skip。展示按占用排序的前 14 项，峰值统计包含全部。</p>'
  }
  function renderBreakdown(){
    const liveMax=lives.peak,s=createFullMemory()
    get('cnn-metrics').innerHTML=metric('输入 / 输出',tensorLabel(graph.external[0],true),'→ '+tensorLabel(graph.tensors.get(graph.output)!,true))+
      metric('参数',fmt(totalsAll.params),'参数存储（含冻结 DFL）')+metric('整网 MAC',fmt(totalsAll.mac),fmt(totalsAll.mac*2)+' GEMM FLOP')+
      metric('Peak Live Activation',size(liveMax),'全 Tensor 生命周期估计')+metric('理想 DRAM 强度',fmt(totalsAll.mac/s.minimum)+' MAC/B','权重与首尾激活一次')
    get('cnn-breakdown').innerHTML='<div class="cnn-3"><div><h4>Stage · MAC 占比</h4>'+
      [...totalsAll.stages].map(([name,value])=>'<div class="cnn-share-row"><span>'+esc(name)+'</span><i style="--share:'+value/totalsAll.mac*100+'%"></i><code>'+fmt(value/totalsAll.mac*100)+'%</code></div>').join('')+
      '</div><div><h4>算子类型</h4>'+[...totalsAll.types].map(([type,t])=>'<div class="tensor"><code>'+esc(type)+'</code><span>'+[t.mac?fmt(t.mac)+' MAC · '+fmt(t.mac/totalsAll.mac*100)+'%':'',t.scalar?fmt(t.scalar)+' scalar':'',t.special?fmt(t.special)+' SFU':'',t.move?fmt(t.move)+' elems':''].filter(Boolean).join(' · ')+'</span></div>').join('')+
      '</div><div><h4>存储口径</h4><p>Weight 读一次 '+size(s.weightMinimum)+'；理想流量 '+size(s.minimum)+'；按 SRAM 估算 '+size(s.total)+'。</p><p>激活 '+settings.bits+' bit、参数 '+settings.weightBits+' bit。有限模型按声明拓扑估算全 Tensor 驻留与回读，运行时调度保守地为整算子预留 AGU。峰值 '+size(s.peak)+' 为该缓存模型的驻留预算，不等于生产运行时实测。</p></div></div>'+
      '<details><summary>各 Stage 与 Block 输出 Feature Map</summary><div class="table-scroll"><table><thead><tr><th>Stage</th><th>Block</th><th>输出</th><th>Tensor 大小</th><th>MAC</th></tr></thead><tbody>'+
      [...new Set(graph.ops.map(o=>graph.meta.get(o.id)!.block))].map(b=>{
        const ops=graph.ops.filter(o=>graph.meta.get(o.id)!.block===b),out=ops.at(-1)!.outputs[0]
        return '<tr><td>'+esc(graph.meta.get(out.id)!.stage)+'</td><td><button type="button" class="dep" data-open-op="'+esc(ops[0].id)+'">'+esc(b)+'</button></td><td><code>'+tensorLabel(out,true)+'</code></td><td>'+size(bytesOf(out,settings.bits))+'</td><td>'+fmt(ops.reduce((n,o)=>n+macs(o),0))+'</td></tr>'
      }).join('')+'</tbody></table></div></details>'
  }
  function createFullMemory(){
    return trafficSummary(graph,settings)
  }
  function renderBranch(){
    if(!isSC)return
    const ops=graph.ops.filter(op=>graph.meta.get(op.id)!.block===block)
    const chosen=ops.some(op=>graph.meta.get(op.id)!.branch)?ops:graph.ops.filter(op=>graph.meta.get(op.id)!.block==='sc-enc0.0')
    const tile=+get<HTMLSelectElement>('cnn-sc-tile').value
    const tileGraph=scTiles(tile,64)
    const pair=budgetPartition(hw,settings.share)
    const experiments=[
      {name:'共享 MMP',split:'shared' as const,graph,ops:chosen},
      {name:'独立阵列',split:'independent' as const,graph,ops:chosen},
      {name:'固定预算',split:'budget' as const,graph,ops:chosen},
      {name:'相邻两 Tile · W-MSA',split:'budget' as const,graph:tileGraph,ops:tileGraph.ops}
    ]
    const rows=experiments.map(e=>{
      const output=e.ops.at(-1)!.outputs[0].id
      const m=modelSchedule(e.graph,hw,{...settings,split:e.split},e.ops,output)
      const tm=(branch:'cnn'|'attention')=>Math.max(0,...m.trace.events.filter(ev=>e.graph.meta.get(ev.operator_id)?.branch===branch).map(ev=>ev.end_cycle))
      const endC=tm('cnn'),endT=tm('attention')
      const join=m.trace.events.find(ev=>ev.operator_id.endsWith('.concat'))
      const inputs=join?.predecessors.map(key=>m.trace.events.find(ev=>ev.operator_id===key)!.end_cycle)
      const arrivalGap=inputs?.length?Math.max(...inputs)-Math.min(...inputs):0
      const utilization=(resource:Resource)=>m.trace.events.filter(ev=>usesResource(ev,resource)).reduce((a,ev)=>a+ev.duration_cycles,0)/(m.trace.total||1)*100
      return [e.name,fmt(m.trace.total),fmt(criticalPath(m.trace)),fmt(endC)+' / '+fmt(endT),
        (join?fmt(join.start_cycle)+' / '+fmt(arrivalGap):'—'),
        fmt(utilization('MMP'))+'% / '+fmt(utilization('MMP-T'))+'%',size(lifetime(e.graph,settings.bits,e.ops,output).peak)]
    })
    get('cnn-branch').innerHTML='<p>对比 Block '+esc(graph.meta.get(chosen[0].id)!.block)+'。固定预算 '+(pair?peakMacs(pair[0])+' + '+peakMacs(pair[1]):'阵列不可划分，使用共享')+' MAC/cycle。Tile 案例采用两个 '+tile+'×'+tile+' 输出格，64 通道；它的工作范围和整 Block 不同。</p>'+
      '<div class="table-scroll"><table><thead><tr><th>计划</th><th>总 cycles</th><th>RAW 下界</th><th>分支完成 CNN/T</th><th>首个 Concat / 输入到达差</th><th>MMP / MMP-T 忙时</th><th>激活 Buffer</th></tr></thead><tbody>'+
      rows.map(row=>'<tr>'+row.map(s=>'<td>'+s+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'+
      '<p class="muted">Tile 读取完整的局部窗口与两层卷积所需 Halo，单 Tile 中两分支同时就绪后才允许 Concat / 投影，邻居的激活驻留会重叠。SW-MSA 需要跨 Tile 的完整 shifted 窗口，此对比只覆盖 W-MSA。RAW 下界忽略资源竞争，忙时统计包含有限模式预留时间。两个 Tile 的权重读流量按未保留的计划估算。</p>'
  }
  function updateSettings(){
    const elements=[...host.querySelectorAll<HTMLInputElement>('input[data-setting]')]
    if(elements.some(e=>!e.validity.valid)){get('cnn-error').textContent='请填写有效范围内的整数。';return}
    const dims={height:val('H'),width:val('W'),batch:val('B'),classes:setting('C')?val('C'):original.classes}
    try { graph=buildModel(id,dims) } catch(e) {get('cnn-error').textContent=(e as Error).message;return}
    Object.assign(settings,{bits:+pick('ab'),weightBits:+pick('wb'),sram:val('sram')*1024,bandwidth:val('bw'),agu:val('agu'),finite:pick('memory')==='finite',
      vector:pick('vector') as Resource,special:pick('special') as Resource,layout:pick('layout') as Resource,packDepthwise:pick('dw')==='pack',
      ...(isSC?{split:pick('split'),share:val('share')/100,branch:{...hw,mp:val('tmp'),np:val('tnp'),kp:val('tkp')}}:{})})
    get('cnn-error').textContent=''
    recompute()
  }
  function recompute(){
    totalsAll=totals(graph)
    lives=lifetime(graph,settings.bits)
    if(!graph.meta.has(selected))selected=graph.ops[0].id
    const op=graph.meta.get(selected)!
    stage=op.stage;block=op.block
    const range=get<HTMLInputElement>('cnn-life')
    range.max=String(graph.ops.length-1)
    range.value=String(Math.min(graph.ops.length-1,+range.value))
    renderSelectors()
    renderGraph()
    runTrace()
    sync()
    renderLifetime()
    renderBreakdown()
    renderBranch()
  }

  bindDiagram(diagram,key=>{
    if(key==='input-boundary')return
    const group=activeGraph.groups.get(key)!
    if(level!=='block'){
      selected=group[0].id
      const m=graph.meta.get(selected)!
      stage=m.stage;block=m.block
      level=level==='model'?'stage':'block'
      renderSelectors();renderGraph(true);runTrace();sync('trace');renderBranch()
    }else focus(key,'trace')
  })
  get('cnn-operator').onclick=e=>{
    const dep=(e.target as Element).closest<HTMLElement>('[data-dep]')?.dataset.dep
    if(dep)focus(dep,'diagram')
  }
  host.oninput=e=>{
    const target=e.target as HTMLInputElement
    if(target.dataset.hw&&updateHardware(hw,target)){
      host.querySelector('#peak')!.textContent=fmt(peakMacs(hw));updateSettings()
    }else if(target.dataset.setting&&target.tagName==='INPUT')updateSettings()
  }
  host.onchange=e=>{
    const target=e.target as HTMLSelectElement
    if(target.dataset.setting){
      if(target.dataset.setting==='preset'&&target.value){
        const [height,width]=target.value.split(',')
        setting('H').value=height;setting('W').value=width
      }
      updateSettings()
    }
  }
  get<HTMLSelectElement>('cnn-level').onchange=e=>{level=(e.target as HTMLSelectElement).value as Level;renderGraph(true);sync()}
  get<HTMLSelectElement>('cnn-stage').onchange=e=>{
    stage=(e.target as HTMLSelectElement).value
    const op=graph.ops.find(o=>graph.meta.get(o.id)!.stage===stage)!
    level='stage';focus(op.id,'trace');renderSelectors();renderGraph(true);sync()
  }
  get<HTMLSelectElement>('cnn-block').onchange=e=>{
    block=(e.target as HTMLSelectElement).value
    const op=graph.ops.find(o=>graph.meta.get(o.id)!.block===block)!
    level='block';focus(op.id,'trace');renderSelectors();renderGraph(true);sync();renderBranch()
  }
  get<HTMLSelectElement>('cnn-shape').onchange=e=>{numeric=(e.target as HTMLSelectElement).value==='numeric';renderGraph();sync()}
  get<HTMLInputElement>('cnn-zoom').oninput=e=>diagram.style.setProperty('--diagram-zoom',(e.target as HTMLInputElement).value+'%')
  get('cnn-fit').onclick=()=>{get<HTMLInputElement>('cnn-zoom').value='100';diagram.style.removeProperty('--diagram-zoom');renderGraph(true);sync()}
  get('cnn-export').onclick=()=>{
    const svgNode=diagram.querySelector('svg')!
    const clone=svgNode.cloneNode(true) as SVGSVGElement
    const style=document.createElementNS('http://www.w3.org/2000/svg','style')
    style.textContent='.diagram-node rect{fill:var(--node-fill);stroke:var(--node-ink)} .diagram-node text{fill:#25372f;text-anchor:middle;font:12px sans-serif}.diagram-node .node-note,.edge-label{font:10px monospace;text-anchor:middle}.edge{fill:none;stroke:#81948b}.edge.aux,.edge.residual{stroke-dasharray:5 3}'
    clone.prepend(style)
    const url=URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(clone)],{type:'image/svg+xml'}))
    const a=document.createElement('a');a.href=url;a.download=id+'-'+level+'.svg';a.click()
    window.setTimeout(()=>URL.revokeObjectURL(url),1000)
  }
  scope.onchange=()=>{runTrace();sync()}
  get('cnn-life').oninput=renderLifetime
  get('cnn-life-peak').onclick=()=>{get<HTMLInputElement>('cnn-life').value=String(lives.samples.indexOf(lives.peak));renderLifetime()}
  get('cnn-breakdown').onclick=e=>{
    const key=(e.target as Element).closest<HTMLElement>('[data-open-op]')?.dataset.openOp
    if(key)focus(key,'diagram')
  }
  if(isSC)get('cnn-sc-tile').onchange=renderBranch
  recompute()
  return ()=>{timeline.pause();host.oninput=null;host.onchange=null}
}

