import { number } from '../components/inspector.ts'
import { esc } from '../diagram/viewer.ts'
import { shape,type OperatorSpec,type TensorSpec } from '../tensor/types.ts'
import { budgetTiles,defaultMacBudget,gemmMapping,maxParallelism,peakMacs,tileRange,type TileShape } from '../trace/gemm.ts'
import { defaultHardware,type HardwareConfig } from '../trace/schedule.ts'

import { arrayPlane,matrices,tileStrips,type Ranges } from './visuals.ts'
import './explorer.css'

const tileKeys=['mp','np','kp'] as const
type Editable = 'mhz' | (typeof tileKeys)[number]
type Draft = TileShape & Pick<HardwareConfig,'mhz'>
const edits:Editable[]=[...tileKeys,'mhz']
const budget=budgetTiles()
const tileKey=({mp,np,kp}:TileShape)=>[mp,np,kp].join('×')
const same=(a:Draft,b:Draft)=>edits.every(key=>a[key]===b[key])
const draftFrom=({mp,np,kp,mhz}:Draft):Draft=>({mp,np,kp,mhz})
const percent=(ratio:number)=>new Intl.NumberFormat('en-US',{minimumFractionDigits:2,maximumFractionDigits:2}).format(ratio*100)+'%'
interface Context {
  ops: Map<string,OperatorSpec>
  tensors: Map<string,TensorSpec>
  hardware: HardwareConfig
  image: {height:number;width:number}
  layer: number
}
interface Actions { apply(config:Draft):void; resize(axis:'height'|'width',value:number):void }

export type MappingDefinitions = Record<string,readonly [name:string,m:string,n:string,k:string,right:string]>
export interface MappingOptions {
  definitions:MappingDefinitions
  operatorId(key:string,layer:number):string
  groupDescription?(groups:number):string
  imageLimits?:{min:number;max:number}
}

export function mountExplorer(host:HTMLElement,actions:Actions,options:MappingOptions) {
  const {definitions}=options
  const keys=Object.keys(definitions)
  const limits=options.imageLimits??{min:1,max:8192}
  const field=(key:Editable,label:string,max:number)=>`<label>${label}<input data-mapping-hw="${key}" type="number" required min="1" max="${max}" step="1"></label>`
  host.innerHTML=`<div class="panel-head"><div><h3>Operator Mapping Explorer</h3><p>算子映射分析器 · 从 Tensor Shape 推导 GEMM 维度，查看阵列 Tile 与尾部利用率。</p></div></div>
    <div class="mapping-controls">
      <label>分析算子 <select id="mapping-operator">${keys.map(key=>`<option value="${key}">${definitions[key][0]}</option>`).join('')}</select></label>
      <label>分析模式 <select id="mapping-mode"><option value="sandbox">Sandbox · 独立分析</option><option value="trace">Apply to Trace · 应用到全局</option></select></label>
      <label>资源配置 <select id="mapping-budget"><option value="free">自由并行度</option><option value="fixed">固定资源预算 · 1024 MAC/cycle</option></select></label>
      <label>原始高度 H（共享）<input type="number" min="${limits.min}" max="${limits.max}" required id="mapping-height"></label>
      <label>原始宽度 W（共享）<input type="number" min="${limits.min}" max="${limits.max}" required id="mapping-width"></label>
      ${field('mp','Mp',maxParallelism)}${field('np','Np',maxParallelism)}${field('kp','Kp',maxParallelism)}${field('mhz','Frequency · MHz',8192)}
      <label id="mapping-tuple-label" hidden>固定预算阵列形状<select id="mapping-tuple">${budget.map(tile=>`<option value="${tileKey(tile)}">${tileKey(tile)}</option>`).join('')}</select></label>
    </div>
    <div class="mapping-apply">
      <button type="button" id="mapping-apply" hidden>应用到 Trace</button>
      <button type="button" id="mapping-reset">读取 Trace 参数</button>
      <span id="mapping-state" role="status"></span>
    </div>
    <div id="mapping-result"></div>`
  const get=<T extends HTMLElement=HTMLElement>(id:string)=>host.querySelector<T>('#'+id)!
  const opSelect=get<HTMLSelectElement>('mapping-operator')
  const mode=get<HTMLSelectElement>('mapping-mode')
  const resource=get<HTMLSelectElement>('mapping-budget')
  const tuple=get<HTMLSelectElement>('mapping-tuple')
  const apply=get<HTMLButtonElement>('mapping-apply')
  const fields=Object.fromEntries(edits.map(key=>[key,host.querySelector<HTMLInputElement>('[data-mapping-hw='+key+']')!])) as Record<Editable,HTMLInputElement>
  let context:Context
  let key='qkv'
  let draft=draftFrom(defaultHardware)
  let pending=false
  let tails=[false,false,false]
  let lastLane=false
  const fixed=()=>resource.value==='fixed'
  const setTuple=(tile:TileShape)=>{draft={...draft,...tile}}
  const alignBudget=()=>{
    if(peakMacs(draft)!==defaultMacBudget)setTuple(draftFrom(defaultHardware))
  }
  const refreshStatus=()=>{
    const invalid=edits.some(name=>!fields[name].disabled&&!fields[name].validity.valid)
    const matches=same(draft,context.hardware)
    apply.hidden=mode.value==='sandbox'
    apply.disabled=invalid||matches
    get('mapping-state').textContent=invalid?'请输入有效的正整数参数。当前图形保留上次有效值。':
      matches?'参数与全局 Trace 一致。':mode.value==='sandbox'?'Sandbox 参数尚未应用。全局 Trace 使用原参数。':'待应用。点击按钮后重新调度全局 Trace。'
  }
  function syncFields() {
    for(const name of edits){
      const input=fields[name]
      input.disabled=fixed()&&name!=='mhz'
      input.value=String(draft[name])
    }
    get('mapping-tuple-label').hidden=!fixed()
    tuple.value=tileKey(draft)
  }
  function render() {
    const id=options.operatorId(key,context.layer)
    const op=context.ops.get(id)
    if(!op||op.work.kind!=='GEMM')return
    const work=op.work
    const stats=gemmMapping(work,draft)
    const {counts,cycles,macs,peak,utilization}=stats
    const [name,mSource,nSource,kSource,rightOperand]=definitions[key]
    const sizes=[work.m,work.n,work.k] as const
    const range=(i:0|1|2)=>tileRange(sizes[i],draft[tileKeys[i]],tails[i]?counts[i]-1:0)
    const ranges:Ranges=[range(0),range(1),range(2)]
    const valid=ranges.reduce((product,r)=>product*r.valid,1)
    const gemmExpression=op.weights?'C = X @ Wᵀ + b':key==='qk'?'C = Q @ Kᵀ':'C = P @ V'
    const tensorList=(values:TensorSpec[])=>values.map(t=>`<div><code>${esc(t.id)}</code><strong>${esc(shape(t.shape))}</strong></div>`).join('')
    const weights=op.weights?Object.entries(op.weights).map(([symbol,dims])=>`<div><code>${esc(symbol)}</code><strong>${esc(shape(dims))}</strong></div>`).join(''):'右操作数来自运行时激活。'
    const metric=(label:string,value:string,detail:string)=>`<div class="metric"><span>${label}</span><strong>${value}</strong><small>${detail}</small></div>`
    const comparison=budget.map(tile=>({tile,...gemmMapping(work,tile)}))
      .sort((a,b)=>a.cycles-b.cycles||b.utilization-a.utilization||a.tile.mp-b.tile.mp||a.tile.np-b.tile.np)
    const current=tileKey(draft)
    const rows=comparison.filter((entry,index)=>index<8||tileKey(entry.tile)===current)
    get('mapping-result').innerHTML=`<div class="metrics mapping-metrics">
      ${metric('总 MAC',number(macs),`${work.groups} × ${work.m} × ${work.n} × ${work.k}`)}
      ${metric('阵列峰值',number(peak)+' MAC/cycle',`${draft.mp} × ${draft.np} × ${draft.kp}`)}
      ${metric('理想周期',number(cycles)+' cycles',`${work.groups} × ${counts.join(' × ')}`)}
      ${metric('理想延迟',number(cycles/draft.mhz)+' μs',`${draft.mhz} MHz`)}
      ${metric('总体利用率',percent(utilization),'MAC ÷（cycles × 峰值）')}
    </div>
    <div class="mapping-body">
      <div class="mapping-subtitle"><h4>${name}</h4><code>${esc(id)}</code><code>${gemmExpression}</code></div>
      <div class="mapping-tensors">
        <div><h5>输入激活</h5>${tensorList(op.inputs.map(input=>context.tensors.get(input)!))}</div>
        <div><h5>可训练参数</h5>${weights}</div>
        <div><h5>输出激活</h5>${tensorList(op.outputs)}</div>
      </div>
      <dl class="mapping-dimensions">
        ${[mSource,nSource,kSource].map((source,i)=>`<div><dt>${['M','N','K'][i]} = ${number(sizes[i])}</dt><dd>${source}</dd></div>`).join('')}
      </dl>
      <p class="muted">${key==='patch'?'Patch 卷积保留真实 kernel 形状，等效 GEMM 将权重展平为 W[N, K]。':op.weights?'Linear 权重按 PyTorch [N, K] 存储，计算使用 Wᵀ。':''}
      ${work.groups>1?`${options.groupDescription?.(work.groups)??("独立矩阵组数为 "+work.groups+"，串行占用同一 MMP。")}`:'该算子执行一次 GEMM。'}</p>
      <h4>矩阵与所选 Tile</h4>
      ${matrices(work,draft,ranges,rightOperand)}
      <div class="mapping-tiles">
        <div><h4>Tile Mapping</h4>${tileStrips(work,draft,counts,tails)}
          <p class="muted">格中数字是有效元素数，斜线标记未填满的边界 Tile。记索引范围为 [起点, 终点)。</p></div>
        <div><h4>MAC 阵列利用率</h4>
          ${arrayPlane(draft,ranges,lastLane)}
          <div class="mapping-plane-control"><label>Kp 切片 <select id="mapping-k-slice"><option value="first">第 1 个 K lane</option><option value="tail" ${lastLane?'selected':''}>最后一个 K lane</option></select></label>
          <span><i class="dot mint"></i>有效 <i class="dot idle"></i>空闲</span></div>
          <p><strong>${number(valid)} / ${number(peak)} MAC 槽 · ${percent(valid/peak)}</strong></p>
          <p class="muted">${ranges.map((r,i)=>`${['M','N','K'][i]} [${r.start}, ${r.end})`).join(' · ')} · 有效 K lane ${ranges[2].valid}/${draft.kp}</p></div>
      </div>
      <div class="mapping-comparison"><h4>同预算并行度对比</h4><p class="muted">1024 MAC/cycle · 按理想周期升序，再按利用率降序。展示前 8 种及符合预算的当前组合。</p>
        <div class="table-scroll"><table><thead><tr><th>Mp × Np × Kp</th><th>Tile 数（M × N × K）</th><th>理想周期</th><th>利用率</th></tr></thead>
        <tbody>${rows.map(({tile,counts,cycles,utilization})=>`<tr><th scope="row"><button type="button" data-mapping-tuple="${tileKey(tile)}" aria-pressed="${tileKey(tile)===current}">${tileKey(tile)}</button></th><td>${counts.join(' × ')}</td><td>${number(cycles)}</td><td>${percent(utilization)}</td></tr>`).join('')}</tbody></table></div>
      </div>
      <p class="muted">周期 = groups × ⌈M/Mp⌉ × ⌈N/Np⌉ × ⌈K/Kp⌉。模型省略 SRAM 访存、流水初始化、阵列排空、部分和写回及控制开销。</p>
    </div>`
    refreshStatus()
  }
  function changed() {
    pending=!same(draft,context.hardware)
    render()
  }
  function pickTile(value:string) {
    const candidate=budget.find(tile=>tileKey(tile)===value)
    if(!candidate)return
    setTuple(candidate)
    syncFields()
    changed()
  }
  opSelect.value=key
  opSelect.onchange=()=>{key=opSelect.value;tails=[false,false,false];lastLane=false;render()}
  mode.onchange=refreshStatus
  resource.onchange=()=>{if(fixed())alignBudget();syncFields();changed()}
  tuple.onchange=()=>pickTile(tuple.value)
  apply.onclick=()=>{pending=false;actions.apply(draftFrom(draft))}
  get('mapping-reset').onclick=()=>{
    draft=draftFrom(context.hardware)
    if(peakMacs(draft)!==defaultMacBudget)resource.value='free'
    syncFields()
    changed()
  }
  for(const name of edits)fields[name].oninput=()=>{
    if(!fields[name].validity.valid){refreshStatus();return}
    draft[name]=fields[name].valueAsNumber
    changed()
  }
  for(const axis of ['height','width'] as const) {
    const input=get<HTMLInputElement>('mapping-'+axis)
    input.oninput=()=>{if(input.validity.valid)actions.resize(axis,input.valueAsNumber)}
  }
  get('mapping-result').onchange=e=>{
    const input=e.target as HTMLSelectElement
    if(input.dataset.tileAxis!==undefined)tails[+input.dataset.tileAxis]=input.value==='tail'
    else if(input.id==='mapping-k-slice')lastLane=input.value==='tail'
    else return
    const label=input.getAttribute('aria-label')
    render()
    const replacement=input.id?document.getElementById(input.id):[...host.querySelectorAll('select')].find(el=>el.getAttribute('aria-label')===label)
    if(replacement===undefined||replacement===null)return
    replacement.focus({preventScroll:true})
  }
  get('mapping-result').onclick=e=>{
    const value=(e.target as HTMLElement).closest<HTMLElement>('[data-mapping-tuple]')?.dataset.mappingTuple
    if(value){resource.value='fixed';pickTile(value)}
  }
  return {
    update(next:Context) {
      context=next
      if(!pending){
        draft=draftFrom(context.hardware)
        if(fixed()){
          alignBudget()
          pending=!same(draft,context.hardware)
        }
        syncFields()
      }
      for(const axis of ['height','width'] as const){
        const input=get<HTMLInputElement>('mapping-'+axis)
        if(input.valueAsNumber!==next.image[axis])input.value=String(next.image[axis])
      }
      render()
    },
    select(id:string) {
      const candidate=id.replace(/^b\d+\./,'')
      if(!keys.includes(candidate))return false
      if(candidate!==key){key=candidate;opSelect.value=key;tails=[false,false,false];lastLane=false}
      if(context)render()
      return true
    }
  }
}

