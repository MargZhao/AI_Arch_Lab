import { esc } from '../../../shared/diagram/viewer.ts'
import { assetRoot,manifest,moduleUrl,sourceMap,sourceUrl } from '../data/catalog.ts'
import { cases,defaultHardware,type CaseId,type ExperimentMetadata,operands,tensorExtent } from '../engine/spec.ts'
import { evaluate } from '../engine/cost.ts'
import { lpf,spatial } from '../engine/mapping.ts'
import { button,matrix,metric,n,pre,shape,strip } from './html.ts'

type Directions=Record<string,number>
interface Access {
  operand:string; level:string; words:Directions; precision:Directions; elements:Directions; periods:Directions
  energy:number; minBw:Directions; maxBw:Directions; replicas:number; readEnergy:number; writeEnergy:number
}
interface Port {level:string;port:string;stall:number;union:number;links:{real:number;allowed:number;period:number;count:number;direction:string;operand:string}[]}
interface NativeResult {
  spatial:string;temporal:Record<string,[string,number][][]>;allocated:Record<string,[string,number][][]>;total:number;energy:number;macs:number
  macEnergy:number;memoryEnergy:number;ideal:number;temporalCycles:number;stall:number;load:number;offload:number;drain:number
  access:Access[];ports:Port[]
}
interface Run {
  id:string;case:CaseId;mode:string;source:'zigzag_real';array:number[];sramBits:number;workloadFormat:string
  result:NativeResult
  candidates:Pick<NativeResult,'spatial'|'temporal'|'total'|'energy'>[]
  inputs:Record<'workload'|'hardware'|'mapping',string>
  native:string
  profileEvents:number
  callEvents:Record<string,string|number|object>[]
}
interface Dataset extends ExperimentMetadata {runs:Run[]}
let loading:Promise<Dataset>|undefined
function load(){
  loading??=fetch(assetRoot+'experiments.json').then(r=>{
    if(!r.ok)throw Error(String(r.status))
    return r.json() as Promise<Dataset>
  }).then(data=>{
    if(data.schema!==1||data.commit!==manifest.commit)throw Error('固定版本不匹配')
    return data
  }).catch(e=>{loading=undefined;throw e})
  return loading
}
const temporalRows=(t:NativeResult['temporal'])=>Object.entries(t).map(([op,levels])=>
  [op,...levels.map(level=>level.map(([dim,v])=>dim+'×'+v).join(' · ')||'∅')])
const asset=(path:string,label:string)=>'<a href="'+assetRoot+esc(path)+'" download>'+esc(label)+' ↓</a>'
const snippet=(id:string)=>{const s=sourceMap.get(id)!;return '<a href="'+sourceUrl(s.path,s.line)+'"><code>'+esc(s.symbol)+'</code> ↗</a>'}

export function mountExperiment(host:HTMLElement,page:string){
  host.innerHTML='<div class="panel-head"><div><h3>Real ZigZag Experiment</h3><p>读取已执行的 ZigZag 3.10.1 CME 与 Python profile。配置调整请使用 Teaching Mode。</p></div></div><div class="zz-result">正在读取实验数据…</div>'
  const content=host.querySelector<HTMLElement>('.zz-result')!
  let data:Dataset,active=false,runIndex=0,file:'workload'|'hardware'|'mapping'='workload',line=0,event=0,target=0,inspect='latency'
  let dead=false,timer:number|undefined,view=page==='start'?'inputs':page==='software'?'calls':page==='dse'?'search':'result'
  const pause=()=>{if(timer!==undefined){window.clearInterval(timer);timer=undefined}}
  const setRun=(i:number)=>{pause();runIndex=i;event=0;target=0;line=0;render()}
  function render(){
    if(!active||dead)return
    const run=data.runs[runIndex]
    const panels=[['result','Cost Inspector'],['inputs','配置文件'],['calls','L3 · 运行记录'],['search','真实候选']]
    content.innerHTML='<div class="toolbar"><label>真实实验 <select data-zz-run>'+data.runs.map((r,i)=>'<option value="'+i+'" '+(runIndex===i?'selected':'')+'>'+esc(cases[r.case].title+' · '+r.id)+'</option>').join('')+'</select></label>'+
      '<span class="zz-origin">zigzag_real</span></div><div class="toolbar zz-tabs">'+panels.map(([id,value])=>'<button type="button" data-zz-action="real-'+id+'" aria-pressed="'+(view===id)+'">'+value+'</button>').join('')+'</div>'+
      (view==='inputs'?inputs(run):view==='calls'?calls(run):view==='search'?candidates(run):result(run))+
      '<details><summary>复现实验与版本元数据</summary>'+
      pre('python -m venv .upstream/zigzag-venv\n# 激活环境后执行\npython -m pip install -c scripts/zigzag/constraints-win-py313.txt "zigzag-dse @ git+https://github.com/KULeuven-MICAS/zigzag.git@'+data.commit+'"\n'+data.command)+
      '<p>Python '+esc(data.python)+' · <code>'+data.commit+'</code> · '+asset('experiments.json','结构化记录')+' · '+asset('run.log','原始日志')+'</p>'+
      matrix(['Dependency','Version'],Object.entries(data.dependencies))+'</details>'+
      (page==='start'?'<details><summary>官方 GEMM Demo · 128×128×128</summary><p>使用上游的 gemm_layer.yaml 与 gemm_l1_l3.yaml。实际 API 输出 <strong>8,704 cycles · 19,860,090.88 pJ</strong>。</p>'+
        pre('python scripts/zigzag/evaluate.py .upstream/zigzag/zigzag/inputs/workload/gemm_layer.yaml .upstream/zigzag/zigzag/inputs/hardware/gemm_l1_l3.yaml .upstream/zigzag/zigzag/inputs/mapping/gemm_l1_l3.yaml')+
        '<p>'+asset('official-gemm/overall_simple.json','原生汇总')+' · '+asset('official-gemm/Layer0_complete.json','官方样例 CME')+'</p></details>':'')
  }
  function inputs(run:Run){
    const text=run.inputs[file],rows=text.trimEnd().split('\n')
    const label=rows[line]?.trim().replace(/^[- ]+/,'').split(':')[0]??''
    const labelNotes:Record<string,[string,string]>={
      'size':['MemoryInstance.size','容量以 bit 比较。共享存储的 operand 共用该容量。'],
      'bandwidth_min':['MemoryPort.bw_min','最小访问粒度，bit/cycle；访问折算先按该粒度向上取整。'],
      'bandwidth_max':['MemoryPort.bw_max','物理端口最大带宽，bit/cycle。'],
      'served_dimensions':['MemoryLevel.served_dimensions','该实例覆盖的物理 array 维，其他轴产生存储副本。'],
      'operand_precision':['LayerNode.operand_precision','不同 operand 的位宽；O 为 partial sum，O_final 为最终输出。'],
      'loop_sizes':['LayerNode.layer_dim_sizes','按 loop_dims 定义循环的整数 extent。'],
      'dimension_relations':['LayerNode.pr_scaling_factors','Conv 输入坐标由输出坐标与 kernel 索引按 stride/dilation 确定。'],
      'spatial_mapping':['LayerNode.spatial_mapping','物理阵列轴分配到一个或多个算法循环 factor。'],
      'memory_operand_links':['MappingAttributes.memory_operand_links','将逻辑层 operands 连接至物理 memory operands。'],
      'equation':['LayerNode.equation','决定张量索引、归约与相关循环。'],
    }
    const ref=labelNotes[label]
    return '<div class="toolbar zz-tabs">'+(['workload','hardware','mapping'] as const).map(s=>'<button type="button" data-zz-action="file-'+s+'" aria-pressed="'+(file===s)+'">'+s+'.yaml</button>').join('')+
      button('下载当前 YAML','download')+(run.workloadFormat==='onnx'?' · '+asset('gemm.onnx','实际输入 ONNX'):'')+'</div>'+
      (run.workloadFormat==='onnx'&&file==='workload'?'<p>左侧为同形状手写方程参考。此轮的真实输入为 ONNX MatMul，通过模型元信息读取精度，报告以 CME 为准。</p>':'')+
      '<div class="zz-source-grid"><div class="zz-yaml">'+rows.map((row,i)=>'<button type="button" data-zz-action="line-'+i+'" aria-pressed="'+(line===i)+'"><span>'+(i+1)+'</span><code>'+esc(row)+'</code></button>').join('')+
      '</div><div><h4>'+esc(ref?.[0]??(file==='workload'?'LayerNode':file==='hardware'?'Accelerator':'SpatialMapping'))+'</h4><p>'+esc(ref?.[1]??'点击左侧关键字段查看单位与内部对象。')+'</p>'+
      (file==='workload'?matrix(['Operand','张量（默认案例）'],operands.map(o=>[o,shape(tensorExtent(cases[run.case],o))])):
        file==='hardware'?'<div class="zz-hw-chain"><div><b>DRAM</b><small>32 bit/cycle / port</small></div><div><b>SRAM</b><small>'+n(run.sramBits)+' bit · 256 bit/cycle / port</small></div><div><b>Array</b><small>'+run.array.join(' × ')+'</small></div></div>':
          pre(run.result.spatial))+'</div></div>'
  }
  function calls(run:Run){
    const events=run.callEvents
    event=Math.min(event,events.length-1)
    const record=events[event]
    const output=record?Object.fromEntries(Object.entries(record).filter(([k])=>!['caller','function','module','event','line','stack'].includes(k))):{}
    const isYield=record?.event==='return/yield'
    return '<p><strong>zigzag_real</strong> · sys.setprofile 筛选函数 call 和 return。Generator 暂停也由 Python 以 return 回调报告。列出 '+events.length+' / '+run.profileEvents+' 条相关事件，包含首次进入和末尾回传。</p>'+
      '<div class="toolbar">'+button('上一步','call-prev')+button(timer?'暂停':'播放', 'call-play')+button('下一步','call-next')+
      '<label>运行步骤 <input type="range" data-zz-event min="0" max="'+Math.max(0,events.length-1)+'" value="'+event+'"></label><code>'+(event+1)+' / '+events.length+'</code></div>'+
      (record?'<div class="zz-temporal"><div><p><strong>'+esc(isYield?'Return / Yield':'事件 '+record.event)+'</strong></p><h4>'+esc(record.caller)+' → '+esc(record.function)+'</h4>'+
        '<p><a href="'+moduleUrl(String(record.module),Number(record.line))+'"><code>'+esc(record.module)+'</code> ↗</a></p><p class="muted">调用者来自 Python frame。输出列只显示此步截取的对象类型或数值，避免把省略字段视为默认值。</p></div>'+
        '<div><h4>Frame 快照</h4>'+pre(JSON.stringify(output,null,2))+
        (Array.isArray(record.stack)?'<h4>Call Stack · outer → inner</h4>'+pre(record.stack.join('\n')):'')+'</div></div>':'')+
      matrix(['步骤','事件','Function'],events.slice(Math.max(0,event-2),event+4).map((a,i)=>[Math.max(0,event-2)+i+1,String(a.event),String(a.function)]))
  }
  function candidates(run:Run){
    const list=run.candidates, chosen=list[target]??list[0]
    return '<p>该运行采集了 '+list.length+' 个实际 CME。外层 API 以 latency 归约；这里按生成顺序显示候选。最优延迟为 '+n(run.result.total)+' cycles。</p>'+
      (chosen?'<label>候选序号 <input type="range" data-zz-candidate min="0" max="'+(list.length-1)+'" value="'+target+'"></label>'+
        '<p>候选 #'+(target+1)+' · '+n(chosen.total)+' cycles · '+n(chosen.energy)+' pJ · '+n(chosen.total*chosen.energy)+' pJ·cycle</p>'+matrix(['Operand','SRAM','DRAM'],temporalRows(chosen.temporal)):'')
  }
  function result(run:Run){
    const r=run.result
    const w=cases[run.case]
    const axes=w.defaults.map((dim,i)=>[{dim,size:run.array[i]}])
    const hw={...defaultHardware,sram:run.sramBits,axes:run.array}
    const s=spatial(w,hw,axes),base=evaluate(w,hw,{axes,order:lpf(s.remaining,6).after,even:run.mode==='even'})
    const components:[string,number][]=[['Onload',r.load],['Temporal',r.temporalCycles],['Stall',r.stall],['Offload',r.offload],['Drain',r.drain]]
    const metrics='<div class="metrics zz-metrics">'+metric('ZigZag cycles',n(r.total),'latency_total2')+metric('动态能耗',n(r.energy)+' pJ',n(r.macEnergy)+' compute + '+n(r.memoryEnergy)+' memory')+
      metric('MACs',n(r.macs),r.spatial)+'</div>'
    let body=''
    if(inspect==='latency'){
      body='<p><strong>derived_visualization</strong> · 下图按原生 CME 成分排列，用于对账。</p>'+strip(components,'CME latency 分解，非逐拍 Trace')+
        pre(n(r.load)+' + '+n(r.temporalCycles)+' + '+n(r.stall)+' + '+n(r.offload)+' + '+n(r.drain)+' = '+n(r.total)+' cycles')+
        '<p>理想满利用 '+n(r.ideal)+' cycles，给定 Mapping 的 temporal 部分 '+n(r.temporalCycles)+' cycles。两者之比 '+n(r.ideal/r.temporalCycles*100)+'%。</p>'+
        '<p>'+snippet('latency')+' · '+snippet('onload')+'</p>'
    }
    if(inspect==='access'||inspect==='energy'){
      body=matrix(['Level','Operand','Read pJ/access','Write pJ/access','Memory pJ','tl / th / fl / fh'],r.access.map(a=>[a.level,a.operand,n(a.readEnergy),n(a.writeEnergy),n(a.energy),
        ['rd_out_to_low','rd_out_to_high','wr_in_by_low','wr_in_by_high'].map(k=>n(a.words[k])).join(' / ')]))+
        '<label>Access 详细推导 <select data-zz-access>'+r.access.map((a,i)=>'<option value="'+i+'" '+(target===i?'selected':'')+'>'+esc(a.level+' / '+a.operand)+'</option>').join('')+'</select></label>'+
        matrix(['Direction','Elements / period','Precision bit','Periods','Min / Max','Replicas','CME 等效访问'],Object.keys(r.access[target]?.words??r.access[0].words).map(k=>{
          const a=r.access[target]??r.access[0]
          return [k,n(a.elements[k]),n(a.precision[k]),n(a.periods[k]),(a.minBw[k]??'—')+' / '+(a.maxBw[k]??'—'),n(a.replicas),n(a.words[k])]
        }))+'<p>'+n(r.macs)+' × 0.04 = '+n(r.macEnergy)+' pJ，Σ（每方向等效访问 × pJ/访问）= '+n(r.memoryEnergy)+' pJ。'+snippet('access')+' · '+snippet('energy')+'</p>'
      const a=r.access[target]??r.access[0]
      const direction=Object.keys(a.words).find(key=>a.elements[key]>0&&a.minBw[key]&&a.maxBw[key])
      if(direction){
        const k=direction,ex=a.elements[k],p=a.precision[k],q=a.periods[k],lo=a.minBw[k],hi=a.maxBw[k],c=a.replicas
        body+=pre(k+' · int(ceil('+ex+' × '+p+' / '+lo+') × '+lo+'/'+hi+' × '+q+' × '+c+') = '+a.words[k])
      }
      if(inspect==='energy'){
        const byLevel=new Map<string,number>()
        for(const row of r.access)byLevel.set(row.level,(byLevel.get(row.level)??0)+row.energy)
        const energy:[string,number][]=[['MAC',r.macEnergy],...byLevel]
        body='<div class="zz-occupancy" role="img" aria-label="真实 CME 动态能耗分解">'+energy.map(([name,value])=>
          '<span style="width:'+value/r.energy*100+'%" title="'+esc(name)+' · '+n(value)+' pJ"></span>').join('')+'</div>'+
          '<p class="zz-key">'+energy.map(([name,value])=>'<span>'+esc(name)+' '+n(value)+' pJ</span>').join('')+'</p>'+body
      }
    }
    if(inspect==='ports'){
      body='<p>各 DTL：Stall/Slack = (actual − allowed) × (period_count − 1)。共享物理端口据更新窗口并集汇总，最终取最大值。</p>'+
        matrix(['Memory Port','Stream','Real / Allowed cycles','Period · Count','单链 Stall/Slack','Port Union / Stall'],r.ports.flatMap(p=>p.links.map(l=>[p.level+' / '+p.port,l.operand+' '+l.direction,
          n(l.real)+' / '+n(l.allowed),n(l.period)+' · '+n(l.count),n((l.real-l.allowed)*(l.count-1)),n(p.union)+' / '+n(p.stall)])))+
        '<p>'+snippet('portcost')+' · '+snippet('allowed')+' · '+snippet('realcycles')+'</p>'
    }
    const paired=data.runs.filter(e=>e.id.startsWith('fixed-'))
    const compare=page==='memory'&&paired.length===2?'<details open><summary>同一排序的实测 Even / Uneven</summary>'+
      matrix(['策略','I / W / O 的 SRAM allocator 前缀长度','CME cycles','CME pJ'],paired.map(e=>[e.mode,
        operands.map(o=>e.result.allocated[o][0].length).join(' / '),n(e.result.total),n(e.result.energy)]))+
      '<p>384 bit、2×2×2、固定 M2 → N2 → K2 → K2。真实分配不同，两个 CME 的完整周期与能耗恰好相同。Teaching Mode 用名义 tile 的片外流量计算，结果可在相同输入下分开比较。</p></details>':''
    return metrics+'<div class="toolbar zz-tabs">'+[['latency','Latency'],['access','访问量'],['ports','端口更新窗'],['energy','Energy']].map(([id,t])=>
      '<button type="button" data-zz-action="inspect-'+id+'" aria-pressed="'+(inspect===id)+'">'+t+'</button>').join('')+'</div>'+body+
      '<details><summary>Hand · Teaching · Real 对照</summary>'+
      matrix(['来源','MACs','Compute cycles','总延迟','动态能量'],[
        ['手算',n(s.macs),n(s.cycles),'—','—'],['teaching_analytical',n(s.macs),n(s.cycles),base?n(base.total):'不合法',base?n(base.energy):'—'],
        ['zigzag_real',n(r.macs),n(r.temporalCycles),n(r.total),n(r.energy)]
      ])+'<p>教学模型选同形状与阵列的默认 ordering，片外流量按名义 tile 计，以串行读/算/写相加。真实搜索选择 temporal mapping，且区分每个物理端口的时窗、访问粒度、重叠和首尾搬运。ONNX 案例的精度由 parser 推导，可能与手写 YAML 不同。</p></details>'+
      '<details><summary>获胜 Temporal Mapping 与原生输出</summary><p>'+esc(r.spatial)+' · '+asset(run.native,'原生 CME JSON')+'</p>'+
      '<h4>原始 allocator 前缀</h4>'+matrix(['Operand','SRAM','DRAM'],temporalRows(r.allocated))+
      '<h4>Stationary merge 后</h4>'+matrix(['Operand','SRAM','DRAM'],temporalRows(r.temporal))+
      '<p class="muted">CME 显示经 innermost stationary merge 后的层级列表。Even 约束发生在 allocator 的前缀选择阶段，stationary merge 后的列表可以不同。</p></details>'+compare
  }
  host.oninput=e=>{
    const field=e.target as HTMLInputElement
    if(field.hasAttribute('data-zz-run'))setRun(+field.value)
    if(field.hasAttribute('data-zz-access')){target=+field.value;render()}
  }
  host.onchange=e=>{
    const field=e.target as HTMLInputElement
    if(field.hasAttribute('data-zz-event')){pause();event=+field.value;render()}
    if(field.hasAttribute('data-zz-candidate')){target=+field.value;render()}
  }
  host.onclick=e=>{
    const action=(e.target as Element).closest<HTMLElement>('[data-zz-action]')?.dataset.zzAction
    if(!action||!active)return
    if(action.startsWith('real-')){pause();view=action.slice(5);target=0}
    if(action.startsWith('inspect-')){inspect=action.slice(8);target=0}
    if(action.startsWith('file-')){file=action.slice(5) as typeof file;line=0}
    if(action.startsWith('line-')){
      const scroll=content.querySelector('.zz-yaml')?.scrollTop??0
      line=+action.slice(5);render()
      const panel=content.querySelector('.zz-yaml')
      if(panel)panel.scrollTop=scroll
      return
    }
    if(action==='download'){
      const href=URL.createObjectURL(new Blob([data.runs[runIndex].inputs[file]],{type:'text/yaml'}))
      const a=document.createElement('a');a.href=href;a.download=file+'.yaml';a.click()
      window.setTimeout(()=>URL.revokeObjectURL(href),1000)
      return
    }
    const last=data.runs[runIndex].callEvents.length-1
    if(action==='call-prev'){pause();event=Math.max(0,event-1)}
    if(action==='call-next'){pause();event=Math.min(last,event+1)}
    if(action==='call-play'){
      if(timer!==undefined)pause()
      else{
        if(event===last)event=0
        timer=window.setInterval(()=>{
          if(event>=last)pause()
          else event++
          render()
        },480)
      }
    }
    render()
  }
  load().then(value=>{data=value;active=true;render()}).catch(error=>{
    if(!dead)content.textContent='无法读取真实实验记录。请检查静态部署资源。'+error.message
  })
  return ()=>{dead=true;pause()}
}
