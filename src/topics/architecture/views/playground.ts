import { esc } from '../../../shared/diagram/viewer.ts'
import { math } from '../../../shared/math/render.ts'
import { defaultHardware,cases,hardwareConfig,type CaseId,type HardwareSpec,type LoopFactor,type MappingSpec,type WorkloadSpec,operands,product,relevance,tensorExtent } from '../engine/spec.ts'
import { lpf,peAssignments,primeFactors,spatial,temporalCoordinate } from '../engine/mapping.ts'
import { evaluate,search,simulateTick,type Candidate,type EvaluationResult,type Objective } from '../engine/cost.ts'
import { button,matrix,metric,n,pre,shape,strip } from './html.ts'

const keys=Object.keys(cases) as CaseId[]
const tags=(items:LoopFactor[])=>items.map(f=>f.dim+'×'+f.size).join(' · ')||'∅'
const input=(key:string,label:string,value:number,min:number,max:number,step=1)=>'<label>'+esc(label)+'<input type="number" required name="'+key+'" min="'+min+'" max="'+max+'" step="'+step+'" value="'+value+'"></label>'
const choice=(name:string,label:string,vals:[string,string][],active:string)=>'<label>'+esc(label)+'<select name="'+name+'">'+vals.map(([value,text])=>'<option value="'+esc(value)+'" '+(value===active?'selected':'')+'>'+esc(text)+'</option>').join('')+'</select></label>'
const check=(name:string,label:string,value:boolean)=>'<label class="zz-check"><input type="checkbox" name="'+name+'" '+(value?'checked':'')+'> '+esc(label)+'</label>'
const baseMode=(page:string)=>['workload','hardware','spatial','temporal','memory','cost','dse','cases'].includes(page)?page:'cases'

export function mountPlayground(host:HTMLElement,page:string){
  const mode=baseMode(page)
  let w=structuredClone(cases.gemm),hw=structuredClone(defaultHardware)
  let axes:LoopFactor[][]=[]
  let order:LoopFactor[]=[]
  let limit=7,even=false,step=0,pePage=0,focus=0,view='relevance',scenario=0
  let objective:Objective='latency'
  let sweep=true
  let timer:number|undefined
  let initialSignature=''
  let detailId=0
  let options:Candidate[]=[]
  const configure=()=>w.defaults.map((dim,i)=>[{dim,size:hw.axes[i]}])
  axes=configure()
  const reset=(id:CaseId)=>{
    stop();w=structuredClone(cases[id]);hw=structuredClone(defaultHardware)
    if(id==='conv')hw.sram=4096
    if(id==='qk')hw.sram=1024
    if(id==='gemm'&&mode==='dse')hw.sram=384
    axes=configure();limit=7;even=false;step=0;pePage=0;focus=0;view='relevance';scenario=0;detailId=0;initialSignature=''
    renderForm();update()
  }
  host.innerHTML='<div class="panel-head"><div><h3>共享映射工作台</h3><p>Teaching engine · 参数在本节即时生效。Target SRAM 两级简化模型。</p></div></div>'+
    '<form class="zz-lab-form"></form><div class="zz-invalid" role="status"></div><div class="zz-result" aria-live="off"></div>'
  const form=host.querySelector('form')!,res=host.querySelector<HTMLElement>('.zz-result')!,err=host.querySelector<HTMLElement>('.zz-invalid')!
  form.onsubmit=e=>e.preventDefault()

  function renderForm(){
    const axisControls=axes.map((axis,i)=>'<fieldset><legend>D'+(i+1)+'</legend>'+
      input('axis'+i,'物理 PEs',hw.axes[i],1,16)+axis.map((part,j)=>choice('loop'+i+j,j?'第二 Loop':'Loop',
        [['','无映射'],...Object.keys(w.extents).map(d=>[d,d] as [string,string])],part.dim)+
        input('f'+i+j,'Spatial factor',part.size,1,16)).join('')+
      (axis.length<2?button('＋混合 Loop','mix-'+i):button('移除第二 Loop','unmix-'+i))+
      check('served'+i,'SRAM served',hw.served[i])+'</fieldset>').join('')
    form.innerHTML='<div class="toolbar">'+choice('case','案例',keys.map(k=>[k,cases[k].title]),w.id)+button('恢复默认','reset')+button('16×16×4 阵列','wide')+'</div>'+
      '<details '+(['workload','cases'].includes(mode)?'open':'')+'><summary>Workload Shape</summary><div class="form-strip">'+
      Object.entries(w.extents).map(([d,x])=>input('extent'+d,d,x,1,64)).join('')+
      Object.entries(w.indexRelations).map(([d,r])=>input('stride'+d,'Stride '+d,r[1],1,4)+input('dil'+d,'Dilation '+d,r[3],1,4)).join('')+'</div></details>'+
      '<details '+(['hardware','spatial'].includes(mode)?'open':'')+'><summary>Spatial Array 与 Mapping</summary><div class="zz-axis">'+axisControls+'</div></details>'+
      '<details '+(['hardware','memory','cost','dse'].includes(mode)?'open':'')+'><summary>Memory、Precision 与 Temporal Search</summary><div class="form-strip">'+
      input('sram','SRAM · bit',hw.sram,16,65536)+input('read','Read · bit/cycle/port',hw.read,1,2048)+input('write','Write · bit/cycle/port',hw.write,1,2048)+
      input('readPorts','Read ports',hw.readPorts,0,8)+input('writePorts','Write ports',hw.writePorts,0,8)+input('rwPorts','Read-write ports',hw.rwPorts,0,8)+
      input('macEnergy','MAC · pJ',hw.macEnergy,0,1000,.01)+input('readEnergy','Read · pJ / 8 bit',hw.readEnergy,0,1000,.01)+input('writeEnergy','Write · pJ / 8 bit',hw.writeEnergy,0,1000,.01)+
      Object.entries(hw.bits).map(([key,value])=>input('p'+key,key+' · bit',value,1,64)).join('')+
      input('limit','LPF limit',limit,1,10)+check('shared','共享 SRAM',hw.shared)+check('double','双缓冲 ×2 容量',hw.pingPong)+check('even','Even Mapping',even)+'</div></details>'
  }
  function readForm(){
    if(!form.checkValidity()){err.textContent='请输入范围内的有效数值。';return false}
    const numeric=(key:string)=>Number((form.elements.namedItem(key) as HTMLInputElement).value)
    const checked=(key:string)=>(form.elements.namedItem(key) as HTMLInputElement).checked
    const picked=(key:string)=>(form.elements.namedItem(key) as HTMLSelectElement).value
    const readPorts=numeric('readPorts'),writePorts=numeric('writePorts'),rwPorts=numeric('rwPorts')
    if(readPorts+rwPorts===0||writePorts+rwPorts===0){err.textContent='至少需要可读与可写的端口。';return false}
    err.textContent=''
    for(const d of Object.keys(w.extents))w.extents[d]=numeric('extent'+d)
    for(const [d,r] of Object.entries(w.indexRelations))w.indexRelations[d]=[r[0],numeric('stride'+d),r[2],numeric('dil'+d)]
    const bits={I:numeric('pI'),W:numeric('pW'),O:numeric('pO'),OFinal:numeric('pOFinal')}
    hw={axes:[0,1,2].map(i=>numeric('axis'+i)),served:[0,1,2].map(i=>checked('served'+i)),sram:numeric('sram'),read:numeric('read'),write:numeric('write'),
      readPorts,writePorts,rwPorts,bits,shared:checked('shared'),pingPong:checked('double'),macEnergy:numeric('macEnergy'),readEnergy:numeric('readEnergy'),writeEnergy:numeric('writeEnergy')}
    axes=axes.map((axis,i)=>axis.map((_,j)=>({dim:picked('loop'+i+j),size:numeric('f'+i+j)})))
    limit=numeric('limit');even=checked('even')
    return true
  }

  const tabs=()=>'<div class="toolbar zz-tabs">'+(['Tensor','Equation','Loop','Relevance'].map(t=>'<button type="button" data-zz-action="view-'+t.toLowerCase()+'" aria-pressed="'+(t.toLowerCase()===view)+'">'+t+'</button>').join(''))+'</div>'
  function workload(){
    const row=operands.map(op=>[op,shape(w.tensorDims[op]),shape(tensorExtent(w,op)),hw.bits[op]+' bit'])
    if(view==='tensor')return tabs()+matrix(['Operand','Symbolic Shape','Numeric Shape','Precision'],row)
    if(view==='equation')return tabs()+pre(w.equation+'\n'+Object.entries(w.indexRelations).map(([d,[a,s,b,t]])=>d+' = '+a+' × '+s+' + '+b+' × '+t).join('\n'))+
      (w.id==='conv'?convFigure(w):'')
    if(view==='loop')return tabs()+pre(Object.entries(w.extents).map(([d,x],i)=>'  '.repeat(i)+'for '+d.toLowerCase()+' in range('+x+') :').join('\n')+'\n'+'  '.repeat(Object.keys(w.extents).length)+w.equation)
    return tabs()+matrix(['Operand',...Object.keys(w.extents)],operands.map(o=>[o,...Object.keys(w.extents).map(d=>relevance(w,o,d))]))+
      '<p class="muted">R 影响索引 · IR 可复用 · PR 由仿射索引联合决定。可切换 Tensor 查看数值形状。</p>'+(w.id==='conv'?convFigure(w):'')
  }
  function hardware(){
    const copies=product(hw.axes.filter((_,i)=>!hw.served[i]))
    const boxes:[string,string][]=[['DRAM','外层存储（教学假设容量充足）'],['SRAM',n(hw.sram)+' bit / '+copies+' 份 · '+(hw.shared?'I/W/O 共享':'三类 operand 分区')],['MAC Array',hw.axes.join(' × ')+' · '+n(product(hw.axes))+' MAC/cycle']]
    return '<div class="zz-hw-chain">'+boxes.map(([a,b])=>'<div><b>'+a+'</b><small>'+esc(b)+'</small></div>').join('')+'</div>'+
      '<details><summary>原生字段配置预览（JSON 兼容 YAML）</summary>'+pre(JSON.stringify(hardwareConfig(hw),null,2))+
      button('下载生成的 hardware.yaml','download-hw')+
      '<p class="muted">导出按实际 operand 方向分配端口。ZigZag 按等效端口访问计能耗，教学模型按 8 bit 计能耗。O / O_final 精度写在 workload 配置。</p></details>'
  }
  function spatialView(info:ReturnType<typeof spatial>){
    const assignments=peAssignments(w,info,hw,order,step,pePage)
    return '<div class="metrics zz-metrics">'+metric('MACs',n(info.macs),Object.values(w.extents).join(' × '))+
      metric('理想计算',n(info.cycles)+' cycles','∏ ⌈extent / unroll⌉')+metric('阵列利用率',n(info.utilization*100)+'%','MAC / (cycles × '+n(info.peak)+')')+'</div>'+
      matrix(['Physical axis','实际 Loop Factor','物理容量'],info.effective.map((x,i)=>['D'+(i+1),tags(x),hw.axes[i]]))+
      '<div class="toolbar">'+button('前 32 PE','pe-prev')+button('后 32 PE','pe-next')+
      '<span>PE '+pePage*32+'–'+(pePage*32+assignments.length-1)+' · 当前 Tile '+step+'</span></div><div class="zz-pes">'+
      assignments.map(a=>'<div title="'+esc(a.idle?'超出 tile 或物理空槽':'I '+shape(a.i)+' × W '+shape(a.w)+' → O '+shape(a.o))+'" class="'+(a.idle?'idle':'')+'"><strong>PE '+a.pe+'</strong><small>'+
      (a.idle?'Idle':shape(Object.values(a.index)))+'</small></div>').join('')+'</div>'+
      '<details><summary>广播、归约和每个 PE 的索引</summary><p>相同 I/W 索引可由同一源广播；相同 O 索引的 PE 贡献给同一 partial sum。坐标顺序与 Loop Extent 相同。</p>'+
      matrix(['PE','I','W','O'],assignments.filter(a=>!a.idle).map(a=>[a.pe,shape(a.i),shape(a.w),shape(a.o)]))+'</details>'
  }
  function temporalView(info:ReturnType<typeof spatial>){
    const prime=lpf(info.remaining,limit)
    const coord=temporalCoordinate(order,step)
    const loc=order.map((f,i)=>'<button type="button" data-zz-action="token-'+i+'" aria-pressed="'+(i===focus)+'">'+esc(f.dim)+'×'+f.size+'</button>').join('')
    return '<div class="zz-temporal"><div><h4>LPF 生成</h4><p><code>'+esc(tags(prime.before))+' → '+esc(tags(prime.after))+'</code></p><p>约束后 '+prime.count.toString()+' 个唯一排列。当前 limit '+prime.budget+'。<br>计数公式 ℓ! / ∏ multiplicity!。</p></div>'+
      '<div><h4>当前顺序 · inner → outer</h4><div class="toolbar zz-tabs">'+loc+'</div><div class="toolbar">'+button('向内移动','in')+button('向外移动','out')+
      button('拆分因子','split')+button('合并相邻同维','merge')+'</div></div></div>'+
      '<div class="toolbar">'+button('上一步','previous')+button(timer?'暂停':'播放','play')+button('下一步','next')+'<label>Temporal tick <input type="range" data-zz-step min="0" max="'+Math.max(0,info.cycles-1)+'" value="'+step+'"></label><code>'+step+' / '+(info.cycles-1)+'</code></div>'+
      '<div><h4>Nested loop</h4>'+pre(order.length?[...[...order].reverse().map((f,i)=>'  '.repeat(i)+'for '+f.dim.toLowerCase()+'_'+i+' in range('+f.size+'):'),'  '.repeat(order.length)+'compute_spatial_tile()'].join('\n'):'compute_spatial_tile()')+'</div>'+
      '<div><h4>当前位置</h4><p><code>'+esc(Object.keys(w.extents).map(d=>d+'='+((coord[d]??0)*info.factors[d])).join(' · '))+'</code></p><p class="muted">上式为 tile 起始坐标。改变 inner loop 可观察相邻 tick 中哪些 tensor 索引保持不变。</p></div></div>'
  }
  function memory(result:EvaluationResult|null,map:MappingSpec){
    const a=evaluate(w,hw,{...map,even:true}),b=evaluate(w,hw,{...map,even:false})
    const summary=(r:EvaluationResult|null)=>r?[r.allocation.map(x=>x.operand+':'+x.prefix).join(', '),n(r.totalBits),n(r.allocation.reduce((s,x)=>s+x.reads+x.writes,0)),n(r.total)]:['容量不足','—','—','—']
    return '<div class="toolbar">'+button('载入可复现 Even / Uneven 示例','compare-memory')+'</div>'+
      (result?'<p>物理 SRAM 可用 '+n(result.perBankBits)+' bit / bank。当前选择总驻留 '+n(result.totalBits)+' / '+n(hw.sram)+' bit。</p>'+
      matrix(['Operand','SRAM 前缀','SRAM Tile','bit/element','bit/bank','DRAM 余留循环','Refill 组数 / bank','上层读 bit','上层写 bit'],
        result.allocation.map(a=>[a.operand,tags(order.slice(0,a.prefix)),shape(a.shape),a.precision,n(a.bits),a.remaining||'∅',n(a.refills),n(a.reads),n(a.writes)]))+
      '<div class="zz-occupancy">'+result.allocation.map(a=>'<span style="width:'+a.bits/result.perBankBits*100+'%" title="'+a.operand+' '+a.bits+' bit">'+a.operand+'</span>').join('')+'</div>'+
      '<p class="muted">Refill 组数为外层循环因子的积，每组可重用前缀内的 tile。图表使用有边界的静态片段，教学流量按名义 tile 重复计入，非整除边界可能高估。</p>':'<p class="field-error">当前空间 tile 无法装入配置的 SRAM。</p>')+
      matrix(['策略','各 operand 前缀长度','驻留 bit','片外 bit','教学 cycles'],[['Even',...summary(a)],['Uneven',...summary(b)]])
  }
  function cost(result:EvaluationResult|null){
    if(!result)return '<p class="field-error">需要合法 allocation 才能计算代价。</p>'
    return '<p><strong>teaching_simulation</strong> · 串行读 / 计算 / 写的聚合时间条。cycles 与 SRAM 之上的传输 bit 对应。</p>'+
      strip([['读',result.readCycles],['计算',result.timing.cycles],['写',result.writeCycles]],'教学串行执行时间条')+
      '<div class="metrics zz-metrics">'+metric('总延迟',n(result.total)+' cycles','读 + 理想计算 + 写')+
      metric('总能量',n(result.energy)+' pJ',n(result.memoryEnergy)+' pJ 数据移动')+metric('EDP',n(result.edp)+' pJ·cycle')+'</div>'+
      '<details><summary>计算式、输入和代入值</summary>'+pre(
      'Read  = ceil('+result.allocation.reduce((s,o)=>s+o.reads,0)+' / ('+hw.read+' × '+(hw.readPorts+hw.rwPorts)+')) = '+result.readCycles+' cycles\n'+
      'Write = ceil('+result.allocation.reduce((s,o)=>s+o.writes,0)+' / ('+hw.write+' × '+(hw.writePorts+hw.rwPorts)+')) = '+result.writeCycles+' cycles\n'+
      'MAC energy = '+result.timing.macs+' × '+hw.macEnergy+' pJ\n'+
      'Memory energy = ceil(read bits / 8) × '+hw.readEnergy+' + ceil(write bits / 8) × '+hw.writeEnergy+' = '+n(result.memoryEnergy)+' pJ')+'</details>'
  }
  function candidateView(map:MappingSpec){
    const found=search(w,hw,map,limit,objective,sweep)
    options=found.candidates
    const entries=options, top=entries[0]
    if(!entries.some(c=>c.id===detailId))detailId=top?.id??0
    const current=entries.find(c=>c.id===detailId)
    const minX=Math.min(...entries.map(c=>c.result.total)),maxX=Math.max(...entries.map(c=>c.result.total))
    const minY=Math.min(...entries.map(c=>c.result.energy)),maxY=Math.max(...entries.map(c=>c.result.energy))
    const x=(c:Candidate)=>70+(c.result.total-minX)/(maxX-minX||1)*430
    const y=(c:Candidate)=>178-(c.result.energy-minY)/(maxY-minY||1)*135
    return '<div class="toolbar">'+choice('objective','目标',[['latency','Latency'],['energy','Energy'],['EDP','EDP']],objective)+
      check('sweep','试验空间轴轮换与半幅映射',sweep)+'</div><p>LPF 理论排列 '+found.total.toString()+'，抽样 '+found.sampled+'，合法 '+options.length+'，因 SRAM 拒绝 '+found.rejected+'。每种空间映射最多检查 72 个排列。</p>'+
      (top?'<svg class="zz-scatter" viewBox="0 0 550 225" role="group" aria-label="教学能耗延迟散点图"><path d="M70 29V178H503"/><text x="480" y="217">cycles</text><text x="21" y="35">pJ</text>'+
        '<text x="59" y="181" text-anchor="end">'+n(minY)+'</text><text x="59" y="47" text-anchor="end">'+n(maxY)+'</text><text x="70" y="199">'+n(minX)+'</text><text x="500" y="199" text-anchor="end">'+n(maxX)+'</text>'+
        '<polyline class="frontier" points="'+found.frontier.map(c=>x(c)+','+y(c)).join(' ')+'"/>'+
        [...entries].reverse().map(c=>'<circle class="'+(c.id===detailId?'selected':'')+'" data-zz-action="candidate-'+c.id+'" role="button" tabindex="0" aria-label="候选 '+c.id+'" cx="'+x(c)+'" cy="'+y(c)+'" r="'+(c.id===detailId?6:4)+'"><title>'+c.result.total+' cycles / '+n(c.result.energy)+' pJ</title></circle>').join('')+
        '</svg><p class="muted">Pareto 连线来自网页对教学候选的后处理。目标赢家 #'+top.id+'。</p>'+
        choice('candidate','检查候选',entries.map(c=>[String(c.id),'#'+c.id+' · '+c.result.total+' cycles · '+n(c.result.energy)+' pJ']),String(detailId))+
        (current?'<div class="cnn-formula"><code>'+esc(current.mapping.axes.map(tags).join(' / '))+'</code><code>'+esc(tags(current.mapping.order))+
          '</code><p>Energy '+n(current.result.energy)+' pJ · Latency '+n(current.result.total)+' cycles · EDP '+n(current.result.edp)+'</p></div>':'')+
        '<details><summary>全部合法候选与 Cost</summary>'+matrix(['#','Spatial D1/D2/D3','Loop Order','cycles','pJ','pJ·cycle'],entries.map(c=>
          [c.id,c.mapping.axes.map(tags).join(' / '),tags(c.mapping.order),n(c.result.total),n(c.result.energy),n(c.result.edp)]))+'</details>':
        '<p class="field-error">当前搜索范围内没有合法的候选。可提高 SRAM 或减少 spatial factor。</p>')
  }
  function boxAtTick(result:EvaluationResult|null){
    if(!result)return ''
    const tick=simulateTick(w,hw,order,result,step)
    return matrix(['SRAM Tensor','在当前 tick 的访问状态','驻留直到 tick','同一 Tile 的名义复用 ticks'],
      result.allocation.map(a=>{
        const length=product(order.slice(0,a.prefix).map(f=>f.size))
        const position=step%length
        const action=a.operand==='O'?(position===0?'初始化 / 重取部分和':position===length-1?'提交结果到上层':'保留累加'):
          (position===0?'从上层 refill':'复用 SRAM Tile')
        return [a.operand,action,Math.min(result.timing.cycles-1,step-position+length-1),length]
      }))+'<details><summary>教学 Trace · 当前 Spatial Tile '+step+'</summary>'+
      '<p><code>'+tick.source+'</code> · 周期从该 Tile 的第一个事件重新计时。逐传输向上取整；整层教学统计则在汇总传输后取整。</p>'+
      strip(tick.events.map(e=>[e.label,e.end-e.start]),'当前 Tile 的教学 Trace')+
      matrix(['资源','事件','bit','开始 cycle','结束 cycle'],tick.events.map(e=>[e.lane,e.label,n(e.bits),e.start,e.end]))+'</details>'
  }
  const caseStages=['Workload / Parsing','Hardware Construction','Spatial Mapping','Temporal Mapping / LOMA','Memory Allocation','Cost Evaluation','Best Mapping']
  function update(){
    const cleanAxes=axes.map(axis=>axis.filter(p=>p.dim))
    const info=spatial(w,hw,cleanAxes)
    const current=JSON.stringify(info.remaining)+'/'+limit
    if(current!==initialSignature){
      order=lpf(info.remaining,limit).after
      initialSignature=current
      step=0;focus=0
    }
    const map={axes:cleanAxes,order,even}
    step=Math.max(0,Math.min(step,info.cycles-1))
    pePage=Math.max(0,Math.min(pePage,Math.ceil(info.peak/32)-1))
    const result=evaluate(w,hw,map)
    if(mode==='workload')res.innerHTML=workload()
    else if(mode==='hardware')res.innerHTML=hardware()+memory(result,map)
    else if(mode==='spatial')res.innerHTML=spatialView(info)+temporalView(info)
    else if(mode==='temporal')res.innerHTML=temporalView(info)+boxAtTick(result)+spatialView(info)+memory(result,map)+(result?strip([['读',result.readCycles],['计算',result.timing.cycles],['写',result.writeCycles]],'教学执行条'):'')
    else if(mode==='memory')res.innerHTML=memory(result,map)+temporalView(info)+boxAtTick(result)
    else if(mode==='cost')res.innerHTML=cost(result)+memory(result,map)
    else if(mode==='dse')res.innerHTML=candidateView(map)
    else {
      const chosen=[()=>workload(),()=>hardware(),()=>spatialView(info),()=>temporalView(info)+boxAtTick(result),
        ()=>memory(result,map),()=>cost(result),()=>candidateView(map)]
      res.innerHTML='<div class="toolbar">'+choice('stage','End-to-End Stage',caseStages.map((s,i)=>[String(i),s]),String(scenario))+
        button('上一个 Stage','stage-back')+button('下一个 Stage','stage-next')+'</div>'+
        '<p class="muted">教学流程导航。真实 Stage 的嵌套、候选与回传参见 Experiment View。</p>'+chosen[scenario]()
    }
    const stepInput=res.querySelector<HTMLInputElement>('[data-zz-step]')
    if(stepInput)stepInput.onchange=()=>{step=+stepInput.value;update()}
  }
  function stop(){if(timer!==undefined){window.clearInterval(timer);timer=undefined}}
  function action(key:string){
    if(key==='reset'){reset(w.id);return}
    if(key==='download-hw'){
      const href=URL.createObjectURL(new Blob([JSON.stringify(hardwareConfig(hw),null,2)],{type:'text/yaml'}))
      const a=document.createElement('a');a.href=href;a.download='hardware.yaml';a.click()
      window.setTimeout(()=>URL.revokeObjectURL(href),1000)
      return
    }
    if(key==='compare-memory'){
      reset('gemm');hw.sram=384;renderForm()
    }
    if(key==='wide'){hw.axes=[16,16,4];axes=configure();renderForm()}
    if(key.startsWith('mix-')){
      const d=+key.slice(4)
      axes[d].push({dim:w.defaults[(d+1)%3],size:2})
      axes[d][0].size=Math.max(1,Math.floor(hw.axes[d]/2))
      renderForm()
    }
    if(key.startsWith('unmix-')){axes[+key.slice(6)].pop();renderForm()}
    if(key.startsWith('view-'))view=key.slice(5)
    if(key.startsWith('token-'))focus=+key.slice(6)
    if(key.startsWith('candidate-'))detailId=+key.slice(10)
    if(key==='stage-next')scenario=Math.min(6,scenario+1)
    if(key==='stage-back')scenario=Math.max(0,scenario-1)
    if(key==='pe-prev')pePage--
    if(key==='pe-next')pePage++
    if(key==='previous')step--
    if(key==='next')step++
    if(key==='play'){
      if(timer!==undefined)stop()
      else{
        if(step>=spatial(w,hw,axes.map(a=>a.filter(p=>p.dim))).cycles-1)step=0
        timer=window.setInterval(()=>{
          const end=spatial(w,hw,axes.map(a=>a.filter(p=>p.dim))).cycles-1
          if(step>=end)stop()
          else step++
          update()
        },350)
      }
    }
    if(key==='in'&&focus>0){[order[focus],order[focus-1]]=[order[focus-1],order[focus]];focus--}
    if(key==='out'&&focus<order.length-1){[order[focus],order[focus+1]]=[order[focus+1],order[focus]];focus++}
    if(key==='split'&&order[focus]){
      const {dim,size}=order[focus],p=primeFactors(size)
      if(p.length>1)order.splice(focus,1,{dim,size:p[0]},{dim,size:size/p[0]})
    }
    if(key==='merge'&&order[focus]&&order[focus+1]?.dim===order[focus].dim){
      order.splice(focus,2,{dim:order[focus].dim,size:order[focus].size*order[focus+1].size})
    }
    update()
  }
  host.onclick=e=>{
    const target=(e.target as Element).closest<HTMLElement>('[data-zz-action]')
    if(target)action(target.dataset.zzAction!)
  }
  host.onkeydown=e=>{
    const target=(e.target as Element).closest<HTMLElement>('circle[data-zz-action]')
    if(target&&(e.key==='Enter'||e.key===' ')){e.preventDefault();action(target.dataset.zzAction!)}
  }
  form.oninput=e=>{
    const target=e.target as HTMLInputElement
    if(target.name==='case'){reset(target.value as CaseId);return}
    if(readForm()){stop();update()}
  }
  res.onchange=e=>{
    const target=e.target as HTMLSelectElement
    if(target.name==='stage'){stop();scenario=+target.value}
    else if(target.name==='objective')objective=target.value as Objective
    else if(target.name==='candidate')detailId=+target.value
    else if(target.name==='sweep')sweep=(e.target as HTMLInputElement).checked
    else return
    update()
  }
  reset('gemm')
  return stop
}

function convFigure(work:WorkloadSpec){
  const dims=work.indexRelations.IX,d=dims[3],stride=dims[1]
  const width=Math.max(stride+(work.extents.FX-1)*d+1,1)
  const count=Math.min(width,32)
  const cells=Array.from({length:count},(_,i)=>{
    const inA=i%d===0&&i/d<work.extents.FX
    const inB=i>=stride&&(i-stride)%d===0&&(i-stride)/d<work.extents.FX
    return '<span class="'+(inA&&inB?'both':inA?'a':inB?'b':'')+'">'+i+'</span>'
  }).join('')
  return '<figure class="zz-pr"><figcaption>Input X 轴 · 两个相邻输出窗口。共同采样位置高亮为深色。显示前 '+count+' 个位置。</figcaption><div>'+cells+'</div></figure>'+
    '<p>'+math(String.raw`i_x=o_x\times s_x+f_x\times d_x`)+'，本例 s='+stride+'，d='+d+'。</p>'
}
