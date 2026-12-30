import { esc } from '../diagram/viewer.ts'
import { number } from '../components/inspector.ts'
import { centerInPanel } from '../components/panel-scroll.ts'
import { shape,type OperatorSpec,type Resource,type TensorSpec } from '../tensor/types.ts'
import { resourceLanes,usesResource,traceJson,type HardwareConfig,type Schedule,type TraceEvent } from './schedule.ts'
const units=['cycle','ns','μs'] as const
export class Timeline {
  private zoom=1
  private unit:typeof units[number]='cycle'
  private cursor=0
  private timer:number|undefined
  private selected=''
  private related:string[]=[]
  private boundaries:number[]=[]
  private trace!:Schedule
  private operators:OperatorSpec[]=[]
  private external:TensorSpec[]=[]
  private hw!:HardwareConfig
  private lookup=new Map<string,OperatorSpec>()
  constructor(private host:HTMLElement,private onSelect:(id:string,reveal:boolean)=>void,private extraLanes:Resource[]=[]) {}
  set(trace:Schedule,operators:OperatorSpec[],external:TensorSpec[],hw:HardwareConfig) {
    this.pause()
    this.trace=trace; this.operators=operators; this.external=external; this.hw=hw
    this.lookup=new Map(operators.map(op=>[op.id,op]))
    this.cursor=0
    this.boundaries=[...new Set([0,...trace.events.flatMap(e=>[e.start_cycle,e.end_cycle])])].sort((a,b)=>a-b)
    this.render()
  }
  select(id:string,related:string[]=[],reveal=false) {
    this.selected=id
    this.related=related
    let target:HTMLElement|undefined
    for(const bar of this.host.querySelectorAll<HTMLElement>('[data-event]')){
      const key=bar.dataset.event!
      const match=key===id||related.includes(key)
      bar.classList.toggle('selected',match)
      bar.setAttribute('aria-pressed',String(match))
      if(key===id||(match&&!target))target=bar
    }
    this.host.classList.toggle('has-event-selection',!!target)
    const viewport=this.host.querySelector<HTMLElement>('.time-scroll')
    const instant=this.host.querySelector<HTMLElement>('.layout-cursor')
    const layoutEvent=this.trace.events.find(event=>event.operator_id===id&&!event.assigned_resource)
    if(instant){
      instant.hidden=!layoutEvent
      if(layoutEvent)instant.style.left=layoutEvent.start_cycle/(this.trace.total||1)*100+'%'
    }
    if(target&&viewport&&reveal){
      const layout=target.closest('details')
      viewport.classList.add('has-center-gutters')
      if(layout){
        layout.open=true
        centerInPanel(layout.querySelector<HTMLElement>('.layout-event-list')!,target,'y')
        if(instant)centerInPanel(viewport,instant,'x')
      } else centerInPanel(viewport,target,'x')
    }
  }
  pause(){ if(this.timer!==undefined)window.clearInterval(this.timer); this.timer=undefined }
  private time(cycle:number) {
    return this.unit==='cycle'?cycle:this.unit==='ns'?cycle*1000/this.hw.mhz:cycle/this.hw.mhz
  }
  private step(){
    const next=this.boundaries.find(c=>c>this.cursor)
    if(next===undefined){this.pause();this.status();return}
    this.cursor=next
    const starts=this.trace.events.find(e=>e.start_cycle===next&&e.assigned_resource)
    if(starts)this.onSelect(starts.operator_id,false)
    this.status()
  }
  private status() {
    const {events,total,tensors}=this.trace
    const running=events.filter(e=>e.duration_cycles>0&&e.start_cycle<=this.cursor&&e.end_cycle>this.cursor)
    const completed=new Map(events.flatMap(e=>e.output_tensors.map(id=>[id,e.end_cycle] as const)))
    const ready=new Set([...this.external.map(t=>t.id),...[...completed].filter(([,end])=>end<=this.cursor).map(([id])=>id)])
    const consumed=new Set(events.filter(e=>e.start_cycle<this.cursor).flatMap(e=>e.input_tensors))
    const live=[...ready].filter(id=>!consumed.has(id)||events.some(e=>e.start_cycle>=this.cursor&&e.input_tensors.includes(id)))
    const status=this.host.querySelector<HTMLElement>('.play-status')!
    status.innerHTML=`<div><strong>${number(this.time(this.cursor))} / ${number(this.time(total))} ${this.unit}</strong> · 活跃 ${running.map(e=>esc(this.lookup.get(e.operator_id)?.name)).join(' / ')||'—'}</div><div>已就绪 ${ready.size} 个 Tensor · ${live.slice(-6).map(id=>`<code>${esc(id)} ${esc(shape(tensors.get(id)!.shape))}</code>`).join(' ')||'—'}</div>`
    this.host.querySelector<HTMLElement>('.playhead')!.style.left=(this.cursor/(total||1)*100)+'%'
    this.host.querySelector<HTMLButtonElement>('[data-cmd=play]')!.textContent=this.timer!==undefined?'暂停':'播放'
    this.host.querySelector<HTMLInputElement>('.play-range')!.value=String(this.boundaries.indexOf(this.cursor))
    this.host.querySelectorAll<HTMLElement>('[data-event]').forEach(bar=>bar.classList.toggle('running',running.some(e=>e.operator_id===bar.dataset.event)))
  }
  private render() {
    const {events,total,tensors}=this.trace
    const resources=resourceLanes(this.trace,this.extraLanes)
    const previous=this.host.querySelector<HTMLElement>('.time-scroll')
    const bar=(event:TraceEvent)=>{
      const name=this.lookup.get(event.operator_id)?.name??event.operator_id
      const dims=event.output_tensors.map(id=>shape(tensors.get(id)!.shape)).join(' / ')
      const inputs=event.input_tensors.map(id=>id+' '+shape(tensors.get(id)!.shape)).join(' / ')
      const tip=`${name} · ${event.operator_id}\n输入 ${inputs}\n输出 ${dims}\n${number(event.operation_count)} ${event.operator_type==='GEMM'?'MAC':'ops'} · ${event.assigned_resource??'Layout'}\n${number(this.time(event.start_cycle))} → ${number(this.time(event.end_cycle))} ${this.unit}\n依赖 ${event.predecessors.join(', ')||'外部输入'}`
      if(!event.assigned_resource) return `<button type="button" class="dep" data-event="${esc(event.operator_id)}" title="${esc(tip)}">${esc(name+' · '+event.operator_id)}</button>`
      return `<button type="button" class="event" data-event="${esc(event.operator_id)}" title="${esc(tip)}" aria-label="${esc(name+' · '+event.operator_id)}" style="left:${event.start_cycle/(total||1)*100}%;width:${event.duration_cycles/(total||1)*100}%"><span>${esc(name)}</span></button>`
    }
    this.host.innerHTML=`<div class="trace-controls">
      <button data-cmd="play">播放</button><button data-cmd="step">单步</button><button data-cmd="reset">重置播放</button>
      <label>单位 <select aria-label="时间单位">${units.map(u=>`<option ${u===this.unit?'selected':''}>${u}</option>`).join('')}</select></label>
      <label>缩放 <input type="range" class="zoom-range" aria-label="时间轴缩放" min="1" max="16" step="1" value="${this.zoom}"></label>
      <button class="export" data-cmd="export">导出 Trace JSON ↓</button></div>
      <div class="time-grid"><div class="lane-labels"><div>${this.unit}</div>${resources.map(r=>`<div><i class="${r}"></i>${r}</div>`).join('')}</div>
      <div class="time-scroll" tabindex="0" aria-label="可拖动时间轴"><div class="time-inner" style="width:${this.zoom*100}%"><div class="time-axis">${Array.from({length:6},(_,i)=>`<span style="left:${i*20}%">${number(this.time(total*i/5))}</span>`).join('')}</div>
      ${resources.map(r=>`<div class="lane ${r}">${events.filter(e=>usesResource(e,r)).map(bar).join('')}</div>`).join('')}<div class="playhead"></div><div class="layout-cursor" aria-hidden="true" hidden></div></div></div></div>
      <label class="scrub">执行进度 <input type="range" class="play-range" min="0" max="${this.boundaries.length-1}" value="0"></label><div class="play-status" aria-live="polite"></div>
      <div class="util">${resources.map(r=>{const busy=events.filter(e=>usesResource(e,r)).reduce((s,e)=>s+e.duration_cycles,0);return `<span>${r} <b>${number(total?busy/total*100:0)}%</b></span>`}).join('')}</div>
      <details class="layout-events"><summary>零周期 Layout 事件</summary><div class="layout-event-list">${events.filter(e=>!e.assigned_resource).map(bar).join('')}</div></details>`
    const viewport=this.host.querySelector<HTMLElement>('.time-scroll')!
    viewport.classList.toggle('has-center-gutters',previous?.classList.contains('has-center-gutters')??false)
    viewport.scrollLeft=previous?.scrollLeft??0
    let drag:{x:number;left:number; moved:boolean}|undefined
    viewport.onpointerdown=e=>{if(e.button===0)drag={x:e.clientX,left:viewport.scrollLeft,moved:false}}
    viewport.onpointermove=e=>{if(!drag||!(e.buttons&1))return;if(Math.abs(e.clientX-drag.x)>4||drag.moved){drag.moved=true;viewport.setPointerCapture(e.pointerId);viewport.scrollLeft=drag.left+drag.x-e.clientX}}
    viewport.onpointerup=()=>{window.setTimeout(()=>{drag=undefined},0)}
    viewport.onpointercancel=()=>{drag=undefined}
    viewport.onclick=e=>{const id=(e.target as HTMLElement).closest<HTMLElement>('[data-event]')?.dataset.event;if(id&&!drag?.moved)this.onSelect(id,true)}
    this.host.querySelector<HTMLElement>('.layout-events')!.onclick=e=>{
      const id=(e.target as HTMLElement).closest<HTMLElement>('[data-event]')?.dataset.event
      if(id)this.onSelect(id,true)
    }
    this.host.querySelector('select')!.onchange=e=>{this.unit=(e.target as HTMLSelectElement).value as typeof this.unit;this.render()}
    this.host.querySelector<HTMLInputElement>('.zoom-range')!.oninput=e=>{this.zoom=+(e.target as HTMLInputElement).value;this.host.querySelector<HTMLElement>('.time-inner')!.style.width=this.zoom*100+'%'}
    this.host.querySelector<HTMLInputElement>('.play-range')!.oninput=e=>{this.pause();this.cursor=this.boundaries[+(e.target as HTMLInputElement).value];this.status()}
    this.host.querySelector('.trace-controls')!.addEventListener('click',e=>{
      switch((e.target as HTMLElement).dataset.cmd){
        case 'play':
          if(this.timer!==undefined)this.pause()
          else {if(this.cursor===total)this.cursor=0;this.timer=window.setInterval(()=>this.step(),420)}
          this.status();break
        case 'step':this.pause();this.step();break
        case 'reset':this.pause();this.cursor=0;this.status();break
        case 'export':{
          const url=URL.createObjectURL(new Blob([traceJson(this.trace,this.hw,this.operators)],{type:'application/json'}))
          const a=document.createElement('a');a.href=url;a.download='vision-trace.json';a.click();window.setTimeout(()=>URL.revokeObjectURL(url),1000);break
        }
      }
    })
    this.status()
    this.select(this.selected,this.related)
  }
}

