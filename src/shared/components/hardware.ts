import { functions,type HardwareConfig } from '../trace/schedule.ts'
import { maxParallelism,peakMacs } from '../trace/gemm.ts'
export function hardwarePanel(hw:HardwareConfig) {
  const input=(key:string,label:string,n:number,max=8192)=>`<label>${label}<input data-hw="${key}" type="number" min="1" max="${max}" step="1" required value="${n}"></label>`
  return `<details class="hardware"><summary>硬件参数 <span class="mono">MMP / VSP / SFU</span></summary>
    <div class="hardware-grid">${input('mp','Mp',hw.mp,maxParallelism)}${input('np','Np',hw.np,maxParallelism)}${input('kp','Kp',hw.kp,maxParallelism)}
    ${input('vsp','VSP elem/cycle',hw.vsp)}${input('mhz','Frequency · MHz',hw.mhz)}</div>
    <div class="hardware-grid sfu">${functions.map(fn=>`<div>${input(fn+'.throughput',fn+' elem/cycle',hw.sfu[fn].throughput)}${input(fn+'.latency',fn+' latency',hw.sfu[fn].latency)}</div>`).join('')}</div>
    <p class="muted">MMP 峰值 <strong id="peak">${peakMacs(hw)}</strong> MAC/cycle，由三个 tile 并行度导出。所有资源各一个实例。</p></details>`
}
export function updateHardware(hw:HardwareConfig,input:HTMLInputElement) {
  if(!input.validity.valid) return false
  const key=input.dataset.hw!
  const fn=functions.find(name=>key.startsWith(name+'.'))
  if(fn) {
    const field=key.endsWith('.latency')?'latency':'throughput'
    hw.sfu[fn][field]=input.valueAsNumber
  } else if(key==='mp'||key==='np'||key==='kp'||key==='vsp'||key==='mhz') hw[key]=input.valueAsNumber
  return true
}

