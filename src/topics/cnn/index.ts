import { resizeSidebar } from '../../shared/components/resizable-sidebar.ts'
import { content,sections } from './content.ts'
import { modelIds,type ModelId } from './models/registry.ts'
import { mountModel } from './model-lab.ts'
import { mountOther,mountPlayground,mountWindow } from './playground/view.ts'
import { mountHardwareLesson,mountMobileComparison } from './playground/hardware.ts'
import './cnn.css'

function mountNms(host:HTMLElement){
  const boxes=[[10,10,45,45,.96],[16,13,47,50,.87],[59,21,86,55,.79]]
  host.innerHTML='<div class="panel-head"><div><h3>NMS · 检测后处理</h3><p>同类别演示，按分数保留候选，再按 IoU 去除重叠框。</p></div></div><div class="toolbar"><label>IoU 阈值<input type="range" min="0" max="100" value="45"></label></div><div class="cnn-lab-result"></div>'
  const slider=host.querySelector('input')!,result=host.querySelector('.cnn-lab-result')!
  const update=()=>{
    const kept:typeof boxes=[]
    const iou=(a:number[],b:number[])=>{
      const overlap=Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0]))*Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1]))
      const area=(c:number[])=>(c[2]-c[0])*(c[3]-c[1])
      return overlap/(area(a)+area(b)-overlap)
    }
    for(const box of boxes)if(kept.every(k=>iou(k,box)<=+slider.value/100))kept.push(box)
    result.innerHTML='<div class="cnn-nms"><svg viewBox="0 0 100 66" aria-label="NMS 保留框">'+boxes.map((b,i)=>'<g><rect x="'+b[0]+'" y="'+b[1]+'" width="'+(b[2]-b[0])+'" height="'+(b[3]-b[1])+'" class="'+(kept.includes(b)?'kept':'removed')+'"/><text x="'+(b[0]+2)+'" y="'+(b[1]+5)+'">'+(i+1)+'</text></g>').join('')+'</svg><p>阈值 '+(+slider.value/100).toFixed(2)+' · 框 1 与框 2 IoU '+iou(boxes[0],boxes[1]).toFixed(3)+' · 保留 '+kept.map(k=>boxes.indexOf(k)+1).join('、')+'。数据相关的分支与 IoU 比较通常在后处理单元或 CPU 上执行。</p></div>'
  }
  slider.oninput=update
  update()
}

export function mountCnn(host:HTMLElement){
  host.innerHTML=content()
  const find=<T extends HTMLElement=HTMLElement>(q:string)=>host.querySelector<T>(q)!
  resizeSidebar(find('.shell'),find('#sidebar-resize'))
  const stopConv=mountPlayground(find('#cnn-play')),stopWindow=mountWindow(find('#cnn-window-demo'))
  mountOther(find('#cnn-other'))
  mountHardwareLesson(find('#cnn-hardware-demo'))
  mountMobileComparison(find('#cnn-mobile-compare'))
  mountNms(find('#cnn-nms'))
  const mounted=new Map<ModelId,()=>void>()
  function locate(){
    const route=location.hash.replace(/^#\/?/,'').split('/')
    const key=route[1] as ModelId
    if(route[0]==='cnn'&&modelIds.includes(key)&&!mounted.has(key)){
      // Keep one live lab in the document so shared controls and Trace IDs remain unique.
      for(const [old,dispose] of mounted){
        dispose()
        find('[data-model-root='+old+']').innerHTML='<p><a class="button" href="#/cnn/'+old+'">展开模型实验 ↓</a></p>'
      }
      mounted.clear()
      mounted.set(key,mountModel(find('[data-model-root='+key+']'),key))
    }
  }
  const nav=()=>{
    const current=[...sections].reverse().find(([id])=>find('#'+id).getBoundingClientRect().top<=145)?.[0]??'overview'
    for(const link of host.querySelectorAll<HTMLAnchorElement>('[data-cnn-nav]')){
      if(link.dataset.cnnNav===current)link.setAttribute('aria-current','location')
      else link.removeAttribute('aria-current')
    }
  }
  locate();nav()
  window.addEventListener('hashchange',locate)
  window.addEventListener('scroll',nav,{passive:true})
  return ()=>{
    window.removeEventListener('hashchange',locate)
    window.removeEventListener('scroll',nav)
    stopConv();stopWindow()
    for(const dispose of mounted.values())dispose()
  }
}

