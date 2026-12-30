import { esc } from '../../shared/diagram/viewer.ts'
import { resizeSidebar } from '../../shared/components/resizable-sidebar.ts'
import { lessons,glossary,type Lesson } from './content/chapters.ts'
import { manifest,repositories,assetRoot } from './data/catalog.ts'
import { mountSource,sourceCards } from './views/source.ts'
import { mountExperiment } from './views/experiment.ts'
import { mountPlayground } from './views/playground.ts'
import { pre } from './views/html.ts'
import './architecture.css'

const root='#/architecture/'
const lessonUrl=(id:string)=>root+'zigzag/'+id
type Tab='concept'|'implementation'|'playground'|'experiment'
const tabs:[Tab,string][]=[['concept','Concept'],['implementation','Implementation'],['playground','Playground'],['experiment','Experiment']]
const lead=(lesson:Lesson)=>'<header class="zz-lesson-head"><div class="eyebrow">'+lesson.title+'</div><h1>'+lesson.zh+'</h1><p>'+lesson.intro+'</p></header>'
const readProgress=()=>{
  try{return new Set<string>(JSON.parse(localStorage.getItem('lab-zigzag-progress')??'[]'))}
  catch{return new Set<string>()}
}
function resources(){
  return '<ul class="zz-links"><li><a href="https://arxiv.org/abs/2007.11360">原始 ZigZag 论文</a> · 一次读完 workload / hardware / mapping 表示与 Uneven Mapping。</li>'+
    '<li><a href="https://kuleuven-micas.github.io/zigzag/">官方 API 与 Tutorial</a> · 查解释和 YAML 使用方式。</li>'+
    '<li><a href="https://doi.org/10.1109/AICAS51828.2021.9458493">LOMA 论文</a> · 对照 LPF 的重排范围和层级分配目标。</li>'+
    '<li><a href="https://doi.org/10.23919/DATE54114.2022.9774728">Uniform Latency Model</a> · 对照 MUW 并集、DTL 与端口合并。</li>'+
    '<li><a href="https://arxiv.org/abs/2304.12931">SALSA 论文</a> · 看退火如何探索 temporal ordering。</li>'+
    '<li><a href="'+manifest.url+'/tree/'+manifest.commit+'">ZigZag 3.10.1 固定工作树</a> · 源码目录、内置输入与案例。</li>'+
    '<li><a href="'+repositories['zigzag-llm'].url+'/tree/'+repositories['zigzag-llm'].commit+'">ZigZag-LLM 固定工作树</a> · 检查独立依赖和 Prefill/Decode 入口。</li>'+
    '<li><a href="https://ieeexplore.ieee.org/document/10737844">ZigZag-LLM 论文</a> · Energy Cost Modelling for Optimizing Large Language Model Inference。</li>'+
    '<li><a href="'+assetRoot+'experiments.json" download>本专栏结构化实验输出</a> · 含真实 CME 字段与运行时函数快照。</li>'+
    '<li><a href="'+assetRoot+'LICENSE.txt">ZigZag 源码许可</a> · MIT。</li></ul>'
}
function concepts(lesson:Lesson){
  return '<div class="zz-prose">'+lesson.sections.map(([h,p])=>'<article><h2>'+h+'</h2><p>'+p+'</p></article>').join('')+'</div>'+
    (lesson.id==='intro'?'<section class="panel"><div class="panel-head"><div><h3>Workload → Mapping → Cost</h3><p>点击节点查看固定源码。</p></div></div><div id="zz-source"></div></section>':'')+
    (lesson.id==='start'?'<div class="panel zz-result"><h3>最小 GEMM · 从仓库根目录运行</h3>'+
      pre('python -m venv .upstream/zigzag-venv\n# 激活虚拟环境后\npython -m pip install "zigzag-dse @ git+https://github.com/KULeuven-MICAS/zigzag.git@'+manifest.commit+'"\npython scripts/zigzag/run_lab.py')+
      '<p>输出文件写入 <code>artifacts/zigzag/</code>。随后切换 Experiment → 配置文件，查看实际运行输入和字段来源。</p></div>':'')+
    (lesson.id==='software'?'<section class="panel"><div class="panel-head"><div><h3>源码地图</h3><p>L0–L2 静态源码关系。Experiment 中的 L3 来自实际 profile。</p></div></div><div id="zz-source"></div></section>':'')+
    (lesson.id==='extend'?'<section class="panel zz-result"><h3>最小 Stage 扩展</h3>'+
      pre('python scripts/zigzag/run_lab.py\npython scripts/zigzag/observe_stage.py')+
      '<p>脚本使用 MainStage 组合 parser、spatial、LOMA、观测器和 evaluator。观察 Stage 记录每个 CME，随后将同一个 (cme, context) 交回归约器。上游 checkout 保持独立。</p></section>':'')+
    (lesson.id==='references'?resources():'')
}
function llm(){
  const r=repositories['zigzag-llm']
  const url=(p:string)=>r.url+'/blob/'+r.commit+'/'+p
  return '<header class="zz-lesson-head"><div class="eyebrow">ZigZag-LLM</div><h1>LLM 推理建模入口</h1><p>单核 dataflow accelerator 下的 Prefill / Decode 分析。当前提供固定源码概览。</p></header>'+
    '<div class="zz-prose"><article><h2>依赖与兼容性</h2><p><code>zigzag-dse==3.6.0</code> 是 LLM 仓库明示依赖，论文教程所用 3.10.1 另建环境。依赖还有 torch、onnx、seaborn 和 matplotlib；该仓库没有指定这些包的版本。</p><a href="'+url('requirements.txt')+'">固定 requirements.txt ↗</a></article>'+
    '<article><h2>源代码主线</h2><p><code>main.py</code> 使用 OPT-125M 示例并枚举 Prefill/Decode。<code>export_onnx.py</code> 将代表性 PyTorch 子模型导出为 ONNX，<code>simulation.py</code> 调用基础 ZigZag 并通过汇总逻辑绘制模型层级结果。</p><a href="'+url('src/simulation.py')+'">固定 simulation.py ↗</a></article>'+
    '<article><h2>后续专题</h2><p>将依次核对 Repository、Workload Generation、Transformer、Prefill、Decode、KV Cache、Hardware Mapping、Energy / Latency、端到端和扩展边界。GQA、SWA、GDN、SwiftKV、FlashAttention 与 ROM-based Projection 需要单独核验。当前仅完成静态源码调查。</p><a href="'+url('main.py')+'">固定 main.py ↗</a></article></div>'
}
export function mountArchitecture(host:HTMLElement){
  const complete=readProgress()
  host.innerHTML='<div class="shell zz-shell"><aside class="sidebar zz-sidebar"><div class="sidebar-label">Architecture Modeling</div><nav aria-label="Architecture Modeling 章节"></nav><div role="separator" tabindex="0" aria-orientation="vertical" aria-label="调整侧栏宽度" id="sidebar-resize"></div></aside><main class="content zz-main"></main></div>'
  const nav=host.querySelector('nav')!,main=host.querySelector('main')!
  resizeSidebar(host.querySelector<HTMLElement>('.shell')!,host.querySelector<HTMLElement>('#sidebar-resize')!)
  let dispose=()=>{}
  let pageKey=''
  function route(){
    const [topic,tool,requested,selected]=location.hash.replace(/^#\/?/,'').split('/')
    if(topic!=='architecture')return
    const lesson=lessons.find(p=>p.id===requested)??lessons[0]
    const tab=tabs.find(([id])=>id===selected)?.[0]??'concept'
    const current=tool==='zigzag-llm'?'llm':tool==='future'?'future':lesson.id
    nav.innerHTML='<a class="zz-tool" href="'+lessonUrl('intro')+'">ZigZag <small>'+complete.size+'/'+lessons.length+'</small></a>'+
      lessons.map(l=>'<a href="'+lessonUrl(l.id)+'" '+(current===l.id?'aria-current="page"':'')+'>'+esc(l.title)+(complete.has(l.id)?'<small aria-label="已读">✓</small>':'')+'</a>').join('')+
      '<a class="zz-tool" href="'+root+'zigzag-llm" '+(current==='llm'?'aria-current="page"':'')+'>ZigZag-LLM</a>'+
      '<a class="zz-tool" href="'+root+'future" '+(current==='future'?'aria-current="page"':'')+'>Future Tools</a>'
    const newKey=current+'/'+tab
    if(newKey===pageKey)return
    pageKey=newKey
    dispose()
    dispose=()=>{}
    if(current==='llm')main.innerHTML=llm()
    else if(current==='future')main.innerHTML='<header class="zz-lesson-head"><h1>Future Tools</h1><p>Timeloop、Accelergy 和 SCALE-Sim 可作为独立模块加入。当前可进入 ZigZag 和 ZigZag-LLM 预览。</p></header>'
    else{
      const index=lessons.indexOf(lesson)
      main.innerHTML=lead(lesson)+'<nav class="zz-lesson-tabs" aria-label="教学视图">'+tabs.map(([id,label])=>
        '<a href="'+lessonUrl(lesson.id)+'/'+id+'" '+(tab===id?'aria-current="page"':'')+'>'+label+'</a>').join('')+'</nav>'+
        (tab==='concept'?concepts(lesson):tab==='implementation'?'<div class="zz-source-list">'+sourceCards(lesson.sources)+'</div>'+
          (lesson.id==='software'?'<div class="panel" id="zz-source"></div>':''):tab==='playground'?'<section class="panel" id="zz-playground"></section>':
          '<section class="panel" id="zz-experiment"></section>')+
        '<div class="zz-after"><details><summary>理解检查 · '+esc(lesson.quiz[0])+'</summary><p>'+esc(lesson.quiz[1])+'</p></details>'+
        '<details><summary>Glossary</summary><dl>'+glossary.map(([name,def])=>'<dt>'+esc(name)+'</dt><dd>'+esc(def)+'</dd>').join('')+'</dl></details>'+
        '<div class="toolbar"><button type="button" id="zz-read">'+(complete.has(lesson.id)?'已读 · 撤销标记':'标记本章已读')+'</button>'+
        (index+1<lessons.length?'<a class="button" href="'+lessonUrl(lessons[index+1].id)+'">下一章 · '+esc(lessons[index+1].title)+' →</a>':'')+'</div></div>'
      const source=main.querySelector<HTMLElement>('#zz-source')
      if(source)mountSource(source)
      const playground=main.querySelector<HTMLElement>('#zz-playground')
      if(playground)dispose=mountPlayground(playground,lesson.id)
      const experiment=main.querySelector<HTMLElement>('#zz-experiment')
      if(experiment)dispose=mountExperiment(experiment,lesson.id)
      const progress=main.querySelector<HTMLButtonElement>('#zz-read')!
      progress.onclick=()=>{
        if(complete.has(lesson.id))complete.delete(lesson.id)
        else complete.add(lesson.id)
        localStorage.setItem('lab-zigzag-progress',JSON.stringify([...complete]))
        progress.textContent=complete.has(lesson.id)?'已读 · 撤销标记':'标记本章已读'
        route()
      }
    }
    window.scrollTo(0,0)
  }
  window.addEventListener('hashchange',route)
  route()
  return ()=>{window.removeEventListener('hashchange',route);dispose()}
}
