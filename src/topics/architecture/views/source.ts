import { bindDiagram,esc,highlight,svg,type Diagram,type Edge,type Node } from '../../../shared/diagram/viewer.ts'
import { manifest,sourceMap,sourceUrl,type Source } from '../data/catalog.ts'

export const architecture:Diagram={
  title:'ZigZag Stage pipeline',width:922,height:382,
  nodes:[
    {id:'yaml',label:'Workload',note:'YAML / ONNX',x:32,y:20,kind:'Layout'},
    {id:'hwparse',label:'Hardware',note:'accelerator YAML',x:238,y:20,kind:'Layout'},
    {id:'spatial',label:'Mapping',note:'hints / constraints',x:444,y:20,kind:'Layout'},
    {id:'layer',label:'Parser & IR',note:'LayerNode · Accelerator',x:238,y:111,kind:'Layout'},
    {id:'sm',label:'Spatial search',note:'candidate & convert',x:444,y:111,kind:'GEMM'},
    {id:'loma',label:'Temporal search',note:'LOMA / SALSA',x:650,y:111,kind:'GEMM'},
    {id:'allocator',label:'Memory allocation',note:'per ordering',x:650,y:205,kind:'Reduction'},
    {id:'cme',label:'Cost evaluation',note:'one valid mapping',x:650,y:302,kind:'Special'},
    {id:'reduce',label:'Nested reducers',note:'temporal → spatial',x:444,y:302,kind:'Reduction'},
    {id:'save',label:'Output',note:'per layer / cumulative',x:238,y:302,kind:'Layout'},
  ],
  edges:[
    {from:'yaml',to:'layer'},{from:'hwparse',to:'layer'},
    {from:'spatial',to:'sm'},{from:'layer',to:'sm'},{from:'sm',to:'loma'},
    {from:'loma',to:'allocator',label:'LPF order',labelAt:[800,187]},
    {from:'allocator',to:'loma',kind:'aux',points:[[674,205],[674,165]]},
    {from:'loma',to:'cme',points:[[794,139],[855,139],[855,328],[794,328]],label:'valid TM',labelAt:[855,260]},
    {from:'cme',to:'reduce',kind:'aux'},{from:'reduce',to:'save',kind:'aux'},
    {from:'sm',to:'reduce',kind:'aux',points:[[515,165],[515,302]],label:'yield selected',labelAt:[457,245]},
  ]
}
const types:Record<string,[string,string,string,string]> = {
  stage:['Stage','list_of_callables · kwargs','run() → generator','Stage 子类逐层接手，上一层持有构造参数和迭代器。'],
  layer:['LayerNode','layer_dim_sizes · operand_precision','(layer_id, node_name, node_attr, mapping_attr)','维度是循环次数、precision 为 bit。Workload 持有节点，Stage 传递当前引用。'],
  workload:['DNNWorkload','LayerNode · edge source','构造器接收 layer list','WorkloadFactory 构图；WorkloadStage 按计算层迭代。'],
  acc:['Accelerator','id · operational_array · memory_hierarchy','(core_id, name, operational_array, memory_hierarchy)','工厂创建单核对象，allocator / CME 共享其层级与空间阵列。'],
  array:['OperationalArray','unit · dimension_sizes · systolic_dimensions','(operational_unit, dimensions, systolic_dimensions)','轴以 PE 数计；单元提供 pJ/operation。'],
  multiply:['MultiplierArray','unit · dimensions','(multiplier, dimensions, systolic_dimensions)','数字计算阵列子类，AcceleratorFactory 构造。'],
  unit:['OperationalUnit','energy_cost · area','(energy_cost, area)','MAC 动态能耗的单位为 pJ，OperationalArray 持有单元。'],
  hierarchy:['MemoryHierarchy','memory levels · edges', 'add_memory(…)', '按内外层连接存储节点，供 allocator 拓扑遍历。'],
  level:['MemoryLevel','memory_instance · operands · ports', 'get_max_bandwidth(operand, direction)', '连接 memory instance 和 operand/方向，带宽 bit/cycle。'],
  inst:['MemoryInstance','size · r_cost · w_cost · latency','MemoryInstance(name, size, …)','bit、pJ/等效访问、cycle。MemoryLevel 持有物理配置。'],
  spatial:['SpatialMapping','OA axis → loop/factor','SpatialMapping(data)','用户约束转换后以 SpatialMappingInternal 传递。'],
  allocator:['MemoryAllocator','allocated · unallocated · temporal_mapping_dict','run() → TemporalMapping','每个候选 ordering 重新实例化，消费各 operand 剩余 LPF 前缀。'],
  temporal:['TemporalMapping','mapping_dic_origin · mapping_dic_stationary','calc_cycle_cabl_level()','按 operand 记录各存储层的 inner→outer 循环，计算 cycles。'],
  mapping:['Mapping','temporal_mapping · unit_mem_data_movement','Mapping(accelerator, mappings, layer, …)','生成按方向和层级的数据移动数量、周期与精度。'],
  cme:['CostModelEvaluation','energy_total · latency_total2','run() · calc_energy() · calc_latency()','pJ、cycle；被 reducer、汇总与序列化阶段使用。'],
  cmeBase:['CostModelEvaluationABC','energy_total · latency_total2','__add__() · __jsonrepr__()','数字 CME 与 cumulative CME 共用的结果基类。'],
  tmstage:['Temporal Mapping Stage','accelerator · layer · spatial_mapping','generate_temporal_mappings()','从层级和 spatial 约束出发，交给 LOMA 或直接调用 allocator。'],
}
const relation:[string,string,string][]=[
  ['workload','layer','composition'],['tmstage','stage','inheritance'],['tmstage','allocator','dependency'],
  ['layer','spatial','reference'],['allocator','temporal','creates'],
  ['temporal','mapping','composition'],['acc','array','composition'],
  ['multiply','array','inheritance'],['array','unit','composition'],['acc','hierarchy','composition'],
  ['hierarchy','level','composition'],['level','inst','reference'],
  ['cme','mapping','composition'],['cme','cmeBase','inheritance'],['allocator','acc','dependency'],
]
function classDiagram(focus:string):Diagram{
  const selected=types[focus]?focus:'acc'
  const relevant=relation.filter(([a,b])=>a===selected||b===selected)
  const neighbors=[...new Set(relevant.flatMap(([a,b])=>[a,b]))].filter(id=>id!==selected)
  const nodes:Node[]=[{id:selected,label:types[selected][0],x:348,y:25,kind:'GEMM'}]
  neighbors.forEach((id,i)=>nodes.push({id,label:types[id][0],x:18+i*170,y:143,kind:'Layout'}))
  const edges:Edge[]=relevant.map(([a,b,label],index)=>{
    const x=86+neighbors.indexOf(a===selected?b:a)*170
    const end=x+4, root=390+index*28, rail=91+index*11
    const line:[number,number][]=[[root,79],[root,rail],[end,rail],[end,143]]
    return {from:a,to:b,label,kind:'aux',points:a===selected?line:line.reverse(),labelAt:[end,138]}
  })
  return {title:'ZigZag object relations',width:845,height:218,nodes,edges}
}

export function code(source:Source){
  const snippet=esc(source.snippet).replace(/\b(class|def|yield|return|self)\b/g,'<span class="zz-code-key">$1</span>')
  return '<p><a href="'+sourceUrl(source.path,source.line)+'"><code>'+esc(source.path)+' · '+esc(source.symbol)+'</code> ↗</a></p><pre><code>'+snippet+'</code></pre><p>'+esc(source.summary)+'</p>'
}
export function sourceCards(ids:string[]){
  return ids.map((id,i)=>{
    const s=sourceMap.get(id)!
    return '<details class="zz-src" '+(i===0?'open':'')+'><summary><code>'+esc(s.symbol)+'</code></summary>'+code(s)+'</details>'
  }).join('')
}
interface Tree {dirs:Map<string,Tree>;files:string[]}
function tree(paths:string[]){
  const root:Tree={dirs:new Map(),files:[]}
  for(const path of paths){
    const parts=path.split('/'),name=parts.pop()!
    let cursor=root
    for(const part of parts){
      if(!cursor.dirs.has(part))cursor.dirs.set(part,{dirs:new Map(),files:[]})
      cursor=cursor.dirs.get(part)!
    }
    cursor.files.push(name)
  }
  const row=(path:string,label:string)=>'<button data-zz-path="'+esc(path)+'" type="button"><code>'+esc(label)+'</code></button>'
  function render(node:Tree,base='',depth=0):string{
    return [...node.dirs].map(([name,n])=>{
      const path=base+name
      return '<details '+(depth===0&&name==='zigzag'?'open':'')+'><summary><code>'+esc(name)+'/</code></summary>'+
        row(path,'打开目录源码')+render(n,path+'/',depth+1)+'</details>'
    }).join('')+node.files.map(file=>row(base+file,file)).join('')
  }
  return render(root)
}
const mainPath=new Set(['api','main','yaml','hwparse','iterator','sm','smconvert','tmstage','loma','allocator','coststage','cme','reduce','sum','save'].map(id=>sourceMap.get(id)?.path))

export function enablePan(panel:HTMLElement){
  let p:{x:number;y:number;left:number;top:number}|null=null
  panel.onpointerdown=e=>{
    if(e.button!==0||!panel.classList.contains('zz-source-diagram')||
      (e.target as Element).closest('[data-op],button,a,summary,input,select'))return
    p={x:e.clientX,y:e.clientY,left:panel.scrollLeft,top:panel.scrollTop}
    panel.setPointerCapture(e.pointerId)
  }
  panel.onpointermove=e=>{if(p){panel.scrollLeft=p.left+p.x-e.clientX;panel.scrollTop=p.top+p.y-e.clientY}}
  panel.onlostpointercapture=()=>{p=null}
}
export function mountSource(host:HTMLElement){
  host.innerHTML='<div class="toolbar"><label>工程层次 <select data-zz-source><option value="system">L0 · System Architecture</option><option value="tree">L1 · Repository & Module</option><option value="uml">L2 · Class Relations</option></select></label><div data-zz-controls></div></div><div class="zz-source-grid"><div data-zz-pane></div><aside data-zz-detail></aside></div>'
  const get=(s:string)=>host.querySelector<HTMLElement>(s)!
  const mode=host.querySelector<HTMLSelectElement>('select')!
  const pane=get('[data-zz-pane]'),side=get('[data-zz-detail]'),controls=get('[data-zz-controls]')
  let selected='layer'
  function view(id:string){
    selected=id
    const source=sourceMap.get(id)
    const object=types[id]
    side.innerHTML=(mode.value==='uml'&&object?'<h4>'+esc(object[0])+'</h4><p><code>'+esc(object[1])+'</code></p><p><code>'+esc(object[2])+'</code></p><p>'+esc(object[3])+'</p>':'')+
      (source?code(source):'')
  }
  function draw(){
    if(mode.value==='tree'){
      controls.innerHTML='<label>文件范围 <select data-zz-scope><option value="core">Core Modules Only</option><option value="main">Main Execution Path</option><option value="full">Full Repository Tree</option></select></label>'
      pane.className='zz-tree'
      const scope=host.querySelector<HTMLSelectElement>('[data-zz-scope]')!
      const update=()=>{
        const paths=scope.value==='full'?manifest.files:scope.value==='main'?[...mainPath].filter(p=>typeof p==='string'):[...new Set(Array.from(sourceMap.values(),x=>x.path))]
        pane.innerHTML=tree(paths)
      }
      scope.onchange=update;update()
      side.innerHTML='<p>展开目录并选择文件。目录树来自固定仓库 git ls-files。</p>'
      return
    }
    pane.className='diagram-wrap zz-source-diagram'
    controls.innerHTML=(mode.value==='uml'?'<label>中心对象 <select data-zz-types>'+Object.entries(types).map(([id,item])=>'<option value="'+id+'">'+esc(item[0])+'</option>').join('')+'</select></label>':'')+
      '<label>Zoom <input type="range" min="75" max="200" value="100" data-zz-zoom></label>'
    const selector=host.querySelector<HTMLSelectElement>('[data-zz-types]')
    if(selector)selector.onchange=()=>{selected=selector.value;renderUml()}
    const range=host.querySelector<HTMLInputElement>('[data-zz-zoom]')!
    range.oninput=()=>pane.style.setProperty('--zz-zoom',range.value+'%')
    pane.style.removeProperty('--zz-zoom')
    if(mode.value==='uml'){
      if(!types[selected])selected='acc'
      renderUml()
    }else{
      pane.innerHTML=svg(architecture)
      view(architecture.nodes.some(n=>n.id===selected)?selected:'layer')
      highlight(pane,selected)
    }
  }
  function renderUml(){
    host.querySelector<HTMLSelectElement>('[data-zz-types]')!.value=selected
    pane.innerHTML=svg(classDiagram(selected))
    view(selected)
    highlight(pane,selected)
  }
  bindDiagram(pane,id=>{
    if(mode.value==='uml'){selected=id;renderUml()}
    else{view(id);highlight(pane,id,architecture.edges.filter(e=>e.from===id||e.to===id).flatMap(e=>[e.from,e.to]).filter(k=>k!==id))}
  })
  pane.addEventListener('click',e=>{
    const path=(e.target as Element).closest<HTMLElement>('[data-zz-path]')?.dataset.zzPath
    if(!path)return
    const sources=[...sourceMap.values()].filter(s=>s.path===path||s.path.startsWith(path+'/'))
    const href=manifest.url+'/'+(manifest.files.includes(path)?'blob':'tree')+'/'+manifest.commit+'/'+path
    side.innerHTML='<p><a href="'+href+'"><code>'+esc(path)+'</code> ↗</a></p>'+
      (sources.length?sources.map(s=>code(s)).join(''):'<p>辅助资料或仓库工具。完整内容见固定快照。</p>')
  })
  enablePan(pane)
  mode.onchange=draw
  draw()
}
