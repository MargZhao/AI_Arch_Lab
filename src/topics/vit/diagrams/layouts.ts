import { chain,node,type Diagram,type Edge,type Node } from '../../../shared/diagram/viewer.ts'
import { shape,type OperatorSpec,type Shape,type TensorSpec } from '../../../shared/tensor/types.ts'
import { buildQwen } from '../models/qwen.ts'
import { overviewOps,standardBlock,systemOps } from '../models/standard.ts'
const xs=[30,298,566,834]
const place=(i:number)=>[xs[Math.floor(i/4)%2===0?i%4:3-i%4],28+Math.floor(i/4)*106] as const
const strip=(title:string,ops:OperatorSpec[])=>chain(title,ops.map((op,i)=>node(op,20+i*249,28)),ops.map(op=>op.outputs[0]?.shape),ops.length*249-65)
export const systemDiagram=strip('Multimodal pipeline',systemOps)
export const overviewDiagram=chain('Original ViT',overviewOps.map((op,i)=>({
  ...node(op,140+(i<3?i:5-i)*295,i<3?28:127,op.id==='stack'?'Encoder × L':op.name),
  note:({embedding:'W [D, CP²]',position:'E_pos [B_pos, N, D]',readout:'W [C_cls, D]'} as Record<string,string>)[op.id]
})),[['B','C','H','W'],['B','N_p','CP²'],['B','N_p','D'],['B','N','D'],['B','N','D']])
const pairs=(dims:Shape,axes:string[]):Shape=>dims.map((dim,i)=>axes[i]+':'+dim)
function weightAxes(key:string,dims:Shape,op:OperatorSpec) {
  if(key==='E')return ['N_pos','D']
  if(key==='E_pos')return ['B_pos','N','D']
  if(key==='CLS')return ['B_pos','N_cls','D']
  if(dims.length===5)return ['D','C','T_p','P_h','P_w']
  if(op.id==='embedding')return key==='W'?['D','CP²']:['D']
  if(op.id==='readout'&&(key==='W'||key==='b'))return ['C_cls','D']
  if(dims.length===2)return ['C_out','C_in']
  return [key==='b'?'C_out':'D']
}
export function weightLabel(key:string,dims:Shape,op:OperatorSpec,values:boolean) {
  const axes=weightAxes(key,dims,op).slice(0,dims.length)
  return shape(values?pairs(dims,axes):axes)
}
const weighed=(op:OperatorSpec,n:Node):Node=>{
  const parameter=Object.entries(op.weights??{})[0]
  if(!parameter)return n
  const [key,dims]=parameter
  return {...n,note:key+' '+weightLabel(key,dims,op,true)}
}
const standardAxes=(id:string)=>{
  if(/^std\.(qk|scale|softmax)$/.test(id))return ['B','h','N_q','N_k']
  if(/^std\.(split|pv)/.test(id))return ['B','h','N','dₕ']
  return ['B','N',/^std\.(fc1|act)$/.test(id)?'D_ff':'D']
}
export function standardTensorLabel(t:TensorSpec,values:boolean) {
  if(t.shape.every(v=>typeof v==='string'))return shape(t.shape)
  const axes:Record<string,string[]>={rgb:['B','C','H','W'],image:['B','C','H','W'],
    patchify:['B','N_p','CP²'],embedding:['B','N_p','D'],readout:['B','C_cls']}
  const names=axes[t.id]??standardAxes(t.id)
  return shape(values?pairs(t.shape,names):names)
}
function qwenAxes(t:TensorSpec) {
  const id=t.id
  if(id==='grid')return ['B_img','THW']
  if(id==='rope.angle')return ['N','d_rot']
  if(id.startsWith('rope.'))return ['N','dₕ']
  if(t.shape.length===4){
    const last=/\.(qk|scale|softmax)(\.|$)/.test(id)?'N_k':'dₕ'
    const reduced=/\.softmax\.(max|sum|recip)$/.test(id)
    return ['B','h',last==='N_k'?'N_q':'N',reduced?'R':last]
  }
  if(t.shape.length===3)return ['N','h','dₕ']
  const feature=id==='pixels'?'K_patch':id.endsWith('.qkv')?'3D':
    /^merge\.(pack|fc1|gelu)/.test(id)?'D_merge':id==='merge.fc2'?'D_LLM':
    /\.(fc1|gelu)(\.|$)/.test(id)?'D_ff':t.shape[1]===1?'R':'D'
  return [/^merge\.(pack|fc|gelu)/.test(id)?'N′':'N',feature]
}
const qwenPairs=(t:TensorSpec)=>pairs(t.shape,qwenAxes(t))
export function qwenTensorLabel(t:TensorSpec,values:boolean) {
  return shape(values?qwenPairs(t):qwenAxes(t))
}
const boundary=(id:string,label:string,x:number,y:number):Node=>({id,label,x,y,kind:'Layout'})
export function standardDiagram():Diagram {
  const lookup=new Map(standardBlock.map(op=>[op.id,op]))
  const at=(id:string,x:number,y:number,label?:string)=>{
    const op=lookup.get('std.'+id)!
    return weighed(op,node(op,x,y,label))
  }
  const top=[at('ln1',30,105),at('split',566,105),at('qk',834,105)]
  const projections=['Q','K','V'].map((k,i)=>at(k,298,25+80*i))
  const rest=['scale','softmax','pv','concat','proj','r1','ln2','fc1','act','fc2','r2']
  const coords=[[834,270],[566,270],[298,270],[30,270],[30,376],[298,376],[566,376],[834,376],[834,482],[566,482],[298,482]]
  const tail=rest.map((id,i)=>at(id,coords[i][0],coords[i][1],id==='concat'?'Head Concat':undefined))
  const activation=(id:string)=>pairs(lookup.get(id)!.outputs[0].shape,standardAxes(id))
  const sequence=[top[1],top[2],...tail]
  const path=chain('Pre-Norm ViT Block',sequence,sequence.map(n=>activation(n.id)))
  for(const p of projections){
    const py=p.y+27
    path.edges.push({from:top[0].id,to:p.id,points:[[174,132],[220,132],[220,py],[298,py]],label:py===132?shape(activation(top[0].id)):undefined,labelAt:[258,124]})
    path.edges.push({from:p.id,to:top[1].id,points:[[442,py],[502,py],[502,132],[566,132]],label:py===132?shape(activation(p.id)):undefined,labelAt:[503,124]})
  }
  path.edges.push({from:'std.split',to:'std.pv',kind:'aux',label:'V',labelAt:[570,248],points:[[638,159],[638,254],[370,254],[370,270]]})
  path.edges.push({from:'block.input',to:'std.ln1',points:[[102,79],[102,105]]})
  path.edges.push({from:'block.input',to:'std.r1',kind:'residual',points:[[30,52],[12,52],[12,457],[370,457],[370,430]]})
  path.edges.push({from:'std.r1',to:'std.r2',kind:'residual',points:[[402,430],[402,482]]})
  path.nodes.push(top[0],...projections,boundary('block.input','Block Input',30,25))
  return path
}
type QwenGraph=ReturnType<typeof buildQwen>
export function fullDiagram(graph:QwenGraph):Diagram {
  const byId=new Map(graph.ops.map(op=>[op.id,op]))
  const notes:Record<string,string>={patch:'W [D, C, T_p, P_h, P_w]',position:'E [N_pos, D]',
    'merge.ln':'γ, β [D]','merge.fc1':'W [D_merge, D_merge]','merge.fc2':'W [D_LLM, D_merge]'}
  const n=(id:string,x:number,y:number,label?:string)=>({...node(byId.get(id)!,x,y,label),note:notes[id]})
  const seq=[
    {...boundary('pixels','Processor output',30,95),note:'grid [T_g, H_g, W_g]'},
    n('patch',298,95),n('posadd',566,95),{...boundary('blocks','Encoder × L',834,95),kind:'Stage'},
    n('merge.ln',834,221,'Merger LayerNorm'),n('merge.pack',566,221),n('merge.fc1',298,221),n('merge.gelu',30,221),
    n('merge.fc2',30,327),boundary('visual.output','LLM Visual Tokens',298,327)
  ]
  const main=chain('Qwen Vision Encoder',seq,[
    ['N','K_patch'],['N','D'],['N','D'],['N','D'],['N','D'],
    ['N′','D_merge'],['N′','D_merge'],['N′','D_merge'],['N′','D_LLM']
  ])
  main.nodes.push(n('position',566,0,'Pos. Lookup + Interp'),{...boundary('rope','2D RoPE tables',834,327),kind:'Special'})
  main.edges.push({from:'position',to:'posadd',kind:'aux',points:[[638,54],[638,95]],label:'absolute',labelAt:[680,79]})
  main.edges.push({from:'rope',to:'blocks',kind:'aux',points:[[978,354],[1007,354],[1007,122],[978,122]],label:'cos/sin',labelAt:[972,200]})
  return main
}
export function qwenBlockDiagram(graph:QwenGraph,index:number):Diagram {
  const block=graph.blocks[index]
  const lookup=new Map(block.ops.map(op=>[op.id.split('.').slice(1).join('.'),op]))
  const key=(s:string)=>'b'+index+'.'+s
  const nd=pairs(block.external[0].shape,['N','D'])
  const groups=['ln1','qkv','split','rotate','perm','qk','scale','softmax','pv','concat','proj','r1','ln2','fc1','gelu','fc2','r2']
  const labels:Record<string,string>={ln1:'LayerNorm 1',ln2:'LayerNorm 2',rotate:'RoPE · Q / K'}
  const nodes=groups.map((id,i)=>{
    const op=lookup.get(id==='rotate'?'qrope':id)!
    return weighed(op,node(op,...place(i),labels[id]??op.name,key(id)))
  })
  const result=chain('Qwen Pre-Norm Block '+(index+1),nodes,groups.map(id=>qwenPairs(lookup.get(id==='rotate'?'qrope':id)!.outputs[0])))
  result.nodes.push(boundary('input','Block Input',30,0),{...boundary('rope','2D RoPE tables',834,0),kind:'Special'})
  // Leave a dedicated strip above the first row for the residual source.
  for(const n of result.nodes) if(n.id!=='input'&&n.id!=='rope')n.y+=65
  const a=result.nodes.find(n=>n.id===key('r1'))!, b=result.nodes.find(n=>n.id===key('r2'))!
  const p=result.nodes.find(n=>n.id===key('perm'))!, v=result.nodes.find(n=>n.id===key('pv'))!
  result.edges.push({from:'input',to:key('ln1'),label:shape(nd),labelAt:[158,76]})
  result.edges.push({from:'rope',to:key('rotate'),kind:'aux',label:'cos / sin',labelAt:[947,76]})
  result.edges.push({from:key('split'),to:key('perm'),kind:'aux',label:'V bypass',labelAt:[732,173],points:[[638,147],[638,180],[862,180],[862,199]]})
  result.edges.push({from:'input',to:a.id,kind:'residual',label:shape(nd),labelAt:[263,360],points:[[30,27],[10,27],[10,a.y+61],[a.x+122,a.y+61],[a.x+122,a.y+54]]})
  result.edges.push({from:a.id,to:b.id,kind:'residual',points:[[a.x+20,a.y+54],[a.x+20,a.y+74],[17,a.y+74],[17,b.y+27],[b.x,b.y+27]]})
  result.edges.push({from:p.id,to:v.id,kind:'aux',label:'V',labelAt:[963,278],points:[[p.x+144,p.y+27],[994,p.y+27],[994,v.y-19],[v.x+120,v.y-19],[v.x+120,v.y]]})
  result.height+=65
  return result
}
export function detailDiagram(title:string,ops:OperatorSpec[],external:TensorSpec[]):Diagram {
  const nodes=ops.map((op,i)=>weighed(op,node(op,...place(i),op.name,op.id)))
  const byOutput=new Map(ops.flatMap(op=>op.outputs.map(t=>[t.id,{op,t}] as const)))
  const edges:Edge[]=[]
  for(const op of ops) for(const input of op.inputs){
    const parent=byOutput.get(input)
    if(!parent) continue
    const a=nodes.find(n=>n.id===parent.op.id)!,b=nodes.find(n=>n.id===op.id)!
    const adjacent=ops.indexOf(op)-ops.indexOf(parent.op)===1
    if(adjacent) edges.push({from:a.id,to:b.id,label:shape(qwenPairs(parent.t))})
    else {
      const side=a.y===b.y?a.y-13:15+edges.length*2
      const points:[number,number][]=a.x===b.x&&a.y<b.y?[[a.x+24,a.y+54],[b.x+24,b.y]]:a.y===b.y?
        [[a.x+72,a.y],[a.x+72,side],[b.x+72,side],[b.x+72,b.y]]:
        [[a.x+24,a.y+54],[a.x+24,a.y+62],[side,a.y+62],[side,b.y-10],[b.x+24,b.y-10],[b.x+24,b.y]]
      edges.push({from:a.id,to:b.id,kind:'aux',points})
    }
  }
  const inputs=external.length ? ' · '+external.map(t=>t.id).join(', '):''
  return {title:title+inputs,nodes,edges,width:1030,height:Math.max(106,...nodes.map(n=>n.y+78))}
}

