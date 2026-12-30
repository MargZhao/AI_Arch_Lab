import { node,type Node,type Diagram,type Edge } from '../../shared/diagram/viewer.ts'
import type { OperatorSpec,TensorSpec } from '../../shared/tensor/types.ts'
import { shape } from '../../shared/tensor/types.ts'
import type { CnnGraph } from './models/dag.ts'

function axes(t:TensorSpec){
  const size=t.shape.length
  if(t.id.startsWith('decode.')){
    if(size===4)return ['B','4','A',t.shape[3]===1?'1':'bins']
    if(/\.(boxes|projection)$/.test(t.id))return ['B','4','A']
    if(/\.class-/.test(t.id))return ['B','classes','A']
    if(t.id.endsWith('.box-logits'))return ['B','4*bins','A']
    return ['B',t.id.endsWith('.output')?'4+classes':'4*bins+classes','A']
  }
  if(size===3&&t.id.endsWith('.flatten')&&t.id.startsWith('detect-'))return ['B','4*bins+classes','A_level']
  if(size===4){
    if(/\.(q|k|v|pv)$/.test(t.id))return ['A_win','h','T','d_h']
    if(/\.(qk|scale|relative-bias|mask|max|center|exp|sum|recip|softmax)$/.test(t.id))return ['A_win','h','T_q',t.shape[3]===1?'1':'T_k']
    return ['B','C','H','W']
  }
  if(size===3)return /\.(qkv|partition|heads|output)$/.test(t.id)?['A_win','T',t.id.endsWith('.qkv')?'3D':'D']:['B','N','D']
  return size===2?['B',/\.(fc|classifier|classes)$/.test(t.id)?'classes':'D']:['D']
}
export const tensorLabel=(t:TensorSpec,numeric:boolean)=>{
  if(numeric)return shape(t.shape)
  return shape(axes(t))
}
export function weightLabel(key:string,op:OperatorSpec,numeric:boolean){
  const w=op.weights?.[key]
  if(!w)return ''
  if(numeric)return shape(w)
  if(key==='bias'&&w.length>1)return shape(w.length===3?['h','2w−1','2w−1']:['offsets','h'])
  if(w.length===4&&op.name==='Transposed Conv')return '[Cin, Cout/G, Kh, Kw]'
  return shape(w.length===4?key==='W_fixed'?['1','bins','1','1']:['Cout','Cin/G','Kh','Kw']:w.length===2?['Dout','Din']:['C'])
}
export type Level='model'|'stage'|'block'
export function groupedOps(graph:CnnGraph,level:Level,stage:string,block:string){
  return graph.ops.filter(op=>level==='model'||(level==='stage'?graph.meta.get(op.id)!.stage===stage:graph.meta.get(op.id)!.block===block))
}
export function modelDiagram(graph:CnnGraph,level:Level,stage:string,block:string,numeric:boolean,title:string){
  const ops=groupedOps(graph,level,stage,block)
  const mapping=new Map<string,string>()
  const groups=new Map<string,OperatorSpec[]>()
  for(const op of ops){
    const m=graph.meta.get(op.id)!
    const id=level==='model'?m.stage:level==='stage'?m.block:op.id
    mapping.set(op.id,id)
    const group=groups.get(id)??[]
    group.push(op);groups.set(id,group)
  }
  const producer=new Map(graph.ops.flatMap(op=>op.outputs.map(t=>[t.id,op.id] as const)))
  const nodes:Node[]=[]
  const keys=[...groups.keys()]
  const width=1080,rowSize=4,rowStep=148
  for(const [i,id] of keys.entries()){
    const row=Math.floor(i/rowSize),col=row%2?rowSize-1-i%rowSize:i%rowSize
    const x=33+col*286,y=25+row*rowStep
    const group=groups.get(id)!
    if(level==='block'){
      const op=group[0]
      const k=Object.keys(op.weights??{})[0]
      const n=node(op,x,y,op.name,id)
      n.note=k?k+' '+weightLabel(k,op,numeric):undefined
      nodes.push(n)
    }else{
      const child=new Set(group.map(op=>graph.meta.get(op.id)!.block)).size
      nodes.push({id,label:id,x,y,kind:'Stage',note:level==='model'&&child>1?child+' blocks':group.length+' ops'})
    }
  }
  const byNode=new Map(nodes.map((n,i)=>[n.id,{n,i}]))
  const edges:Edge[]=[]
  const seen=new Set<string>()
  for(const op of ops){
    const to=mapping.get(op.id)!
    for(const input of op.inputs){
      const from=mapping.get(producer.get(input)??'')
      if(!from||from===to||seen.has(from+'→'+to))continue
      seen.add(from+'→'+to)
      const a=byNode.get(from)!, b=byNode.get(to)!
      const immediate=a.i+1===b.i
      const label=tensorLabel(graph.tensors.get(input)!,numeric)
      if(immediate){edges.push({from,to,label});continue}
      const ax=a.n.x+50,bx=b.n.x+100
      const rail=a.n.y+68+(edges.length%5)*8
      const dest=b.n.y-18-(edges.length%3)*8
      const side=a.n.x<b.n.x?1058:17
      const points:[number,number][]=a.n.y===b.n.y?
        [[ax,a.n.y+54],[ax,rail],[bx,rail],[bx,b.n.y+54]]:
        [[ax,a.n.y+54],[ax,rail],[side,rail],[side,dest],[bx,dest],[bx,b.n.y]]
      edges.push({from,to,points,kind:graph.meta.get(op.id)!.type==='Residual'?'residual':'aux',
        label:a.n.y===b.n.y?label:undefined,labelAt:[(ax+bx)/2,rail-3]})
    }
  }
  const bound=ops.find(op=>op.inputs.some(id=>!mapping.has(producer.get(id)??'')))
  if(bound){
    const t=graph.tensors.get(bound.inputs.find(id=>!mapping.has(producer.get(id)??''))!)!
    const first=nodes[0]
    const y=first.y+82
    nodes.push({id:'input-boundary',label:level==='model'?'Image Input':'Block / Stage Input',x:33,y,kind:'Layout',note:tensorLabel(t,numeric)})
    edges.push({from:'input-boundary',to:first.id,points:[[80,y],[80,y-14],[68,y-14],[68,79]]})
  }
  return {diagram:{title:title+' '+level,width,height:Math.max(...nodes.map(n=>n.y))+98,nodes,edges} as Diagram,mapping,groups}
}

