import { chain,node,type Diagram,type Edge,type Node } from '../../../shared/diagram/viewer.ts'
import { shape,type Shape,type TensorSpec } from '../../../shared/tensor/types.ts'
import type { DitGraph } from '../models/graph.ts'

const box=(id:string,label:string,x:number,y:number,kind='Layout'):Node=>({id,label,x,y,kind})
const simple=(title:string,items:string[],width=1130)=>chain(title,items.map((name,i)=>box('stage.'+i,name,24+i*184,25,i%2?'Stage':'Layout')),[],width)
export const training=simple('DiT training',['Image','VAE Encoder','Clean Latent','Sample t + Noise','Noisy Latent','DiT','Loss'],1290)
export const sampling=simple('DiT inference',['Random Noise','DiT','Scheduler','Repeat Steps','VAE Decoder','Generated Image'])
sampling.edges.push({from:'stage.3',to:'stage.1',kind:'residual',label:'next latent + t',labelAt:[465,111],points:[[648,79],[648,96],[280,96],[280,79]]})
sampling.height=124
export const system:Diagram={
  ...simple('DiT generation system',['Noise Init','DiT','Scheduler','VAE Decoder','Generated Image'],1000),
  height:238
}
system.nodes.push(box('timestep','Timestep / Class',208,166,'Elementwise'),box('text','Text',576,166),box('text.encoder','Text Encoder',392,166,'Stage'))
system.edges.push({from:'timestep',to:'stage.1',kind:'aux',label:'[B, D]'}, {from:'text',to:'text.encoder'},
  {from:'text.encoder',to:'stage.1',kind:'aux',label:'文本扩展',labelAt:[408,128],points:[[464,166],[464,139],[301,139],[301,79]]},
  {from:'stage.2',to:'stage.1',kind:'residual',label:'next latent',labelAt:[373,104],points:[[464,79],[464,111],[251,111],[251,79]]})

export type View='system'|'forward'|'block'|'adaln'|'attention'|'mlp'|'norm'|'softmax'
const xs=[33,319,605,891]
function place(i:number){
  const row=Math.floor(i/4)
  return [xs[row%2?3-i%4:i%4],23+row*112] as const
}
export function ditAxes(t:TensorSpec) {
  const id=t.id
  if(id==='latent'||id==='cfg'||id==='epsilon'||id==='scheduler')return ['B','C','H_l','W_l']
  if(id==='cfg.batch'||id==='unpatch')return ['A',id==='unpatch'?'C_out':'C','H_l','W_l']
  if(id==='pos.table')return ['A_pos','N','D']
  if(t.shape.length===4)return ['A','h','N_q',/\.(qk|scale|softmax)(\.|$)/.test(id)?(/\.softmax\.(max|sum|recip)$/.test(id)?'R':'N_k'):'d_h']
  if(t.shape.length===1)return ['A']
  if(t.shape.length===2){
    return ['A',id==='time.sinusoid'?'F_t':/^time\.(angle|sin|cos)$/.test(id)?'F_t/2':/\.mod$/.test(id)?(id.startsWith('final')?'2D':'6D'):'D']
  }
  return ['A','N',id==='patchify'?'Cp²':id==='final.linear'?'p²C_out':id.endsWith('.qkv')?'3D':/\.(fc1|gelu)(\.|$)/.test(id)&&!id.startsWith('time')?'D_ff':t.shape[2]===1?'R':'D']
}
export function labelled(t:TensorSpec,numeric:boolean):Shape {
  const axes=ditAxes(t)
  return numeric?t.shape.map((v,i)=>axes[i]+':'+v):axes
}
export function weightAxes(key:string,dims:Shape){
  if(key==='E_y')return ['Classes','D']
  return dims.length===4?['D','C','p_h','p_w']:dims.length===2?['C_out','C_in']:['C_out']
}
export function diagramFor(graph:DitGraph,view:View,layer:number,group?:string):Diagram {
  if(view==='system')return system
  const b=(id:string)=>'b'+layer+'.'+id
  const byId=new Map(graph.ops.map(op=>[op.id,op]))
  const numeric=view!=='forward'
  const lookupTensor=(id:string)=>byId.get(id)?.outputs[0]??graph.external.find(t=>t.id===id)
  const named=(id:string,x:number,y:number,alias?:string):Node=>{
    const op=byId.get(id)
    if(!op)return box(id,alias??id,x,y,'Stage')
    const n=node(op,x,y,alias??op.name,id)
    const param=Object.entries(op.weights??{})[0]
    if(param)n.note=param[0]+' '+shape(numeric?param[1].map((v,i)=>weightAxes(...param)[i]+':'+v):weightAxes(...param))
    return n
  }
  const seq=(title:string,ids:string[],labels:Record<string,string>={})=>chain(title,ids.map((id,i)=>named(id,...place(i),labels[id])),
    ids.map(id=>{const t=lookupTensor(id);return t?labelled(t,numeric):id==='stack'?['A','N','D']:undefined}),1080)
  if(view==='forward'){
    const hasCfg=byId.has('cfg')
    const q=seq('Single DiT Forward',['latent',...(hasCfg?['cfg.batch']:[]),'patchify','patch','position','stack','final.affine','final.linear','unpatch',hasCfg?'cfg':'epsilon','scheduler'],
      {latent:'Noisy Latent',stack:'DiT Blocks × L','final.affine':'Final Adaptive LN',scheduler:'DDIM Scheduler',cfg:'CFG → ε'})
    const c=named('condition',890,365)
    q.nodes.push(c)
    q.height=445
    const stack=q.nodes.find(n=>n.id==='stack')!
    const final=q.nodes.find(n=>n.id==='final.affine')!
    q.edges.push({from:'condition',to:'stack',kind:'aux',points:[[1034,392],[1055,392],[1055,118],[stack.x+96,118],[stack.x+96,135]],label:'[A, D]',labelAt:[1043,354]})
    q.edges.push({from:'condition',to:'final.affine',kind:'aux',points:[[890,392],[874,392],[874,220],[final.x+96,220],[final.x+96,189]],label:'[A, D]',labelAt:[(874+final.x+96)/2,212]})
    return q
  }
  if(view==='attention'){
    const q=seq('Attention operands',['qkv','heads','qk','scale','softmax','pv','concat','proj'].map(b))
    q.edges.push({from:b('heads'),to:b('pv'),kind:'aux',label:'V',labelAt:[486,108],points:[[390,77],[390,109],[690,109],[690,135]]})
    return q
  }
  if(view==='mlp')return seq('DiT feed-forward',['fc1','gelu','fc2'].map(b))
  if(view==='norm'||view==='softmax'){
    const id=group??b(view==='norm'?'ln1':'softmax')
    const members=graph.ops.filter(op=>op.group===id)
    const q=seq(view==='norm'?'LayerNorm math':'Softmax math',members.map(op=>op.id))
    const byTensor=new Map(members.flatMap((op,i)=>op.outputs.map(t=>[t.id,{t,i}] as const)))
    const edges:Edge[]=[]
    for(const [i,op] of members.entries()){
      for(const input of op.inputs){
        const from=byTensor.get(input)
        if(!from)continue
        const a=q.nodes[from.i], b=q.nodes[i]
        const label=shape(labelled(from.t,true))
        if(i===from.i+1)edges.push({from:a.id,to:b.id,label})
        else {
          const track=a.y+67
          const side=b.x<=a.x?16:1060
          edges.push({from:a.id,to:b.id,kind:'aux',points:a.y===b.y?
            [[a.x+40,a.y+54],[a.x+40,track],[b.x+40,track],[b.x+40,b.y+54]]:
            [[a.x+35,a.y+54],[a.x+35,track],[side,track],[side,b.y+66],[b.x+35,b.y+66],[b.x+35,b.y+54]]})
        }
      }
    }
    return {...q,edges,height:q.height+12}
  }
  if(view==='adaln'){
    const tokens=['shift_msa','scale_msa','gate_msa','shift_mlp','scale_mlp','gate_mlp']
    const q=seq('adaLN-Zero conditioning',['time.fc2','class.embed','condition',b('silu'),b('mod'),b('split')],
      {'time.fc2':'Timestep Embedding','class.embed':'Class Embedding'})
    q.edges.shift()
    q.edges.push({from:'time.fc2',to:'condition',kind:'aux',points:[[104,77],[104,105],[675,105],[675,77]],label:shape(labelled(lookupTensor('time.fc2')!,true)),labelAt:[423,97]})
    const nodes=tokens.map((token,i)=>({...box(b('split')+'.'+token,token,27+i*172,285,i%3===2?'Elementwise':'Layout'),note:'[A:'+graph.dim.A+', D:'+graph.dim.D+']'}))
    q.nodes.push(...nodes)
    for(const [i,n] of nodes.entries()){
      const sx=623+i*21
      q.edges.push({from:b('split'),to:n.id,kind:'aux',points:[[sx,189],[sx,216+i*9],[n.x+72,216+i*9],[n.x+72,285]]})
    }
    const uses=[
      named(b('msa.affine'),113,408,'MSA LN · Shift/Scale'),
      named(b('msa.gate'),371,408,'MSA → Gate → Add'),
      named(b('mlp.affine'),629,408,'MLP LN · Shift/Scale'),
      named(b('mlp.gate'),887,408,'MLP → Gate → Add')
    ]
    q.nodes.push(...uses)
    for(const [i,n] of nodes.entries()){
      const target=uses[[0,0,1,2,2,3][i]]
      const fromX=n.x+72,toX=target.x+([0,1,3,4].includes(i)?(i%3===0?53:92):72)
      const track=360+(i%3)*11
      q.edges.push({from:n.id,to:target.id,kind:'aux',points:[[fromX,339],[fromX,track],[toX,track],[toX,408]]})
    }
    q.height=488
    return q
  }
  const ids=['ln1','msa.affine','proj','msa.gate','r1','ln2','mlp.affine','fc2','mlp.gate','r2'].map(b)
  const q=seq('DiT residual block',ids,{[b('proj')]:'Self-Attention ↗',[b('fc2')]:'MLP ↗'})
  const bn=q.nodes.find(n=>n.id===b('r1'))!
  q.nodes.push(box('block.input','Block Input',33,370),named('condition',319,370),named(b('mod'),605,370,'adaLN Modulation ↗'),named(b('split'),891,370))
  q.edges.push({from:'block.input',to:b('ln1'),points:[[33,397],[15,397],[15,50],[33,50]]},
    {from:'block.input',to:bn.id,kind:'residual',points:[[33,387],[8,387],[8,103],[1000,103],[1000,135]]},
    {from:bn.id,to:b('r2'),kind:'residual',points:[[1035,162],[1050,162],[1050,225],[390,225],[390,247]]},
    {from:'condition',to:b('mod'),label:'[A, D]',kind:'aux'},
    {from:b('mod'),to:b('split'),label:'[A, 6D]',kind:'aux'},
    {from:b('split'),to:b('msa.gate'),label:'gate_msa',kind:'aux',labelAt:[1003,339],points:[[1035,397],[1068,397],[1068,50],[1035,50]]})
  q.height=446
  return q
}

