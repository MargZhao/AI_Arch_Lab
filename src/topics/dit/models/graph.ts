import { layout,type OperatorSpec,type Shape,type Work } from '../../../shared/tensor/types.ts'
import { vec,reduce,special,gemm,tensor } from '../../../shared/tensor/work.ts'
import { dimensions,type DitInput } from './config.ts'

export type Category='Attention'|'Projection'|'MLP'|'Conditioning'
export interface GemmFormula { product:string; category:Category; core:boolean }
export function buildDit(input:DitInput) {
  const dim=dimensions(input)
  const {B,A,H,W,N,p,C,O,D,h,d,F,L}=dim
  const state=[A,N,D], condition=[A,D], head=[A,h,N,d], score=[A,h,N,N], row=[A,h,N,1]
  const latent=[B,C,H,W], modelLatent=[A,C,H,W], patchWidth=C*p*p, outputWidth=O*p*p
  const external=[tensor('latent',latent),tensor('timestep',[A]),tensor('class',[A]),tensor('pos.table',[1,N,D],'冻结的二维正弦位置表。')]
  const ops:OperatorSpec[]=[]
  const formulas=new Map<string,GemmFormula>()
  const add=(id:string,name:string,inputs:string[],shape:Shape,work:Work,formula:string,detail:string,group=id,weights?:OperatorSpec['weights'])=>{
    ops.push({id,name,inputs,outputs:[tensor(id,shape)],work,formula,detail,group,weights})
    return id
  }
  const mat=(id:string,name:string,inputs:string[],out:Shape,m:number,n:number,k:number,groups:number,
    info:GemmFormula,formula:string,detail:string,weights?:OperatorSpec['weights'])=>{
    formulas.set(id,info)
    return add(id,name,inputs,out,gemm(m,n,k,groups),formula,detail,id,weights)
  }
  const linear=(id:string,name:string,x:string,rows:number,n:number,k:number,out:Shape,
    mAxis:string,nAxis:string,kAxis:string,category:Category,core=false)=>
    mat(id,name,[x],out,rows,n,k,1,{product:mAxis+' × '+nAxis+' × '+kAxis,category,core},
      String.raw`Y=XW^\top+b`,'权重按 PyTorch [输出, 输入] 保存，bias 作为 GEMM epilogue。',{W:[n,k],b:[n]})
  function silu(id:string,x:string,group=id){
    const exp=add(id+'.exp','Sigmoid · exp(-x)',[x],condition,special('exp',A*D),String.raw`e=\exp(-x)`,'变号并入 Exp 的输入路径。',group)
    const den=add(id+'.den','Sigmoid · Add',[exp],condition,vec(A*D),'a=1+e','逐元素分母。',group)
    const inv=add(id+'.inv','Sigmoid · Reciprocal',[den],condition,special('reciprocal',A*D),String.raw`r=a^{-1}`,'逐元素倒数。',group)
    return add(id,'SiLU',[x,inv],condition,vec(A*D),'y=xr','对样本条件逐通道处理。',group)
  }
  function norm(id:string,x:string){
    const rows=A*N, n=rows*D
    const sum=add(id+'.sum','LN · Sum',[x],[A,N,1],reduce(rows,D),String.raw`s=\sum_i x_i`,'每个 token 沿 D 规约。',id)
    const mean=add(id+'.mean','LN · Mean',[sum],[A,N,1],vec(rows),'m=s/D','D 的倒数视为已知常量。',id)
    const delta=add(id+'.center','LN · Center',[x,mean],state,vec(n),'u=x-m','均值沿 D 广播。',id)
    const square=add(id+'.sq','LN · Square',[delta],state,vec(n),'u^2','逐元素平方。',id)
    const sqSum=add(id+'.variance','LN · Variance Sum',[square],[A,N,1],reduce(rows,D),String.raw`v=\sum_i u_i^2`,'沿 D 规约方差和。',id)
    const eps=add(id+'.eps','LN · Scale + ε',[sqSum],[A,N,1],vec(rows,2),String.raw`v/D+\epsilon`,'ε=10⁻⁶。',id)
    const rsqrt=add(id+'.rsqrt','LN · Rsqrt',[eps],[A,N,1],special('rsqrt',rows),String.raw`r=1/\sqrt{v/D+\epsilon}`,'每 token 一个归一化系数。',id)
    return add(id,'LayerNorm',[delta,rsqrt],state,vec(n),'y=ur','原始 DiT 禁用可训练仿射参数。',id)
  }
  function chunk(id:string,x:string,labels:string[]){
    const outputs=labels.map(label=>tensor(id+'.'+label,condition,'每个样本一个向量，沿 N 广播。'))
    ops.push({id,name:'Split '+labels.length+' vectors',inputs:[x],outputs,work:layout,formula:String.raw`\mathrm{chunk}(v)`,detail:'逻辑分片，理想 Trace 计为零周期。',group:id})
    return outputs.map(t=>t.id)
  }
  function modulate(id:string,x:string,shift:string,scale:string){
    const base=add(id+'.scale','1 + Scale',[scale],condition,vec(A*D),'a=1+s','每样本每通道一次加法。',id)
    return add(id,'Scale / Shift',[x,base,shift],state,vec(A*N*D,2),String.raw`y=x\odot(1+s)+b`,'沿 token 轴广播。每个输出元素一乘一加。',id)
  }
  const source=input.cfg?add('cfg.batch','Duplicate latent',['latent'],modelLatent,layout,String.raw`[z_t;z_t]`,'将条件和无条件分支放入同一次 forward。'):'latent'
  const patch=add('patchify','Patchify',[source],[A,N,patchWidth],layout,String.raw`[A,C,H_l,W_l]\rightarrow[A,N,Cp^2]`,'Conv2d 的等价矩阵视图。实际 kernel 可免去显式展开。')
  const embed=mat('patch','Patch Embedding',[patch],state,A*N,D,patchWidth,1,
    {product:'A × N × D × C × p²',category:'Projection',core:false},
    String.raw`Y=XW_{\mathrm{flat}}^\top+b`,'Conv2d kernel 和 stride 都为 p，无重叠。',{W:[D,C,p,p],b:[D]})
  let x=add('position','Position Add',[embed,'pos.table'],state,vec(A*N*D),'X+E','读取冻结的 2D sin/cos 表，沿 batch 广播后相加。')
  const angles=add('time.angle','Timestep angles',['timestep'],[A,128],vec(A*128),String.raw`\theta=t\omega`,'128 个频率视为常量。','time.sinusoid')
  const sine=add('time.sin','Sin',[angles],[A,128],special('sin',A*128),String.raw`\sin(\theta)`,'时间正弦分量。','time.sinusoid')
  const cosine=add('time.cos','Cos',[angles],[A,128],special('cos',A*128),String.raw`\cos(\theta)`,'时间余弦分量。','time.sinusoid')
  const joined=add('time.sinusoid','Timestep Sin/Cos',[cosine,sine],[A,256],layout,String.raw`[\cos(\theta),\sin(\theta)]`,'拼接得到 F_t=256 维时间编码。','time.sinusoid')
  const t1=linear('time.fc1','Timestep Linear 1',joined,A,D,256,condition,'A','D','F_t','Conditioning')
  const t2=linear('time.fc2','Timestep Linear 2',silu('time.silu',t1),A,D,D,condition,'A','D','D','Conditioning')
  const cls=add('class.embed','Class Embedding',['class'],condition,layout,'E_y[y]','按类别读取可训练表。第 1000 索引是 CFG 的无条件标签。',undefined,{E_y:[1001,D]})
  const cond=add('condition','Condition Addition',[t2,cls],condition,vec(A*D),'c=t_e+y_e','每样本一条条件向量，各层共用。')
  const blocks:{ops:OperatorSpec[];external:ReturnType<typeof tensor>[];input:string;output:string}[]=[]
  for(let i=0;i<L;i++){
    const key=(name:string)=>'b'+i+'.'+name
    const start=ops.length, blockInput=x
    const proj=linear(key('mod'), 'adaLN Modulation',silu(key('silu'),cond),A,6*D,D,[A,6*D],'A','6D','D','Conditioning')
    const [s1,a1,g1,s2,a2,g2]=chunk(key('split'),proj,['shift_msa','scale_msa','gate_msa','shift_mlp','scale_mlp','gate_mlp'])
    const u=modulate(key('msa.affine'),norm(key('ln1'),x),s1,a1)
    const qkv=linear(key('qkv'),'Fused QKV',u,A*N,3*D,D,[A,N,3*D],'A·N','3D','D','Projection',true)
    const qid=key('heads'), [q,k,v]=['Q','K','V'].map(name=>tensor(qid+'.'+name,head))
    ops.push({id:qid,name:'Reshape / Permute',inputs:[qkv],outputs:[q,k,v],work:layout,formula:String.raw`[A,N,3D]\to 3\times[A,h,N,d_h]`,detail:'分离 Q、K、V，按 head 重排。',group:qid})
    const qk=mat(key('qk'),'QKᵀ',[q.id,k.id],score,N,N,d,A*h,{product:'A × h × N × N × d_h',category:'Attention',core:true},String.raw`QK^\top`,'每个样本、每个 head 单独计入资源。所有空间 key 可见。')
    const scaled=add(key('scale'),'Scale',[qk],score,vec(A*h*N*N),String.raw`S^{\prime}=S/\sqrt{d_h}`,'缩放常量已知。')
    const sm=key('softmax'), elems=A*h*N*N, rows=A*h*N
    const max=add(sm+'.max','Reduce Max',[scaled],row,reduce(rows,N),String.raw`m_i=\max_j S^{\prime}_{ij}`,'沿所有 key 做逐行规约。',sm)
    const sub=add(sm+'.sub','Subtract Max',[scaled,max],score,vec(elems),String.raw`z_{ij}=S^{\prime}_{ij}-m_i`,'行最大值沿 key 轴广播。',sm)
    const exp=add(sm+'.exp','Exp',[sub],score,special('exp',elems),String.raw`e_{ij}=\exp(z_{ij})`,'每个分数一个指数。',sm)
    const sum=add(sm+'.sum','Reduce Sum',[exp],row,reduce(rows,N),String.raw`s_i=\sum_j e_{ij}`,'沿 key 求和。',sm)
    const ri=add(sm+'.recip','Reciprocal',[sum],row,special('reciprocal',rows),'r_i=1/s_i','逐行取倒数。',sm)
    const prob=add(sm,'Softmax',[exp,ri],score,vec(elems),'P_{ij}=e_{ij}r_i','教学模型物化完整 P。',sm)
    const pv=mat(key('pv'),'PV',[prob,v.id],head,N,d,N,A*h,{product:'A × h × N × d_h × N',category:'Attention',core:true},'PV','沿 key token 累加。')
    const cat=add(key('concat'),'Head Concat',[pv],state,layout,String.raw`[A,h,N,d_h]\rightarrow[A,N,D]`,'重排并合并 head，教学模型视为零周期。')
    const out=linear(key('proj'),'Attention Output',cat,A*N,D,D,state,'A·N','D','D','Projection',true)
    const gate1=add(key('msa.gate'),'MSA Gate',[out,g1],state,vec(A*N*D),String.raw`g_{\rm msa}\odot O`,'沿 N 广播后乘分支输出。')
    const res1=add(key('r1'),'Residual Add 1',[x,gate1],state,vec(A*N*D),'X+G','等待主分支与跳连。')
    const u2=modulate(key('mlp.affine'),norm(key('ln2'),res1),s2,a2)
    const f1=linear(key('fc1'),'MLP Linear 1',u2,A*N,F,D,[A,N,F],'A·N','D_{ff}','D','MLP',true)
    const g=key('gelu')
    const arg=add(g+'.arg','GELU · Tanh Argument',[f1],[A,N,F],vec(A*N*F,5),String.raw`a=\sqrt{2/\pi}(x+0.044715x^3)`,'逐元素构造近似 GELU 的输入。',g)
    const tanh=add(g+'.tanh','Tanh',[arg],[A,N,F],special('tanh',A*N*F),String.raw`\tanh(a)`,'源码使用 GELU tanh 近似。',g)
    const act=add(g,'GELU',[f1,tanh],[A,N,F],vec(A*N*F,3),'y=0.5x(1+u)','乘回输入，完成 GELU。',g)
    const f2=linear(key('fc2'),'MLP Linear 2',act,A*N,D,F,state,'A·N','D','D_{ff}','MLP',true)
    const gate2=add(key('mlp.gate'),'MLP Gate',[f2,g2],state,vec(A*N*D),String.raw`g_{\rm mlp}\odot F`,'沿 N 广播后乘 MLP 输出。')
    x=add(key('r2'),'Residual Add 2',[res1,gate2],state,vec(A*N*D),'X_1+G','跳连来自第一次残差输出。')
    blocks.push({ops:ops.slice(start),external:[tensor(blockInput,state),tensor(cond,condition)],input:blockInput,output:x})
  }
  const fm=linear('final.mod','Final adaLN Projection',silu('final.silu',cond),A,2*D,D,[A,2*D],'A','2D','D','Conditioning')
  const [shift,scale]=chunk('final.split',fm,['shift','scale'])
  const final=modulate('final.affine',norm('final.ln',x),shift,scale)
  const predict=linear('final.linear','Final Linear Projection',final,A*N,outputWidth,D,[A,N,outputWidth],'A·N','p²·C_{out}','D','Projection')
  const out=add('unpatch','Unpatchify',[predict],[A,O,H,W],layout,String.raw`[A,N,p^2C_{out}]\to[A,C_{out},H_l,W_l]`,'将 patch 重排回 latent 网格。learn_sigma 开启时输出包含噪声及方差相关通道。')
  const forward=ops.slice()
  const eps=input.cfg?add('cfg','CFG · First 3 Channels',[out],latent,vec(B*3*H*W,3),String.raw`\hat\epsilon=\epsilon_u+w(\epsilon_c-\epsilon_u)`,'前三通道遵循官方复现实作，其余 ε 通道取条件分支。方差通道不参与教学 DDIM。'):
    add('epsilon','Select ε Channels',[out],latent,layout,String.raw`\hat\epsilon=\mathrm{prediction}_{:C}`,'选择前 C 个噪声预测通道。η=0 的 DDIM 不读取学习方差。')
  const output=add('scheduler','DDIM Scheduler',['latent',eps,'timestep'],latent,vec(B*C*H*W,3),String.raw`z_s=a_{t,s}z_t+b_{t,s}\hat\epsilon`,'η=0、无 clipping。每个 latent 元素两乘一加；标量系数由 schedule 预计算。下一步等待此输出。')
  return {ops,forward,external,blocks,formulas,dim,output}
}
export type DitGraph=ReturnType<typeof buildDit>

