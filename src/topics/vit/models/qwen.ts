import { layout, type OperatorSpec, type Shape, type Work } from '../../../shared/tensor/types.ts'
import { gemm, reduce, special, tensor, vec } from '../../../shared/tensor/work.ts'
export { gemm, reduce, special, tensor, vec } from '../../../shared/tensor/work.ts'
export interface ModelConfig {
  depth:number; hidden:number; heads:number; ff:number; patch:number; temporal:number
  merge:number; output:number; channels:number; positions:number; activation:string
}
export const model: ModelConfig = {depth:12,hidden:768,heads:12,ff:3072,patch:16,temporal:2,merge:2,output:1024,channels:3,positions:2304,activation:'gelu_pytorch_tanh'}
export const processor = {min:65536,max:16777216}
export interface ImageInput { height:number; width:number; keep224:boolean }
const roundEven = (n:number) => n%1===0.5 ? 2*Math.round((n-0.5)/2) : Math.round(n)
export function imageGeometry(input:ImageInput) {
  const {height,width} = input
  if (![height,width].every(n=>Number.isInteger(n)&&n>0) || Math.max(height,width)/Math.min(height,width)>200) throw Error('请输入正整数尺寸，长宽比至多为 200。')
  const factor = model.patch*model.merge
  const min = input.keep224 ? 224**2 : processor.min
  let H = roundEven(height/factor)*factor, W = roundEven(width/factor)*factor
  if (H*W > processor.max) {
    const beta = Math.sqrt(height*width/processor.max)
    H = Math.max(factor,Math.floor(height/beta/factor)*factor)
    W = Math.max(factor,Math.floor(width/beta/factor)*factor)
  } else if (H*W < min) {
    const beta = Math.sqrt(min/(height*width))
    H = Math.ceil(height*beta/factor)*factor
    W = Math.ceil(width*beta/factor)*factor
  }
  const gh = H/model.patch, gw = W/model.patch
  return {H,W,gh,gw,N:gh*gw,merged:gh*gw/model.merge**2}
}
export function buildQwen(input:ImageInput) {
  const geometry = imageGeometry(input)
  const {N,merged,gh,gw} = geometry
  const {hidden:D,heads:h,ff,temporal,patch,channels,merge,output,depth,positions} = model
  const d = D/h, packed = channels*temporal*patch**2, mergedD = D*merge**2
  const nd = [N,D], hd = [1,h,N,d], scores = [1,h,N,N], rows = [1,h,N,1]
  const ops:OperatorSpec[] = []
  const add = (id:string,name:string,inputs:string[],dims:Shape,work:Work,formula:string,detail:string,group=id,weights?:OperatorSpec['weights']) => {
    ops.push({id,name,inputs,outputs:[tensor(id,dims,work.kind==='Layout'?'逻辑视图。实际 stride、拷贝或重排取决于消费者。':undefined)],work,formula,detail,group,weights})
    return id
  }
  function linear(id:string,name:string,x:string,m:number,n:number,k:number,group=id,detail='按输出通道存储权重，bias 以教学 GEMM epilogue 表示。') {
    return add(id,name,[x],[m,n],gemm(m,n,k),String.raw`Y=XW^\top+b`,detail,group,{W:[n,k],b:[n]})
  }
  function norm(prefix:string,x:string) {
    const [m,k] = nd
    const meanSum = add(prefix+'.sum','Sum', [x],[m,1],reduce(m,k),String.raw`s=\sum_i x_i`,'沿隐藏维规约。',prefix)
    const mean = add(prefix+'.mean','Mean',[meanSum],[m,1],vec(m),String.raw`\mu=s/D`,'乘隐藏维倒数。',prefix)
    const delta = add(prefix+'.center','Center',[x,mean],nd,vec(m*k),String.raw`z=x-\mu`,'均值沿 D 广播。',prefix)
    const square = add(prefix+'.square','Square',[delta],nd,vec(m*k),'z^2','逐元素平方。',prefix)
    const varianceSum = add(prefix+'.varsum','Variance sum',[square],[m,1],reduce(m,k),String.raw`s_v=\sum_i z_i^2`,'每个 token 独立规约。',prefix)
    const variance = add(prefix+'.var','Variance + ε',[varianceSum],[m,1],vec(m,2),String.raw`v=s_v/D+\epsilon`,'有偏方差，ε = 10⁻⁶。',prefix)
    const inv = add(prefix+'.rsqrt','Rsqrt',[variance],[m,1],special('rsqrt',m),String.raw`r=1/\sqrt{v}`,'每个 token 一个比例。',prefix)
    const normalized = add(prefix+'.normalize','Normalize',[delta,inv],nd,vec(m*k),'u=z r','r 沿隐藏维广播。',prefix)
    return add(prefix,'LayerNorm',[normalized],nd,vec(m*k,2),String.raw`y=\gamma u+\beta`,'仿射参数沿 token 广播。源码调用 nn.LayerNorm，Trace 拆解为教学子操作。',prefix,{γ:[k],β:[k]})
  }
  function gelu(prefix:string,x:string,m:number,k:number,exact=false) {
    const pre = add(prefix+'.arg',exact?'Erf argument':'Tanh argument',[x],[m,k],vec(m*k,exact?1:5),
      exact ? String.raw`a=x/\sqrt{2}` : String.raw`a=\sqrt{2/\pi}(x+0.044715x^3)`,'将特殊函数输入构造为逐元素算术。',prefix)
    const act = add(prefix+'.sfu',exact?'Erf':'Tanh',[pre],[m,k],special(exact?'erf':'tanh',m*k),exact?String.raw`\operatorname{erf}(a)`:String.raw`\tanh(a)`,'SFU 吞吐及延迟独立配置。',prefix)
    return add(prefix,exact?'GELU · erf':'GELU · tanh',[x,act],[m,k],vec(m*k,3),String.raw`y=0.5x(1+f(a))`,'源码中的单个激活函数按数学关系拆为向量与 SFU 子操作。',prefix)
  }
  const external = [tensor('pixels',[N,packed],'按 merge-block 顺序排列，每行按 C/T/P/P 展平。'),tensor('grid',[1,3],'image_grid_thw，整型元数据。')]
  const pe = add('patch','Patch Conv3d',['pixels'],nd,gemm(N,D,packed),String.raw`Y=XW_{\rm flat}^{\top}+b`,'卷积 kernel=stride=(2,16,16)，每行先 view 为单个 3D patch，卷积输出 [N,D,1,1,1]，再展平。',undefined,{W:[D,channels,temporal,patch,patch],b:[D]})
  const pos = add('position','Position interpolation',['grid'],nd,vec(N*D,7),String.raw`e_{r,c}=\sum_{j=1}^{4}\alpha_j E_{i_j}`,'查表：从 48×48 可学习网格读取四个邻点的向量。计算：每个输出元素做 4 次乘法和 3 次加法，再按 2×2 merge-block 顺序排列。索引和插值系数视为形状元数据。与 patch 激活相加是后续 Position Add 的计算。',undefined,{E:[positions,D]})
  let x = add('posadd','Position Add',[pe,pos],nd,vec(N*D),'X+E','绝对位置向量在进入 blocks 前相加。')
  const angle = add('rope.angle','2D rotary angles',['grid'],[N,d/2],vec(Math.max(gh,gw)*d/4),String.raw`\theta_{p,j}=p\,10000^{-2j/(d_h/2)}`,'先构造坐标×频率表，再分别索引行列并拼接，共 d_h/2 个角度；重复拼接后计算 cos/sin。','rope')
  const cos = add('rope.cos','Cos',[angle],[N,d],special('cos',N*d),String.raw`\cos([\theta,\theta])`,'共享给各层 Q/K。','rope')
  const sin = add('rope.sin','Sin',[angle],[N,d],special('sin',N*d),String.raw`\sin([\theta,\theta])`,'共享给各层 Q/K。','rope')
  const blocks = []
  for (let i=0;i<depth;i++) {
    const start = ops.length, source = x
    const key = (suffix:string) => 'b'+i+'.'+suffix
    const ln = norm(key('ln1'),source)
    const qkv = linear(key('qkv'),'Fused QKV',ln,N,3*D,D,key('qkv'),'源码单个 nn.Linear 同时产生 Q、K、V；bias 视为 GEMM epilogue。')
    const qkvLayout = key('split')
    const [q,k,v] = ['Q','K','V'].map(name=>tensor(qkvLayout+'.'+name,[N,h,d],'按 [N,3,h,d_h] 分离 Q/K/V，可能含非连续 stride。'))
    ops.push({id:qkvLayout,name:'Reshape / Split',inputs:[qkv],outputs:[q,k,v],work:layout,formula:String.raw`[N,3D]\to[N,3,h,d_h]`,detail:'按 [N,3,h,d_h] reshape、permute 后 unbind。',group:qkvLayout})
    const qr = add(key('qrope'),'RoPE · Q',[q.id,cos,sin],[N,h,d],vec(N*D,3),String.raw`Q\cos\theta+\operatorname{rotateHalf}(Q)\sin\theta`,'cos/sin 的 [N,1,d_h] 形状沿头数广播；源码内部用浮点计算后转回原 dtype。',key('rotate'))
    const kr = add(key('krope'),'RoPE · K',[k.id,cos,sin],[N,h,d],vec(N*D,3),String.raw`K\cos\theta+\operatorname{rotateHalf}(K)\sin\theta`,'Q 和 K 共享位置输入，V 不旋转。变号视为向量乘的一部分。',key('rotate'))
    const perm = key('perm')
    const [qh,kh,vh] = ['Q','K','V'].map(name=>tensor(perm+'.'+name,hd,'transpose token/head，再加入大小为 1 的轴。'))
    ops.push({id:perm,name:'Permute Heads',inputs:[qr,kr,v.id],outputs:[qh,kh,vh],work:layout,formula:String.raw`[N,h,d_h]\to[1,h,N,d_h]`,detail:'对旋转后的 Q/K 和原始 V 调换 token/head 逻辑轴，再增加前导维。',group:perm})
    const score = add(key('qk'),'QKᵀ',[qh.id,kh.id],scores,gemm(N,N,d,h),String.raw`S_i=Q_iK_i^\top`,'单张图的 segment 是 [0,N]，全局双向、无 causal mask；多段输入按 cu_seqlens 隔离。')
    const scale = add(key('scale'),'Scaling',[score],scores,vec(h*N*N),String.raw`S^\prime=S/\sqrt{d_h}`,'缩放常量为 1/8。')
    const soft = key('softmax')
    const max = add(soft+'.max','Reduce Max',[scale],rows,reduce(h*N,N),String.raw`m_i=\max_j S^\prime_{ij}`,'沿 key token 维规约。',soft)
    const sub = add(soft+'.sub','Subtract Max',[scale,max],scores,vec(h*N*N),String.raw`z_{ij}=S^\prime_{ij}-m_i`,'max 沿 key 维广播。',soft)
    const exp = add(soft+'.exp','Exp',[sub],scores,special('exp',h*N*N),String.raw`e_{ij}=\exp(z_{ij})`,'稳定 Softmax 的指数阶段。',soft)
    const sum = add(soft+'.sum','Reduce Sum',[exp],rows,reduce(h*N,N),String.raw`s_i=\sum_j e_{ij}`,'沿 key token 维规约。',soft)
    const reciprocal = add(soft+'.recip','Reciprocal',[sum],rows,special('reciprocal',h*N),String.raw`r_i=1/s_i`,'每个 query 和 head 一个倒数。',soft)
    const prob = add(soft,'Softmax',[exp,reciprocal],scores,vec(h*N*N),String.raw`A_{ij}=e_{ij}r_i`,'教学 Trace 显式物化概率。源码调用 attention backend，可融合且无需物化。',soft)
    const pv = add(key('pv'),'PV',[prob,vh.id],hd,gemm(N,d,N,h),String.raw`Z_i=A_iV_i`,'以 key token 为 K。必须等概率与 V 就绪。')
    const concat = add(key('concat'),'Head Concat',[pv],nd,layout,String.raw`[1,h,N,d_h]\to[N,D]`,'教学零成本；源码会 reshape 和 contiguous，是否复制取决于物理布局。')
    const proj = linear(key('proj'),'Output Projection',concat,N,D,D)
    const r1 = add(key('r1'),'Residual Add 1',[source,proj],nd,vec(N*D),String.raw`X+\mathrm{Attention}(\mathrm{LN}(X))`,'等待跳连及 Attention 投影。')
    const ln2 = norm(key('ln2'),r1)
    const fc1 = linear(key('fc1'),'FFN Linear 1',ln2,N,ff,D)
    const act = gelu(key('gelu'),fc1,N,ff)
    const fc2 = linear(key('fc2'),'FFN Linear 2',act,N,D,ff)
    x = add(key('r2'),'Residual Add 2',[r1,fc2],nd,vec(N*D),String.raw`U+\mathrm{MLP}(\mathrm{LN}(U))`,'等待 FFN 和第一条残差的输出。')
    const blockOps = ops.slice(start)
    const blockExternal = [tensor(source,nd),tensor(cos,[N,d]),tensor(sin,[N,d])]
    blocks.push({ops:blockOps,external:blockExternal,output:x})
  }
  const premerge = norm('merge.ln',x)
  const shuffle = add('merge.pack','2 × 2 Pack',[premerge],[merged,mergedD],layout,String.raw`[N,D]\to[N/4,4D]`,'Processor 已将同一 2×2 block 的四行相邻存放，LayerNorm 逐 patch 做在 view 前。')
  const m1 = linear('merge.fc1','Merger Linear 1',shuffle,merged,mergedD,mergedD)
  const mg = gelu('merge.gelu',m1,merged,mergedD,true)
  const last = linear('merge.fc2','Merger Linear 2',mg,merged,output,mergedD)
  return {ops,external,blocks,geometry,output:last}
}

