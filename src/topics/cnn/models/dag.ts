import { layout,type OperatorSpec,type Shape,type TensorSpec,type Work } from '../../../shared/tensor/types.ts'
import { gemm,reduce,special,tensor,vec } from '../../../shared/tensor/work.ts'
import { convolution,numel,type ConvConfig,type ImageShape } from './conv.ts'

export interface ModelInput {height:number;width:number;batch:number;classes:number}
export type Branch='cnn'|'attention'
export interface OpMeta { stage:string; block:string; type:string; symbol:string; substitution:string; move?:boolean; branch?:Branch; depthwise?:boolean; conv?:ConvConfig }
export interface CnnGraph {ops:OperatorSpec[]; external:TensorSpec[]; tensors:Map<string,TensorSpec>; meta:Map<string,OpMeta>; output:string}
export class Net {
  readonly ops:OperatorSpec[]=[]
  readonly meta=new Map<string,OpMeta>()
  readonly tensors=new Map<string,TensorSpec>()
  readonly external:TensorSpec[]
  stage='Stem'
  block='Stem'
  branch:Branch|undefined
  constructor(input:ModelInput){
    this.external=[tensor('image',[input.batch,3,input.height,input.width])]
    this.tensors.set('image',this.external[0])
  }
  at(stage:string,block=stage){this.stage=stage;this.block=block}
  dims(id:string){return this.tensors.get(id)!.shape as readonly number[]}
  nchw(id:string){return this.dims(id) as ImageShape}
  add(key:string,name:string,inputs:string[],dims:Shape,work:Work,formula:string,detail:string,extra:Partial<OpMeta>={},weights?:OperatorSpec['weights']){
    const id=this.block+'.'+key
    const t=tensor(id,dims)
    this.ops.push({id,name,inputs,outputs:[t],work,formula,detail,weights,group:this.block})
    this.tensors.set(id,t)
    const symbol=work.kind==='Elementwise'?'E × passes':work.kind==='Reduction'?'rows × (width − 1)':work.kind==='Special'?'E × '+work.fn:work.kind==='Layout'?'E_out elements':'groups × M × N × K'
    const substitution=work.kind==='Elementwise'?work.elements+' × '+work.passes:work.kind==='Reduction'?work.rows+' × ('+work.width+' − 1)':work.kind==='Special'?String(work.elements):work.kind==='Layout'?String(numel(dims)):work.groups+' × '+work.m+' × '+work.n+' × '+work.k
    this.meta.set(id,{stage:this.stage,block:this.block,type:work.kind,symbol,substitution,branch:this.branch,...extra})
    return id
  }
  conv(key:string,x:string,cout:number,options:Partial<ConvConfig>={}){
    const c:ConvConfig={cout,kh:1,kw:1,stride:1,pad:0,dilation:1,groups:1,bias:false,...options}
    const result=convolution(this.nchw(x),c)
    const [b,cin,h,w]=this.nchw(x),[,,oh,ow]=result.out
    const type=c.transpose?'Transposed Conv':result.dw?'Depthwise Conv':c.groups>1?'Group Conv':c.kh===1&&c.kw===1?'Pointwise Conv':'Conv2D'
    const weights:Record<string,Shape>={W:result.weights}
    if(c.bias)weights.b=[cout]
    return this.add(key,type,[x],result.out,result.work,
      c.transpose?String.raw`Y_{i s-p+u d,j s-p+v d,o}\mathrel{+}=X_{i,j,c}W_{c,o,u,v}`:
      String.raw`Y_{o,i,j}=\sum_{c\in g(o)}\sum_{u,v}X_{c,is-p+ud,js-p+vd}W_{o,c,u,v}`,
      c.transpose?'按输入散射累加。GEMM 以输出通道与核位置展开，MAC 为标称散射次数；可能有边界裁剪。':
        'Conv2d 使用 PyTorch [Cout,Cin/G,Kh,Kw] 权重。G 组各自归约；正向卷积的标称 MAC 含 padding 零值。Bias 作为 epilogue。',
      {type,conv:c,depthwise:result.dw&&!c.transpose,symbol:c.transpose?'B × Hin × Win × Cin × (Cout/G) × Kh × Kw':'B × Hout × Wout × Cout × (Cin/G) × Kh × Kw',
       substitution:[b,c.transpose?h:oh,c.transpose?w:ow,c.transpose?cin:cout,c.transpose?cout/c.groups:cin/c.groups,c.kh,c.kw].join(' × ')},weights)
  }
  conv3(key:string,x:string,c:number,stride=1,bias=false){return this.conv(key,x,c,{kh:3,kw:3,pad:1,stride,bias})}
  linear(key:string,x:string,out:number,bias=true){
    const dims=this.dims(x), cin=dims.at(-1)!, rows=numel(dims)/cin
    const weights:Record<string,Shape>={W:[out,cin]}
    if(bias)weights.b=[out]
    return this.add(key,'Linear',[x],[...dims.slice(0,-1),out],gemm(rows,out,cin),String.raw`Y=XW^\top+b`,'合并前导维为 GEMM 的 M。Bias 作为 epilogue。',{type:'Linear',symbol:'rows × Cout × Cin',substitution:[rows,out,cin].join(' × ')},weights)
  }
  bn(key:string,x:string){
    const dims=this.nchw(x), c=dims[1]
    return this.add(key,'BatchNorm',[x],dims,vec(numel(dims),2),String.raw`Y=aX+b`,'推理使用冻结均值方差，将常数合成一次乘与一次加。参数仅计 γ/β，运行统计为 buffer。',{type:'Normalization'},{γ:[c],β:[c]})
  }
  act(key:string,x:string,type:'ReLU'|'ReLU6'|'Hardswish'|'Hardsigmoid'|'SiLU'|'Sigmoid'|'GELU' ){
    const d=this.dims(x),n=numel(d)
    if(type==='SiLU'||type==='Sigmoid'){
      const ex=this.add(key+'-exp','Exp',[x],d,special('exp',n),String.raw`e=\exp(-x)`,'特殊函数计算，输入变号计入函数路径。')
      const den=this.add(key+'-den','Add 1',[ex],d,vec(n),'d=1+e','逐元素。')
      const inv=this.add(key+'-recip',type==='Sigmoid'?'Sigmoid':'Reciprocal',[den],d,special('reciprocal',n),'s=1/d','逐元素倒数。')
      return type==='Sigmoid'?inv:this.add(key,'SiLU',[x,inv],d,vec(n),'y=xs','逐元素门控。',{type:'Activation'})
    }
    if(type==='GELU'){
      const norm=this.add(key+'-scale','GELU argument',[x],d,vec(n),String.raw`a=x/\sqrt{2}`,'精确 erf 形式。')
      const erf=this.add(key+'-erf','Erf',[norm],d,special('erf',n),String.raw`\mathrm{erf}(a)`,'每元素一次特殊函数。')
      return this.add(key,type,[x,erf],d,vec(n,3),String.raw`y=x(1+\mathrm{erf}(a))/2`,'逐元素，推理 dropout 为 identity。',{type:'Activation'})
    }
    const f={ReLU:String.raw`\max(0,x)`,ReLU6:String.raw`\min(6,\max(0,x))`,Hardswish:String.raw`x\,\mathrm{clip}(x+3,0,6)/6`,Hardsigmoid:String.raw`\mathrm{clip}(x+3,0,6)/6`}
    const passes={ReLU:1,ReLU6:2,Hardswish:5,Hardsigmoid:4}
    return this.add(key,type,[x],d,vec(n,passes[type]),f[type],'包含逐元素算术或比较。真实 kernel 可以融合。',{type:'Activation'})
  }
  norm(key:string,x:string,axis:number){
    const dims=this.dims(x), n=numel(dims), rows=n/axis
    const sq=this.add(key+'-square','LN Square',[x],dims,vec(n),'U=X^2','二阶矩的逐元素输入。',{type:'Normalization'})
    const sums=this.add(key+'-stats','LN Reductions',[x,sq],[rows,2],reduce(2*rows,axis),String.raw`s=\sum_c X,\quad s_2=\sum_c U`,'一阶与二阶矩分别沿通道归约。',{type:'Normalization'})
    const acc=this.add(key+'-mean','LN Moments',[sums],[rows,2],vec(2*rows),String.raw`\mu=s/C,\quad m_2=s_2/C`,'用预计算倒数求两个均值。',{type:'Normalization'})
    const variance=this.add(key+'-variance','LN Variance',[acc],[rows],vec(3*rows),String.raw`v=m_2-\mu^2+\epsilon`,'教学分解。真实 kernel 可采用 Welford 等稳定归约。',{type:'Normalization'})
    const inv=this.add(key+'-rsqrt','Rsqrt',[variance],[rows],special('rsqrt',rows),String.raw`r=1/\sqrt v`,'每个归一化行一个倒平方根。')
    return this.add(key,'LayerNorm',[x,acc,inv],dims,vec(n,4),String.raw`Y=\gamma(X-\mu)r+\beta`,'通道仿射；在图像和 token 布局中沿 C 归一化。',{type:'Normalization'},{γ:[axis],β:[axis]})
  }
  pool(key:string,x:string,max:boolean,k=0,stride=1,pad=0){
    const [b,c,h,w]=this.nchw(x),oh=k?Math.floor((h+2*pad-k)/stride)+1:1,ow=k?Math.floor((w+2*pad-k)/stride)+1:1
    const rows=b*c*oh*ow, width=k?k*k:h*w
    const out=this.add(max?key:key+'-sum',max?'MaxPool':k?'Average Pool Sum':'Global Average Sum',[x],[b,c,oh,ow],reduce(rows,width),
      max?String.raw`Y=\max_{\mathcal W} X`:String.raw`s=\sum_{\mathcal W} X`,'每个输出位置和通道独立规约。Pad 边界按标称窗口计。',{type:'Pooling'})
    return max?out:this.add(key,k?'Average Pool':'Global Average Pool',[out],[b,c,oh,ow],vec(rows),String.raw`Y=s/|\mathcal W|`,'使用窗口大小的预计算倒数。',{type:'Pooling'})
  }
  binary(key:string,a:string,b:string,mul=false,weight?:Shape){
    return this.add(key,mul?'Multiply':'Residual Add',[a,b],this.dims(a),vec(numel(this.dims(a))),mul?String.raw`y=a\odot b`:'y=a+b','两路均就绪后执行，必要时按轴广播。',{type:mul?'Gate':'Residual'},weight?{scale:weight}:undefined)
  }
  reshape(key:string,name:string,x:string,out:Shape,move=false){
    return this.add(key,name,[x],out,layout,String.raw`Y=\mathrm{layout}(X)`,'逻辑形状映射。只有物化或有带宽约束时计搬运。',{type:'Layout',move})
  }
  cat(key:string,inputs:string[]){
    const [b,,h,w]=this.nchw(inputs[0])
    return this.add(key,'Channel Concat',inputs,[b,inputs.reduce((n,x)=>n+this.nchw(x)[1],0),h,w],layout,String.raw`Y=\mathrm{concat}_C(X_i)`,'所有生产者就绪后拼接。后端可用输入描述符消除实际拷贝。',{type:'Layout',move:true})
  }
  split(key:string,x:string,channels:number){
    const [b,,h,w]=this.nchw(x)
    const first=this.reshape(key,'Channel Split',x,[b,channels,h,w])
    const second=tensor(first+'.rest',[b,this.nchw(x)[1]-channels,h,w])
    this.ops.at(-1)!.outputs.push(second)
    this.tensors.set(second.id,second)
    return [first,second.id] as const
  }
  finish(output:string):CnnGraph{return {ops:this.ops,external:this.external,tensors:this.tensors,meta:this.meta,output}}
}

