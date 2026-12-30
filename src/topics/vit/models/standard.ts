import { layout, type OperatorSpec, type Shape, type Work } from '../../../shared/tensor/types.ts'
import { gemm, tensor, vec } from './qwen.ts'
const B=1,N=197,D=768,h=12,d=64,F=3072
const nd=[B,N,D], heads=[B,h,N,d], score=[B,h,N,N]
function op(id:string,name:string,inputs:string[],dims:Shape,work:Work,formula:string,detail:string,weights?:OperatorSpec['weights']):OperatorSpec {
  return {id,name,inputs,outputs:[tensor(id,dims)],work,formula,detail,weights}
}
const linear=(id:string,name:string,input:string,out:number,k:number,rows=N)=>op(id,name,[input],[B,rows,out],gemm(B*rows,out,k),String.raw`Y=XW^\top+b`,'权重按 [C_out,C_in] 存储，沿输入通道累加。',{W:[out,k],b:[out]})
export const standardInputs=[tensor('rgb',[B,3,224,224]),tensor('video',['B','T','C','H','W']),tensor('block.input',nd)]
export const systemOps = [
  op('source','Image / Video',['rgb','video'],['B','T','C','H','W'],layout,'X','图片可视为单帧输入；不同模型的 Processor 对时间轴定义不同。'),
  op('processor','Image Processor',['source'],['N','C T_p P^2'],layout,'X_{patch}','执行 RGB 转换、缩放、归一化和 patch 排列。此为跨模型示意，计算量取决于预处理实现。'),
  op('encoder','Vision Encoder',['processor'],['N','D'],layout,'F=E(X)','生成 contextualized patch embeddings；视觉序列通常采用双向注意力。此节点概括整个视觉主干。'),
  op('projector','Merger / Projector',['encoder'],["N′",'D_LLM'],layout,'V=M(F)','根据架构对 token 降采样或投影到文本 embedding 宽度。计算量取决于具体连接器。'),
  op('embeds','LLM Input Embeds',['projector'],["N′",'D_LLM'],layout,'E[I_{vis}]=V','视觉输出填入 decoder 的图片占位位置，decoder 根据视觉和文本上下文生成后续 token。')
]
export const overviewOps = [
  op('image','Image',[],[B,3,224,224],layout,'X','示例输入为单张 224×224 RGB 图像。'),
  op('patchify','Patchify',['image'],[B,N-1,768],layout,String.raw`[B,C,H,W]\to[B,N-1,P^2 C]`,'按 16×16 非重叠切块。原始 ViT 论文的线性表示可等效为 stride=P 的 Conv2d。'),
  linear('embedding','Patch Embedding','patchify',D,768,N-1),
  op('position','CLS + Position',['embedding'],nd,vec(B*N*D),String.raw`X_0=[x_{cls};X_p]+E_{\rm pos}`,
    '参数读取：每张图共用同一个可训练 CLS 向量，读取后将它拼在 patch 序列首位。位置查表：固定分辨率下，按序列位置读取 E_pos 的对应行，第 0 行给 CLS，其余行给 patch。计算：两者逐元素相加，共 B × N × D 次加法。拼接和查表的数据搬运另计。',{E_pos:[1,N,D],CLS:[1,1,D]}),
  op('stack','Encoder × 12',['position'],nd,layout,String.raw`X_L=f_L\circ\cdots\circ f_1(X_0)`,'12 个 Pre-Norm 编码块；展开下方算子图。概览节点本身不重复计费。'),
  op('readout','Final LN + Head',['stack'],[B,1000],gemm(B,1000,D),String.raw`y=\mathrm{LN}(X_L[0])W^\top+b`,'示例采用 ImageNet-1k 线性分类头，MAC 仅统计 Head GEMM；预训练头可含额外 MLP。视觉特征输出可保留 patch 序列。',{W:[1000,D],b:[1000],γ:[D],β:[D]})
]
const norm = (id:string,x:string)=>op(id,'LayerNorm',[x],nd,vec(B*N*D,6),String.raw`y=\gamma(x-\mu)/\sqrt{\sigma^2+\epsilon}+\beta`,'沿 D 做均值与方差规约。面板的计数为逐元素示意，规约与 rsqrt 的资源拆分见 Qwen Trace。',{γ:[D],β:[D]})
export const standardBlock = [
  norm('std.ln1','block.input'),
  ...['Q','K','V'].map(k=>linear('std.'+k,k+' Projection','std.ln1',D,D)),
  {...op('std.split','Reshape / Permute',['std.Q','std.K','std.V'],heads,layout,String.raw`[B,N,D]\to[B,h,N,d_h]`,'三个投影独立地拆分 head；PyTorch transpose 可以只改变 stride。'),outputs:['Q','K','V'].map(k=>tensor('std.split.'+k,heads))},
  op('std.qk','QKᵀ',['std.split.Q','std.split.K'],score,gemm(N,N,d,B*h),String.raw`S_i=Q_iK_i^\top`,'对每个 head 独立计算。'),
  op('std.scale','Scaling',['std.qk'],score,vec(B*h*N*N),String.raw`S^\prime=S/\sqrt{d_h}`,'缩放提高 Softmax 输入的数值稳定性。'),
  op('std.softmax','Softmax',['std.scale'],score,{kind:'Reduction',rows:B*h*N,width:N},String.raw`A_{ij}=\frac{e^{S^\prime_{ij}-m_i}}{\sum_k e^{S^\prime_{ik}-m_i}}`,'沿 key 维归一化。计数显示其中一次规约；完整算术拆分见 Qwen Trace。'),
  op('std.pv','PV',['std.softmax','std.split.V'],heads,gemm(N,d,N,B*h),'Z_i=A_iV_i','沿 key token 累加 value 向量。'),
  op('std.concat','Head Concatenation',['std.pv'],nd,layout,String.raw`[B,h,N,d_h]\to[B,N,D]`,'调换轴后拼接，是否复制取决于 stride。'),
  linear('std.proj','Output Projection','std.concat',D,D),
  op('std.r1','Residual Add 1',['block.input','std.proj'],nd,vec(B*N*D),'U=X+O','保留未经 LayerNorm 的输入路径。'),
  norm('std.ln2','std.r1'),linear('std.fc1','FFN Linear 1','std.ln2',F,D),
  op('std.act','GELU',['std.fc1'],[B,N,F],{kind:'Special',fn:'erf',elements:B*N*F},String.raw`\mathrm{GELU}(x)=x\Phi(x)`,'ViT MLP 使用 GELU，具体 kernel 可选择近似。'),
  linear('std.fc2','FFN Linear 2','std.act',D,F),
  op('std.r2','Residual Add 2',['std.r1','std.fc2'],nd,vec(B*N*D),'Y=U+F','FFN 输出与第一个残差输出相加。')
]

