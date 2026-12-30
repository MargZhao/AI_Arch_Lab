import { type Net } from './dag.ts'
import { gemm,reduce,special,vec } from '../../../shared/tensor/work.ts'

export function windowBlock(n:Net,x:string,w:number,h:number,shifted:boolean,sc=false){
  const [b,c,H,W]=n.nchw(x),hd=c/h, t=w*w
  const padH=Math.ceil(H/w)*w,padW=Math.ceil(W/w)*w, windows=b*padH*padW/t
  const shiftH=shifted&&padH>w,shiftW=shifted&&padW>w
  const tokens=[windows,t,c], qShape=[windows,h,t,hd], scoreShape=[windows,h,t,t], rows=windows*h*t
  const ln=n.norm('pre-ln',x,c)
  let spatial=padH===H&&padW===W?ln:n.reshape('window-pad','Window Pad',ln,[b,c,padH,padW],true)
  if(shiftH||shiftW)spatial=n.reshape('shift','Cyclic Shift',spatial,[b,c,padH,padW],true)
  const partition=n.reshape('partition','Window Partition',spatial,tokens,true)
  const fused=n.linear('qkv',partition,3*c)
  const qkv=['q','k','v'].map(k=>n.reshape(k,k.toUpperCase()+' Head View',fused,qShape))
  const qk=n.add('qk','Window QKᵀ',qkv.slice(0,2),scoreShape,gemm(t,t,hd,windows*h),String.raw`S=QK^\top`,'每个窗口、每个 head 各做一组 GEMM，窗口之间不共享 score。',{type:'Window Attention',symbol:'A_win × h × T × T × d_h',substitution:[windows,h,t,t,hd].join(' × ')})
  const scale=n.add('scale','Scale Scores',[qk],scoreShape,vec(rows*t),String.raw`S/\sqrt{d_h}`,'按 head dim 缩放。')
  const table=sc?[h,2*w-1,2*w-1]:[(2*w-1)**2,h]
  let bias=n.add('relative-bias','Relative Bias Add',[scale],scoreShape,vec(rows*t),String.raw`S+B_{\mathrm{rel}}`,'由相对位移索引读取学习表，沿 batch/window 广播。',{type:'Window Attention'},{bias:table})
  if(shiftH||shiftW)bias=n.add('mask','Shift Mask',[bias],scoreShape,vec(rows*t),String.raw`S+M_{\mathrm{shift}}`,'周期卷绕使边界区域进入同一窗口，mask 禁止这些位置互相注意。')
  const shape=[windows,h,t,1], elements=rows*t
  const max=n.add('max','Reduce Max',[bias],shape,reduce(rows,t),String.raw`m=\max_j S_j`,'Softmax 沿窗口 key token 归约。')
  const centered=n.add('center','Subtract Max',[bias,max],scoreShape,vec(elements),'S-m','规约结果沿 key 广播。')
  const exp=n.add('exp','Exp',[centered],scoreShape,special('exp',elements),String.raw`\exp(S-m)`,'逐 score exp。')
  const sum=n.add('sum','Reduce Sum',[exp],shape,reduce(rows,t),String.raw`s=\sum_j e_j`,'Softmax 求和。')
  const reciprocal=n.add('recip','Reciprocal',[sum],shape,special('reciprocal',rows),'1/s','每行一次倒数。')
  const probs=n.add('softmax','Normalize Scores',[exp,reciprocal],scoreShape,vec(elements),'P=e/s','显式物化概率用于教学。')
  const pv=n.add('pv','Window PV',[probs,qkv[2]],qShape,gemm(t,hd,t,windows*h),'PV','每个窗口和 head 独立，K 轴是窗口中的所有 key token。',{type:'Window Attention',symbol:'A_win × h × T × d_h × T',substitution:[windows,h,t,hd,t].join(' × ')})
  const proj=n.linear('output',n.reshape('heads','Merge Heads',pv,tokens),c)
  spatial=n.reshape('reverse','Window Reverse',proj,[b,c,padH,padW],true)
  if(shiftH||shiftW)spatial=n.reshape('unshift','Reverse Shift',spatial,[b,c,padH,padW],true)
  if(padH!==H||padW!==W)spatial=n.reshape('crop','Window Crop',spatial,[b,c,H,W])
  const residual=n.binary('msa-res',x,spatial)
  const flatten=n.reshape('mlp-tokens','Spatial Tokens',n.norm('mlp-ln',residual,c),[b,H*W,c])
  const up=n.linear('mlp1',flatten,4*c)
  const down=n.linear('mlp2',n.act('gelu',up,'GELU'),c)
  return n.binary('mlp-res',residual,n.reshape('restore','Spatial Restore',down,[b,c,H,W]))
}

