import { gemmCycles,gemmMacs,type GemmWork,type TileShape } from '../../../shared/trace/gemm.ts'
export type ImageShape=readonly [b:number,c:number,h:number,w:number]
export interface ConvConfig {
  kh:number; kw:number; stride:number; pad:number; dilation:number; groups:number; cout:number
  transpose?:boolean; bias?:boolean
}
export const effective=(k:number,d:number)=>d*(k-1)+1
export function convolution(input:ImageShape,c:ConvConfig){
  const [b,cin,h,w]=input
  const {kh,kw,stride,pad,dilation,groups,cout,transpose}=c
  if(![b,cin,h,w,kh,kw,stride,dilation,groups,cout].every(n=>Number.isInteger(n)&&n>0)||!Number.isInteger(pad)||pad<0||cin%groups||cout%groups)throw Error('分组必须整除 Cin 和 Cout，尺寸与步幅必须为正整数。')
  const axis=(n:number,k:number)=>transpose?(n-1)*stride-2*pad+effective(k,dilation):Math.floor((n+2*pad-effective(k,dilation))/stride)+1
  const oh=axis(h,kh),ow=axis(w,kw)
  if(oh<1||ow<1)throw Error('核的有效范围超过带 padding 的输入。')
  const dw=groups===cin&&cout%cin===0&&groups>1
  const weights=transpose?[cin,cout/groups,kh,kw]:[cout,cin/groups,kh,kw]
  const work:GemmWork=transpose
    ?{kind:'GEMM',m:b*h*w,n:cout/groups*kh*kw,k:cin/groups,groups}
    :{kind:'GEMM',m:b*oh*ow,n:cout/groups,k:cin/groups*kh*kw,groups}
  return {out:[b,cout,oh,ow] as ImageShape,work,weights,params:cout*cin/groups*kh*kw+(c.bias?cout:0),macs:gemmMacs(work),dw}
}
export function depthwiseCycles(work:GemmWork,hw:TileShape,packed:boolean){
  if(!packed||work.n!==1)return gemmCycles(work,hw)
  return Math.ceil(work.groups/hw.np)*Math.ceil(work.m/hw.mp)*Math.ceil(work.k/hw.kp)
}
export const numel=(dims:readonly (number|string)[])=>dims.reduce<number>((acc,n)=>acc*Number(n),1)
export function tileFootprint(th:number,tw:number,k:number,stride:number,dilation:number){
  const ke=effective(k,dilation)
  const ih=(th-1)*stride+ke,iw=(tw-1)*stride+ke
  return {ke,ih,iw,overlapH:Math.max(0,ih-th*stride),overlapW:Math.max(0,iw-tw*stride)}
}

