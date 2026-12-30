import { convolution,type ConvConfig,type ImageShape } from '../models/conv.ts'

export const convKinds=['Standard Conv2D','Pointwise Conv2D','Depthwise Conv2D','Depthwise Separable Conv','Group Conv','Dilated Conv','Transposed Conv'] as const
export type ConvKind=(typeof convKinds)[number]
export const pixel=(c:number,y:number,x:number)=>((c*11+y*7+x*3)%17)-8
export const coefficient=(o:number,c:number,y:number,x:number)=>((o*7+c*3+y*5+x)%7)-3
export interface Term {x:number;y:number;c:number;u:number;v:number;a:number;w:number;valid:boolean;partial:number}
export function terms(input:ImageShape,cfg:ConvConfig,oy:number,ox:number,oc:number){
  const [,cin,h,w]=input
  const {groups,cout,kh,kw,dilation,stride,pad,transpose}=cfg
  const perIn=cin/groups, group=Math.floor(oc/(cout/groups))
  let partial=0
  const values:Term[]=[]
  for(let inGroup=0;inGroup<perIn;inGroup++)for(let u=0;u<kh;u++)for(let v=0;v<kw;v++){
    const y=transpose?(oy+pad-u*dilation)/stride:oy*stride-pad+u*dilation
    const x=transpose?(ox+pad-v*dilation)/stride:ox*stride-pad+v*dilation
    const channel=group*perIn+inGroup
    const valid=Number.isInteger(y)&&Number.isInteger(x)&&y>=0&&x>=0&&y<h&&x<w
    const a=valid?pixel(channel,y,x):0
    const weight=coefficient(oc,inGroup,u,v)
    partial+=a*weight
    values.push({x,y,c:channel,u,v,a,w:weight,valid,partial})
  }
  return {values,total:partial,group,first:group*perIn,last:(group+1)*perIn}
}
export function windowGroups(size:number,w:number,shift:number){
  const result=[]
  for(let y=0;y<size;y++)for(let x=0;x<size;x++){
    const py=(y-shift+size)%size,px=(x-shift+size)%size
    const group=Math.floor(py/w)*(size/w)+Math.floor(px/w)
    const region=(py>=size-shift?1:0)*2+(px>=size-shift?1:0)
    result.push({x,y,px,py,group,region})
  }
  return result
}
export function separable(input:ImageShape,cfg:ConvConfig){
  const depth=convolution(input,{...cfg,cout:input[1],groups:input[1]})
  const point=convolution(depth.out,{...cfg,kh:1,kw:1,stride:1,pad:0,dilation:1,groups:1})
  return {depth,point}
}

