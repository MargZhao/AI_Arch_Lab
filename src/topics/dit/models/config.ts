export const families={
  S:{depth:12,D:384,h:6}, B:{depth:12,D:768,h:12},
  L:{depth:24,D:1024,h:16}, XL:{depth:28,D:1152,h:16}
} as const
export interface DitInput {
  family:keyof typeof families
  height:number; width:number; downsample:number; patch:number
  batch:number; steps:number; sigma:boolean; cfg:boolean
}
export const defaultDit:DitInput={family:'B',height:256,width:256,downsample:8,patch:2,batch:1,steps:50,sigma:true,cfg:false}
export function dimensions(input:DitInput) {
  const {height,width,downsample:f,patch:p,batch:B,steps:T}=input
  if(![4,8,16].includes(f)||![2,4,8].includes(p)||![height,width].every(n=>Number.isInteger(n)&&n>=32&&n<=1024&&n%(f*p)===0))throw Error('高与宽须为 f × p 的整数倍，范围为 32–1024。')
  if(!Number.isInteger(B)||B<1||B>4||!Number.isInteger(T)||T<1||T>200)throw Error('Batch 范围为 1–4，Steps 范围为 1–200。')
  const H=height/f,W=width/f,N=(H/p)*(W/p)
  if(N>4096)throw Error('此教学调度限制为 4096 个 Latent Token。')
  const {D,h,depth:L}=families[input.family]
  return {B,A:B*(input.cfg?2:1),H,W,N,p,C:4,O:input.sigma?8:4,D,h,d:D/h,F:4*D,L,T,f}
}

