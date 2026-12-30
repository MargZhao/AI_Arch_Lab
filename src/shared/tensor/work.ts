import type { Shape,TensorSpec,Work } from './types.ts'

export const vec=(elements:number,passes=1):Work=>({kind:'Elementwise',elements,passes})
export const reduce=(rows:number,width:number):Work=>({kind:'Reduction',rows,width})
export const special=(fn:Extract<Work,{kind:'Special'}>['fn'],elements:number):Work=>({kind:'Special',fn,elements})
export const gemm=(m:number,n:number,k:number,groups=1):Work=>({kind:'GEMM',m,n,k,groups})
export const tensor=(id:string,shape:Shape,layout?:string):TensorSpec=>({id,shape,layout})

