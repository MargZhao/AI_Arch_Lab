import { Net,type ModelInput } from './dag.ts'
import { windowBlock } from './windows.ts'
export function swin(input:ModelInput){
  const n=new Net(input)
  let x=n.norm('patch-norm',n.conv('patch','image',96,{kh:4,kw:4,stride:4,bias:true}),96)
  for(const [i,layers] of [2,2,6,2].entries()){
    const c=96*2**i, stage='Stage '+(i+1)
    if(i){
      const [b,prev,h,w]=n.nchw(x),oh=Math.ceil(h/2),ow=Math.ceil(w/2)
      n.at(stage,'merge'+i)
      const pack=n.reshape('packing','Patch Merge · 2×2',x,[b,oh*ow,prev*4],true)
      const projection=n.linear('reduce',n.norm('norm',pack,prev*4),c,false)
      x=n.reshape('grid','Restore Grid',projection,[b,c,oh,ow])
    }
    for(let j=0;j<layers;j++){n.at(stage,'swin'+i+'.'+j);x=windowBlock(n,x,7,[3,6,12,24][i],j%2===1)}
  }
  n.at('Head')
  x=n.reshape('flatten','Flatten',n.pool('gap',n.norm('norm',x,768),false),[input.batch,768])
  return n.finish(n.linear('classes',x,input.classes))
}

