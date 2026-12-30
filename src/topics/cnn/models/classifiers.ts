import { Net,type ModelInput } from './dag.ts'
const makeDivisible=(v:number,d=8)=>{
  const rounded=Math.max(d,Math.floor((v+d/2)/d)*d)
  return rounded<.9*v?rounded+d:rounded
}
export function resnet(input:ModelInput){
  const n=new Net(input)
  let x=n.act('relu',n.bn('bn',n.conv('conv','image',64,{kh:7,kw:7,stride:2,pad:3})),'ReLU')
  x=n.pool('pool',x,true,3,2,1)
  for(const [i,blocks] of [3,4,6,3].entries()){
    const c=64*2**i
    for(let j=0;j<blocks;j++){
      n.at('C'+(i+2),'res'+(i+2)+'.'+j)
      const skip=x, stride=i&&j===0?2:1
      let a=n.act('relu1',n.bn('bn1',n.conv('conv1',x,c)),'ReLU')
      a=n.act('relu2',n.bn('bn2',n.conv3('conv2',a,c,stride)),'ReLU')
      a=n.bn('bn3',n.conv('conv3',a,c*4))
      const shortcut=j===0?n.bn('shortcut-bn',n.conv('shortcut',skip,c*4,{stride})):skip
      x=n.act('out',n.binary('add',a,shortcut),'ReLU')
    }
  }
  n.at('Head')
  x=n.reshape('flatten','Flatten',n.pool('gap',x,false),[input.batch,2048])
  return n.finish(n.linear('fc',x,input.classes))
}
export const mobileBlocks=[
  [16,3,16,16,false,'ReLU',1],[16,3,64,24,false,'ReLU',2],[24,3,72,24,false,'ReLU',1],
  [24,5,72,40,true,'ReLU',2],[40,5,120,40,true,'ReLU',1],[40,5,120,40,true,'ReLU',1],
  [40,3,240,80,false,'Hardswish',2],[80,3,200,80,false,'Hardswish',1],[80,3,184,80,false,'Hardswish',1],[80,3,184,80,false,'Hardswish',1],
  [80,3,480,112,true,'Hardswish',1],[112,3,672,112,true,'Hardswish',1],
  [112,5,672,160,true,'Hardswish',2],[160,5,960,160,true,'Hardswish',1],[160,5,960,160,true,'Hardswish',1]
] as const
export function mobile(input:ModelInput){
  const n=new Net(input)
  let x=n.act('hs',n.bn('bn',n.conv3('conv','image',16,2)),'Hardswish')
  for(const [i,[cin,k,expanded,cout,se,activation,stride]] of mobileBlocks.entries()){
    n.at('IR '+cout,'ir'+i)
    const skip=x
    if(cin!==expanded)x=n.act('expand-act',n.bn('expand-bn',n.conv('expand',x,expanded)),activation)
    x=n.act('dw-act',n.bn('dw-bn',n.conv('dw',x,expanded,{groups:expanded,kh:k,kw:k,stride,pad:(k-1)/2})),activation)
    if(se){
      const reduced=makeDivisible(Math.floor(expanded/4))
      let scale=n.act('se-act',n.conv('se-reduce',n.pool('se-pool',x,false),reduced,{bias:true}),'ReLU')
      scale=n.act('se-gate',n.conv('se-expand',scale,expanded,{bias:true}),'Hardsigmoid')
      x=n.binary('se-mul',x,scale,true)
    }
    x=n.bn('project-bn',n.conv('project',x,cout))
    if(stride===1&&cin===cout)x=n.binary('residual',x,skip)
  }
  n.at('Head')
  x=n.act('last-act',n.bn('last-bn',n.conv('last',x,960)),'Hardswish')
  x=n.reshape('flatten','Flatten',n.pool('gap',x,false),[input.batch,960])
  x=n.act('class-act',n.linear('expand',x,1280),'Hardswish')
  return n.finish(n.linear('classes',x,input.classes))
}

