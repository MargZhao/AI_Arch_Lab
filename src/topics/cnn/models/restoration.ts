import { Net,type ModelInput } from './dag.ts'
import { windowBlock } from './windows.ts'
import { numel } from './conv.ts'
import { vec } from '../../../shared/tensor/work.ts'

function padded(n:Net,k:number,name:string){
  const [b,c,h,w]=n.nchw('image')
  return h%k||w%k?n.reshape('pad',name,'image',[b,c,Math.ceil(h/k)*k,Math.ceil(w/k)*k],true):'image'
}
function down(n:Net,x:string){return n.conv('down',x,n.nchw(x)[1]*2,{kh:2,kw:2,stride:2,bias:true})}
function simpleGate(n:Net,key:string,x:string){
  const [a,b]=n.split(key+'-split',x,n.nchw(x)[1]/2)
  return n.binary(key,a,b,true)
}
function nafBlock(n:Net,x:string){
  const c=n.nchw(x)[1],dims=n.dims(x)
  let y=n.conv('expand',n.norm('norm1',x,c),2*c,{bias:true})
  y=simpleGate(n,'gate',n.conv('dw',y,2*c,{kh:3,kw:3,pad:1,groups:2*c,bias:true}))
  const sca=n.conv('sca',n.pool('sca-gap',y,false),c,{bias:true})
  y=n.conv('project',n.binary('sca-scale',y,sca,true),c,{bias:true})
  const beta=n.add('beta','Residual Scaling β',[y],dims,vec(numel(dims)),'y=βx','逐通道学习缩放，沿 N/H/W 广播。',{type:'Gate'},{β:[1,c,1,1]})
  const shortcut=n.binary('res1',x,beta)
  y=n.conv('ffn1',n.norm('norm2',shortcut,c),2*c,{bias:true})
  y=n.conv('ffn2',simpleGate(n,'ffn-gate',y),c,{bias:true})
  const gamma=n.add('gamma','Residual Scaling γ',[y],dims,vec(numel(dims)),'y=γx','第二个残差支路的缩放。',{type:'Gate'},{γ:[1,c,1,1]})
  return n.binary('res2',shortcut,gamma)
}
export function nafnet(input:ModelInput){
  const n=new Net(input)
  const src=padded(n,16,'Zero Pad to 16')
  let x=n.conv3('intro',src,64,1,true)
  const skips:string[]=[]
  for(const [i,blocks] of [2,2,4,8].entries()){
    const stage='Encoder '+(i+1)
    for(let j=0;j<blocks;j++){n.at(stage,'enc'+i+'.'+j);x=nafBlock(n,x)}
    skips.push(x)
    n.at(stage,'down'+i)
    x=down(n,x)
  }
  for(let j=0;j<12;j++){n.at('Middle','mid'+j);x=nafBlock(n,x)}
  for(let i=3;i>=0;i--){
    const stage='Decoder '+(4-i)
    n.at(stage,'up'+i)
    const [b,c,h,w]=n.nchw(x)
    x=n.conv('expand',x,c*2)
    x=n.reshape('shuffle','PixelShuffle ×2',x,[b,c/2,h*2,w*2],true)
    x=n.binary('skip',x,skips[i])
    for(let j=0;j<2;j++){n.at(stage,'dec'+i+'.'+j);x=nafBlock(n,x)}
  }
  n.at('Output')
  x=n.binary('image-add',n.conv3('ending',x,3,1,true),src)
  return n.finish(n.reshape('crop','Crop to Input',x,[input.batch,3,input.height,input.width]))
}
function scBlock(n:Net,x:string,shift:boolean,tile?:number){
  const [,c,H,W]=n.nchw(x)
  const [cnn,attn]=n.split('split',n.conv('mix-in',x,c,{bias:true}),c/2)
  n.branch='cnn'
  const core=(key:string,id:string,channels:number)=>tile?n.reshape(key,'Crop Tile Core',id,[n.nchw(id)[0],channels,tile,tile]):id
  const kernel=(key:string,id:string)=>tile?n.conv(key,id,c/2,{kh:3,kw:3}):n.conv3(key,id,c/2)
  const y=n.binary('cnn-res',core('cnn-core',cnn,c/2),kernel('cnn2',n.act('cnn-relu',kernel('cnn1',cnn),'ReLU')))
  n.branch='attention'
  const z=windowBlock(n,core('attn-core',attn,c/2),8,c/64,shift&&Math.min(H,W)>8,true)
  n.branch=undefined
  return n.binary('res',core('input-core',x,c),n.conv('mix-out',n.cat('concat',[y,z]),c,{bias:true}))
}
export function scTiles(tile:number,channels:number){
  if(tile%8||tile<8)throw Error('无偏移的窗口切片使用 8 的整数倍。')
  const n=new Net({height:tile+4,width:2*tile+4,batch:1,classes:3})
  const input={id:'image',shape:[1,channels,tile+4,2*tile+4]}
  n.external[0]=input
  n.tensors.set(input.id,input)
  const results=[]
  for(let i=0;i<2;i++){
    n.at('SCBlock Tiles','tile'+i)
    const seed=n.reshape('halo','Read Tile + 2px Halo','image',[1,channels,tile+4,tile+4],true)
    results.push(scBlock(n,seed,false,tile))
  }
  n.at('SCBlock Tiles','stitch')
  return n.finish(n.add('width','Stitch Along W',results,[1,channels,tile,2*tile],{kind:'Layout'},'Y=[Y_0,Y_1]','只有对应 Tile 的 CNN 和窗口分支完成才可融合。两个空间输出写入不同区域。',{type:'Layout',move:true}))
}
export function scunet(input:ModelInput){
  const n=new Net(input)
  const src=padded(n,64,'Replicate Pad to 64')
  let x=n.conv3('head',src,64)
  const skips:string[]=[]
  for(let i=0;i<3;i++){
    skips.push(x)
    const stage='Encoder '+(i+1)
    for(let j=0;j<4;j++){n.at(stage,'sc-enc'+i+'.'+j);x=scBlock(n,x,j%2===1)}
    n.at(stage,'sc-down'+i)
    x=n.conv('down',x,n.nchw(x)[1]*2,{kh:2,kw:2,stride:2})
  }
  skips.push(x)
  for(let j=0;j<4;j++){n.at('Middle','sc-mid'+j);x=scBlock(n,x,j%2===1)}
  for(let i=2;i>=0;i--){
    const stage='Decoder '+(3-i)
    n.at(stage,'sc-up'+i)
    x=n.binary('skip',x,skips[i+1])
    x=n.conv('transpose',x,n.nchw(x)[1]/2,{kh:2,kw:2,stride:2,transpose:true})
    for(let j=0;j<4;j++){n.at(stage,'sc-dec'+i+'.'+j);x=scBlock(n,x,j%2===1)}
  }
  n.at('Output')
  x=n.conv3('tail',n.binary('skip',x,skips[0]),3)
  return n.finish(n.reshape('crop','Crop to Input',x,[input.batch,3,input.height,input.width]))
}

