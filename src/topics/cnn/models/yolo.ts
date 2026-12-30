import { Net,type ModelInput } from './dag.ts'
import { gemm,reduce,special,vec } from '../../../shared/tensor/work.ts'

export function yolo(input:ModelInput){
  if(input.height%32||input.width%32)throw Error('YOLOv8n 的两轴需要对齐到 32，才能按 P3/P4/P5 进行拼接。')
  const net=new Net(input)
  const cb=(id:string,x:string,c:number,k=1,stride=1)=>net.act(id+'-silu',net.bn(id+'-bn',net.conv(id,x,c,{kh:k,kw:k,stride,pad:(k-1)/2})),'SiLU')
  function c2f(x:string,c:number,n:number,shortcut=false){
    const [a,b]=net.split('chunk',cb('cv1',x,c),c/2)
    const parts=[a,b]
    for(let i=0;i<n;i++){
      const source=parts.at(-1)!
      const y=cb('b'+i+'-2',cb('b'+i+'-1',source,c/2,3),c/2,3)
      parts.push(shortcut?net.binary('b'+i+'-res',y,source):y)
    }
    return cb('cv2',net.cat('concat',parts),c)
  }
  const up=(x:string)=>{
    const [b,c,h,w]=net.nchw(x)
    return net.reshape('up','Nearest Upsample',x,[b,c,h*2,w*2],true)
  }
  net.at('Backbone','stem')
  let x=cb('conv1',cb('conv0','image',16,3,2),32,3,2)
  net.at('Backbone','p2')
  x=c2f(x,32,1,true)
  net.at('Backbone','p3')
  const p3=c2f(cb('down',x,64,3,2),64,2,true)
  net.at('Backbone','p4')
  const p4=c2f(cb('down',p3,128,3,2),128,2,true)
  net.at('Backbone','p5')
  x=c2f(cb('down',p4,256,3,2),256,1,true)
  net.at('Backbone','sppf')
  x=cb('reduce',x,128)
  const s1=net.pool('pool1',x,true,5,1,2),s2=net.pool('pool2',s1,true,5,1,2),s3=net.pool('pool3',s2,true,5,1,2)
  const p5=cb('project',net.cat('concat',[x,s1,s2,s3]),256)
  net.at('Neck Top-down','fpn4')
  const f4=c2f(net.cat('lateral',[up(p5),p4]),128,1)
  net.at('Neck Top-down','fpn3')
  const f3=c2f(net.cat('lateral',[up(f4),p3]),64,1)
  net.at('Neck Bottom-up','pan4')
  const d4=c2f(net.cat('lateral',[cb('down',f3,64,3,2),f4]),128,1)
  net.at('Neck Bottom-up','pan5')
  const d5=c2f(net.cat('lateral',[cb('down',d4,128,3,2),p5]),256,1)
  const branches=[]
  const classes=input.classes, c3=Math.max(64,Math.min(classes,100))
  for(const [i,feature] of [f3,d4,d5].entries()){
    net.at('Detect Head','detect-p'+(3+i))
    const [, , h,w]=net.nchw(feature)
    const box=net.conv('box-out',cb('box2',cb('box1',feature,64,3),64,3),64,{bias:true})
    const cls=net.conv('class-out',cb('class2',cb('class1',feature,c3,3),c3,3),classes,{bias:true})
    branches.push(net.reshape('flatten','Flatten P'+(i+3),net.cat('pred',[box,cls]),[input.batch,64+classes,h*w]))
  }
  net.at('DFL & Decode','decode')
  const total=[f3,d4,d5].reduce((a,id)=>{const [,,h,w]=net.nchw(id); return a+h*w},0)
  const joined=net.add('join','Join Anchor Grid',branches,[input.batch,64+classes,total],{kind:'Layout'},String.raw`Y=\mathrm{concat}_{A}(P_3,P_4,P_5)`,'三尺度沿候选位置拼接。',{move:true,type:'Layout'})
  const rawShape=[input.batch,4,total,16],rows=input.batch*4*total, dflElements=rows*16
  const rawBoxes=net.reshape('box-logits','Box Logits Slice',joined,[input.batch,64,total])
  const bins=net.reshape('bins','DFL · 16 Bins',rawBoxes,rawShape)
  const max=net.add('max','DFL Reduce Max',[bins],[input.batch,4,total,1],reduce(rows,16),String.raw`m=\max_j X_j`,'每条边独立规约。')
  const shift=net.add('center','DFL Subtract Max',[bins,max],rawShape,vec(dflElements),'X-m','广播最大值。')
  const exp=net.add('exp','DFL Exp',[shift],rawShape,special('exp',dflElements),String.raw`\exp(X-m)`,'每个离散 bin 一次 exp。')
  const sum=net.add('sum','DFL Reduce Sum',[exp],[input.batch,4,total,1],reduce(rows,16),String.raw`s=\sum_j e_j`,'概率分母。')
  const reciprocal=net.add('recip','DFL Reciprocal',[sum],[input.batch,4,total,1],special('reciprocal',rows),'1/s','逐边倒数。')
  const prob=net.add('prob','DFL Normalize',[exp,reciprocal],rawShape,vec(dflElements),'P=e/s','16 个离散 bin 概率。')
  const dist=net.add('projection','DFL Fixed Expectation',[prob],[input.batch,4,total],gemm(rows,1,16),String.raw`d=\sum_{i=0}^{15}iP_i`,'系数 0–15 是冻结权重，计 16 个存储参数与每条边 16 MAC。',{type:'Linear',symbol:'B × 4 × A × 16',substitution:[input.batch,4,total,16].join(' × ')},{'W_fixed':[1,16,1,1]})
  const logits=net.reshape('class-logits','Class Logits',joined,[input.batch,classes,total])
  const scores=net.act('class-sigmoid',logits,'Sigmoid')
  const box=net.add('boxes','Box Decode',[dist],[input.batch,4,total],vec(input.batch*total,14),String.raw`b=\mathrm{dist2bbox}(d,a)\cdot s`,'按网格中心和 stride 解出 xywh。每 anchor 用 4 次加减求角点、4 次算术求中心、2 次减法求宽高、4 次乘法恢复尺度。')
  return net.finish(net.add('output','Boxes + Scores',[box,scores],[input.batch,classes+4,total],{kind:'Layout'},String.raw`Y=[b;\mathrm{score}]`,'部署时再按置信度筛选或做 NMS。NMS 依赖候选分数和实际 IoU，不计入静态网络 MAC/Trace。',{move:true,type:'Layout'}))
}

