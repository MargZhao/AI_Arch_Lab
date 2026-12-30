import { math } from '../../../shared/math/render.ts'
import { esc } from '../../../shared/diagram/viewer.ts'
import { number } from '../../../shared/components/inspector.ts'
import { shape } from '../../../shared/tensor/types.ts'
import { convolution,depthwiseCycles,numel,type ConvConfig,type ImageShape } from '../models/conv.ts'
import { defaultHardware } from '../../../shared/trace/schedule.ts'
import { gemmCycles,peakMacs } from '../../../shared/trace/gemm.ts'
import { coefficient,convKinds,pixel,separable,terms,windowGroups,type ConvKind } from './sample.ts'
import { operations } from './elementwise.ts'

const option=(s:string)=>'<option>'+esc(s)+'</option>'
const field=(id:string,label:string,value:number,min:number,max:number)=>
  '<label>'+label+'<input type="number" data-field="'+id+'" min="'+min+'" max="'+max+'" value="'+value+'" step="1" required></label>'
const mat=(values:(string|number)[],width:number,classes=(i:number)=>'',title='')=>
  '<div class="cnn-cell-grid" style="--columns:'+width+'" aria-label="'+esc(title)+'">'+values.map((v,i)=>'<span class="'+classes(i)+'">'+esc(v)+'</span>').join('')+'</div>'

export function mountPlayground(host:HTMLElement){
  host.innerHTML='<div class="panel-head"><div><h3>卷积与逐步累加</h3><p>先移动输出位置，再按归约项查看输入、权重和部分和。数值示例固定，无需模型权重。</p></div></div>'+
    '<div class="form-strip cnn-field-grid"><label>卷积<select data-kind>'+convKinds.map(option).join('')+'</select></label>'+
    field('b','Batch',1,1,4)+field('h','Hin',7,2,512)+field('w','Win',7,2,512)+field('cin','Cin',4,1,256)+field('cout','Cout',8,1,256)+
    field('kh','Kh',3,1,9)+field('kw','Kw',3,1,9)+field('s','Stride',1,1,8)+field('p','Padding',1,0,12)+field('d','Dilation',1,1,8)+field('g','Groups',1,1,256)+
    '<label>Activation 精度<select data-ab><option value="8">INT8</option><option value="16">FP16</option></select></label>'+
    '<label>Weight 精度<select data-wb><option value="8">INT8</option><option value="4">INT4</option><option value="16">FP16</option></select></label></div>'+
    '<div class="toolbar"><button type="button" data-action="prev">上一个输出</button><button type="button" data-action="next">下一个输出</button>'+
    '<button type="button" data-action="term">单步 MAC</button><button type="button" data-action="play">播放</button><button type="button" data-action="reset">重置</button>'+
    '<label>输出通道 <input type="number" data-outc min="0" value="0"></label>'+
    '<label>实现方式 <select data-algo><option>Direct Convolution</option><option>Explicit Im2Col + GEMM</option><option>Implicit GEMM</option></select></label></div>'+
    '<div class="cnn-lab-result" data-result></div>'
  const find=<T extends HTMLElement=HTMLElement>(q:string)=>host.querySelector<T>(q)!
  const inputs=[...host.querySelectorAll<HTMLInputElement>('[data-field]')]
  const control=(key:string)=>find<HTMLInputElement>('[data-field='+key+']')
  const v=(key:string)=>control(key).valueAsNumber
  const kind=find<HTMLSelectElement>('[data-kind]')
  const outc=find<HTMLInputElement>('[data-outc]')
  let pos=0,current=0,timer:number|undefined
  const stop=()=>{if(timer!==undefined)window.clearInterval(timer);timer=undefined;find('[data-action=play]').textContent='播放'}
  function render(){
    const result=find('[data-result]')
    if(inputs.some(f=>!f.validity.valid)){result.textContent='请填写范围内的整数。';return}
    const op=kind.value as ConvKind
    const inp:ImageShape=[v('b'),v('cin'),v('h'),v('w')]
    const isDepth=op==='Depthwise Conv2D'||op==='Depthwise Separable Conv'
    const cfg:ConvConfig={cout:isDepth?inp[1]:v('cout'),kh:v('kh'),kw:v('kw'),stride:v('s'),pad:v('p'),dilation:v('d'),groups:isDepth?inp[1]:op==='Group Conv'?v('g'):1,transpose:op==='Transposed Conv'}
    try{
      const core=convolution(inp,cfg)
      const stage=op==='Depthwise Separable Conv'?separable(inp,{...cfg,cout:v('cout')}):undefined
      const dims=stage?.point.out??core.out
      const [,channels,H,W]=core.out
      const selected=Math.max(0,Math.min(channels-1,Math.trunc(outc.valueAsNumber||0)))
      outc.max=String(channels-1)
      outc.value=String(selected)
      pos=(pos+H*W)%(H*W)
      const y=Math.floor(pos/W),x=pos%W
      const s=terms(inp,cfg,y,x,selected),idx=Math.min(current,s.values.length-1)
      const term=s.values[idx]
      const ih=Math.min(inp[2],9),iw=Math.min(inp[3],9)
      const iy=Math.min(inp[2]-ih,Math.max(0,Math.floor(term.y)-Math.floor(ih/2)))
      const ix=Math.min(inp[3]-iw,Math.max(0,Math.floor(term.x)-Math.floor(iw/2)))
      const a=Array.from({length:ih*iw},(_,i)=>pixel(term.c,iy+Math.floor(i/iw),ix+i%iw))
      const kernel=Array.from({length:cfg.kh*cfg.kw},(_,i)=>coefficient(selected,term.c-s.first,Math.floor(i/cfg.kw),i%cfg.kw))
      const algo=find<HTMLSelectElement>('[data-algo]').value
      const bit=+find<HTMLSelectElement>('[data-ab]').value,wbit=+find<HTMLSelectElement>('[data-wb]').value
      const walk=cfg.transpose?'按输出反向找到满足 stride 整除的输入散射点。无对应输入的项贡献为 0。':
        '选中输出窗口中的采样点随 dilation 间隔变化。边界以 0 补齐。'
      const traffic=algo.startsWith('Explicit')?(cfg.transpose?core.work.m*core.work.n*core.work.groups:core.work.m*core.work.k*core.work.groups)*bit/8*2:0
      const algoInfo=algo.startsWith('Direct')?'沿 (i,j,c,u,v) 采样并积累，局部寄存器保存 partial sum。':algo.startsWith('Explicit')?(cfg.transpose?'显式 GEMM 后物化散射缓冲，再执行 col2im。':'将每个窗口的 R 个采样写成一行，再把矩阵读取进阵列。'):'用地址生成器按 Tile 即时采样，阵列看到逻辑矩阵。'
      const oh=Math.min(H,7),ow=Math.min(W,9),oy=Math.min(H-oh,Math.max(0,y-3)),ox=Math.min(W-ow,Math.max(0,x-4))
      const connection=Array.from({length:Math.min(inp[1],24)},(_,i)=>{
        const start=Math.max(0,Math.min(inp[1]-24,s.first-3))
        const c=start+i
        return '<span class="'+(c>=s.first&&c<s.last?'included':'')+'">C'+c+'</span>'
      }).join('')
      result.innerHTML='<div class="cnn-3"><div><h4>Input · channel '+term.c+'</h4><small>原点 ('+iy+', '+ix+') · '+shape(inp)+'</small>'+
        mat(a,iw,i=>{const py=iy+Math.floor(i/iw),px=ix+i%iw;const visible=s.values.some(v=>v.c===term.c&&v.valid&&v.x===px&&v.y===py);return term.valid&&px===term.x&&py===term.y?'picked':visible?'window':''},'当前输入和窗口')+'</div>'+
        '<div><h4>Weight · kernel</h4><small>'+shape(core.weights)+' · '+wbit+' bit</small>'+
        mat(kernel,cfg.kw,i=>i===term.u*cfg.kw+term.v?'picked':'window','当前卷积核')+'</div>'+
        '<div><h4>Output · ('+y+', '+x+'), channel '+selected+'</h4><small>'+shape(dims)+'</small>'+
        mat(Array.from({length:oh*ow},(_,i)=>oy+Math.floor(i/ow)===y&&ox+i%ow===x?s.total:'·'),ow,i=>oy+Math.floor(i/ow)===y&&ox+i%ow===x?'picked':'','当前输出位置')+'</div></div>'+
        '<div class="cnn-formula"><strong>归约 '+(idx+1)+' / '+s.values.length+'</strong><code>'+term.a+' × '+term.w+' = '+term.a*term.w+' · partial = '+term.partial+' · 最终 = '+s.total+'</code></div>'+
        '<p>'+walk+' 输出 C'+selected+' 只读取输入 C'+s.first+'…C'+(s.last-1)+'，组 '+(s.group+1)+' / '+cfg.groups+'。尺寸和 MAC 按整张图计算，演示取 Batch 0。</p>'+
        '<div class="cnn-channels" aria-label="通道连接关系">'+connection+'</div>'+
        '<dl class="cnn-kv"><div><dt>逻辑 GEMM / group</dt><dd>[M:'+core.work.m+', K:'+core.work.k+'] × [K:'+core.work.k+', N:'+core.work.n+'] × '+cfg.groups+' 独立组</dd></div>'+
        '<div><dt>参数量</dt><dd>'+core.weights.join(' × ')+' = '+number(core.params)+'</dd></div><div><dt>计算量</dt><dd>G × M × N × K = '+cfg.groups+' × '+core.work.m+' × '+core.work.n+' × '+core.work.k+' = '+number(core.macs)+' MAC</dd></div>'+
        '<div><dt>一次逻辑 I/O</dt><dd>('+numel(inp)+' + '+numel(core.out)+') × '+bit+'/8 + '+core.params+' × '+wbit+'/8 = '+number((numel(inp)+numel(core.out))*bit/8+core.params*wbit/8)+' B</dd></div></dl>'+
        '<p>'+algoInfo+' 额外显式缓冲写入 + 读取 '+number(traffic)+' B。MMP 负责 MAC，AGU 处理采样与布局。可并行输出空间和输出通道，K 需要归约。低 K 的 DWConv 往往利用率较低，真实带宽瓶颈取决于复用与数据布局。</p>'+
        (stage?'<p class="cnn-formula">Pointwise 第二级 · '+shape(stage.depth.out)+' → '+shape(stage.point.out)+'，权重 '+shape(stage.point.weights)+'。总计 '+number(stage.depth.macs+stage.point.macs)+' MAC 与 '+number(stage.depth.params+stage.point.params)+' 参数。</p>':'')
      return s.values.length
    }catch(e){result.textContent=(e as Error).message;return 0}
  }
  function advance(){
    const length=render()??0
    if(!length)return
    if(++current>=length){current=0;pos++}
    render()
  }
  kind.onchange=()=>{
    stop()
    const set=(key:string,n:number)=>control(key).value=String(n)
    set('kh',kind.value==='Pointwise Conv2D'?1:3);set('kw',v('kh'))
    set('d',kind.value==='Dilated Conv'?2:1);set('p',kind.value==='Pointwise Conv2D'?0:v('d'))
    set('s',kind.value==='Transposed Conv'?2:1);set('g',kind.value==='Group Conv'?2:1)
    pos=0;current=0;render()
  }
  host.oninput=e=>{if((e.target as HTMLElement).matches('input')){current=0;render()}}
  host.onchange=e=>{if((e.target as HTMLElement)!==kind)render()}
  host.onclick=e=>{
    switch((e.target as HTMLElement).dataset.action){
      case 'prev':pos--;current=0;render();break
      case 'next':pos++;current=0;render();break
      case 'term':advance();break
      case 'reset':stop();pos=0;current=0;render();break
      case 'play':
        if(timer!==undefined)stop()
        else {timer=window.setInterval(advance,180);find('[data-action=play]').textContent='暂停'}
        break
    }
  }
  render()
  return stop
}

export function mountOther(host:HTMLElement){
  host.innerHTML='<div class="panel-head"><div><h3>Pooling、归一化、激活与布局</h3><p>调整示例输入 x，观察每类算子的数值结果。</p></div></div><div class="toolbar"><label>算子 <select>'+operations.map(o=>option(o[0])).join('')+'</select></label><label>输入 x <input type="range" min="-8" max="8" value="-2"></label></div><div class="cnn-lab-result"></div>'
  const choice=host.querySelector('select')!,slider=host.querySelector('input')!,result=host.querySelector('.cnn-lab-result')!
  const update=()=>{
    const [name,why,shapes,formula,example,work,mapping]=operations[choice.selectedIndex]
    result.innerHTML='<h4>'+name+'</h4><p>'+why+'</p><div class="formula">'+math(formula)+'</div><p><code>'+esc(shapes)+'</code></p><div class="cnn-formula"><strong>x = '+slider.value+'</strong><code>'+esc(example(+slider.value))+'</code></div><p>'+work+'。'+mapping+'</p>'
  }
  choice.onchange=slider.oninput=update
  update()
}
export function mountWindow(host:HTMLElement){
  host.innerHTML='<div class="panel-head"><div><h3>Window Partition、Shift 与 Reverse</h3><p>用颜色区分窗口。点击 token，在 mask 矩阵中查看它允许读取的 key。</p></div></div>'+
    '<div class="toolbar"><label>示例 <select data-size><option>8 × 8 · w=4 · s=2</option><option>Swin-T · 56 × 56 · w=7 · s=3</option></select></label><button data-mode="0">Partition</button><button data-mode="1">Shift + Mask</button><button data-mode="2">Reverse</button><button data-win-play>播放</button></div><div class="cnn-lab-result"></div>'
  const preset=host.querySelector<HTMLSelectElement>('[data-size]')!
  const result=host.querySelector('.cnn-lab-result')!
  let mode=0,selected=0,timer:number|undefined
  const stop=()=>{if(timer!==undefined)window.clearInterval(timer);timer=undefined;host.querySelector('[data-win-play]')!.textContent='播放'}
  function render(){
    const real=preset.selectedIndex===1,size=real?56:8,w=real?7:4,s=real?3:2,shift=mode? s:0
    const data=windowGroups(size,w,shift)
    const current=data[selected]??data[0]
    const visibleSide=real?14:8
    const field=(mode===1?data.slice().sort((a,b)=>(a.py*size+a.px)-(b.py*size+b.px)):data)
      .filter(t=>mode===1?t.px<visibleSide&&t.py<visibleSide:t.x<visibleSide&&t.y<visibleSide)
    const keys=data.filter(t=>t.group===current.group).sort((a,b)=>(a.py*size+a.px)-(b.py*size+b.px))
    const total=size*size,per=w*w
    result.innerHTML='<div class="cnn-window-layout"><div><h4>'+['原始坐标的窗口分组','循环位移后分窗','窗口结果映射回原坐标'][mode]+'</h4>'+
      '<div class="cnn-cell-grid cnn-window-grid" style="--columns:'+visibleSide+'">'+field.map(t=>{
        const id=t.y*size+t.x
        return '<button type="button" class="window-'+(t.group%4)+(id===selected?' picked':'')+'" data-token="'+id+'" title="原坐标 '+t.y+','+t.x+' → '+t.py+','+t.px+'">'+id+'</button>'
      }).join('')+'</div></div><div><h4>选中 Query '+selected+' 的 Key mask（窗口 '+current.group+'）</h4>'+
      mat(keys.map(k=>!shift||k.region===current.region?'✓':'×'),w,i=>!shift||keys[i].region===current.region?'window':'masked','允许或禁止访问的键')+
      '<small>✓ 可见 · × 跨循环边界，logit 加 mask</small></div></div>'+
      '<p>'+total+' token、'+total/per+' 窗口、每窗 '+per+' token。示例 h=3，dₕ=32，Q / K / V 为 ['+total/per+', 3, '+per+', 32]，score 为 ['+total/per+', 3, '+per+', '+per+']。'+
      (real?'画布只显示 14 × 14 的区域，其余 Token 同样参与统计。':'')+'</p>'+
      '<p><code>QK + PV: 2N²D（全局） vs 2Nw²D（局部）</code> = '+number(2*total**2*96)+' vs '+number(2*total*per*96)+' MAC。两者均另计 QKV / 输出投影的 4ND²。</p>'
    for(const button of host.querySelectorAll<HTMLElement>('[data-mode]'))button.setAttribute('aria-pressed',String(Number(button.dataset.mode)===mode))
  }
  host.onclick=e=>{
    const element=(e.target as Element).closest<HTMLElement>('button')
    if(element?.dataset.mode!==undefined){stop();mode=+element.dataset.mode;render()}
    if(element?.dataset.token!==undefined){selected=+element.dataset.token;render()}
    if(element?.hasAttribute('data-win-play')){
      if(timer!==undefined)stop()
      else {timer=window.setInterval(()=>{mode=(mode+1)%3;render()},800);element.textContent='暂停'}
    }
  }
  preset.onchange=()=>{selected=0;render()}
  render()
  return stop
}

export function mobileComparison(cin:number,cout:number,side:number,bits:number){
  const dense=convolution([1,cin,side,side],{kh:3,kw:3,stride:1,pad:1,dilation:1,groups:1,cout})
  const {depth,point}=separable([1,cin,side,side],{kh:3,kw:3,stride:1,pad:1,dilation:1,groups:cin,cout})
  const full=gemmCycles(dense.work,defaultHardware),dw=depthwiseCycles(depth.work,defaultHardware,true),pw=gemmCycles(point.work,defaultHardware)
  return {dense,depth,point,full,split:dw+pw,peak:peakMacs(defaultHardware),extra:2*numel(depth.out)*bits/8}
}

