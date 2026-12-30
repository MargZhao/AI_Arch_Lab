import { math } from '../../../shared/math/render.ts'
import { number } from '../../../shared/components/inspector.ts'
import { convolution,tileFootprint } from '../models/conv.ts'
import { gemmCycles,peakMacs } from '../../../shared/trace/gemm.ts'
import { mobileComparison } from './view.ts'

const input=(name:string,title:string,n:number,min:number,max:number)=>'<label>'+title+'<input type="number" name="'+name+'" value="'+n+'" min="'+min+'" max="'+max+'" step="1" required></label>'
export function mountMobileComparison(host:HTMLElement){
  host.innerHTML='<div class="panel-head"><div><h3>Standard Conv 与 DWConv + PWConv</h3><p>在同一默认 16 × 16 × 4 阵列比较，DW 通道映射到彼此独立的 N lane。</p></div></div>'+
    '<div class="form-strip">'+input('cin','Cin',32,1,256)+input('cout','Cout',64,1,256)+input('side','特征边长',56,2,512)+
    '<label>Activation 精度 <select name="bits"><option value="8">INT8</option><option value="16">FP16</option></select></label></div><div class="cnn-lab-result"></div>'
  const read=(name:string)=>+(host.querySelector<HTMLInputElement|HTMLSelectElement>('[name='+name+']')!.value)
  const result=host.querySelector('.cnn-lab-result')!
  const update=()=>{
    if(host.querySelector('input:invalid')){result.textContent='请输入范围内的整数。';return}
    const v=mobileComparison(read('cin'),read('cout'),read('side'),read('bits'))
    const split=v.depth.macs+v.point.macs
    result.innerHTML='<div class="table-scroll"><table><thead><tr><th>指标</th><th>Dense 3×3</th><th>Depthwise + Pointwise</th></tr></thead><tbody>'+
      [
        ['参数',number(v.dense.params),number(v.depth.params)+' + '+number(v.point.params)],
        ['MAC',number(v.dense.macs),number(v.depth.macs)+' + '+number(v.point.macs)],
        ['K',number(v.dense.work.k),'深度 '+v.depth.work.k+'；逐点 '+v.point.work.k],
        ['理想 cycles',number(v.full),number(v.split)],
        ['阵列利用率',number(100*v.dense.macs/(v.full*v.peak))+'%',number(100*split/(v.split*v.peak))+'%'],
        ['跨算子中间张量','无','['+v.depth.out.join(', ')+']，未融合多读写 '+number(v.extra)+' B']
      ].map(row=>'<tr>'+row.map(s=>'<td>'+s+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'
  }
  host.oninput=update
  host.onchange=update
  update()
}

export function mountHardwareLesson(host:HTMLElement){
  host.innerHTML='<div class="panel-head"><div><h3>Spatial Tiling、Halo 与 Dataflow</h3><p>比较相邻两个输出 Tile，改变几何、精度与阵列形状。</p></div></div>'+
    '<div class="form-strip cnn-field-grid">'+input('th','Output Th',6,1,24)+input('tw','Output Tw',6,1,24)+input('k','Kernel',3,1,9)+input('s','Stride',1,1,6)+input('d','Dilation',1,1,6)+
      input('ci','Cin',16,1,256)+input('co','Cout',32,1,256)+input('mp','Mp',16,1,256)+input('np','Np',16,1,256)+input('kp','Kp',4,1,256)+
    '<label>Activation<select name="ab"><option value="8">INT8</option><option value="16">FP16</option></select></label><label>Weight<select name="wb"><option value="8">INT8</option><option value="4">INT4</option><option value="16">FP16</option></select></label>'+
    '<label>Dataflow <select name="flow"><option value="os">Output Stationary</option><option value="ws">Weight Stationary</option><option value="rs">Row Stationary</option></select></label></div><div class="cnn-lab-result"></div>'
  const read=(key:string)=>+host.querySelector<HTMLInputElement>('[name='+key+']')!.value
  const result=host.querySelector('.cnn-lab-result')!
  function update(){
    if(host.querySelector('input:invalid')){result.textContent='请输入范围内的整数。';return}
    const h=read('th'),w=read('tw'), k=read('k'), s=read('s'),d=read('d'),ci=read('ci'),co=read('co')
    const ab=read('ab')/8,wb=read('wb')/8,flow=host.querySelector<HTMLSelectElement>('[name=flow]')!.value
    const {ih,iw,ke,overlapW}=tileFootprint(h,w,k,s,d)
    const advance=w*s,union=iw+advance, duplicated=overlapW*ih*ci*ab
    const inputSize=ih*iw*ci*ab, weights=k*k*ci*co*wb, out=h*w*co*ab, psum=h*w*co*4,line=Math.max(0,ke-1)*iw*ci*ab
    const work=convolution([1,ci,ih,iw],{cout:co,kh:k,kw:k,stride:s,pad:0,dilation:d,groups:1}).work
    const hw={mp:read('mp'),np:read('np'),kp:read('kp')}
    const mac=2*work.m*work.n*work.k, cycles=2*gemmCycles(work,hw)
    const rows=flow==='rs'?2*inputSize-duplicated:2*inputSize
    const loadWeights=flow==='os'?2*weights:weights
    const traffic=rows+loadWeights+2*out
    // Draw at fixed resolution; rectangle geometry comes from the user's coordinates.
    const sx=390/union,sy=94/ih,w1=iw*sx,x2=advance*sx
    const rect=(x:number,y:number,w:number,h:number,fill:string)=>'<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+fill+'"/>'
    result.innerHTML='<div class="cnn-tiling-figure"><figure><figcaption>Output Tile A / B</figcaption><svg viewBox="0 0 410 64" aria-label="相邻输出切片">'+
      rect(10,10,193,43,'#79b199')+rect(207,10,193,43,'#b1a5d0')+'<text x="91" y="37">A</text><text x="290" y="37">B</text></svg></figure>'+
      '<figure><figcaption>Input 覆盖范围与重叠 Halo</figcaption><svg viewBox="0 0 410 115" aria-label="输入覆盖和相邻切片重复读取区">'+rect(10,8,w1,94,'#79b199')+rect(10+x2,8,w1,94,'#b1a5d0')+
      rect(10+x2,8,overlapW*sx,94,'#edb96a')+rect(10,8,w1,Math.min(94,(ke-1)*sy),'#34775f')+'</svg><small>橙色：重复读取 · 深绿：最多 K_eff−1 行的 Line Buffer</small></figure></div>'+
      '<div class="cnn-formula"><strong>空间几何</strong><code>K_eff = '+d+' × ('+k+' − 1) + 1 = '+ke+' · Hin_tile = ('+h+' − 1) × '+s+' + '+ke+' = '+ih+' · Win_tile = '+iw+'</code></div>'+
      '<dl class="cnn-kv"><div><dt>Input / Output</dt><dd>'+ih+' × '+iw+' × '+ci+' × '+ab+' = '+number(inputSize)+' B；输出 '+number(out)+' B</dd></div>'+
      '<div><dt>Weight</dt><dd>'+k+'² × '+ci+' × '+co+' × '+wb+' = '+number(weights)+' B</dd></div>'+
      '<div><dt>Partial Sum · INT32</dt><dd>'+h+' × '+w+' × '+co+' × 4 = '+number(psum)+' B</dd></div>'+
      '<div><dt>Halo / Line Buffer</dt><dd>'+overlapW+' × '+ih+' × '+ci+' × '+ab+' = '+number(duplicated)+' B；行缓冲 '+number(line)+' B</dd></div></dl>'+
      '<p>两个切片各只有一次输出计算。相邻切片重复搬运 '+number(duplicated)+' B，可按行复用。若堆叠两个相同层，有效感受野为 K_eff + (K_eff−1) × Stride = '+(ke+(ke-1)*s)+'。Stride / Dilation 与边界会限制融合。</p>'+
      '<div class="cnn-formula"><strong>DRAM → Tile RAM · 两个切片</strong><code>'+number(rows)+' B input + '+number(loadWeights)+' B weight + '+number(2*out)+' B output = '+number(traffic)+' B</code></div>'+
      '<p>'+number(mac)+' MAC · '+number(cycles)+' cycles · '+number(100*mac/(cycles*peakMacs(hw)))+'% 阵列利用率 · '+number(mac/traffic)+' MAC/B。列出的三套流量是假设不同驻留策略的可复现教学估计，切换驻留方式保持 MAC 和理想算力周期相同。</p>'+
      '<p>Mp 展开输出位置，Np 展开输出通道，Kp 跨输入通道和核坐标归约。此处 OS 每 Tile 保持 psum，权重重读；WS 跨 Tile 保持权重；RS 保持输入重叠行并复用两块权重。忽略控制开销与卷积内部更细粒度的片内访问。</p>'
  }
  host.oninput=update
  host.onchange=update
  update()
}
export function foldingLesson(){
  return '<h3>量化与融合</h3><p>INT8 推理常用 per-tensor 激活、per-channel 权重和 INT32 累加。Requantization 将累加结果乘回输出尺度，再舍入并饱和。Depthwise/PW 或 Conv/Activation 融合能省下中间写回；结构重参数化在训练后合并等价线性分支。</p>'+
    '<div class="formula">'+math('a_o=\\gamma_o/\\sqrt{\\sigma_o^2+\\epsilon},\\quad W^\\prime_o=a_oW_o,\\quad b^\\prime_o=a_o(b_o-\\mu_o)+\\beta_o')+'</div>'+
    '<p>例如 W=3、b=1、μ=2、有效标准差=2、γ=4、β=5，则 a=2、W′=6、b′=3。x=2 时原 Conv+BN 与折叠后均为 15。折叠使用冻结的 BN 统计，可减少一次中间 Feature Map 的写入和读取。</p>'
}

