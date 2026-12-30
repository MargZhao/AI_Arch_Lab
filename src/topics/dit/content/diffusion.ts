import { math } from '../../../shared/math/render.ts'
import { svg } from '../../../shared/diagram/viewer.ts'
import { sampling,training } from '../diagrams/layouts.ts'

const formula=(t:string)=>'<div class="formula">'+math(t)+'</div>'
export function diffusionContent(){
  return '<div class="prose-grid"><article><h3>训练时构造噪声</h3><p>Forward Diffusion 定义如何污染干净 latent。训练可以任取一个 timestep 并直接采样该噪声等级，无需先跑完之前所有步。</p></article><article><h3>推理时预测，再更新</h3><p>DiT 根据当前 latent、timestep 和条件预测噪声等目标。Sampler 使用预测更新 latent。VAE 编码和解码图像空间与 latent 空间。</p></article></div>'+
    formula(String.raw`z_t=\sqrt{\bar\alpha_t}\,z_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\qquad\epsilon\sim\mathcal N(0,I)`)+
    '<p>z₀ 是干净 latent，zₜ 是 timestep t 的带噪 latent，ε 是高斯噪声，ᾱₜ 是到该步为止的累计信号功率比例。</p>'+
    '<div class="panel dit-demo"><div class="panel-head"><div><h3>Forward Diffusion 数学演示</h3><p>二维教学图形与固定随机噪声。滑块只改变混合系数。</p></div></div><div class="dit-noise-figures">'+
    ['原始教学图形 z₀','固定噪声 ε','带噪图形 zₜ'].map((label,i)=>'<figure><canvas width="96" height="72" data-noise="'+i+'" aria-label="'+label+'"></canvas><figcaption>'+label+'</figcaption></figure>').join('')+
    '</div><div class="dit-demo-controls"><label>噪声功率比例 <input id="dit-noise" type="range" min="0" max="100" value="45"></label><div id="dit-noise-formula"></div></div></div>'+
    '<div class="prose-grid"><article><h3>网络输出与采样更新</h3>'+formula(String.raw`\hat\epsilon=\mathrm{DiT}(z_t,t,c),\qquad z_s=\mathrm{Scheduler}(z_t,\hat\epsilon,t,s)`)+
    '<p>噪声预测的作用是估计式中的 ε。采样器还必须根据 t 和目标 s 的系数恢复信号尺度。</p></article><article><h3>确定性 DDIM（η = 0）</h3>'+
    formula(String.raw`\hat z_0=(z_t-\sqrt{1-\bar\alpha_t}\hat\epsilon)/\sqrt{\bar\alpha_t}`)+
    formula(String.raw`z_s=\sqrt{\bar\alpha_s}\,\hat z_0+\sqrt{1-\bar\alpha_s}\,\hat\epsilon`)+
    '<p>例如 ᾱₜ=0.64，zₜ=0.44，ε̂=−0.20，则 ẑ₀=(0.44+0.12)/0.80=0.70。真实预测有误差，逐步在新 latent 上再求值。</p></article></div>'+
    '<h3>训练与推理</h3><div class="diagram-wrap">'+svg(training,false)+'</div><p>随机 timestep 和已知噪声用于构造监督目标。learn_sigma 开启时，训练还有方差相关目标。</p>'+
    '<div class="diagram-wrap">'+svg(sampling,false)+'</div><p>推理中下一次 DiT 等待 Scheduler 产出的 latent。到末步才解码，本文的算子估计覆盖 latent 域，不包含 VAE 运行成本。</p>'+
    '<h3>ViT、AR LLM 与视觉 DiT</h3>'+comparison()+
    '<p>此专题研究连续 latent 的图像生成。离散文本 Diffusion / Block Diffusion LLM 留作独立专题。</p>'
}
function comparison(){
  const rows=[
    ['输入 / 输出','图像 → 特征或类别','文本上下文 → 下一 token 分布','带噪 latent、时间、条件 → 预测量'],
    ['Token','图像 patch','离散词表 ID 的 embedding','连续 latent patch'],
    ['Attention Mask','通常双向','自回归 Decoder 使用 causal mask','原始视觉 DiT 为全局双向'],
    ['生成过程','一次编码','逐 token 自回归','反复更新整个 latent 网格'],
    ['数据依赖','Block 间 RAW','当前输出 token 成为后续输入','Scheduler 输出供下一次前向'],
    ['KV Cache','通常无跨次推理缓存','保留旧 token 的 K/V','每步 latent 与条件变化，原始模型不跨步复用 K/V'],
    ['计算量扩展','线性层随 N；全局 attention 随 N²','Prefill 多 token；Decode 常受 KV 带宽约束','每次前向有 N、N² 项，再乘 NFE'],
    ['硬件映射','规则 GEMM 与高分辨率 Attention','Prefill 与 Decode 数据流不同','step 内 GEMM 并行，step 间串行']
  ]
  return '<div class="table-scroll"><table><thead><tr><th>维度</th><th>ViT</th><th>AR LLM</th><th>视觉 DiT</th></tr></thead><tbody>'+
    rows.map(([name,...cells])=>'<tr><th scope="row">'+name+'</th>'+cells.map(t=>'<td>'+t+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'
}

export function mountDiffusion(host:HTMLElement){
  const canvases=[...host.querySelectorAll<HTMLCanvasElement>('[data-noise]')]
  const contexts=canvases.map(canvas=>canvas.getContext('2d')!)
  const {width,height}=canvases[0]
  let seed=74821
  const rand=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return (seed+1)/4294967297}
  const noise=Float64Array.from({length:width*height},()=>Math.sqrt(-2*Math.log(rand()))*Math.cos(2*Math.PI*rand()))
  const signal=Float64Array.from(noise,(_,i)=>{
    const x=i%width,y=Math.floor(i/width)
    const peak=(center:number,rise:number,side:number)=>height-y<11+rise*Math.max(0,1-Math.abs(x-center)/side)
    if((x-71)**2+(y-22)**2<9**2)return .95
    if(peak(31,34,27)||peak(59,25,24))return .39
    if(y>height-12)return -.16
    return -.72+(y/height)*.44
  })
  function draw(i:number,values:Float64Array){
    const ctx=contexts[i], image=ctx.createImageData(width,height)
    values.forEach((v,j)=>{
      const value=Math.max(0,Math.min(1,.5+.44*v))
      image.data.set([22+224*value,41+206*value,36+195*value,255],j*4)
    })
    ctx.putImageData(image,0,0)
  }
  draw(0,signal);draw(1,noise)
  const slider=host.querySelector<HTMLInputElement>('#dit-noise')!
  const output=host.querySelector<HTMLElement>('#dit-noise-formula')!
  const update=()=>{
    const n=+slider.value/100,a=Math.sqrt(1-n),b=Math.sqrt(n)
    draw(2,signal.map((v,i)=>a*v+b*noise[i]))
    output.innerHTML=math('z_t='+a.toFixed(3)+'\\,z_0+'+b.toFixed(3)+'\\,\\epsilon')+' <span class="muted">ᾱₜ = '+(1-n).toFixed(2)+'</span>'
  }
  slider.oninput=update
  update()
}

