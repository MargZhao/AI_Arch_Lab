import { math } from '../../../shared/math/render.ts'
import { readingList } from '../../../shared/components/references.ts'
import { diffusionContent } from './diffusion.ts'
import { optimizations,readings,revision,source } from './readings.ts'
import { defaultDit } from '../models/config.ts'
export const sections=[
 ['diffusion','Diffusion 基本原理'],['architecture','DiT 架构与算子图'],['mapping','计算流程与硬件映射'],
 ['optimization','业界主流算法优化'],['reading','推荐阅读']
]
export const views=[
 ['system','生成系统'],['forward','Single Forward'],['block','Block'],['adaln','adaLN-Zero'],['attention','Attention'],['mlp','MLP']
]
const options=(values:(string|number)[],value:string|number)=>values.map(v=>'<option '+(v===value?'selected':'')+'>'+v+'</option>').join('')
export const viewSelect=(selected:string)=>views.map(([id,label])=>'<option value="'+id+'" '+(id===selected?'selected':'')+'>'+label+'</option>').join('')
export function page(){
  return '<div class="shell"><aside class="sidebar" id="dit-sidebar"><span class="side-caption">专题目录</span><nav aria-label="学习板块">'+
    sections.map(([id,label],i)=>'<a href="#/dit/'+id+'" data-section="'+id+'"><span>0'+(i+1)+'</span>'+label+'</a>').join('')+
    '</nav><div class="side-foot"><span></span> Diffusion Transformer 专题</div><div id="sidebar-resize" role="separator" tabindex="0" aria-controls="dit-sidebar" aria-label="调整侧边栏宽度" aria-orientation="vertical" title="拖动调整宽度，双击恢复默认"></div></aside>'+
    '<main class="content dit-site"><div class="hero dit-hero"><div><div class="eyebrow"><i></i> MODEL ARCHITECTURE / GENERATION</div><h1>Diffusion Transformer</h1><p>从 Latent 加噪到 adaLN-Zero。查看单次 DiT 前向的真实算子结构，追踪每一步生成中的数据依赖、计算量与硬件占用。</p><div class="hero-actions"><a class="button primary" href="#/dit/mapping">打开硬件实验 ↗</a><a class="button soft" href="#/dit/architecture">查看算子图 ↓</a></div></div><div class="dit-hero-shape"><code>zₜ</code><span>→</span><code>DiT</code><span>→</span><code>ε̂</code><div>Scheduler · zₜ → zₛ</div></div></div>'+
    '<section id="diffusion"><div class="section-kicker">01 / DIFFUSION</div><h2>Diffusion 基本原理</h2><p class="lede">训练直接构造任意噪声等级，采样按依赖逐次调用模型。</p>'+diffusionContent()+'</section>'+
    '<section id="architecture"><div class="section-kicker">02 / ARCHITECTURE</div><h2>DiT 架构与算子图</h2><p class="lede">原始 DiT 采用类别条件。文本条件在生成系统图中单独标出。</p>'+
    '<div class="panel"><div class="panel-head"><div><h3>DiT 结构</h3><p>总览用符号。Block 和子图的具体维度使用 [符号:值]。</p></div><label>架构视图 <select id="dit-reference-view">'+viewSelect('system')+'</select></label></div>'+
    '<div class="diagram-wrap dit-reference-viewport" id="dit-reference-diagram" tabindex="0" aria-label="可滚动的 DiT 架构图"></div>'+
    '<div class="diagram-symbols"><h4>图中符号</h4><dl><div><dt>A / B / N</dt><dd>A 是模型 Batch，B 是生成 Batch。N 是每张图的 latent patch 数。CFG 开启时 A=2B。</dd></div><div><dt>H_l / W_l / C / p</dt><dd>Latent 高、宽、通道数和 patch 边长。C_out 是噪声及可选方差通道的输出宽度。</dd></div><div><dt>D / h / d_h / D_ff</dt><dd>隐藏维、Head 数、每头宽度与 MLP 扩展维。</dd></div><div><dt>实线 / 紫色虚线 / 棕色虚线</dt><dd>主激活路径、条件或辅助依赖、残差或跨采样步回路。</dd></div></dl></div><div class="inspector" id="dit-reference-inspector"></div></div>'+
    '<div class="prose-grid"><article><h3>adaLN-Zero 条件旁路</h3><p>c 来自 Timestep Embedding 与 Class Embedding 的加法。每层独立执行 SiLU → Linear(D, 6D)，切成 shift_msa、scale_msa、gate_msa、shift_mlp、scale_mlp、gate_mlp。每个向量形状 [A,D]，沿 N 广播。</p><div class="formula">'+math(String.raw`U_1=(1+s_1)\odot\mathrm{LN}(X)+b_1,\quad X_1=X+g_1\odot\mathrm{MSA}(U_1)`)+'</div><div class="formula">'+math(String.raw`U_2=(1+s_2)\odot\mathrm{LN}(X_1)+b_2,\quad Y=X_1+g_2\odot\mathrm{MLP}(U_2)`)+'</div></article>'+
    '<article><h3>Zero 是初始化策略</h3><p>官方初始化将每层调制 Linear 的权重和偏置置零，使 Gate 初始为零、残差块初始接近恒等。Final modulation 和 Final Linear 也零初始化。训练后 Gate 随输入条件与所学参数变化。</p><p>原始 LN 没有可训练仿射参数。Final adaLN 只有 Shift 与 Scale。learn_sigma 打开时输出的后 C 个通道用于表示方差相关参数。</p></article></div></section>'+
    '<section id="mapping"><div class="section-kicker">03 / OPERATOR & TRACE</div><h2>计算流程与硬件映射</h2><p class="lede">DiT-B/2 · 教学默认 256 × 256、50 次 DDIM 更新 · 来源固定至 '+revision.slice(0,7)+'</p>'+
    '<div class="panel"><div class="panel-head"><div><h3>输入与模型参数</h3><p>配置改动会同步更新张量、算子图、GEMM 分析和 Trace。</p></div><a class="button" href="#/dit/operator-mapping">打开算子映射分析器 ↓</a></div><div class="form-strip dit-config">'+
    '<label>模型<select id="dit-family">'+options(['S','B','L','XL'],defaultDit.family)+'</select></label>'+
    [['height','Image H',32,1024],['width','Image W',32,1024],['batch','生成 Batch B',1,4],['steps','采样 Steps · NFE',1,200]].map(([key,label,min,max])=>'<label>'+label+'<input required type="number" id="dit-'+key+'" min="'+min+'" max="'+max+'" step="1" value="'+defaultDit[key as 'height']+'"></label>').join('')+
    '<label>VAE 因子 f<select id="dit-downsample">'+options([4,8,16],8)+'</select></label><label>Latent Patch p<select id="dit-patch">'+options([2,4,8],2)+'</select></label>'+
    '<label>learn_sigma<select id="dit-sigma"><option value="true">开启</option><option value="false">关闭</option></select></label><label>CFG<select id="dit-cfg"><option value="false">关闭</option><option value="true">合并条件 / 无条件 Batch</option></select></label></div>'+
    '<div class="field-error" id="dit-error" role="alert"></div><div class="metrics" id="dit-shapes"></div><div id="dit-hardware"></div></div>'+
    '<div class="panel"><div class="panel-head"><div><h3>全网计算分析</h3><p>Token 与 NFE 改动后的分项成本与理想周期。</p></div></div><div id="dit-summary"></div></div>'+
    '<div class="panel"><div class="panel-head"><div><h3>DiT 算子图</h3><p>与 Trace 双向选择并在各自面板内居中。依赖节点保留虚线边框。</p></div></div>'+
    '<div class="toolbar"><label>图形 <select id="dit-view">'+viewSelect('block')+'<option value="norm">LayerNorm 内部</option><option value="softmax">Softmax 内部</option></select></label><label>Block <select id="dit-layer"></select></label><label>缩放 <input id="dit-zoom" type="range" min="100" max="180" value="100"></label></div>'+
    '<div class="diagram-wrap diagram-viewport" tabindex="0" aria-label="可滚动的 DiT 算子图" id="dit-diagram"></div></div>'+
    '<div class="panel"><div class="panel-head"><div><h3>硬件执行 Trace</h3><p>完整生成可择任一步展开，单次前向可定位任意 Block。</p></div><label>Trace 粒度 <select id="dit-scope"><option value="generation">Level 0 · 完整生成</option><option value="forward">Level 1 · Single Forward + Scheduler</option><option value="block" selected>Level 2 · Single Block</option></select></label></div>'+
    '<div id="dit-step-trace" hidden></div><div id="dit-trace"></div><div id="dit-inspector" class="inspector"></div></div>'+
    '<div id="operator-mapping" class="panel mapping-explorer"></div>'+
    '<details class="sources"><summary>源码与建模边界</summary><p><a href="'+source+'models.py">DiT models.py ↗</a> · <a href="'+source+'sample.py">官方采样脚本 ↗</a> · <a href="'+source+'diffusion/gaussian_diffusion.py">DDIM / DDPM 实现 ↗</a></p>'+
    '<p>S/B/L/XL 的 2/4/8 patch 组合来自官方模型工厂。公开自动下载脚本只支持 XL/2 的 256 或 512 方形配置。矩形、不同 VAE 因子和其他输入是教学 DSE。此处估计张量与周期。</p></details></section>'+
    '<section id="optimization"><div class="section-kicker">04 / OPTIMIZATION</div><h2>业界主流算法优化</h2><p class="lede">对比采样路径、模型改造、精确 kernel 和近似复用。</p><div class="table-scroll"><table><thead><tr><th>技术</th><th>类别</th><th>修改内容</th><th>硬件收益与质量代价</th><th>来源</th></tr></thead><tbody>'+
    optimizations.map(o=>'<tr><th scope="row">'+o.name+'</th><td>'+o.scope+'</td><td>'+o.change+'</td><td>'+o.impact+'</td><td><a href="'+o.url+'">论文 ↗</a></td></tr>').join('')+
    '</tbody></table></div></section><section id="reading"><div class="section-kicker">05 / REFERENCES</div><h2>推荐阅读</h2>'+readingList(readings)+'</section><footer>AI Architecture Lab <a href="#/dit">回到顶部 ↑</a></footer></main></div>'
}

