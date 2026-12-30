import { readingList } from '../../shared/components/references.ts'
import type { Reference } from '../../shared/tensor/types.ts'
import { number } from '../../shared/components/inspector.ts'
import { svg,chain } from '../../shared/diagram/viewer.ts'
import { buildModel,modelIds,models,type ModelId } from './models/registry.ts'
import { totals } from './models/stats.ts'
import { mobileBlocks } from './models/classifiers.ts'
import { foldingLesson } from './playground/hardware.ts'

const arxiv=(id:string)=>'https://arxiv.org/abs/'+id
const refs:Reference[]=[
  {category:'模型原理',title:'Deep Residual Learning',url:arxiv('1512.03385'),difficulty:'入门',why:'从残差优化问题理解 BasicBlock 与 Bottleneck。',section:'§3.2–3.3，Table 1'},
  {category:'模型原理',title:'MobileNetV2',url:arxiv('1801.04381'),difficulty:'中等',why:'理解 inverted residual 和线性瓶颈。',section:'§3'},
  {category:'模型原理',title:'Searching for MobileNetV3',url:arxiv('1905.02244'),difficulty:'中等',why:'对照 SE、Hardswish 与移动模型。',section:'§5，Table 1'},
  {category:'模型原理',title:'Ultralytics v8.2.0',url:'https://github.com/ultralytics/ultralytics/tree/v8.2.0',difficulty:'中等',why:'理解 YAML 的跨层索引和检测后处理。',section:'yolov8.yaml / Detect / DFL'},
  {category:'图像恢复与视觉注意力',title:'U-Net',url:arxiv('1505.04597'),difficulty:'入门',why:'通过对称编码与解码理解空间细节保留。',section:'Figure 1'},
  {category:'图像恢复与视觉注意力',title:'NAFNet',url:arxiv('2204.04676'),difficulty:'中等',why:'理解门控乘法与简化通道注意力。',section:'§3，Figure 2'},
  {category:'图像恢复与视觉注意力',title:'Swin Transformer',url:arxiv('2103.14030'),difficulty:'中等',why:'理解层级模型、shift 与窗口边界。',section:'§3，Figure 2 和 4'},
  {category:'图像恢复与视觉注意力',title:'SCUNet',url:arxiv('2203.13278'),difficulty:'进阶',why:'对照盲降噪训练噪声与混合算子块。',section:'Swin-Conv-UNet / Data Synthesis'},
  {category:'部署与硬件',title:'Qualcomm AI Hub 量化与编译教学',url:'https://workbench.aihub.qualcomm.com/docs/hub/walkthrough.html',difficulty:'实践',why:'对照 MobileNet 校准、精度、编译和真机 profile 的关系。',section:'Quantization / Compile / Profile'},
  {category:'部署与硬件',title:'Apple ANE 部署工程文章',url:'https://machinelearning.apple.com/research/neural-engine-transformers',difficulty:'进阶',why:'具体讨论移动端的张量布局与算子选择。',section:'Principle 1–4'}
]

const entries={
  resnet:[
    ['从残差到瓶颈','BasicBlock 用两层 3×3。ResNet50 Bottleneck 先用 1×1 压到较窄通道，3×3 在窄空间计算，最后用 1×1 扩张至 4 倍通道。若输入和输出形状相同，捷径用 identity；首个 block 用投影对齐。'],
    ['阶段结构','C2–C5 分别包含 3、4、6、3 个 Bottleneck。224 图像经 stem / max pool 成 56×56，随后得到 56/28/14/7 四级网格。torchvision v1.5 在 Bottleneck 的 3×3 上做 stride。'],
    ['硬件观察','空间位置进入 M，输出通道进入 N，输入通道和核进入 K。残差直到 Add 才能释放。Conv–BN–ReLU 可融合，节省中间激活流量；分类头先执行全局平均池化。']
  ],
  mobile:[
    ['从普通卷积到轻量块','Standard Conv → Depthwise + Pointwise → Inverted Residual → Linear Bottleneck → Squeeze-and-Excitation。DW 负责空间邻域，PW 混通道。'],
    ['扩张与压缩','在低维残差输入上扩张通道，再做省 MAC 的逐通道卷积。Projection 线性压回紧凑输出，避免再用激活截断瓶颈。只有 stride=1 且通道一致时才能加回输入。'],
    ['SE 与映射','Spatial GAP 汇集全图，两个 1×1 产生 Hardsigmoid 门并广播。Hardswish 以分段算术替代 SiLU 的特殊函数。DW 后激活常驻与否会影响延迟，即使 MAC 下降也可能被短 K 和带宽限制。']
  ],
  yolo:[
    ['检测输出','分类为整张图打一份分数，检测为每个候选位置回归边框和类别。xywh 表示中心、宽、高。默认使用 640×640 的图像和 COCO 的 80 类。'],
    ['Backbone 与 Neck','C2f 把特征分两路，一路经过多次 Bottleneck，再拼回所有中间输出。SPPF 复用串接 5×5 max pool。FPN 自顶向下上采样后和浅层特征拼接，PAN 再降采样补充深层定位信息。'],
    ['多尺度头与 DFL','P3/P4/P5 分辨率为 80×80 / 40×40 / 20×20，通道 64/128/256。Anchor-free Head 的每个网格位置输出 4×16 边框分布和类别 logits。DFL 对每条边求期望，从网格中心解码，再按置信度与 IoU 做 NMS。'],
    ['硬件观察','Neck 的跨层特征需要等到消费者就绪，Concat 可通过布局描述避免拷贝。NMS 是依数据而变的候选筛选与比较，此处可单独观察小例子。']
  ],
  nafnet:[
    ['U-Net 与 AINR','Encoder 压缩空间并提取上下文，Bottleneck 做低分辨率处理，Decoder 恢复分辨率。跨层 Skip 保留边缘和纹理。AI Noise Reduction 将含噪 RGB 映射为同尺寸 RGB；SCUNet 可直接复用此图。'],
    ['NAFBlock 两个支路','LayerNorm → 1×1 Expansion → DW 3×3 → SimpleGate → SCA → 1×1 Projection → β 残差。第二个支路以 LN / 1×1 / SimpleGate / 1×1 / γ 残差实现 FFN。SimpleGate 将通道等分后逐元素相乘，因此整体仍为非线性。'],
    ['SIDD width64 与边界','Encoder [2,2,4,8]、Middle 12、Decoder [2,2,2,2]。普通 NAFNet 将 H/W 补到 16 的倍数并最终裁回。PixelShuffle 只重排地址；GAP 的全局依赖限制完全流式执行。']
  ],
  swin:[
    ['从 ViT 到分层窗口','全局 ViT 的所有 token 互相关联。Swin-T 用 4×4 Patch Embedding，按 2×2 Patch Merging 减少空间网格并加倍通道。阶段深度 [2,2,6,2]，通道 96/192/384/768。'],
    ['W-MSA 与 SW-MSA','每个 7×7 Window 内算 Attention。相邻层交替 shift 让跨窗口信息传播，循环移位后的远端边界通过 mask 排除。位置偏置表按相对位移查表。'],
    ['小矩阵利用率','窗口缩短 QK/PV 的 token 维；每头处理 49 token，Mp/Np 尾块明显。窗口可以分组执行或保持 SRAM 驻留。QKV/Output 和 FFN 按 token 计，单独列出。']
  ],
  scunet:[
    ['Blind Denoising','实际噪声可能混合多种分布、压缩和空间非均匀性。盲降噪无需由用户提供噪声量级。网络使用四尺度 U-Net 与加法 Skip，输入先用复制边界补齐到 64 的倍数。'],
    ['Swin-Conv 的两条路','1×1 预融合后按通道等分。CNN 路径做两层 3×3 与本地残差，Transformer 路径做窗口 Attention 与 MLP。两路都完成才能 Concat，再用 1×1 与输入残差合并。'],
    ['硬件观察','独立阵列提高分支重叠，但固定算力预算下性能取决于资源分配、共享向量/SFU 和实际关键路径。Shift/Window 布局与 Softmax 是 NAFNet 不具备的开销。可在下方比较两模型。']
  ]
} satisfies Record<ModelId,string[][]>
export const sections=[['overview','Overview'],['playground','Operator Playground'],...modelIds.map(id=>[id,models[id].name]),['hardware','Hardware Mapping'],['references','References']]
const title=(id:string,heading:string,text='')=>'<div class="section-kicker">'+id+'</div><h2>'+heading+'</h2>'+(text?'<p class="lede">'+text+'</p>':'')
const modelButton=(id:ModelId)=>'<a class="button" href="#/cnn/'+id+'">打开 '+models[id].name+' 实验 ↓</a>'
const unet=()=>{
  const nodes=[
    {id:'input',label:'Noisy RGB',x:20,y:38,kind:'Layout'},
    {id:'enc',label:'Encoder ↓',x:223,y:115,kind:'GEMM'},
    {id:'mid',label:'Bottleneck',x:426,y:192,kind:'GEMM'},
    {id:'dec',label:'Decoder ↑',x:629,y:115,kind:'GEMM'},
    {id:'out',label:'Restored RGB',x:832,y:38,kind:'Layout'}
  ]
  const d=chain('U-Net',nodes,[['B','3','H','W'],['B','C₂','H₂','W₂'],['B','C₃','H₃','W₃'],['B','3','H','W']],1000)
  d.edges.push({from:'enc',to:'dec',kind:'aux',points:[[295,115],[295,76],[701,76],[701,115]],label:'跨尺度 Skip · 保留空间细节',labelAt:[498,66]})
  return '<div class="panel" id="unet"><div class="panel-head"><div><h3>U-Net 基础</h3><p>Downsample 获取上下文，Upsample 恢复网格，Skip 保持边缘和纹理。</p></div></div><div class="diagram-wrap">'+svg(d,false)+'</div></div>'
}
function compared(){
  return '<div class="table-scroll"><table class="cnn-compare"><thead><tr><th>Model</th><th>Task</th><th>Architecture / Key Blocks</th><th>Parameters</th><th>MAC</th><th>Input / Output</th><th>Hardware</th></tr></thead><tbody>'+
    modelIds.map(id=>{
      const entry=models[id],data=totals(buildModel(id))
      return '<tr><th><a href="#/cnn/'+id+'">'+entry.name+'</a></th><td>'+entry.task+'</td><td>'+entry.kind+'<br>'+entry.blocks+'</td><td>'+number(data.params)+'</td><td>'+number(data.mac)+'</td><td>'+entry.size+'×'+entry.size+'<br>'+entry.path+'</td><td>'+entry.focus+'</td></tr>'
    }).join('')+'</tbody></table></div>'
}
function featurePyramid(){
  const planes=(x:number,y:number,side:number,depth:number)=>Array.from({length:depth},(_,i)=>{
    const offset=(depth-1-i)*5
    return '<rect class="plane" x="'+(x+offset)+'" y="'+(y-offset)+'" width="'+side+'" height="'+side+'" rx="2"/>'
  }).join('')
  return '<svg class="cnn-shapes" viewBox="0 0 585 124" role="img" aria-label="示例特征金字塔：空间分辨率减半，同时增加特征通道">'+
    planes(18,31,53,3)+planes(243,51,33,5)+planes(476,64,20,8)+
    '<text x="18" y="110">[B, 3, H, W]</text><text x="221" y="110">[B, D, H/2, W/2]</text><text x="440" y="110">[B, 2D, H/4, W/4]</text>'+
    '<text x="123" y="60">Stride 2 →</text><text x="339" y="60">Stride 2 →</text></svg>'
}
function overview(){
  return '<section id="overview">'+title('OVERVIEW','CNN 基础与模型总览','从像素、局部窗口到多尺度视觉流水线。')+
    '<div class="prose-grid"><article><h3>像素、通道与 Feature Map</h3><p>Pixel 是空间位置 (h,w)，RGB 每位置有三个值。NCHW 依次表示 Batch、Channel、Height、Width。Cin 和 Cout 是卷积前后的通道数，Kh 和 Kw 是核的采样高度和宽度。每个输出核在不同空间位置共享权重，生成一张 Feature Map。</p><div class="cnn-formula"><code>[B, Cin, H, W] · W[Cout, Cin/G, Kh, Kw] → [B, Cout, Hout, Wout]</code></div></article>'+
    '<article><h3>Layer、Block、Stage</h3><p>Layer 是一个计算层，Block 将一组层组合并复用，Stage 通常含多个同尺度 Block。步幅降采样使后层覆盖更大的输入感受野，增加通道可编码更多语义。H/W 各减半时位置减为四分之一；通道成本随输入和输出通道相乘，因此通道增长可能抵消这部分节省。</p></article></div>'+
    featurePyramid()+'<div class="prose-grid"><article><h3>Backbone、Neck、Head</h3><p>Backbone 提取特征，Neck 在同尺度或不同尺度融合，Head 将特征投影为任务结果。Encoder 压缩空间，Bottleneck 处理上下文，Decoder 恢复网格。Skip 把较早的细节或残差送到后续算子。</p></article>'+
    '<article><h3>任务与数据流</h3><p>分类给整图类别；检测给目标和边框；分割给像素标签；降噪保持尺寸修复像素；超分辨率增大网格。CNN 使用局部共享权重和 Halo 复用。ViT 常用跨 token 注意力。AR LLM 的 Decode 按新 token 推进并反复读取 KV。三者在阵列 K 维、数据复用和峰值缓冲方面不同。</p></article></div>'+
    compared()+'<p class="muted">表按 Batch 1、默认尺寸计算。MAC 只含矩阵/卷积，注意力与后处理中的比较、Softmax 等另计。模型输出边界见各章。</p></section>'
}
function sectionModel(id:ModelId){
  const model=models[id]
  const detail=id==='mobile'?'<details><summary>15 个 Inverted Residual 的参数</summary><div class="table-scroll"><table><thead><tr><th>Block</th><th>Cin</th><th>K</th><th>Expansion</th><th>Cout</th><th>SE</th><th>激活</th><th>Stride</th></tr></thead><tbody>'+
    mobileBlocks.map((row,i)=>'<tr><td>'+i+'</td>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table></div></details><div class="panel" id="cnn-mobile-compare"></div>':
    id==='yolo'?'<div class="panel" id="cnn-nms"></div>':id==='swin'?'<div class="panel" id="cnn-window-demo"></div>':
    id==='scunet'?'<p><a href="#/cnn/nafnet">复习 U-Net</a> · <a href="#/cnn/swin">复习 Window Attention</a></p><div class="table-scroll"><table><thead><tr><th>降噪工作负载</th><th>NAFNet</th><th>SCUNet</th></tr></thead><tbody><tr><th>通道交互</th><td>1×1、DW、SimpleGate、全局 GAP/SCA</td><td>密集 CNN 支路与 W/SW-MSA；bias/mask/Softmax</td></tr><tr><th>数据流</th><td>PixelShuffle 与长 Skip；SCA 阻塞全局流式</td><td>窗口布局、TransposeConv、两分支 Concat 屏障</td></tr></tbody></table></div>':''
  return '<section id="'+id+'">'+title(model.task+' / '+model.kind,model.name,model.path+' · '+model.version)+
    (id==='nafnet'?unet():'')+'<div class="cnn-3 cnn-model-notes">'+entries[id].map(([heading,body])=>'<article><h3>'+heading+'</h3><p>'+body+'</p></article>').join('')+'</div>'+
    detail+'<div data-model-root="'+id+'"><p>'+modelButton(id)+'</p></div></section>'
}
export function content(){
  return '<div class="shell"><aside class="sidebar" id="cnn-sidebar"><span class="side-caption">专题目录</span><nav aria-label="学习板块">'+sections.map(([id,label])=>'<a href="#/cnn/'+id+'" data-cnn-nav="'+id+'">'+label+'</a>').join('')+
    '</nav><div id="sidebar-resize" role="separator" tabindex="0" aria-controls="cnn-sidebar" aria-orientation="vertical" aria-label="调整侧边栏宽度"></div></aside>'+
    '<main class="content cnn-site"><div class="hero cnn-hero"><div><div class="eyebrow"><i></i> MODEL ARCHITECTURE / SPATIAL</div><h1>CNN 与视觉骨干</h1><p>从卷积滑窗、残差与多尺度特征开始，沿着真实模型的算子 DAG 查看移动 NPU 的 Tile、带宽与执行时间。</p><div class="hero-actions"><a class="button primary" href="#/cnn/playground">打开算子实验台 ↓</a><a class="button" href="#/cnn/resnet">进入 ResNet50 ↗</a></div></div>'+
    '<div class="cnn-hero-grid" aria-label="局部窗口对特征图进行映射">'+Array.from({length:48},(_,i)=>'<i class="'+(i%8>=2&&i%8<=4&&Math.floor(i/8)>=1&&Math.floor(i/8)<=3?'on':'')+'"></i>').join('')+'</div></div>'+
    overview()+'<section id="playground">'+title('OPERATOR PLAYGROUND','基础算子交互实验台','改变卷积几何、计算次序和量化位宽，观察输出位置的真实局部依赖。')+'<div class="panel" id="cnn-play"></div><div class="panel" id="cnn-other"></div></section>'+
    modelIds.map(sectionModel).join('')+
    '<section id="hardware">'+title('HARDWARE MAPPING','通用硬件映射与数据流','用两块相邻 Tile 观察阵列利用率、数据驻留和访问开销。')+
    '<p>Direct、显式 Im2Col 与 Implicit GEMM 的窗口、权重和部分和在 <a href="#/cnn/playground">算子实验台</a> 共用同一案例。这里比较 Halo、并行维度与驻留策略；每个模型面板另有自己的 Activation Lifetime。</p><div class="panel" id="cnn-hardware-demo"></div>'+foldingLesson()+'</section>'+
    '<section id="references">'+title('REFERENCES','论文、博客及部署案例')+readingList(refs)+
    '<h3>移动端案例与证据类型</h3><div class="prose-grid"><article><h3>公开产品场景</h3><p>Apple 披露 iPhone 11 Deep Fusion 使用 A13 Neural Engine 改善照片细节和噪声。Apple Photos 的在端人脸识别文章披露了受 MobileNetV3 启发的 backbone。Google Pixel 7 的 Night Sight 有公开产品说明。</p><p><a href="https://www.apple.com/newsroom/2019/09/apple-introduces-dual-camera-iphone-11/">Deep Fusion ↗</a> · <a href="https://machinelearning.apple.com/research/recognizing-people-photos">Apple Photos ↗</a> · <a href="https://blog.google/products-and-platforms/devices/pixel/night-sight-ai-faster/">Pixel Night Sight ↗</a></p></article>'+
    '<article><h3>SDK 与学术证据</h3><p>Google 提供 MediaPipe 人脸检测与 ML Kit OCR API；Qualcomm AI Hub 提供 MobileNet 参考模型和检测器目录。SIDD、COCO 和 ImageNet 属于研究或部署评测口径。公开论文与 SDK 结果不能证明同一权重已用于某款手机。</p><p><a href="https://developers.google.com/edge/mediapipe/solutions/vision/face_detector">人脸检测 SDK ↗</a> · <a href="https://developers.google.com/ml-kit/vision/text-recognition/v2">OCR SDK ↗</a> · <a href="https://aihub.qualcomm.com/mobile/models?searchTerm=yolo">Qualcomm 检测器目录 ↗</a></p></article></div></section><footer>AI Architecture Lab <a href="#/cnn">回到顶部 ↑</a></footer></main></div>'
}

