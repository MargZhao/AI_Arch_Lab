import type { Reference } from '../../../shared/tensor/types.ts'
export const checkpoint='2fc06364715b967f1860aea9cf38778875588b17'
export const hf='https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/'+checkpoint+'/'
export const source='https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/'
const paper=(id:string)=>'https://arxiv.org/abs/'+id
export const references:Reference[]=[
  {category:'基础原理',title:'Attention Is All You Need',url:paper('1706.03762'),difficulty:'中等',why:'从缩放点积到 Multi-Head 的输入和输出关系。原论文的残差归一化顺序与 ViT 不同。',section:'§3.2.1–3.2.2'},
  {category:'经典架构',title:'An Image is Worth 16×16 Words',url:paper('2010.11929'),difficulty:'中等',why:'直接对照 Patch Embedding、CLS 与 Pre-Norm 的原始公式。',section:'§3.1、Figure 1、Appendix A'},
  {category:'经典架构',title:'Swin Transformer',url:paper('2103.14030'),difficulty:'中等',why:'理解窗口边界、shifted windows 与分层下采样。',section:'§3.1–3.2'},
  {category:'多模态 Vision Encoder',title:'Qwen2-VL Technical Report',url:paper('2409.12191'),difficulty:'中等',why:'用早期 Qwen-VL 理解动态分辨率与视觉 token 接入；Qwen3.5 图以其自身源码为准。',section:'Method · Model Architecture / Dynamic Resolution'},
  {category:'多模态 Vision Encoder',title:'Qwen3.5-0.8B · Transformers v5.3.0',url:source+'qwen3_5/modeling_qwen3_5.py#L827-L1156',difficulty:'进阶',why:'逐行检查 Conv3d、Merge、Attention backend 和视觉特征接口。',section:'VisionPatchEmbed / VisionAttention / VisionModel'},
  {category:'Attention 优化',title:'FlashAttention',url:paper('2205.14135'),difficulty:'进阶',why:'结合 HBM/SRAM 访问量理解为什么数学等价也能改变执行瓶颈。',section:'§3.1–3.2、Algorithm 1'},
  {category:'Attention 优化',title:'Linear Attention',url:paper('2006.16236'),difficulty:'进阶',why:'对照改变核函数后如何把序列维规约前移。',section:'§3.2'},
  {category:'硬件映射与部署优化',title:'Eyeriss v2',url:paper('1807.07928'),difficulty:'进阶',why:'用可重构层级互联观察带宽、数据复用和利用率之间的关系。',section:'§III–IV · Architecture / Hierarchical Mesh'},
  {category:'硬件映射与部署优化',title:'TVM: An Automated End-to-End Optimizing Compiler',url:paper('1802.04799'),difficulty:'进阶',why:'区分图融合、算子调度与目标硬件映射。',section:'§3–4 · Graph / Tensor Operator Optimization'}
]
export const optimizations = [
  ['FlashAttention','Kernel · 可部署','分块 QKᵀ / online Softmax / PV','精确 Attention 的 MAC 主项仍为 N²；不将完整 Score 写回外部内存。','需要合适的片上容量、tile 形状与后端支持；浮点规约顺序可变化。','2205.14135','FlashAttention'],
  ['Window / Local Attention','模型结构 · 通常训练','每个 query 只对 w 个局部 token','Attention MAC 与 score 容量由 N² 降为 Nw；窗口可批量调度。','跨窗口交互依赖 shift 或其他连接；小 tile 可能降低阵列利用率。','2103.14030','Swin'],
  ['Token Pruning','模型结构 · 训练或蒸馏','按重要性保留 N′ 个 token','后续 Attention 约随 N′²，MLP 按 N′ 缩放；降低 activation 流量。','打分和 gather 增加开销，动态长度影响 batch 与 tile 填充。','2106.02034','DynamicViT'],
  ['Token Merging','数学结构 · 可直接插入或训练','将相似 token 合并为 N′','降低后续 N² Attention、线性 MLP MAC 及激活容量。','匹配和归并引入 scatter/reduce；语义可能随合并率变化。','2210.09461','ToMe'],
  ['Hierarchical ViT','模型结构 · 训练','stage 边界下采样空间维并调整 D','深层 N 更小，可以分配更高通道容量；降低高分辨率激活占用。','通道增加抵消部分 MAC，stage 转换和布局变更会改变数据流。','2103.14030','Swin'],
  ['Efficient / Linear Attention','数学结构 · 通常训练','使用核特征映射，先算 φ(K)ᵀV','对固定特征维，序列主项线性；无需 NxN 激活。','核特征宽度和数值精度影响 MAC、归一化及模型质量。','2006.16236','Linear Attention'],
  ['Vision Encoder Quantization','数值近似 · PTQ 校准','降低权重/激活位宽','降低容量和带宽；硬件若支持低位阵列，可提升并行度。','Softmax/LN 的分布与精度敏感，量化边界需要缩放和额外算术。','2111.12293','PTQ4ViT'],
  ['Dynamic Resolution','输入预算 · 模型适配','使用不同 H×W 和位置坐标','减少低分辨率输入的 patch MAC，按样本分配 token 预算。','动态 batch padding、位置处理与长序列尾延迟。','2409.12191','Qwen2-VL'],
  ['Operator Fusion','Kernel · 可部署','合并 Linear epilogue / Add / 激活','可以将中间激活留在寄存器或 SRAM，减少往返和 launch。','受寄存器压力、片上容量、算子布局和后端合法性限制。','1802.04799','TVM']
].map(([name,kind,change,gain,cost,id,label])=>({name,kind,change,gain,cost,url:paper(id),label}))

