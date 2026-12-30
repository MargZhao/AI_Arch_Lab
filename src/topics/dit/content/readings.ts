import type { Reference } from '../../../shared/tensor/types.ts'
export const revision='ed81ce2229091fd4ecc9a223645f95cf379d582b'
export const repo='https://github.com/facebookresearch/DiT'
export const source=repo+'/blob/'+revision+'/'
const arxiv=(id:string)=>'https://arxiv.org/abs/'+id
const read=(category:string,title:string,url:string,difficulty:string,why:string,section:string):Reference=>({category,title,url,difficulty,why,section})
export const readings=[
  read('Diffusion 基础','Denoising Diffusion Probabilistic Models',arxiv('2006.11239'),'入门','理解闭式加噪、噪声预测目标与逆过程。','§2–3、Algorithm 1–2'),
  read('Diffusion 基础','Latent Diffusion Models',arxiv('2112.10752'),'中等','把 VAE 和生成模型分开理解。','§3.1–3.3、Figure 3'),
  read('原始 DiT','Scalable Diffusion Models with Transformers',arxiv('2212.09748'),'中等','对照 adaLN-Zero 与规模参数。','§3、Figure 3、Table 1'),
  read('原始 DiT','DiT 作者项目页','https://www.wpeebles.com/DiT.html','入门','从 Block 结构图理解条件的四种注入方法。','Diffusion x Transformers'),
  read('原始 DiT','官方 PyTorch 实现',repo,'进阶','核对 forward、初始化、CFG 与采样器接口。','models.py / sample.py'),
  read('采样与训练目标','Denoising Diffusion Implicit Models',arxiv('2010.02502'),'中等','推导确定性 DDIM 及跳步。','§4、Eq. 12'),
  read('采样与训练目标','DPM-Solver',arxiv('2206.00927'),'进阶','理解高阶求解器与 NFE 口径。','§3、Algorithms 1–3'),
  read('采样与训练目标','Flow Matching for Generative Modeling',arxiv('2210.02747'),'进阶','理解条件概率路径和向量场训练。','§3–4'),
  read('多模态与视频','Scaling Rectified Flow Transformers',arxiv('2403.03206'),'进阶','理解 Rectified Flow 与 MMDiT 的双流联合注意力。','§2–3、Architecture'),
  read('多模态与视频','Latte · Latent Diffusion Transformer for Video Generation',arxiv('2401.03048'),'进阶','比较视频时空 attention 的分解策略。','Method / Transformer Variants'),
  read('推理与硬件优化','FORA',arxiv('2407.01425'),'进阶','比较 Attention 与 MLP 的跨步输出缓存。','Method、特征复用调度'),
  read('推理与硬件优化','PTQ4DiT',arxiv('2405.16005'),'进阶','了解不同时间步的量化难点及离线重参数化。','§3、Timestep Calibration')
]
export const optimizations=[
 ['DDIM','采样算法','以非马尔可夫路径设计跳步，η=0 可确定性更新。','减少 NFE 及整网重复执行，步数太低可能降低细节。','2010.02502'],
 ['DPM-Solver','采样算法','使用 diffusion ODE 的高阶积分。','以较少 NFE 逼近轨迹，需计入每个高阶更新的实际求值和历史状态。','2206.00927'],
 ['Flow Matching / Rectified Flow','训练目标','训练模型预测连续路径的速度场。','改变数据流与采样器接口，少步质量依赖路径、训练及求解器。','2403.03206'],
 ['Few-step Distillation','训练改造','让学生拟合教师多步更新。','减少整网求值，增加蒸馏成本，极少步可损失覆盖率。','2202.00512'],
 ['MMDiT / Joint Attention','架构改造','文本和图像保持各自投影，联合执行 attention；Cross Attention 则以视觉 query 读取文本 K/V。','联合 token 改变 score 与数据流，文本可反向受图像信息影响；需要匹配架构训练。','2403.03206'],
 ['Video DiT','架构改造','扩展为时空 latent token，可分解空间与时间 attention。','减轻全时空矩阵开销，增加重排及分支的数据依赖。','2401.03048'],
 ['Window Attention','架构改造','局部窗口加跨窗桥接。','缩减局部 QK/PV 范围，窗口布局与跨窗质量需权衡。','2505.13219'],
 ['FlashAttention','精确 kernel','以分块与 online softmax 避免回写完整 attention 矩阵。','主要改善带宽与临时存储。精确全连接 QK/PV 的主 MAC 项保持二次。','2205.14135'],
 ['跨 Step Feature Caching','近似复用','不同类型 attention 输出采用不同复用间隔。','减少部分 step 计算，增加驻留容量，快速变化处仍需刷新。','2408.12588'],
 ['Attention / MLP Caching','近似复用','缓存并复用改动较小的中间分支输出。','同时减少部分 Attention 和 MLP 工作量，可能传播误差。','2407.01425'],
 ['Token Compression','近似结构','合并相似 token，在需恢复空间细节时拆回。','降低 N 和激活容量，增加匹配、gather/scatter 和细节损失风险。','2303.17604'],
 ['Quantization','数值近似','针对 DiT 时间步分布校准权重和激活。','降低流量和容量，需低位算术支持（以及保留敏感算子精度）。','2405.16005'],
 ['CFG 共享','近似复用','共享无条件、条件分支的相似 attention。','避免部分重复分支工作量，过度共享会改变条件控制。','2406.08552']
].map(([name,scope,change,impact,id])=>({name,scope,change,impact,url:arxiv(id)}))

