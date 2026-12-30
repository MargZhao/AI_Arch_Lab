# DiT 教学专题

专题路径为 `#/dit`。硬件 Trace 和算子映射可分别通过 `#/dit/mapping` 与 `#/dit/operator-mapping` 直达。Diffusion Slider 使用固定种子噪声计算二维示例，所有模型参数和结果来自形状推导与调度。专题未加载模型权重或生成真实图像。

## 模型来源与适用范围

- [facebookresearch/DiT 固定源码 ed81ce2229091fd4ecc9a223645f95cf379d582b](https://github.com/facebookresearch/DiT/tree/ed81ce2229091fd4ecc9a223645f95cf379d582b)
- [模型工厂、Embedding、Block、Final Layer 和 CFG](https://github.com/facebookresearch/DiT/blob/ed81ce2229091fd4ecc9a223645f95cf379d582b/models.py)
- [官方采样入口、可自动下载的 checkpoint 及 VAE 解码](https://github.com/facebookresearch/DiT/blob/ed81ce2229091fd4ecc9a223645f95cf379d582b/sample.py)
- [DDIM 与 DDPM 更新实现](https://github.com/facebookresearch/DiT/blob/ed81ce2229091fd4ecc9a223645f95cf379d582b/diffusion/gaussian_diffusion.py#L479)
- [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748)

官方工厂提供 S、B、L、XL 以及 patch 2、4、8 的组合。官方采样脚本的自动下载入口仅支持 XL/2、256 或 512、1000 类，调用 `p_sample_loop` 并在最后使用 VAE 解码。DiT-B/2 是架构和数值验收案例。官方位置表冻结并按方形网格初始化，Unpatchify 源码也要求方形 token 网格。页面提供矩形 latent 的等效维度推导，输入尺寸和 VAE 因子变化属于理论 DSE。

## 参数与数据依赖

- 默认 256×256、B=1、f=8、p=2、N=256、D=768、h=12、dₕ=64、D_ff=3072、L=12、learn_sigma=true。默认 50 步是教学设置。
- 模型 Batch A 默认等于 B。开启 CFG 时，每步将同一 latent 复制进条件和无条件分支，实际 Batch 为 2B，仍是一次批量调用。前三个噪声通道使用官方 `forward_with_cfg` 的指导计算，第四个噪声通道取条件分支。指导每元素一减、一乘、一加。
- 冻结位置表按 token 读取后逐元素相加。Timestep Embedding 拆为角度计算、Sin/Cos 与两个 Linear 间的 SiLU。Class Embedding 的查表在无限带宽模型中计作零周期。各 Block 的调制权重独立、只依赖公共条件向量，调度器可以在允许的资源上与主路径交叠。
- 归一化按隐藏轴规约，LayerNorm 关闭仿射参数。MSA 全局双向；QKᵀ、PV 按 A×h 个独立 head GEMM 依次占用 MMP。广播 Shift、Scale、Gate 会在应用时按 token 数计费，条件 Linear 自身只按样本数计费。
- learn_sigma 打开时输出为 [A, 2C, H_l, W_l]，包含噪声与方差相关通道。教学 DDIM 只消费噪声。

## Trace 和计算量

Trace 沿用 ViT 的 `HardwareConfig`、调度器、MMP/VSP/SFU、Tile GEMM 及理想布局假设。

1. **Single Block**：将 block 输入和公共条件向量作为外部就绪 Tensor，展示 adaLN、无仿射 LayerNorm、Attention、MLP、Gate 和残差依赖。
2. **Single Forward + Scheduler**：展示完整 DAG 的条件 Embedding、Patch、所有 Blocks、Final adaLN、Unpatchify、可选 CFG 和 DDIM 更新。Forward MAC 汇总到 Unpatchify，采样步骤额外统计 CFG 与 Scheduler 的标量操作。
3. **Complete Generation**：前一 Step 的 Scheduler 产出后才开始下一 Step。页面复用相同 shape 的一次单步调度并串接绝对周期区间，各步可展开查看局部资源 Lane、依赖和导出。各 Step 的 local trace 导出保留自身相对时间；页面显示该 Step 的绝对偏移。VAE Decoder 作为末端边界展示，延迟和网络计算量未建模。

教学 DDIM 取 η=0、不裁剪 ẑ₀。代入 ẑ₀ 公式后有 `z_s = a z_t + b ε̂`，其中 `a = sqrt(ᾱ_s / ᾱ_t)`，`b = sqrt(1−ᾱ_s) − a sqrt(1−ᾱ_t)`。预计算 a、b 后每个 latent 元素两乘一加。每步调用模型一次，因此此采样器 NFE=Steps；CFG 合并 Batch 不改变 NFE，但会增加该次调用的工作量。

Core 只包含原始 Block 的 QKV、QK、PV、Output Projection 和两层 MLP GEMM。默认三层 Core 分别为 1,912,602,624、22,951,231,488、1,147,561,574,400 MAC。完整范围会增加首尾投影、时间 MLP 与 adaLN GEMM。Attention softmax、归一化、布局和采样工作都另列单位。另行部署实际 VAE、权重和推理 kernel 才能做端到端性能验证。

## 文件组织与验证

- `models/config.ts` 定义参数，`models/graph.ts` 提供算子 DAG 与 GEMM 公式元数据，`models/analysis.ts` 负责真实 MAC 与分类汇总。
- `diagrams/layouts.ts` 定义交互 SVG，`npm run diagrams` 从同一图形模型导出 `public/assets/diagrams/dit-*.drawio` 和 SVG。
- `src/shared/mapping` 同时服务 ViT 与 DiT。专题仅注册算子维度含义和 ID 解析规则。
- 单元测试覆盖默认 MAC、输出与条件形状、CFG、分辨率缩放、scheduler RAW、单资源互斥和采样步骤边界。浏览器测试覆盖 1440px、1920px，含噪声不变性、图形、逐步 Trace、换层、固定预算和 Apply to Trace。

