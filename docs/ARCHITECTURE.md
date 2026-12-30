# 工程结构与模型来源

| 目录 | 职责 |
| --- | --- |
| src/app | 哈希路由、专题注册、主题切换 |
| src/shared/tensor | TensorSpec、OperatorSpec、DependencyEdge、Reference |
| src/shared/diagram | 固定坐标和折线路径的 SVG 渲染及节点交互 |
| src/shared/components | 算子与 Tensor 检查器、硬件参数、阅读列表 |
| src/shared/math | 本地 KaTeX |
| src/shared/trace | 硬件配置、计算量、依赖调度、时间轴、Perfetto JSON |
| src/topics/vit | 专题页面、标准 ViT、Qwen 配置和模型 DAG、固定走线及阅读资料 |
| src/shared/mapping | 可配置的 GEMM 映射、Tile 和利用率分析器 |
| src/topics/dit | Diffusion 演示、DiT 模型 DAG、条件旁路与采样分析 |
| src/topics/cnn | 卷积算子库、颜色和形状 SVG、六个模型 DAG、访存估计与硬件实验 |
| src/topics/architecture | 章节路由、固定源码图、LOMA/容量教学引擎和真实 ZigZag CME 检查器 |
| scripts/zigzag | 原生实验、源码 manifest 构建、API 命令行和 Stage 扩展示例 |
| public/assets/diagrams | 固定默认输入下的可编辑 Draw.io 和独立 SVG |

输入更新依次经过 ImageInput → imageGeometry → buildQwen → schedule。图节点、边的激活尺寸、检查器、统计与 Trace 共享同一组 Tensor 和 Operator。算子映射分析器也从同一份 DAG 读取 GEMM 形状，周期与 MAC 复用调度器的函数。运行时页面默认使用保留 224 × 224 的教学覆盖。导出的静态图使用官方 Processor 预设。

CNN 由注册表读取官方模型配置，再从输入推导 Tensor 和算子 DAG。CNN 通过共享调度器的资源策略扩展 AGU 和第二个 MMP，并提供 SRAM 容量和片外访存估算。默认基线及模型边界见 [CNN 模型与硬件实验](CNN.md)。

## 固定来源

- [Qwen3.5-0.8B 配置 @ 2fc06364715b967f1860aea9cf38778875588b17](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/config.json)
- [同一 checkpoint 的 Processor 配置](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/preprocessor_config.json)
- [Transformers v5.3.0 的视觉模块及 Forward](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L827-L1156)
- [Transformers v5.3.0 的 Modular 继承与移除 DeepStack](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/qwen3_5/modular_qwen3_5.py#L516-L569)
- [Qwen3-VL 继承类](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py)
- [Qwen2VLImageProcessorFast 的 resize、复制末帧与 patch 排布](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/qwen2_vl/image_processing_qwen2_vl_fast.py#L126-L213)
- [smart_resize 的像素预算与对齐](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py#L69-L93)
- [Qwen3VLProcessor 的图像占位符处理](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/qwen3_vl/processing_qwen3_vl.py)
- [Qwen3.5 Model 将视觉特征散射到文字序列中的图片槽位](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L1581-L1618)
- [原始 ViT 论文 §3.1 与 Figure 1](https://arxiv.org/abs/2010.11929)

## 核对结果

视觉配置为 12 层、D=768、12 个标准 MHA head、d_h=64、FFN=3072、空间 patch=16、时间 patch=2、空间 merge=2、输出维度=1024、RGB 通道=3。Block 激活为 `gelu_pytorch_tanh`，Merger 使用默认精确 `nn.GELU()`。Qwen3.5 的视觉实现移除了继承模块中的 DeepStack。

单张 224 × 224 原图有 50,176 像素。默认 `size.shortest_edge=65536` 表示最小像素面积，经 32 对齐得到 256 × 256。显式将 `size.shortest_edge` 改成 50,176，并保留官方 `longest_edge=16777216`，即可保留 224 × 224。Resize 分支遵循源码的 Python 最近偶数取整和面积回退逻辑。

Processor 转换 RGB、bicubic resize、rescale、mean/std=0.5 归一化。单帧沿时间复制成两帧，打包成一个 temporal patch，patch 顺序按 merge 网格、子网格、C/T/P/P。官方预设的 `image_grid_thw=[1,16,16]`，等效 Conv3d GEMM 的输入是 `[256,1536]`，编码激活是 `[256,768]`，输出是 `[64,1024]`。教学覆盖对应 `[1,14,14]`、`[196,1536]`、`[196,768]` 和 `[49,1024]`。

Patch Conv3d 后相加的绝对位置表为 `[2304,768]`，从 48×48 网格双线性取样。2D RoPE 使用 patch 行列坐标和共享 cos/sin，放在 Fused QKV 的 reshape/unbind 之后、Attention 之前。V 直接旁路。单图的 cu_seqlens 为 `[0,N]`，全段双向。FlashAttention 接收 cu_seqlens，其他后端按 segment 拆分。在这个代码版本，Vision Attention 传递 `attention_mask=None` 和 `is_causal=False`。

Merger 对每个 D=768 patch 做 LayerNorm，再将相邻四个 patch 的特征视为一个 3072-d token。Linear 1、精确 GELU、Linear 2 的输出由 pooler_output 返回，并插入 LLM 的视觉占位位置。原始 ViT 的 CLS 和分类头见独立架构图。

站点验证的是源码派生的形状和执行模型。像素值、模型数值 Forward 与实际芯片运行需在各自环境执行。

