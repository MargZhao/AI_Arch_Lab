# CNN 模型与硬件实验

## 入口与模型基线

在本地站点打开 `#/cnn`。每个模型可独立访问，例如 `#/cnn/resnet` 和 `#/cnn/scunet`。Operator Playground 的数据按固定规则生成，用于验证滑窗、规约和部分和。模型实验推导静态形状及算量。模型参数从结构推导，当前验证没有加载 checkpoint 或执行 PyTorch Forward。

| 默认输入（Batch 1） | 输出 | 模型参数 | 教学 DAG MACs | 来源 |
| --- | --- | ---: | ---: | --- |
| ResNet50 · 224×224 | [1, 1000] logits | 25,557,032 | 4,089,184,256 | [TorchVision v0.20.1，v1.5 Bottleneck stride 位置](https://github.com/pytorch/vision/blob/v0.20.1/torchvision/models/resnet.py) |
| MobileNetV3-Large · 224×224 | [1, 1000] logits | 5,483,032 | 216,589,760 | [TorchVision v0.20.1 Large 1.0×](https://github.com/pytorch/vision/blob/v0.20.1/torchvision/models/mobilenetv3.py) |
| YOLOv8n · 640×640 | [1, 84, 8400] decoded candidates | 3,157,200 | 4,371,993,600 | [Ultralytics v8.2.0 YAML](https://github.com/ultralytics/ultralytics/blob/v8.2.0/ultralytics/cfg/models/v8/yolov8.yaml) · [Detect Forward](https://github.com/ultralytics/ultralytics/blob/v8.2.0/ultralytics/nn/modules/head.py) |
| NAFNet SIDD width64 · 256×256 | [1, 3, 256, 256] RGB | 115,982,915 | 63,236,423,680 | [SIDD 配置](https://github.com/megvii-research/NAFNet/blob/main/options/test/SIDD/NAFNet-width64.yml) · [Forward](https://github.com/megvii-research/NAFNet/blob/main/basicsr/models/archs/NAFNet_arch.py) |
| Swin-T · 224×224 | [1, 1000] logits | 28,288,354 | 4,490,566,656 | [TorchVision v0.20.1 Swin-T，Window 7、depth 2/2/6/2](https://github.com/pytorch/vision/blob/v0.20.1/torchvision/models/swin_transformer.py) |
| SCUNet color real PSNR · 256×256 | [1, 3, 256, 256] RGB | 17,946,072 | 78,743,863,296 | [官方测试配置](https://github.com/cszn/SCUNet/blob/main/main_test_scunet_real_application.py) · [SCBlock / SCUNet Forward](https://github.com/cszn/SCUNet/blob/main/models/network_scunet.py) |

ResNet50、MobileNetV3-Large、Swin-T 的参数量和矩阵 MAC 舍入值与 TorchVision 权重元数据相符。YOLOv8n 的参数口径包括 DFL 的 16 个冻结系数。MAC 包含推理 DFL 投影，NMS 的稀疏后处理通过独立小实验展示。NAFNet 和 SCUNet 的数值按表中 Forward 和配置推导。参数不含 BN running mean/variance 等状态，MAC 不含 bias、激活、归约、索引、Softmax、插值等非 MAC 算子。页面将标量计算、特殊函数和布局元素分别统计。报告 GEMM FLOP 时使用 1 MAC = 2 FLOPs。

## 布局与调度

- 模型 DAG 的 Conv2D 权重按 PyTorch `[Cout, Cin/G, Kh, Kw]` 存储。转置卷积按 `[Cin, Cout/G, Kh, Kw]`，计算量以源像素散射为基础。数组形状是逻辑形状，各种布局的步长、访存对齐和 bank 冲突由硬件实现决定。
- 密集与分组卷积在每组用 `M = B×Hout×Wout`、`N = Cout/G`、`K = Cin/G×Kh×Kw`。每组的理想周期是三个 Tile 数相乘。Depthwise 可以按组串行，也可以让不同输出通道占据独立 N lane。Window Attention 的每个窗口、每个 head 各占一组 GEMM。
- 轻量调度器按整算子 RAW 和独占资源安排执行，Timeline、Perfetto 导出和算子检查器共用结果。默认 MMP 为 16×16×4，频率 600 MHz。VSP/SFU 分别提供向量和特殊函数吞吐。AGU 表示地址生成及数据移动。布局图以概念操作拆分，后端可按实际 kernel 融合。
- Perfect Memory 在算子耗时中省略传输和数据重排。有限模式按拓扑扫描估算激活驻留，权重按算子读取一次，容量不足时按最近使用顺序逐出，脏且后续会读取的 Tensor 记一次写回。每个算子的带宽周期为 `ceil(transferredBytes / bytesPerCycle)`，加到计算周期上，并在整个区间保守占用共享 AGU。这个模式没有逐 Tile DMA、真实 scratchpad 分配、跨算子双缓冲或带宽重叠。
- 理想片外 I/O 为跨分析范围的输入、输出及权重字节数之和。有限模式 Arithmetic Intensity 使用带 spill 和重读的片外访问估计。Activation Lifetime 是拓扑步内的逻辑激活保留量，按 `ceil(elements × precisionBits / 8)` 计，包括分支和 Skip，忽略 view 别名复用。Hardware Mapping 的局部 Line/Halo 与 partial sum 按选定 Tile 单独估算。
- SCBlock 支持共享 MMP、独立 MMP-T、固定预算分割。固定模式把某个阵列维度分割为两部分，非分支 GEMM 仍占整阵列。两 Tile 流水例子使用 Window 8 的 W-MSA 与 2px CNN Halo，分支在各自 Tile 的 Concat 等齐后才能融合。这个例子和整 Block 的工作量不同。显示的 Critical Path 是忽略资源争抢的 RAW 下界。移位窗口跨 Tile 的通用调度和真实芯片计时超出该例子范围。

## 扩展与验证

以 `models/classifiers.ts` 或 `models/restoration.ts` 为例。用 `Net` 注册 Tensor 和算子数据依赖，使用 `at(stage, block)` 定位层级，并在 `models/registry.ts` 添加配置。算子图、数值详情、生命周期和 Trace 均消费生成的 DAG；仅在需要新算子时扩充 `models/dag.ts` 或 `models/conv.ts`。将模型介绍与厂商证据放在 `content.ts`。每个图层可直接导出独立 SVG。

在项目根目录运行 `npm test`、`npm run build` 和 `npm run test:browser`。Node 检查默认 shape 和 MAC、卷积几何、Window Mask、分支依赖与资源互斥。Chrome 检查布局及真实交互。查看 [验证记录](VERIFICATION.md)。
