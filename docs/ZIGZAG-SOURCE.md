# ZigZag Phase 1 源码调查

## 固定版本与环境

| 仓库 | 分支 | Commit | 依赖 |
| --- | --- | --- | --- |
| [ZigZag](https://github.com/KULeuven-MICAS/zigzag) | master | `2ab7e56bb7257211461fdf629790cd1e50c3fb86`（tag 3.10.1） | Python ≥ 3.11，直接依赖 numpy、networkx、sympy、matplotlib、onnx、tqdm、multiprocessing_on_dill、pyyaml、cerberus、seaborn、typeguard |
| [ZigZag-LLM](https://github.com/KULeuven-MICAS/zigzag-llm) | main | `a1963a01793dd4777012e91904f6fd3afd5bf8b3` | requirements 固定 `zigzag-dse==3.6.0`，torch、onnx、seaborn、matplotlib 未指定版本。源码未声明最低 Python 版本 |

两个 checkout 分别存放于项目的 `.upstream/`。教学工程只通过固定 API 读取；没有修改上游跟踪文件。ZigZag 实验使用 Python 3.13.5。ZigZag-LLM 阶段仅静态调查；如后续运行，先在独立虚拟环境解决 3.6.0 及 PyTorch 兼容性。

## 目录与调用关系

```text
zigzag/
  zigzag/
    api.py / __main__.py        Python API / 独立 ONNX CLI
    stages/
      main.py / stage.py        chain 构造及 kwargs
      parser/                  YAML 与 ONNX 入口
      mapping/                 spatial 生成/转换，temporal LOMA/SALSA
      evaluation/              CostModelStage
      results/                 reduce / save / 汇总
    parser/                    validator、factory、ONNX operator parsers
    workload/                  DNNWorkload / ONNXWorkload、LayerNode、relevancy
    hardware/architecture/     Accelerator、OperationalArray、MemoryHierarchy
    mapping/                   外部/内部 spatial、temporal、四方向数据移动
    opt/loma/                  LPF、multiset 排列、MemoryAllocator
    opt/salsa/                 模拟退火
    cost_model/                数字阵列、IMC、PortActivity
    inputs/                    workload/hardware/mapping、示例 ONNX
  docs/ tests/
zigzag-llm/
  main.py、requirements.txt、inputs/
  src/config.py、export_onnx.py、transformer_model*.py
  src/simulation.py、util.py、plots.py
```

**主程序与依赖。** API 固定链：选择 ONNX/手写 workload parser → AcceleratorParserStage → 外层保存与 SumStage → WorkloadStage → CompleteSaveStage → spatial 最优 reducer → SpatialMappingGeneratorStage（内嵌 SpatialMappingConversionStage）→ temporal 最优 reducer → TemporalMappingGeneratorStage / SalsaStage → CostModelStage。链的方向是构造和调用方向。最内层 yield 回传 CME 和额外信息，内层 reducer 每种 spatial 还原到一个 temporal 胜者，外层按 layer 选 spatial 胜者。可选 locality/pruning/IMC 不在默认实测路线。独立 `__main__.py` 的链和参数有差异，重现实验使用 API。[API 固定源码](https://github.com/KULeuven-MICAS/zigzag/blob/2ab7e56bb7257211461fdf629790cd1e50c3fb86/zigzag/api.py#L25-L145)

```mermaid
flowchart LR
  API[api] --> ST[stages]
  ST --> P[parser]
  P --> W[workload / LayerNode]
  P --> H[hardware / Accelerator]
  ST --> L[opt / loma]
  L --> M[mapping / TemporalMapping]
  L --> H
  L --> W
  ST --> C[cost_model / CME]
  C --> H
  C --> W
  C --> M
```

**数据生命周期。** WorkloadFactory / GEMM 等 ONNX parser 构造 LayerNode；其属性包含 equation、LayerDimSizes、operand_precision、LoopRelevancyInfo、memory_operand_links。AcceleratorFactory 创建单个 Accelerator（含 core ID）、计算阵列和 MemoryHierarchy。每个 MemoryLevel 是用于逻辑 operands、端口和 ServedMemDimensions 的图节点，其 MemoryInstance 给出容量、成本等物理字段。SpatialMappingInternal 把空间拆分放到每 operand 的 memory level；LOMA 向 MemoryAllocator 逐候选传入 inner→outer 排列，分配后的 TemporalMapping 与 spatial 一起进入 Mapping，再进入 CME。CME 从三类输入构造每层访问和周期数据，再被 reducer 消费。

**Search / Cost。** Spatial 先利用硬件和 workload 限定 unrolling、限制带宽/容量并排序，给定完整配置时以该配置为主；混合映射是显式开关。LOMA 将层大小除以 spatial 值向上取整，对剩余尺寸因数分解，按 lpf_limit 合并同维因数，生成唯一排列；约束还可固定位置/尺寸。对于每一排列，allocator 按存储图拓扑顺序为各 operand 分配剩余循环前缀，在共享节点按总 bit 容量筛选并尽量减少上层访问；最高节点须容纳余下循环。Even 分配还会检查共享节点下的前缀同步。CME 根据四方向每周期传输量、精度、最小粒度/最大带宽、周期数与空间副本计算访问和能耗，根据端口允许窗口、实际传输、重复周期、stall/slack、前后搬运与 systolic drain 计算延迟。

**范围。** Parser dispatch 为 QLinearConv、Conv、Gemm、MatMul。其余 ONNX 节点走默认 DummyNode 路径，保留拓扑信息且不进入矩阵开销分析。手写 YAML/字典可描述规则乘加和仿射索引。模板包括 TPU/Eyeriss/Ascend-like 等抽象配置和 IMC，厂商名字表示类比。该版本用端口和周期折算描述资源，地址级仲裁、bank conflict、NoC 拓扑与逐事务时序需要独立模型。原论文讨论 architecture-mapping 联合探索；本课程的公共 API 调用以一个 accelerator 文件为输入。当前结果页的 Pareto 由前端教学分析生成。

**重现入口。** 官方最小 GEMM 配置见 [workload](https://github.com/KULeuven-MICAS/zigzag/blob/2ab7e56bb7257211461fdf629790cd1e50c3fb86/zigzag/inputs/workload/gemm_layer.yaml) 与配套 `gemm_l1_l3.yaml`。本项目的更小实验及依赖版本见 [ZigZag 教程维护](ZIGZAG.md)。[官方文档](https://kuleuven-micas.github.io/zigzag/) 首页显示 2.0.0，代码引用优先使用表中 3.10.1 固定提交。

**LLM 调查。** main.py 选择 OPT-125M 示例与 Prefill/Decode；export_onnx.py 合成代表性模型图；simulation.py 调用基础 ZigZag API 获取 CME，util.py 把代表性算子推广到完整配置，再进行能耗/延迟绘图。后续需要逐项确认 KV Cache 更新、分组注意力和部署范围。 [固定入口](https://github.com/KULeuven-MICAS/zigzag-llm/blob/a1963a01793dd4777012e91904f6fd3afd5bf8b3/main.py)
