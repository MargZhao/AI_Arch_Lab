# Architecture Modeling · ZigZag Phase 1

## 启动与学习入口

与 ViT / DiT / CNN 共用静态站点。运行 `npm ci`、`npm run dev`，访问 `http://127.0.0.1:5173/#/architecture/zigzag/intro`。构建后双击项目根目录的 `start-local.cmd`，使用 4173 端口。各章采用 `#/architecture/zigzag/<章>/<concept|implementation|playground|experiment>`，阅读标记存于当前浏览器。ZigZag-LLM 使用 `#/architecture/zigzag-llm`。

推荐先从 Getting Started 下载 YAML，对照 Software Architecture 的实际调用记录，再在 Temporal Mapping、Memory Allocation 与 Cost Model 查阅 LPF、驻留策略和延迟合并过程。

## 版本与复现

正式来源与调用链见 [源码调查](ZIGZAG-SOURCE.md)。ZigZag 固定 `2ab7e56bb7257211461fdf629790cd1e50c3fb86`（3.10.1）。ZigZag-LLM 固定 `a1963a01793dd4777012e91904f6fd3afd5bf8b3`，其 requirements 指定 ZigZag 3.6.0。后者只做源码调查，运行依赖不装入本教程环境。

以下命令在 Windows PowerShell 使用 Python 3.13.5。若已获取 checkout，直接从本地安装；其他系统可以使用系统对应的 Python 与 venv 路径。

```powershell
git clone -b master https://github.com/KULeuven-MICAS/zigzag.git .upstream/zigzag
git -C .upstream/zigzag checkout 2ab7e56bb7257211461fdf629790cd1e50c3fb86
git clone -b main https://github.com/KULeuven-MICAS/zigzag-llm.git .upstream/zigzag-llm
git -C .upstream/zigzag-llm checkout a1963a01793dd4777012e91904f6fd3afd5bf8b3
python -m venv .upstream/zigzag-venv
$labPython = '.\.upstream\zigzag-venv\Scripts\python.exe'
& $labPython -m pip install -c scripts/zigzag/constraints-win-py313.txt ./.upstream/zigzag
& $labPython scripts/zigzag/run_lab.py
& $labPython scripts/zigzag/observe_stage.py
```

`run_lab.py` 在 `artifacts/zigzag/` 保存 YAML/ONNX、日志、原生 JSON、CME pickle 和结构化快照。加上 `--publish public/assets/zigzag/experiments.json` 将原生 CME、日志和输入 ONNX 更新至静态站点。页面读取结构化记录和 JSON；pickle 留在本地，供自己的复现实验使用。上游 checkout 由 `.gitignore` 排除。使用 `scripts/zigzag/source_index.py` 从两个固定 checkout 更新源码目录与 Python AST 行区间。

### 直接运行官方示例或自己的输入

```powershell
& $labPython scripts/zigzag/evaluate.py .upstream/zigzag/zigzag/inputs/workload/gemm_layer.yaml .upstream/zigzag/zigzag/inputs/hardware/gemm_l1_l3.yaml .upstream/zigzag/zigzag/inputs/mapping/gemm_l1_l3.yaml --output artifacts/zigzag/official-gemm
& $labPython scripts/zigzag/evaluate.py artifacts/zigzag/gemm-onnx/gemm.onnx artifacts/zigzag/gemm-onnx/hardware.yaml artifacts/zigzag/gemm-onnx/mapping.yaml
```

3.10.1 的原生 `python -m zigzag` 虽然提供 `--model`、`--mapping`、`--accelerator`，实测报 `ONNXModelParserStage.__init__() missing ... 'workload' and 'mapping'`，原因是 CLI 的旧 kwargs 与 parser 构造参数不匹配。上面的 `evaluate.py` 直接调用同版本 Python API，正式支持这两种输入。

## 已执行结果

| 实验 | MAC | 计算 cycles | 完整 cycles | 动态 pJ |
| --- | ---: | ---: | ---: | ---: |
| Tiny GEMM · 2×2×2 · Uneven 搜索 | 128 | 16 | 45 | 338.12 |
| Tiny GEMM · 2×2×2 · Even 搜索 | 128 | 16 | 45 | 338.12 |
| Tiny GEMM · 16×16×4 | 128 | 2 | 24 | 332.62 |
| Conv2D | 1,152 | 144 | 355 | 1,010.08 |
| Attention QK | 256 | 32 | 98 | 676.74 |
| ONNX MatMul | 128 | 16 | 57 | 333.12 |
| 固定 M2,N2,K2,K2，384 bit，Even | 128 | 16 | 80 | 2,508.12 |
| 固定 M2,N2,K2,K2，384 bit，Uneven | 128 | 16 | 80 | 2,508.12 |

官方 GEMM 128³ 示例使用独立原生配置时得到 8,704 cycles 和 19,860,090.88 pJ。观察 Stage 扩展示例独立复跑 Tiny GEMM，返回同一个 45 cycles 胜者。

Hardware Builder 生成的默认 `hardware.yaml` 已用相同 Tiny GEMM 输入通过 ZigZag parser 和 CME。Builder 的 32 bit/cycle SRAM 使上游缩减 M/N 展开，得到 149 cycles。实验快照的硬件文件使用 256 bit/cycle SRAM。

Tiny GEMM 的手算为 4×4×8=128 MAC，与真实 CME 一致。2×2×2 阵列形成 16 个 temporal ticks，45 cycles 由 4 onload + 16 compute + 21 stall + 4 offload 组成。384 bit 固定排序对照中，真实 allocator 的 I/W/O SRAM 前缀长度分别为 Even 1/1/1 与 Uneven 3/3/0，stationary merge 后两份结果得到相同的周期和能耗。教学实验的相同排序把流量抽象成名义 tile 的串行传输，报告 Even 140 cycles 与 Uneven 36 cycles，原始前缀分别为 1/1/1 与 3/3/4。两者的 allocation objective、precision 切换、访问粒度和首尾传输假设不同。

## 结果来源和网站结构

- `zigzag_real` 是固定上游版本运行捕获的分析结果与函数记录。L3 记录保留开头和回传尾部，记录中间可能省略。Python profile 会将 Generator 暂停识别为 return 事件。实验没有执行 RTL 或硬件测量。
- `derived_visualization` 使用真实数字画出成本构成，成本分段表达加和关系。`teaching_simulation` 由当前 Spatial Tile 生成依赖有序的 refill、MAC 与写回事件，每个传输独立取整。整层教学代价在汇总后取整。两种教学口径均省略物理端口重叠、动态仲裁、NoC、阵列填充与 bank conflict。
- `teaching_analytical` 的 SRAM 模型只有一层容量约束及一个外层。对 Conv 索引使用覆盖跨度（空洞也算），对边界采用名义 tile 流量，未把多机 bank reduction 或事务传输映射到 cycles。DSE 对每个空间选项最多评估 72 个排列，显示实际采样数；Pareto 仅由已评估集合导出。
- `content/chapters.ts` 维护可独立路由的概念、源码入口和题目。 `engine/` 存放纯 Workload、LPF、Mapping、cost 与 DSE 逻辑。 `data/catalog.ts` 管理固定源码及实验资源位置。 `views/` 只处理 UI。增加工具可复用 shared Diagram、公式、路由 shell 和版本化快照接口。未来实时 Python 服务可以提供同 schema 的 jobs/results，静态站点无需 Python 后端。

## 验证阶段

A 阶段克隆仓库、固定依赖并实跑 YAML / ONNX。B–C 阶段实现专题导航、可点击的源码和 UML、三类 workload 与硬件参数。D 阶段实现 LPF、容量约束、真实 Cost Inspector 与口径说明。E 阶段接上 DSE、End-to-End 与自定义 Stage，放入 ZigZag-LLM 独立概览。F 阶段使用 Node 单测与真实 Chrome 检查；结果见 [验收记录](VERIFICATION.md)。
