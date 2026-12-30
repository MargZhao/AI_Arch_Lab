# 验收记录

## 模型与调度

Node 24.13.1 下 `npm test` 共 12 项通过。ViT 测试覆盖 Processor、形状、Attention、映射与 Trace。DiT 测试覆盖默认配置的每项 MAC、三层核心汇总、learn_sigma、CFG、分辨率扩展、DAG 依赖、资源互斥、步骤衔接与图边端点。CNN 测试覆盖六个默认输出、参数量与 MAC，检查卷积几何与部分和、Padding/Crop、Shift Mask、SRAM spill、SCBlock 阵列分割及两 Tile 的分支依赖。

ZigZag 增加 5 项 Node 单测，合计 17 项。覆盖 GEMM/Conv2D/QK 的 MAC、形状和索引、混合 spatial axes、尾部 PE、LPF 多重集合、Even/Uneven 容量、DSE Pareto、固定版本、原生实验文件和 CME 周期/能耗对账。

## 浏览器

Windows Chrome 通过 Playwright 在 1440×1000 和 1920×1000 上运行静态构建。验证了以下路径。

- 标准 ViT 图形切换与算子检查器。
- Qwen 官方预设与 224 教学覆盖、Level 0/1/2、单层及全网 Trace。双向选择在对应面板内居中，测试检查整页滚动位置保持一致，以及选中项与其他项的颜色区分。
- 参数变化触发重新调度、时间单位、单步、播放与暂停、放大和拖动、JSON 下载。
- 算子映射分析器的共享分辨率、实时频率、尾 Tile 利用率、固定预算约束、Sandbox 及 Apply to Trace。检查了 1440px 和 1920px 的表单、矩阵图和阵列截图。
- DiT 的固定噪声演示、adaLN 分支、总览、Trace 的三个粒度、任意采样步和层选择、公式联动及映射计算。检查了 1440px 和 1920px 的 Diffusion、Forward、adaLN 与算子映射截图。
- 专题路由、深色主题、优化表、阅读分类。加载和上述交互期间无浏览器异常及外部网络请求。

检查了浏览器生成的首页、标准 Block、Qwen 全网、Qwen Block、Softmax、时间轴、深色实验页和优化表截图。根据截图调整了辅助输入与残差折线、标签留白。截图由测试写入 `artifacts/`。

CNN 在 Windows Chrome 的 1280×900 和 1440×900 上验证。检查了单步 MAC、Depthwise/Pointwise、KaTeX、Symbolic/Numeric Shape、图与 Trace 的面板内联动、硬件参数触发重新调度、AGU lane、Lifetime、NAFNet 1080p、Shift Mask、SCBlock 对比和 Halo。六个模型路由都载入并核对默认输出或参数。测试覆盖页面滚动宽度、浏览器异常和加载期间的外部请求，并保存页面截图供视觉检查。

Architecture Modeling 在 Windows Chrome 的 1280×960、1440×960 测试真实交互。浏览器检查了专题和直接章节路由、L0 图、L1 源码树与 L2 UML、真实 L3 播放暂停、YAML 下载、卷积 PR、空间混合轴、LPF 顺序调整、SRAM 失败、CME 端口/访问展开、DSE 和 ZigZag-LLM 入口。截图写入 `artifacts/zigzag-*.png`。

## 构建和图文件

`npm run build` 通过 TypeScript 检查并产出 `dist/`。图位置与依赖来自同一份 Diagram 定义，共 16 组 Draw.io / SVG。Remote SSH 的端口转发步骤见 README。浏览器验证使用本地静态预览服务，独立 SSH 主机需按 README 配置。

