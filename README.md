# AI Architecture Lab

面向数字电路、深度学习和加速器工程师的交互教学站。ViT 专题覆盖原始 ViT-B/16 与 Qwen3.5-0.8B Vision Encoder。DiT 专题覆盖 Latent Diffusion、原始 DiT-B/2、adaLN-Zero 和逐步采样调度。CNN 专题覆盖卷积数值实验、六种视觉模型以及移动 NPU 的访存和数据流映射。模型维度推导、算子 DAG、调度与 Trace 导出均在浏览器运行。

## 本地运行

需要 Node.js 24+ 和 npm。

```sh
npm ci
npm run dev
```

专题入口为 [ViT](http://127.0.0.1:5173/#/vit)、[DiT](http://127.0.0.1:5173/#/dit)、[CNN](http://127.0.0.1:5173/#/cnn) 和 [Architecture Modeling](http://127.0.0.1:5173/#/architecture/zigzag/intro)。

## 构建与静态部署

```sh
npm run build
npm run preview
```

将 `dist/` 放在静态站点根目录或子目录，入口为 `index.html`。哈希路由允许直接访问各专题及章节。KaTeX、公式字体和图形资源随构建输出。本地通过 HTTP 提供 `dist/` 即可在无互联网环境中浏览，外部论文链接需要联网。中文正文使用系统字体。

## Windows 本地启动与打包

### 启动项目里的静态站点

首次使用或修改源码后，在项目根目录构建站点。依赖已安装时可跳过 `npm.cmd ci`。

```powershell
npm.cmd ci
npm.cmd run build
.\start-local.cmd
```

构建完成后也可直接双击根目录的 `start-local.cmd`。它用 Node.js 在 `127.0.0.1:4173` 提供当前 `dist/`。保持窗口打开，访问 [ViT](http://127.0.0.1:4173/#/vit)、[DiT](http://127.0.0.1:4173/#/dit) 或 [CNN](http://127.0.0.1:4173/#/cnn)。按 Ctrl+C 停止服务。端口被占用时，运行 `.\start-local.cmd 4180`。

### 生成可搬运的部署包

`deploy-local.ps1` 先执行 `npm.cmd run build`，再把 `dist/` 复制为部署包里的 `site/`，并放入 `start-local.cmd` 和 `serve-local.mjs`。它在 `artifacts/` 下生成一个带时间戳的目录和同名 ZIP。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\deploy-local.ps1
```

打包前需安装项目依赖。部署时只需 Node.js，解压 ZIP 后双击包根目录的 `start-local.cmd`。它会提供包内的 `site/`，无需安装 npm 依赖。也可以把 `site/` 直接复制到现有静态服务器。

默认打包完成后退出。加上 `-Serve` 可在当前窗口启动新包。端口默认是 4173，可以用 `-Port` 指定。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\deploy-local.ps1 -Serve -Port 4180
```

## VS Code Remote SSH

1. 在 SSH 主机打开 `ai-architecture-lab/`，使用远端终端执行 `npm ci` 和 `npm run dev`。
2. 在 VS Code 的 **Ports** 面板转发远端端口 **5173**，保持转发私有。
3. 从面板打开本地转发地址并添加 `#/vit/mapping`。本地端口以面板实际分配为准。

也可以运行 `ssh -L 5173:127.0.0.1:5173 user@host`。Vite 默认监听远端 loopback。

## Operator Mapping Explorer

在「计算流程与硬件映射」选择「打开算子映射分析器」。也可以点击 Qwen 的 GEMM 节点或 Trace 事件，再用详情中的链接进入对应算子。分析器支持 Patch Embedding、Fused QKV、QKᵀ、PV、Output Projection、两层 MLP 投影和两层 Patch Merger 投影。

- 图像分辨率和 Processor 与上方实验共享。页面默认以教学覆盖保留 224 × 224 和 196 个 patch。切回官方 Processor 预设时，224 × 224 原图会被放大到 256 × 256。
- 自由模式可独立修改 Mp、Np、Kp。固定模式从严格满足 Mp × Np × Kp = 1024 的组合中选择，同预算对比表按周期和利用率排序。
- 首尾 Tile 可分别沿 M、N、K 选择。阵列图显示所选 K lane 的有效 M × N 区域，同时报告整个三维 Tile 的利用率。
- Sandbox 的硬件草稿独立于 Trace。切换到 Apply to Trace 并点击应用后，Mp、Np、Kp 和频率会写回全局硬件参数并重新调度。

分析器与调度器共用 `src/shared/trace/gemm.ts`。GEMM 的 MAC 和周期都乘以实际的 groups，QKᵀ 和 PV 的各个 head 依次占用同一 MMP。Linear 使用 PyTorch 的 `W[N,K]` 存储，计算为 `X @ Wᵀ`，bias 视作 epilogue。整体周期等于各维的 Tile 数乘积再乘 groups，利用率为有效 MAC 除以峰值与周期的乘积。该估算省略 SRAM、流水线初始化、排空、部分和写回及控制开销。

默认 QKV 验收用例的维度为 M=196、N=2304、K=768。16×16×4 阵列的结果是 346,816,512 MAC、359,424 cycles、599.04 μs、94.23% 利用率。

## CNN 专题

从 `#/cnn/playground` 用单步或播放观察卷积窗口和累加过程。从 `#/cnn/resnet` 等模型章节展开 Stage、Block 和具体算子。切换 Symbolic/Numeric Shape 查看形状来源，在下方调整输入、阵列、精度或 SRAM。架构图和 Trace 的联动在各自面板内定位。Hardware Mapping 提供数据流、Tile Halo、Line Buffer 和量化实验。

新增 CNN 模型时，在 `src/topics/cnn/models/` 用 `Net` 构建算子 DAG，在 `models/registry.ts` 注册输入默认值和官方来源，再补充导航、章节说明与回归用例。详见 [CNN 模型与硬件实验说明](docs/CNN.md)。

## Architecture Modeling

在 `#/architecture/zigzag/intro` 学习 ZigZag 的源码结构、Workload、Hardware、Spatial/Temporal Mapping、LOMA、Memory Allocation 与 Cost Model。交互实验在浏览器运行。Experiment 读取 ZigZag 3.10.1 已运行的结构化结果和原生 CME，可下载 YAML、ONNX 与日志。

Phase 2 的 `#/architecture/zigzag-llm` 提供 Prefill、Decode、KV Cache 教学实验和六组 ZigZag-LLM 原生分析结果。独立 Python 环境仍使用 ZigZag 3.6.0，复现入口为 `python scripts/zigzag/run_llm_lab.py`。详见 [ZigZag-LLM 复现指南](docs/ZIGZAG-LLM.md)。

复现实验在独立 Python 环境执行 `python scripts/zigzag/run_lab.py`，正式版本和安装命令见 [ZigZag 复现与扩展](docs/ZIGZAG.md)。新增课程章节时更新 `src/topics/architecture/content/chapters.ts`，对应源码定位和快照由 `scripts/zigzag/` 生成。

## 验证命令

```sh
npm test
npm run diagrams
npm run build
npm run test:browser
```

浏览器测试优先使用已安装的 Windows Chrome。其他环境可以先执行 `npx playwright install chromium`，或者将 `LAB_CHROMIUM` 指向已有 Chromium 可执行文件。截图输出到 `artifacts/`。

- [工程结构与模型来源](docs/ARCHITECTURE.md)
- [Trace 建模口径](docs/TRACE_MODEL.md)
- [DiT 模型来源、配置与 Trace 假设](docs/DIT.md)
- [CNN 模型来源、配置与访存假设](docs/CNN.md)
- [ZigZag 源码调查、固定版本及调用关系](docs/ZIGZAG-SOURCE.md)
- [新增专题与维护图源](docs/CONTRIBUTING.md)
- [测试与验收记录](docs/VERIFICATION.md)
- [可编辑 Draw.io 与 SVG 图](public/assets/diagrams/)

