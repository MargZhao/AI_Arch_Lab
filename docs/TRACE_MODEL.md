# Trace 执行模型

- 每个资源只有一个独占实例。默认 MMP tile 为 16×16×4，峰值 1024 MAC/cycle。VSP 为 128 elements/cycle。各 SFU 函数默认吞吐 32 elements/cycle、流水延迟 8 cycles，共享单个 SFU。默认 600 MHz。
- Tensor 单生产者。调度器从输入 Tensor 追溯生产者，建立 RAW 边。对拓扑已就绪的算子，取直接前驱最大完成时间与该资源最早可用时间中的较大值。分配最早可启动算子，同周期按 DAG 声明顺序破同分。有效区间为 [start, end)。单步在 start/end 边界间前进。
- 整算子级依赖。残差等两个输入，QKᵀ 等 Q 与 K，PV 等 V 与概率。全网共享的 RoPE 与 Patch Embedding 在无数据依赖且资源空闲时可以重叠。单 Block Trace 将 Block 输入和 RoPE 表视为外部已就绪。
- 访存带宽无限、访存延迟为零，临时存储充足。权重和输入可即时取得。DMA、SRAM bank conflict、NoC 与物理数据重排未计入。逻辑 Layout 事件为零周期，导出为 instant event。
- FlashAttention、LayerNorm、GELU 等源码形式与教学 Trace 存在不同粒度。这里以显式 Score 和 Probability 的 eager 数学路径建模，并拆出 LayerNorm 均值、中心化、方差、rsqrt、归一化、仿射与 Softmax 六个阶段。

## 计算量与周期

| 类别 | 工作量 | 周期 |
| --- | --- | --- |
| GEMM | groups × M × N × K MAC，按 2 FLOP/MAC 报告 GEMM FLOP | groups × ceil(M/Mp) × ceil(N/Np) × ceil(K/Kp) |
| Elementwise | elements × 算术 passes | passes × ceil(elements/VSP throughput) |
| Reduction | rows × (width − 1) 标量运算与比较 | max(ceil(work/VSP throughput), ceil(log₂(width))) |
| Special | elements 次对应函数调用 | ceil(elements/throughput) + latency − 1 |
| Layout | 0 | 0 |

Linear 的 bias 按 GEMM epilogue 处理，表中 FLOP 仅按 MAC 折算。Reduction 用树深及总运算量的下界作为教学估计。SFU 使用吞吐加流水延迟模型。GEMM tile 公式省略阵列启动、排空、部分和写回及跨 tile 成本。

对 QKᵀ，M=N_token、N=N_token、K=d_h。对 PV，M=N_token、N=d_h、K=N_token。两者 groups=h，head 串行占用同一 MMP，尾块按完整 tile 计时。单图 (N=196) 时，两次矩阵乘各为 29,503,488 MAC。

Perfetto/Chrome Trace JSON 的 ts、dur 为微秒，资源通过 thread id 表示。args 保留原始 cycle、算子 ID、Tensor ID、直接前驱及操作数。利用率为资源忙周期除以总周期。教学周期是该参数模型下的估计值。

