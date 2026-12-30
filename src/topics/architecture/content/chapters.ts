export interface Lesson {
  id:string; title:string; zh:string; intro:string
  sections:[string,string][]
  sources:string[]
  quiz:[string,string]
}
export const lessons:Lesson[]=[
  {id:'intro',title:'Introduction',zh:'ZigZag 建模原理',intro:'给同一个循环计算指定存储和并行资源，测算数据移动、执行周期与能耗。',
    sections:[
      ['统一表示','Workload 描述循环、索引和精度。Hardware 描述物理阵列、存储容量、端口和单位代价。Mapping 绑定并行轴、循环顺序及数据驻留层级。Cost Model 读取三者并返回 cycles、pJ 与可计算的 EDP。'],
      ['Memory-centric DSE','例如 GEMM 中 I[m,k] 在 n 循环可重用；如果 n 在小存储内展开，重复上层读取就可能减少。相同 MAC 数的候选可以有不同存储访问量。2020 年论文尤其强调允许共享层上的 operand 循环分配不同。'],
      ['分析模型的边界','当前 API 能在给定 accelerator YAML 下搜索并归约 mapping。跨硬件比较由调用者枚举 YAML、调用 API 并聚合。输出是层级分析代价，物理地址、bank 占用、互联仲裁和 DMA 事件由更细粒度模型生成。']],
    sources:['api','mapping','cme'],quiz:['只有形状相同的两个 GEMM 映射为什么会有不同能耗？','它们的计算量相同，循环分配和复用位置可能改变每级存储的读写次数。']},
  {id:'start',title:'Getting Started',zh:'安装与最小实验',intro:'先运行一个固定的 Tiny GEMM，再读 YAML 如何被解析成 LayerNode、Accelerator 与 Mapping。',
    sections:[
      ['安装固定版本','Python ≥ 3.11。用独立虚拟环境安装固定提交，再运行项目的实验脚本。该脚本生成三个 YAML、原生日志和 CME JSON，还能用 ONNX 构建同样的矩阵形状。'],
      ['Python API 与 CLI','使用 get_hardware_performance_zigzag(workload, accelerator, mapping, …)。workload 可以是 YAML 路径、字典列表、ONNX 路径或 ModelProto。实测 3.10.1 的 python -m zigzag 会因 CLI 和 parser 的参数名不一致报错，本教程通过 Python API 跑通 YAML 和 ONNX。'],
      ['查看输出','overall_simple.json 给出汇总，层名_complete.json 提供详细 CME。另有外层 CME pickle、日志与可视化。优先使用 JSON 分析。确认 size 为 bit、端口带宽为 bit/cycle、能耗为 pJ。ONNX 形状不完整时先检查静态维度、推导路径、initializer 和 parser dispatch。']],
    sources:['api','cli','yaml','hwparse','onnx','save'],quiz:['为什么不能直接拿 LLM 仓库的 requirements 覆盖本教程环境？','LLM 快照固定 3.6.0，本教程固定 3.10.1。旧版代码依赖对应的 API、硬件 YAML 和序列化布局。']},
  {id:'software',title:'Software Architecture',zh:'工程结构与执行链',intro:'跟踪外层 Stage 如何构造内层 Stage，以及候选如何通过 yield 回到归约器。',
    sections:[
      ['调用方向与结果方向','MainStage 从列表取第一个 callable，把列表剩余部分交下去。Parser 和 WorkloadStage 分别注入 layer 与 accelerator。空间转换后构造内部 spatial 表达，内层归约先为单个 spatial 挑出 temporal 胜者，外层归约再挑 spatial 胜者。'],
      ['生成器上下文','TemporalMappingGeneratorStage 迭代生成出的 temporal mapping，每个候选各调用 CostModelStage 一次。CME 与 extra_info 一起冒泡。CompleteSaveStage 序列化获胜层，SumStage 合并 workload。'],
      ['如何读图','L0 查看分析流程与回传，L1 按执行路径或真实文件树查询，L2 展开对象字段与关系，L3 播放 Python profile 采集的函数 call/return/yield。源码关系图表示静态结构，运行记录提供实际进入的候选路径。']],
    sources:['main','stage','iterator','sm','smconvert','tmstage','coststage','reduce','sum'],quiz:['同一个 LOMA ordering 为什么可能没有 CME？','MemoryAllocator 会拒绝容量无法满足的候选；LOMA 跳过被拒的候选，因此它不进入 CostModelStage。']},
  {id:'workload',title:'Workload Modeling',zh:'循环与数据相关性',intro:'把 GEMM、Conv2D 和 Attention QK 写成可检查的索引与张量依赖。',
    sections:[
      ['Loop-based Workload','LayerNode 的 equation 指出哪些循环影响 operand 的地址，extent 限定长度，operand_precision 给出 bit 数。operand_source 表示 layer 之间的数据依赖。把 O 的顺序沿归约维展开后才能产生最终值。'],
      ['R、IR、PR','对 I[m,k]，m/k 是 Relevant，n 是 Irrelevant。Conv 输入使用 iy=oy×stride_y+fy×dilation_y，ix 同理。oy/fy 都会改变 iy，又可能访问同一输入行，因此为 Partially Relevant。比如 stride=dilation=1 时 (oy=0,fy=1) 与 (1,0) 都读 iy=1。'],
      ['ONNX 入口','固定版本 dispatch 到 Conv、QLinearConv、Gemm、MatMul，其他类型走 DummyNode 路径保留依赖。QK YAML 用 Gemm 类型和显式 H 循环，以两份已供应输入表达乘法。示例未加入 K 生产者；QKV projection、Softmax 与 KV 更新需要各自的 workload 表达。']],
    sources:['onnx','factory','layer','relevance','workload','iterator'],quiz:['哪一个 GEMM 循环决定输出应使用 partial sum？','K 不改变 O[m,n] 的地址；在全部 K 贡献到达之前，该位置仍是 partial sum。']},
  {id:'hardware',title:'Hardware Modeling',zh:'阵列与存储层级',intro:'把单核计算阵列、专用/共享存储与物理端口翻译为 ZigZag 对象。',
    sections:[
      ['独立抽象','OperationalUnit 记录单元 pJ/MAC 与 precision；OperationalArray 为具名维度及可选 systolic 轴。当前 Accelerator 持有一个阵列与一级有向存储层级，core_id 是对象标识。'],
      ['Memory Instance 与 Memory Level','MemoryInstance 是物理容量、时延和单位成本点。MemoryLevel 把实例挂进一个层级，记录装载哪些 memory operands、通过哪些 port、覆盖哪些 spatial dimensions。多个逻辑 operand 可以争用同一物理容量。'],
      ['端口与共享','Memory operand link 将 I/W/O 绑定到 I1/I2/O。若 D1 被 served，同一份存储覆盖该轴；未覆盖的空间轴产生物理副本。tl/th 表示读向低/高层，fl/fh 表示从低/高层写入。共享读写端口的活动需要合并。教学隔离模式按等容量拆成三份，端口计时使用串行简化。']],
    sources:['hwparse','hwfactory','acc','array','unit','inst','level','hierarchy','port'],quiz:['增大 SRAM 容量会自动提高带宽吗？','容量和端口是独立属性；更大的容量可提高驻留复用，物理带宽由端口配置和仲裁决定。']},
  {id:'spatial',title:'Spatial Mapping',zh:'Spatial Unrolling',intro:'在物理轴上放置一个或多个循环因子，比较尾部利用率、广播与输出归约。',
    sections:[
      ['阵列坐标','配置把 D1 / D2 / D3 映射到算法循环。M/N/K 默认如下：D1→M，D2→N，D3→K。I 沿 N 广播，W 沿 M 广播，部分和沿 K 汇合。同一物理轴有多个因子时，使用该轴的混合基数坐标。'],
      ['实际候选生成','SpatialMappingGeneratorStage 枚举缺失配置允许的候选，受层维度、array axes、mapping hints 以及低层带宽/容量限制。enable_mix_spatial_mapping 影响搜索是否生成混合映射，对应显式声明可写多个 loop/factor。SpatialMappingConversionStage 将显示给用户的映射转换成 operand-by-level 表达。'],
      ['周期口径','教学模型用每维 ceil(extent／unroll) 的积，考虑尾部空槽。运行实验可见 16×16×4 YAML 的物理峰值为 1024，但 M/N 的有效 unroll 受 4×4 workload 限制。真实 CME 还处理端口 stall、装载、写回和选择的 systolic drain。']],
    sources:['spatial','sm','smbw','smcap','smconvert','internal','latency'],quiz:['小矩阵跑在 1024 MAC 阵列上，峰值和实际利用率由什么决定？','峰值由物理轴乘积决定；真实有效槽数受映射、问题形状、尾部以及时延约束。']},
  {id:'temporal',title:'Temporal Mapping',zh:'LOMA 与循环顺序',intro:'从 spatial 剩余循环生成 LPF，多重集合排列按 inner→outer 迭代，每个排列再进入容量检查。',
    sections:[
      ['从循环长度到多重集合','M=4、N=4、K=8，不展开空间时得到 M2、M2、N2、N2、K2、K2、K2，唯一排列 7!/(2!2!3!)=210。2×2×2 空间展开后余下 M2、N2、K2、K2，唯一排列 12。完备用户顺序可绕过 LOMA；部分顺序可以变成排列约束。'],
      ['限制候选数','lpf_limit 小于有剩余的维度数时，LOMA 会提高下限。引擎合并同维最小可合并因子，从而牺牲较细的 tile 粒度，减少排列。教学枚举实现无静态位置约束的 LPF 缩并，可手动互换、分解/合并 token。'],
      ['复用与计算顺序','inner→outer 的前缀决定加载一次后可执行的循环。把 I 不相关的 N 放在内部，往往增加 I reuse，而 W 或 O 可能需要额外的驻留。MemoryAllocator 选择同一排序的各 operand 前缀，按共享容量过滤后才产生 CME。']],
    sources:['tmstage','lpf','reduceLpf','multipermute','loma','allocator','temporal','salsa'],quiz:['为什么把循环顺序只抽象成 M、N、K 的六种排列会漏解？','M/N/K 可被拆为多个因子，因子能在不同层交错分配；六种只排列了未拆分维度。']},
  {id:'memory',title:'Memory Allocation',zh:'逐级容量与 Uneven Mapping',intro:'将相同 ordering 的不同前缀分给各 operand，比较共享容量、精度与上层流量。',
    sections:[
      ['容量与 partial sum','容量以 bit 比较。GEMM 的 input / weight / output tile 分别占 m×k×pI、k×n×pW、m×n×pO。规约完成前 O 要使用 partial-sum 精度。对 Conv 的 PR 索引，tile 边界由相邻输出访问的空间覆盖共同确定。'],
      ['真实分配过程','MemoryAllocator 按 hierarchy.topological_sort() 从底层往外层。calc_size_slices 枚举各 operand 的可容纳前缀，find_best_loop_combination 按 Σ size 与共享容量筛选，再按 Σ 未分配迭代数 × tile size 估计上层访问。operand 的最高存储层需要消化全部剩余循环。'],
      ['Even 与 Uneven','当前版本 Even 检查共享 level 的某一个 LPF 位置不能被部分 operand 接收、部分留在上级。Uneven 放开该条件。教学示例采用一组共享 SRAM 加 DRAM，两种模式使用相同顺序和硬件来比较。若开双缓冲，教学容量将每个 tile 乘二，真实 evaluator 检查有效占用及共享空间以决定传输更新窗。']],
    sources:['allocator','precision','prefix','even','temporal','double'],quiz:['GEMM 输出 tile 的 O 精度为何可能随着前缀变化？','若归约 K 仍有因子在更外部，则输出仍需以累加精度保存；全部完成后才可量化为 O_final。']},
  {id:'cost',title:'Cost Model',zh:'从访问量到延迟与能耗',intro:'拆开真正的分析代价，追溯每个方向的访问、端口窗口及周期合并。',
    sections:[
      ['Compute 与 Access','数字阵列 ideal = ceil(MAC / units)，再以实际 temporal mapping 得到 mapped cycles；两者的比值代表 spatial 利用率。访问计数按 period 划分，分别计算 tl/fh/th/fl。一个等效访问折算使用 ceil(elements×precision/min_bw)×min_bw/max_bw×period_count×instances，再转整数。'],
      ['Port 时间计算','真实传输时长为 ceil(bits/max_bw)。允许窗口取完整 period 或较短的更新窗，取决于有效占用和 double buffering。单链路 stall/slack = (real−allowed)×(period_count−1)。同一端口把活动合并，综合正 stall、负 slack 和更新窗口并集。端口之间合并取最大，另加前后搬运与 systolic drain。'],
      ['动态能耗','MAC energy = MAC count × unit_energy；每 level 的每方向访问乘读写成本后求和，再与 MAC energy 相加。读出/写入方向一起累计。分析没有网络逐地址事件。下面的分段时间条直接使用真实 CME 周期成分，教学时间条另以明确的串行读/算/写计算。']],
    sources:['cme','mapping','access','energy','double','allowed','realcycles','activity','portcost','onload','latency'],quiz:['为什么 latency_total2 不能由 max(compute,memory) 代替？','源码按端口更新窗口算 stall/slack，还需要纳入前置加载、尾部写回与可选阵列排空。']},
  {id:'dse',title:'Design Space Exploration',zh:'候选与多目标选择',intro:'改变硬件、允许的空间映射和 LPF 范围，观察候选、排序及 Energy–Latency Pareto。',
    sections:[
      ['定义搜索空间','运行空间受物理阵列、存储限制、带宽/容量与 mapping hint 约束。API 的归约器支持 Energy、Latency、EDP。LOMA 与 SALSA 切换的是 temporal search。想搜索硬件配置时，把多个 spec 作为一组调用。'],
      ['内外归约','给定 spatial 时先筛 temporal 后筛 spatial。选择 Energy/Latency/EDP 时，可对照相同候选的排序差别。教学散点图遍历截断的 LPF 空间；每个空间映射显示采样范围，Pareto 在网页中由所有已评估合法点计算。'],
      ['如何判断优势','候选 A 在至少一项严格更好且另一项不更差时支配 B。EDP 是 E×T 的单标量投影；一个目标的赢家可能被另一目标下非支配的点替代。']],
    sources:['sm','loma','salsa','reduce','api'],quiz:['改变目标函数是否必然改变合法候选集合？','不必然。固定枚举空间时目标主要影响归约排序；由目标引导的启发式搜索本身可能探索不同候选。']},
  {id:'cases',title:'End-to-End Case Study',zh:'GEMM、Conv2D 与 QK 对账',intro:'逐步观测同一 workload 从输入到获胜 Mapping。三个案例均有原生 CME 与网页教学计算。',
    sections:[
      ['Tiny GEMM','M=4、N=4、K=8 共有 128 MAC。2×2×2 完整展开时 16 个理想 temporal ticks。试着改变 SRAM 容量、循环顺序及 O 的精度，再比较真实 3.10.1 的完整延迟。'],
      ['Conv2D','1×2×6×6 输入、4 个 2×3×3 核，valid stride 1 产生 1×4×4×4 输出。卷积 MAC = 1×4×4×4×2×3×3 = 1152。IY/IX 仿射描述滑窗复用，真实 allocator 计算 PR tile 和层级访问。'],
      ['Attention QK','2 个 head，M=N=4、D=8，Q[2,4,8] 与 K[2,4,8] 产生分数 [2,4,4]，合计 256 MAC。H 是显式 loop，运行样例没有把多个 head 当作免费并行。估计单独的 QK 矩阵乘，Softmax 和 KV movement 需要独立建模。']],
    sources:['api','layer','sm','loma','allocator','cme','reduce'],quiz:['默认 Tiny GEMM 的手算与完整 CME 为什么可能只在 MAC 和计算部分一致？','手算用 128 MAC 和 16 个计算 tick，完整 CME 还考虑 memory access 窗口、端口等待、片上/片外首尾搬运。']},
  {id:'extend',title:'Extension Guide',zh:'扩展路线与 DES 接口',intro:'以独立 Python 扩展为入口，把 ZigZag 的调度前成本模型接到自己的工具链。',
    sections:[
      ['增加硬件或 workload','添加硬件 YAML 和层的 equation/precision/operand sources 后，先通过 parser 与已知配置跑通。自定义 ONNX op 可扩展 dispatch 并提供形状和索引语义，YAML validator 的 operator_type 也是显式白名单。对不适合规则 MAC 的算子，需要额外的 cost path。'],
      ['新增 Stage、搜索和 Cost','Stage 可在透传的同时观测或替换 kwargs / 候选。示例独立脚本在 API 入口记录 runtime profile，另有最小 Stage 插入 CostModelStage 外侧。自定义 search 可仿照 TemporalMappingGeneratorStage，通过相同 kwargs 交付 temporal mapping；CostModelStage 是替换评价函数的注入点。'],
      ['与 DES 对接','L0 Model 对应 Workload Graph，L1 Operator 对应 LayerNode，L2 Functional Unit 对应 OperationalArray 与 Mapping，L3 Memory 对应层级与按方向的开销模型。L4 Transaction 需要从地址布局、粒度、计算依赖、bank 和 arbitration 生成。可将 CME 的 transfer count、周期、容量作为校准和测试约束。']],
    sources:['stage','main','onnx','sm','tmstage','coststage','save'],quiz:['可以直接从 CME 还原逐地址 DMA 序列吗？','CME 给出聚合的数据移动、窗口和开销。唯一的逐地址序列还需要 layout、事件依赖与硬件仲裁规则。']},
  {id:'references',title:'References',zh:'源码与资料',intro:'按论文、文档、实际快照三个层次对照同一个概念。',
    sections:[
      ['从原理入手','原始论文读 memory-centric loop representation 和 uneven mapping；LOMA 论文读 LPF factorization 与枚举限制；时延论文读允许传输窗口与共享端口。'],
      ['看实现与运行证据','固定源码目录和真实产物可在本章访问。读旧版 Wiki 或摘要时，优先把它们当作概念材料；API 参数、Stage 名称和精确算法来自固定提交。']],
    sources:['api','loma','allocator','portcost','latency'],quiz:['如何确认引用的实现与本地代码一致？','检查 Source Manifest 中的 commit，再用每项链接的文件路径及固定行号核对。']}
]
export const glossary:[string,string][]=[
  ['LPF','Loop Prime Factor。带维度标签的循环因子，合并后也可包含复合因子。'],
  ['DTL','Data Transfer Link。按 operand、level、direction 记一条周期活动。'],
  ['MUW','Memory Updating Window。周期内可安排该方向数据更新的时间窗口。'],
  ['CME','CostModelEvaluation。保存映射、能耗、访问、周期和利用率。'],
  ['Served dimensions','一个 memory instance 覆盖的 array axes，未覆盖轴对应空间副本。'],
  ['EDP','Energy × Delay，本专栏的单位是 pJ·cycle。'],
]
