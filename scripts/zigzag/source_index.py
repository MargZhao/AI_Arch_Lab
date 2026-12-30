"""Build the pinned source catalog from checked-out upstream files."""
import ast
import json
from pathlib import Path
from subprocess import check_output

ROOT = Path(__file__).resolve().parents[2]
ZZ = ROOT / ".upstream" / "zigzag"
LLM = ROOT / ".upstream" / "zigzag-llm"
REPOS = {
    "zigzag": ("master", "2ab7e56bb7257211461fdf629790cd1e50c3fb86", "3.10.1", ZZ),
    "zigzag-llm": ("main", "a1963a01793dd4777012e91904f6fd3afd5bf8b3", None, LLM),
}

# key, upstream module, qualified symbol, a short anchor excerpt, purpose
SOURCES = [
    ("api", "api", "get_hardware_performance_zigzag", "cmes = mainstage.run()", "公开 Python API。解析输入格式，装配 Stage 链，返回 pJ / cycle 及 CME。"),
    ("cli", "__main__", "main", "mainstage.run()", "独立 ONNX CLI，链与公开 API 略有差异。"),
    ("main", "stages.main", "MainStage", "self.list_of_callables[0]", "持有有序 Stage callable，收集 generator 的结果。"),
    ("stage", "stages.stage", "Stage", None, "封装余下的 Stage constructors 和 kwargs，并以 yield 交付 CME 和 context。"),
    ("yaml", "stages.parser.workload_parser", "WorkloadParserStage", None, "解析手写 workload 和 mapping YAML，构造 DNNWorkload。"),
    ("onnx", "parser.onnx.onnx_model_parser", "ONNXModelParser", '"MatMul": MatMulParser,', "按 op_type dispatch，构造 ONNXWorkload 并保留未建模节点。"),
    ("factory", "parser.workload_factory", "WorkloadFactory", None, "结合 workload 属性和 MappingAttributes 构造 LayerNode。"),
    ("layer", "workload.layer_node", "LayerNode", None, "持有 equation、维度、精度、relevancy、mapping 和 MAC count。"),
    ("relevance", "workload.layer_node", "LoopRelevancyInfo", None, "从索引/仿射关系提取 R、IR 和 PR。"),
    ("workload", "workload.dnn_workload", "DNNWorkload", None, "逐 LayerNode 构图，并关联上层 operand_source。"),
    ("hwparse", "stages.parser.accelerator_parser", "AcceleratorParserStage", None, "读/校验硬件 YAML，桥接 AcceleratorFactory。"),
    ("hwfactory", "parser.accelerator_factory", "AcceleratorFactory", None, "构造计算单元、memory instances / ports、hierarchy 和 Accelerator。"),
    ("acc", "hardware.architecture.accelerator", "Accelerator", "self.id = core_id", "单个核心对象，持有阵列、层级、按 operand 的索引。"),
    ("array", "hardware.architecture.operational_array", "OperationalArray", None, "阵列维度、OperationalUnit 和 systolic dimensions。"),
    ("multiply", "hardware.architecture.operational_array", "MultiplierArray", None, "数字 MultiplierArray 继承 OperationalArray。"),
    ("unit", "hardware.architecture.operational_unit", "OperationalUnit", None, "单计算单元的成本、输入精度、面积。"),
    ("inst", "hardware.architecture.memory_instance", "MemoryInstance", None, "物理存储实例描述，size 为 bit。"),
    ("level", "hardware.architecture.memory_level", "MemoryLevel", None, "MemoryInstance 在层级中的节点，持有 operand、端口与 served dims。"),
    ("hierarchy", "hardware.architecture.memory_hierarchy", "MemoryHierarchy", None, "按 operand 连接 memory levels 的有向图。"),
    ("port", "hardware.architecture.memory_port", "MemoryPort", None, "端口的方向分配、最小/最大 bit/cycle。"),
    ("iterator", "stages.workload_iterator", "WorkloadStage", None, "迭代计算层；跳过 DummyNode。"),
    ("sm", "stages.mapping.spatial_mapping_generation", "SpatialMappingGeneratorStage", None, "空间候选生成、约束、可映射性检查和排名。"),
    ("smcap", "stages.mapping.spatial_mapping_generation", "SpatialMappingGeneratorStage.limit_unrolling_to_mem_capacity", None, "存储容量可能进一步限制单周期 spatial unroll。"),
    ("smbw", "stages.mapping.spatial_mapping_generation", "SpatialMappingGeneratorStage.limit_unrolling_to_mem_bandwidth", None, "按内层存储带宽限制 spatial unroll。"),
    ("smconvert", "stages.mapping.spatial_mapping_conversion", "SpatialMappingConversionStage", None, "从 OA 维映射转成每个 operand 在存储层的 unrolling。"),
    ("spatial", "mapping.spatial_mapping", "SpatialMapping", None, "物理数组轴到 loop/factor 的用户侧表达，可包含多个循环。"),
    ("internal", "mapping.spatial_mapping_internal", "SpatialMappingInternal", None, "按 operand/memory level 的 unrolling 及空间副本统计。"),
    ("tmstage", "stages.mapping.temporal_mapping_generator_stage", "TemporalMappingGeneratorStage.generate_temporal_mappings", "engine.set_constraints(constraints)", "完整 ordering 直接分配，其他 ordering 用约束交给 LOMA。"),
    ("loma", "opt.loma.engine", "LomaEngine.run", "yield temporal_mapping", "逐一处理 ordering，跳过放不进层级的候选。"),
    ("lpf", "opt.loma.engine", "LomaEngine.get_prime_factors", "factors: dict[int, int] = factorint(tl_size)", "对 spatial 剩余循环因数分解并约束 LPF 数目。"),
    ("reduceLpf", "opt.loma.engine", "LomaEngine.limit_lpfs", None, "需要约束时合并同维较小因数，同时处理静态限制。"),
    ("multipermute", "opt.loma.multipermute", "permutations", None, "以多重集合方式枚举唯一排列，约束版本可筛选候选。"),
    ("salsa", "stages.mapping.salsa", "SalsaStage", None, "替代 LOMA 的退火搜索 stage。"),
    ("allocator", "opt.loma.memory_allocator", "MemoryAllocator", "self.allocate_node(node, top_levels)", "从低层开始给每 operand 分配循环前缀。"),
    ("prefix", "opt.loma.memory_allocator", "MemoryAllocator.find_best_loop_combination", "accesses = unallocated_iterations * size", "在共享容量限制下最小化上层访问代理代价。"),
    ("precision", "opt.loma.memory_allocator", "MemoryAllocator.get_precision", None, "未完成规约时输出仍用 partial sum 精度。"),
    ("even", "opt.loma.memory_allocator", "MemoryAllocator.is_valid_idx_combination_for_even_mapping_type", None, "检查某循环位置是否在该级被部分 operands 分配、却被其他 operands 留在上级。"),
    ("temporal", "mapping.temporal_mapping", "TemporalMapping", None, "管理各 operand 的时间循环、周期和 stationary merge。"),
    ("mapping", "mapping.mapping", "Mapping", None, "合并空间、时间与相关性，算每级的 live data / move pattern。"),
    ("coststage", "stages.evaluation.cost_model_evaluation", "CostModelStage", None, "生成数字阵列或 IMC 的 CME。"),
    ("cme", "cost_model.cost_model", "CostModelEvaluation", None, "读取 layer, accelerator, spatial/temporal mapping，生成访问、能量和周期。"),
    ("cmeBase", "cost_model.cost_model", "CostModelEvaluationABC", None, "共用结果字段、算术组合与 JSON 输出。"),
    ("access", "cost_model.cost_model", "CostModelEvaluation._calc_memory_access", None, "折算带 min/max 带宽、周期个数与空间副本的等效访问。"),
    ("energy", "cost_model.cost_model", "CostModelEvaluation.calc_memory_energy_cost", None, "将四方向等效读写数乘各 level 的 r_cost / w_cost。"),
    ("portcost", "cost_model.cost_model", "CostModelEvaluation.combine_data_transfer_rate_per_physical_port", "self.stall_slack_comb = max(stall_slack_comb_list)", "合并共享物理端口上的更新窗口、stall 和 slack。"),
    ("double", "cost_model.cost_model", "CostModelEvaluation.calc_double_buffer_flag", None, "按有效 occupancy 决定全周期或更短窗能否用于更新。"),
    ("allowed", "cost_model.cost_model", "CostModelEvaluation.calculate_allowed_transfer_cycles", None, "依据 double-buffer 标记选择 transfer period / instantaneous window。"),
    ("realcycles", "cost_model.cost_model", "CostModelEvaluation.calculate_real_data_transfer_cycles", "real_data_transfer_cycles = ceil(data_trans_amount * data_precision / mem_bw)", "一笔周期内数据量 × precision / bit/cycle 向上取整。"),
    ("onload", "cost_model.cost_model", "CostModelEvaluation.calc_data_loading_latency", None, "汇总输入预载与输出写回，考虑物理端口和阶段可合并量。"),
    ("latency", "cost_model.cost_model", "CostModelEvaluation.calc_overall_latency", "latency_total0 = ideal_temporal_cycle + self.stall_slack_comb", "将理想 temporal 周期、stall、onload/offload、systolic drain 相加。"),
    ("activity", "cost_model.port_activity", "PortActivity", None, "DTL 周期数量与 (real−allowed)×(count−1) 的 stall/slack。"),
    ("reduce", "stages.results.reduce_stages", "MinimalLatencyStage", None, "从当前搜索范围内选择延迟最小的 CME，并以能量作次级条件。"),
    ("sum", "stages.results.reduce_stages", "SumStage", None, "聚合每个 workload 层的胜者。"),
    ("save", "stages.results.save", "CompleteSaveStage", None, "每层的详细 CME JSON；另有 SimpleSaveStage 和 PickleSaveStage。"),
]


def git(folder, *args):
    return check_output(["git", "-C", str(folder), *args], encoding="utf-8").strip()


def item(key, module, symbol, snippet, summary):
    path = "zigzag/" + module.replace(".", "/") + ".py"
    source = (ZZ / path).read_text(encoding="utf-8")
    node = ast.parse(source)
    for part in symbol.split("."):
        node = next(x for x in node.body if getattr(x, "name", None) == part)
    lines = source.splitlines()[node.lineno - 1:node.end_lineno]
    if snippet:
        snippet = next(line.strip() for line in lines if snippet in line)
    else:
        snippet = lines[0].strip()
    return {"id": key, "path": path, "line": f"L{node.lineno}-L{node.end_lineno}",
            "symbol": symbol, "snippet": snippet, "summary": summary}


def main():
    repos = {}
    for name, (branch, commit, ver, folder) in REPOS.items():
        assert git(folder, "rev-parse", "HEAD") == commit
        repos[name] = {"branch": branch, "commit": commit, "version": ver,
                       "url": "https://github.com/KULeuven-MICAS/" + name, "files": git(folder, "ls-files").splitlines()}
    target = ROOT / "src" / "topics" / "architecture" / "data" / "sources.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"repos": repos, "sources": [item(*s) for s in SOURCES]}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
