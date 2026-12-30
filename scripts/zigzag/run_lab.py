"""Generate reproducible ZigZag outputs. Run with the project ZigZag virtual environment."""
import argparse
from collections import deque
from importlib.metadata import distributions, version
import json
import logging
import os
from pathlib import Path
import platform
import shutil
from subprocess import check_output
import sys

import yaml
from zigzag.api import get_hardware_performance_zigzag
from zigzag.cost_model.cost_model import CostModelEvaluation
from zigzag.mapping.data_movement import DataMoveAttr

COMMIT = "2ab7e56bb7257211461fdf629790cd1e50c3fb86"
ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLBACKEND", "Agg")
PRECISION = {"I": 8, "W": 8, "O": 32, "O_final": 8}
MEM_LINKS = {"I": "I1", "W": "I2", "O": "O"}
CALLS = {
    "api.py": {"get_hardware_performance_zigzag"},
    "main.py": {"MainStage.run"},
    "workload_parser.py": {"WorkloadParserStage.run"},
    "accelerator_parser.py": {"AcceleratorParserStage.run"},
    "workload_iterator.py": {"WorkloadStage.run"},
    "spatial_mapping_generation.py": {"SpatialMappingGeneratorStage.run", "SpatialMappingGeneratorStage.evaluate"},
    "spatial_mapping_conversion.py": {"SpatialMappingConversionStage.run"},
    "temporal_mapping_generator_stage.py": {"TemporalMappingGeneratorStage.run", "TemporalMappingGeneratorStage.generate_temporal_mappings"},
    "engine.py": {"LomaEngine.get_temporal_loops", "LomaEngine.get_prime_factors", "LomaEngine.run"},
    "memory_allocator.py": {"MemoryAllocator.run", "MemoryAllocator.find_best_loop_combination"},
    "cost_model_evaluation.py": {"CostModelStage.run"},
    "cost_model.py": {"CostModelEvaluation.run", "CostModelEvaluation.calc_overall_latency"},
    "reduce_stages.py": {"MinimalLatencyStage.run", "SumStage.run"},
    "save.py": {"SimpleSaveStage.run", "CompleteSaveStage.run"},
}


def memory(size, bandwidth, costs, dimensions):
    operands = list(MEM_LINKS.values())
    read = [f"{op}, {direction}" for op in operands for direction in ("tl", "th")]
    write = [f"{op}, {direction}" for op in operands for direction in ("fl", "fh")]
    ports = [
        {"name": f"{kind[0]}_port_1", "type": kind, "bandwidth_min": 8,
         "bandwidth_max": bandwidth, "allocation": allocation}
        for kind, allocation in (("read", read), ("write", write))
    ]
    return {"size": size, "r_cost": costs[0], "w_cost": costs[1], "area": 0, "latency": 1,
            "operands": operands, "ports": ports, "served_dimensions": dimensions}


CASES = {
    "gemm": ("Gemm", "O[m][n]+=I[m][k]*W[k][n]", {"M": 4, "N": 4, "K": 8}, [], ["M", "N", "K"]),
    "conv": ("Conv", "O[b][k][oy][ox]+=I[b][c][iy][ix]*W[k][c][fy][fx]",
             {"B": 1, "K": 4, "C": 2, "OY": 4, "OX": 4, "FY": 3, "FX": 3},
             ["iy=1*oy+1*fy", "ix=1*ox+1*fx"], ["OY", "K", "C"]),
    "qk": ("Gemm", "O[h][m][n]+=I[h][m][d]*W[h][n][d]", {"H": 2, "M": 4, "N": 4, "D": 8}, [],
           ["M", "N", "D"]),
}


def inputs(folder, case, array, sram):
    op, eq, dims, relations, axes = CASES[case]
    workload = [{"id": 0, "name": case, "operator_type": op, "equation": eq, "loop_dims": list(dims),
                 "loop_sizes": list(dims.values()), "dimension_relations": relations,
                 "operand_precision": PRECISION, "operand_source": {"I": 0, "W": 0}}]
    hw_dims = ["D1", "D2", "D3"]
    hardware = {"name": "lab_array", "memories": {
        "sram": memory(sram, 256, (0.5, 0.75), hw_dims),
        "dram": memory(2**24, 32, (15, 20), hw_dims),
    }, "operational_array": {"input_precision": [8, 8], "unit_energy": 0.04, "unit_area": 1,
                              "dimensions": hw_dims, "sizes": array}}
    mapping = [{"name": "default",
                "spatial_mapping": {hw: [f"{loop}, {min(dims[loop], size)}"]
                                    for hw, loop, size in zip(hw_dims, axes, array)},
                "memory_operand_links": MEM_LINKS}]
    for name, data in [("workload", workload), ("hardware", hardware), ("mapping", mapping)]:
        (folder / f"{name}.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def onnx_input(folder):
    from onnx import TensorProto, checker, helper, save, shape_inference

    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [4, 8])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [4, 4])
    w = helper.make_tensor("W", TensorProto.FLOAT, [8, 4], [1.] * 32)
    matmul = helper.make_node("MatMul", ["X", "W"], ["Y"], name="onnx_gemm")
    graph = helper.make_graph([matmul], "lab_gemm", [x], [y], [w])
    model = shape_inference.infer_shapes(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)]))
    checker.check_model(model)
    destination = folder / "gemm.onnx"
    save(model, destination)
    config = yaml.safe_load((folder / "mapping.yaml").read_text(encoding="utf-8"))
    config[0]["spatial_mapping"] = {"D1": ["D, 2"], "D2": ["K, 2"], "D3": ["C, 2"]}
    (folder / "mapping.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return str(destination)


def compact(cme):
    mapping = cme.mapping_int.temporal_mapping
    return {
        "total": float(cme.latency_total2),
        "energy": float(cme.energy_total),
        "spatial": str(cme.layer.spatial_mapping),
        "temporal": {str(op): [[(str(d), int(f)) for d, f in lv] for lv in lvs]
                     for op, lvs in mapping.mapping_dic_stationary.items()},
        "allocated": {str(op): [[(str(d), int(f)) for d, f in lv] for lv in lvs]
                      for op, lvs in mapping.mapping_dic_origin.items()},
    }


def fields(cme):
    quantities = {
        "macs": cme.layer.total_mac_count, "macEnergy": cme.mac_energy, "memoryEnergy": cme.mem_energy,
        "ideal": cme.ideal_cycle, "temporalCycles": cme.ideal_temporal_cycle, "stall": cme.stall_slack_comb,
        "load": cme.data_onloading_cycle, "offload": cme.data_offloading_cycle, "drain": cme.systolic_drain_cycle,
    }
    access = []
    for op, levels in cme.memory_word_access.items():
        mem_op = cme.memory_operand_links.layer_to_mem_op(op)
        for i, number in enumerate(levels):
            level = cme.accelerator.get_memory_level(mem_op, i)
            data = cme.mapping.unit_mem_data_movement[op][i]
            show = lambda x: {str(k): float(v) for k, v in x.data.items()}
            access.append({"operand": str(op), "level": level.memory_instance.name,
                           "words": show(number), "precision": show(data.get_attribute(DataMoveAttr.DATA_PRECISION)),
                           "elements": show(data.get_attribute(DataMoveAttr.DATA_TRANS_AMOUNT_PER_PERIOD)),
                           "periods": show(data.get_attribute(DataMoveAttr.DATA_TRANS_PERIOD_COUNT)),
                           "energy": float(cme.mem_energy_breakdown[op][i]),
                           "minBw": {str(d): level.get_min_bandwidth(mem_op, d) for d in number.data},
                           "maxBw": {str(d): level.get_max_bandwidth(mem_op, d) for d in number.data},
                           "replicas": float(cme.mapping.spatial_mapping.unit_count[op][i+1]),
                           "readEnergy": level.read_energy, "writeEnergy": level.write_energy})
    ports = []
    for index, (mem_level, groups) in enumerate(zip(cme.mem_level_list, cme.port_activity_collect)):
        for port, activity in groups.items():
            if activity:
                ports.append({"level": mem_level.memory_instance.name,
                              "port": port, "stall": float(cme.stall_slack_comb_collect[index][port]),
                              "union": float(cme.mem_updating_window_union_collect[index][port]),
                              "links": [{"real": a.real_cycle, "allowed": a.allowed_cycle,
                                         "period": a.period, "count": a.period_count,
                                         "direction": str(a.served_op_lv_dir[2]),
                                         "operand": str(a.served_op_lv_dir[0])} for a in activity]})
    return {**compact(cme), **{k: float(v) for k, v in quantities.items()}, "access": access, "ports": ports}


def run_case(root, spec):
    name, case, mode, array, sram = spec
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    inputs(folder, case, array, sram)
    observed = []
    tail = deque(maxlen=34)
    calls_seen = 0
    candidates = []

    def tracer(frame, event, arg):
        nonlocal calls_seen
        if event not in ("call", "return") or "zigzag" not in frame.f_globals.get("__name__", "").split(".")[:1]:
            return
        path = Path(frame.f_code.co_filename)
        func = frame.f_code.co_qualname
        if func not in CALLS.get(path.name, set()):
            return
        calls_seen += 1
        if len(observed) < 106 or event == "return":
            caller = frame.f_back
            module = frame.f_globals["__name__"]
            entry = {"event": event if arg is None or event == "call" else "return/yield",
                     "function": func, "module": module,
                     "caller": caller.f_code.co_qualname if caller else "",
                     "line": frame.f_code.co_firstlineno}
            stack = []
            parent = frame
            while parent and len(stack) < 8:
                if parent.f_globals.get("__name__", "").startswith("zigzag."):
                    stack.append(parent.f_code.co_qualname)
                parent = parent.f_back
            entry["stack"] = stack[::-1]
            for key in ("layer", "accelerator", "temporal_mapping", "generated_mapping"):
                if key in frame.f_locals:
                    entry[key] = type(frame.f_locals[key]).__name__
            if func == "LomaEngine.get_prime_factors" and event == "return":
                engine = frame.f_locals["self"]
                entry["lpfs"] = [(str(dim), int(size)) for dim, size in engine.lpfs]
                entry["permutations"] = engine.nb_permutations
            if func == "LomaEngine.get_temporal_loops" and event == "return" and isinstance(arg, dict):
                entry["loops"] = {str(k): int(v) for k, v in arg.items()}
            if func == "MemoryAllocator.find_best_loop_combination" and event == "return" and isinstance(arg, list):
                loc = frame.f_locals
                entry["prefixes"] = dict(zip(map(str, loc["mem_ops"]), arg))
                entry["capacityBits"] = loc["mem_capacity"]
            if func == "CostModelEvaluation.run" and event == "return":
                cme = frame.f_locals["self"]
                if hasattr(cme, "latency_total2"):
                    entry["result"] = {"cycles": float(cme.latency_total2), "energy_pJ": float(cme.energy_total)}
            if len(observed) < 106:
                observed.append(entry)
            else:
                tail.append(entry)
        if func == "CostModelEvaluation.run" and event == "return":
            cme = frame.f_locals["self"]
            if hasattr(cme, "latency_total2"):
                candidates.append(compact(cme))

    read = lambda name: str(folder / f"{name}.yaml")
    workload = onnx_input(folder) if name == "gemm-onnx" else read("workload")
    if name.startswith("fixed-"):
        mapping_path = folder / "mapping.yaml"
        config = yaml.safe_load(mapping_path.read_text(encoding="utf-8"))
        config[0]["temporal_ordering"] = [["M", 2], ["N", 2], ["K", 2], ["K", 2]]
        mapping_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    sys.setprofile(tracer)
    try:
        energy, cycles, cmes = get_hardware_performance_zigzag(
            workload=workload, accelerator=read("hardware"), mapping=read("mapping"),
            dump_folder=str(folder / "output"), opt="latency", temporal_mapping_type=mode,
            loma_show_progress_bar=False, lpf_limit=6,
        )
    finally:
        sys.setprofile(None)
    best = cmes[0][1][0][0]
    result = fields(best)
    assert abs(energy - result["energy"]) < 1e-6 and cycles == result["total"]
    native = sorted((folder / "output").glob("*complete.json"))[0]
    return {"id": name, "case": case, "mode": mode, "array": array, "sramBits": sram,
            "source": "zigzag_real", "result": result, "candidates": candidates, "callEvents": observed + list(tail),
            "profileEvents": calls_seen,
            "inputs": {key: (folder / f"{key}.yaml").read_text(encoding="utf-8")
                       for key in ("workload", "hardware", "mapping")},
            "workloadFormat": "onnx" if name == "gemm-onnx" else "YAML",
            "native": f"{name}/output/{native.name}"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "zigzag")
    parser.add_argument("--publish", type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, handlers=[logging.StreamHandler(), logging.FileHandler(root / "run.log", mode="w", encoding="utf-8")])
    assert version("zigzag-dse") == "3.10.1"
    checkout = ROOT / ".upstream" / "zigzag"
    if (checkout / ".git").exists():
        assert check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip() == COMMIT
    specs = [
        ("gemm-uneven", "gemm", "uneven", [2, 2, 2], 640),
        ("gemm-even", "gemm", "even", [2, 2, 2], 640),
        ("gemm-wide", "gemm", "uneven", [16, 16, 4], 2048),
        ("conv-uneven", "conv", "uneven", [2, 2, 2], 4096),
        ("qk-uneven", "qk", "uneven", [2, 2, 2], 1024),
        ("gemm-onnx", "gemm", "uneven", [2, 2, 2], 2048),
        ("fixed-even", "gemm", "even", [2, 2, 2], 384),
        ("fixed-uneven", "gemm", "uneven", [2, 2, 2], 384),
    ]
    runs = [run_case(root, spec) for spec in specs]
    deps = dict(sorted((d.metadata["Name"], d.version) for d in distributions()))
    manifest = {"schema": 1, "commit": COMMIT, "python": platform.python_version(),
                "dependencies": deps, "command": "python scripts/zigzag/run_lab.py", "runs": runs}
    target = args.publish or root / "experiments.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    if args.publish:
        for run in runs:
            source = root / run["native"]
            native = target.parent / run["native"]
            native.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, native)
        shutil.copyfile(root / "run.log", target.parent / "run.log")
        shutil.copyfile(root / "gemm-onnx" / "gemm.onnx", target.parent / "gemm.onnx")
    target.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()
