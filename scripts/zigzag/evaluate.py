"""CLI bridge to the pinned ZigZag Python API for local workload and hardware files."""
import argparse
import json

from zigzag.api import get_hardware_performance_zigzag

parser = argparse.ArgumentParser()
parser.add_argument("workload", help="YAML or ONNX path")
parser.add_argument("hardware")
parser.add_argument("mapping")
parser.add_argument("--output", default="artifacts/zigzag/standalone")
parser.add_argument("--objective", choices=("energy", "latency", "EDP"), default="latency")
parser.add_argument("--mode", choices=("even", "uneven"), default="uneven")
args = parser.parse_args()
energy, latency, _ = get_hardware_performance_zigzag(
    args.workload, args.hardware, args.mapping,
    opt=args.objective, temporal_mapping_type=args.mode, dump_folder=args.output,
    loma_show_progress_bar=False,
)
print(json.dumps({"energy_pJ": energy, "latency_cycles": latency}))
