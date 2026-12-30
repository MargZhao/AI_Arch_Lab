"""A minimal custom Stage inserted immediately before cost evaluation."""
from pathlib import Path

from zigzag.mapping.temporal_mapping import TemporalMappingType
from zigzag.stages.evaluation.cost_model_evaluation import CostModelStage
from zigzag.stages.main import MainStage
from zigzag.stages.mapping.spatial_mapping_generation import SpatialMappingGeneratorStage
from zigzag.stages.mapping.temporal_mapping_generator_stage import TemporalMappingGeneratorStage
from zigzag.stages.parser.accelerator_parser import AcceleratorParserStage
from zigzag.stages.parser.workload_parser import WorkloadParserStage
from zigzag.stages.results.reduce_stages import MinimalLatencyStage
from zigzag.stages.stage import Stage
from zigzag.stages.workload_iterator import WorkloadStage

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "artifacts" / "zigzag" / "gemm-uneven"


class ObserveCandidateStage(Stage):
    def run(self):
        out = self.list_of_callables[0](self.list_of_callables[1:], **self.kwargs)
        for cme, context in out.run():
            print(f"{cme.layer.name}: {cme.latency_total2} cycles, {cme.energy_total:.2f} pJ")
            yield cme, context


def main():
    pipeline = MainStage(
        [WorkloadParserStage, AcceleratorParserStage, WorkloadStage, MinimalLatencyStage,
         SpatialMappingGeneratorStage, MinimalLatencyStage, TemporalMappingGeneratorStage,
         ObserveCandidateStage, CostModelStage],
        workload=str(RUN / "workload.yaml"), accelerator=str(RUN / "hardware.yaml"),
        mapping=str(RUN / "mapping.yaml"), dump_folder=str(RUN / "stage"),
        loma_lpf_limit=6, loma_show_progress_bar=False, nb_mappings_generated=3,
        temporal_mapping_type=TemporalMappingType.UNEVEN,
        access_same_data_considered_as_no_access=True,
    )
    best, _ = pipeline.run()[0]
    print(f"Best: {best.latency_total2} cycles")


if __name__ == "__main__":
    main()
