"""orchard_uav_sort: hillside orchard UAV spraying zone ranking and deterministic micro-batch aggregation."""

from .canopy_agg import CanopyAggService, ReducedBatchResult, ShardAccumulator
from .drift_veto import DriftArbitrationReport, DriftVetoService, WindSafetyPolicy
from .fleet_ckpt import (
    CommitRecord,
    FleetCheckpointStore,
    FleetWeightVersion,
    OptimisticLockError,
    SortieCheckpoint,
    VersionNotFoundError,
)
from .plot_intake import (
    FEATURE_NAMES,
    IntakeWindow,
    PlotCandidate,
    PlotIntakeService,
    build_synthetic_orchard_mission,
)
from .slope_norm import FeatureStat, NormalizationConfig, NormalizedPlot, SlopeNormService
from .sortie_rank import (
    EXECUTION_MODES,
    RankPolicy,
    RankedSortieZone,
    SortieRankService,
    SortieRankingResult,
)
from .uav_replay import (
    MemoryBenchReport,
    ParityFuzzReport,
    RollbackReplayReport,
    UavReplayService,
)
from .zone_audit import AuditThresholds, ZoneAuditService, ZoneAuditVerdict

__version__ = "0.1.0"

__all__ = [
    "AuditThresholds",
    "CanopyAggService",
    "CommitRecord",
    "DriftArbitrationReport",
    "DriftVetoService",
    "EXECUTION_MODES",
    "FEATURE_NAMES",
    "FeatureStat",
    "FleetCheckpointStore",
    "FleetWeightVersion",
    "IntakeWindow",
    "MemoryBenchReport",
    "NormalizationConfig",
    "NormalizedPlot",
    "OptimisticLockError",
    "ParityFuzzReport",
    "PlotCandidate",
    "PlotIntakeService",
    "RankPolicy",
    "RankedSortieZone",
    "ReducedBatchResult",
    "RollbackReplayReport",
    "ShardAccumulator",
    "SlopeNormService",
    "SortieCheckpoint",
    "SortieRankService",
    "SortieRankingResult",
    "UavReplayService",
    "VersionNotFoundError",
    "WindSafetyPolicy",
    "ZoneAuditService",
    "ZoneAuditVerdict",
    "__version__",
    "build_synthetic_orchard_mission",
]
