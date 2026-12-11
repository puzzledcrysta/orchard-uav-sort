"""plot_intake: hillside orchard plot candidate slicing, buffer tagging, and cutoff filtering."""

from .contracts import (
    ANEMOMETER_SENTINEL_FLOOR,
    FEATURE_NAMES,
    IntakeSummary,
    IntakeWindow,
    MicroBatchSlice,
    PlotCandidate,
    TaggedPlot,
)
from .service import PlotIntakeService, build_synthetic_orchard_mission

__all__ = [
    "ANEMOMETER_SENTINEL_FLOOR",
    "FEATURE_NAMES",
    "IntakeSummary",
    "IntakeWindow",
    "MicroBatchSlice",
    "PlotCandidate",
    "PlotIntakeService",
    "TaggedPlot",
    "build_synthetic_orchard_mission",
]
