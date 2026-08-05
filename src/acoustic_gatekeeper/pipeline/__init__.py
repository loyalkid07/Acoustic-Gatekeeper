"""Optional runtime, telemetry, and PCM transition helpers."""

from acoustic_gatekeeper.pipeline.crossfader import (
    Crossfader,
    apply_linear_fade,
    find_zero_crossing,
    linear_crossfade,
)
from acoustic_gatekeeper.pipeline.gatekeeper import GatekeeperPipeline
from acoustic_gatekeeper.pipeline.telemetry import (
    TelemetryContextPipe,
    make_pipe_factory,
)

__all__ = [
    "GatekeeperPipeline",
    "TelemetryContextPipe",
    "make_pipe_factory",
    "Crossfader",
    "find_zero_crossing",
    "linear_crossfade",
    "apply_linear_fade",
]
