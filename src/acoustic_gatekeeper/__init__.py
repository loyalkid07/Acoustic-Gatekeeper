"""Acoustic Gatekeeper — framework-neutral conversational middleware.

Public API surface:

    GatekeeperEngine        — framework-neutral event/action policy engine
    GatekeeperPipeline      — optional asyncio reference orchestrator
    TelemetryContextPipe    — thread-safe tool-progress channel
    make_pipe_factory       — convenience factory constructor for ToolRegistry wiring

All other symbols are internal implementation details.
"""

from acoustic_gatekeeper.actions import (
    ContinueSpeech,
    FlushAudio,
    IgnoreEvent,
    InterruptTurn,
    StartAgentTurn,
    StartFiller,
    StopFiller,
    UpdateFiller,
    WaitForFinalTranscript,
)
from acoustic_gatekeeper.engine import GatekeeperEngine
from acoustic_gatekeeper.events import (
    AgentSpeechStarted,
    AgentSpeechStopped,
    AgentTurnFinished,
    AgentTurnStarted,
    FillerSpeechStarted,
    FillerSpeechStopped,
    SessionClosed,
    ToolCallFinished,
    ToolCallProgress,
    ToolCallStarted,
    TurnCancelled,
    UserSpeechFinal,
    UserSpeechPartial,
)
from acoustic_gatekeeper.pipeline.gatekeeper import GatekeeperPipeline
from acoustic_gatekeeper.pipeline.telemetry import (
    TelemetryContextPipe,
    make_pipe_factory,
)
from acoustic_gatekeeper.runtime import AsyncGatekeeperRuntime

__version__ = "0.1.0"

__all__ = [
    "GatekeeperPipeline",
    "GatekeeperEngine",
    "AsyncGatekeeperRuntime",
    "TelemetryContextPipe",
    "make_pipe_factory",
    "UserSpeechPartial",
    "UserSpeechFinal",
    "AgentTurnStarted",
    "AgentTurnFinished",
    "FillerSpeechStarted",
    "FillerSpeechStopped",
    "AgentSpeechStarted",
    "AgentSpeechStopped",
    "ToolCallStarted",
    "ToolCallProgress",
    "ToolCallFinished",
    "TurnCancelled",
    "SessionClosed",
    "ContinueSpeech",
    "WaitForFinalTranscript",
    "StartAgentTurn",
    "InterruptTurn",
    "FlushAudio",
    "StartFiller",
    "UpdateFiller",
    "StopFiller",
    "IgnoreEvent",
]
